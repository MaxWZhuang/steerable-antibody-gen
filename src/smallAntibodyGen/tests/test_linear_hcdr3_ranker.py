"""Invariants for the linear-ranker positive control.

The load-bearing one is leakage: the `cv` arm must never fit on a group it then
predicts. If that breaks, the probe reports the `ceiling` number under the `cv`
label and silently turns an upper bound into a result.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from probe_linear_hcdr3_ranker import (  # noqa: E402
    AMINO_ACIDS, featurise, group_stats_from_predictions, load_population, ridge_fit,
    ridge_predict, run_arm,
)
from probe_linear_hcdr3_ranker import main as probe_main  # noqa: E402
from smallAntibodyGen.evaluation.contrasts import save_json  # noqa: E402
from test_hcdr3_contrasts import freeze, reseal, row, synthetic_scores  # noqa: E402


def contrast_rows():
    """Real producer rows: targets 'one' and 'two' have four backgrounds each with loops of
    length 3 (two groups) and 4 (two groups); 'pdb:3gbm' has a single group, which a
    within-target CV can never predict. Every HCDR3 string is unique, so sequence-disjoint
    folds exist. Lower measurement is stronger (the fixture protocol's direction)."""
    rows = []
    for target, antigen in (("one", "AAAA"), ("two", "DDDDD"), ("pdb:3gbm", "EEEEEE")):
        for g in range(1 if target == "pdb:3gbm" else 4):
            for v in range(3):
                cdr3 = AMINO_ACIDS[g] + AMINO_ACIDS[v] + AMINO_ACIDS[(g + v) % 20]
                if g >= 2:
                    cdr3 += AMINO_ACIDS[(3 * g + v) % 20]
                rows.append(row(cdr3, float(v + 1), target=target, prefix=f"M{g}C", antigen=antigen))
    return rows


def write_artifacts(tmp_path, *, score=None, mutate=None):
    """A real manifest and a producer-shaped score file on disk; ``mutate(manifest, scores)``
    edits them first (and must reseal if it changes the manifest)."""
    manifest = freeze(contrast_rows())
    scores = synthetic_scores(manifest, score=score)
    if mutate:
        mutate(manifest, scores)
    scores_path, manifest_path = tmp_path / "scores.json", tmp_path / "manifest.json"
    save_json(scores_path, scores)
    save_json(manifest_path, manifest)
    return scores_path, manifest_path


def synthetic_population(n_groups=20, per_group=4, seed=0):
    """Groups whose measurement is an exact linear function of residue counts."""
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=len(AMINO_ACIDS))
    groups = []
    for g in range(n_groups):
        hcdr3s, values = [], []
        for _ in range(per_group):
            seq = "".join(rng.choice(list(AMINO_ACIDS), size=12))
            hcdr3s.append(seq)
            values.append(sum(weights[AMINO_ACIDS.index(c)] for c in seq))
        groups.append(("g{:03d}".format(g), hcdr3s, np.array(values)))
    return {"t1": groups}


def test_featurise_shape_and_composition_block():
    X = featurise(["AAAC", "WWWWWW"])
    assert X.shape[0] == 2
    assert X[0, -1] == 4 and X[1, -1] == 6  # length feature
    composition = X[0, -1 - len(AMINO_ACIDS):-1]
    assert composition[AMINO_ACIDS.index("A")] == 3
    assert composition[AMINO_ACIDS.index("C")] == 1


def test_the_feature_basis_does_not_depend_on_the_sequences_encoded_with_it():
    """The positional width used to be the longest loop in each call, so a model fit on one group set
    could not predict another whose longest loop was shorter (a matrix-dimension mismatch)."""
    alone = featurise(["ACD"])
    beside_a_long_loop = featurise(["ACD", "A" * 30])
    assert alone.shape[1] == beside_a_long_loop.shape[1]
    assert np.array_equal(alone[0], beside_a_long_loop[0])


def test_cv_and_ceiling_predict_groups_whose_loops_have_different_lengths():
    rng = np.random.default_rng(3)
    groups = [(f"g{g}", ["".join(rng.choice(list(AMINO_ACIDS), size=3 if g < 3 else 4))
                         for _ in range(4)], np.arange(4.0)) for g in range(6)]
    for arm in ("cv", "ceiling"):
        assert len(run_arm({"t1": groups}, 1.0, folds=2, arm=arm)) == len(groups)


def test_ridge_recovers_a_planted_linear_signal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 8))
    truth = rng.normal(size=8)
    y = X @ truth + 3.0
    weights = ridge_fit(X, y, 1e-8)
    assert np.allclose(weights[:8], truth, atol=1e-4)
    assert weights[-1] == pytest.approx(3.0, abs=1e-4)  # intercept is unpenalised
    assert np.allclose(ridge_predict(X, weights), y, atol=1e-4)


def test_a_perfect_predictor_scores_one_and_a_reversed_one_scores_zero():
    groups = [("g1", ["AA", "CC", "DD"], np.array([1.0, 2.0, 3.0]))]
    perfect = group_stats_from_predictions("t1", groups, [np.array([1.0, 2.0, 3.0])])
    reversed_ = group_stats_from_predictions("t1", groups, [np.array([3.0, 2.0, 1.0])])
    assert perfect[0].concordance == pytest.approx(1.0)
    assert reversed_[0].concordance == pytest.approx(0.0)


def test_cv_arm_never_fits_on_the_group_it_predicts(monkeypatch):
    """Inspect actual fit/predict membership, not merely the size of a fit."""
    import probe_linear_hcdr3_ranker as probe

    # Each background has a unique length and two distinct variants. The length
    # feature identifies its group without relying on the fold-assignment code.
    groups = [(f"g{length}", ["A" * (length - 1) + "C", "A" * (length - 1) + "D"],
               np.array([1.0, 2.0])) for length in range(3, 9)]
    fit_groups = {}
    predicted_groups = []
    original_fit, original_predict = probe.ridge_fit, probe.ridge_predict

    def fit(X, y, lam):
        weights = original_fit(X, y, lam)
        fit_groups[id(weights)] = set(X[:, -1])
        return weights

    def predict(X, weights):
        held_groups = set(X[:, -1])
        assert len(held_groups) == 1
        assert held_groups.isdisjoint(fit_groups[id(weights)])
        predicted_groups.extend(held_groups)
        return original_predict(X, weights)

    monkeypatch.setattr(probe, "ridge_fit", fit)
    monkeypatch.setattr(probe, "ridge_predict", predict)
    cv = run_arm({"t1": groups}, 10.0, folds=3, arm="cv")
    assert sorted(predicted_groups) == list(range(3, 9))
    assert {(stat.target, stat.group_id) for stat in cv} == {("t1", group[0]) for group in groups}


def test_recoverable_signal_is_actually_recovered_out_of_sample():
    # If the probe could not recover a signal that is there by construction, a
    # null result on real data would be uninformative.
    cv = run_arm(synthetic_population(), 1.0, folds=5, arm="cv")
    from smallAntibodyGen.evaluation.contrast_statistics import primary_endpoint
    # 0.75 is "clearly recovers", not "recovers perfectly": 20 groups x 4 variants
    # is a small fit for a 20-residue alphabet, so exact recovery is not expected
    # (observed ~0.84). The invariant is distance from the 0.5 floor.
    assert primary_endpoint(cv) > 0.75


def test_missing_direction_is_fatal(tmp_path):
    def forget_direction(manifest, scores):
        del manifest["groups"][0]["direction"]
        reseal(manifest, scores)  # a valid, sealed manifest that merely lacks the declaration

    scores_path, manifest_path = write_artifacts(tmp_path, mutate=forget_direction)
    with pytest.raises(ValueError, match="direction"):
        load_population(scores_path, manifest_path)


def test_the_ranker_refuses_scores_that_do_not_cover_their_manifest(tmp_path):
    scores_path, manifest_path = write_artifacts(
        tmp_path, mutate=lambda manifest, scores: scores["groups"].pop())
    output = tmp_path / "report.json"
    with pytest.raises(ValueError, match="neither scored nor explicitly excluded"):
        load_population(scores_path, manifest_path)
    with pytest.raises(ValueError, match="neither scored nor explicitly excluded"):
        probe_main(["--scores", str(scores_path), "--manifest", str(manifest_path),
                    "--output", str(output), "--folds", "2", "--n-resamples", "20"])
    assert not output.exists()


def test_the_report_compares_with_the_checkpoint_scored_in_the_supplied_artifacts(tmp_path):
    """The lone group scores 0.5 (a constant scorer) and every other group is ranked perfectly, so
    the checkpoint endpoint of THESE artifacts is (1 + 1 + 0.5) / 3, which no remembered number
    equals. A within-target CV cannot predict the lone group, so it is a different population and
    must be compared only with the checkpoint on the groups it kept."""
    def native(variant, group):
        return 0.0 if group["target"] == "pdb:3gbm" else -variant["measurement"]

    scores_path, manifest_path = write_artifacts(tmp_path, score=native)
    output = tmp_path / "report.json"
    assert probe_main(["--scores", str(scores_path), "--manifest", str(manifest_path),
                       "--output", str(output), "--folds", "2", "--n-resamples", "20",
                       "--seed", "1"]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))

    comparison = report["comparison"]
    assert comparison["checkpoint_primary_endpoint"] == pytest.approx(5 / 6)
    assert comparison["checkpoint_population"]["groups"] == 9
    assert comparison["checkpoint_population"]["targets"] == ["one", "pdb:3gbm", "two"]
    assert comparison["checkpoint_source"]["manifest_sha256"]
    ceiling = report["arms"]["ceiling@10.0"]
    assert ceiling["same_population_as_checkpoint"] is True and ceiling["groups"] == 9
    for arm in ("cv@10.0", "cv_seqdisjoint@10.0", "best_cv", "best_cv_seqdisjoint"):
        entry = report.get("arms", {}).get(arm) or report[arm]
        assert entry["same_population_as_checkpoint"] is False
        assert entry["groups_missing_from_arm"] == 1
        assert entry["targets_missing_from_arm"] == ["pdb:3gbm"]
        assert entry["checkpoint_primary_on_same_groups"] == pytest.approx(1.0)


def test_sequence_disjoint_folds_never_split_a_shared_hcdr3():
    """The whole point: no HCDR3 string may appear in two different folds."""
    import numpy as np
    from probe_linear_hcdr3_ranker import sequence_disjoint_folds
    groups = [
        ("g0", ["AAA", "CCC"], np.array([1.0, 2.0])),
        ("g1", ["CCC", "DDD"], np.array([1.0, 2.0])),   # shares CCC with g0
        ("g2", ["EEE", "FFF"], np.array([1.0, 2.0])),   # disjoint
        ("g3", ["GGG", "HHH"], np.array([1.0, 2.0])),   # disjoint
    ]
    assignment, components, largest = sequence_disjoint_folds(groups, 3)
    assert assignment[0] == assignment[1], "groups linked by CCC must share a fold"
    assert components == 3
    assert largest == pytest.approx(0.5)
    placement = {}
    for index, (_, hcdr3s, _) in enumerate(groups):
        for sequence in hcdr3s:
            placement.setdefault(sequence, set()).add(assignment[index])
    assert all(len(folds) == 1 for folds in placement.values()), placement


def test_sequence_disjoint_arm_never_predicts_a_sequence_used_in_its_fit(monkeypatch):
    """The split contract is exclusion; score ordering is not a mathematical guarantee."""
    import probe_linear_hcdr3_ranker as probe

    groups = [
        ("g0", ["AAA", "CCC"], np.array([1.0, 2.0])),
        ("g1", ["CCC", "DDD"], np.array([1.0, 2.0])),
        ("g2", ["EEE", "FFF"], np.array([1.0, 2.0])),
        ("g3", ["GGG", "HHH"], np.array([1.0, 2.0])),
    ]
    fit_rows = {}
    predicted_rows = []
    original_fit, original_predict = probe.ridge_fit, probe.ridge_predict

    def fit(X, y, lam):
        weights = original_fit(X, y, lam)
        fit_rows[id(weights)] = {tuple(row) for row in X}
        return weights

    def predict(X, weights):
        rows = {tuple(row) for row in X}
        assert rows.isdisjoint(fit_rows[id(weights)])
        predicted_rows.extend(tuple(row) for row in X)
        return original_predict(X, weights)

    monkeypatch.setattr(probe, "ridge_fit", fit)
    monkeypatch.setattr(probe, "ridge_predict", predict)
    stats = run_arm({"t1": groups}, 10.0, folds=2, arm="cv_seqdisjoint")
    assert len(predicted_rows) == 8
    assert {(stat.target, stat.group_id) for stat in stats} == {("t1", group[0]) for group in groups}
