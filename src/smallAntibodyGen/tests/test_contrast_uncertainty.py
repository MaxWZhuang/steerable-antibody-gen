"""Sparse fixed-target inference and explicit optional-control populations."""
import copy

import pytest

from smallAntibodyGen.evaluation import contrast_statistics as stats
from smallAntibodyGen.evaluation.contrasts import contrast_fold, digest
from test_contrast_statistics import make_docs

SEED = 42


def seal(manifest, scores):
    """Recompute the manifest checksum and bind the scores to it.

    Call it only after a LEGITIMATE change to the cohort or its controls (dropping groups from
    both documents, declaring a control absent). Never after corrupting a score: a malformed
    score must reach the validator exactly as a real corrupt file would.
    """
    manifest["manifest_sha256"] = digest(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"})
    scores["manifest_sha256"] = manifest["manifest_sha256"]


def documents():
    """``make_docs`` numerics, turned into a sealed manifest/score pair that a real artifact
    check accepts: the manifest carries each group's context and its variants (copied without
    scores, as the scorer does), folds follow the benchmark's rule, and the scores name the
    manifest by digest and account for every group."""
    manifest, scores = make_docs([("a1", "a", [0, 1], [0, 1], [1, 0]),
                                  ("a2", "a", [0, 1], [1, 0], [0, 1]),
                                  ("b1", "b", [0, 1], [1, 1], [1, 1]),
                                  ("b2", "b", [0, 1], [1, 1], [1, 1])])
    for index, (group, scored) in enumerate(zip(manifest["groups"], scores["groups"])):
        prefix, suffix, light = f"P{index}", f"S{index}", ""
        group.update(prefix=prefix, suffix=suffix, light=light, antigen="CCCC",
                     fold=contrast_fold((prefix, suffix, light), SEED),
                     variants=[{key: value for key, value in variant.items() if key != "scores"}
                               for variant in scored["variants"]])
        scored["fold"] = group["fold"]
    manifest.update(schema="hcdr3-contrast-manifest/1", protocol={"seed": SEED})
    scores.update(schema="hcdr3-contrast-scores/1", fold="all", excluded=[])
    seal(manifest, scores)
    return manifest, scores


def analyze(scores, manifest, **overrides):
    settings = dict(n_resamples=40, n_permutations=40, n_simulations=40, seed=7)
    return stats.analyze(scores, manifest, **{**settings, **overrides})


def test_analytic_se_uses_sample_variance_with_equal_target_weighting():
    manifest, scores = documents()
    groups = stats.group_stats(scores, manifest)
    # Var([0,1], ddof=1)/2 = 1/4, Var([.5,.5])/2 = 0, then /T**2.
    assert stats.primary_endpoint_se(groups) == pytest.approx(.25)
    assert stats.primary_endpoint_se(groups[:2]) == pytest.approx(.5)
    report = analyze(scores, manifest)
    assert report["primary"]["status"] == "ok"
    assert report["primary"]["variance_ddof"] == report["power"]["variance_ddof"] == 1
    power = report["power"]
    assert power["completed_simulations"] == 40
    assert {"power", "conditional_power", "zero_se_simulations", "usable_simulations"} <= set(power)
    # One-pair groups tie often enough that some of the 40 draws have no across-group SE, so the
    # unconditional power is withheld and every draw is still accounted for.
    assert power["zero_se_simulations"] > 0 and power["power"] is None
    assert power["status"] == "not_estimable"
    assert power["usable_simulations"] == 40 - power["zero_se_simulations"]
    assert report["leave_largest_group_out"]["estimate"] is not None
    assert report["leave_largest_group_out"]["low"] is None


@pytest.mark.parametrize("keep", [[0], [0, 2], [0, 1, 2]])
def test_singleton_strata_keep_point_and_null_test_but_not_ci_se_or_power(keep):
    manifest, scores = documents()
    # A smaller cohort is a different frozen cohort: drop the groups from BOTH documents.
    scores["groups"] = [scores["groups"][i] for i in keep]
    manifest["groups"] = [manifest["groups"][i] for i in keep]
    seal(manifest, scores)
    report = analyze(scores, manifest)
    native = stats.group_stats(scores, manifest)
    assert report["primary"]["estimate"] == stats.primary_endpoint(native)
    assert report["primary_se"] is None
    assert report["primary"]["low"] is report["primary"]["high"] is None
    assert report["primary"]["singleton_targets"]
    assert report["primary"]["status"] == "not_estimable"
    assert report["power"]["power"] is None
    assert report["power"]["completed_simulations"] == 0
    assert report["power"]["zero_se_simulations"] == 0
    assert report["power"]["usable_simulations"] == 0
    assert report["power"]["conditional_power"] is None
    assert 0 <= report["permutation_null"]["p_value"] <= 1
    assert report["leave_largest_group_out"]["estimate"] is None
    assert report["leave_largest_group_out"]["missing_targets"]


def test_absent_controls_are_only_the_explicit_manifest_population():
    manifest, scores = documents()
    original = analyze(scores, manifest)
    for group, scored in zip(manifest["groups"], scores["groups"]):
        group["antigen_control"] = None
        for variant in scored["variants"]:
            del variant["scores"]["substituted_unmeasured"]
    seal(manifest, scores)  # declaring every control absent is a cohort change, not corruption
    result = analyze(scores, manifest)
    assert result["primary"] == original["primary"]
    assert result["population"] == original["population"]
    control = result["native_minus_substituted"]
    assert control["estimate"] is None and control["status"] == "not_available"
    assert control["population"]["n_included_groups"] == 0
    assert control["population"]["n_excluded_groups"] == 4
    assert control["population"]["excluded_targets"] == ["a", "b"]


def test_mixed_controls_report_matched_subset_without_reducing_native_primary():
    manifest, scores = documents()
    expected = analyze(scores, manifest)
    for group, scored in zip(manifest["groups"][1:], scores["groups"][1:]):
        group["antigen_control"] = None
        for variant in scored["variants"]:
            del variant["scores"]["substituted_unmeasured"]
    seal(manifest, scores)
    result = analyze(scores, manifest)
    assert result["primary"] == expected["primary"]
    control = result["native_minus_substituted"]
    assert control["estimate"] == 1 and control["low"] is None
    population = control["population"]
    assert population["included_groups"] == [{"target": "a", "group_id": "a1"}]
    assert population["n_excluded_groups"] == 3
    assert population["included_targets"] == ["a"]
    assert population["excluded_targets"] == ["a", "b"]
    null = stats.permutation_null(scores, manifest, score_key="substituted_unmeasured",
                                  n_permutations=20)
    assert null["observed"] == 0 and 0 <= null["p_value"] <= 1


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), "1.0", True])
@pytest.mark.parametrize("score_key", ["native", "substituted_unmeasured"])
def test_malformed_declared_scores_are_fatal(bad, score_key):
    manifest, scores = documents()
    scores["groups"][0]["variants"][0]["scores"][score_key] = bad
    with pytest.raises(ValueError, match="finite numeric"):
        analyze(scores, manifest)


def test_missing_declared_control_score_or_manifest_declaration_is_fatal():
    manifest, scores = documents()
    missing_score = copy.deepcopy(scores)
    del missing_score["groups"][0]["variants"][0]["scores"]["substituted_unmeasured"]
    with pytest.raises(ValueError, match="missing its declared"):
        analyze(missing_score, manifest)
    del manifest["groups"][0]["antigen_control"]
    seal(manifest, scores)  # a re-sealed manifest, so the error is about the declaration itself
    with pytest.raises(ValueError, match="missing its antigen_control declaration"):
        analyze(scores, manifest)


def test_empty_native_population_is_an_error():
    # An analysis filter may empty the population; the artifact itself is complete and valid.
    manifest, scores = documents()
    with pytest.raises(ValueError, match="no groups survive"):
        analyze(scores, manifest, min_variants=3)


def test_analyze_authenticates_the_artifact_before_computing_anything():
    manifest, scores = documents()
    report = analyze(scores, manifest)
    assert report["scored_population"] == {
        "fold": "all", "manifest_sha256": manifest["manifest_sha256"], "selected_groups": 4,
        "scored_groups": 4, "context_excluded_groups": 0, "context_excluded_targets": []}
    # Keeping only a1 and b1 (a2 and b2 deleted, no exclusion declared) would silently move the
    # primary endpoint from 0.5 to 0.75; a zero digest would pass for a file made from some
    # other manifest.
    omitted = copy.deepcopy(scores)
    omitted["groups"] = [group for group in omitted["groups"] if group["group_id"] in ("a1", "b1")]
    with pytest.raises(ValueError, match="neither scored nor explicitly excluded"):
        analyze(omitted, manifest)
    foreign = copy.deepcopy(scores)
    foreign["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="different manifest"):
        analyze(foreign, manifest)
