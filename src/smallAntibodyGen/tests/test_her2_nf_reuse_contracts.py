"""Small saved artifacts exercise the real NF reuse boundary, with no model/GPU.

Literal values and standard-library hashes anchor loading independently of the
producer. Tampering tests first accept a valid artifact, then change one fact.
These establish consistency and caller identity binding, not external custody
or authenticity of a completely rewritten historical campaign.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from smallAntibodyGen.experiments import her2_nf_reuse as reuse
from smallAntibodyGen.experiments import her2_support_paths as paths


SEED = 17
PARENT = hashlib.sha256(b"the declared parent checkpoint bytes").hexdigest()
PREFIX = "the fixed antibody scaffold prefix"
CONVENTION = "sum_log_probability_over_10_core_positions_20way_renormalized"


def _write_json(path, document):
    path.write_text(json.dumps(document, sort_keys=True, allow_nan=False), encoding="utf-8")


def _snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def reference_artifact(tmp_path):
    # Two chosen rows and one rejected row discriminate swapped populations and
    # incorrect split points. Non-integer scores expose mean-vs-sum conversion.
    index = np.array([[0] * 10, [1, 2] * 5, [3, 4, 5, 6, 7] * 2], dtype=np.int8)
    values = np.array([-2.5, -7.75, -11.125], dtype=np.float64)
    population = SimpleNamespace(chosen_index=index[:2].copy(), rejected_index=index[2:].copy())
    array_path = tmp_path / "banks" / f"seed{SEED}" / "ipo_reference_cache.npy"
    array_path.parent.mkdir(parents=True)
    np.save(array_path, values)
    identity = {
        "schema_version": "her2-reference-cache/1", "checkpoint_sha256": PARENT,
        "config_sha256": hashlib.sha256(b"historical config, different from current flight").hexdigest(),
        "scaffold_prefix_sha256": hashlib.sha256(PREFIX.encode()).hexdigest(),
        "probability_convention": CONVENTION, "rows": 3,
        "core_order_sha256": hashlib.sha256(index.tobytes()).hexdigest(),
        "values_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    }
    document = {"schema_version": "her2-reference-cache/1", "identity": identity,
                "creation_gpu_seconds": 1.25}
    _write_json(array_path.with_suffix(".json"), document)
    return SimpleNamespace(root=tmp_path, path=array_path, population=population,
                           values=values, identity=identity, document=document)


def _load_reference(artifact, **overrides):
    options = dict(population=artifact.population, scaffold_prefix=PREFIX,
                   parent_checkpoint_sha256=PARENT)
    options.update(overrides)
    return reuse.load_reference_cache(artifact.root, SEED, **options)


def _assert_reference_values(loaded):
    np.testing.assert_array_equal(loaded["chosen"], [-2.5, -7.75])
    np.testing.assert_array_equal(loaded["rejected"], [-11.125])
    assert loaded["rows"] == 3


def test_reference_cache_loads_exact_chosen_then_rejected_values_without_rewrite(reference_artifact):
    """Saved sum-log scores retain their values, order, split and historical config."""
    before = _snapshot(reference_artifact.root)
    loaded = _load_reference(reference_artifact)
    _assert_reference_values(loaded)
    assert loaded["identity"] == reference_artifact.identity
    assert loaded["source"] == "saved"
    assert _snapshot(reference_artifact.root) == before


@pytest.mark.parametrize("changed,reason", [
    ("parent", "built from checkpoint"),
    ("chosen-order", "different rows"),
    ("rejected-core", "different rows"),
    ("prefix", "different conditioning prompt"),
    ("score-bytes", "cached values do not match"),
], ids=["wrong-parent", "reordered-chosen", "changed-rejected", "wrong-prefix", "changed-scores"])
def test_reference_cache_refuses_changed_identity_or_values(reference_artifact, changed, reason):
    """A valid load precedes each isolated mismatch; refusal never rewrites bytes."""
    artifact = reference_artifact
    _assert_reference_values(_load_reference(artifact))
    options = {}
    if changed == "parent":
        options["parent_checkpoint_sha256"] = hashlib.sha256(b"a different parent").hexdigest()
    elif changed == "chosen-order":
        options["population"] = SimpleNamespace(
            chosen_index=artifact.population.chosen_index[::-1],
            rejected_index=artifact.population.rejected_index)
    elif changed == "rejected-core":
        rejected = artifact.population.rejected_index.copy()
        rejected[0, 4] = 19
        options["population"] = SimpleNamespace(
            chosen_index=artifact.population.chosen_index, rejected_index=rejected)
    elif changed == "prefix":
        options["scaffold_prefix"] = PREFIX + "different"
    elif changed == "score-bytes":
        values = artifact.values.copy()
        values[1] -= .125
        np.save(artifact.path, values)
    before = _snapshot(artifact.root)
    with pytest.raises(ValueError, match=reason):
        _load_reference(artifact, **options)
    assert _snapshot(artifact.root) == before


@pytest.mark.parametrize("missing", ["array", "sidecar"])
def test_reference_cache_refuses_partial_saved_artifacts(reference_artifact, missing):
    """No cache substitution or silent rescore can repair an incomplete archive."""
    _assert_reference_values(_load_reference(reference_artifact))
    target = (reference_artifact.path if missing == "array"
              else reference_artifact.path.with_suffix(".json"))
    target.unlink()
    before = _snapshot(reference_artifact.root)
    with pytest.raises(ValueError, match="not readable"):
        _load_reference(reference_artifact)
    assert _snapshot(reference_artifact.root) == before


class _ReferenceConventionAccepted(AssertionError):
    """The preserved loader admitted reference values in incompatible units."""


@pytest.mark.xfail(strict=True, raises=_ReferenceConventionAccepted,
                   reason="Preserved NF reference loader ignores the recorded probability convention")
def test_reference_cache_refuses_mean_scores_when_sum_scores_are_required(reference_artifact):
    """A per-residue reference changes ten-position preference margins by 10x.

    All identity and value hashes remain valid: the one deliberate mismatch is
    the recorded probability convention. Ordinary setup/control failures are
    outside the dedicated expected-failure exception.
    """
    artifact = reference_artifact
    _assert_reference_values(_load_reference(artifact))
    artifact.document["identity"]["probability_convention"] = (
        "mean_log_probability_over_10_core_positions_20way_renormalized")
    _write_json(artifact.path.with_suffix(".json"), artifact.document)
    before = _snapshot(artifact.root)
    try:
        _load_reference(artifact)
    except ValueError:
        assert _snapshot(artifact.root) == before
        return
    assert _snapshot(artifact.root) == before
    raise _ReferenceConventionAccepted("Mean-log-probability cache was accepted as a sum-log-probability reference")


@pytest.fixture
def replay_artifacts(tmp_path):
    """Real completed shards for distinct replay and monitor populations."""
    by_role = {}
    for role, residues, scores in (
            ("replay", [2, 7, 13], [-2.25, -7.5, -13.75]),
            ("monitor", [11, 4], [-21.5, -24.25])):
        index = np.repeat(np.array(residues, dtype=np.int8)[:, None], 10, axis=1)
        probabilities = np.full((len(residues), 10, 20), 1.0 / 20, dtype=np.float64)
        for row in range(len(residues)):
            first = .2 + .1 * row
            probabilities[row, :, 0] = first
            probabilities[row, :, 1:] = (1 - first) / 19
        arrays = {"core_index": index,
                  "parent_sum_log_probability": np.array(scores, dtype=np.float64),
                  "sampler_sum_log_probability": np.array(scores, dtype=np.float64) - .5,
                  "teacher_probabilities": probabilities,
                  "teacher_log_probabilities": np.log(probabilities)}
        directory = tmp_path / "banks" / f"seed{SEED}" / role
        paths.write_shard(directory, "bank", arrays,
                          {"identity": {"parent_state_sha256": PARENT, "role": role}},
                          order="saved draw order", logical_prefix=f"banks/seed{SEED}/{role}",
                          run_root=tmp_path)
        by_role[role] = SimpleNamespace(directory=directory, arrays=arrays)
    return SimpleNamespace(root=tmp_path, by_role=by_role)


def _load_replay(artifact, *, role="replay", **overrides):
    options = dict(parent_state_sha256=PARENT,
                   expected_rows=3 if role == "replay" else 2)
    options.update(overrides)
    return reuse.load_replay_bank(artifact.root, SEED, role=role, **options)


def test_replay_and_monitor_load_their_actual_saved_rows_and_teacher_alignment(replay_artifacts):
    """Distinct bank values catch role substitution, score conversion and row swaps."""
    before = _snapshot(replay_artifacts.root)
    for role, expected_ids, expected_scores in (
            ("replay", [2, 7, 13], [-2.25, -7.5, -13.75]),
            ("monitor", [11, 4], [-21.5, -24.25])):
        loaded = _load_replay(replay_artifacts, role=role)
        assert loaded["role"] == role and loaded["rows"] == len(expected_ids)
        np.testing.assert_array_equal(loaded["index"][:, 0], expected_ids)
        np.testing.assert_array_equal(loaded["parent_scores"], expected_scores)
        np.testing.assert_array_equal(loaded["sampler_scores"], np.array(expected_scores) - .5)
        for row in range(len(expected_ids)):
            np.testing.assert_allclose(loaded["teacher_probabilities_array"][row, :, 0],
                                       .2 + .1 * row, rtol=0, atol=1e-15)
            np.testing.assert_allclose(loaded["teacher_log_probabilities_array"][row, :, 0],
                                       np.log(.2 + .1 * row), rtol=0, atol=1e-15)
    assert _snapshot(replay_artifacts.root) == before


@pytest.mark.parametrize("changed,reason", [("parent", "another parent"),
                                            ("rows", "were declared")])
def test_replay_bank_refuses_wrong_parent_or_declared_population_size(replay_artifacts, changed, reason):
    assert _load_replay(replay_artifacts)["rows"] == 3
    options = ({"parent_state_sha256": hashlib.sha256(b"other model state").hexdigest()}
               if changed == "parent" else {"expected_rows": 4})
    before = _snapshot(replay_artifacts.root)
    with pytest.raises(ValueError, match=reason):
        _load_replay(replay_artifacts, **options)
    assert _snapshot(replay_artifacts.root) == before


@pytest.mark.parametrize("array_name", ["core_index", "parent_sum_log_probability", "teacher_probabilities"])
def test_replay_bank_refuses_reordered_array_even_after_container_hash_is_refreshed(
        replay_artifacts, array_name):
    """A fresh archive hash cannot erase a saved per-array row/content identity."""
    assert _load_replay(replay_artifacts)["rows"] == 3
    replay = replay_artifacts.by_role["replay"]
    arrays = {name: value.copy() for name, value in replay.arrays.items()}
    arrays[array_name] = arrays[array_name][[2, 0, 1]]
    container = replay.directory / "bank.npz"
    np.savez(container, **arrays)
    sidecar = replay.directory / "bank.complete.json"
    document = json.loads(sidecar.read_text(encoding="utf-8"))
    document["container"]["sha256"] = hashlib.sha256(container.read_bytes()).hexdigest()
    _write_json(sidecar, document)
    before = _snapshot(replay_artifacts.root)
    with pytest.raises(ValueError, match="recorded content digest"):
        _load_replay(replay_artifacts)
    assert _snapshot(replay_artifacts.root) == before
