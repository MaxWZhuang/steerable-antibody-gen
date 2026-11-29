"""Scientific-data contracts from the October 2026 repository review."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from smallAntibodyGen.data import affinity


def _script(project_root: Path, name: str):
    module_name = f"_data_review_{name}"
    script = project_root.parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(module_name, script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def producer(project_root):
    return _script(project_root, "prepare_antibody_antigen")


@pytest.fixture
def annotator(project_root):
    return _script(project_root, "annotate_affinity_targets")


def _kd(value, unit="M", policy="explicit-row-v1", **changes):
    return {
        "record_id": "row", "dataset": "assay", "split": "train",
        "affinity_type": "kd", "processed_measurement_float": value,
        "processed_measurement_raw": str(value), "affinity_raw": str(value),
        "kd_unit": unit, "kd_unit_policy": policy,
        "sequence_heavy": "EVQLV", "sequence_light": "QSVLT",
        "sequence_antigen": "MKTII", "confidence": "high",
        "binder_label": None, **changes,
    }


@pytest.mark.parametrize("nano,molar,strong,score", [
    (1.0, 1e-9, True, 9.0),
    (0.0005, 5e-13, True, 12.0),  # Below the preserved pKD floor.
    (50.0, 5e-8, False, 7.301029995663981),
])
def test_declared_kd_equivalence_reaches_every_consumer(producer, annotator, nano, molar, strong, score):
    rows = [_kd(nano, "nM"), _kd(molar, "M", "explicit-dataset-v1")]
    assert affinity.kd_molar_from_record(rows[0]) == affinity.kd_molar_from_record(rows[1])
    assert affinity.kd_molar_decimal_from_record(rows[0]) == affinity.kd_molar_decimal_from_record(rows[1])
    for row in rows:
        normalized = affinity.kd_molar_from_record(row)
        assert affinity.infer_is_strong_binder(row) is strong
        assert producer.infer_is_strong_binder(
            "kd", row["affinity_raw"], row["processed_measurement_raw"],
            normalized_kd_molar=normalized,
        ) is strong
        assert affinity.base_affinity_strength_score(row) == pytest.approx(score)
        assert annotator.orientation_signed_score(row) == -normalized
    assert annotator.orientation_signed_score(rows[0]) == annotator.orientation_signed_score(rows[1])


def test_unversioned_reader_keeps_historical_inference_and_stored_eligibility():
    old = {"affinity_type": "kd", "processed_measurement_float": 0.0005}
    assert affinity.infer_is_strong_binder(old) is False
    assert affinity.base_affinity_strength_score(old) == pytest.approx(3.3010299956639813)
    assert affinity.infer_is_strong_binder({**old, "is_strong_binder": True}) is True
    marked = _kd(0.0005, "nM", is_strong_binder=False)
    assert affinity.infer_is_strong_binder(marked) is False
    assert affinity.base_affinity_strength_score(marked) == 12.0


@pytest.mark.parametrize("change,remove", [
    ({}, "kd_unit"), ({}, "kd_unit_policy"),
    ({"kd_unit": "mM"}, None), ({"kd_unit": ["M"]}, None),
    ({"kd_unit_policy": "future-v2"}, None),
    ({"processed_measurement_float": "1e-9"}, None),
    ({"processed_measurement_float": None}, None),
    ({"processed_measurement_float": True}, None),
    ({"processed_measurement_float": float("nan")}, None),
    ({"processed_measurement_float": float("inf")}, None),
    ({"processed_measurement_float": 0.0}, None),
    ({"processed_measurement_float": -1.0}, None),
    ({"kd_unit_policy": "legacy-magnitude-v1", "kd_unit": "nM"}, None),
    ({"affinity_type": "bool"}, None),
])
def test_marked_malformed_kd_never_falls_back_even_with_stored_flag(annotator, change, remove):
    row = _kd(1e-9, is_strong_binder=True, **change)
    if remove:
        del row[remove]
    for consumer in (affinity.kd_molar_from_record, affinity.infer_is_strong_binder,
                     affinity.base_affinity_strength_score, annotator.orientation_signed_score):
        with pytest.raises(affinity.AffinityValidationError):
            consumer(row)


def _stats():
    result = defaultdict(int)
    for key in ("kept_by_split", "kept_by_dataset", "kept_by_confidence",
                "kept_by_affinity_type", "kept_by_dataset_affinity_type", "kd_strong_by_dataset"):
        result[key] = Counter()
    result["kd_values_by_dataset"] = {}
    return result


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("change", [
    {"processed_measurement_float": 9e-10},
    {"dataset": "different-assay"},
    {"is_strong_binder": False},
    {"cdr3_aa_heavy": "CAR", "cdr3_start_aa_heavy": 1, "cdr3_end_aa_heavy": 4},
])
def test_duplicate_full_supervision_conflicts_refuse_both_orders(producer, reverse, change):
    first = _kd(1e-10, record_id="first", is_strong_binder=True)
    second = {**first, **change, "record_id": "second"}
    rows = [first, second][:: -1 if reverse else 1]
    written, seen, stats = [], {}, _stats()
    writer = SimpleNamespace(write=written.append)
    assert producer.write_record(rows[0], writer, seen, stats)
    with pytest.raises(affinity.AffinityValidationError, match="conflicting supervision") as error:
        producer.write_record(rows[1], writer, seen, stats)
    assert "first" in str(error.value) and "second" in str(error.value)
    assert len(written) == 1 and stats["label_conflicts"] == 1


@pytest.mark.parametrize("nano,molar", [(1.0, 1e-9), (0.0005, 5e-13)])
@pytest.mark.parametrize("reverse", [False, True])
def test_equivalent_duplicates_ignore_units_policy_and_raw_spelling(producer, nano, molar, reverse):
    rows = [
        _kd(nano, "nM", record_id="row-declaration", is_strong_binder=True),
        _kd(molar, "M", "explicit-dataset-v1", record_id="dataset-declaration",
            processed_measurement_raw=f"{molar:.12e}", affinity_raw="different source spelling",
            is_strong_binder=True),
    ][:: -1 if reverse else 1]
    written, seen, stats = [], {}, _stats()
    writer = SimpleNamespace(write=written.append)
    assert producer.write_record(rows[0], writer, seen, stats)
    assert not producer.write_record(rows[1], writer, seen, stats)
    assert len(written) == 1 and stats["duplicates_dropped"] == 1


def test_dedupe_does_not_equate_distinct_measurements_below_pkd_floor(producer):
    first, second = _kd(5e-13), _kd(6e-13)
    assert affinity.base_affinity_strength_score(first) == affinity.base_affinity_strength_score(second) == 12
    assert producer.supervision_signature(first) != producer.supervision_signature(second)


def test_failed_serialization_does_not_poison_seen(producer):
    seen, stats = {}, _stats()

    def failed_write(record):
        raise TypeError("unserializable source metadata")

    row = _kd(1e-9)
    with pytest.raises(TypeError):
        producer.write_record(row, SimpleNamespace(write=failed_write), seen, stats)
    assert seen == {}
    written = []
    assert producer.write_record(row, SimpleNamespace(write=written.append), seen, stats)
    assert written == [row]


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("reason", ["small-group", "changed-split", "ineligible"])
def test_reannotation_removes_stale_quantiles(annotator, tmp_path, reason):
    rows = [_kd(1e-9, record_id="a"), _kd(2e-9, record_id="b")]
    source, first, second = [tmp_path / name for name in ("input.jsonl", "first.jsonl", "second.jsonl")]
    _write(source, rows)
    annotator.annotate(source, first, min_group_size=2)
    previous = _read(first)
    assert all("affinity_strength_quantile" in row for row in previous)
    minimum = 3 if reason == "small-group" else 2
    if reason == "changed-split":
        for row in previous:
            row["split"] = "val"
    elif reason == "ineligible":
        for row in previous:
            row.update(affinity_type="bool", binder_label=1)
            row.pop("kd_unit")
            row.pop("kd_unit_policy")
    _write(first, previous)
    stats = annotator.annotate(first, second, min_group_size=minimum)
    assert stats["rows_annotated"] == 0
    assert _read(second) == [{k: v for k, v in row.items() if k != "affinity_strength_quantile"}
                             for row in previous]


def test_quantile_midpoints_and_endpoints_are_invariant_to_training_order(annotator, tmp_path):
    # -log KD avoids decimal midpoint representability distractions here.
    training = [dict(dataset="assay", affinity_type="-log kd", split="train",
                     processed_measurement_float=value, record_id=str(value)) for value in (1.0, 3.0)]
    heldout = [dict(dataset="assay", affinity_type="-log kd", split="val",
                   processed_measurement_float=value, record_id=f"val{value}")
               for value in (0.0, 1.0, 2.0, 3.0, 4.0)]
    results = []
    for index, train in enumerate((training, list(reversed(training)))):
        source, output = tmp_path / f"in{index}.jsonl", tmp_path / f"out{index}.jsonl"
        _write(source, train + heldout)
        annotator.annotate(source, output, min_group_size=2)
        results.append({r["record_id"]: r["affinity_strength_quantile"] for r in _read(output)})
    assert results[0] == results[1]
    assert [results[0][f"val{v}"] for v in (0.0, 1.0, 2.0, 3.0, 4.0)] == [0.5, 0.5, 0.5, 1.0, 1.0]


@pytest.mark.parametrize("score", [-2.0, 1.0, 1.25, 2.0, 2.75, 3.0, 4.0, 10.0])
def test_presorted_quantile_lookup_matches_plain_dictionary(annotator, score):
    lookup = {5.0: 1.0, 3.0: 0.7, 1.0: 0.2}
    expected = lookup[min(lookup, key=lambda value: (abs(value - score), value))]
    assert annotator.nearest_quantile(lookup, score) == expected
    assert annotator.nearest_quantile(lookup, score, sorted_values=sorted(lookup)) == expected


def test_marked_malformed_heldout_row_preserves_annotation_output(annotator, tmp_path):
    rows = [_kd(1e-9), _kd(2e-9), _kd(3e-9, split="val", kd_unit_policy="invalid")]
    source, output = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    _write(source, rows)
    output.write_bytes(b"previous annotation")
    with pytest.raises(affinity.AffinityValidationError):
        annotator.annotate(source, output, min_group_size=2)
    assert output.read_bytes() == b"previous annotation"


def test_extreme_heldout_values_do_not_enter_the_fitted_cdf(annotator, tmp_path):
    training = [_kd(1e-9, record_id="a"), _kd(3e-9, record_id="b")]
    source, output = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    _write(source, training + [_kd(1e-30, split="val"), _kd(1.0, split="test")])
    annotator.annotate(source, output, min_group_size=2)
    by_id = {r["record_id"]: r for r in _read(output)}
    assert by_id["a"]["affinity_strength_quantile"] == 1.0
    assert by_id["b"]["affinity_strength_quantile"] == 0.5
