"""Cohort mechanics on hand-labelled data, not a claim about assay validity.

Unit examples pin window membership and interval meaning. The build example
keeps the actual joins, exclusions and statistics; only parquet decoding is
replaced by a tiny table. No release download or historical run is needed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import pandas as pd
import pytest


@pytest.fixture
def cohort_script(project_root):
    path = project_root.parents[1] / "scripts" / "reproduce_ym0693_cohort.py"
    spec = importlib.util.spec_from_file_location("_test_ym0693_cohort", path)
    module = importlib.util.module_from_spec(spec)
    previous_path = sys.path[:]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_path
    return module


# The published contract uses inclusive positions 96..113 in a 247-residue scFv.
# Literals here are independent of the script's constants so boundary drift fails.
PARENT = "A" * 96 + "ARSTYYYDSSGYDYYFDP" + "A" * 133
HUMAN = "TIGIT_22-137_POI-AGA2"
MOUSE = "TIGIT_Mouse"


def _mutate(*positions):
    residues = list(PARENT)
    for position in positions:
        residues[position] = "C"
    return "".join(residues)


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
def test_cohort_includes_both_boundaries_and_preserves_distinct_clone_ids(cohort_script, reverse):
    records = [
        ("left", _mutate(96)), ("right", _mutate(113)),
        ("middle", _mutate(104)), ("same_sequence_other_clone", _mutate(96)),
        ("framework_left", _mutate(95)), ("framework_right", _mutate(114)),
        ("mixed", _mutate(95, 104)), ("long", _mutate(104) + "A"),
        ("short", _mutate(104)[:-1]), ("parent", PARENT),
    ]
    frame = pd.DataFrame(records[::-1] if reverse else records,
                         columns=["mata_description", "mata_sequence"])
    before = frame.copy(deep=True)

    selected = cohort_script.select_cohort(frame, PARENT)

    assert sorted(selected.mata_description) == [
        "left", "middle", "right", "same_sequence_other_clone",
    ]
    pd.testing.assert_frame_equal(frame, before)


def test_interval_half_width_is_numeric_and_independent_of_bound_names(cohort_script):
    # The release uses affinity-space names: numeric lower/upper can be reversed.
    lower = pd.Series([6.0, -4.0, 2.0], index=["reverse", "normal", "point"])
    upper = pd.Series([2.0, 2.0, 2.0], index=lower.index)
    pd.testing.assert_series_equal(
        cohort_script.half_width(lower, upper),
        pd.Series([2.0, 3.0, 0.0], index=lower.index),
    )


def _assay_rows():
    rows = []

    def add(name, sequence, human=1.0, mouse=2.0, *, se=1.0,
            missing_mouse=False, background_fail=None, replicate_fail=None):
        # Independent 0.6/0.8 standard errors combine to 1 by the 3-4-5 triangle.
        for antigen, value, half_width in [
            (HUMAN, human, 1.176 * se), (MOUSE, mouse, 1.568 * se),
        ]:
            if missing_mouse and antigen == MOUSE:
                continue
            rows.append({
                "mata_description": name, "mata_sequence": sequence,
                "matalpha_description": antigen,
                "matalpha_sequence": "ACDE" if antigen == HUMAN else "FGHIK",
                "alphaseq_affinity": value,
                "affinity_lower_bound": value + half_width,
                "affinity_upper_bound": value - half_width,
                "above_background": antigen != background_fail,
                "sufficient_replicate_observations": antigen != replicate_fail,
            })

    add("wt_a", PARENT, human=1, mouse=2)
    add("wt_b", PARENT, human=1, mouse=4)
    add("keep_left", _mutate(96), human=1, mouse=8, se=1)
    add("keep_right", _mutate(113), human=3, mouse=1, se=2)
    add("keep_middle", _mutate(104), human=4, mouse=5, se=0.5)
    add("unpaired", _mutate(100), missing_mouse=True)
    for antigen, suffix in [(HUMAN, "human"), (MOUSE, "mouse")]:
        add(f"below_{suffix}", _mutate(101), background_fail=antigen)
        add(f"few_reps_{suffix}", _mutate(102), replicate_fail=antigen)
    add("framework", _mutate(95, 104))
    add("long", _mutate(104) + "A")
    add("short", _mutate(104)[:-1])
    add("ANeg_control", "G" * len(PARENT), human=20, mouse=20)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("shuffle_seed", [7, 23])
def test_build_pairs_by_clone_and_applies_both_antigen_gates_before_statistics(
    cohort_script, monkeypatch, tmp_path, shuffle_seed,
):
    """8 eligible clones -> 7 paired -> 5 above background -> 3 usable.

    Their mouse-minus-human deltas are 7, -2, 1; the target-wide shift is 2.
    Unequal paired errors 1, 2, 0.5 give centred z scores 5, -2, -2.
    Framework mutants, missing partners and a bad flag on EITHER antigen must
    not enter those means. Distinct measured values expose positional pairing.
    """
    frame = _assay_rows().sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    before = frame.copy(deep=True)
    source = tmp_path / "synthetic.parquet"
    source_bytes = b"test-only parquet boundary; rows supplied in memory\n"
    source.write_bytes(source_bytes)
    monkeypatch.setattr(cohort_script.pd, "read_parquet", lambda path: frame)

    result = cohort_script.build(source)

    assert result["counts"] == {
        "cohort": 8, "measured_on_both": 7, "and_above_background": 5,
        "usable": 3, "z_gt_1p96": 3, "z_gt_3": 1,
    }
    variants = {row["variant"]: row for row in result["variants"]}
    assert set(variants) == {"keep_left", "keep_middle", "keep_right"}
    expected = {
        "keep_left": (1, 8, 7, 1, 5),
        "keep_middle": (4, 5, 1, 0.5, -2),
        "keep_right": (3, 1, -2, 2, -2),
    }
    for name, values in expected.items():
        observed = variants[name]
        assert tuple(observed[key] for key in [
            "affinity_human", "affinity_mouse", "delta_mouse_minus_human",
            "paired_standard_error", "z_shift_removed",
        ]) == pytest.approx(values)
    assert result["differential"]["mean_target_wide_shift"] == pytest.approx(2)
    assert result["differential"]["n_positive"] == 2
    assert result["differential"]["n_negative"] == 1
    assert result["primary_analysis_set"]["n"] == 3
    assert result["source"]["sha256"] == hashlib.sha256(source_bytes).hexdigest()
    pd.testing.assert_frame_equal(frame, before)
    assert source.read_bytes() == source_bytes
