from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def load_jsonl_gz(path: Path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def run_prepare_oas(
    script_path: Path,
    input_dir: Path,
    output_dir: Path,
    stats_path: Path,
    extra_args: list[str] | None = None,
    check: bool = True,
):
    cmd = [
        sys.executable,
        str(script_path),
        "--input-dir",
        str(input_dir),
        "--output-dir",
        str(output_dir),
        "--stats-output",
        str(stats_path),
    ]
    if extra_args:
        cmd.extend(extra_args)

    result = subprocess.run(cmd, check=check, capture_output=True, text=True)
    return result


def mutate_prefix(seq: str, idx: int) -> str:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    left = alphabet[idx % len(alphabet)]
    right = alphabet[(idx // len(alphabet)) % len(alphabet)]
    return left + right + seq[2:]


def test_prepare_oas_preserves_metadata_from_csv_quoted_json(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
    heavy_seq,
    heavy_cdr3,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    stats_path = tmp_path / "stats.json"

    metadata = {"Run": "SRR_TEST", "Species": "human", "Chain": "Heavy"}
    raw_file = raw_dir / "tiny.csv.gz"
    write_oas_data_unit(
        raw_file,
        rows=[make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3)],
        metadata=metadata,
        quoted_metadata=True,
    )

    run_prepare_oas(script_path, raw_dir, out_dir, stats_path)

    rows = load_jsonl_gz(out_dir / "oas_all.jsonl.gz")
    assert len(rows) == 1

    rec = rows[0]
    # adjust if your metadata is flattened instead of nested
    assert rec["metadata"]["run"] == "SRR_TEST"
    assert rec["metadata"]["species"] == "human"

    # the same row's CDR3 span (one default-pipeline run covers both)
    start = rec["cdr3_start_aa"]
    end = rec["cdr3_end_aa"]
    assert start is not None
    assert end is not None
    assert rec["sequence"][start:end] == rec["cdr3_aa"]


def test_prepare_oas_emits_native_paired_records(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    heavy_seq,
    heavy_cdr3,
    light_seq,
    light_cdr3,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    stats_path = tmp_path / "stats.json"

    paired_row = {
        "sequence_id_heavy": "heavy-1",
        "sequence_alignment_aa_heavy": heavy_seq,
        "v_sequence_alignment_aa_heavy": heavy_seq,
        "cdr3_aa_heavy": heavy_cdr3,
        "locus_heavy": "H",
        "productive_heavy": "T",
        "vj_in_frame_heavy": "T",
        "stop_codon_heavy": "F",
        "v_frameshift_heavy": "F",
        "complete_vdj_heavy": "T",
        "v_call_heavy": "IGHV1-1*01",
        "d_call_heavy": "IGHD1-1*01",
        "j_call_heavy": "IGHJ4*02",
        "sequence_id_light": "light-1",
        "sequence_alignment_aa_light": light_seq,
        "v_sequence_alignment_aa_light": light_seq,
        "cdr3_aa_light": light_cdr3,
        "locus_light": "K",
        "productive_light": "T",
        "vj_in_frame_light": "T",
        "stop_codon_light": "F",
        "v_frameshift_light": "F",
        "complete_vdj_light": "T",
        "v_call_light": "IGKV1-1*01",
        "d_call_light": "",
        "j_call_light": "IGKJ1*01",
        "Redundancy": 3,
    }
    raw_file = raw_dir / "tiny_paired.csv.gz"
    write_oas_data_unit(raw_file, [paired_row], metadata={"Chain": "Paired"}, quoted_metadata=True)

    run_prepare_oas(script_path, raw_dir, out_dir, stats_path)

    rows = load_jsonl_gz(out_dir / "oas_paired.jsonl.gz")
    assert len(rows) == 1

    rec = rows[0]
    assert rec["chain_group"] == "paired"
    assert rec["is_paired"] is True
    assert rec["sequence_heavy"] == heavy_seq
    assert rec["sequence_light"] == light_seq
    assert rec["heavy_locus"] == "IGH"
    assert rec["light_locus"] == "IGK"
    assert rec["split"] in {"train", "val"}


def test_prepare_oas_dedupes_within_locus_but_not_across_locus(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
    heavy_seq,
    heavy_cdr3,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    stats_path = tmp_path / "stats.json"

    rows = [
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, locus="H"),
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, locus="H"),   # duplicate same locus
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, locus="K", d_call=""),  # same seq, different locus
    ]
    raw_file = raw_dir / "tiny.csv.gz"
    write_oas_data_unit(raw_file, rows, metadata={"Chain": "Heavy"}, quoted_metadata=True)

    run_prepare_oas(
        script_path,
        raw_dir,
        out_dir,
        stats_path,
        extra_args=["--min-heavy", "20", "--min-light", "20"],
    )

    stats = json.loads(stats_path.read_text())
    assert stats["records_kept"] == 2
    assert stats["duplicates_dropped"] == 1
    assert stats["kept_by_locus"]["IGH"] == 1
    assert stats["kept_by_locus"]["IGK"] == 1


def test_prepare_oas_rowwise_fallback_to_frcdr_concat(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
):
    """
    Liability test:
    If the script chooses sequence source globally by column presence,
    this test will fail on the second row.

    We want row-wise fallback behavior.
    """
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    stats_path = tmp_path / "stats.json"

    concat_seq = "EVQL" + "GGGG" + "TTTT" + "YYYY" + "AAAAAKKKK" + "CARDRSTY" + "WGQGTLVTVS"

    row1 = make_oas_row(
        sequence_alignment_aa="QVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARGGGYWGQGTLVTVSS",
        cdr3_aa="ARGGGY",
        locus="H",
    )
    row2 = make_oas_row(
        sequence_alignment_aa="",
        cdr3_aa="CARDRSTY",
        locus="H",
        fwr1_aa="EVQL",
        cdr1_aa="GGGG",
        fwr2_aa="TTTT",
        cdr2_aa="YYYY",
        fwr3_aa="AAAAAKKKK",
        fwr4_aa="WGQGTLVTVS",
    )

    raw_file = raw_dir / "tiny.csv.gz"
    write_oas_data_unit(raw_file, [row1, row2], metadata={"Chain": "Heavy"}, quoted_metadata=True)

    run_prepare_oas(
        script_path,
        raw_dir,
        out_dir,
        stats_path,
        extra_args=["--min-heavy", "20"],
    )

    rows = load_jsonl_gz(out_dir / "oas_all.jsonl.gz")
    assert len(rows) == 2

    seqs = {r["sequence"] for r in rows}
    assert concat_seq in seqs

    stats = json.loads(stats_path.read_text())
    # adjust if you name this field differently
    assert stats["sequence_source_counts"]["frcdr_concat"] == 1


def test_prepare_oas_redundancy_sum_by_locus_is_correct(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
    heavy_seq,
    heavy_cdr3,
    light_seq,
    light_cdr3,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    stats_path = tmp_path / "stats.json"

    rows = [
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, redundancy=3, locus="H"),
        make_oas_row(sequence_alignment_aa=heavy_seq[:-1] + "A", cdr3_aa=heavy_cdr3[:-1] + "A", redundancy=5, locus="H"),
        make_oas_row(sequence_alignment_aa=light_seq, cdr3_aa=light_cdr3, redundancy=7, locus="K", d_call=""),
    ]
    raw_file = raw_dir / "tiny.csv.gz"
    write_oas_data_unit(raw_file, rows, metadata={"Chain": "Heavy"}, quoted_metadata=True)

    run_prepare_oas(
        script_path,
        raw_dir,
        out_dir,
        stats_path,
        extra_args=["--min-heavy", "20", "--min-light", "20"],
    )

    stats = json.loads(stats_path.read_text())
    assert stats["redundancy_sum_by_locus"]["IGH"] == 8
    assert stats["redundancy_sum_by_locus"]["IGK"] == 7


def test_prepare_oas_drop_reasons_are_accounted_for(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
    heavy_seq,
    heavy_cdr3,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    stats_path = tmp_path / "stats.json"

    rows = [
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, stop_codon="T"),
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, productive="F"),
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, vj_in_frame="F"),
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, locus="OTHER"),
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3),  # one valid row
    ]
    raw_file = raw_dir / "tiny.csv.gz"
    write_oas_data_unit(raw_file, rows, metadata={"Chain": "Heavy"}, quoted_metadata=True)

    run_prepare_oas(script_path, raw_dir, out_dir, stats_path)

    stats = json.loads(stats_path.read_text())

    assert stats["records_seen"] == 5
    assert stats["records_kept"] == 1
    assert stats["drop_reasons"]["stop_codon"] == 1
    assert stats["drop_reasons"]["non_productive"] == 1
    assert stats["drop_reasons"]["out_of_frame"] == 1
    assert stats["drop_reasons"]["bad_locus"] == 1


@pytest.mark.parametrize("value,expected", [
    # numbers: only exactly 1 / exactly 0 are flags, whatever the scalar type
    (True, True), (False, False), (1, True), (0, False), (1.0, True), (0.0, False),
    (np.float32(1), True), (np.int64(0), False), (np.bool_(True), True),
    (2, None), (0.5, None), (float("nan"), None), (float("inf"), None),
    # missing is unknown; known text flags keep their behaviour, numeric-looking text is NOT coerced
    (pd.NA, None), (None, None), (" yes ", True), ("f", False), ("1.0", None),
])
def test_normalize_bool_scalar_table(script_path: Path, value, expected):
    assert load_prepare_oas(script_path).normalize_bool(value) is expected


@pytest.mark.parametrize("require_complete", [False, True])
def test_prepare_oas_numeric_qc_flags_with_blanks_filter_like_text_flags(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
    heavy_seq,
    heavy_cdr3,
    require_complete: bool,
):
    """pandas reads a 1/0 column that has a blank as float64 (1.0 / 0.0). Every one of the five
    quality flags must still decide, and a blank must stay "unknown" rather than a failure."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    stats_path = tmp_path / "stats.json"

    good = dict(productive="1", vj_in_frame="1", stop_codon="0", v_frameshift="0", complete_vdj="1")
    # (reason when dropped, or None when kept), then the flags. Each flag column holds a blank.
    cases = [
        (None, good),
        ("non_productive", {**good, "productive": "0"}),
        ("out_of_frame", {**good, "vj_in_frame": "0"}),
        ("stop_codon", {**good, "stop_codon": "1"}),
        ("v_frameshift", {**good, "v_frameshift": "1"}),
        (None, {**good, "productive": ""}),
        (None, {**good, "vj_in_frame": ""}),
        (None, {**good, "stop_codon": ""}),
        (None, {**good, "v_frameshift": ""}),
        ("incomplete_vdj", {**good, "complete_vdj": "0"}),   # only dropped when completeness is required
        ("incomplete_vdj", {**good, "complete_vdj": ""}),
    ]
    # Distinct sequences, so deduplication cannot hide a row the flags let through.
    rows = [
        make_oas_row(sequence_alignment_aa=mutate_prefix(heavy_seq, index), cdr3_aa=heavy_cdr3, **flags)
        for index, (_, flags) in enumerate(cases)
    ]
    write_oas_data_unit(raw_dir / "tiny.csv.gz", rows, metadata={"Chain": "Heavy"}, quoted_metadata=True)

    run_prepare_oas(script_path, raw_dir, out_dir, stats_path,
                    extra_args=["--require-complete-vdj"] if require_complete else None)

    expected = {reason: sum(1 for r, _ in cases if r == reason)
                for reason in ("non_productive", "out_of_frame", "stop_codon", "v_frameshift")}
    expected["incomplete_vdj"] = sum(1 for r, _ in cases if r == "incomplete_vdj") if require_complete else 0
    stats = json.loads(stats_path.read_text())
    assert stats["records_seen"] == len(cases)
    assert {reason: stats["drop_reasons"].get(reason, 0) for reason in expected} == expected
    assert stats["records_kept"] == len(cases) - sum(expected.values())

    by_sequence = {r["sequence"]: r for r in load_jsonl_gz(out_dir / "oas_all.jsonl.gz")}
    first = by_sequence[mutate_prefix(heavy_seq, 0)]
    assert (first["productive"], first["vj_in_frame"], first["stop_codon"], first["v_frameshift"],
            first["complete_vdj"]) == (True, True, False, False, True)
    assert by_sequence[mutate_prefix(heavy_seq, 5)]["productive"] is None


def test_prepare_oas_split_is_stable_across_runs(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
    heavy_seq,
    heavy_cdr3,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    rows = [
        make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3),
        make_oas_row(sequence_alignment_aa=heavy_seq[:-1] + "A", cdr3_aa=heavy_cdr3[:-1] + "A"),
    ]
    raw_file = raw_dir / "tiny.csv.gz"
    write_oas_data_unit(raw_file, rows, metadata={"Chain": "Heavy"}, quoted_metadata=True)

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    stats1 = tmp_path / "stats1.json"
    stats2 = tmp_path / "stats2.json"

    run_prepare_oas(script_path, raw_dir, out1, stats1)
    run_prepare_oas(script_path, raw_dir, out2, stats2)

    rows1 = load_jsonl_gz(out1 / "oas_all.jsonl.gz")
    rows2 = load_jsonl_gz(out2 / "oas_all.jsonl.gz")

    split_map_1 = {(r["locus"], r["sequence"]): r["split"] for r in rows1}
    split_map_2 = {(r["locus"], r["sequence"]): r["split"] for r in rows2}

    # Both runs must actually emit the two records, otherwise two empty outputs
    # would compare equal.
    expected_keys = {("IGH", heavy_seq), ("IGH", heavy_seq[:-1] + "A")}
    assert len(rows1) == len(rows2) == 2
    assert set(split_map_1) == set(split_map_2) == expected_keys
    assert set(split_map_1.values()) <= {"train", "val"}
    assert split_map_1 == split_map_2


def test_prepare_oas_chain_balance_alpha_reduces_heavy_bias(
    tmp_path: Path,
    script_path: Path,
    write_oas_data_unit,
    make_oas_row,
    heavy_seq,
    heavy_cdr3,
    light_seq,
    light_cdr3,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    heavy_rows_a = [
        make_oas_row(
            sequence_alignment_aa=mutate_prefix(heavy_seq, idx),
            cdr3_aa=heavy_cdr3,
            locus="H",
        )
        for idx in range(6)
    ]
    heavy_rows_b = [
        make_oas_row(
            sequence_alignment_aa=mutate_prefix(heavy_seq, idx + 6),
            cdr3_aa=heavy_cdr3,
            locus="H",
        )
        for idx in range(6)
    ]
    light_rows = [
        make_oas_row(
            sequence_alignment_aa=mutate_prefix(light_seq, idx),
            cdr3_aa=light_cdr3,
            locus="K",
            d_call="",
        )
        for idx in range(6)
    ]

    write_oas_data_unit(raw_dir / "heavy_a.csv.gz", heavy_rows_a, metadata={"Chain": "Heavy"}, quoted_metadata=True)
    write_oas_data_unit(raw_dir / "heavy_b.csv.gz", heavy_rows_b, metadata={"Chain": "Heavy"}, quoted_metadata=True)
    write_oas_data_unit(raw_dir / "light_a.csv.gz", light_rows, metadata={"Chain": "Light"}, quoted_metadata=True)

    out_alpha0 = tmp_path / "out_alpha0"
    out_alpha1 = tmp_path / "out_alpha1"
    stats_alpha0 = tmp_path / "stats_alpha0.json"
    stats_alpha1 = tmp_path / "stats_alpha1.json"

    common_args = [
        "--sampling-mode", "round_robin",
        "--max-records", "12",
        "--min-heavy", "20",
        "--min-light", "20",
    ]

    run_prepare_oas(
        script_path,
        raw_dir,
        out_alpha0,
        stats_alpha0,
        extra_args=[*common_args, "--chain-balance-alpha", "0.0"],
    )
    run_prepare_oas(
        script_path,
        raw_dir,
        out_alpha1,
        stats_alpha1,
        extra_args=[*common_args, "--chain-balance-alpha", "1.0"],
    )

    stats0 = json.loads(stats_alpha0.read_text())
    stats1 = json.loads(stats_alpha1.read_text())

    assert stats0["records_kept"] == 12
    assert stats1["records_kept"] == 12
    assert stats0["kept_by_locus"]["IGH"] == 8
    assert stats0["kept_by_locus"]["IGK"] == 4
    assert stats1["kept_by_locus"]["IGH"] == 6
    assert stats1["kept_by_locus"]["IGK"] == 6
    assert stats1["allocated_quota_by_locus"]["IGK"] > stats0["allocated_quota_by_locus"]["IGK"]


# --- publication: a run that fails must not damage the previous corpus ------------------------

OAS_OUTPUTS = ("oas_all", "oas_igh", "oas_igk", "oas_igl", "oas_paired")


def load_prepare_oas(script_path: Path):
    spec = importlib.util.spec_from_file_location("prepare_oas_under_test", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_previous_run(out_dir: Path, stats_path: Path) -> dict[Path, bytes]:
    """Sentinel bytes standing in for a previous good corpus and its stats file."""
    out_dir.mkdir()
    previous = {out_dir / f"{name}.jsonl.gz": f"previous {name}".encode() for name in OAS_OUTPUTS}
    previous[stats_path] = b'{"previous": true}'
    for path, content in previous.items():
        path.write_bytes(content)
    return previous


def assert_previous_run_untouched(previous: dict[Path, bytes], out_dir: Path, tmp_path: Path):
    assert {path: path.read_bytes() for path in previous} == previous
    # no staging or backup sibling survives next to a destination
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(
        p.name for p in previous if p.parent == out_dir)
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("stats.json.")] == []


@pytest.mark.parametrize("mode", ["round_robin", "greedy"])
def test_prepare_oas_failed_ingestion_leaves_the_previous_corpus_untouched(
    tmp_path: Path, script_path: Path, mode: str
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "corrupt.csv.gz").write_bytes(b"this is not gzip data")
    out_dir, stats_path = tmp_path / "processed", tmp_path / "stats.json"
    previous = seed_previous_run(out_dir, stats_path)

    result = run_prepare_oas(script_path, raw_dir, out_dir, stats_path,
                             extra_args=["--sampling-mode", mode], check=False)

    assert result.returncode != 0 and "could not be read" in result.stderr
    assert_previous_run_untouched(previous, out_dir, tmp_path)


@pytest.mark.parametrize("mode", ["round_robin", "greedy"])
def test_prepare_oas_counts_a_corrupt_file_once_and_still_publishes_the_rest(
    tmp_path: Path, script_path: Path, write_oas_data_unit, make_oas_row, heavy_seq, heavy_cdr3,
    mode: str,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    write_oas_data_unit(
        raw_dir / "good.csv.gz",
        [make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3)],
        metadata={"Chain": "Heavy"},
    )
    (raw_dir / "corrupt.csv.gz").write_bytes(b"this is not gzip data")
    out_dir, stats_path = tmp_path / "processed", tmp_path / "stats.json"
    previous = seed_previous_run(out_dir, stats_path)

    run_prepare_oas(script_path, raw_dir, out_dir, stats_path, extra_args=["--sampling-mode", mode])

    stats = json.loads(stats_path.read_text())
    # The corrupt file has no kept records, so round_robin never reopens it: only the counting
    # pass sees it, and it must still be counted exactly once as attempted and as failed.
    assert (stats["files_seen"], stats["file_errors"], stats["records_kept"]) == (2, 1, 1)
    assert stats["outputs"]["all"] == str(out_dir / "oas_all.jsonl.gz")
    assert len(load_jsonl_gz(out_dir / "oas_all.jsonl.gz")) == 1
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(
        p.name for p in previous if p.parent == out_dir)


def test_prepare_oas_error_free_filtered_empty_run_still_publishes_empty_outputs(
    tmp_path: Path, script_path: Path, write_oas_data_unit, make_oas_row, heavy_seq, heavy_cdr3
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    write_oas_data_unit(
        raw_dir / "filtered.csv.gz",
        [make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3, stop_codon="T")],
        metadata={"Chain": "Heavy"},
    )
    out_dir, stats_path = tmp_path / "processed", tmp_path / "stats.json"
    seed_previous_run(out_dir, stats_path)

    run_prepare_oas(script_path, raw_dir, out_dir, stats_path)

    stats = json.loads(stats_path.read_text())
    assert (stats["records_kept"], stats["file_errors"], stats["files_seen"]) == (0, 0, 1)
    for name in OAS_OUTPUTS:
        assert load_jsonl_gz(out_dir / f"{name}.jsonl.gz") == []


def test_prepare_oas_exception_while_sampling_removes_staging_and_keeps_outputs(
    tmp_path: Path, script_path: Path, monkeypatch, write_oas_data_unit, make_oas_row, heavy_seq,
    heavy_cdr3,
):
    prepare_oas = load_prepare_oas(script_path)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    write_oas_data_unit(
        raw_dir / "good.csv.gz",
        [make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3)],
        metadata={"Chain": "Heavy"},
    )
    out_dir, stats_path = tmp_path / "processed", tmp_path / "stats.json"
    previous = seed_previous_run(out_dir, stats_path)

    def disk_full(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(prepare_oas, "write_record", disk_full)
    monkeypatch.setattr(sys, "argv", ["prepare_oas.py", "--input-dir", str(raw_dir),
                                      "--output-dir", str(out_dir), "--stats-output", str(stats_path)])
    with pytest.raises(RuntimeError, match="disk full"):
        prepare_oas.main()

    assert_previous_run_untouched(previous, out_dir, tmp_path)


def test_prepare_oas_refuses_a_stats_path_that_is_a_data_destination(
    tmp_path: Path, script_path: Path, write_oas_data_unit, make_oas_row, heavy_seq, heavy_cdr3
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    write_oas_data_unit(
        raw_dir / "good.csv.gz",
        [make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3)],
        metadata={"Chain": "Heavy"},
    )
    out_dir = tmp_path / "processed"

    result = run_prepare_oas(script_path, raw_dir, out_dir, out_dir / "oas_all.jsonl.gz", check=False)

    assert result.returncode == 2 and "data outputs" in result.stderr
    assert not out_dir.exists()  # refused before any writer or directory was created


@pytest.mark.parametrize("case", ["stats_is_a_selected_raw_input", "data_destination_is_a_directory"])
def test_prepare_oas_refuses_unpublishable_destinations_before_doing_any_work(
    tmp_path: Path, script_path: Path, write_oas_data_unit, make_oas_row, heavy_seq, heavy_cdr3,
    case: str,
):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_file = write_oas_data_unit(
        raw_dir / "good.csv.gz",
        [make_oas_row(sequence_alignment_aa=heavy_seq, cdr3_aa=heavy_cdr3)],
        metadata={"Chain": "Heavy"},
    )
    raw_bytes = raw_file.read_bytes()
    out_dir, stats_path = tmp_path / "processed", tmp_path / "stats.json"
    if case == "stats_is_a_selected_raw_input":
        stats_path = raw_file
    else:
        (out_dir / "oas_igh.jsonl.gz").mkdir(parents=True)

    result = run_prepare_oas(script_path, raw_dir, out_dir, stats_path, check=False)

    assert result.returncode == 2
    if case == "stats_is_a_selected_raw_input":
        assert "raw input" in result.stderr and raw_file.read_bytes() == raw_bytes
        assert not out_dir.exists()
    else:
        assert "not a regular file" in result.stderr
        assert [p.name for p in out_dir.iterdir()] == ["oas_igh.jsonl.gz"]  # no staging was created
        assert not stats_path.exists()


def stage_publication(tmp_path: Path, absent: str = "oas_paired"):
    """Six destinations (five data files plus stats); every one but ``absent`` already exists."""
    staged, previous = [], {}
    for name in (*OAS_OUTPUTS, "stats"):
        destination = tmp_path / f"{name}.out"
        if name != absent:
            destination.write_bytes(f"old {name}".encode())
            previous[destination] = destination.read_bytes()
        staging = tmp_path / f"{name}.staged"
        staging.write_bytes(f"new {name}".encode())
        staged.append((staging, destination))
    return staged, previous


def replace_failing_when(real_replace, fails):
    def replace(src, dst):
        if fails(Path(src), Path(dst)):
            raise PermissionError(f"in use: {dst}")
        return real_replace(src, dst)

    return replace


@pytest.mark.parametrize("absent", ["oas_paired", "stats"])
def test_publish_staged_restores_every_destination_when_the_last_replace_fails(
    tmp_path: Path, script_path: Path, monkeypatch, absent: str
):
    """A destination that did not exist before is removed again, whether it was a data file
    that had already been published or the stats file whose own replacement failed."""
    prepare_oas = load_prepare_oas(script_path)
    staged, previous = stage_publication(tmp_path, absent=absent)
    stats_staging = staged[-1][0]
    monkeypatch.setattr(prepare_oas.os, "replace", replace_failing_when(
        prepare_oas.os.replace, lambda src, dst: src == stats_staging))

    with pytest.raises(PermissionError):
        prepare_oas.publish_staged(staged)

    # All five data files had already been replaced when the stats replacement failed.
    assert {path: path.read_bytes() for path in previous} == previous
    assert not (tmp_path / f"{absent}.out").exists()
    # Only the staging file that was never consumed remains; no backup sibling is left behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [p.name for p in previous] + ["stats.staged"])


def test_publish_staged_refuses_a_directory_destination_before_moving_anything(
    tmp_path: Path, script_path: Path
):
    prepare_oas = load_prepare_oas(script_path)
    staged, previous = stage_publication(tmp_path)
    blocked = tmp_path / "oas_igl.out"
    blocked.unlink()
    blocked.mkdir()
    del previous[blocked]

    with pytest.raises(ValueError, match="not a regular file"):
        prepare_oas.publish_staged(staged)

    assert {path: path.read_bytes() for path in previous} == previous and blocked.is_dir()
    # Nothing moved: every staged file is still staged and no backup exists.
    assert all(staging.exists() for staging, _ in staged)
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".bak")]


def test_publish_staged_keeps_and_names_a_backup_it_cannot_restore(
    tmp_path: Path, script_path: Path, monkeypatch
):
    prepare_oas = load_prepare_oas(script_path)
    staged, previous = stage_publication(tmp_path)
    stats_staging, first = staged[-1][0], tmp_path / "oas_all.out"
    monkeypatch.setattr(prepare_oas.os, "replace", replace_failing_when(
        prepare_oas.os.replace,
        lambda src, dst: src == stats_staging or (dst == first and src.name.endswith(".bak"))))

    with pytest.raises(RuntimeError, match="rollback was incomplete") as caught:
        prepare_oas.publish_staged(staged)

    kept = [p for p in tmp_path.iterdir() if p.name.endswith(".bak")]
    assert len(kept) == 1 and kept[0].read_bytes() == b"old oas_all"
    assert str(kept[0]) in str(caught.value)
    assert all(path.read_bytes() == previous[path] for path in previous if path != first)
