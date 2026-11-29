from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow  # noqa: F401  (a required dependency: these tests write real parquet shards)
import pytest

from smallAntibodyGen.data.MLMCollator import OASSequenceDataset


def load_jsonl_gz(path: Path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def read_corpus(path: Path):
    """Rows of a corpus written as gzip (``.gz`` suffix) or plain text (anything else)."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stage_files(output: Path) -> list[str]:
    """Siblings that look like a staging file of ``output`` (everything but ``output`` itself)."""
    return sorted(p.name for p in output.parent.iterdir()
                  if p.name.startswith(output.name) and p != output)


def run_prepare_antibody_antigen(
    script_path: Path,
    input_path: Path,
    output_path: Path,
    extra_args: list[str] | None = None,
):
    cmd = [
        sys.executable,
        str(script_path),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
    ]
    if extra_args:
        cmd.extend(extra_args)

    return subprocess.run(cmd, check=True, capture_output=True, text=True)


@pytest.fixture
def antigen_script_path() -> Path:
    return Path(__file__).resolve().parents[3] / "scripts" / "prepare_antibody_antigen.py"


@pytest.fixture
def write_antibody_antigen_parquet():
    def _write(path: Path, rows: list[dict]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_parquet(path, index=False)
        return path

    return _write


@pytest.fixture
def make_antibody_antigen_row(heavy_seq: str, heavy_cdr3: str, light_seq: str, light_cdr3: str):
    def _make(
        *,
        dataset: str = "asd-test",
        heavy_sequence: str = heavy_seq,
        light_sequence: str = light_seq,
        antigen_sequence: str = "MKTIIALSYIFCLVFADYKDDDDK",
        scfv: bool = False,
        affinity_type: str = "bool",
        affinity: str = "1.0",
        confidence: str = "very_high",
        nanobody: bool | None = False,
        processed_measurement: str = "1.0",
        kd_unit: str | None = None,
        target_name: str = "test_target",
        target_pdb: str = "1abc",
        target_uniprot: str = "P12345",
        source_url: str = "https://example.org/asd",
        heavy_alignment: str | None = None,
        light_alignment: str | None = None,
        heavy_cdr3_override: str | None = None,
        light_cdr3_override: str | None = None,
    ) -> dict:
        return {
            "dataset": dataset,
            "heavy_sequence": heavy_sequence,
            "light_sequence": light_sequence,
            "scfv": scfv,
            "affinity_type": affinity_type,
            "affinity": affinity,
            "antigen_sequence": antigen_sequence,
            "confidence": confidence,
            "nanobody": nanobody,
            "processed_measurement": processed_measurement,
            "kd_unit": kd_unit,
            "metadata": {
                "target_name": target_name,
                "target_pdb": target_pdb,
                "target_uniprot": target_uniprot,
                "source_url": source_url,
                "heavy_riot_numbering": {
                    "sequence_alignment_aa": heavy_alignment or heavy_sequence,
                    "cdr1_aa": "GFTFSSYA",
                    "cdr2_aa": "ISGSGGST",
                    "cdr3_aa": heavy_cdr3_override or heavy_cdr3,
                },
                "light_riot_numbering": {
                    "sequence_alignment_aa": light_alignment or light_sequence,
                    "cdr1_aa": "QDINNYLN",
                    "cdr2_aa": "TSRLHSGV",
                    "cdr3_aa": light_cdr3_override or light_cdr3,
                },
            },
        }

    return _make


@pytest.mark.parametrize("name", ["antibody_antigen.jsonl.gz", "antibody_antigen.jsonl"])
def test_prepare_antibody_antigen_prefers_alignment_and_computes_hcdr3_span(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
    name: str,
):
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / name
    # A file a user left at the old fixed staging name is neither opened nor deleted.
    legacy = out_path.with_name(name + ".tmp")
    legacy.parent.mkdir()
    legacy.write_bytes(b"legacy sentinel")

    aligned_heavy = (
        "QVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRF"
        "TISRDNSKNTLYLQMNSLRAEDTAVYYCAKNDILVGYSAFDYWGQGTLVTVSS"
    )
    row = make_antibody_antigen_row(
        heavy_sequence="MKKLL" + aligned_heavy + "HHHHHH",
        heavy_alignment=aligned_heavy,
    )
    write_antibody_antigen_parquet(raw_dir / "part-00000.parquet", [row])

    run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path)
    rows = read_corpus(out_path)
    assert len(rows) == 1

    rec = rows[0]
    assert rec["sequence_heavy"] == aligned_heavy
    assert rec["heavy_sequence_source"] == "metadata_sequence_alignment_aa"
    assert rec["cdr3_aa_heavy"] == "AKNDILVGYSAFDY"
    assert rec["cdr3_start_aa_heavy"] is not None
    assert rec["cdr3_end_aa_heavy"] is not None
    assert rec["sequence_heavy"][rec["cdr3_start_aa_heavy"]:rec["cdr3_end_aa_heavy"]] == rec["cdr3_aa_heavy"]

    # Gzip exactly when the final name says so, and the real reader agrees with the suffix.
    assert (out_path.read_bytes()[:2] == b"\x1f\x8b") == name.endswith(".gz")
    dataset = OASSequenceDataset(out_path, split=rec["split"])
    assert [r.sequence_heavy for r in dataset.records] == [aligned_heavy]
    assert legacy.read_bytes() == b"legacy sentinel"
    assert stage_files(out_path) == [legacy.name]


def test_prepare_antibody_antigen_supports_heavy_only_nanobody_records(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    row = make_antibody_antigen_row(
        light_sequence="",
        nanobody=True,
        target_uniprot="",
        target_pdb="5ovw",
    )
    row["metadata"]["light_riot_numbering"] = {
        "sequence_alignment_aa": None,
        "cdr1_aa": None,
        "cdr2_aa": None,
        "cdr3_aa": None,
    }
    write_antibody_antigen_parquet(raw_dir / "part-00000.parquet", [row])

    run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path)
    rows = load_jsonl_gz(out_path)
    assert len(rows) == 1

    rec = rows[0]
    assert rec["is_paired"] is False
    assert rec["is_nanobody"] is True
    assert rec["sequence_light"] is None
    assert rec["cdr3_aa_light"] is None


def test_numeric_nanobody_and_scfv_flags_are_read_whatever_the_parquet_dtype(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    """Real 0 / 1 are booleans in an int, bool or nullable-float column; nothing else is."""
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    def row(antigen_tail: str, nanobody, scfv) -> dict:
        record = make_antibody_antigen_row(antigen_sequence="ACDEFGHIKLMNPQRSTVW" + antigen_tail)
        record["nanobody"], record["scfv"] = nanobody, scfv
        return record

    # One shard per dtype: a single DataFrame would coerce the columns to a common type.
    write_antibody_antigen_parquet(raw_dir / "a_int.parquet", [row("A", 1, 0)])
    write_antibody_antigen_parquet(raw_dir / "b_bool.parquet", [row("C", True, False)])
    write_antibody_antigen_parquet(raw_dir / "c_float.parquet", [
        row("D", 1.0, None), row("E", None, 1.0),
        row("F", float("nan"), 0.0), row("G", 2.0, float("inf")),
    ])
    # The same triple as a_int, spelled as floats: equivalent supervision, so it collapses.
    write_antibody_antigen_parquet(raw_dir / "d_duplicate.parquet", [row("A", 1.0, 0.0)])

    result = run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path)
    flags = {r["record_id"]: (r["is_nanobody"], r["scfv"]) for r in load_jsonl_gz(out_path)}
    assert flags == {
        "a_int.parquet:0": (True, False),
        "b_bool.parquet:0": (True, False),
        "c_float.parquet:0": (True, False),
        "c_float.parquet:1": (False, True),
        "c_float.parquet:2": (False, False),
        "c_float.parquet:3": (False, False),
    }
    assert "records_kept:        6" in result.stdout
    assert "duplicates_dropped:  1" in result.stdout
    assert "nanobody_records:    3" in result.stdout
    assert "label_conflicts:     0" in result.stdout


def test_prepare_antibody_antigen_dedupes_exact_triples(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    row = make_antibody_antigen_row()
    duplicate = make_antibody_antigen_row()
    distinct = make_antibody_antigen_row(antigen_sequence="ACDEFGHIKLMNPQRSTVWY")
    write_antibody_antigen_parquet(raw_dir / "part-00000.parquet", [row, duplicate, distinct])

    result = run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path)
    rows = load_jsonl_gz(out_path)

    assert len(rows) == 2
    assert "duplicates_dropped:  1" in result.stdout


def test_prepare_antibody_antigen_uses_target_aware_split_keys(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    row_a = make_antibody_antigen_row(
        heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKNDILVGYSAFDYWGQGTLVTVSS",
        target_uniprot="P99999",
        target_pdb="",
        target_name="same_target",
    )
    row_b = make_antibody_antigen_row(
        heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNARNTVYLQMNSLKPEDTAVYYCAKNDILVGYSAFDYWGQGTQVTVSS",
        target_uniprot="P99999",
        target_pdb="",
        target_name="same_target",
        antigen_sequence="MNNNKQQQQQQQQQQQQQQQ",
    )
    write_antibody_antigen_parquet(raw_dir / "part-00000.parquet", [row_a, row_b])

    run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path)
    rows = load_jsonl_gz(out_path)

    assert len(rows) == 2
    assert rows[0]["target_key"] == "uniprot:p99999"
    assert rows[1]["target_key"] == "uniprot:p99999"
    assert rows[0]["split"] == rows[1]["split"]


def test_prepare_antibody_antigen_only_assigns_binder_label_for_bool_rows(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    bool_row = make_antibody_antigen_row(affinity_type="bool", processed_measurement="0.0")
    kd_row = make_antibody_antigen_row(
        affinity_type="kd",
        kd_unit="M",
        processed_measurement="1e-9",
        antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
        target_uniprot="Q11111",
        target_pdb="",
    )
    write_antibody_antigen_parquet(raw_dir / "part-00000.parquet", [bool_row, kd_row])

    run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path)
    rows = load_jsonl_gz(out_path)

    assert len(rows) == 2
    by_type = {row["affinity_type"]: row for row in rows}
    assert by_type["bool"]["binder_label"] == 0
    assert by_type["kd"]["binder_label"] is None
    assert by_type["bool"]["is_strong_binder"] is False
    assert by_type["kd"]["is_strong_binder"] is True


def test_prepare_antibody_antigen_marks_requested_strong_binder_categories(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    bool_positive = make_antibody_antigen_row(
        affinity_type="bool",
        processed_measurement="1.0",
    )
    fuzzy_high = make_antibody_antigen_row(
        affinity_type="fuzzy",
        affinity="h",
        processed_measurement="h",
        antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
        target_uniprot="Q11111",
        target_pdb="",
    )
    fuzzy_mid = make_antibody_antigen_row(
        affinity_type="fuzzy",
        affinity="m",
        processed_measurement="m",
        antigen_sequence="MNNNKQQQQQQQQQQQQQQQ",
        target_uniprot="Q22222",
        target_pdb="",
    )
    kd_strong = make_antibody_antigen_row(
        affinity_type="kd",
        kd_unit="M",
        processed_measurement="1e-10",
        antigen_sequence="GGGGGGGGGGGGGGGGGGGG",
        target_uniprot="Q33333",
        target_pdb="",
    )
    kd_weak = make_antibody_antigen_row(
        affinity_type="kd",
        kd_unit="M",
        processed_measurement="1e-8",
        antigen_sequence="TTTTTTTTTTTTTTTTTTTT",
        target_uniprot="Q44444",
        target_pdb="",
    )
    neg_log_kd_strong = make_antibody_antigen_row(
        affinity_type="-log KD",
        processed_measurement="9.5",
        antigen_sequence="VVVVVVVVVVVVVVVVVVVV",
        target_uniprot="Q55555",
        target_pdb="",
    )
    neg_log_kd_weak = make_antibody_antigen_row(
        affinity_type="-log KD",
        processed_measurement="8.5",
        antigen_sequence="YYYYYYYYYYYYYYYYYYYY",
        target_uniprot="Q66666",
        target_pdb="",
    )
    write_antibody_antigen_parquet(
        raw_dir / "part-00000.parquet",
        [bool_positive, fuzzy_high, fuzzy_mid, kd_strong, kd_weak, neg_log_kd_strong, neg_log_kd_weak],
    )

    run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path)
    rows = load_jsonl_gz(out_path)

    assert len(rows) == 7
    by_type_and_measurement = {
        (row["affinity_type"], row["processed_measurement_raw"]): row
        for row in rows
    }
    assert by_type_and_measurement[("bool", "1.0")]["is_strong_binder"] is True
    assert by_type_and_measurement[("fuzzy", "h")]["is_strong_binder"] is True
    assert by_type_and_measurement[("fuzzy", "m")]["is_strong_binder"] is False
    assert by_type_and_measurement[("kd", "1e-10")]["is_strong_binder"] is True
    assert by_type_and_measurement[("kd", "1e-8")]["is_strong_binder"] is False
    assert by_type_and_measurement[("-log KD", "9.5")]["is_strong_binder"] is True
    assert by_type_and_measurement[("-log KD", "8.5")]["is_strong_binder"] is False


def test_prepare_antibody_antigen_filters_by_confidence_and_antigen_length(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    raw_dir = tmp_path / "raw"
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    keep_row = make_antibody_antigen_row(confidence="high")
    low_conf_row = make_antibody_antigen_row(
        confidence="medium",
        antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
        target_uniprot="Q22222",
        target_pdb="",
    )
    long_antigen_row = make_antibody_antigen_row(
        confidence="high",
        antigen_sequence="A" * 3000,
        target_uniprot="Q33333",
        target_pdb="",
    )
    write_antibody_antigen_parquet(raw_dir / "part-00000.parquet", [keep_row, low_conf_row, long_antigen_row])

    result = run_prepare_antibody_antigen(
        antigen_script_path,
        raw_dir,
        out_path,
        extra_args=["--max-antigen", "2048", "--allowed-confidence", "high,very_high"],
    )
    rows = load_jsonl_gz(out_path)

    assert len(rows) == 1
    assert rows[0]["confidence"] == "high"
    assert "confidence_filtered" in result.stdout
    assert "antigen_length_out_of_range" in result.stdout


def _nanomolar_kd_rows(make_row, n: int = 60) -> list[dict]:
    # n DISTINCT kd rows whose measurements are nanomolar (median 50 nM), so no
    # row clears the <=1.0 nM strong bar. This is valid weak-only data, not
    # evidence of a unit error. Rows are distinct modeling triples.
    aa = "ACDEFGHIKLMNPQRSTVWY"
    return [
        make_row(
            affinity_type="kd",
            kd_unit="nM",
            affinity="50.0",
            processed_measurement="50.0",
            antigen_sequence="MKTIIALSYIFCLVFADYKDD" + aa[i // 20] + aa[i % 20],
        )
        for i in range(n)
    ]


def test_strict_units_refuses_undeclared_kd_without_replacing_output(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
):
    raw_dir = tmp_path / "raw"
    rows = _nanomolar_kd_rows(make_antibody_antigen_row, n=1)    # the first row already fails
    for row in rows:
        row.pop("kd_unit")
    write_antibody_antigen_parquet(
        raw_dir / "shard-0.parquet", rows
    )
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"
    out_path.parent.mkdir()
    out_path.write_bytes(b"previous corpus")

    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        run_prepare_antibody_antigen(
            antigen_script_path, raw_dir, out_path, ["--strict-units"]
        )

    assert "no declared processed-measurement unit" in excinfo.value.stderr
    assert out_path.read_bytes() == b"previous corpus"
    assert stage_files(out_path) == []


@pytest.mark.parametrize("extra_args", [[], ["--strict-units"]])
def test_declared_weak_kd_corpus_commits_without_a_strong_binder_requirement(
    tmp_path: Path,
    antigen_script_path: Path,
    write_antibody_antigen_parquet,
    make_antibody_antigen_row,
    extra_args,
):
    raw_dir = tmp_path / "raw"
    write_antibody_antigen_parquet(
        raw_dir / "shard-0.parquet", _nanomolar_kd_rows(make_antibody_antigen_row)
    )
    out_path = tmp_path / "processed" / "antibody_antigen.jsonl.gz"

    result = run_prepare_antibody_antigen(antigen_script_path, raw_dir, out_path, extra_args)

    assert "WARNING" not in result.stdout
    assert out_path.exists()
    rows = load_jsonl_gz(out_path)
    assert len(rows) == 60
    assert all(not row["is_strong_binder"] for row in rows)
    assert all(row["kd_unit_policy"] == "explicit-row-v1" for row in rows)
    # The staging file (a uniquely named sibling) must not survive a successful run.
    assert stage_files(out_path) == []
    assert [p.name for p in out_path.parent.iterdir()] == [out_path.name]


@pytest.mark.parametrize("mode,policy,unit,strong", [
    ("row", "explicit-row-v1", "nM", True),
    ("mapping", "explicit-dataset-v1", "nM", True),
    ("legacy", "legacy-magnitude-v1", "M", False),
])
def test_kd_unit_resolution_is_explicit_and_recorded(
    tmp_path, antigen_script_path, write_antibody_antigen_parquet,
    make_antibody_antigen_row, mode, policy, unit, strong,
):
    row = make_antibody_antigen_row(affinity_type="kd", processed_measurement="0.0005")
    extra = []
    if mode == "row":
        row["kd_unit"] = "nM"
    elif mode == "mapping":
        mapping = tmp_path / "units.json"
        mapping.write_text(json.dumps({row["dataset"]: "nM"}), encoding="utf-8")
        extra = ["--kd-units-json", str(mapping)]
    else:
        extra = ["--legacy-kd-unit-heuristic"]
    source = write_antibody_antigen_parquet(tmp_path / "raw.parquet", [row])
    output = tmp_path / "result.jsonl.gz"
    run_prepare_antibody_antigen(antigen_script_path, source, output, extra)
    result, = load_jsonl_gz(output)
    assert result["kd_unit"] == unit and result["kd_unit_policy"] == policy
    assert result["is_strong_binder"] is strong


@pytest.mark.parametrize("mode", ["undeclared", "conflicting", "unsupported", "legacy-unsupported"])
def test_invalid_kd_units_are_fatal_not_row_skips(
    tmp_path, antigen_script_path, write_antibody_antigen_parquet, make_antibody_antigen_row, mode,
):
    valid = make_antibody_antigen_row()
    invalid = make_antibody_antigen_row(affinity_type="kd", processed_measurement="1.0",
                                      antigen_sequence="ACDEFGHIKLMNPQRSTVWY")
    extra = []
    if mode == "conflicting":
        invalid["kd_unit"] = "nM"
        mapping = tmp_path / "units.json"
        mapping.write_text(json.dumps({invalid["dataset"]: "M"}), encoding="utf-8")
        extra = ["--kd-units-json", str(mapping)]
    elif mode.endswith("unsupported"):
        invalid["kd_unit"] = "mM"
        if mode.startswith("legacy"):
            extra = ["--legacy-kd-unit-heuristic"]
    source = write_antibody_antigen_parquet(tmp_path / "raw.parquet", [valid, invalid])
    output = tmp_path / "result.jsonl.gz"
    output.write_bytes(b"previous dataset")
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_prepare_antibody_antigen(antigen_script_path, source, output, extra)
    assert "raw.parquet:1" in error.value.stderr
    assert invalid["dataset"] in error.value.stderr
    assert output.read_bytes() == b"previous dataset"
    assert stage_files(output) == []


def test_strict_and_legacy_unit_flags_are_incompatible(tmp_path, antigen_script_path):
    source = tmp_path / "raw.parquet"                  # never created or read: argparse rejects the flags first
    output = tmp_path / "result.jsonl.gz"
    with pytest.raises(subprocess.CalledProcessError, match="returned non-zero") as error:
        run_prepare_antibody_antigen(antigen_script_path, source, output,
                                     ["--strict-units", "--legacy-kd-unit-heuristic"])
    assert "cannot be combined" in error.value.stderr
    assert not output.exists()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ["numeric", "boolean", "nanobody_flag"])
def test_conflicting_duplicates_cannot_replace_output(
    tmp_path, antigen_script_path, write_antibody_antigen_parquet, make_antibody_antigen_row,
    reverse, kind,
):
    if kind == "numeric":
        rows = [make_antibody_antigen_row(affinity_type="kd", kd_unit="M", processed_measurement=v)
                for v in ("1e-10", "9e-10")]
    elif kind == "nanobody_flag":
        # A float column: 1.0 is a nanobody and 0.0 is not, so the duplicate is a real conflict.
        rows = [make_antibody_antigen_row(nanobody=v) for v in (1.0, 0.0)]
    else:
        rows = [make_antibody_antigen_row(processed_measurement=v) for v in ("0", "1")]
    if reverse:
        rows.reverse()
    source = write_antibody_antigen_parquet(tmp_path / "raw.parquet", rows)
    output = tmp_path / "result.jsonl.gz"
    output.write_bytes(b"previous dataset")
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_prepare_antibody_antigen(antigen_script_path, source, output)
    assert "conflicting supervision" in error.value.stderr
    assert "raw.parquet:0" in error.value.stderr and "raw.parquet:1" in error.value.stderr
    assert output.read_bytes() == b"previous dataset"
    assert stage_files(output) == []


@pytest.mark.parametrize("index_kind", ["string", "duplicate", "multi"])
def test_parquet_indices_do_not_define_record_positions(
    tmp_path, antigen_script_path, make_antibody_antigen_row, index_kind,
):
    rows = [make_antibody_antigen_row(),
            make_antibody_antigen_row(antigen_sequence="ACDEFGHIKLMNPQRSTVWY")]
    if index_kind == "string":
        index = pd.Index(["source-A", "source-B"])
    elif index_kind == "duplicate":
        index = pd.Index([100, 100])
    else:
        index = pd.MultiIndex.from_tuples([("source-A", 7), ("source-B", 12)])
    source, output = tmp_path / "indexed.parquet", tmp_path / "result.jsonl.gz"
    pd.DataFrame(rows, index=index).to_parquet(source, index=True)
    run_prepare_antibody_antigen(antigen_script_path, source, output)
    assert [r["record_id"] for r in load_jsonl_gz(output)] == ["indexed.parquet:0", "indexed.parquet:1"]


@pytest.mark.parametrize("kind", ["all-error", "mixed-filter-error", "unreadable"])
def test_zero_output_with_processing_errors_preserves_destination(
    tmp_path, antigen_script_path, write_antibody_antigen_parquet, make_antibody_antigen_row, kind,
):
    source, output = tmp_path / "raw.parquet", tmp_path / "result.jsonl.gz"
    if kind == "unreadable":
        source.write_bytes(b"not parquet")
    else:
        invalid = make_antibody_antigen_row()
        # Arrow preserves an array-valued field; sequence coercion rejects it.
        invalid["heavy_sequence"] = ["EVQ", "LVV"]
        rows = [invalid]
        if kind == "mixed-filter-error":
            filtered = make_antibody_antigen_row()
            filtered["heavy_sequence"] = None
            filtered["metadata"]["heavy_riot_numbering"]["sequence_alignment_aa"] = ""
            rows.append(filtered)
        write_antibody_antigen_parquet(source, rows)
    output.write_bytes(b"previous dataset")
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_prepare_antibody_antigen(antigen_script_path, source, output)
    assert "No records produced; processing errors occurred" in error.value.stderr
    assert "staged at" not in error.value.stderr
    assert output.read_bytes() == b"previous dataset"
    assert stage_files(output) == []


@pytest.mark.parametrize("kind", ["filtered", "empty"])
def test_intentional_zero_output_is_allowed(
    tmp_path, antigen_script_path, write_antibody_antigen_parquet, make_antibody_antigen_row, kind,
):
    rows = [make_antibody_antigen_row(confidence="low")] if kind == "filtered" else []
    source = write_antibody_antigen_parquet(tmp_path / "raw.parquet", rows)
    output = tmp_path / "result.jsonl.gz"
    result = run_prepare_antibody_antigen(antigen_script_path, source, output)
    assert "empty_output:" in result.stdout
    assert load_jsonl_gz(output) == []


# --- the output may not be a file this run reads; a failed publication leaves no stage ---------

@pytest.mark.parametrize("role", ["shard", "kd-units-json"])
def test_output_that_is_an_input_is_refused_and_every_input_keeps_its_bytes(
    tmp_path, antigen_script_path, write_antibody_antigen_parquet, make_antibody_antigen_row, role,
):
    shard = write_antibody_antigen_parquet(
        tmp_path / "raw" / "part-00000.parquet", [make_antibody_antigen_row()])
    units = tmp_path / "units.json"
    units.write_text(json.dumps({"asd-test": "nM"}), encoding="utf-8")
    output = {"shard": shard, "kd-units-json": units}[role]
    before = {path: path.read_bytes() for path in (shard, units)}

    with pytest.raises(subprocess.CalledProcessError) as error:
        run_prepare_antibody_antigen(
            antigen_script_path, shard.parent, output, ["--kd-units-json", str(units)])

    assert "same file as input" in error.value.stderr
    assert {path: path.read_bytes() for path in before} == before
    assert not list(tmp_path.rglob("*.tmp"))


def load_prepare_antibody_antigen(script_path: Path):
    spec = importlib.util.spec_from_file_location("prepare_antibody_antigen_under_test", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("failure", ["gzip-open", "identity-pass", "write", "close", "replace"])
def test_a_failed_publication_keeps_the_old_output_and_leaves_no_owned_stage(
    tmp_path, antigen_script_path, write_antibody_antigen_parquet, make_antibody_antigen_row,
    monkeypatch, failure,
):
    module = load_prepare_antibody_antigen(antigen_script_path)
    source = write_antibody_antigen_parquet(
        tmp_path / "raw" / "part-00000.parquet", [make_antibody_antigen_row()])
    output = tmp_path / "processed" / "corpus.jsonl.gz"
    legacy = output.with_name(output.name + ".tmp")
    output.parent.mkdir()
    output.write_bytes(b"previous corpus")
    legacy.write_bytes(b"legacy sentinel")

    def raises(error):
        def fail(*args, **kwargs):
            raise error
        return fail

    real_close = module.JsonlGzWriter.close

    def close_then_fail(self):
        real_close(self)        # really closed, so the stage is deletable; the failure is the report
        raise OSError("close failed")

    target, attribute, replacement, message = {
        "gzip-open": (module.gzip, "open", raises(OSError("header write failed")), "header write failed"),
        "identity-pass": (module, "build_target_identity_index",
                          raises(RuntimeError("identity pass failed")), "identity pass failed"),
        # An output OSError is not a bad row: it must stop the run, not become a row error.
        "write": (module.JsonlGzWriter, "write", raises(OSError("disk full")), "disk full"),
        "close": (module.JsonlGzWriter, "close", close_then_fail, "close failed"),
        "replace": (module.os, "replace", raises(PermissionError("in use")), "in use"),
    }[failure]
    monkeypatch.setattr(target, attribute, replacement)
    monkeypatch.setattr(sys, "argv", ["prepare_antibody_antigen.py", "--input", str(source),
                                      "--output", str(output)])

    with pytest.raises(Exception, match=message):
        module.main()

    assert output.read_bytes() == b"previous corpus"
    assert legacy.read_bytes() == b"legacy sentinel"
    assert sorted(p.name for p in output.parent.iterdir()) == sorted([output.name, legacy.name])
