"""Independent, small fixtures for dataset and source-integrity contracts."""
from dataclasses import replace
import hashlib
import io
from pathlib import Path
import random

import numpy as np
import pytest

from smallAntibodyGen import ancestor_quarantine as quarantine, target_identity
from smallAntibodyGen.benchmarks import provenance
from smallAntibodyGen.entity_resolution import conformance
from smallAntibodyGen.experiments import her2_nf_proximity as proximity, her2_routes_dplm_pins as pins


def pin_fixture():
    # Git's published well-known blob ID for "hello\n"; SHA-256 uses ordinary bytes.
    contents = b"hello\n"
    return {"repo": "test/fixture", "revision": "ab" * 20, "logical_dir": "models/fixture",
            "architecture": {}, "files": {
                name: {"bytes": 6, "sha256": hashlib.sha256(contents).hexdigest(),
                       "git_blob_sha1": "ce013625030ba8dba906f756967f9e9ca394464a"}
                for name in pins.FILES}}


def test_valid_pin_file_roundtrip_via_fetch_verify_and_manifest(tmp_path):
    entry = pin_fixture()
    doc = {"schema": pins.PINS_SCHEMA, "variants": {"tiny": entry}}
    result = pins.fetch_variant(tmp_path, entry, opener=lambda _: io.BytesIO(b"hello\n"), chunk=2)
    assert [Path(row["path"]).read_bytes() for row in result["files"]] == [b"hello\n"] * 3
    assert pins.verification_report(tmp_path / "models" / "fixture", entry)["ok"]
    manifest = pins.build_manifest(tmp_path, doc, ["tiny"])
    assert [row["path"] for row in manifest["files"]] == [
        "models/fixture/config.json", "models/fixture/pytorch_model.bin", "models/fixture/vocab.txt"]


@pytest.mark.parametrize(("field", "value"), [
    ("bytes", True), ("sha256", "x" * 64), ("sha256", "a" * 40), ("git_blob_sha1", "a" * 64)])
def test_pin_schema_checks_digest_algorithm_alphabet_and_size(field, value):
    entry = pin_fixture()
    entry["files"]["config.json"][field] = value
    doc = {"schema": pins.PINS_SCHEMA, "variants": {"tiny": entry}}
    with pytest.raises(ValueError):
        pins.validate_pins(doc)


def test_direct_report_and_fetch_validate_pins_before_io(tmp_path):
    entry = pin_fixture()
    entry["files"]["config.json"] = {"bytes": 6}
    report = pins.verification_report(tmp_path, entry)
    assert not report["ok"] and "pins no digest" in report["problems"][0]
    with pytest.raises(ValueError, match="pins no digest"):
        pins.fetch_variant(tmp_path, entry, opener=lambda _: pytest.fail("invalid pin reached network"))
    assert not list(tmp_path.iterdir())


def test_portable_manifest_names_and_complete_hex_revisions():
    entry = pin_fixture()
    doc = {"schema": pins.PINS_SCHEMA, "variants": {"tiny": entry}}
    entry["revision"] = "x" * 40
    with pytest.raises(ValueError, match="full commit id"):
        pins.validate_pins(doc)
    entry["revision"] = "a" * 40
    for label in ("Z:/fixture", "Z:fixture"):
        entry["logical_dir"] = label
        with pytest.raises(ValueError):
            pins.validate_pins(doc)
        with pytest.raises(provenance.ManifestValidationError):
            provenance.FileEntry(label, 0, "a" * 64)


def test_interrupted_transfer_leaves_no_partial_and_can_be_retried(tmp_path):
    class Interrupted(io.BytesIO):
        def read(self, size):
            if self.tell():
                raise OSError("simulated transport interruption")
            return super().read(size)

    entry = pin_fixture()
    with pytest.raises(OSError, match="interruption"):
        pins.fetch_variant(tmp_path, entry, opener=lambda _: Interrupted(b"hello\n"), chunk=3)
    assert not list((tmp_path / "models" / "fixture").iterdir())
    pins.fetch_variant(tmp_path, entry, opener=lambda _: io.BytesIO(b"hello\n"))


def test_each_authoritative_manifest_checks_current_bytes_once(tmp_path, monkeypatch):
    entry = pin_fixture()
    folder = tmp_path / entry["logical_dir"]
    folder.mkdir(parents=True)
    for name in pins.FILES:
        (folder / name).write_bytes(b"hello\n")
    del entry["files"]["vocab.txt"]["sha256"]  # Still needs a SHA-256 in the freeze.
    assert pins.verify_variant_files(folder, entry)["ok"]
    reads = []
    open_file = Path.open

    def traced_open(path, *args, **kwargs):
        if path.parent == folder and args == ("rb",):
            reads.append(path.name)
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", traced_open)
    assert pins.verify_variant_files(folder, entry)["ok"]
    assert sorted(reads) == sorted(pins.FILES)
    reads.clear()
    doc = {"schema": pins.PINS_SCHEMA, "variants": {"tiny": entry}}
    manifest = pins.build_manifest(tmp_path, doc, ["tiny"])
    assert sorted(reads) == sorted(pins.FILES)
    assert {row["sha256"] for row in manifest["files"]} == {hashlib.sha256(b"hello\n").hexdigest()}


def test_resume_after_first_file_verifies_it_and_fetches_only_remaining_files(tmp_path):
    entry = pin_fixture()
    folder = tmp_path / entry["logical_dir"]
    def interrupted(url):
        if url.endswith("config.json"):
            return io.BytesIO(b"hello\n")
        raise OSError("interrupted after first file")

    with pytest.raises(OSError, match="after first file"):
        pins.fetch_variant(tmp_path, entry, opener=interrupted)
    assert [p.name for p in folder.iterdir()] == ["config.json"]
    requested = []

    def resume(url):
        requested.append(url.rsplit("/", 1)[-1])
        return io.BytesIO(b"hello\n")

    result = pins.fetch_variant(tmp_path, entry, opener=resume)
    assert requested == ["vocab.txt", "pytorch_model.bin"]
    assert [row["file"] for row in result["files"]] == list(pins.FILES)
    with pytest.raises(ValueError, match="already exists"):
        pins.fetch_variant(tmp_path, entry, opener=lambda _: pytest.fail("download started"))
    # An unrelated pre-existing file must be rejected before downloading anything.
    other = tmp_path / "another-root"
    incomplete = other / entry["logical_dir"]
    incomplete.mkdir(parents=True)
    (incomplete / "vocab.txt").write_bytes(b"other!")
    with pytest.raises(ValueError, match="Existing vocab.txt cannot be reused"):
        pins.fetch_variant(other, entry, opener=lambda _: pytest.fail("download started"))


def test_verifier_requires_each_resolved_file_inside_variant_directory(tmp_path, monkeypatch):
    entry = pin_fixture()
    folder = tmp_path / "model"
    folder.mkdir()
    for name in pins.FILES:
        (folder / name).write_bytes(b"hello\n")
    # Simulate a redirect at the filesystem boundary without requiring OS symlink privileges.
    resolve = Path.resolve
    def resolved_location(path, *args, **kwargs):
        if path == folder / "config.json":
            return tmp_path / "other" / "config.json"
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolved_location)
    report = pins.verification_report(folder, entry)
    assert not report["ok"] and report["problems"] == ["config.json: outside the variant directory"]


def test_manifest_constructor_parser_and_verifier_share_calendar_and_file_contract(tmp_path):
    entry = provenance.FileEntry("source", 0, hashlib.sha256(b"").hexdigest())
    (tmp_path / "source").write_bytes(b"")
    direct = provenance.SourceManifest("example", "v1", "https://example.invalid", "test",
                                       "2024-02-29", (entry,))
    raw = {"schema_version": provenance.SCHEMA_VERSION, "dataset_name": "example",
           "release_version": "v1", "source_url": direct.source_url, "license": "test",
           "retrieval_date": "2024-02-29", "files": [entry.to_json_dict()],
           "candidate_source_url": None, "candidate_source_url_verified": False,
           "plan_assertions": [], "owner_decisions": [], "notes": ""}
    assert provenance.validate_source_manifest(raw) == direct
    assert provenance.verify_manifest_files(direct, tmp_path) == ()
    for value in ("2025-02-29", "2024-02-31", "2024-02-29\n"):
        with pytest.raises(provenance.ManifestValidationError, match="retrieval_date"):
            provenance.validate_source_manifest(dict(raw, retrieval_date=value))
        with pytest.raises(provenance.ManifestValidationError, match="retrieval_date"):
            replace(direct, retrieval_date=value)
    with pytest.raises(provenance.ManifestValidationError, match="at least one"):
        replace(direct, files=())
    with pytest.raises(ValueError):
        provenance.dumps_manifest({"value": float("nan")})


def test_ancestor_stage_must_survive_serialization_and_join():
    contact = quarantine.Contact(key="query")
    contact.note("stage1", "selection", 0.9)
    contact.note_heavy("stage2", "train")
    assert quarantine.merge_contacts([[contact]])["query"].stages() == {"stage1_selection", "stage2_train"}
    unclassified = quarantine.Contact(key="unclassified")
    with pytest.raises(ValueError, match="stage/split"):
        unclassified.note("upstream", "train", 0.95)
    with pytest.raises(ValueError, match="stage/split"):
        unclassified.note_heavy("stage1", "test")
    assert not unclassified.contacted


def test_scope_specific_exposure_downgrade_for_each_unsupported_stage():
    assert conformance.reduce_claim("closed-book unseen-entity", []) == ("closed-book unseen-entity", ())
    for channel in ("upstream_uniref50_exposure", "midtraining_decontaminated"):
        assert conformance.reduce_claim("closed-book unseen-entity", [channel]) == ("descriptive-only", ())


def test_certificate_distinguishes_a_near_panel_from_a_shared_row():
    train = np.full((1, 10), 2, dtype=np.uint8)
    val = np.array([[0] * 10, [1] + [0] * 9, [1] * 10], dtype=np.uint8)
    populations = {name: np.array([0]) for name in ("purge_rows", "match_rows", "t0_rows")}
    args = dict(train_frame={"class": ["high"]}, train_index=train, val_frame={},
                val_index=val, populations=populations, evaluation_rows=[0], radius=1)
    safe = proximity.neighbour_certificate(**args, calibration_rows=[2])
    assert safe["violations"]["calibration_rows_within_radius_of_E"] == 0
    with pytest.raises(ValueError, match="calibration row within radius 1"):
        proximity.neighbour_certificate(**args, calibration_rows=[1])


def test_method_specific_refusals_count_only_name_edges():
    # A/B and B/C share 85 of 100 residues, A/C only 70. No names were supplied.
    rng = random.Random(84)
    sequence = "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=130))
    stats = target_identity.resolve_target_identity([
        {"antigen_sequence": sequence[start:start + 100]} for start in (0, 15, 30)
    ]).stats()
    assert stats["target_family_merges_refused"] >= 1
    assert stats["edge_counts"]["E7_name_merges_refused"] == 0


def test_recognised_linker_signatures_do_not_enter_scored_evaluation():
    for linker in ("GGGGS" * 3, "GSTSGSGKPGSGEGSTKG"):
        row = {"antigen_sequence": "ADKRV" * 6 + linker + "TFCPM" * 6}
        resolution = target_identity.resolve_target_identity([row])
        assert resolution.is_composite(row) and resolution.test_ineligible(row)
