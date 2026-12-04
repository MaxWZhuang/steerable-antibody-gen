"""Behavior tests for the independent HF ``EsmForMaskedLM`` DPLM parity reference (FIX-09).

Uses a tiny 2-layer synthetic pinned DPLM checkpoint in the released layout (including
fp16-rounded per-layer ``inv_freq`` buffers, unused contact head, and unused absolute
``position_embeddings``). No network access and no pretrained weights are used.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.models import dplm_policy as dplm
from smallAntibodyGen.policies import dplm_hf_reference as hf_ref
from smallAntibodyGen.policies import parity

from test_dplm_policy import fp16_layout, tiny_config, write_variant

H, L = serial.HEAVY, serial.LIGHT
TOLERANCE = {"hidden": 1e-4, "logits": 1e-3}
RATIONALE = "Tiny fp32 forward against independent transformers EsmForMaskedLM on CPU; tight bounds catch arithmetic drift."


def _tiny_constructs():
    return [
        serial.Construct("QVQLVESGGGLVQ", "DIQMTQSPSSLSA",
                         tuple([(H, i) for i in range(3, 9)] + [(L, 2), (L, 3)]),
                         source="synthetic", record_id="paired-long"),
        serial.Construct("QVQLQESGPG", "EIVLTQSPG",
                         ((H, 2), (H, 3), (H, 4), (L, 1)),
                         source="synthetic", record_id="paired-short"),
        serial.Construct("EVQLVESGGGLVQPG", "",
                         ((H, 4), (H, 5), (H, 6), (H, 7), (H, 8)),
                         source="synthetic", record_id="heavy-only"),
    ]


def _write_tiny_pinned_checkpoint(tmp_path: Path):
    cfg = tiny_config()
    _model, state, rounded = fp16_layout(cfg)
    directory, pins = write_variant(tmp_path, cfg, state)
    return cfg, directory, pins, rounded


def test_hf_reference_passes_all_registered_cases_and_documents_adversarial_exception(tmp_path):
    pytest.importorskip("transformers")
    cfg, directory, pins, rounded = _write_tiny_pinned_checkpoint(tmp_path)
    entry = pins["variants"]["tiny_dplm"]
    spec_path = tmp_path / "spec.json"
    report_path = tmp_path / "report.json"

    parity.prespecify(
        spec_path,
        native={"checkpoint_revision": entry["revision"], "tokenizer_revision": "vocab-33",
                "implementation": "DPLMEncoder"},
        reference=hf_ref.reference_identity(),
        backend="torch-cpu",
        dtype="fp32",
        device="cpu",
        token_layout="single_eos",
        tolerance=TOLERANCE,
        rationale=RATIONALE,
        seed=5,
    )
    native = dplm.load_pinned_dplm(directory, pins=pins, variant="tiny_dplm", device="cpu")
    reference = hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="fp32")
    try:
        # Both sides must preserve the fp16-rounded rotary frequencies from the checkpoint.
        assert torch.equal(reference.model.esm.rotary_embeddings.inv_freq, rounded)
        # Put the reference into train() mode to prove the wrapper runs eval() and restores train().
        reference.model.train()
        report = parity.run_parity(
            spec_path,
            parity.native_forward(native.model),
            reference,
            _tiny_constructs(),
            output=report_path,
            invocation="pytest test_dplm_hf_reference",
        )
        assert reference.model.training is True
        assert report["status"] == "passed"
        assert report["summary"] == {"passed": 5, "failed": 0, "documented_exception": 1}
        by_case = {case["case"]: case for case in report["cases"]}
        for name, _ in parity.REGISTERED_MASK_CASES:
            case = by_case[name]
            assert case["status"] == "passed"
            assert case["metrics"]["hidden"]["max_abs_difference"] <= TOLERANCE["hidden"]
            assert case["metrics"]["logits"]["max_abs_difference"] <= TOLERANCE["logits"]
        assert by_case[parity.ADVERSARIAL_CASE]["status"] == "documented_exception"
        assert by_case[parity.ADVERSARIAL_CASE]["metrics"]["hidden"]["native_finite"] is True
        assert by_case[parity.ADVERSARIAL_CASE]["metrics"]["hidden"]["reference_finite"] is False
    finally:
        del reference, native
        gc.collect()


def test_hf_reference_catches_perturbed_weights_as_parity_failure(tmp_path):
    pytest.importorskip("transformers")
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    entry = pins["variants"]["tiny_dplm"]
    spec_path = tmp_path / "spec.json"

    parity.prespecify(
        spec_path,
        native={"checkpoint_revision": entry["revision"], "tokenizer_revision": "vocab-33",
                "implementation": "DPLMEncoder"},
        reference=hf_ref.reference_identity(),
        backend="torch-cpu",
        dtype="fp32",
        device="cpu",
        token_layout="single_eos",
        tolerance=TOLERANCE,
        rationale=RATIONALE,
        seed=5,
    )
    native = dplm.load_pinned_dplm(directory, pins=pins, variant="tiny_dplm", device="cpu")
    reference = hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="fp32")
    try:
        with torch.no_grad():
            reference.model.lm_head.bias.add_(0.05)
        report = parity.run_parity(
            spec_path,
            parity.native_forward(native.model),
            reference,
            _tiny_constructs(),
            output=tmp_path / "report_bad.json",
            invocation="pytest fault",
        )
        assert report["status"] == "failed"
        assert report["summary"]["failed"] == 5
        assert all(
            c["metrics"]["logits"]["max_abs_difference"] >= 0.049
            for c in report["cases"] if not c["adversarial"]
        )
    finally:
        del reference, native
        gc.collect()


def test_hf_reference_refuses_tampered_files_before_loading_transformers(tmp_path):
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    (directory / "vocab.txt").write_text("tampered\n", encoding="utf-8")
    with mock.patch.object(hf_ref, "_import_transformers",
                           side_effect=AssertionError("transformers should not be imported on a pin mismatch")):
        with pytest.raises(ValueError, match="do not match the pins"):
            hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="fp32")


def test_cli_prespecify_and_run_pass_on_tiny_fixture_and_refuse_revision_mismatch(tmp_path):
    pytest.importorskip("transformers")
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    entry = pins["variants"]["tiny_dplm"]
    pins_path = tmp_path / "pins.json"
    pins_path.write_text(json.dumps(pins), encoding="utf-8")
    constructs_path = tmp_path / "constructs.json"
    constructs_path.write_text(json.dumps([
        {"record_id": c.record_id, "heavy": c.heavy, "light": c.light, "sites": [list(s) for s in c.sites]}
        for c in _tiny_constructs()
    ]), encoding="utf-8")
    script = Path(__file__).resolve().parents[3] / "scripts" / "dplm_parity.py"
    ref_id = hf_ref.reference_identity()
    spec_path = tmp_path / "cli_spec.json"
    report_path = tmp_path / "cli_report.json"

    prespec_cmd = [
        sys.executable, "-B", str(script), "prespecify",
        "--output", str(spec_path),
        "--checkpoint-revision", f"{entry['repo']}@{entry['revision']}",
        "--tokenizer-revision", "vocab-33",
        "--implementation", "DPLMEncoder",
        "--reference-name", ref_id["name"],
        "--reference-implementation", ref_id["implementation"],
        "--reference-revision", ref_id["revision"],
        "--backend", "torch-cpu",
        "--dtype", "fp32",
        "--device", "cpu",
        "--token-layout", "single_eos",
        "--tol-hidden", "1e-4",
        "--tol-logits", "1e-3",
        "--rationale", RATIONALE,
        "--seed", "7",
    ]
    res_spec = subprocess.run(prespec_cmd, capture_output=True, text=True, check=False)
    assert res_spec.returncode == 0, res_spec.stderr

    run_cmd = [
        sys.executable, "-B", str(script), "run",
        "--prespec", str(spec_path),
        "--weights-dir", str(directory),
        "--variant", "tiny_dplm",
        "--pins", str(pins_path),
        "--constructs-json", str(constructs_path),
        "--output", str(report_path),
    ]
    res_run = subprocess.run(run_cmd, capture_output=True, text=True, check=False)
    assert res_run.returncode == 0, res_run.stderr
    summary = json.loads(res_run.stdout)
    assert summary["status"] == "passed"
    assert summary["summary"] == {"passed": 5, "failed": 0, "documented_exception": 1}
    assert json.loads(report_path.read_text(encoding="utf-8"))["prespecification_sha256"] == summary["prespecification_sha256"]

    # Refuses a prespecification naming a different reference revision.
    bad_spec = tmp_path / "bad_spec.json"
    bad_cmd = [x if x != ref_id["revision"] else "transformers==0.0.0" for x in prespec_cmd]
    bad_cmd[bad_cmd.index(str(spec_path))] = str(bad_spec)
    assert subprocess.run(bad_cmd, capture_output=True, text=True, check=False).returncode == 0
    bad_run = [x if x != str(spec_path) else str(bad_spec) for x in run_cmd]
    bad_run[bad_run.index(str(report_path))] = str(tmp_path / "bad_report.json")
    res_bad = subprocess.run(bad_run, capture_output=True, text=True, check=False)
    assert res_bad.returncode == 2
    assert "does not match loaded reference" in res_bad.stderr
    assert not (tmp_path / "bad_report.json").exists()
