"""Behavior tests for the independent HF ``EsmForMaskedLM`` DPLM parity reference (FIX-09).

Uses a tiny 2-layer synthetic pinned DPLM checkpoint in the released layout (including
fp16-rounded per-layer ``inv_freq`` buffers, unused contact head, and unused absolute
``position_embeddings``). No network access and no pretrained weights are used.
"""
from __future__ import annotations

import gc
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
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


def _load_cli():
    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import dplm_parity as cli

    return cli


def _write_safetensors(path: Path, tensors: dict) -> None:
    """Minimal valid ``.safetensors`` bytes (8-byte LE header length, JSON header, raw F32 data), with no safetensors dependency."""
    header, blobs, offset = {}, [], 0
    for name, tensor in tensors.items():
        raw = tensor.detach().to(torch.float32).contiguous().numpy().tobytes()
        header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + b"".join(blobs))


def _cli_fixture(tmp_path: Path) -> SimpleNamespace:
    """Tiny pinned checkpoint plus pins/constructs files in a directory whose name contains spaces."""
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    work = tmp_path / "work dir with spaces"
    work.mkdir()
    pins_path = work / "pins file.json"
    pins_path.write_text(json.dumps(pins), encoding="utf-8")
    constructs_path = work / "constructs file.json"
    constructs_path.write_text(json.dumps([
        {"record_id": c.record_id, "heavy": c.heavy, "light": c.light, "sites": [list(s) for s in c.sites]}
        for c in _tiny_constructs()
    ]), encoding="utf-8")
    return SimpleNamespace(directory=directory, entry=pins["variants"]["tiny_dplm"], work=work,
                           pins_path=pins_path, constructs_path=constructs_path)


def _write_cli_spec(path: Path, entry: dict, *, seed: int) -> dict:
    """A valid prespecification whose declared identities match the tiny pinned variant; ``seed`` makes its digest unique."""
    return parity.prespecify(
        path,
        native={"checkpoint_revision": f"{entry['repo']}@{entry['revision']}",
                "tokenizer_revision": f"vocab-33@{entry['files']['vocab.txt']['git_blob_sha1']}",
                "implementation": "DPLMEncoder"},
        reference=hf_ref.reference_identity(),
        backend="torch-cpu",
        dtype="fp32",
        device="cpu",
        token_layout="single_eos",
        tolerance=TOLERANCE,
        rationale=RATIONALE,
        seed=seed,
    )


def _parse_run(cli, fx: SimpleNamespace, spec_path: Path, output: Path):
    return cli.build_parser().parse_args([
        "run", "--prespec", str(spec_path), "--weights-dir", str(fx.directory), "--variant", "tiny_dplm",
        "--pins", str(fx.pins_path), "--constructs-json", str(fx.constructs_path), "--output", str(output),
    ])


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


def test_hf_reference_refuses_tampered_files_and_stray_adapter_before_loading_transformers(tmp_path):
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    # Stray adapter_config.json must fail closed before transformers runs.
    adapter_cfg = directory / "adapter_config.json"
    adapter_cfg.write_text('{"peft_type": "LORA"}', encoding="utf-8")
    with mock.patch.object(hf_ref, "_import_transformers",
                           side_effect=AssertionError("transformers should not be imported when adapter_config.json is present")):
        with pytest.raises(ValueError, match="adapter_config.json"):
            hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="fp32")
    adapter_cfg.unlink()

    (directory / "vocab.txt").write_text("tampered\n", encoding="utf-8")
    with mock.patch.object(hf_ref, "_import_transformers",
                           side_effect=AssertionError("transformers should not be imported on a pin mismatch")):
        with pytest.raises(ValueError, match="do not match the pins"):
            hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="fp32")


def test_hf_reference_amp_bf16_on_cpu_runs_under_autocast_and_passes(tmp_path):
    pytest.importorskip("transformers")
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    entry = pins["variants"]["tiny_dplm"]
    spec_path = tmp_path / "spec_bf16.json"

    parity.prespecify(
        spec_path,
        native={"checkpoint_revision": entry["revision"],
                "tokenizer_revision": f"vocab-33@{entry['files']['vocab.txt']['git_blob_sha1']}",
                "implementation": "DPLMEncoder"},
        reference=hf_ref.reference_identity(),
        backend="torch-cpu",
        dtype="amp_bf16",
        device="cpu",
        token_layout="single_eos",
        tolerance={"hidden": 5e-2, "logits": 1e-1},
        rationale="CPU amp_bf16 autocast check over two tiny layers; wider bf16 tolerance verifies autocast wiring.",
        seed=5,
    )
    native = dplm.load_pinned_dplm(directory, pins=pins, variant="tiny_dplm", device="cpu", storage_dtype=torch.float32)
    reference = hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="amp_bf16")
    try:
        report = parity.run_parity(
            spec_path,
            parity.native_forward(native.model, autocast_dtype=torch.bfloat16),
            reference,
            _tiny_constructs(),
            output=tmp_path / "report_bf16.json",
            invocation="pytest amp_bf16",
        )
        assert report["status"] == "passed"
        assert report["native_execution"]["autocast"] == {"enabled": True, "dtype": "torch.bfloat16"}
        assert report["summary"] == {"passed": 5, "failed": 0, "documented_exception": 1}
    finally:
        del reference, native
        gc.collect()


@pytest.mark.parametrize("bad_payload,match", [
    ([{"record_id": None, "heavy": "QVQL", "light": "", "sites": [["H", 1]]}], "record_id"),
    ([{"record_id": "a", "heavy": "QVQL", "light": "", "sites": [["H", True]]}], "not bool/float"),
    ([{"record_id": "a", "heavy": "QVQL", "light": "", "sites": [["H", 1.9]]}], "not bool/float"),
    ([{"record_id": "a", "heavy": "QVQL", "light": "", "sites": [["H", "1"]]}], "not bool/float"),
    ([{"record_id": "a", "heavy": "QVQL", "light": None, "sites": [["H", 1]]}], "light"),
    ([{"record_id": "a", "heavy": "QVQL", "light": "", "sites": [["H", 1]], "extra": 1}], "unexpected key"),
])
def test_cli_constructs_loader_refuses_silent_type_coercion(tmp_path, bad_payload, match):
    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import dplm_parity as cli

    bad_path = tmp_path / "bad_constructs.json"
    bad_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        cli._load_constructs(str(bad_path))


def test_cli_prespecify_and_run_pass_on_tiny_fixture_and_refuse_identity_mismatches(tmp_path):
    pytest.importorskip("transformers")
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    entry = pins["variants"]["tiny_dplm"]
    vocab_blob = entry["files"]["vocab.txt"]["git_blob_sha1"]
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
        "--tokenizer-revision", f"vocab-33@{vocab_blob}",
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

    # Every false identity declaration must fail closed with exit code 2 and write no report.
    bad_cases = [
        ("--checkpoint-revision", f"wrong/repo@{entry['revision']}junk", "checkpoint_revision"),
        ("--implementation", "wrong.Encoder", "implementation"),
        ("--tokenizer-revision", "wrong-vocab", "tokenizer_revision"),
        ("--reference-revision", "transformers==0.0.0", "does not match loaded reference"),
    ]
    for idx, (flag, bad_value, expected_msg) in enumerate(bad_cases):
        bad_spec = tmp_path / f"bad_spec_{idx}.json"
        bad_report = tmp_path / f"bad_report_{idx}.json"
        bad_prespec = list(prespec_cmd)
        bad_prespec[bad_prespec.index("--output") + 1] = str(bad_spec)
        bad_prespec[bad_prespec.index(flag) + 1] = bad_value
        assert subprocess.run(bad_prespec, capture_output=True, text=True, check=False).returncode == 0
        bad_run = list(run_cmd)
        bad_run[bad_run.index("--prespec") + 1] = str(bad_spec)
        bad_run[bad_run.index("--output") + 1] = str(bad_report)
        res_bad = subprocess.run(bad_run, capture_output=True, text=True, check=False)
        assert res_bad.returncode == 2
        assert expected_msg in res_bad.stderr
        assert not bad_report.exists()


# -- astra round 2 -----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sibling", [
    "model.safetensors",
    "MODEL.SafeTensors",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
    "adapter_config.json",
    "ADAPTER_CONFIG.JSON",
    "adapter_model.bin",
    "adapter_model.safetensors",
])
def test_hf_reference_refuses_unpinned_sibling_weights_before_importing_transformers(tmp_path, sibling):
    """A stale conversion beside the pinned ``.bin`` (here with a different output bias) would otherwise be the one Transformers loads."""
    _cfg, directory, pins, _rounded = _write_tiny_pinned_checkpoint(tmp_path)
    stale = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    stale["lm_head.bias"] = stale["lm_head.bias"] + 0.5
    # The refusal is by name; the bytes are a valid safetensors file with the perturbed bias whatever the extension.
    _write_safetensors(directory / sibling, stale)
    with mock.patch.object(hf_ref, "_import_transformers",
                           side_effect=AssertionError("transformers must not be imported while a competing weight file exists")):
        with pytest.raises(ValueError, match="unpinned weight or adapter file") as caught:
            hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="fp32")
    assert sibling in str(caught.value)


def test_hf_reference_forces_the_pinned_bin_and_tolerates_unrelated_files(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    _cfg, directory, pins, rounded = _write_tiny_pinned_checkpoint(tmp_path)
    (directory / "README.md").write_text("notes that are not weights\n", encoding="utf-8")   # a too-broad refusal glob would trip here
    pinned_state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    real_from_pretrained = transformers.EsmForMaskedLM.from_pretrained
    seen = []

    def spy(*args, **kwargs):
        seen.append(dict(kwargs))
        return real_from_pretrained(*args, **kwargs)

    monkeypatch.setattr(transformers.EsmForMaskedLM, "from_pretrained", spy)
    reference = hf_ref.load_hf_esm_reference(directory, pins=pins, variant="tiny_dplm", device="cpu", dtype="fp32")
    try:
        assert len(seen) == 1
        assert seen[0]["use_safetensors"] is False
        assert seen[0]["local_files_only"] is True
        assert torch.equal(reference.model.lm_head.bias, pinned_state["lm_head.bias"])
        assert torch.equal(reference.model.esm.rotary_embeddings.inv_freq, rounded)
    finally:
        del reference
        gc.collect()


def test_cli_run_refuses_a_prespecification_swapped_on_disk_while_models_load(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    cli = _load_cli()
    fx = _cli_fixture(tmp_path)
    spec_path, other_path, output = fx.work / "spec.json", fx.work / "other_spec.json", fx.work / "report.json"
    first = _write_cli_spec(spec_path, fx.entry, seed=7)
    second = _write_cli_spec(other_path, fx.entry, seed=99)       # also valid and identity-matching, so only the swap distinguishes it
    assert first["sha256"] != second["sha256"]
    second_bytes = other_path.read_bytes()
    args = _parse_run(cli, fx, spec_path, output)
    real_load = dplm.load_pinned_dplm
    swapped = []

    def swapping_load(*call_args, **call_kwargs):
        spec_path.write_bytes(second_bytes)                       # after the CLI validated and snapshotted the first spec
        swapped.append(True)
        return real_load(*call_args, **call_kwargs)

    monkeypatch.setattr(dplm, "load_pinned_dplm", swapping_load)
    with pytest.raises(ValueError, match="prespecification changed on disk during run"):
        cli.run_pinned_parity(args)
    assert swapped == [True]
    assert not output.exists(), "a refused run must not leave a report behind"
    gc.collect()


def test_cli_run_binds_the_harness_to_the_validated_snapshot_not_the_path(tmp_path, monkeypatch, capsys):
    pytest.importorskip("transformers")
    cli = _load_cli()
    fx = _cli_fixture(tmp_path)
    spec_path, other_path, output = fx.work / "spec.json", fx.work / "other_spec.json", fx.work / "report.json"
    first = _write_cli_spec(spec_path, fx.entry, seed=7)
    second = _write_cli_spec(other_path, fx.entry, seed=99)
    second_bytes = other_path.read_bytes()
    args = _parse_run(cli, fx, spec_path, output)
    real_run = parity.run_parity

    def swapping_run(prespec_path, *call_args, **call_kwargs):
        spec_path.write_bytes(second_bytes)                       # AFTER the CLI's last re-check: only the snapshot can protect the report
        return real_run(prespec_path, *call_args, **call_kwargs)

    monkeypatch.setattr(parity, "run_parity", swapping_run)
    assert cli.run_pinned_parity(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert spec_path.read_bytes() == second_bytes, "the swap must really have happened"
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["prespecification_sha256"] == first["sha256"] != second["sha256"]
    assert summary["prespecification_sha256"] == first["sha256"]
    gc.collect()


_PARITY_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "dplm_parity.py"


def _assert_recorded_launcher_is_runnable(tokens: list[str], cwd: Path) -> None:
    """``tokens[:2]`` must be a launcher that really starts: the running interpreter plus this repository's absolute script path.

    The argument round-trip parses ``tokens[2:]`` and so cannot see a launcher that does not exist (a bare ``dplm_parity.py`` is
    not on ``PATH``); ``run --help`` is therefore executed through the recorded tokens from ``cwd``, which is not the repository root.
    """
    assert tokens[0] == sys.executable
    assert Path(tokens[0]).is_file()
    assert Path(tokens[1]).is_absolute(), "a relative script path only works from the directory it was recorded in"
    assert Path(tokens[1]).is_file()
    assert Path(tokens[1]).resolve() == _PARITY_SCRIPT.resolve()
    assert tokens[2] == "run"
    helped = subprocess.run([tokens[0], tokens[1], "run", "--help"], cwd=cwd, capture_output=True, text=True,
                            check=False, timeout=300)
    assert helped.returncode == 0, helped.stderr
    assert "--prespec" in helped.stdout, "the recorded launcher must reach the `run` subparser"


def test_cli_run_records_an_invocation_that_round_trips_through_the_parser(tmp_path, capsys):
    pytest.importorskip("transformers")
    cli = _load_cli()
    fx = _cli_fixture(tmp_path)
    spec_path, output = fx.work / "spec file.json", fx.work / "report file.json"
    spec = _write_cli_spec(spec_path, fx.entry, seed=7)
    args = _parse_run(cli, fx, spec_path, output)
    assert cli.run_pinned_parity(args) == 0
    first_summary = json.loads(capsys.readouterr().out)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["prespecification_sha256"] == spec["sha256"]
    tokens = shlex.split(report["invocation"])
    _assert_recorded_launcher_is_runnable(tokens, tmp_path)        # tokens[:2] is [python, script]; tokens[2] is "run"
    for flag in ("--device", "--dtype", "--token-layout"):
        assert flag not in tokens                                  # `run` does not accept them
    parsed = cli.build_parser().parse_args(tokens[2:])             # raises SystemExit on any unknown or missing flag
    assert parsed.command == "run"
    assert parsed.prespec == str(spec_path)
    assert parsed.weights_dir == str(fx.directory)
    assert parsed.variant == "tiny_dplm"
    assert parsed.output == str(output)
    assert parsed.pins == str(fx.pins_path)
    assert parsed.constructs_json == str(fx.constructs_path)       # the path contains spaces
    assert vars(parsed) == vars(args)

    # Run the recorded command itself, from a directory other than the repository root, changing only where the report goes.
    rerun_output = fx.work / "rerun report.json"
    rerun = list(tokens)
    rerun[rerun.index("--output") + 1] = str(rerun_output)
    done = subprocess.run(rerun, cwd=tmp_path, capture_output=True, text=True, check=False, timeout=600)
    assert done.returncode == 0, done.stderr
    rerun_summary = json.loads(done.stdout)
    assert rerun_summary["status"] == first_summary["status"] == "passed"
    assert rerun_summary["prespecification_sha256"] == first_summary["prespecification_sha256"] == spec["sha256"]
    assert rerun_summary["native_weights_sha256"] == first_summary["native_weights_sha256"]
    rerun_report = json.loads(rerun_output.read_text(encoding="utf-8"))
    assert rerun_report["prespecification_sha256"] == spec["sha256"]
    assert rerun_report["status"] == "passed"
    gc.collect()


def test_cli_invocation_without_constructs_records_the_default_pins_and_no_constructs_flag(tmp_path):
    cli = _load_cli()
    args = cli.build_parser().parse_args([
        "run", "--prespec", "relative spec.json", "--weights-dir", "weights dir", "--variant", "dplm_650m",
        "--output", "out dir/report.json",
    ])
    assert args.constructs_json is None
    tokens = shlex.split(cli._run_invocation(args))
    _assert_recorded_launcher_is_runnable(tokens, tmp_path)
    assert "--constructs-json" not in tokens
    assert "--pins" in tokens                                      # always explicit, so the command does not depend on the cwd
    parsed = cli.build_parser().parse_args(tokens[2:])
    assert vars(parsed) == vars(args)
    assert Path(parsed.pins).is_absolute()


class _WideHiddenReference:
    """Reference stand-in that returns a hidden state one column wider than the native model's (hidden width + 1)."""

    def __init__(self, inner):
        self.inner = inner
        self.identity = inner.identity

    def __call__(self, ids):
        out = self.inner(ids)
        hidden = out["hidden"]
        return {"hidden": torch.cat([hidden, hidden[..., :1]], dim=-1), "logits": out["logits"]}


def test_cli_run_summarizes_shape_mismatch_cases_without_metrics_and_exits_2(tmp_path, monkeypatch, capsys):
    pytest.importorskip("transformers")
    cli = _load_cli()
    fx = _cli_fixture(tmp_path)
    spec_path, output = fx.work / "spec.json", fx.work / "report.json"
    _write_cli_spec(spec_path, fx.entry, seed=7)
    args = _parse_run(cli, fx, spec_path, output)
    real_loader = hf_ref.load_hf_esm_reference
    monkeypatch.setattr(hf_ref, "load_hf_esm_reference",
                        lambda *a, **kw: _WideHiddenReference(real_loader(*a, **kw)))
    assert cli.run_pinned_parity(args) == 2                        # a KeyError on c["metrics"] would escape here instead
    summary = json.loads(capsys.readouterr().out)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["cases"] and all("metrics" not in c for c in report["cases"]), "the fixture must exercise the no-metrics path"
    assert summary["status"] == "failed"
    assert summary["summary"]["failed"] == len(report["cases"])
    assert set(summary["cases"]) == {c["case"] for c in report["cases"]}
    for case in report["cases"]:
        row = summary["cases"][case["case"]]
        assert row["status"] == "failed"
        assert row["why"] == case["why"]
        assert "different shapes" in row["why"]
        assert row["hidden_max_abs_diff"] is None
        assert row["logits_max_abs_diff"] is None
    gc.collect()
