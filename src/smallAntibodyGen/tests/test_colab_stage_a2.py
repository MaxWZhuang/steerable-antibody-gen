"""CPU-only verification of the Colab Stage A2 workflow (all 16 rows of the matrix: Tests 1-10 first, Tests 11-16 at the end).

What these tests exercise: the notebook as a document, the stdlib-only helper module ``scripts/colab_stage_a2_helpers.py``
(argv builders, GPU tiering, verified atomic persistence, staging, panel publication, O10 null control, parity reporting), and
the REAL parsers and audit code it must stay compatible with (``scripts/run_stage_a2.py``, ``scripts/dplm_parity.py``,
``eval_harness.unconditioned_audit``, ``policies.parity``).

What they do NOT establish: nothing here uses pretrained weights, the network or CUDA. Every model is a tiny RANDOM trunk, so a
passing parity or O10 test says the harness plumbing is right, not that DPLM-650M reproduces the Hugging Face reference or that the
real 935-candidate YM_0693 cohort gives zero contrasts. Those need the Colab GPU run.

GPU hiding: an autouse fixture sets ``CUDA_VISIBLE_DEVICES`` to the EMPTY string and child processes inherit it. Never use ``-1`` or
a bogus index here: on the Windows training box a hidden device makes torch exit 139 after a CPU backward, and only the absent or
empty value is safe.
"""
from __future__ import annotations

import ast
import copy
import datetime
import errno
import hashlib
import importlib
import importlib.util
import json
import math
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import textwrap
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2]  # tests -> smallAntibodyGen -> src -> repository root
SCRIPTS_DIR = REPO_ROOT / "scripts"
HELPERS_PATH = SCRIPTS_DIR / "colab_stage_a2_helpers.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_stage_a2.ipynb"
PINS_PATH = REPO_ROOT / "configs" / "experiments" / "dplm_pins.json"
PIGGEN_MANIFEST_PATH = REPO_ROOT / "specs" / "benchmarks" / "piggen_backbone.json"
GIB = 1024 ** 3

PAIRS = [
    ("ym0693", "dplm_150m"),
    ("ym0693", "dplm_650m"),
    ("emibetuzumab", "dplm_150m"),
    ("emibetuzumab", "dplm_650m"),
]
ARGV_TIERS = ("a100_80gb", "a100_40gb", "l4_24gb", "t4_16gb")
ZERO_CONTRASTS = {"requested_hits": 0, "joint_hits": 0, "distinct_joint_hits": 0}
#: What "raise loudly" may look like for a tampered artifact: a refusal of any ordinary kind, never silent reuse.
LOUD = (ValueError, KeyError, TypeError, OSError, RuntimeError)


# ------------------------------------------------------------------------------------------------------------------------
# Shared fixtures and loaders
# ------------------------------------------------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _cpu_only_cuda_environment(monkeypatch):
    """Hide the GPU from this process and from every child it starts (empty value, never ``-1``: see the module docstring)."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def _child_env() -> dict:
    return {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


def _load_script(name: str):
    """Import ``scripts/<name>.py`` under its real module name, so ``run_stage_a2``'s own ``import colab_stage_a2_helpers`` and the
    helpers' lazy ``import run_stage_a2`` resolve to the very objects these tests hold."""
    path = SCRIPTS_DIR / f"{name}.py"
    cached = sys.modules.get(name)
    if cached is not None and Path(getattr(cached, "__file__", None) or "").resolve() == path.resolve():
        return cached
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses and the lazy cross-imports need the name registered before exec
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@pytest.fixture(scope="module")
def h():
    """``scripts/colab_stage_a2_helpers.py`` (stdlib-only)."""
    return _load_script("colab_stage_a2_helpers")


@pytest.fixture(scope="module")
def r():
    """``scripts/run_stage_a2.py`` (imports torch, pandas, sklearn)."""
    return _load_script("run_stage_a2")


@pytest.fixture(scope="module")
def dparity():
    """``scripts/dplm_parity.py``."""
    return _load_script("dplm_parity")


def tiny_dplm_config():
    from smallAntibodyGen.models import dplm_policy as dplm

    return dplm.DPLMConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                           max_position_embeddings=300, hidden_dropout_prob=0.0)


def make_tiny_dplm_policy(seed: int = 1):
    """A real ``DPLMPolicy`` over a tiny RANDOM CPU trunk in the Track A (``single_eos``), unconditioned configuration."""
    from smallAntibodyGen.models import dplm_policy as dplm
    from smallAntibodyGen.policies.dplm import DPLMPolicy

    native = dplm.NativeDPLM.random_init(tiny_dplm_config(), seed=seed, std=0.3)
    return DPLMPolicy(dplm.ConditionedDPLM(native, None, token_layout="single_eos"))


def make_tiny_native_model(seed: int = 1):
    from smallAntibodyGen.models import dplm_policy as dplm

    return dplm.NativeDPLM.random_init(tiny_dplm_config(), seed=seed, std=0.3).model.eval()


def _tmp_siblings(directory) -> list:
    return sorted(path.name for path in Path(directory).rglob("*") if path.name.endswith(".tmp"))


def _tree_digest(root) -> dict:
    root = Path(root)
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def _flip_first_byte(data: bytes) -> bytes:
    return bytes([data[0] ^ 0xFF]) + data[1:]


# ------------------------------------------------------------------------------------------------------------------------
# Test 1: notebook structure and static hygiene
# ------------------------------------------------------------------------------------------------------------------------

CELL_ID = re.compile(r"^[a-zA-Z0-9\-_]{1,64}$")


def _cell_source(cell: dict) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


@pytest.fixture(scope="module")
def notebook():
    document = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code = [(cell["id"], _cell_source(cell)) for cell in document["cells"] if cell["cell_type"] == "code"]
    markdown = [(cell["id"], _cell_source(cell)) for cell in document["cells"] if cell["cell_type"] == "markdown"]
    return SimpleNamespace(
        document=document, code_cells=code, markdown_cells=markdown,
        code="\n".join(source for _, source in code),
        text="\n".join(source for _, source in code + markdown),
    )


def test_notebook_is_a_strict_nbformat_4_5_document(notebook):
    document = notebook.document
    assert set(document) == {"nbformat", "nbformat_minor", "metadata", "cells"}
    assert type(document["nbformat"]) is int and document["nbformat"] == 4
    assert type(document["nbformat_minor"]) is int and document["nbformat_minor"] == 5
    assert isinstance(document["metadata"], dict)
    cells = document["cells"]
    assert isinstance(cells, list) and cells
    ids = [cell.get("id") for cell in cells]
    assert all(isinstance(identifier, str) and CELL_ID.fullmatch(identifier) for identifier in ids), ids
    assert len(set(ids)) == len(ids), "cell ids must be unique"
    for cell in cells:
        kind = cell["cell_type"]
        assert kind in ("code", "markdown"), f"{cell['id']}: unexpected cell type {kind!r}"
        assert isinstance(cell["metadata"], dict)
        source = cell["source"]
        assert isinstance(source, str) or (isinstance(source, list) and all(isinstance(line, str) for line in source))
        if kind == "code":
            assert set(cell) == {"id", "cell_type", "metadata", "source", "outputs", "execution_count"}, cell["id"]
            assert cell["outputs"] == [], f"{cell['id']} carries stored outputs"
            assert cell["execution_count"] is None, f"{cell['id']} carries an execution count"
        else:
            assert set(cell) <= {"id", "cell_type", "metadata", "source", "attachments"}, cell["id"]
            assert "outputs" not in cell and "execution_count" not in cell, cell["id"]
    # The reference validator is a hard requirement (it is installed in the project environment), not an optional extra. It runs on the
    # file exactly as nbformat reads it AND on a copy of the parsed document (validate() may normalise what it is given).
    import nbformat

    nbformat.validate(nbformat.read(NOTEBOOK_PATH, as_version=4))
    nbformat.validate(copy.deepcopy(document))


def test_code_cells_are_plain_python_without_shell_or_magic_lines(notebook):
    assert notebook.code_cells, "the notebook has no code cells"
    for cell_id, source in notebook.code_cells:
        ast.parse(source, filename=f"<cell {cell_id}>")
        for number, line in enumerate(source.splitlines(), start=1):
            assert not line.lstrip().startswith(("%", "!")), f"{cell_id}:{number} looks like a magic or shell escape: {line!r}"


def test_notebook_starts_children_without_a_shell_and_never_reads_whole_files(notebook):
    code = notebook.code
    assert "shell=True" not in code
    assert "shell=False" in code, "the notebook should say explicitly that its child processes run without a shell"
    for forbidden in ("os.system(", "os.popen(", ".read_bytes(", "check_output(shell"):
        assert forbidden not in code, f"{forbidden!r} must not appear in a kernel cell"
    for cell_id, source in notebook.code_cells:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg == "shell":
                        assert isinstance(keyword.value, ast.Constant) and keyword.value.value is False, (
                            f"{cell_id}: a call passes shell={ast.dump(keyword.value)}")


_EDITABLE_FLAG = re.compile(r"""(?:^|[\s"',\[(])-e(?:[\s"',\])]|$)""")


def test_repository_is_installed_editable_but_always_without_dependencies(notebook):
    install_lines = [line for line in notebook.code.splitlines() if "install" in line and _EDITABLE_FLAG.search(line)]
    assert install_lines, "expected the editable install of the checkout"
    for line in install_lines:
        assert "--no-deps" in line, f"an editable install must never resolve dependencies (it could replace torch): {line!r}"
    assert not re.search(r"pip\s+install\s+(?:-\S+\s+)*-e\s+\.(?!\S)(?![^\n]*--no-deps)", notebook.code)


def test_kernel_cells_import_neither_torch_nor_the_repository_package(notebook):
    forbidden_roots = {"torch", "smallAntibodyGen", "transformers"}
    for cell_id, source in notebook.code_cells:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots = {(node.module or "").split(".")[0]}
            else:
                continue
            assert not (roots & forbidden_roots), f"{cell_id} imports {sorted(roots & forbidden_roots)} into the Jupyter kernel"
    assert "import torch" not in notebook.code
    assert "from smallAntibodyGen" not in notebook.code
    assert "import smallAntibodyGen" not in notebook.code


_WORKSTATION_PATHS = (
    re.compile(r"(?i)[a-z]:[\\/]+users[\\/]"),
    re.compile(r"/Users/"),
)
_SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"""(?i)\b(?:token|password|passwd|secret|api[_-]?key)\b\s*=\s*["'][^"'\s]{8,}["']"""),
)
_UNSUPPORTED_TIMING = ("~10 min on A100", "~12 min total on A100", "~2 min on A100")


def test_notebook_has_no_workstation_paths_secrets_or_unsupported_timing_claims(notebook):
    for pattern in _WORKSTATION_PATHS:
        assert not pattern.search(notebook.text), f"workstation path pattern {pattern.pattern!r} found"
    for pattern in _SECRET_PATTERNS:
        assert not pattern.search(notebook.text), f"secret-looking text matches {pattern.pattern!r}"
    lowered = notebook.text.lower()
    for claim in _UNSUPPORTED_TIMING:
        assert claim.lower() not in lowered, f"unsupported fixed runtime claim {claim!r}"
    assert not re.search(r"(?i)\b\d+(?:\.\d+)?\s*min(?:ute)?s?\s+(?:total\s+)?on\s+(?:an?\s+)?(?:a100|l4|t4)\b", notebook.text)


def test_notebook_environment_toggles_and_resume_are_wired_as_documented(notebook):
    setup = notebook.code_cells[0][1]
    assert re.search(r"""os\.environ\[\s*["']PYTORCH_CUDA_ALLOC_CONF["']\s*\]\s*=\s*["']expandable_segments:True["']""", setup)
    home = re.search(r"""os\.environ\[\s*["']HF_HOME["']\s*\]\s*=\s*["']([^"']+)["']""", setup)
    assert home, "HF_HOME must be set in the first code cell"
    assert "drive" not in home.group(1).lower(), "the Hugging Face credential cache must stay off Google Drive"
    assert "subprocess.Popen" in setup and "subprocess.run" in setup, (
        "run_argv must stream via subprocess.Popen and capture_argv may use subprocess.run")
    first_child = min(setup.index("subprocess.Popen"), setup.index("subprocess.run"))
    assert setup.index("PYTORCH_CUDA_ALLOC_CONF") < first_child and setup.index("HF_HOME") < first_child, (
        "the environment must be set before any child process can be launched")
    for required in ("stdout=subprocess.PIPE", "stderr=subprocess.STDOUT", "PYTHONUNBUFFERED", 'errors="replace"'):
        assert required in setup, f"streaming run_argv must set {required!r}"
    assert re.search(r"^ALLOW_T4_650M\s*=\s*False\b", notebook.code, re.M), "the T4 + 650M opt-in must default to off"
    assert re.search(r"^STAGE_PIGGEN\s*=\s*False\b", notebook.code, re.M), "p-IgGen staging must default to off"
    assert "if STAGE_PIGGEN" in notebook.code and '"--stage-piggen"' in notebook.code
    assert notebook.code.count("allow_t4_650m=ALLOW_T4_650M") >= 2  # the hardware gate and the preset resolution
    assert '"--allow-t4-650m"' in notebook.code
    assert '"--", *runner_argv' in notebook.code, "the preflight takes the runner's argv after a bare --"
    assert "--resume" in notebook.text
    build_calls = [node for _, source in notebook.code_cells for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "build_run_argv"]
    assert build_calls, "the notebook must build its runner argv with helpers.build_run_argv"
    for call in build_calls:
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        assert isinstance(keywords.get("resume"), ast.Constant) and keywords["resume"].value is True
        assert "pins_path" in keywords


def test_every_helper_attribute_the_notebook_uses_exists(notebook, h):
    used = set()
    for _, source in notebook.code_cells:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "helpers":
                used.add(node.attr)
    assert used, "the notebook should call into the helpers module"
    assert sorted(name for name in used if not hasattr(h, name)) == []


_FRESH_IMPORT_PROBE = textwrap.dedent(
    """
    import importlib.util, json, sys
    spec = importlib.util.spec_from_file_location("colab_stage_a2_helpers", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    sys.modules["colab_stage_a2_helpers"] = module
    spec.loader.exec_module(module)
    watched = ("torch", "transformers", "pandas", "sklearn", "run_stage_a2", "smallAntibodyGen")
    print(json.dumps({"imported": sorted(name for name in watched if name in sys.modules), "main": callable(module.main)}))
    """
)


def test_importing_the_helpers_in_a_fresh_cpu_process_does_not_import_torch():
    completed = subprocess.run(
        [sys.executable, "-I", "-c", _FRESH_IMPORT_PROBE, str(HELPERS_PATH)],
        env=_child_env(), capture_output=True, text=True, timeout=180, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["main"] is True
    assert report["imported"] == [], f"importing the helpers pulled in {report['imported']}"


# ------------------------------------------------------------------------------------------------------------------------
# Test 2: command compatibility against the REAL parsers and identity checks
# ------------------------------------------------------------------------------------------------------------------------

def _runner_argv(h, tmp_path, *, benchmark, backbone, tier, override=None, resume=True):
    preset = h.resolve_preset(tier, backbone, allow_t4_650m=True, forward_batch_override=override)
    data_name = "emibetuzumab_panel.json" if benchmark == "emibetuzumab" else "YM_0693.parquet"
    argv = h.build_run_argv(
        benchmark=benchmark, backbone=backbone, preset=preset,
        weights_dir=tmp_path / "weights" / backbone, output_dir=tmp_path / "out" / f"{benchmark}_{backbone}",
        data_path=tmp_path / "data" / data_name, pins_path=h.DEFAULT_PINS_PATH, device="cuda", resume=resume,
    )
    return preset, argv


@pytest.mark.parametrize("tier", ARGV_TIERS)
@pytest.mark.parametrize("benchmark,backbone", PAIRS)
def test_every_generated_run_argv_parses_with_the_real_runner_parser(h, r, tmp_path, tier, benchmark, backbone):
    preset, argv = _runner_argv(h, tmp_path, benchmark=benchmark, backbone=backbone, tier=tier)
    assert all(isinstance(token, str) and token for token in argv)
    assert argv[0] == "run"
    args = r.build_parser().parse_args(argv)
    recipe = h.scientific_recipe(benchmark, backbone)
    data = tmp_path / "data" / ("emibetuzumab_panel.json" if benchmark == "emibetuzumab" else "YM_0693.parquet")
    assert (args.command, args.benchmark, args.backbone) == ("run", benchmark, backbone)
    assert args.weights_dir == str(tmp_path / "weights" / backbone)
    assert args.output_dir == str(tmp_path / "out" / f"{benchmark}_{backbone}")
    assert args.pins_path == str(h.DEFAULT_PINS_PATH) and args.device == "cuda" and args.resume is True
    if benchmark == "emibetuzumab":
        assert args.emi_panel_json == str(data) and args.ym0693_parquet is None
    else:
        assert args.ym0693_parquet == str(data) and args.emi_panel_json is None
    assert args.methods == recipe["methods"] and args.budgets == recipe["budgets"] and args.seeds == recipe["seeds"]
    assert args.temperatures == recipe["temperatures"]
    for flag, key in (("dplm_lora_rank", "dplm_lora_rank"), ("dplm_sample_steps", "dplm_sample_steps"), ("train_steps", "train_steps"),
                      ("lr", "lr"), ("dpo_beta", "dpo_beta"), ("rwr_temperature", "rwr_temperature"), ("fkl_weight", "fkl_weight"),
                      ("max_pairs", "max_pairs"), ("train_batch_size", "train_batch_size"), ("max_grad_norm", "max_grad_norm"),
                      ("n_proposals", "n_proposals"), ("n_select", "n_select"), ("sir_reward_beta", "sir_reward_beta"),
                      ("n_open_samples", "n_open_samples")):
        assert getattr(args, flag) == recipe[key], flag
    assert args.fkl_samples == preset["fkl_samples"] == 8
    assert args.forward_batch_size == preset["forward_batch_size"] and args.eval_batch_size == preset["eval_batch_size"]


def test_run_argv_without_resume_omits_the_flag_and_parses_as_a_fresh_run(h, r, tmp_path):
    _, argv = _runner_argv(h, tmp_path, benchmark="ym0693", backbone="dplm_150m", tier="l4_24gb", resume=False)
    assert "--resume" not in argv
    assert r.build_parser().parse_args(argv).resume is False


def test_preflight_splits_the_runner_tokens_after_a_bare_double_dash(h, r, tmp_path, monkeypatch):
    _, runner_argv = _runner_argv(h, tmp_path, benchmark="emibetuzumab", backbone="dplm_650m", tier="l4_24gb")
    captured = {}

    def fake_preflight(args):
        captured["args"] = args
        return 0

    monkeypatch.setitem(h._COMMANDS, "preflight", fake_preflight)
    report = tmp_path / "preflight.json"
    assert h.main(["preflight", "--report", str(report), "--allow-t4-650m", "--", *runner_argv]) == 0
    args = captured["args"]
    assert args.command == "preflight" and args.report == str(report)
    assert args.allow_t4_650m is True and args.allow_diagnostic is False
    assert args.runner_args == runner_argv
    reparsed = r.build_parser().parse_args(args.runner_args)
    assert reparsed.command == "run" and reparsed.backbone == "dplm_650m" and reparsed.benchmark == "emibetuzumab"
    parsed = h.build_parser().parse_args(["preflight", "--report", "R"])
    assert parsed.command == "preflight" and parsed.report == "R" and parsed.allow_t4_650m is False


def test_helper_cli_refuses_a_missing_or_misplaced_runner_section(h, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(h._COMMANDS, "preflight", lambda args: pytest.fail("must not run"))
    monkeypatch.setitem(h._COMMANDS, "gpu-info", lambda args: pytest.fail("must not run"))
    with pytest.raises(SystemExit) as missing:
        h.main(["preflight", "--report", str(tmp_path / "r.json")])
    assert missing.value.code == 2
    assert "preflight" in capsys.readouterr().err
    with pytest.raises(SystemExit) as misplaced:
        h.main(["gpu-info", "--output", str(tmp_path / "g.json"), "--", "run"])
    assert misplaced.value.code == 2
    assert "--" in capsys.readouterr().err


def test_parity_argv_round_trips_through_the_real_parity_cli_and_native_identity_check(h, dparity, tmp_path):
    from smallAntibodyGen.policies import dplm_hf_reference, parity

    pins = h.load_dplm_pins(h.DEFAULT_PINS_PATH)
    entry = pins["variants"]["dplm_650m"]
    reference = dplm_hf_reference.reference_identity()
    expected = h.expected_parity_scope(entry, reference)
    spec_path = tmp_path / "prespec.json"
    script = tmp_path / "scripts" / "dplm_parity.py"

    prespec_argv = h.build_parity_prespec_argv(spec_path, expected, python="python-under-test", script=script)
    assert prespec_argv[:4] == ["python-under-test", "-B", str(script), "prespecify"]
    parsed = dparity.build_parser().parse_args(prespec_argv[3:])
    assert parsed.command == "prespecify" and parsed.output == str(spec_path)
    assert parsed.checkpoint_revision == entry["revision"]
    assert parsed.tokenizer_revision == f"vocab-33@{entry['files']['vocab.txt']['sha256']}"
    assert parsed.implementation == "DPLMEncoder"
    assert (parsed.reference_name, parsed.reference_implementation, parsed.reference_revision) == (
        reference["name"], reference["implementation"], reference["revision"])
    assert (parsed.backend, parsed.dtype, parsed.device, parsed.token_layout) == ("torch-cuda", "amp_bf16", "cuda", "single_eos")
    assert (parsed.tol_hidden, parsed.tol_logits, parsed.seed) == (1e-2, 2e-1, 0)
    assert parsed.rationale == h.PARITY_RATIONALE

    assert dparity.main(prespec_argv[3:]) == 0  # the real prespecify path writes the real file
    spec = parity.load_prespecification(spec_path)
    dparity._verify_native_prespec_identity(spec["native"], entry, "dplm_650m")  # must not raise
    assert spec["reference"] == dplm_hf_reference.reference_identity()
    for key in ("native", "reference", "backend", "dtype", "device", "token_layout", "tolerance"):
        assert spec[key] == expected[key], key
    wrong = {**spec["native"], "checkpoint_revision": "0" * 40}
    with pytest.raises(ValueError, match="checkpoint_revision"):
        dparity._verify_native_prespec_identity(wrong, entry, "dplm_650m")

    run_argv = h.build_parity_run_argv(spec_path, tmp_path / "report.json", weights_dir=tmp_path / "weights",
                                       pins_path=h.DEFAULT_PINS_PATH, python="python-under-test", script=script)
    assert run_argv[:4] == ["python-under-test", "-B", str(script), "run"]
    run = dparity.build_parser().parse_args(run_argv[3:])
    assert run.command == "run" and run.prespec == str(spec_path) and run.weights_dir == str(tmp_path / "weights")
    assert run.variant == "dplm_650m" and run.output == str(tmp_path / "report.json") and run.pins == str(h.DEFAULT_PINS_PATH)


# ------------------------------------------------------------------------------------------------------------------------
# Test 3: GPU tier classification and preset guards
# ------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cuda,name,total,expected", [
    (True, "NVIDIA A100-SXM4-80GB", 80 * GIB, "a100_80gb"),
    (True, "NVIDIA A100-SXM4-40GB", 40 * GIB, "a100_40gb"),
    (True, "NVIDIA L4", int(22.5 * GIB), "l4_24gb"),
    (True, "Tesla T4", 15 * GIB, "t4_16gb"),
    (True, "NVIDIA A100-SXM4-80GB", 70 * GIB, "a100_80gb"),
    (True, "NVIDIA A100-SXM4-80GB", int(69.9 * GIB), "a100_40gb"),
    (True, "NVIDIA A100-SXM4-40GB", 35 * GIB, "a100_40gb"),
    (True, "NVIDIA A100-SXM4-40GB", int(34.9 * GIB), "other"),
    (True, "NVIDIA A100 MIG 2g.20gb", 20 * GIB, "other"),
    (True, "NVIDIA L4", 20 * GIB, "l4_24gb"),
    (True, "NVIDIA L4", int(19.9 * GIB), "other"),
    (True, "NVIDIA L4", 12 * GIB, "other"),
    (True, "Tesla T4", 14 * GIB, "t4_16gb"),
    (True, "Tesla T4", int(13.9 * GIB), "other"),
    (True, "Tesla T4", 8 * GIB, "other"),
    (True, "NVIDIA L40S", 48 * GIB, "other"),
    (True, "NVIDIA GeForce RTX 4090", 24 * GIB, "other"),
    (True, None, 24 * GIB, "other"),
    (True, "NVIDIA L4", None, "other"),
    (False, None, None, "cpu"),
    (False, "NVIDIA A100-SXM4-80GB", 80 * GIB, "cpu"),
])
def test_gpu_tier_classification_uses_name_and_usable_capacity(h, cuda, name, total, expected):
    assert h.classify_gpu_tier(cuda, name, total) == expected


EXPECTED_PRESETS = {
    ("a100_80gb", "dplm_150m"): (32, 64, 64), ("a100_80gb", "dplm_650m"): (32, 64, 64),
    ("a100_40gb", "dplm_150m"): (32, 64, 64), ("a100_40gb", "dplm_650m"): (16, 32, 32),
    ("l4_24gb", "dplm_150m"): (16, 32, 32), ("l4_24gb", "dplm_650m"): (4, 16, 16),
    ("t4_16gb", "dplm_150m"): (4, 8, 8), ("t4_16gb", "dplm_650m"): (2, 4, 4),
    ("cpu", "dplm_150m"): (1, 1, 1), ("cpu", "dplm_650m"): (1, 1, 1),
    ("other", "dplm_150m"): (1, 1, 1), ("other", "dplm_650m"): (1, 1, 1),
}


@pytest.mark.parametrize("tier,backbone", sorted(EXPECTED_PRESETS))
def test_preset_table_values_are_exact(h, tier, backbone):
    preset = h.resolve_preset(tier, backbone, allow_t4_650m=True)
    forward, evaluate, score = EXPECTED_PRESETS[(tier, backbone)]
    assert (preset["forward_batch_size"], preset["eval_batch_size"], preset["score_batch_size"]) == (forward, evaluate, score)
    assert preset["fkl_samples"] == 8 and preset["tier"] == tier and preset["backbone"] == backbone
    diagnostic = tier in ("cpu", "other")
    assert preset["diagnostic_only"] is diagnostic and preset["automatic_matrix"] is (not diagnostic)


def test_t4_with_650m_is_refused_without_the_explicit_opt_in(h):
    with pytest.raises(ValueError, match="ALLOW_T4_650M"):
        h.resolve_preset("t4_16gb", "dplm_650m")
    with pytest.raises(ValueError, match="ALLOW_T4_650M"):
        h.resolve_preset("t4_16gb", "dplm_650m", allow_t4_650m=False)
    assert h.resolve_preset("t4_16gb", "dplm_650m", allow_t4_650m=True)["forward_batch_size"] == 2
    assert h.resolve_preset("t4_16gb", "dplm_150m")["forward_batch_size"] == 4  # 150M stays available without the flag


def test_unknown_tier_or_backbone_is_refused(h):
    with pytest.raises(ValueError, match="unknown tier"):
        h.resolve_preset("h100_80gb", "dplm_150m")
    with pytest.raises(ValueError, match="unknown backbone"):
        h.resolve_preset("l4_24gb", "piggen")


def test_explicit_forward_batch_override_changes_only_the_forward_chunk(h):
    base = h.resolve_preset("l4_24gb", "dplm_650m")
    override = h.resolve_preset("l4_24gb", "dplm_650m", forward_batch_override=8)
    assert base["forward_batch_size"] == 4 and override["forward_batch_size"] == 8
    assert {k: v for k, v in override.items() if k != "forward_batch_size"} == {k: v for k, v in base.items() if k != "forward_batch_size"}
    for bad in (0, -1, True, 2.5, "8"):
        with pytest.raises(ValueError, match="forward_batch_override"):
            h.resolve_preset("l4_24gb", "dplm_650m", forward_batch_override=bad)


def test_tier_override_may_only_be_equally_or_more_conservative(h):
    assert h.GPU_TIERS == ("cpu", "other", "t4_16gb", "l4_24gb", "a100_40gb", "a100_80gb")
    for detected in h.GPU_TIERS:
        assert h.apply_tier_override(detected, "auto") == detected
        assert h.apply_tier_override(detected, detected) == detected
    assert h.apply_tier_override("a100_80gb", "l4_24gb") == "l4_24gb"
    assert h.apply_tier_override("l4_24gb", "t4_16gb") == "t4_16gb"
    assert h.apply_tier_override("t4_16gb", "cpu") == "cpu"
    for detected, override in (("t4_16gb", "l4_24gb"), ("l4_24gb", "a100_80gb"), ("cpu", "other"), ("other", "t4_16gb")):
        with pytest.raises(ValueError, match="cannot promote"):
            h.apply_tier_override(detected, override)
    with pytest.raises(ValueError, match="tier must be one of"):
        h.apply_tier_override("l4_24gb", "h100_80gb")
    with pytest.raises(ValueError, match="tier must be one of"):
        h.apply_tier_override("h100_80gb", "cpu")


def test_the_hardware_gate_matches_the_preset_guards(h):
    t4 = {"tier": "t4_16gb", "bf16_supported": False, "cuda_available": True, "name": "Tesla T4"}
    assert "T4" in h.preflight_failure_gate(t4, "dplm_650m", allow_t4_650m=False, allow_diagnostic=False)
    assert h.preflight_failure_gate(t4, "dplm_650m", allow_t4_650m=True, allow_diagnostic=False) is None
    assert h.preflight_failure_gate(t4, "dplm_150m", allow_t4_650m=False, allow_diagnostic=False) is None
    for tier in ("cpu", "other"):
        hardware = {"tier": tier}
        assert "diagnostic" in h.preflight_failure_gate(hardware, "dplm_150m", allow_t4_650m=False, allow_diagnostic=False)
        assert h.preflight_failure_gate(hardware, "dplm_150m", allow_t4_650m=False, allow_diagnostic=True) is None
    for tier in ("l4_24gb", "a100_40gb", "a100_80gb"):
        for backbone in ("dplm_150m", "dplm_650m"):
            assert h.preflight_failure_gate({"tier": tier}, backbone, allow_t4_650m=False, allow_diagnostic=False) is None


# ------------------------------------------------------------------------------------------------------------------------
# Test 4: the scientific recipe is invariant across tiers
# ------------------------------------------------------------------------------------------------------------------------

MEMORY_FIELDS = {"forward_batch_size", "eval_batch_size"}


@pytest.mark.parametrize("benchmark,backbone", PAIRS)
def test_only_the_memory_chunks_differ_between_a100_and_l4(h, r, tmp_path, benchmark, backbone):
    parsed = {}
    for tier in ("a100_80gb", "a100_40gb", "l4_24gb"):
        _, argv = _runner_argv(h, tmp_path, benchmark=benchmark, backbone=backbone, tier=tier)
        parsed[tier] = vars(r.build_parser().parse_args(argv))
    reference = parsed["a100_80gb"]
    assert all(set(namespace) == set(reference) for namespace in parsed.values())
    differing = {key for namespace in parsed.values() for key in reference if namespace[key] != reference[key]}
    assert differing == MEMORY_FIELDS
    scientific = {tier: {k: v for k, v in namespace.items() if k not in MEMORY_FIELDS} for tier, namespace in parsed.items()}
    assert scientific["a100_40gb"] == scientific["a100_80gb"] == scientific["l4_24gb"]
    for namespace in parsed.values():
        assert namespace["fkl_samples"] == 8
    for tier, namespace in parsed.items():
        forward, evaluate, _ = EXPECTED_PRESETS[(tier, backbone)]
        assert (namespace["forward_batch_size"], namespace["eval_batch_size"]) == (forward, evaluate)


@pytest.mark.parametrize("benchmark,backbone", PAIRS)
def test_scientific_recipe_never_depends_on_the_tier_and_is_returned_as_a_private_copy(h, benchmark, backbone):
    first = h.scientific_recipe(benchmark, backbone)
    first["methods"].append("tampered")
    first["budgets"].clear()
    second = h.scientific_recipe(benchmark, backbone)
    assert "tampered" not in second["methods"] and second["budgets"]
    assert second["fkl_samples"] == 8 and second["seeds"] == [0, 1, 2]


def test_a_forward_batch_override_changes_only_the_forward_flag(h, r, tmp_path):
    _, default_argv = _runner_argv(h, tmp_path, benchmark="ym0693", backbone="dplm_650m", tier="l4_24gb")
    _, override_argv = _runner_argv(h, tmp_path, benchmark="ym0693", backbone="dplm_650m", tier="l4_24gb", override=8)
    default, override = (vars(r.build_parser().parse_args(argv)) for argv in (default_argv, override_argv))
    assert {key for key in default if default[key] != override[key]} == {"forward_batch_size"}
    assert (default["forward_batch_size"], override["forward_batch_size"]) == (4, 8)


# ------------------------------------------------------------------------------------------------------------------------
# Test 5: streaming, verified, atomic copy
# ------------------------------------------------------------------------------------------------------------------------

class _RecordingReader:
    """Proxy for a source handle: logs every ``read(size)`` and can fail after N reads."""

    def __init__(self, handle, log, fail_after=None):
        self._handle, self._log, self._fail_after = handle, log, fail_after

    def read(self, size=-1):
        if self._fail_after is not None and len(self._log) >= self._fail_after:
            raise OSError(errno.EIO, "simulated read failure")
        data = self._handle.read(size)
        self._log.append((size, len(data)))
        return data

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._handle.close()
        return False

    def __getattr__(self, name):
        return getattr(self._handle, name)


class _FailingWriter:
    """Proxy for the temp-file handle: the Nth ``write`` raises ``ENOSPC``."""

    def __init__(self, handle, fail_on_write):
        self._handle, self._fail_on_write, self._writes = handle, fail_on_write, 0

    def write(self, data):
        self._writes += 1
        if self._writes >= self._fail_on_write:
            raise OSError(errno.ENOSPC, "simulated disk full")
        return self._handle.write(data)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._handle.close()
        return False

    def __getattr__(self, name):
        return getattr(self._handle, name)


def _patch_open(monkeypatch, *, source=None, wrap_reader=None, wrap_writer=None):
    real_open = pathlib.Path.open

    def patched(self, mode="r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if wrap_reader is not None and "r" in mode and "b" in mode and Path(self) == Path(source):
            return wrap_reader(handle)
        if wrap_writer is not None and "w" in mode and "b" in mode and self.name.endswith(".tmp"):
            return wrap_writer(handle)
        return handle

    monkeypatch.setattr(pathlib.Path, "open", patched)


PAYLOAD = bytes(range(256)) * 140  # 35 KiB: nine 4 KiB chunks and a short tail
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()
CHUNK = 4096


@pytest.fixture()
def copy_fixture(tmp_path):
    source = tmp_path / "source" / "weights.bin"
    source.parent.mkdir()
    source.write_bytes(PAYLOAD)
    destination = tmp_path / "dest" / "weights.bin"
    destination.parent.mkdir()
    return SimpleNamespace(source=source, destination=destination, root=tmp_path)


def _copy(h, fixture, **overrides):
    kwargs = dict(expected_sha256=PAYLOAD_SHA, expected_bytes=len(PAYLOAD), chunk_bytes=CHUNK)
    kwargs.update(overrides)
    return h.atomic_copy_verified(fixture.source, fixture.destination, **kwargs)


def test_copy_streams_in_bounded_chunks_and_publishes_verified_bytes(h, copy_fixture, monkeypatch):
    log = []
    _patch_open(monkeypatch, source=copy_fixture.source, wrap_reader=lambda handle: _RecordingReader(handle, log))
    result = _copy(h, copy_fixture)
    assert result == copy_fixture.destination
    assert copy_fixture.destination.read_bytes() == PAYLOAD
    assert h.sha256_file(copy_fixture.destination) == PAYLOAD_SHA
    assert copy_fixture.destination.stat().st_size == len(PAYLOAD)
    assert len(log) >= math.ceil(len(PAYLOAD) / CHUNK), "the copy must be multi-chunk"
    assert all(size == CHUNK for size, _ in log), f"every read must request exactly chunk_bytes, saw {sorted({s for s, _ in log})}"
    assert sum(returned for _, returned in log) == len(PAYLOAD)
    assert _tmp_siblings(copy_fixture.destination.parent) == []
    assert sorted(path.name for path in copy_fixture.destination.parent.iterdir()) == ["weights.bin"]


def test_copy_creates_missing_parents_and_replaces_an_older_destination(h, copy_fixture):
    nested = copy_fixture.root / "a" / "b" / "weights.bin"
    assert h.atomic_copy_verified(copy_fixture.source, nested, expected_sha256=PAYLOAD_SHA, expected_bytes=len(PAYLOAD)) == nested
    assert nested.read_bytes() == PAYLOAD
    copy_fixture.destination.write_bytes(b"an older, different file")
    _copy(h, copy_fixture)
    assert copy_fixture.destination.read_bytes() == PAYLOAD


@pytest.mark.parametrize("corrupt,message", [
    (_flip_first_byte(PAYLOAD), "SHA-256"),                      # same size, one byte different
    (PAYLOAD[:-1], r"copied \d+ bytes, expected"),               # truncated by one byte
    (PAYLOAD + b"x", r"copied \d+ bytes, expected"),             # one byte too long
    (b"", r"copied 0 bytes, expected"),                          # empty
], ids=["single-byte-flip", "truncated", "extended", "empty"])
def test_corrupt_or_truncated_sources_are_rejected_and_never_replace_the_destination(h, copy_fixture, corrupt, message):
    copy_fixture.source.write_bytes(corrupt)
    copy_fixture.destination.write_bytes(b"previous destination bytes")
    with pytest.raises(ValueError, match=message):
        _copy(h, copy_fixture)
    assert copy_fixture.destination.read_bytes() == b"previous destination bytes"
    assert _tmp_siblings(copy_fixture.destination.parent) == []


def test_a_wrong_expected_digest_fails_before_publication(h, copy_fixture):
    copy_fixture.destination.write_bytes(b"previous destination bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        _copy(h, copy_fixture, expected_sha256=hashlib.sha256(b"something else").hexdigest())
    assert copy_fixture.destination.read_bytes() == b"previous destination bytes"
    assert _tmp_siblings(copy_fixture.destination.parent) == []


def test_a_read_failure_midway_preserves_the_destination_and_leaves_no_temp(h, copy_fixture, monkeypatch):
    copy_fixture.destination.write_bytes(b"previous destination bytes")
    _patch_open(monkeypatch, source=copy_fixture.source, wrap_reader=lambda handle: _RecordingReader(handle, [], fail_after=3))
    with pytest.raises(OSError, match="simulated read failure"):
        _copy(h, copy_fixture)
    assert copy_fixture.destination.read_bytes() == b"previous destination bytes"
    assert _tmp_siblings(copy_fixture.destination.parent) == []


def test_a_write_failure_midway_preserves_the_destination_and_leaves_no_temp(h, copy_fixture, monkeypatch):
    copy_fixture.destination.write_bytes(b"previous destination bytes")
    _patch_open(monkeypatch, wrap_writer=lambda handle: _FailingWriter(handle, fail_on_write=3))
    with pytest.raises(OSError, match="simulated disk full"):
        _copy(h, copy_fixture)
    assert copy_fixture.destination.read_bytes() == b"previous destination bytes"
    assert _tmp_siblings(copy_fixture.destination.parent) == []


def test_a_replace_failure_is_retried_a_bounded_number_of_times_and_preserves_the_destination(h, copy_fixture, monkeypatch):
    copy_fixture.destination.write_bytes(b"previous destination bytes")
    attempts = []

    def locked(source, destination):
        attempts.append((source, destination))
        raise PermissionError(errno.EACCES, "locked by another process")

    monkeypatch.setattr(h, "_REPLACE_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(h.os, "replace", locked)
    with pytest.raises(PermissionError, match="locked by another process"):
        _copy(h, copy_fixture)
    assert len(attempts) == h._REPLACE_ATTEMPTS
    assert copy_fixture.destination.read_bytes() == b"previous destination bytes"
    assert _tmp_siblings(copy_fixture.destination.parent) == []


def test_a_transient_replace_failure_is_retried_and_then_succeeds(h, copy_fixture, monkeypatch):
    real_replace = os.replace
    attempts = []

    def flaky(source, destination):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError(errno.EACCES, "transient lock")
        return real_replace(source, destination)

    monkeypatch.setattr(h, "_REPLACE_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(h.os, "replace", flaky)
    _copy(h, copy_fixture)
    assert len(attempts) == 3
    assert copy_fixture.destination.read_bytes() == PAYLOAD
    assert _tmp_siblings(copy_fixture.destination.parent) == []


def _inject_post_publication_fault(h, monkeypatch, target, kind, *, fail_rollback=False):
    """Let the REAL temp -> ``target`` rename happen, then make the read-back of ``target`` see a defect, exactly once.

    ``size`` appends a byte, ``digest`` flips the first byte (same size), ``read-error`` makes ``sha256_file(target)`` raise ``OSError``.
    The move-aside of a previous destination and the rollback rename are untouched, unless ``fail_rollback`` makes every later rename
    INTO ``target`` fail (the one case a rollback cannot undo).
    """
    target, real_replace, real_sha = Path(target), h._replace_with_retry, h.sha256_file
    state = {"published": False, "read": False}

    def replace(source, destination):
        if fail_rollback and state["published"] and Path(destination) == target:
            raise OSError(errno.EIO, "simulated rollback failure")
        real_replace(source, destination)
        if Path(destination) == target and not state["published"]:
            state["published"] = True
            data = target.read_bytes()
            if kind == "size":
                target.write_bytes(data + b"x")
            elif kind == "digest":
                target.write_bytes(_flip_first_byte(data))

    def sha256(path):
        if kind == "read-error" and Path(path) == target and not state["read"]:
            state["read"] = True
            raise OSError(errno.EIO, "simulated read-back failure")
        return real_sha(path)

    monkeypatch.setattr(h, "_replace_with_retry", replace)
    monkeypatch.setattr(h, "sha256_file", sha256)


READ_BACK_FAULTS = [("size", RuntimeError, "failed read-back verification"), ("digest", RuntimeError, "failed read-back verification"),
                    ("read-error", OSError, "simulated read-back failure")]


@pytest.mark.parametrize("fault,error,message", READ_BACK_FAULTS, ids=[case[0] for case in READ_BACK_FAULTS])
def test_a_failed_read_back_restores_the_previous_destination_byte_for_byte(h, copy_fixture, monkeypatch, fault, error, message):
    previous = b"previous destination bytes"
    copy_fixture.destination.write_bytes(previous)
    with monkeypatch.context() as scoped:
        _inject_post_publication_fault(h, scoped, copy_fixture.destination, fault)
        with pytest.raises(error, match=message):
            _copy(h, copy_fixture)
    assert copy_fixture.destination.read_bytes() == previous, "the previously committed file must survive a failed publication"
    assert sorted(path.name for path in copy_fixture.destination.parent.iterdir()) == ["weights.bin"], "no temp or backup sibling may remain"
    _copy(h, copy_fixture)  # once the fault clears, the very same call publishes the new bytes
    assert copy_fixture.destination.read_bytes() == PAYLOAD and _tmp_siblings(copy_fixture.destination.parent) == []


@pytest.mark.parametrize("fault,error,message", READ_BACK_FAULTS, ids=[case[0] for case in READ_BACK_FAULTS])
def test_a_failed_read_back_of_a_first_publication_leaves_no_unverified_destination(h, copy_fixture, monkeypatch, fault, error, message):
    assert not copy_fixture.destination.exists()
    with monkeypatch.context() as scoped:
        _inject_post_publication_fault(h, scoped, copy_fixture.destination, fault)
        with pytest.raises(error, match=message):
            _copy(h, copy_fixture)
    assert list(copy_fixture.destination.parent.iterdir()) == [], "an unverified file must not stay under the final name"


def test_a_rollback_that_itself_fails_keeps_the_previous_version_as_a_sibling_instead_of_deleting_it(h, copy_fixture, monkeypatch):
    previous = b"previous destination bytes"
    copy_fixture.destination.write_bytes(previous)
    with monkeypatch.context() as scoped:
        _inject_post_publication_fault(h, scoped, copy_fixture.destination, "digest", fail_rollback=True)
        with pytest.raises(RuntimeError, match="could not be rolled back") as caught:
            _copy(h, copy_fixture)
    kept = _tmp_siblings(copy_fixture.destination.parent)
    assert len(kept) == 1 and kept[0] in str(caught.value), "the error names the sibling that holds the previous version"
    assert (copy_fixture.destination.parent / kept[0]).read_bytes() == previous


def test_seals_and_atomic_json_are_strict(h, tmp_path):
    sealed = h.seal_document({"a": 1, "b": [1, 2]})
    assert h.has_valid_seal(sealed) and sealed["sha256"] == h.canonical_sha256({"a": 1, "b": [1, 2]})
    assert not h.has_valid_seal({**sealed, "a": 2})
    assert not h.has_valid_seal({**sealed, "sha256": "0" * 64})
    assert not h.has_valid_seal([]) and not h.has_valid_seal({"a": 1})
    assert not h.has_valid_seal({"x": float("nan"), "sha256": "a" * 64})
    path = tmp_path / "sub" / "doc.json"
    h.atomic_json(path, {"b": 1, "a": [1, 2]})
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n") and json.loads(text) == {"a": [1, 2], "b": 1} and text.index('"a"') < text.index('"b"')
    with pytest.raises(ValueError):
        h.atomic_json(path, {"x": float("nan")})
    with pytest.raises(TypeError):
        h.atomic_json(path, {"x": object()})
    assert path.read_text(encoding="utf-8") == text
    assert _tmp_siblings(path.parent) == []


# ------------------------------------------------------------------------------------------------------------------------
# Test 6: staging (only the network callbacks are faked)
# ------------------------------------------------------------------------------------------------------------------------

class FakeHub:
    """A stand-in for ``hf_download``: records ``(repo, filename, revision, repo_type)`` and serves bytes from a scratch directory."""

    def __init__(self, root: Path, contents: dict):
        self.root, self.contents, self.calls, self.fail = Path(root), dict(contents), [], None

    def __call__(self, repo_id, filename, revision, repo_type):
        self.calls.append((repo_id, filename, revision, repo_type))
        if self.fail is not None:
            raise self.fail
        data = self.contents.get((repo_id, filename), b"foreign bytes that match no pin")
        path = self.root / repo_id.replace("/", "__") / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


@pytest.fixture(scope="module")
def real_pins(h):
    return h.load_dplm_pins(h.DEFAULT_PINS_PATH)


def _synthetic_dplm_pins(real_pins, variant):
    """The real repo/revision/file names with tiny synthetic bytes and their true sizes and digests."""
    pins = copy.deepcopy(real_pins)
    entry = pins["variants"][variant]
    contents = {}
    for name, block in entry["files"].items():
        data = (f"{variant}:{name}:".encode() * 40) + b"end"
        block["bytes"], block["sha256"] = len(data), hashlib.sha256(data).hexdigest()
        contents[(entry["repo"], name)] = data
    return pins, entry, contents


def test_the_real_dplm_pins_have_the_staging_contract(real_pins):
    assert set(real_pins["variants"]) == {"dplm_150m", "dplm_650m"}
    for variant, entry in real_pins["variants"].items():
        assert entry["repo"] == f"airkingbd/{variant}"
        assert re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
        assert set(entry["files"]) == {"config.json", "vocab.txt", "pytorch_model.bin"}
        for name, block in entry["files"].items():
            assert type(block["bytes"]) is int and block["bytes"] > 0, name
            assert re.fullmatch(r"[0-9a-f]{64}", block["sha256"]), name


@pytest.mark.parametrize("variant", ["dplm_150m", "dplm_650m"])
def test_staging_with_the_real_pins_requests_the_pinned_files_and_rejects_foreign_bytes(h, real_pins, tmp_path, variant):
    entry = real_pins["variants"][variant]
    hub = FakeHub(tmp_path / "hub", {})
    first_name, first_block = next(iter(entry["files"].items()))
    with pytest.raises(ValueError, match=f"expected {first_block['bytes']}"):
        h.stage_dplm_variant(variant, weights_root=tmp_path / "weights", pins=real_pins, download=hub)
    assert hub.calls == [(entry["repo"], first_name, entry["revision"], "model")]
    assert not (tmp_path / "weights" / variant / first_name).exists(), "foreign bytes must never be published"
    assert _tmp_siblings(tmp_path / "weights") == []


def test_dplm_staging_lifecycle_cached_repaired_and_failure_safe(h, real_pins, tmp_path):
    variant = "dplm_650m"
    pins, entry, contents = _synthetic_dplm_pins(real_pins, variant)
    expected_calls = [(entry["repo"], name, entry["revision"], "model") for name in entry["files"]]
    hub = FakeHub(tmp_path / "hub", contents)
    weights = tmp_path / "weights"
    directory = weights / variant

    first = h.stage_dplm_variant(variant, weights_root=weights, pins=pins, download=hub)
    assert first == {name: "downloaded" for name in entry["files"]}
    assert hub.calls == expected_calls
    for name in entry["files"]:
        assert (directory / name).read_bytes() == contents[(entry["repo"], name)]

    hub.calls.clear()
    assert h.stage_dplm_variant(variant, weights_root=weights, pins=pins, download=hub) == {name: "cached" for name in entry["files"]}
    assert hub.calls == [], "verified files must not be downloaded again"

    target, good = directory / "pytorch_model.bin", contents[(entry["repo"], "pytorch_model.bin")]
    for broken in (_flip_first_byte(good), good[:-1]):  # same-size corruption, then truncation
        target.write_bytes(broken)
        hub.calls.clear()
        status = h.stage_dplm_variant(variant, weights_root=weights, pins=pins, download=hub)
        assert status["pytorch_model.bin"] == "repaired"
        assert [name for name, state in status.items() if state == "cached"] == ["config.json", "vocab.txt"]
        assert hub.calls == [(entry["repo"], "pytorch_model.bin", entry["revision"], "model")]
        assert target.read_bytes() == good

    damaged = _flip_first_byte(good)
    target.write_bytes(damaged)
    hub.fail, hub.calls = RuntimeError("network down"), []
    with pytest.raises(RuntimeError, match="network down"):
        h.stage_dplm_variant(variant, weights_root=weights, pins=pins, download=hub)
    assert target.read_bytes() == damaged, "a failed download must not delete or alter the prior file"
    hub.fail = None
    hub.contents[(entry["repo"], "pytorch_model.bin")] = _flip_first_byte(good)  # downloads, but the bytes are wrong
    with pytest.raises(ValueError, match="SHA-256"):
        h.stage_dplm_variant(variant, weights_root=weights, pins=pins, download=hub)
    assert target.read_bytes() == damaged
    assert _tmp_siblings(directory) == []


def test_abandoned_temp_siblings_are_never_cache_hits_and_old_ones_are_collected(h, real_pins, tmp_path):
    variant = "dplm_150m"
    pins, entry, contents = _synthetic_dplm_pins(real_pins, variant)
    hub = FakeHub(tmp_path / "hub", contents)
    directory = tmp_path / "weights" / variant
    directory.mkdir(parents=True)
    stray = directory / f".config.json.4242.{'a' * 32}.tmp"
    stray.write_bytes(contents[(entry["repo"], "config.json")])  # the RIGHT bytes, but only as an abandoned temp file

    status = h.stage_dplm_variant(variant, weights_root=tmp_path / "weights", pins=pins, download=hub)
    assert status["config.json"] == "downloaded"
    assert (entry["repo"], "config.json", entry["revision"], "model") in hub.calls
    assert stray.exists(), "a recent temp file may belong to a live copy and must be left alone"

    old = time.time() - 7200
    os.utime(stray, (old, old))
    hub.calls.clear()
    assert h.stage_dplm_variant(variant, weights_root=tmp_path / "weights", pins=pins, download=hub) == {
        name: "cached" for name in entry["files"]}
    assert hub.calls == []
    assert not stray.exists(), "a temp sibling older than an hour is collected"


def test_ym0693_staging_uses_the_pinned_dataset_revision_and_the_hub_size(h, tmp_path, monkeypatch):
    assert (h.YM0693_REPO, h.YM0693_FILENAME, h.YM0693_LOCAL_NAME) == ("aalphabio/open-alphaseq", "data/YM_0693/data.parquet", "YM_0693.parquet")
    assert re.fullmatch(r"[0-9a-f]{40}", h.YM0693_REVISION) and re.fullmatch(r"[0-9a-f]{64}", h.YM0693_SHA256)
    content = b"PAR1-synthetic-parquet-bytes" * 30
    monkeypatch.setattr(h, "YM0693_SHA256", hashlib.sha256(content).hexdigest())
    pinned = (h.YM0693_REPO, h.YM0693_FILENAME, h.YM0693_REVISION, "dataset")
    downloads, lookups = [], []
    state = {"fail": None, "served": content, "metadata": {"size": len(content), "commit_hash": h.YM0693_REVISION}}

    def metadata(*args):
        lookups.append(args)
        return state["metadata"]

    def download(*args):
        downloads.append(args)
        if state["fail"] is not None:
            raise state["fail"]
        path = tmp_path / "hub" / "data.parquet"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(state["served"])
        return path

    data_root = tmp_path / "data"
    destination = data_root / "YM_0693.parquet"
    assert h.stage_ym0693(data_root=data_root, download=download, metadata=metadata) == "downloaded"
    assert downloads == [pinned] and lookups == [pinned] and destination.read_bytes() == content

    assert h.stage_ym0693(data_root=data_root, download=download, metadata=metadata) == "cached"
    assert len(downloads) == 1, "a verified parquet is never downloaded again"

    destination.write_bytes(_flip_first_byte(content))
    assert h.stage_ym0693(data_root=data_root, download=download, metadata=metadata) == "repaired"
    assert destination.read_bytes() == content and len(downloads) == 2

    damaged = _flip_first_byte(content)
    destination.write_bytes(damaged)
    state["fail"] = RuntimeError("network down")
    with pytest.raises(RuntimeError, match="network down"):
        h.stage_ym0693(data_root=data_root, download=download, metadata=metadata)
    assert destination.read_bytes() == damaged
    state["fail"], state["served"] = None, damaged
    with pytest.raises(ValueError, match="SHA-256"):
        h.stage_ym0693(data_root=data_root, download=download, metadata=metadata)
    assert destination.read_bytes() == damaged
    assert _tmp_siblings(data_root) == []

    state["metadata"] = {"size": len(content), "commit_hash": "f" * 40}
    before = len(downloads)
    with pytest.raises(ValueError, match="not the pinned"):
        h.stage_ym0693(data_root=data_root, download=download, metadata=metadata)
    assert len(downloads) == before, "a metadata commit mismatch must stop before any download"
    state["metadata"], state["served"] = {"size": len(content), "commit_hash": None}, content
    assert h.stage_ym0693(data_root=data_root, download=download, metadata=metadata) == "repaired"  # a missing commit id is accepted


PIGGEN_NAMES = {"README.md", "config.json", "generation_config.json", "model.safetensors", "special_tokens_map.json",
                "tokenizer.json", "tokenizer_config.json"}


def test_the_real_piggen_manifest_lists_seven_prefixed_files(h):
    manifest = json.loads(h.DEFAULT_PIGGEN_MANIFEST.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["release_version"])
    assert len(manifest["files"]) == 7
    assert {entry["relative_path"] for entry in manifest["files"]} == {f"piggen/{name}" for name in PIGGEN_NAMES}
    for entry in manifest["files"]:
        assert type(entry["size_bytes"]) is int and entry["size_bytes"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])


def test_piggen_staging_strips_the_prefix_and_follows_the_same_verified_lifecycle(h, tmp_path):
    manifest = json.loads(h.DEFAULT_PIGGEN_MANIFEST.read_text(encoding="utf-8"))
    contents = {}
    for entry in manifest["files"]:
        name = entry["relative_path"].removeprefix("piggen/")
        data = (f"piggen:{name}:".encode() * 30) + b"end"
        entry["size_bytes"], entry["sha256"] = len(data), hashlib.sha256(data).hexdigest()
        contents[(h.PIGGEN_REPO, name)] = data
    synthetic_manifest = tmp_path / "piggen_backbone.json"
    synthetic_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    ordered = [entry["relative_path"].removeprefix("piggen/") for entry in manifest["files"]]
    hub = FakeHub(tmp_path / "hub", contents)
    weights = tmp_path / "weights"

    status = h.stage_piggen(weights_root=weights, manifest_path=synthetic_manifest, download=hub)
    assert set(status) == PIGGEN_NAMES and set(status.values()) == {"downloaded"}
    assert not any(name.startswith("piggen/") for name in status)
    assert hub.calls == [(h.PIGGEN_REPO, name, manifest["release_version"], "model") for name in ordered]
    for name in ordered:
        assert (weights / "piggen" / name).read_bytes() == contents[(h.PIGGEN_REPO, name)]

    hub.calls.clear()
    assert set(h.stage_piggen(weights_root=weights, manifest_path=synthetic_manifest, download=hub).values()) == {"cached"}
    assert hub.calls == []

    victim = weights / "piggen" / "model.safetensors"
    victim.write_bytes(_flip_first_byte(victim.read_bytes()))
    status = h.stage_piggen(weights_root=weights, manifest_path=synthetic_manifest, download=hub)
    assert status["model.safetensors"] == "repaired" and {s for n, s in status.items() if n != "model.safetensors"} == {"cached"}
    assert hub.calls == [(h.PIGGEN_REPO, "model.safetensors", manifest["release_version"], "model")]
    assert victim.read_bytes() == contents[(h.PIGGEN_REPO, "model.safetensors")]

    damaged = _flip_first_byte(victim.read_bytes())
    victim.write_bytes(damaged)
    hub.fail = RuntimeError("network down")
    with pytest.raises(RuntimeError, match="network down"):
        h.stage_piggen(weights_root=weights, manifest_path=synthetic_manifest, download=hub)
    assert victim.read_bytes() == damaged
    assert _tmp_siblings(weights) == []


# ------------------------------------------------------------------------------------------------------------------------
# Test 7: Emibetuzumab panel validation and atomic publication
# ------------------------------------------------------------------------------------------------------------------------

AMINO = "ACDEFGHIKLMNPQRSTVWY"
EMI_SITES_VH = [32, 49, 54, 55, 56, 98, 100, 103]
_EMI_PARENT_UNIT = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
_EMI_LIGHT_UNIT = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGQGTKVEIK"


def _build_valid_emi_panel() -> dict:
    parent = (_EMI_PARENT_UNIT * 2)[:120]
    assert len(parent) > max(EMI_SITES_VH)
    rows = []
    for index in range(3945):
        sequence = list(parent)
        for rank, site in enumerate(EMI_SITES_VH):
            sequence[site] = AMINO[(index // 20 ** rank) % 20]  # indices below 8000 differ in the first three sites alone
        rows.append({
            "sequence_id": f"emi_{index:05d}", "role": "train" if index < 3302 else "test", "vh_sequence": "".join(sequence),
            "ant_binding": index % 2, "ova_binding": (index // 2) % 2, "pI_seq": 7.0 + (index % 100) / 100.0,
        })
    return {
        "schema": "emibetuzumab-portable-panel/1", "split": "three_site_groups", "parent_vh": parent,
        "fixed_vl": (_EMI_LIGHT_UNIT * 2)[:107], "edit_sites_vh": list(EMI_SITES_VH), "rows": rows,
        "n_total": 3945, "n_train": 3302, "n_test": 643,
    }


@pytest.fixture(scope="module")
def valid_panel():
    return _build_valid_emi_panel()


@pytest.fixture(scope="module")
def valid_panel_bytes(valid_panel):
    return json.dumps(valid_panel, sort_keys=True).encode("utf-8")


def test_a_valid_panel_validates_publishes_atomically_and_republishes_idempotently(h, valid_panel, valid_panel_bytes, tmp_path):
    assert h.validate_emibetuzumab_panel_data(valid_panel) == {
        "rows": 3945, "n_train": 3302, "n_test": 643, "parent_length": len(valid_panel["parent_vh"])}
    source = tmp_path / "src" / "panel.json"
    source.parent.mkdir()
    source.write_bytes(valid_panel_bytes)
    destination = tmp_path / "data" / h.EMI_PANEL_NAME
    digest = h.publish_emibetuzumab_panel(source, destination)
    assert digest == hashlib.sha256(valid_panel_bytes).hexdigest() == h.sha256_file(destination)
    assert destination.read_bytes() == valid_panel_bytes
    assert sorted(path.name for path in destination.parent.iterdir()) == [h.EMI_PANEL_NAME]

    assert h.publish_emibetuzumab_panel(destination, destination) == digest  # in place: validate and report, rewrite nothing
    assert destination.read_bytes() == valid_panel_bytes
    assert h.publish_emibetuzumab_panel(source, destination) == digest      # identical content from elsewhere
    assert sorted(path.name for path in destination.parent.iterdir()) == [h.EMI_PANEL_NAME]


def test_a_different_valid_panel_never_silently_replaces_the_published_one(h, valid_panel, valid_panel_bytes, tmp_path):
    destination = tmp_path / "data" / h.EMI_PANEL_NAME
    destination.parent.mkdir()
    destination.write_bytes(valid_panel_bytes)
    other = copy.deepcopy(valid_panel)
    other["rows"][0]["pI_seq"] = 9.5
    source = tmp_path / "other.json"
    source.write_text(json.dumps(other), encoding="utf-8")
    h.validate_emibetuzumab_panel_data(other)
    with pytest.raises(FileExistsError):
        h.publish_emibetuzumab_panel(source, destination)
    assert destination.read_bytes() == valid_panel_bytes
    assert _tmp_siblings(destination.parent) == []


def _edit_row(index, **changes):
    def mutate(document):
        document["rows"][index].update(changes)
    return mutate


def _edit_top(**changes):
    def mutate(document):
        document.update(changes)
    return mutate


def _edit_sequence(row, edit):
    def mutate(document):
        sequence = list(document["rows"][row]["vh_sequence"])
        edit(sequence)
        document["rows"][row]["vh_sequence"] = "".join(sequence)
    return mutate


def _set_char(position, value):
    def edit(sequence):
        sequence[position] = value
    return edit


def _outside_the_sites(sequence):
    sequence[10] = "W" if sequence[10] != "W" else "Y"


def _pop_row(document):
    document["rows"].pop()


def _swap_roles(document):
    document["rows"][0]["role"] = "test"  # headers stay 3302/643 but the roles now count 3301/644


def _duplicate_first_site_ids(document):
    document["rows"][5]["sequence_id"] = document["rows"][4]["sequence_id"]


def _duplicate_vh(document):
    document["rows"][5]["vh_sequence"] = document["rows"][4]["vh_sequence"]


def _extra_row_key(document):
    document["rows"][2]["unexpected"] = 1


REJECTIONS = [
    ("header-n_train", _edit_top(n_train=3301), "n_train must be the integer 3302"),
    ("header-n_total", _edit_top(n_total=3944), "n_total must be the integer 3945"),
    ("header-n_test-float", _edit_top(n_test=643.0), "n_test must be the integer 643"),
    ("header-n_train-bool", _edit_top(n_train=True), "n_train must be the integer 3302"),
    ("row-count", _pop_row, "rows must be a list of 3945"),
    ("role-counts", _swap_roles, "role counts are"),
    ("duplicate-sequence-id", _duplicate_first_site_ids, "duplicate sequence_id"),
    ("empty-sequence-id", _edit_row(3, sequence_id=""), "empty or duplicate sequence_id"),
    ("duplicate-vh-sequence", _duplicate_vh, "repeats a vh_sequence"),
    ("invalid-role", _edit_row(0, role="validation"), "only 'train' and 'test'"),
    ("non-canonical-residue", _edit_sequence(6, _set_char(EMI_SITES_VH[0], "X")), "non-canonical residues"),
    ("wrong-vh-length-long", _edit_sequence(3, lambda sequence: sequence.append("A")), "has length"),
    ("wrong-vh-length-short", _edit_sequence(3, lambda sequence: sequence.pop()), "has length"),
    ("mutation-outside-edit-sites", _edit_sequence(7, _outside_the_sites), "outside the edit sites"),
    ("ant-binding-bool", _edit_row(1, ant_binding=True), "must be the integer 0 or 1"),
    ("ant-binding-two", _edit_row(1, ant_binding=2), "must be the integer 0 or 1"),
    ("ant-binding-float", _edit_row(1, ant_binding=1.0), "must be the integer 0 or 1"),
    ("ant-binding-text", _edit_row(1, ant_binding="1"), "must be the integer 0 or 1"),
    ("ova-binding-none", _edit_row(1, ova_binding=None), "must be the integer 0 or 1"),
    ("ova-binding-bool", _edit_row(1, ova_binding=False), "must be the integer 0 or 1"),
    ("pI-nan", _edit_row(2, pI_seq=float("nan")), "finite number"),
    ("pI-inf", _edit_row(2, pI_seq=float("inf")), "finite number"),
    ("pI-negative-inf", _edit_row(2, pI_seq=float("-inf")), "finite number"),
    ("pI-bool", _edit_row(2, pI_seq=True), "finite number"),
    ("pI-text", _edit_row(2, pI_seq="7.0"), "finite number"),
    ("row-extra-key", _extra_row_key, "must be an object with exactly"),
    ("wrong-schema", _edit_top(schema="emibetuzumab-portable-panel/2"), "schema must be"),
    ("wrong-split", _edit_top(split="random"), "split must be"),
    ("wrong-edit-sites", _edit_top(edit_sites_vh=list(reversed(EMI_SITES_VH))), "edit_sites_vh must be exactly"),
    ("non-canonical-parent", _edit_top(parent_vh="XXXX"), "parent_vh must be"),
    ("empty-light", _edit_top(fixed_vl=""), "fixed_vl must be"),
]


@pytest.mark.parametrize("mutate,message", [(m, msg) for _, m, msg in REJECTIONS], ids=[name for name, _, _ in REJECTIONS])
def test_a_defective_panel_is_rejected_before_publication_and_the_prior_panel_survives(
        h, valid_panel, valid_panel_bytes, tmp_path, mutate, message):
    document = copy.deepcopy(valid_panel)
    mutate(document)
    with pytest.raises(ValueError, match=message):
        h.validate_emibetuzumab_panel_data(document)

    source = tmp_path / "src" / "panel.json"
    source.parent.mkdir()
    source.write_text(json.dumps(document), encoding="utf-8")  # NaN and Infinity are written as the bare tokens json emits by default
    destination = tmp_path / "data" / h.EMI_PANEL_NAME
    destination.parent.mkdir()
    destination.write_bytes(valid_panel_bytes)
    with pytest.raises(ValueError):
        h.publish_emibetuzumab_panel(source, destination)
    assert destination.read_bytes() == valid_panel_bytes
    assert _tmp_siblings(destination.parent) == []
    assert sorted(path.name for path in destination.parent.iterdir()) == [h.EMI_PANEL_NAME]


@pytest.mark.parametrize("raw", [
    b'{"schema": "emibetuzumab-portable-panel/1", "rows": [',
    b"\xff\xfe\x00not utf-8",
    b'{"a": 1, "a": 2}',
    b'{"rows": NaN}',
    b"[]",
    b"",
], ids=["truncated-json", "not-utf8", "duplicate-keys", "nan-constant", "not-an-object", "empty"])
def test_a_malformed_panel_file_is_rejected_without_touching_the_destination(h, valid_panel_bytes, tmp_path, raw):
    source = tmp_path / "src" / "panel.json"
    source.parent.mkdir()
    source.write_bytes(raw)
    destination = tmp_path / "data" / h.EMI_PANEL_NAME
    destination.parent.mkdir()
    destination.write_bytes(valid_panel_bytes)
    with pytest.raises(ValueError):
        h.publish_emibetuzumab_panel(source, destination)
    assert destination.read_bytes() == valid_panel_bytes
    assert _tmp_siblings(destination.parent) == []
    missing = tmp_path / "data2" / h.EMI_PANEL_NAME
    with pytest.raises(ValueError):
        h.publish_emibetuzumab_panel(source, missing)
    assert not missing.exists() and not missing.parent.exists()


def test_validation_rejects_a_damaged_panel_in_place_and_leaves_it_untouched(h, valid_panel, tmp_path):
    document = copy.deepcopy(valid_panel)
    document["rows"][9]["role"] = "oops"
    path = tmp_path / h.EMI_PANEL_NAME
    path.write_text(json.dumps(document), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="only 'train' and 'test'"):
        h.publish_emibetuzumab_panel(path, path)
    assert path.read_bytes() == before


# ------------------------------------------------------------------------------------------------------------------------
# Tests 8-9: O10 end to end on CPU, against the REAL unconditioned audit
# ------------------------------------------------------------------------------------------------------------------------

_HEAVY_UNIT = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
_LIGHT_UNIT = "DIQMTQSPSSLSASVGDRVTITCQASQDINNYLNWYQQKPGKAPKLLIYYTSRLHSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQYNSYPWTFGQGTKVEIK"
LINKER = "GGGGSGGGGSGGGGS"
YM_WT = (_HEAVY_UNIT * 2)[:125] + LINKER + (_LIGHT_UNIT * 2)[:107]
assert len(YM_WT) == 247 and YM_WT[125:140] == LINKER

#: member -> (human replicate affinities or None, mouse replicate affinities or None); a hit is a log10 Kd <= 1.0
O10_MEMBERS = {
    "m000": ([0.4, 0.6], [2.0]), "m001": ([1.5], [0.7]), "m002": ([0.9], [0.9]), "m003": ([0.4], [0.4]),
    "m003_dup": ([2.0], [0.4]),                       # alias of m003 that DISAGREES on human under all_pass
    "m004": ([1.0], [1.0000001]), "m005": ([3.0], [3.0]), "m006": ([0.1], None), "m007": ([0.8], [0.8]),
    "m007_dup": ([0.8], [5.0]),                       # alias of m007 that DISAGREES on mouse under all_pass
    "m008": (None, [0.5]), "m009": (None, None), "m010": ("below-background", [0.3]), "m011": ("nan", "too-few-replicates"),
}
O10_ALIASES = {"m003_dup": "m003", "m007_dup": "m007"}
O10_UNIQUE, O10_COHORT_IDS, O10_SLOTS = 12, 14, 5


def _o10_mutants() -> dict:
    rng = random.Random(20261204)
    wild_window = YM_WT[96:114]
    seen, windows = {wild_window}, []
    while len(windows) < O10_UNIQUE:
        window = "".join(rng.choice(AMINO) for _ in range(18))
        if window not in seen:
            seen.add(window)
            windows.append(window)
    return {f"m{i:03d}": YM_WT[:96] + window + YM_WT[114:] for i, window in enumerate(windows)}


def build_o10_frame(h, pd):
    """A YM_0693-format table: the WT, a 14-id cohort (12 unique sequences), and distractors that the cohort rules must drop."""
    human, mouse = h.YM0693_HUMAN_COLUMN, h.YM0693_MOUSE_COLUMN
    mutants = _o10_mutants()
    records = []

    def add(description, sequence, column, affinity, *, above=True, enough=True):
        records.append({"mata_description": description, "mata_sequence": sequence, "matalpha_description": column,
                        "above_background": above, "sufficient_replicate_observations": enough, "alphaseq_affinity": affinity})

    add("wt_TIGIT", YM_WT, human, 0.2)
    add("wt_TIGIT", YM_WT, mouse, 0.3)
    for member, (human_values, mouse_values) in O10_MEMBERS.items():
        sequence = mutants[member.split("_")[0]]
        for column, values in ((human, human_values), (mouse, mouse_values)):
            if values is None:
                continue
            if values == "below-background":
                add(member, sequence, column, 0.1, above=False)
            elif values == "nan":
                add(member, sequence, column, float("nan"))
            elif values == "too-few-replicates":
                add(member, sequence, column, 0.1, enough=False)
            else:
                for value in values:
                    add(member, sequence, column, value)
    add("m000", mutants["m000"], "TIGIT_Other", 0.01)  # a third target is never read
    # m009 has no human AND no mouse record, so the loop above emits no row for it and it would silently vanish from the table
    # (13 cohort ids, not 14). It must stay a binder that is merely unmeasured on both read targets: give it a third-target row.
    add("m009", mutants["m009"], "TIGIT_Other", 0.02)
    outside = YM_WT[:50] + ("A" if YM_WT[50] != "A" else "C") + YM_WT[51:]
    in_linker = YM_WT[:130] + ("A" if YM_WT[130] != "A" else "C") + YM_WT[131:]
    for description, sequence in (("d_outside_window", outside), ("d_in_linker", in_linker), ("d_short", YM_WT[:240]),
                                  ("d_no_sequence", None), ("d_parent_copy", YM_WT)):
        for column in (human, mouse):
            add(description, sequence, column, 0.05)
    return pd.DataFrame.from_records(records)


def _o10_kwargs(h, base: Path, parquet: Path, base_identity: dict) -> dict:
    return dict(
        weights_dir=base / "unused_weights", pins_path=h.DEFAULT_PINS_PATH, parquet=parquet, device="cpu", score_batch_size=4,
        local_scratch_dir=base / "scratch", expected_base_identity=base_identity, expected_cohort_ids=O10_COHORT_IDS,
        slot_budget=O10_SLOTS, expected_parquet_sha256=None,
    )


@pytest.fixture(scope="module")
def o10_world(h, tmp_path_factory):
    """One REAL O10 run (tiny random CPU DPLMPolicy through the real audit), shared read-only by the tests below."""
    import pandas as pd

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        base = tmp_path_factory.mktemp("o10_world")
        parquet = base / "YM_0693_synthetic.parquet"
        build_o10_frame(h, pd).to_parquet(parquet, index=False)
        policy = make_tiny_dplm_policy()
        base_identity = copy.deepcopy(policy.model.base_identity)
        batch_sizes, builds = [], []
        original = policy.score_sequences

        def counting(seqs, **kwargs):
            batch = list(seqs)
            batch_sizes.append(len(batch))
            return original(batch, **kwargs)

        policy.score_sequences = counting

        def factory():
            builds.append(1)
            return policy

        kwargs = _o10_kwargs(h, base, parquet, base_identity)
        output_dir = base / "out"
        result = h.run_ym0693_null_control(output_dir=output_dir, policy_factory=factory, **kwargs)
    return SimpleNamespace(base=base, parquet=parquet, kwargs=kwargs, output_dir=output_dir, result=result,
                           batch_sizes=batch_sizes, builds=builds, base_identity=base_identity)


def test_prepared_cohort_applies_the_wt_linker_window_dedup_and_alias_rules(h):
    import pandas as pd

    prepared = h.prepare_ym0693_o10_cohort(build_o10_frame(h, pd), panel_sha256="a" * 64,
                                           expected_cohort_ids=O10_COHORT_IDS, slot_budget=O10_SLOTS)
    assert prepared.cohort_ids == O10_COHORT_IDS and prepared.unique_sequences == O10_UNIQUE
    assert prepared.aliases == O10_ALIASES
    assert prepared.frame.ids == tuple(f"m{i:03d}" for i in range(O10_UNIQUE))
    assert not any(identifier.startswith("d_") for identifier in prepared.frame.ids)
    mutants = _o10_mutants()
    first = prepared.frame.sequences["m000"]
    assert first.heavy == mutants["m000"][:125] and first.light == mutants["m000"][140:]
    assert tuple(first.edit_sites) == tuple(("H", i) for i in range(96, 114))
    assert [target.name for target in prepared.targets] == ["human_tigit", "mouse_tigit"]
    assert [target.column for target in prepared.targets] == [h.YM0693_HUMAN_COLUMN, h.YM0693_MOUSE_COLUMN]

    column, human, options = prepared.assay_loader(h.YM0693_HUMAN_COLUMN)
    assert column == h.YM0693_HUMAN_COLUMN and options == {"units": {"requested": None, "downstream": None}}
    assert human["m000"] == (True, None)           # replicates average to 0.5
    assert human["m001"] == (False, None)
    assert human["m004"] == (True, None)           # exactly 1.0 is a hit
    assert human["m003"] == (True, None) and human["m003_dup"] == (False, None)
    for unmeasured in ("m008", "m009", "m010", "m011"):  # absent, absent, below background, NaN affinity
        assert human[unmeasured] == (None, None), unmeasured
    assert not any(key.startswith("d_") for key in human)
    _, mouse, _ = prepared.assay_loader(h.YM0693_MOUSE_COLUMN)
    assert mouse["m004"] == (False, None)          # just above the threshold
    assert mouse["m007"] == (True, None) and mouse["m007_dup"] == (False, None)
    for unmeasured in ("m006", "m009", "m011"):
        assert mouse[unmeasured] == (None, None), unmeasured
    assert prepared.evaluation_spec["panel_sha256"] == "a" * 64 and prepared.evaluation_spec["downstream_endpoint"] is None


def test_o10_runs_two_request_blind_passes_with_identical_bookings_and_zero_contrasts(h, o10_world):
    from smallAntibodyGen.eval_harness.unconditioned_audit import verify_unconditioned_audit

    world, result = o10_world, o10_world.result
    assert result["status"] == "completed" and result["contrasts"] == ZERO_CONTRASTS
    assert result["candidates"] == O10_UNIQUE and result["slots"] == O10_SLOTS
    assert world.builds == [1], "the policy is built exactly once"
    assert world.batch_sizes == [O10_UNIQUE, O10_UNIQUE], "two independent scoring passes over the whole frame"

    audit_dir = world.output_dir / "o10_audit"
    names = {path.name for path in audit_dir.iterdir()}
    assert names >= {"evaluation_protocol.json", "freeze_manifest.json", "frozen_0.json", "frozen_1.json", "audit.json",
                     "report_0_0.json", "report_0_1.json", "report_1_0.json", "report_1_1.json"}
    verified = verify_unconditioned_audit(audit_dir, expected_protocol_sha256=result["protocol_sha256"])
    assert verified["sha256"] == result["audit_sha256"]
    assert verified["diagonal_minus_off_diagonal"] == ZERO_CONTRASTS

    frozen = [json.loads((audit_dir / f"frozen_{i}.json").read_text(encoding="utf-8")) for i in (0, 1)]
    assert frozen[0]["bookings"] == frozen[1]["bookings"] and frozen[0]["slots"] == frozen[1]["slots"] == O10_SLOTS
    assert [item["provenance"]["booking_index"] for item in frozen] == [0, 1]
    assert frozen[0]["provenance"]["scores_sha256"] == frozen[1]["provenance"]["scores_sha256"]
    assert all(item["provenance"]["request_condition"] is None for item in frozen)

    columns = [h.YM0693_HUMAN_COLUMN, h.YM0693_MOUSE_COLUMN]
    reports = {(i, j): json.loads((audit_dir / f"report_{i}_{j}.json").read_text(encoding="utf-8")) for i in (0, 1) for j in (0, 1)}
    for (i, j), report in reports.items():
        assert report["evaluation_column"] == columns[j]
        assert len(report["slots"]) == O10_SLOTS
        assert all(slot["downstream"] is None for slot in report["slots"]), f"cell {i},{j} reports a downstream verdict"
        assert report["joins"]["aliases_applied"] == O10_ALIASES
    for j in (0, 1):  # the two request-blind rows are the same record in each evaluation column
        assert reports[0, j]["counts"] == reports[1, j]["counts"]
        assert [(s["booked"], s["identity"], s["status"], s["requested"]) for s in reports[0, j]["slots"]] == [
            (s["booked"], s["identity"], s["status"], s["requested"]) for s in reports[1, j]["slots"]]
    assert any(item["identity"] == "m003" for item in reports[0, 0]["joins"]["ambiguous"])  # conflicting aliases, all_pass decided
    assert any(item["identity"] == "m007" for item in reports[0, 1]["joins"]["ambiguous"])


def test_o10_completion_record_is_sealed_and_matches_the_audit_on_disk(h, o10_world):
    world, result = o10_world, o10_world.result
    completion_path = world.output_dir / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert h.has_valid_seal(completion) and completion["schema"] == h.O10_COMPLETION_SCHEMA
    assert completion["sha256"] == result["completion_sha256"]
    assert completion["contrasts"] == ZERO_CONTRASTS
    assert (completion["candidates"], completion["slots"], completion["cohort_ids"]) == (O10_UNIQUE, O10_SLOTS, O10_COHORT_IDS)
    assert completion["panel_sha256"] == h.sha256_file(world.parquet)
    assert completion["protocol_sha256"] == result["protocol_sha256"] and completion["audit_sha256"] == result["audit_sha256"]
    assert completion["base_identity"] == world.base_identity
    audit_dir = world.output_dir / "o10_audit"
    assert completion["artifacts"] == {path.name: {"bytes": path.stat().st_size, "sha256": h.sha256_file(path)}
                                       for path in sorted(audit_dir.iterdir()) if path.is_file()}
    assert sorted(path.name for path in world.output_dir.iterdir()) == ["completion.json", "o10_audit"]
    assert list((world.base / "scratch").iterdir()) == [], "local scratch is removed after the audit is promoted"


def _reuse(h, world, output_dir, **overrides):
    def forbidden():
        raise AssertionError("the policy must not be built when a verified or damaged O10 chain exists")

    kwargs = {**world.kwargs, **overrides}
    return h.run_ym0693_null_control(output_dir=output_dir, policy_factory=forbidden, **kwargs)


@pytest.fixture()
def o10_copy(o10_world, tmp_path):
    output_dir = tmp_path / "out"
    shutil.copytree(o10_world.output_dir, output_dir)
    return output_dir


def test_a_verified_o10_result_is_returned_before_any_policy_is_built(h, o10_world, o10_copy):
    before = _tree_digest(o10_copy)
    again = _reuse(h, o10_world, o10_copy)
    assert again["status"] == "verified_existing" and again["contrasts"] == ZERO_CONTRASTS
    assert again["audit_sha256"] == o10_world.result["audit_sha256"]
    assert again["completion_sha256"] == o10_world.result["completion_sha256"]
    assert again["protocol_sha256"] == o10_world.result["protocol_sha256"]
    assert (again["candidates"], again["slots"]) == (O10_UNIQUE, O10_SLOTS)
    assert _tree_digest(o10_copy) == before, "verifying must not rewrite anything"


def test_reuse_under_a_different_pinned_policy_identity_is_refused(h, o10_world, o10_copy):
    other = {**o10_world.base_identity, "variant": "some-other-policy"}
    with pytest.raises(ValueError, match="different policy/pin identity"):
        _reuse(h, o10_world, o10_copy, expected_base_identity=other)


def _rewrite_json(path: Path, edit) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append(path: Path, extra: bytes) -> None:
    path.write_bytes(path.read_bytes() + extra)


TAMPERS = {
    "protocol-semantic": lambda audit, completion: _rewrite_json(audit / "evaluation_protocol.json", lambda d: d.update(aggregation="any_pass")),
    "protocol-bytes": lambda audit, completion: _append(audit / "evaluation_protocol.json", b"\n"),
    "alias-rules": lambda audit, completion: _rewrite_json(audit / "evaluation_protocol.json", lambda d: d.update(aliases_sha256="0" * 64)),
    "report-semantic": lambda audit, completion: _rewrite_json(audit / "report_0_0.json", lambda d: d["slots"][0].update(downstream=True)),
    "report-bytes": lambda audit, completion: _append(audit / "report_1_1.json", b"\n"),
    "audit-summary-bytes": lambda audit, completion: _append(audit / "audit.json", b"\n"),
    "completion-semantic": lambda audit, completion: _rewrite_json(completion, lambda d: d["contrasts"].update(joint_hits=1)),
    "completion-deleted": lambda audit, completion: completion.unlink(),
    "extra-file-in-audit": lambda audit, completion: (audit / "stray.txt").write_text("not part of the audit", encoding="utf-8"),
}


@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_tampering_with_a_committed_o10_chain_raises_and_is_never_silently_repaired(h, o10_world, o10_copy, name):
    TAMPERS[name](o10_copy / "o10_audit", o10_copy / "completion.json")
    tampered = _tree_digest(o10_copy)
    with pytest.raises(LOUD) as raised:
        _reuse(h, o10_world, o10_copy)
    assert str(raised.value), "a refusal must say why"
    assert _tree_digest(o10_copy) == tampered, "the damaged chain must be left exactly as found"


def test_a_pinned_or_changed_parquet_cannot_reuse_a_committed_chain(h, o10_world, o10_copy, tmp_path):
    import pandas as pd

    with pytest.raises(ValueError, match="does not match the pinned"):
        _reuse(h, o10_world, o10_copy, expected_parquet_sha256="0" * 64)
    changed = tmp_path / "changed.parquet"
    frame = build_o10_frame(h, pd)
    extra = {**frame.iloc[0].to_dict(), "mata_description": "d_extra", "mata_sequence": YM_WT[:200]}  # a distractor: the cohort is unchanged
    pd.concat([frame, pd.DataFrame([extra])], ignore_index=True).to_parquet(changed, index=False)
    assert h.sha256_file(changed) != h.sha256_file(o10_world.parquet)
    before = _tree_digest(o10_copy)
    with pytest.raises(LOUD):
        _reuse(h, o10_world, o10_copy, parquet=changed)
    assert _tree_digest(o10_copy) == before


def _frame_with_wt(h, pd, sequence):
    frame = build_o10_frame(h, pd)
    frame.loc[frame["mata_description"].astype(str).str.startswith("wt_"), "mata_sequence"] = sequence
    return frame


def test_cohort_preparation_refuses_a_missing_multiple_misshapen_or_unlinked_wt(h):
    import pandas as pd

    def prepare(frame, **overrides):
        defaults = {"panel_sha256": "a" * 64, "expected_cohort_ids": O10_COHORT_IDS, "slot_budget": O10_SLOTS, **overrides}
        return h.prepare_ym0693_o10_cohort(frame, **defaults)

    good = build_o10_frame(h, pd)
    no_wt = good[~good["mata_description"].astype(str).str.startswith("wt_")]
    with pytest.raises(ValueError, match="found 0"):
        prepare(no_wt)
    second = good.iloc[[0]].copy()
    second["mata_description"], second["mata_sequence"] = "wt_second", YM_WT[:-1] + ("A" if YM_WT[-1] != "A" else "C")
    with pytest.raises(ValueError, match="found 2"):
        prepare(pd.concat([good, second], ignore_index=True))
    with pytest.raises(ValueError, match="length 246"):
        prepare(_frame_with_wt(h, pd, YM_WT[:-1]))
    with pytest.raises(ValueError, match="linker"):
        prepare(_frame_with_wt(h, pd, YM_WT[:125] + "GGGGSGGGGSGGGGA" + YM_WT[140:]))
    with pytest.raises(ValueError, match="expected 99 cohort ids, found 14"):
        prepare(good, expected_cohort_ids=99)
    with pytest.raises(ValueError, match="exceeds"):
        prepare(good, slot_budget=O10_UNIQUE + 1)


# ------------------------------------------------------------------------------------------------------------------------
# Test 10: parity reporting and validation (REAL tiny random parity runs, CPU fp32, single_eos)
# ------------------------------------------------------------------------------------------------------------------------

PARITY_TOLERANCE = {"hidden": 1e-5, "logits": 1e-5}
#: The tiny fixture's prespecified seed. It is deliberately NOT the production default (0), so the seed check has something to refuse.
PARITY_WORLD_SEED = 3
PARITY_REFERENCE = {"name": "transformers.EsmForMaskedLM", "implementation": "transformers.models.esm.modeling_esm.EsmForMaskedLM",
                    "revision": "transformers==0.0-test"}


def parity_constructs():
    """Paired + heavy-only constructs of three different lengths (so padding is real); the same shapes the harness tests use."""
    from smallAntibodyGen.experiments import her2_routes_serial as serial

    heavy, light = serial.HEAVY, serial.LIGHT

    def build(h_seq, l_seq, sites, record):
        return serial.Construct(h_seq, l_seq, tuple(sites), source="synthetic", record_id=record)

    return [
        build("QVQLVESGGGLVQ", "DIQMTQSPSSLSA", [(heavy, i) for i in range(3, 9)] + [(light, 2), (light, 3)], "paired-long"),
        build("QVQLQESGPG", "EIVLTQSPG", [(heavy, 2), (heavy, 3), (heavy, 4), (light, 1)], "paired-short"),
        build("EVQLVESGGGLVQPG", "", [(heavy, 4), (heavy, 5), (heavy, 6), (heavy, 7), (heavy, 8)], "heavy-only"),
    ]


@pytest.fixture(scope="module")
def parity_world(h, tmp_path_factory):
    """Four REAL parity reports over one prespecification: passed, failed, incomplete and shape-mismatch."""
    import torch
    from smallAntibodyGen.policies import parity

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        directory = tmp_path_factory.mktemp("parity_world")
        pins = h.load_dplm_pins(h.DEFAULT_PINS_PATH)
        # The prespecified seed is part of the qualification scope: the expected scope carries the SAME seed as the prespecification.
        scope = h.expected_parity_scope(pins["variants"]["dplm_650m"], PARITY_REFERENCE, seed=PARITY_WORLD_SEED)
        expected = {**scope, "backend": "torch-cpu", "dtype": "fp32", "device": "cpu", "tolerance": dict(PARITY_TOLERANCE)}

        def prespecify(name, seed, rationale=h.PARITY_RATIONALE):
            path = directory / name
            parity.prespecify(path, native=expected["native"], reference=expected["reference"], backend=expected["backend"],
                              dtype=expected["dtype"], device=expected["device"], token_layout="single_eos",
                              tolerance=expected["tolerance"], rationale=rationale, seed=seed)
            return path

        # ``other_spec`` is valid, has the SAME scope and seed, and differs only in its rationale (hence its digest): a report bound to
        # ``spec`` must be refused against it for the BINDING, not for an unrelated scope mismatch.
        spec = prespecify("prespec.json", PARITY_WORLD_SEED)
        other_spec = prespecify("prespec_other.json", PARITY_WORLD_SEED,
                                rationale="A different but equally deliberate rationale, written before any comparison was seen.")
        model = make_tiny_native_model()
        twin = parity.native_forward(copy.deepcopy(model))

        def shifted_logits(ids):
            out = twin(ids)
            return {"hidden": out["hidden"], "logits": out["logits"] + 1.0}

        def widened_hidden(ids):
            out = twin(ids)
            return {"hidden": torch.cat([out["hidden"], out["hidden"][..., :1]], dim=-1), "logits": out["logits"]}

        references = {"passed": twin, "failed": shifted_logits, "incomplete": None, "shape": widened_hidden}
        reports = {}
        for label, reference in references.items():
            reports[label] = directory / f"report_{label}.json"
            parity.run_parity(spec, parity.native_forward(model), reference, parity_constructs(), output=reports[label],
                              invocation=f"pytest tiny parity fixture ({label})")
    return SimpleNamespace(directory=directory, expected=expected, spec=spec, other_spec=other_spec, reports=reports)


def _validate(h, world, label, **overrides):
    return h.validate_parity_report(overrides.get("report", world.reports[label]), overrides.get("spec", world.spec),
                                    expected=overrides.get("expected", world.expected))


def test_a_real_passing_report_validates_and_summarises_without_paths(h, parity_world, tmp_path):
    facts = _validate(h, parity_world, "passed")
    raw = json.loads(parity_world.reports["passed"].read_text(encoding="utf-8"))
    assert facts["status"] == "passed" and facts["case_count"] == 6
    assert facts["summary"] == {"passed": 6, "failed": 0, "documented_exception": 0}
    assert facts["max_abs_hidden_diff"] == 0.0 and facts["max_abs_logits_diff"] == 0.0
    assert facts["report_sha256"] == raw["sha256"] and facts["prespecification_sha256"] == raw["prespecification_sha256"]
    for key in ("native", "reference", "token_layout", "tolerance"):
        assert facts[key] == parity_world.expected.get(key, "single_eos"), key
    assert (facts["environment"]["device"], facts["environment"]["dtype"], facts["environment"]["backend"]) == ("cpu", "fp32", "torch-cpu")
    numerics = raw["native_execution"]["numerics"]  # what the report recorded about the machine and code that produced it
    assert facts["seed"] == PARITY_WORLD_SEED == parity_world.expected["seed"]
    assert (facts["device_name"], facts["cuda_version"], facts["harness"]) == (numerics["device_name"], numerics["cuda_version"], raw["harness"])

    file_sha = h.sha256_file(parity_world.reports["passed"])
    summary = h.portable_parity_summary(facts, report_file_sha256=file_sha)
    assert h.has_valid_seal(summary) and summary["schema"] == h.PARITY_SUMMARY_SCHEMA and summary["variant"] == "dplm_650m"
    assert summary["status"] == "passed" and summary["case_count"] == 6
    assert summary["source_report_sha256"] == facts["report_sha256"] and summary["source_report_file_sha256"] == file_sha
    assert "autocast_off" in summary["note"]
    text = json.dumps(summary)
    assert "invocation" not in summary and "pytest tiny parity fixture" not in text
    assert str(parity_world.directory) not in text and str(tmp_path) not in text
    assert h.has_valid_seal(h.portable_parity_summary(facts, report_file_sha256=None))


def test_the_portable_summary_records_the_scope_a_later_reuse_must_match_and_still_no_paths(h, parity_world, tmp_path):
    facts = _validate(h, parity_world, "passed")
    raw = json.loads(parity_world.reports["passed"].read_text(encoding="utf-8"))
    pins_sha256 = "ab" * 32
    summary = h.portable_parity_summary(facts, report_file_sha256=h.sha256_file(parity_world.reports["passed"]), pins_sha256=pins_sha256,
                                        hardware={"name": "ignored", "tier": "a100_40gb"})
    assert h.has_valid_seal(summary)
    assert summary["seed"] == PARITY_WORLD_SEED and summary["pins_sha256"] == pins_sha256
    assert summary["code_revision"] == raw["harness"]
    assert summary["hardware"] == {"device_name": facts["device_name"], "cuda_version": facts["cuda_version"], "tier": "a100_40gb"}
    text = json.dumps(summary)
    assert "invocation" not in summary and str(parity_world.directory) not in text and str(tmp_path) not in text
    bare = h.portable_parity_summary(facts, report_file_sha256=None)  # the extras are optional: legacy callers keep working
    assert bare["pins_sha256"] is None and bare["hardware"]["tier"] is None and h.has_valid_seal(bare)


def test_a_real_failing_report_validates_as_failed_and_is_never_summarised_as_passed(h, parity_world):
    facts = _validate(h, parity_world, "failed")
    assert facts["status"] == "failed" and facts["case_count"] == 6
    assert facts["summary"] == {"passed": 0, "failed": 6, "documented_exception": 0}
    assert facts["max_abs_hidden_diff"] == 0.0
    assert facts["max_abs_logits_diff"] == pytest.approx(1.0, abs=1e-3)
    summary = h.portable_parity_summary(facts, report_file_sha256=h.sha256_file(parity_world.reports["failed"]))
    assert summary["status"] == "failed" and h.has_valid_seal(summary)


def test_a_real_incomplete_report_has_no_cases_and_no_metrics(h, parity_world):
    raw = json.loads(parity_world.reports["incomplete"].read_text(encoding="utf-8"))
    assert raw["status"] == "incomplete" and raw["cases"] == [] and "summary" not in raw
    facts = _validate(h, parity_world, "incomplete")
    assert facts["status"] == "incomplete" and facts["case_count"] == 0 and facts["summary"] == {}
    assert facts["max_abs_hidden_diff"] is None and facts["max_abs_logits_diff"] is None
    summary = h.portable_parity_summary(facts, report_file_sha256=h.sha256_file(parity_world.reports["incomplete"]))
    assert summary["status"] == "incomplete" and summary["max_abs_hidden_diff"] is None and h.has_valid_seal(summary)


def test_a_real_shape_mismatch_report_fails_with_no_metrics_and_does_not_crash_validation(h, parity_world):
    raw = json.loads(parity_world.reports["shape"].read_text(encoding="utf-8"))
    assert raw["status"] == "failed" and len(raw["cases"]) == 6
    assert all("metrics" not in case and "different shapes" in case["why"] for case in raw["cases"])
    facts = _validate(h, parity_world, "shape")
    assert facts["status"] == "failed" and facts["case_count"] == 6
    assert facts["summary"] == {"passed": 0, "failed": 6, "documented_exception": 0}
    assert facts["max_abs_hidden_diff"] is None and facts["max_abs_logits_diff"] is None
    assert h.portable_parity_summary(facts, report_file_sha256=None)["status"] == "failed"


def _tampered_copy(world, tmp_path, label, edit, *, reseal, h):
    document = json.loads(world.reports[label].read_text(encoding="utf-8"))
    edit(document)
    if reseal:
        document = h.seal_document({key: value for key, value in document.items() if key != "sha256"})
    path = tmp_path / "tampered_report.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize("label,edit", [
    ("failed", lambda d: d.update(status="passed")),
    ("passed", lambda d: d["summary"].update(failed=1)),
    ("passed", lambda d: d.update(sha256="0" * 64)),
    ("incomplete", lambda d: d.update(status="passed")),
], ids=["status-flipped", "summary-edited", "digest-overwritten", "incomplete-promoted"])
def test_an_edited_report_fails_its_own_digest(h, parity_world, tmp_path, label, edit):
    path = _tampered_copy(parity_world, tmp_path, label, edit, reseal=False, h=h)
    with pytest.raises(ValueError, match="own sha256"):
        _validate(h, parity_world, label, report=path)


@pytest.mark.parametrize("label,edit,message", [
    ("failed", lambda d: d.update(status="passed"), "says passed"),
    ("passed", lambda d: d["summary"].update(failed=1), "summary"),
    ("passed", lambda d: d["environment"].update(device="cuda"), "environment device"),
    ("passed", lambda d: d.update(prespecification_sha256="f" * 64), "different prespecification"),
    ("passed", lambda d: d["tolerance"].update(hidden=0.5), "tolerance"),
    ("passed", lambda d: d.update(status="mystery"), "unknown parity status"),
], ids=["resealed-pass-lie", "resealed-summary-lie", "resealed-environment", "resealed-prespec-binding", "resealed-tolerance",
        "resealed-status"])
def test_a_resealed_report_is_still_checked_against_its_cases_and_prespecification(h, parity_world, tmp_path, label, edit, message):
    path = _tampered_copy(parity_world, tmp_path, label, edit, reseal=True, h=h)
    with pytest.raises(ValueError, match=message):
        _validate(h, parity_world, label, report=path)


def test_a_report_must_be_strict_json_of_the_right_schema(h, parity_world, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": "dplm-parity-report/1", "x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="strict JSON"):
        _validate(h, parity_world, "passed", report=bad)
    bad.write_text(json.dumps({"schema": "something-else/1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="dplm-parity-report/1"):
        _validate(h, parity_world, "passed", report=bad)


def test_prespecification_mismatches_are_refused(h, parity_world, tmp_path):
    looser = {**parity_world.expected, "tolerance": {"hidden": 1e-3, "logits": 1e-5}}
    with pytest.raises(ValueError, match="tolerance"):
        _validate(h, parity_world, "passed", expected=looser)
    other_native = {**parity_world.expected, "native": {**parity_world.expected["native"], "checkpoint_revision": "0" * 40}}
    with pytest.raises(ValueError, match="native"):
        _validate(h, parity_world, "passed", expected=other_native)
    with pytest.raises(ValueError, match="different prespecification"):  # a valid prespecification, but not the one the report is bound to
        _validate(h, parity_world, "passed", spec=parity_world.other_spec)
    edited = json.loads(parity_world.spec.read_text(encoding="utf-8"))
    edited["tolerance"]["hidden"] = 0.5
    edited_path = tmp_path / "edited_prespec.json"
    edited_path.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer prespecified"):
        _validate(h, parity_world, "passed", spec=edited_path)


def test_the_expected_scope_carries_the_seed_and_a_report_prespecified_with_another_seed_is_refused(h, parity_world):
    pins = h.load_dplm_pins(h.DEFAULT_PINS_PATH)
    entry = pins["variants"]["dplm_650m"]
    assert h.expected_parity_scope(entry, PARITY_REFERENCE)["seed"] == 0, "the production default seed is 0"
    assert h.expected_parity_scope(entry, PARITY_REFERENCE, seed=3)["seed"] == 3
    assert "pins_sha256" not in h.expected_parity_scope(entry, PARITY_REFERENCE)
    assert h.expected_parity_scope(entry, PARITY_REFERENCE, pins_sha256="cd" * 32)["pins_sha256"] == "cd" * 32

    assert parity_world.expected["seed"] == PARITY_WORLD_SEED == 3  # the real prespecification was written with seed 3
    assert _validate(h, parity_world, "passed")["seed"] == 3
    for label in ("passed", "failed", "incomplete", "shape"):  # every verdict is refused for the wrong seed, before any case is read
        with pytest.raises(ValueError, match=r"seed 3 is not the expected 0"):
            _validate(h, parity_world, label, expected={**parity_world.expected, "seed": 0})
    with pytest.raises(KeyError):  # an expected scope with no seed at all is never silently treated as "any seed"
        _validate(h, parity_world, "passed", expected={k: v for k, v in parity_world.expected.items() if k != "seed"})


# -- run_parity_qualification: a committed record is reused only for the SAME scope, machine, software, code and pins ---------

A100_NAME = "NVIDIA A100-SXM4-40GB"
PRODUCTION_CODE = {"git_commit": "a" * 40, "git_dirty": False}


def _forbidden_parity_subprocess(*args, **kwargs):
    raise AssertionError("must not run parity subprocess on cache hit")


def _patch_cpu_parity_scope(h, monkeypatch):
    """The tiny fixtures run on CPU, so the CUDA/amp_bf16 part of the production scope is replaced; seed, native identity and the
    reference still come from the REAL ``expected_parity_scope`` (the seed argument is honoured)."""
    real = getattr(h.expected_parity_scope, "real", h.expected_parity_scope)  # a second call in one test must not wrap the wrapper

    def scope(entry, reference, **kwargs):
        return {**real(entry, reference, **kwargs), "backend": "torch-cpu", "dtype": "fp32", "device": "cpu",
                "tolerance": dict(PARITY_TOLERANCE)}

    scope.real = real
    monkeypatch.setattr(h, "expected_parity_scope", scope)


@pytest.fixture(scope="module")
def qualification_world(h, tmp_path_factory):
    """ONE real passing tiny-CPU parity record prespecified with the production default seed (0)."""
    from smallAntibodyGen.policies import parity

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        directory = tmp_path_factory.mktemp("qualification_world")
        scope = h.expected_parity_scope(h.load_dplm_pins(h.DEFAULT_PINS_PATH)["variants"]["dplm_650m"], PARITY_REFERENCE)
        parity.prespecify(directory / "prespec.json", native=scope["native"], reference=scope["reference"], backend="torch-cpu",
                          dtype="fp32", device="cpu", token_layout="single_eos", tolerance=dict(PARITY_TOLERANCE),
                          rationale=h.PARITY_RATIONALE, seed=scope["seed"])
        model = make_tiny_native_model()
        parity.run_parity(directory / "prespec.json", parity.native_forward(model), parity.native_forward(copy.deepcopy(model)),
                          parity_constructs(), output=directory / "report.json", invocation="pytest tiny parity fixture (qualification)")
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    assert scope["seed"] == 0 and report["status"] == "passed"
    return SimpleNamespace(directory=directory, torch_version=report["environment"]["torch"])


def _a100_record(h, world, tmp_path):
    """A copy of the real tiny passing record whose report CLAIMS an A100 + CUDA 12.1 + a fixed commit, re-sealed. The run itself was
    CPU; only the recorded machine identity is edited, which is exactly what a hardware-reuse check has to read."""
    directory = tmp_path / "parity_650m"
    shutil.copytree(world.directory, directory)
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    report["native_execution"]["numerics"].update(device_name=A100_NAME, cuda_version="12.1")
    report["harness"] = dict(PRODUCTION_CODE)
    _write_document(directory / "report.json", _reseal(h, report))
    return directory


def _a100_hardware(world, **overrides):
    return {"schema": "stage-a2-gpu-info/1", "cuda_available": True, "bf16_supported": True, "name": A100_NAME, "tier": "a100_40gb",
            "total_bytes": 40 * GIB, "torch_version": world.torch_version, "cuda_version": "12.1", **overrides}


def _qualify(h, world, monkeypatch, directory, tmp_path, *, hardware=None, code=None, torch_version=None, pins_path=None):
    _patch_cpu_parity_scope(h, monkeypatch)
    gpu = tmp_path / "gpu.json"
    gpu.write_text(json.dumps(hardware if hardware is not None else _a100_hardware(world)), encoding="utf-8")
    return h.run_parity_qualification(
        weights_dir=tmp_path / "weights", pins_path=pins_path or h.DEFAULT_PINS_PATH, output_dir=directory, gpu_info_path=gpu,
        run_command=_forbidden_parity_subprocess, reference=PARITY_REFERENCE,
        current_code_revision=PRODUCTION_CODE if code is None else code, current_torch_version=torch_version,
    )


def test_a_matching_committed_record_is_a_cache_hit_that_writes_a_summary_bound_to_the_scope(h, qualification_world, tmp_path, monkeypatch):
    from smallAntibodyGen.experiments import her2_routes_dplm_pins as pins_lib

    directory = _a100_record(h, qualification_world, tmp_path)
    report_bytes = (directory / "report.json").read_bytes()
    result = _qualify(h, qualification_world, monkeypatch, directory, tmp_path)
    assert result["outcome"] == "already_passed" and result["status"] == "passed"
    written = json.loads((directory / h.PARITY_SUMMARY_NAME).read_text(encoding="utf-8"))
    assert {key: value for key, value in result.items() if key != "outcome"} == written and h.has_valid_seal(written)
    assert written["seed"] == 0 and written["code_revision"] == PRODUCTION_CODE
    assert written["hardware"] == {"device_name": A100_NAME, "cuda_version": "12.1", "tier": "a100_40gb"}
    assert written["pins_sha256"] == pins_lib.pins_digest(h.load_dplm_pins(h.DEFAULT_PINS_PATH))
    assert written["source_report_file_sha256"] == h.sha256_file(directory / "report.json")
    assert (directory / "report.json").read_bytes() == report_bytes, "the raw report is immutable"

    summary_bytes = (directory / h.PARITY_SUMMARY_NAME).read_bytes()
    again = _qualify(h, qualification_world, monkeypatch, directory, tmp_path)  # a valid, bound summary is reused, not rewritten
    assert again["outcome"] == "already_passed" and (directory / h.PARITY_SUMMARY_NAME).read_bytes() == summary_bytes
    assert _tmp_siblings(directory) == []


def test_the_torch_version_falls_back_to_the_probed_hardware_record_when_none_is_given(h, qualification_world, tmp_path, monkeypatch):
    directory = _a100_record(h, qualification_world, tmp_path)
    assert _qualify(h, qualification_world, monkeypatch, directory, tmp_path)["outcome"] == "already_passed"  # torch_version came from gpu.json
    stale = _a100_hardware(qualification_world, torch_version="0.0-someone-elses-torch")
    with pytest.raises(ValueError, match="torch"):
        _qualify(h, qualification_world, monkeypatch, directory, tmp_path, hardware=stale)


@pytest.mark.parametrize("change,message", [
    ("l4-hardware", "current device 'NVIDIA L4'"),
    ("torch-version", "not the current '9.9.9'"),
    ("cuda-version", "CUDA '12.1', not the current '11.8'"),
    ("code-revision", "code revision"),
    ("pin-revision", "native"),
])
def test_a_committed_record_is_never_reused_for_other_hardware_software_code_or_pins(h, qualification_world, tmp_path, monkeypatch, change, message):
    directory = _a100_record(h, qualification_world, tmp_path)
    hardware, code, torch_version, pins_path = None, None, None, None
    if change == "l4-hardware":
        hardware = _a100_hardware(qualification_world, name="NVIDIA L4", tier="l4_24gb", total_bytes=24 * GIB)
    elif change == "torch-version":
        torch_version = "9.9.9"
    elif change == "cuda-version":
        hardware = _a100_hardware(qualification_world, cuda_version="11.8")
    elif change == "code-revision":
        code = {"git_commit": "b" * 40, "git_dirty": False}
    else:
        pins = json.loads(h.DEFAULT_PINS_PATH.read_text(encoding="utf-8"))
        pins["variants"]["dplm_650m"]["revision"] = "0" * 40
        pins_path = _write_document(tmp_path / "other_pins.json", pins)
    before = _tree_digest(directory)
    with pytest.raises(ValueError, match=message):
        _qualify(h, qualification_world, monkeypatch, directory, tmp_path, hardware=hardware, code=code, torch_version=torch_version,
                 pins_path=pins_path)
    assert _tree_digest(directory) == before, "a refusal writes nothing: no summary, no rewritten report"


def test_a_committed_record_prespecified_with_another_seed_is_never_reused(h, parity_world, tmp_path, monkeypatch):
    directory = tmp_path / "parity_seed3"  # the REAL seed-3 passing record from the parity fixture, qualified against the default seed 0
    directory.mkdir()
    shutil.copyfile(parity_world.spec, directory / "prespec.json")
    shutil.copyfile(parity_world.reports["passed"], directory / "report.json")
    world = SimpleNamespace(torch_version=json.loads((directory / "report.json").read_text(encoding="utf-8"))["environment"]["torch"])
    before = _tree_digest(directory)
    with pytest.raises(ValueError, match=r"seed 3 is not the expected 0"):
        _qualify(h, world, monkeypatch, directory, tmp_path, hardware=_a100_hardware(world))
    assert _tree_digest(directory) == before


def test_a_committed_prespecification_with_another_seed_is_never_reused_for_a_new_run(h, parity_world, tmp_path, monkeypatch):
    directory = tmp_path / "parity_prespec_only"
    directory.mkdir()
    shutil.copyfile(parity_world.spec, directory / "prespec.json")  # seed 3, no report beside it
    world = SimpleNamespace(torch_version="0.0-test")
    with pytest.raises(ValueError, match=r"existing prespecification's seed is not the expected 0"):
        _qualify(h, world, monkeypatch, directory, tmp_path, hardware=_a100_hardware(world))
    assert sorted(path.name for path in directory.iterdir()) == ["prespec.json"]


@pytest.mark.parametrize("damage,message", [
    ("another-report", "disagrees with the committed parity report on 'source_report_file_sha256'"),
    ("another-pins", "other DPLM pins"),
    ("edited-without-reseal", "not a sealed"),
    ("not-json", "Expecting"),
])
def test_a_summary_beside_a_reused_report_must_be_sealed_and_bound_to_that_report_and_these_pins(
        h, qualification_world, tmp_path, monkeypatch, damage, message):
    directory = _a100_record(h, qualification_world, tmp_path)
    assert _qualify(h, qualification_world, monkeypatch, directory, tmp_path)["outcome"] == "already_passed"
    path = directory / h.PARITY_SUMMARY_NAME
    document = json.loads(path.read_text(encoding="utf-8"))
    if damage == "another-report":
        _write_document(path, _reseal(h, {**document, "source_report_file_sha256": "0" * 64}))
    elif damage == "another-pins":
        _write_document(path, _reseal(h, {**document, "pins_sha256": "0" * 64}))
    elif damage == "edited-without-reseal":
        _write_document(path, {**document, "case_count": 999})
    else:
        path.write_text("{not json", encoding="utf-8")
    damaged = _tree_digest(directory)
    with pytest.raises(ValueError, match=message):
        _qualify(h, qualification_world, monkeypatch, directory, tmp_path)
    assert _tree_digest(directory) == damaged, "a mismatched summary is reported, never silently replaced"


def test_an_earlier_skipped_gpu_summary_is_superseded_by_a_verified_report_and_a_legacy_summary_is_kept_as_is(h, qualification_world, tmp_path,
                                                                                                            monkeypatch):
    directory = _a100_record(h, qualification_world, tmp_path)
    _write_document(directory / h.PARITY_SUMMARY_NAME, h.skipped_parity_summary({"name": "Tesla T4", "tier": "t4_16gb", "bf16_supported": False}))
    result = _qualify(h, qualification_world, monkeypatch, directory, tmp_path)
    assert result["outcome"] == "already_passed" and result["status"] == "passed" and result["seed"] == 0
    assert json.loads((directory / h.PARITY_SUMMARY_NAME).read_text(encoding="utf-8"))["status"] == "passed"

    legacy = {key: value for key, value in result.items() if key not in ("outcome", "sha256", "seed", "code_revision", "hardware", "pins_sha256")}
    _write_document(directory / h.PARITY_SUMMARY_NAME, h.seal_document(legacy))  # written before the scope fields existed
    legacy_bytes = (directory / h.PARITY_SUMMARY_NAME).read_bytes()
    assert _qualify(h, qualification_world, monkeypatch, directory, tmp_path)["outcome"] == "already_passed"
    assert (directory / h.PARITY_SUMMARY_NAME).read_bytes() == legacy_bytes


@pytest.mark.parametrize("gpu", [
    {"schema": "stage-a2-gpu-info/1", "cuda_available": True, "name": "Tesla T4", "total_bytes": 15 * GIB, "bf16_supported": False,
     "tier": "t4_16gb"},
    {"schema": "stage-a2-gpu-info/1", "cuda_available": False, "name": None, "total_bytes": None, "bf16_supported": True, "tier": "cpu"},
    {"schema": "stage-a2-gpu-info/1", "cuda_available": True, "name": "NVIDIA L4", "total_bytes": 22 * GIB, "tier": "l4_24gb"},
], ids=["t4-without-bf16", "no-cuda", "bf16-flag-missing"])
def test_a_gpu_without_native_bf16_is_skipped_and_never_reported_as_passed(h, tmp_path, gpu):
    gpu_path = tmp_path / "gpu.json"
    gpu_path.write_text(json.dumps(gpu), encoding="utf-8")

    def forbidden(*args, **kwargs):
        raise AssertionError("no parity subprocess may start on a GPU without native bf16")

    output_dir = tmp_path / "parity"
    summary = h.run_parity_qualification(weights_dir=tmp_path / "weights", pins_path=h.DEFAULT_PINS_PATH, output_dir=output_dir,
                                         gpu_info_path=gpu_path, run_command=forbidden)
    assert summary["status"] == "skipped_unsupported_gpu" and summary["status"] != "passed"
    assert h.has_valid_seal(summary) and "outcome" not in summary
    assert summary["gpu"] == {"name": gpu.get("name"), "tier": gpu["tier"], "bf16_supported": bool(gpu.get("bf16_supported"))}
    assert "no parity is claimed" in summary["reason"] and "autocast_off" in summary["note"]
    written = json.loads((output_dir / h.PARITY_SUMMARY_NAME).read_text(encoding="utf-8"))
    assert written == summary
    assert not (output_dir / "report.json").exists() and not (output_dir / "prespec.json").exists()
    assert h.skipped_parity_summary(gpu)["status"] == "skipped_unsupported_gpu"


# ======================================================================================================================
# Tests 11-13: the REAL ``run_stage_a2.main`` -- resume orchestration, complete resume, resume incompatibility
#
# Only the model and evaluation BOUNDARIES are stubbed (policy loading, scoring, training, SIR sampling, probe fitting, the
# evaluators and their compaction). Everything these tests are about stays real: argument validation, the scientific fingerprint
# (real source digests, real pinned-weights identity), the manifest, atomic sealed commits, group grouping, resume validation and
# summary reconstruction. The stubs stamp the session number into every result block, so a block that survives a resume
# demonstrably came from the FIRST session, and every executed unit of work is logged as an event.
# ------------------------------------------------------------------------------------------------------------------------

BENCHMARKS = ("emibetuzumab", "ym0693")
A2_PREFIX = {"emibetuzumab": "emi", "ym0693": "ym0693"}
#: Emibetuzumab uses the whole 16-row pool as its budget, so every draw holds both classes; YM_0693 trains on 8 of its 256-row pool.
A2_BUDGET = {"emibetuzumab": 16, "ym0693": 8}
A2_GROUPS = {
    "emibetuzumab": ["sir", "dpo", "dpo_fkl", "rwr_fkl", "dpo_fkl_shuffled"],
    "ym0693": ["zeroshot", "sir", "dpo", "dpo_fkl", "rwr_fkl", "dpo_fkl_shuffled"],
}
A2_METHODS = {
    "emibetuzumab": {"sir", "dpo", "dpo_fkl", "dpo_fkl_sir", "rwr_fkl", "dpo_fkl_shuffled"},
    "ym0693": {"zeroshot", "sir", "dpo", "dpo_fkl", "dpo_fkl_sir", "rwr_fkl", "dpo_fkl_shuffled"},
}
#: Execution metadata exactly as ``run_stage_a2.hardware_metadata`` records it: device, name, tier, total memory and torch version.
A2_L4 = {"device": "cuda", "gpu_name": "SIMULATED NVIDIA L4", "gpu_tier": "l4_24gb", "total_memory_bytes": 24 * GIB, "torch_version": "0.0-test"}
A2_A100 = {"device": "cuda", "gpu_name": "SIMULATED NVIDIA A100", "gpu_tier": "a100_40gb", "total_memory_bytes": 40 * GIB,
           "torch_version": "0.0-test"}
A2_H100 = {"device": "cuda", "gpu_name": "SIMULATED NVIDIA H100", "gpu_tier": "other", "total_memory_bytes": 80 * GIB, "torch_version": "0.0-test"}


class SimulatedCrash(Exception):
    """An interruption injected at a chosen boundary (a pre-empted Colab runtime): the runner must never swallow it."""


class _StubPolicy:
    """Stands in for the trainable policy and its frozen reference; only ``sample`` is ever called on it directly."""

    def __init__(self, world, label):
        self.world, self.label = world, label

    def sample(self, template, *, n_samples, temperature, top_p, seed, steps, batch_size):
        self.world.record("sample", self.label)
        return SimpleNamespace(sequences=tuple(f"{self.label}-draw-{index}" for index in range(n_samples)))


class A2Harness:
    """Drives the REAL ``run_stage_a2.main`` against a synthetic panel with the model boundaries stubbed.

    ``events`` logs, in execution order: ``("load",)``, ``("probe",)``, ``("score", label)``, ``("sample", label)``,
    ``("closed",)``/``("open",)`` evaluations, ``("train", method, request)``, ``("sir", label, request)``,
    ``("commit", k, seed, group)`` and ``("commit_zeroshot",)``. ``fail_on`` is a predicate over one event; when it matches, the
    event is recorded and then ``SimulatedCrash`` is raised BEFORE that unit of work happens.
    """

    def __init__(self, r, monkeypatch, tmp_path, benchmark):
        self.r, self.benchmark, self.root = r, benchmark, Path(tmp_path)
        self.out_dir = self.root / "out"
        self.session, self.events, self.fail_on = 0, [], None
        self.panel_sha, self.hardware = "a" * 64, dict(A2_L4)
        self.policy, self.ref = _StubPolicy(self, "policy"), _StubPolicy(self, "ref")
        self._install(monkeypatch)

    # -- bookkeeping -----------------------------------------------------------------------------
    def record(self, *event):
        self.events.append(event)
        if self.fail_on is not None and self.fail_on(event):
            raise SimulatedCrash(f"simulated interruption at {event}")

    def begin_session(self):
        """A new process: the session counter advances, the event log and any crash injection are cleared."""
        self.session += 1
        self.events, self.fail_on = [], None
        return self

    def request_of(self, kind, seed):
        """Which YM_0693 request a seeded call belongs to (A: ``human_selective``, B: ``cross_reactive``); ``None`` for Emibetuzumab."""
        if self.benchmark != "ym0693":
            return None
        boundary = {"train": 7500, "sir_ref": 6500, "sir_post": 9000}[kind]
        return "cross_reactive" if seed >= boundary else "human_selective"

    # -- synthetic panels ------------------------------------------------------------------------
    def emi_data(self):
        import numpy as np

        return {
            "name": "emibetuzumab", "template": "template", "sites": (),
            "train_seqs": [f"train{index:02d}" for index in range(16)], "train_ant": np.array([index % 2 for index in range(16)], dtype=np.int64),
            "test_seqs": [f"test{index:02d}" for index in range(12)], "test_ids": [f"t{index:02d}" for index in range(12)],
            "test_requested": [bool(index % 2) for index in range(12)], "test_downstream": [index % 3 == 0 for index in range(12)],
            "panel_sha256": self.panel_sha, "assay_metadata": {"panel": "synthetic emibetuzumab"},
        }

    def ym_data(self):
        import numpy as np

        count = 288  # more than the 256-row training pool, so every seed has a non-empty test split
        human = np.linspace(-1.0, 1.0, count)
        delta = np.linspace(-0.5, 1.5, count)
        return {
            "name": "ym0693", "template": "template", "sites": (), "seqs": [f"scfv{index:03d}" for index in range(count)],
            "ids": [f"id{index:03d}" for index in range(count)], "human_kd": human, "mouse_kd": human + delta, "delta": delta,
            "human_selective": [index % 7 == 0 for index in range(count)], "cross_reactive": [index % 11 == 0 for index in range(count)],
            "panel_sha256": self.panel_sha, "assay_metadata": {"panel": "synthetic ym0693"},
        }

    # -- the stubs -------------------------------------------------------------------------------
    def _install(self, patch):
        import numpy as np
        import torch

        r, world = self.r, self
        real_commit_group, real_commit_zeroshot = r.commit_group, r.commit_emi_zeroshot

        def load_policy(backbone, weights_dir, **kwargs):
            world.record("load")
            return world.policy, world.ref, {"stub_adapter": 0}

        def score(policy, seqs, *, mode, batch_size):
            world.record("score", policy.label)
            return r.LogProbBatch(values=torch.zeros(len(seqs), dtype=torch.float64), mode=mode)

        def scorer(batch):
            return [0.1 * index for index in range(len(batch))]

        def binary_probe(ref_policy, train_seqs, train_y, *, seed, batch_size):
            world.record("probe")
            return scorer, {"best_C": 1.0, "train_logit_mean": 0.0, "train_logit_std": 1.0}

        def ridge_probes(ref_policy, train_seqs, train_h, train_m, *, batch_size):
            world.record("probe")
            utilities = np.linspace(-1.0, 1.0, len(train_seqs))
            return scorer, scorer, utilities.copy(), utilities[::-1].copy(), {"ridge_alpha_human": 1.0, "ridge_alpha_mouse": 10.0}

        def train(policy, ref_policy, template, sequences, *, method, seed, train_steps, **kwargs):
            world.record("train", method, world.request_of("train", seed))
            document = {"completed_steps": train_steps, "movement": {"updated_steps": train_steps}, "selected_elements": 64,
                        "history": [{"step": train_steps - 1, "loss": 0.5}]}
            return SimpleNamespace(document=lambda: copy.deepcopy(document))

        def sir(policy, template, scorer_fn, *, seed, **kwargs):
            kind = "sir_ref" if policy is world.ref else "sir_post"
            world.record("sir", policy.label, world.request_of(kind, seed))
            return SimpleNamespace(scorer_calls=4, ess_cond=3.5, ess_total=7.0, ess_fraction=0.875, full_support=True,
                                   selected=("s1", "s2"))

        def closed(*args, **kwargs):
            world.record("closed")
            return {"stub": "closed_panel"}

        def opened(*args, **kwargs):
            world.record("open")
            return {"stub": "open_space"}

        def commit_group(plan, k, seed, group, produced, probe_meta, clock):
            world.record("commit", k, seed, group)
            return real_commit_group(plan, k, seed, group, produced, probe_meta, clock)

        def commit_zeroshot(plan, zeroshot, *, started_utc, seconds):
            world.record("commit_zeroshot")
            return real_commit_zeroshot(plan, zeroshot, started_utc=started_utc, seconds=seconds)

        replacements = {
            "load_trainable_policy": load_policy, "score_panel_detached": score, "fit_binary_probe_scorer": binary_probe,
            "fit_ym0693_probe_scorers": ridge_probes, "train_steered_policy": train, "sir_sample": sir,
            "evaluate_closed_panel_boltzmann": closed, "evaluate_open_space_samples": opened,
            "compact_closed_panel": lambda report, *, is_two_request: {"stub_session": world.session, "is_two_request": bool(is_two_request)},
            "compact_open_space": lambda report: {"stub_session": world.session},
            "compute_request_divergence": lambda first, second: {"mean_js_nats": 0.125, "mean_tv": 0.25},
            "reset_policy_weights": lambda policy, state: None,
            "load_emibetuzumab_panel": lambda path: world.emi_data(), "load_ym0693_panel": lambda path: world.ym_data(),
            "hardware_metadata": lambda device: dict(world.hardware),
            "code_revision": lambda: {"commit": "0" * 40, "dirty": False},
            "commit_group": commit_group, "commit_emi_zeroshot": commit_zeroshot,
        }
        for name, replacement in replacements.items():
            patch.setattr(r, name, replacement)  # raising=True: a renamed boundary fails loudly instead of silently running real code

    # -- driving and reading ---------------------------------------------------------------------
    def argv(self, *, resume=False, output_dir=None, **flags):
        settings = {
            "budgets": [str(A2_BUDGET[self.benchmark])], "seeds": ["0", "1"], "temperatures": ["0.5", "1.0"],
            "dplm_lora_rank": ["2"], "dplm_sample_steps": ["2"], "train_steps": ["2"], "fkl_samples": ["2"], "max_pairs": ["8"],
            "train_batch_size": ["4"], "forward_batch_size": ["2"], "eval_batch_size": ["4"], "n_proposals": ["4"], "n_select": ["2"],
            "n_open_samples": ["4"],
        }
        for name, value in flags.items():
            settings[name] = [str(item) for item in (value if isinstance(value, (list, tuple)) else [value])]
        source = (["--emi-panel-json", str(self.root / "panel.json")] if self.benchmark == "emibetuzumab"
                  else ["--ym0693-parquet", str(self.root / "YM_0693.parquet")])
        tokens = ["run", "--benchmark", self.benchmark, "--backbone", "dplm_150m", "--weights-dir", str(self.root / "weights"),
                  "--output-dir", str(output_dir or self.out_dir), "--device", "cpu", *source]
        for name, values in settings.items():
            tokens += [f"--{name.replace('_', '-')}", *values]
        return tokens + (["--resume"] if resume else [])

    def run(self, *, resume=False, output_dir=None, **flags):
        return self.r.main(self.argv(resume=resume, output_dir=output_dir, **flags))

    def path(self, k, seed):
        return self.out_dir / f"{A2_PREFIX[self.benchmark]}_k{k}_seed{seed}.json"

    def unit(self, k, seed):
        return json.loads(self.path(k, seed).read_text(encoding="utf-8"))

    def read(self, name):
        return json.loads((self.out_dir / name).read_text(encoding="utf-8"))

    def commits(self):
        return [(event[1], event[2], event[3]) for event in self.events if event[0] == "commit"]


def _write_document(path: Path, document) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _reseal(h, document: dict) -> dict:
    return h.seal_document({key: value for key, value in document.items() if key != "sha256"})


# -- Test 11: resume orchestration ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_resume_after_a_mid_seed_crash_runs_only_the_missing_groups(h, r, tmp_path, monkeypatch, benchmark):
    """A crash inside ``dpo_fkl`` of seed 0 leaves ``sir`` + ``dpo`` (+ YM ``zeroshot``) committed; the resume must recompute exactly
    the rest, never the committed groups, never the global Emibetuzumab baseline, and must keep every first-session block verbatim."""
    world, k, groups = A2Harness(r, monkeypatch, tmp_path, benchmark), A2_BUDGET[benchmark], A2_GROUPS[benchmark]
    per_request = 1 if benchmark == "emibetuzumab" else 2
    survivors = [group for group in groups if group in ("zeroshot", "sir", "dpo")]

    world.begin_session()
    world.fail_on = lambda event: event[:2] == ("train", "dpo_fkl")
    with pytest.raises(SimulatedCrash):
        world.run()
    crashed = world.unit(k, 0)
    assert crashed["completed_groups"] == survivors and crashed["complete"] is False
    assert set(crashed["methods"]) == set(survivors)
    assert not world.path(k, 1).exists() and not (world.out_dir / "summary.json").exists()
    assert (world.out_dir / "emi_zeroshot.json").exists() is (benchmark == "emibetuzumab")
    assert _tmp_siblings(world.out_dir) == []
    snapshot = _tree_digest(world.out_dir)

    world.begin_session()
    assert world.run(resume=True) == 0
    assert world.events.count(("load",)) == 1
    assert world.commits() == [(k, 0, group) for group in ("dpo_fkl", "rwr_fkl", "dpo_fkl_shuffled")] + [(k, 1, group) for group in groups]
    assert ("commit_zeroshot",) not in world.events, "the global baseline is committed once and never recomputed"
    trained = [event[1] for event in world.events if event[0] == "train"]
    seed0_then_seed1 = ["dpo_fkl", "rwr_fkl", "dpo_fkl", "dpo", "dpo_fkl", "rwr_fkl", "dpo_fkl"]  # dpo_fkl twice = group + shuffled
    assert trained == [method for method in seed0_then_seed1 for _ in range(per_request)], "seed 0 must not retrain dpo"
    assert len([e for e in world.events if e[:2] == ("sir", "ref")]) == per_request, "only seed 1 runs the reference SIR"
    assert len([e for e in world.events if e[:2] == ("sir", "policy")]) == 2 * per_request  # the dpo_fkl group of each seed

    after = _tree_digest(world.out_dir)
    assert after["run_manifest.json"] == snapshot["run_manifest.json"], "a resume never rewrites the manifest"
    if benchmark == "emibetuzumab":
        assert after["emi_zeroshot.json"] == snapshot["emi_zeroshot.json"]
    resumed = world.unit(k, 0)
    assert resumed["probe_meta"] == crashed["probe_meta"]
    for group in survivors:
        assert resumed["execution_metadata"][group] == crashed["execution_metadata"][group]
        assert resumed["methods"][group] == crashed["methods"][group]
        assert resumed["methods"][group]["closed_panel"]["stub_session"] == 1, f"{group} was recomputed"
    for method in ("dpo_fkl", "dpo_fkl_sir", "rwr_fkl", "dpo_fkl_shuffled"):
        assert resumed["methods"][method]["closed_panel"]["stub_session"] == 2
    assert resumed["complete"] is True and resumed["completed_groups"] == groups and set(resumed["methods"]) == A2_METHODS[benchmark]
    assert world.unit(k, 1)["complete"] is True
    summary = world.read("summary.json")
    assert h.has_valid_seal(summary) and summary["schema"] == r.SUMMARY_SCHEMA
    assert sorted(summary["result"]["runs_by_budget"][str(k)]) == ["0", "1"]
    assert _tmp_siblings(world.out_dir) == []


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_dpo_fkl_and_dpo_fkl_sir_commit_as_one_atomic_group_and_a_resume_reruns_the_pair(h, r, tmp_path, monkeypatch, benchmark):
    """``dpo_fkl`` and ``dpo_fkl_sir`` share one training run and ONE savepoint update. A crash inside the paired SIR sampling (on YM_0693
    the one of request B, after request A is fully trained, evaluated and sampled) commits neither; the resume reruns the whole pair."""
    world, k, groups = A2Harness(r, monkeypatch, tmp_path, benchmark), A2_BUDGET[benchmark], A2_GROUPS[benchmark]
    per_request = 1 if benchmark == "emibetuzumab" else 2
    last_request = "cross_reactive" if benchmark == "ym0693" else None
    before_pair = [group for group in groups if group in ("zeroshot", "sir", "dpo")]

    world.begin_session()
    world.fail_on = lambda event: event == ("sir", "policy", last_request)
    with pytest.raises(SimulatedCrash):
        world.run(seeds=["0"])
    assert world.events[-1] == ("sir", "policy", last_request)
    assert len([event for event in world.events if event[:2] == ("train", "dpo_fkl")]) == per_request, "the training really ran"
    crashed = world.unit(k, 0)
    assert crashed["completed_groups"] == before_pair and crashed["complete"] is False
    assert "dpo_fkl" not in crashed["methods"] and "dpo_fkl_sir" not in crashed["methods"]
    assert "dpo_fkl" not in crashed["execution_metadata"]
    assert [group for _, _, group in world.commits()] == before_pair

    world.begin_session()
    assert world.run(resume=True, seeds=["0"]) == 0
    assert [group for _, _, group in world.commits()] == ["dpo_fkl", "rwr_fkl", "dpo_fkl_shuffled"]
    trained = [event[1] for event in world.events if event[0] == "train"]
    assert trained == [method for method in ("dpo_fkl", "rwr_fkl", "dpo_fkl") for _ in range(per_request)]
    unit = world.unit(k, 0)
    assert unit["complete"] is True and unit["completed_groups"] == groups and set(unit["methods"]) == A2_METHODS[benchmark]
    assert unit["methods"]["dpo_fkl"]["closed_panel"]["stub_session"] == 2
    assert unit["methods"]["dpo_fkl_sir"]["closed_panel"]["stub_session"] == 2
    assert "dpo_fkl" in unit["execution_metadata"] and "dpo_fkl_sir" not in unit["execution_metadata"], "one group, one execution record"
    for group in before_pair:
        assert unit["methods"][group] == crashed["methods"][group]


def test_ym0693_commits_a_trained_group_only_after_both_requests_and_a_resume_retrains_both(r, tmp_path, monkeypatch):
    """Interrupting after request A and before request B must not commit the method, and no half of it may reach the disk."""
    world, k = A2Harness(r, monkeypatch, tmp_path, "ym0693"), A2_BUDGET["ym0693"]
    world.begin_session()
    world.fail_on = lambda event: event == ("train", "dpo", "cross_reactive")
    with pytest.raises(SimulatedCrash):
        world.run(seeds=["0"])
    assert [event for event in world.events if event[0] == "train"] == [("train", "dpo", "human_selective"),
                                                                       ("train", "dpo", "cross_reactive")]
    path = world.path(k, 0)
    crashed = json.loads(path.read_text(encoding="utf-8"))
    assert crashed["completed_groups"] == ["zeroshot", "sir"] and set(crashed["methods"]) == {"zeroshot", "sir"}
    assert "train_summaries" not in path.read_text(encoding="utf-8"), "request A's training must not be on disk without request B's"

    world.begin_session()
    assert world.run(resume=True, seeds=["0"]) == 0
    assert [event for event in world.events if event[0] == "train"][:2] == [("train", "dpo", "human_selective"),
                                                                           ("train", "dpo", "cross_reactive")]
    assert world.commits()[0] == (k, 0, "dpo"), "the interrupted group is the first thing the resume recomputes"
    dpo = world.unit(k, 0)["methods"]["dpo"]
    assert sorted(dpo["train_summaries"]) == ["cross_reactive", "human_selective"] == sorted(dpo["open_space"])
    assert dpo["closed_panel"]["stub_session"] == 2 and dpo["closed_panel"]["is_two_request"] is True


def test_emibetuzumab_zeroshot_baseline_is_one_global_document_committed_exactly_once(h, r, tmp_path, monkeypatch):
    """Crash 1 dies while computing the baseline (only the manifest exists), crash 2 dies right after committing it, and the third
    session completes without recomputing it."""
    world, k, groups = A2Harness(r, monkeypatch, tmp_path, "emibetuzumab"), A2_BUDGET["emibetuzumab"], A2_GROUPS["emibetuzumab"]

    world.begin_session()
    world.fail_on = lambda event: event == ("closed",)  # the first closed-panel evaluation of a fresh run is the baseline's
    with pytest.raises(SimulatedCrash):
        world.run()
    assert sorted(path.name for path in world.out_dir.iterdir()) == ["run_manifest.json"]

    world.begin_session()
    world.fail_on = lambda event: event == ("sir", "ref", None)
    with pytest.raises(SimulatedCrash):
        world.run(resume=True)
    assert ("commit_zeroshot",) in world.events
    assert sorted(path.name for path in world.out_dir.iterdir()) == ["emi_zeroshot.json", "run_manifest.json"]
    baseline_path = world.out_dir / "emi_zeroshot.json"
    baseline_bytes = baseline_path.read_bytes()
    baseline = json.loads(baseline_bytes)
    assert h.has_valid_seal(baseline) and baseline["schema"] == r.EMI_ZEROSHOT_SCHEMA
    assert set(baseline["zeroshot"]) == {"closed_panel", "open_space"} and baseline["zeroshot"]["closed_panel"]["stub_session"] == 2

    world.begin_session()
    assert world.run(resume=True) == 0
    assert ("commit_zeroshot",) not in world.events
    assert baseline_path.read_bytes() == baseline_bytes
    assert world.commits() == [(k, seed, group) for seed in (0, 1) for group in groups]
    summary = world.read("summary.json")
    assert summary["result"]["zeroshot"] == baseline["zeroshot"]
    assert summary["zeroshot_execution_metadata"] == baseline["execution_metadata"]


# -- Test 12: complete resume without a model ------------------------------------------------------------------------------

@pytest.mark.parametrize("keep_summary", [False, True], ids=["summary-deleted", "summary-kept"])
@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_resuming_a_complete_run_rebuilds_the_identical_summary_without_loading_a_model(h, r, tmp_path, monkeypatch, benchmark, keep_summary):
    world, k = A2Harness(r, monkeypatch, tmp_path, benchmark), A2_BUDGET[benchmark]
    world.begin_session()
    assert world.run() == 0
    summary_path = world.out_dir / "summary.json"
    first = world.read("summary.json")
    committed = {name: digest for name, digest in _tree_digest(world.out_dir).items() if name != "summary.json"}
    if not keep_summary:
        summary_path.unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("must not load model on complete resume")

    monkeypatch.setattr(r, "load_trainable_policy", forbidden)

    def complete_resume():
        """One complete resume with a frozen session clock (the only thing that legitimately differs between two sessions)."""
        with monkeypatch.context() as clock:
            clock.setattr(r, "time", SimpleNamespace(perf_counter=lambda: 0.0))
            world.begin_session()
            assert world.run(resume=True) == 0
        assert world.events == [], "a complete resume must execute nothing"
        return summary_path.read_bytes(), json.loads(summary_path.read_text(encoding="utf-8"))

    second_bytes, second = complete_resume()
    # ``generated_utc`` is DERIVED from the committed work (the latest completion time), never read from the clock: it is therefore
    # the same in the original summary and in every rebuild, and so is every other field except this session's own wall clock.
    stamps = []
    for path in sorted(world.out_dir.glob("*.json")):
        metadata = json.loads(path.read_text(encoding="utf-8")).get("execution_metadata")
        if path.name == "emi_zeroshot.json":
            stamps.append(metadata["completed_utc"])
        elif path.name.startswith(f"{A2_PREFIX[benchmark]}_k"):
            stamps.extend(block["completed_utc"] for block in metadata.values())
    assert stamps and first["generated_utc"] == second["generated_utc"] == max(stamps, key=datetime.datetime.fromisoformat)

    def without_session_clock(document):
        return {key: value for key, value in document.items() if key not in ("session_elapsed_seconds", "sha256")}

    assert second["session_elapsed_seconds"] == 0.0
    assert without_session_clock(second) == without_session_clock(first), "the whole document, not a hand-picked subset of its fields"
    assert second["sha256"] == h.canonical_sha256({key: value for key, value in second.items() if key != "sha256"})

    third_bytes, third = complete_resume()  # two complete resumes agree 100%: bytes, generated_utc and seal included
    assert third_bytes == second_bytes and third == second and third["sha256"] == second["sha256"]

    assert h.has_valid_seal(second) and second["schema"] == r.SUMMARY_SCHEMA
    assert second["result"] == first["result"] and second["config"] == first["config"]
    assert second["scientific_fingerprint"] == first["scientific_fingerprint"] == second["config"]["scientific_fingerprint"]
    assert second["code_revision"] == first["code_revision"] and second["hardware"] == first["hardware"]
    assert second["elapsed_seconds"] == first["elapsed_seconds"], "recorded compute comes from the committed units, not this session"
    config = second["config"]
    assert (config["eval_batch_size"], config["forward_batch_size"], config["max_grad_norm"]) == (4, 2, 1.0)
    assert config["model_init_seed"] == r.MODEL_INIT_SEED == 0
    if benchmark == "emibetuzumab":
        assert second["result"]["zeroshot"] == first["result"]["zeroshot"] and second["result"]["zeroshot"]["closed_panel"]
        assert second["zeroshot_execution_metadata"] == first["zeroshot_execution_metadata"]
    else:
        assert "zeroshot" not in second["result"] and "zeroshot_execution_metadata" not in second
    assert sorted(second["result"]["runs_by_budget"][str(k)]) == ["0", "1"]
    now = {name: digest for name, digest in _tree_digest(world.out_dir).items() if name != "summary.json"}
    assert now == committed, "rebuilding the summary must not touch a single committed unit"
    assert _tmp_siblings(world.out_dir) == []


# -- Test 13: resume incompatibility and hardware neutrality ---------------------------------------------------------------

CHANGED_SETTINGS = {
    "lr": {"lr": "2e-4"},
    "fkl_samples": {"fkl_samples": 3},
    "dpo_beta": {"dpo_beta": "0.2"},
    "train_steps": {"train_steps": 3},
    "max_grad_norm": {"max_grad_norm": "0.5"},
    "forward_batch_size": {"forward_batch_size": 1},
    "eval_batch_size": {"eval_batch_size": 2},
    "methods": {"methods": ["sir", "dpo", "dpo_fkl"]},
}


def _completed_single_seed_run(r, monkeypatch, tmp_path, benchmark):
    world = A2Harness(r, monkeypatch, tmp_path, benchmark)
    world.begin_session()
    assert world.run(seeds=["0"]) == 0
    return world


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("name", sorted(CHANGED_SETTINGS))
def test_resume_refuses_a_changed_scientific_setting_before_any_model_loads(r, tmp_path, monkeypatch, benchmark, name):
    world = _completed_single_seed_run(r, monkeypatch, tmp_path, benchmark)
    committed = _tree_digest(world.out_dir)
    world.begin_session()
    with pytest.raises(ValueError, match="scientific fingerprint"):
        world.run(resume=True, seeds=["0"], **CHANGED_SETTINGS[name])
    assert world.events == [], "the refusal must precede every model load and every unit of work"
    assert _tree_digest(world.out_dir) == committed


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_resume_refuses_a_changed_panel_digest(r, tmp_path, monkeypatch, benchmark):
    world = _completed_single_seed_run(r, monkeypatch, tmp_path, benchmark)
    committed = _tree_digest(world.out_dir)
    world.begin_session()
    world.panel_sha = "b" * 64
    with pytest.raises(ValueError, match="scientific fingerprint"):
        world.run(resume=True, seeds=["0"])
    assert world.events == [] and _tree_digest(world.out_dir) == committed


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_resume_refuses_a_changed_pinned_weights_digest(h, r, tmp_path, monkeypatch, benchmark):
    world = _completed_single_seed_run(r, monkeypatch, tmp_path, benchmark)
    committed = _tree_digest(world.out_dir)
    pins = json.loads(h.DEFAULT_PINS_PATH.read_text(encoding="utf-8"))
    block = pins["variants"]["dplm_150m"]["files"]["pytorch_model.bin"]
    block["sha256"] = ("0" if block["sha256"][0] != "0" else "1") + block["sha256"][1:]  # still a valid 64-hex digest, different bytes
    changed = _write_document(tmp_path / "pins_changed.json", pins)
    world.begin_session()
    with pytest.raises(ValueError, match="scientific fingerprint"):
        world.run(resume=True, seeds=["0"], pins_path=str(changed))
    assert world.events == [] and _tree_digest(world.out_dir) == committed


DAMAGES = {
    "required-field-deleted-and-resealed": (lambda doc: doc["methods"]["dpo"].pop("closed_panel"), True, "'closed_panel' is missing or empty"),
    "required-field-emptied-and-resealed": (lambda doc: doc["methods"]["dpo"].update(closed_panel={}), True, "'closed_panel' is missing or empty"),
    "required-field-deleted-not-resealed": (lambda doc: doc["methods"]["dpo"].pop("closed_panel"), False, "not validly sealed"),
    "claimed-method-absent-and-resealed": (lambda doc: doc["methods"].pop("dpo"), True, "'methods' must hold exactly"),
}


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("damage", sorted(DAMAGES))
def test_resume_refuses_a_savepoint_that_claims_a_method_but_lacks_a_required_result(h, r, tmp_path, monkeypatch, benchmark, damage):
    world = _completed_single_seed_run(r, monkeypatch, tmp_path, benchmark)
    edit, reseal, message = DAMAGES[damage]
    path = world.path(A2_BUDGET[benchmark], 0)
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    _write_document(path, _reseal(h, document) if reseal else document)
    damaged = _tree_digest(world.out_dir)
    world.begin_session()
    with pytest.raises(ValueError, match=message):
        world.run(resume=True, seeds=["0"])
    assert world.events == [] and _tree_digest(world.out_dir) == damaged, "a damaged savepoint is refused, never repaired or recomputed"


LEGACY_FILES = {
    "savepoint-without-schema": ("unit", lambda h, d: {k: v for k, v in d.items() if k not in ("schema", "sha256")}, "has schema None"),
    "savepoint-without-seal": ("unit", lambda h, d: {k: v for k, v in d.items() if k != "sha256"}, "not validly sealed"),
    "savepoint-without-fingerprint": ("unit", lambda h, d: _reseal(h, {k: v for k, v in d.items() if k != "scientific_fingerprint"}),
                                      "bound to scientific fingerprint None"),
    "manifest-without-seal": ("manifest", lambda h, d: {k: v for k, v in d.items() if k != "sha256"}, "not validly sealed"),
    "summary-without-schema": ("summary", lambda h, d: {"benchmark": d["result"]["benchmark"], "result": d["result"]}, "has schema None"),
}


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("kind", sorted(LEGACY_FILES))
def test_resume_refuses_a_legacy_unbound_file_in_the_output_directory(h, r, tmp_path, monkeypatch, benchmark, kind):
    world = _completed_single_seed_run(r, monkeypatch, tmp_path, benchmark)
    target, transform, message = LEGACY_FILES[kind]
    path = {"unit": world.path(A2_BUDGET[benchmark], 0), "manifest": world.out_dir / "run_manifest.json",
            "summary": world.out_dir / "summary.json"}[target]
    _write_document(path, transform(h, json.loads(path.read_text(encoding="utf-8"))))
    legacy = _tree_digest(world.out_dir)
    world.begin_session()
    with pytest.raises(ValueError, match=message):
        world.run(resume=True, seeds=["0"])
    assert world.events == [] and _tree_digest(world.out_dir) == legacy


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_a_directory_holding_only_a_legacy_savepoint_is_refused_with_and_without_resume(r, tmp_path, monkeypatch, benchmark):
    world = A2Harness(r, monkeypatch, tmp_path, benchmark)
    world.out_dir.mkdir()
    legacy = world.out_dir / f"{A2_PREFIX[benchmark]}_k{A2_BUDGET[benchmark]}_seed0.json"
    legacy.write_text('{"legacy": true}', encoding="utf-8")
    world.begin_session()
    with pytest.raises(ValueError, match="no run_manifest.json"):
        world.run(resume=True, seeds=["0"])
    with pytest.raises(ValueError, match="already holds committed Stage A2 work"):
        world.run(seeds=["0"])
    assert world.events == [] and legacy.read_text(encoding="utf-8") == '{"legacy": true}'


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_changing_only_the_hardware_keeps_the_fingerprint_and_never_relabels_reused_units(h, r, tmp_path, monkeypatch, benchmark):
    """A resume may move between GPUs: the fingerprint ignores hardware, units keep the hardware that REALLY ran them, and a
    complete resume on a third GPU still describes only the two environments that did the work."""
    world, k = A2Harness(r, monkeypatch, tmp_path, benchmark), A2_BUDGET[benchmark]
    world.begin_session()
    world.fail_on = lambda event: event[:2] == ("train", "rwr_fkl")
    with pytest.raises(SimulatedCrash):
        world.run(seeds=["0"])
    manifest_bytes = (world.out_dir / "run_manifest.json").read_bytes()
    first = world.unit(k, 0)
    reused = list(first["completed_groups"])
    assert "dpo_fkl" in reused and "rwr_fkl" not in reused

    world.hardware = dict(A2_A100)
    world.begin_session()
    assert world.run(resume=True, seeds=["0"]) == 0, "a different GPU must not invalidate the fingerprint"
    assert (world.out_dir / "run_manifest.json").read_bytes() == manifest_bytes
    manifest = json.loads(manifest_bytes)
    assert manifest["execution_metadata"]["gpu_name"] == A2_L4["gpu_name"], "the first session's hardware is never relabelled"
    unit = world.unit(k, 0)
    assert unit["scientific_fingerprint"] == manifest["scientific_fingerprint"] == first["scientific_fingerprint"]
    assert unit["probe_meta"] == first["probe_meta"]
    for group in reused:
        assert unit["execution_metadata"][group] == first["execution_metadata"][group]
        assert unit["execution_metadata"][group]["gpu_name"] == A2_L4["gpu_name"]
    for group in ("rwr_fkl", "dpo_fkl_shuffled"):
        assert unit["execution_metadata"][group]["gpu_name"] == A2_A100["gpu_name"]
    summary = world.read("summary.json")
    assert summary["scientific_fingerprint"] == manifest["scientific_fingerprint"]
    assert {env["gpu_name"] for env in summary["hardware"]["environments"]} == {A2_L4["gpu_name"], A2_A100["gpu_name"]}
    assert summary["hardware"]["gpu_name"] == "mixed"
    verbatim = summary["result"]["runs_by_budget"][str(k)]["0"]["execution_metadata"]
    assert verbatim["sir"]["gpu_name"] == A2_L4["gpu_name"] and verbatim["rwr_fkl"]["gpu_name"] == A2_A100["gpu_name"]

    def forbidden(*args, **kwargs):
        raise AssertionError("must not load model on complete resume")

    monkeypatch.setattr(r, "load_trainable_policy", forbidden)
    world.hardware = dict(A2_H100)
    world.begin_session()
    assert world.run(resume=True, seeds=["0"]) == 0
    again = world.read("summary.json")
    assert {env["gpu_name"] for env in again["hardware"]["environments"]} == {A2_L4["gpu_name"], A2_A100["gpu_name"]}
    assert A2_H100["gpu_name"] not in json.dumps(again), "reused units must never be relabelled as the GPU of the current session"


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_a_fresh_invocation_on_an_occupied_output_dir_refuses_and_clobbers_nothing(r, tmp_path, monkeypatch, benchmark):
    world = _completed_single_seed_run(r, monkeypatch, tmp_path, benchmark)
    complete = _tree_digest(world.out_dir)
    world.begin_session()
    with pytest.raises(ValueError, match="already holds committed Stage A2 work"):
        world.run(seeds=["0"])
    assert world.events == [] and _tree_digest(world.out_dir) == complete

    partial = tmp_path / "partial"  # a run that died before its first unit commit is just as occupied
    world.begin_session()
    world.fail_on = lambda event: event == ("probe",)
    with pytest.raises(SimulatedCrash):
        world.run(output_dir=partial, seeds=["0"])
    occupied = _tree_digest(partial)
    assert "run_manifest.json" in occupied
    world.begin_session()
    with pytest.raises(ValueError, match="already holds committed Stage A2 work"):
        world.run(output_dir=partial, seeds=["0"])
    assert world.events == [] and _tree_digest(partial) == occupied


# ------------------------------------------------------------------------------------------------------------------------
# Test 14: deterministic initialisation and chunk-sensitive sampling (tiny REAL CPU DPLM)
# ------------------------------------------------------------------------------------------------------------------------

def _patch_tiny_pinned_loader(r, monkeypatch):
    """``load_trainable_policy`` against a deterministic tiny random trunk instead of a pinned checkpoint (no weights, no pins file)."""
    from smallAntibodyGen.models import dplm_policy as dplm

    # ``pinned_weights_identity`` reads ``pins["variants"][backbone]``, so the stub must be the repository's real pins document
    # (loaded BEFORE the patch, from the real path) rather than a placeholder dict; the weights loader below stays stubbed.
    real_pins = r.dplm_pins.load_pins(PINS_PATH)
    monkeypatch.setattr(r.dplm_pins, "load_pins", lambda path: real_pins)
    monkeypatch.setattr(
        r.dplm_mod, "load_pinned_dplm",
        lambda weights_dir, *, pins, variant, device: dplm.NativeDPLM.random_init(tiny_dplm_config(), seed=1, std=0.3))


def _adapters(policy) -> dict:
    return {name: parameter.detach().clone() for name, parameter in policy.model.named_parameters() if "lora_" in name}


def test_adapter_initialisation_is_bitwise_identical_whatever_the_ambient_rng_and_the_callers_rng_is_restored(r, tmp_path, monkeypatch):
    """``lora_B`` starts at zero by construction, so its equality is the weak half; ``lora_A`` is the ``kaiming_uniform_`` draw that an
    unseeded construction would take from whatever the process happened to have drawn earlier."""
    import torch

    _patch_tiny_pinned_loader(r, monkeypatch)

    def build():
        return r.load_trainable_policy("dplm_150m", tmp_path / "weights", device="cpu", lora_rank=2, score_batch_size=2,
                                       pins_path=tmp_path / "pins.json")

    torch.manual_seed(2024)
    caller_state = torch.get_rng_state()
    first_policy, _, first_reset = build()
    assert torch.equal(torch.get_rng_state(), caller_state), "the caller's RNG state must be restored after construction"
    first = _adapters(first_policy)

    torch.manual_seed(7)
    torch.rand(1000)  # unrelated ambient draws before the second construction
    ambient_state = torch.get_rng_state()
    second_policy, _, second_reset = build()
    assert torch.equal(torch.get_rng_state(), ambient_state)
    second = _adapters(second_policy)

    assert first and first.keys() == second.keys() == first_reset.keys() == second_reset.keys()
    assert sum(name.endswith("lora_A") for name in first) == sum(name.endswith("lora_B") for name in first) > 0
    for name in first:
        assert torch.equal(first[name], second[name]), f"{name} depends on the ambient RNG"
        assert torch.equal(first_reset[name], second_reset[name]) and torch.equal(first_reset[name], first[name])
    assert any(bool(tensor.abs().sum() > 0) for name, tensor in first.items() if name.endswith("lora_A")), "lora_A must be a real draw"

    # Control: the UNSEEDED body does depend on the ambient RNG, so the equality above is evidence, not a tautology.
    def unseeded(seed):
        torch.manual_seed(seed)
        policy, _, _ = r._construct_policy("dplm_150m", tmp_path / "weights", device="cpu", lora_rank=2, score_batch_size=2,
                                           pins_path=tmp_path / "pins.json")
        return _adapters(policy)

    control_a, control_b = unseeded(1), unseeded(2)
    assert any(not torch.equal(control_a[name], control_b[name]) for name in control_a if name.endswith("lora_A"))


def _assert_law9_preserved(template, draws):
    """Every draw keeps the template's frame: chains, lengths, edit sites and every non-edit residue; edit residues are canonical."""
    assert len(draws) > 0
    sites = {index for chain, index in template.edit_sites if chain == "H"}
    for draw in draws:
        assert draw.edit_sites == template.edit_sites and draw.light == template.light and len(draw.heavy) == len(template.heavy)
        for index, (got, parent) in enumerate(zip(draw.heavy, template.heavy)):
            if index in sites:
                assert got in AMINO, f"position {index} drew the non-canonical residue {got!r}"
            else:
                assert got == parent, f"position {index} is not an edit site but changed from {parent!r} to {got!r}"


def test_sampling_is_valid_under_every_chunking_and_the_chunking_is_part_of_the_seeded_execution():
    """Not a claim that chunking is invisible: the RNG draws are made per chunk, so a different ``batch_size`` is a different
    seeded execution (which is why ``forward_batch_size`` and ``eval_batch_size`` are in the fingerprint)."""
    from smallAntibodyGen.experiments import her2_routes_serial as serial
    from smallAntibodyGen.policies import AntibodySequence

    policy = make_tiny_dplm_policy()
    template = AntibodySequence("QVQLVESGGGLVQ", "DIQMTQSPSSLSA", edit_sites=tuple((serial.HEAVY, index) for index in range(3, 9)))
    chunked = policy.sample(template, n_samples=8, steps=4, seed=123, batch_size=4)
    whole = policy.sample(template, n_samples=8, steps=4, seed=123, batch_size=8)
    repeated = policy.sample(template, n_samples=8, steps=4, seed=123, batch_size=4)
    assert len(chunked.sequences) == len(whole.sequences) == 8
    _assert_law9_preserved(template, chunked.sequences)
    _assert_law9_preserved(template, whole.sequences)
    assert chunked.sequences == repeated.sequences, "the same seed AND the same chunking must reproduce the same draws"
    assert chunked.sequences != whole.sequences, "chunking changes the seeded execution; it must not be treated as invisible"


# ------------------------------------------------------------------------------------------------------------------------
# Test 15: preflight (a REAL 1-step CPU dpo_fkl, mocked CUDA telemetry)
# ------------------------------------------------------------------------------------------------------------------------

class FakeTelemetry:
    """Stands in for ``CudaTelemetry``: fixed counters, and a log of how the preflight drove it."""

    def __init__(self, *, initial=None, peaks=None):
        self._initial, self._peaks, self.calls = initial, peaks, []

    def initial_memory(self):
        self.calls.append("initial_memory")
        return self._initial

    def reset_peak(self):
        self.calls.append("reset_peak")

    def synchronize(self):
        self.calls.append("synchronize")

    def peaks(self):
        self.calls.append("peaks")
        return self._peaks


PREFLIGHT_WORDS = ("EFG", "AAA", "WWW", "YYY", "KKK", "LLL", "DDD", "RRR", "QQQ", "NNN", "SSS", "TTT")


def _preflight_argv(tmp_path, *, backbone="dplm_150m") -> list:
    return ["run", "--benchmark", "emibetuzumab", "--backbone", backbone, "--weights-dir", str(tmp_path / "weights"),
            "--output-dir", str(tmp_path / "production_out"), "--emi-panel-json", str(tmp_path / "panel.json"), "--device", "cpu",
            "--budgets", "8", "--seeds", "0", "--train-steps", "3", "--fkl-samples", "2", "--max-pairs", "8", "--train-batch-size", "4",
            "--forward-batch-size", "2", "--eval-batch-size", "4", "--n-open-samples", "4", "--dplm-lora-rank", "2",
            "--dplm-sample-steps", "2", "--n-proposals", "4", "--n-select", "2"]


def _preflight_world(r, monkeypatch, tmp_path):
    """A tiny REAL LoRA ``DPLMPolicy`` + frozen reference (through the runner's own loader) and a synthetic Emibetuzumab panel."""
    import numpy as np
    from smallAntibodyGen.experiments import her2_routes_serial as serial
    from smallAntibodyGen.policies import AntibodySequence
    from smallAntibodyGen.policies.base import substitute_sites

    _patch_tiny_pinned_loader(r, monkeypatch)
    policy, ref, reset = r.load_trainable_policy("dplm_150m", tmp_path / "weights", device="cpu", lora_rank=2, score_batch_size=2,
                                                 pins_path=tmp_path / "pins.json")
    template = AntibodySequence("ACDEFGHIKL", "MNPQRSTVWY", edit_sites=((serial.HEAVY, 3), (serial.HEAVY, 4), (serial.HEAVY, 5)))

    def variant(letters):
        return substitute_sites(template, dict(zip(template.edit_sites, letters)))

    data = {"name": "emibetuzumab", "template": template, "sites": template.edit_sites,
            "train_seqs": [variant(word) for word in PREFLIGHT_WORDS[:8]], "train_ant": np.array([i % 2 for i in range(8)], dtype=np.int64),
            "test_seqs": [variant(word) for word in PREFLIGHT_WORDS[8:]], "test_ids": [f"t{i}" for i in range(4)],
            "test_requested": [True, False, True, False], "test_downstream": [True, True, False, False],
            "panel_sha256": "c" * 64, "assay_metadata": {"panel": "synthetic"}}
    argv = _preflight_argv(tmp_path)
    pending = {"units": {(8, 0): ["sir", "dpo", "dpo_fkl", "rwr_fkl", "dpo_fkl_shuffled"]}, "zeroshot": True}
    return SimpleNamespace(policy=policy, ref=ref, reset=reset, data=data, argv=argv, args=r.build_parser().parse_args(argv),
                           pending=pending, out_dir=tmp_path / "production_out")


def _run_core(h, world, *, telemetry, initial, tier="l4_24gb"):
    return h.run_preflight_core(world.args, data=world.data, policy=world.policy, ref_policy=world.ref,
                                hardware={"tier": tier, "name": "NVIDIA L4"}, load_seconds=1.25, initial_memory=initial,
                                telemetry=telemetry, pending=world.pending)


def test_preflight_core_runs_one_real_cpu_dpo_fkl_step_and_a_full_evaluation_block(h, r, tmp_path, monkeypatch):
    world = _preflight_world(r, monkeypatch, tmp_path)
    calls, train_kwargs, train_results = [], [], []
    for name in ("train_steered_policy", "score_panel_detached", "extract_edit_site_features"):
        def spy(*args, _name=name, _real=getattr(r, name), **kwargs):
            calls.append(_name)
            outcome = _real(*args, **kwargs)
            if _name == "train_steered_policy":
                train_kwargs.append(kwargs)
                train_results.append(outcome)
            return outcome

        monkeypatch.setattr(r, name, spy)
    real_sample = world.policy.sample

    def sample(*args, **kwargs):
        calls.append("sample")
        return real_sample(*args, **kwargs)

    monkeypatch.setattr(world.policy, "sample", sample)
    telemetry = FakeTelemetry(peaks=(8 * GIB, 10 * GIB))
    report = _run_core(h, world, telemetry=telemetry, initial=(23 * GIB, 24 * GIB))

    assert [calls.count(name) for name in ("train_steered_policy", "score_panel_detached", "extract_edit_site_features")] == [1, 1, 1]
    assert (calls.index("train_steered_policy") < calls.index("score_panel_detached") < calls.index("extract_edit_site_features")
            < calls.index("sample", calls.index("extract_edit_site_features")))
    kwargs = train_kwargs[0]
    assert (kwargs["method"], kwargs["train_steps"], kwargs["seed"]) == ("dpo_fkl", 1, 3000)
    assert (kwargs["forward_batch_size"], kwargs["fkl_samples"], kwargs["reference_steps"], kwargs["batch_size"]) == (2, 2, 2, 4)
    assert kwargs["mode"] == "masked_pll_edit" and kwargs["rewards"] is None and kwargs["piggen_top_k"] is None
    assert train_results[0].method == "dpo_fkl" and train_results[0].completed_steps == 1 and train_results[0].selected_elements > 0

    assert report["schema"] == h.PREFLIGHT_SCHEMA and report["status"] == "passed" and report["reason"] is None and report["reasons"] == []
    assert (report["benchmark"], report["backbone"], report["tier"], report["gpu_name"]) == ("emibetuzumab", "dplm_150m", "l4_24gb", "NVIDIA L4")
    assert (report["forward_batch_size"], report["eval_batch_size"], report["fkl_samples"]) == (2, 4, 2)
    assert (report["dplm_lora_rank"], report["dplm_sample_steps"], report["train_batch_size"]) == (2, 2, 4)
    assert (report["preflight_train_rows"], report["preflight_pairs"]) == (8, 8)
    measured = report["measurements"]
    assert measured["load_seconds"] == 1.25 and measured["step_seconds"] >= 0 and measured["eval_seconds"] >= 0
    assert (measured["initial_free_bytes"], measured["total_bytes"]) == (23 * GIB, 24 * GIB)
    assert (measured["peak_allocated_bytes"], measured["peak_reserved_bytes"]) == (8 * GIB, 10 * GIB)
    assert report["memory_checks"] == "applied" and report["pending"] == {"units": 1, "zeroshot": True}
    assert report["limits"] == {"peak_reserved_fraction": h.PEAK_RESERVED_FRACTION, "tier_peak_cap_bytes": h.TIER_PEAK_CAP_BYTES["l4_24gb"],
                                "busy_fraction": h.BUSY_FRACTION}
    assert report["eta"]["approximate"] is True and report["eta"]["remaining_trained_group_requests"] == 4
    assert report["eta"]["remaining_training_steps"] == 12, "3 steps x 4 pending trained groups, though the preflight itself ran ONE step"
    assert telemetry.calls[0] == "reset_peak" and telemetry.calls.count("synchronize") >= 2 and "peaks" in telemetry.calls
    json.dumps(report, allow_nan=False)  # the report must be strict JSON


def test_preflight_core_without_cuda_counters_runs_for_real_and_skips_the_memory_checks(h, r, tmp_path, monkeypatch):
    world = _preflight_world(r, monkeypatch, tmp_path)
    report = _run_core(h, world, telemetry=h.NullTelemetry(), initial=None, tier="cpu")
    assert report["status"] == "passed" and report["reasons"] == [] and report["memory_checks"] == "skipped_no_cuda"
    assert report["measurements"]["step_seconds"] >= 0 and report["measurements"]["peak_reserved_bytes"] is None
    assert report["measurements"]["total_bytes"] is None


HEADROOM = [
    # id, tier, (free, total), (allocated, reserved), expected fragment of the ONE reason
    ("over-80-percent", "a100_40gb", (39 * GIB, 40 * GIB), (30 * GIB, 33 * GIB), "exceeds 80%"),
    ("l4-hard-cap", "l4_24gb", (23 * GIB, 24 * GIB), (17 * GIB, int(18.6 * GIB)), "l4_24gb cap of 18.5 GiB"),
    ("t4-hard-cap", "t4_16gb", (15 * GIB, 16 * GIB), (11 * GIB, int(12.1 * GIB)), "t4_16gb cap of 12.0 GiB"),
    ("gpu-already-occupied", "l4_24gb", (10 * GIB, 24 * GIB), (6 * GIB, 8 * GIB), "another process holds it"),
]


@pytest.mark.parametrize("tier,initial,peaks,fragment", [case[1:] for case in HEADROOM], ids=[case[0] for case in HEADROOM])
def test_preflight_core_reports_each_headroom_failure_after_a_real_step(h, r, tmp_path, monkeypatch, tier, initial, peaks, fragment):
    world = _preflight_world(r, monkeypatch, tmp_path)
    report = _run_core(h, world, telemetry=FakeTelemetry(peaks=peaks), initial=initial, tier=tier)
    assert report["status"] == "failed" and report["reason"] == "headroom"
    assert len(report["reasons"]) == 1 and fragment in report["reasons"][0], report["reasons"]
    assert report["measurements"]["step_seconds"] is not None, "the failure is a measurement, not a refusal to try"
    assert report["measurements"]["peak_reserved_bytes"] == peaks[1] and report["tier"] == tier


@pytest.mark.parametrize("tier,total,free,reserved,fragments", [
    ("l4_24gb", 24, 23 * GIB, 10 * GIB, []),
    ("l4_24gb", 24, 23 * GIB, int(18.5 * GIB), []),                                   # exactly the cap: not exceeded
    ("l4_24gb", 24, 23 * GIB, int(18.5 * GIB) + 1, ["l4_24gb cap"]),
    ("t4_16gb", 16, 15 * GIB, int(12.0 * GIB), []),
    ("t4_16gb", 16, 15 * GIB, int(12.0 * GIB) + 1, ["t4_16gb cap"]),
    ("a100_40gb", 40, 39 * GIB, 33 * GIB, ["exceeds 80%"]),
    ("a100_80gb", 80, 79 * GIB, 63 * GIB, []),
    ("l4_24gb", 24, 18 * GIB, 5 * GIB, []),                                           # exactly 25% already in use: not busy
    ("l4_24gb", 24, 18 * GIB - 1, 5 * GIB, ["already"]),
    ("l4_24gb", 24, 5 * GIB, 20 * GIB, ["already", "exceeds 80%", "l4_24gb cap"]),    # every rule at once
])
def test_headroom_arithmetic_at_and_around_every_limit(h, tier, total, free, reserved, fragments):
    reasons = h.evaluate_headroom({"total_bytes": total * GIB, "initial_free_bytes": free, "peak_reserved_bytes": reserved}, tier)
    assert len(reasons) == len(fragments), reasons
    for fragment in fragments:
        assert any(fragment in reason for reason in reasons), (fragment, reasons)


def test_headroom_has_nothing_to_judge_without_cuda_counters(h):
    assert h.evaluate_headroom({"total_bytes": None, "initial_free_bytes": None, "peak_reserved_bytes": None}, "l4_24gb") == []
    assert h.evaluate_headroom({"total_bytes": None, "initial_free_bytes": None, "peak_reserved_bytes": 99 * GIB}, "t4_16gb") == []
    unknown_free = {"total_bytes": 24 * GIB, "initial_free_bytes": None, "peak_reserved_bytes": 10 * GIB}
    assert h.evaluate_headroom(unknown_free, "l4_24gb") == []


def test_preflight_core_turns_a_cuda_oom_into_a_structured_failure_and_reraises_everything_else(h, r, tmp_path, monkeypatch):
    world = _preflight_world(r, monkeypatch, tmp_path)

    def oom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (simulated)")

    monkeypatch.setattr(r, "train_steered_policy", oom)
    telemetry = FakeTelemetry(peaks=(20 * GIB, 23 * GIB))
    report = _run_core(h, world, telemetry=telemetry, initial=(23 * GIB, 24 * GIB))
    assert report["status"] == "failed" and report["reason"] == "cuda_out_of_memory"
    assert len(report["reasons"]) == 1 and "forward_batch_size=2" in report["reasons"][0] and "eval_batch_size=4" in report["reasons"][0]
    assert "no automatic fallback" in report["reasons"][0]
    assert report["measurements"]["step_seconds"] is None and report["measurements"]["peak_reserved_bytes"] == 23 * GIB
    assert "eta" not in report

    def broken(*args, **kwargs):
        raise RuntimeError("device-side assert triggered")

    monkeypatch.setattr(r, "train_steered_policy", broken)
    with pytest.raises(RuntimeError, match="device-side assert"):
        _run_core(h, world, telemetry=FakeTelemetry(peaks=(0, 0)), initial=(23 * GIB, 24 * GIB))


def _install_preflight_cli(h, r, monkeypatch, world, telemetry, *, tier="l4_24gb"):
    names = {"l4_24gb": "NVIDIA L4", "t4_16gb": "Tesla T4", "a100_40gb": "NVIDIA A100-SXM4-40GB"}
    monkeypatch.setattr(h, "collect_gpu_info", lambda: {"schema": h.GPU_INFO_SCHEMA, "cuda_available": True, "name": names[tier],
                                                        "tier": tier, "total_bytes": 24 * GIB, "bf16_supported": True})
    monkeypatch.setattr(h, "make_telemetry", lambda device: telemetry)
    monkeypatch.setattr(r, "load_emibetuzumab_panel", lambda path: world.data)
    monkeypatch.setattr(r, "load_trainable_policy", lambda *args, **kwargs: (world.policy, world.ref, world.reset))


def _written_run_artifacts(root: Path) -> list:
    pattern = re.compile(r"^(?:emi|ym0693)_k[0-9]+_seed[0-9]+\.json$")
    return sorted(path.name for path in Path(root).rglob("*") if path.is_file()
                  and (path.name in ("run_manifest.json", "emi_zeroshot.json", "summary.json") or pattern.match(path.name)))


@pytest.mark.parametrize("tier,initial,peaks,code,status,reason", [
    ("l4_24gb", (23 * GIB, 24 * GIB), (8 * GIB, 10 * GIB), 0, "passed", None),
    ("l4_24gb", (10 * GIB, 24 * GIB), (6 * GIB, 8 * GIB), 2, "failed", "headroom"),
    ("l4_24gb", (23 * GIB, 24 * GIB), (17 * GIB, int(18.6 * GIB)), 2, "failed", "headroom"),
], ids=["passes", "occupied-gpu", "l4-cap"])
def test_preflight_command_reports_through_its_exit_code_and_never_writes_run_artifacts(h, r, tmp_path, monkeypatch, tier, initial, peaks,
                                                                                         code, status, reason):
    world = _preflight_world(r, monkeypatch, tmp_path)
    _install_preflight_cli(h, r, monkeypatch, world, FakeTelemetry(initial=initial, peaks=peaks), tier=tier)
    report_path = tmp_path / "OUT_ROOT" / "preflight" / "preflight_report.json"
    assert h.main(["preflight", "--report", str(report_path), "--", *world.argv]) == code
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert (report["status"], report["reason"], report["schema"]) == (status, reason, h.PREFLIGHT_SCHEMA)
    assert not world.out_dir.exists(), "the production --output-dir must not even be created by a preflight"
    assert _written_run_artifacts(tmp_path) == []
    assert _tmp_siblings(tmp_path) == []


def test_preflight_command_with_an_existing_output_dir_leaves_it_byte_identical(h, r, tmp_path, monkeypatch):
    world = _preflight_world(r, monkeypatch, tmp_path)
    world.out_dir.mkdir()
    (world.out_dir / "keep.txt").write_text("not a run artifact", encoding="utf-8")
    before = _tree_digest(world.out_dir)
    _install_preflight_cli(h, r, monkeypatch, world, FakeTelemetry(initial=(23 * GIB, 24 * GIB), peaks=(8 * GIB, 10 * GIB)))
    assert h.main(["preflight", "--report", str(tmp_path / "report.json"), "--", *world.argv]) == 0
    assert _tree_digest(world.out_dir) == before


def test_preflight_command_turns_oom_during_the_step_and_during_loading_into_structured_reports(h, r, tmp_path, monkeypatch):
    world = _preflight_world(r, monkeypatch, tmp_path)
    _install_preflight_cli(h, r, monkeypatch, world, FakeTelemetry(initial=(23 * GIB, 24 * GIB), peaks=(20 * GIB, 23 * GIB)))

    def oom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (simulated)")

    monkeypatch.setattr(r, "train_steered_policy", oom)
    step_report = tmp_path / "step" / "report.json"
    assert h.main(["preflight", "--report", str(step_report), "--", *world.argv]) == 2
    assert json.loads(step_report.read_text(encoding="utf-8"))["reason"] == "cuda_out_of_memory"

    monkeypatch.setattr(r, "load_trainable_policy", oom)
    load_report = tmp_path / "load" / "report.json"
    assert h.main(["preflight", "--report", str(load_report), "--", *world.argv]) == 2
    loaded = json.loads(load_report.read_text(encoding="utf-8"))
    assert loaded["status"] == "failed" and loaded["reason"] == "cuda_out_of_memory" and "while loading" in loaded["reasons"][0]
    assert not world.out_dir.exists() and _written_run_artifacts(tmp_path) == []


def test_preflight_command_refuses_a_gated_tier_before_any_model_is_built(h, r, tmp_path, monkeypatch):
    world = _preflight_world(r, monkeypatch, tmp_path)
    _install_preflight_cli(h, r, monkeypatch, world, FakeTelemetry(), tier="t4_16gb")

    def forbidden(*args, **kwargs):
        raise AssertionError("no model may be built on a gated tier")

    monkeypatch.setattr(r, "load_trainable_policy", forbidden)
    argv = _preflight_argv(tmp_path, backbone="dplm_650m")
    report_path = tmp_path / "gated.json"
    assert h.main(["preflight", "--report", str(report_path), "--", *argv]) == 2
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert (report["status"], report["reason"], report["tier"]) == ("failed", "hardware_gate", "t4_16gb")
    assert "--allow-t4-650m" in report["reasons"][0] and not world.out_dir.exists()


# ------------------------------------------------------------------------------------------------------------------------
# Test 16: atomic JSON / ZIP export and secret / path hygiene
# ------------------------------------------------------------------------------------------------------------------------

SECRET_TOKEN = "hf_SUPERSECRETTOKEN12345"
WORKSTATION_PATH = "C:/Users/secret_workstation/raw_path"


def test_atomic_json_failure_preserves_the_committed_file_and_leaves_no_temp(h, tmp_path, monkeypatch):
    path = tmp_path / "doc.json"
    h.atomic_json(path, {"version": 1})
    committed = path.read_bytes()

    def failing(source, destination):
        raise OSError(errno.EIO, "simulated replace failure")

    fresh = tmp_path / "never_committed.json"
    with monkeypatch.context() as scoped:
        scoped.setattr(h, "_REPLACE_DELAY_SECONDS", 0.0)
        scoped.setattr(h.os, "replace", failing)
        with pytest.raises(OSError, match="simulated replace failure"):
            h.atomic_json(path, {"version": 2})
        with pytest.raises(OSError, match="simulated replace failure"):
            h.atomic_json(fresh, {"version": 1})
    assert path.read_bytes() == committed and json.loads(committed) == {"version": 1}
    assert not fresh.exists(), "a first write that fails must not leave a half-written document under its final name"
    assert _tmp_siblings(tmp_path) == []
    h.atomic_json(path, {"version": 2})  # once the fault clears the very same call succeeds
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 2} and _tmp_siblings(tmp_path) == []


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_stale_temp_files_are_never_adopted_as_savepoints_and_never_disturbed(h, r, tmp_path, monkeypatch, benchmark):
    world, k, prefix = A2Harness(r, monkeypatch, tmp_path, benchmark), A2_BUDGET[benchmark], A2_PREFIX[benchmark]
    world.out_dir.mkdir()
    decoy = h.seal_document({"schema": r.SAVEPOINT_SCHEMA, "scientific_fingerprint": "0" * 64, "note": "a killed writer's leftover"})
    stale = [world.out_dir / f".{prefix}_k{k}_seed0.json.4242.{'ab' * 16}.tmp", world.out_dir / f"{prefix}_k{k}_seed0.json.tmp"]
    for path in stale:
        _write_document(path, decoy)
    leftovers = {path.name: path.read_bytes() for path in stale}

    world.begin_session()
    assert world.run(seeds=["0"]) == 0, "temp files are not committed work: a fresh run needs no --resume"
    assert world.commits() == [(k, 0, group) for group in A2_GROUPS[benchmark]]
    assert {path.name: path.read_bytes() for path in stale} == leftovers, "stale temps are neither adopted, rewritten nor deleted"
    assert world.unit(k, 0)["complete"] is True and h.has_valid_seal(world.unit(k, 0))

    def forbidden(*args, **kwargs):
        raise AssertionError("must not load model on complete resume")

    monkeypatch.setattr(r, "load_trainable_policy", forbidden)
    world.begin_session()
    assert world.run(resume=True, seeds=["0"]) == 0 and world.events == []


RUN_DIR, PARITY_DIR, O10_DIR = "emibetuzumab_dplm_150m", "parity_dplm_650m", "o10_dplm_650m"
RUN_DOCUMENTS = {"run_manifest.json": "stage-a2-run-manifest/1", "emi_zeroshot.json": "stage-a2-emi-zeroshot/1",
                 "emi_k64_seed0.json": "stage-a2-seed-savepoint/1", "summary.json": "stage-a2-generative-steering/1"}


@pytest.fixture()
def export_world(h, o10_world, tmp_path):
    """A realistic ``OUT_ROOT``: sealed run files, a sealed portable parity summary, a verified O10 chain (the real one from
    ``o10_world``) and a pile of bait that must never be exported."""
    root = tmp_path / "OUT_ROOT"
    run = root / RUN_DIR
    for name, schema in RUN_DOCUMENTS.items():
        _write_document(run / name, h.seal_document({"schema": schema, "kind": name}))
    _write_document(root / PARITY_DIR / h.PARITY_SUMMARY_NAME,
                    h.skipped_parity_summary({"name": "NVIDIA T4", "tier": "t4_16gb", "bf16_supported": False}))
    shutil.copytree(o10_world.output_dir, root / O10_DIR)
    # -- bait: every one of these carries a sentinel and none may reach the archive ----------------------------------------
    _write_document(root / PARITY_DIR / "report.json", {"schema": "dplm-parity-report/1",
                                                          "invocation": f"python dplm_parity.py --weights-dir {WORKSTATION_PATH}"})
    _write_document(root / "notes.json", {"note": SECRET_TOKEN})
    (root / ".env").write_text(f"HF_TOKEN={SECRET_TOKEN}\n", encoding="utf-8")
    _write_document(root / "preflight" / "preflight_report.json", h.seal_document({"schema": h.PREFLIGHT_SCHEMA, "path": WORKSTATION_PATH}))
    _write_document(root / "scratch" / "tmp.json", {"token": SECRET_TOKEN})
    _write_document(run / "notes.json", {"note": SECRET_TOKEN})
    (run / ".env").write_text(f"HF_TOKEN={SECRET_TOKEN}\n", encoding="utf-8")
    stale_body = h.seal_document({"schema": "stage-a2-seed-savepoint/1", "token": SECRET_TOKEN})
    _write_document(run / f".emi_k64_seed1.json.4242.{'ab' * 16}.tmp", stale_body)
    _write_document(run / "emi_k64_seed1.json.tmp", stale_body)
    _write_document(root / ".hf_cache" / "run_manifest.json", h.seal_document({"schema": "stage-a2-run-manifest/1", "token": SECRET_TOKEN}))
    _write_document(root / "orphan_run" / "emi_k64_seed0.json", stale_body)  # a savepoint with no run_manifest.json beside it
    audit_names = sorted(path.name for path in (o10_world.output_dir / "o10_audit").iterdir() if path.is_file())
    expected = ({f"{RUN_DIR}/{name}" for name in RUN_DOCUMENTS} | {f"{PARITY_DIR}/{h.PARITY_SUMMARY_NAME}", f"{O10_DIR}/completion.json"}
                | {f"{O10_DIR}/o10_audit/{name}" for name in audit_names} | {"export_manifest.json"})
    return SimpleNamespace(root=root, destination=tmp_path / "drive" / "stage_a2_export.zip", local_root=tmp_path / "local", expected=expected,
                           run=run)


def _export(h, world):
    return h.build_export(output_root=world.root, destination=world.destination, local_root=world.local_root)


def test_export_archives_exactly_the_sealed_inventory_and_leaks_neither_paths_nor_secrets(h, export_world, tmp_path):
    result = _export(h, export_world)
    destination = export_world.destination
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        names = sorted(archive.namelist())
        blobs = {name: archive.read(name) for name in names}
    assert set(names) == export_world.expected and len(names) == len(export_world.expected), "no duplicates, nothing extra"

    manifest = json.loads(blobs["export_manifest.json"])
    assert h.has_valid_seal(manifest) and manifest["schema"] == h.EXPORT_MANIFEST_SCHEMA and manifest["created_utc"]
    members = {member["path"]: member for member in manifest["members"]}
    assert len(members) == len(manifest["members"]) and set(members) == set(names) - {"export_manifest.json"}
    for name, member in members.items():
        assert member["bytes"] == len(blobs[name]) and member["sha256"] == hashlib.sha256(blobs[name]).hexdigest(), name
        assert blobs[name] == (export_world.root / name).read_bytes(), f"{name} must be archived byte for byte"

    for name in names:
        assert not name.endswith(".tmp") and name.split("/")[0] not in ("preflight", "scratch", ".hf_cache", "orphan_run"), name
        assert Path(name).name not in ("report.json", "notes.json", ".env", "tmp.json", "preflight_report.json"), name
    for name, blob in {**blobs, **{name: name.encode("utf-8") for name in names}}.items():
        assert SECRET_TOKEN.encode() not in blob and b"secret_workstation" not in blob and WORKSTATION_PATH.encode() not in blob, name

    assert result == {"destination": destination.name, "members": len(members), "bytes": destination.stat().st_size,
                      "sha256": h.sha256_file(destination)}
    assert str(tmp_path) not in json.dumps(result)
    assert list(export_world.local_root.iterdir()) == [], "the local build copy must be removed"
    assert _tmp_siblings(destination.parent) == []


@pytest.mark.parametrize("failure", ["replace-fails", "copy-write-fails"])
def test_a_publish_failure_preserves_the_previous_archive_intact(h, export_world, monkeypatch, failure):
    first = _export(h, export_world)
    committed = export_world.destination.read_bytes()
    _write_document(export_world.run / "emi_k64_seed1.json", h.seal_document({"schema": "stage-a2-seed-savepoint/1", "kind": "new"}))

    with monkeypatch.context() as scoped:
        if failure == "replace-fails":
            def failing(source, destination):
                raise OSError(errno.EIO, "simulated replace failure")

            scoped.setattr(h, "_REPLACE_DELAY_SECONDS", 0.0)
            scoped.setattr(h.os, "replace", failing)
            message = "simulated replace failure"
        else:
            _patch_open(scoped, wrap_writer=lambda handle: _FailingWriter(handle, fail_on_write=1))
            message = "simulated disk full"
        with pytest.raises(OSError, match=message):
            _export(h, export_world)
    assert export_world.destination.read_bytes() == committed, "the previously published archive must be untouched"
    assert _tmp_siblings(export_world.destination.parent) == [] and list(export_world.local_root.iterdir()) == []
    with zipfile.ZipFile(export_world.destination) as archive:
        assert archive.testzip() is None and f"{RUN_DIR}/emi_k64_seed1.json" not in archive.namelist()

    second = _export(h, export_world)  # once the fault clears, the same call publishes the new archive
    assert second["members"] == first["members"] + 1 and export_world.destination.read_bytes() != committed


def test_exporting_an_empty_or_inventory_free_root_raises_and_writes_nothing(h, tmp_path):
    local, destination = tmp_path / "local", tmp_path / "drive" / "export.zip"
    empty = tmp_path / "EMPTY"
    empty.mkdir()
    with pytest.raises(ValueError, match="nothing to export"):
        h.build_export(output_root=empty, destination=destination, local_root=local)
    junk = tmp_path / "JUNK"  # only things that are never exported
    _write_document(junk / "notes.json", {"note": SECRET_TOKEN})
    (junk / ".env").write_text(f"HF_TOKEN={SECRET_TOKEN}\n", encoding="utf-8")
    _write_document(junk / "preflight" / "preflight_report.json", {"path": WORKSTATION_PATH})
    _write_document(junk / "scratch" / "tmp.json", {"token": SECRET_TOKEN})
    _write_document(junk / "run" / "emi_k64_seed0.json", {"schema": "stage-a2-seed-savepoint/1"})  # no manifest beside it
    with pytest.raises(ValueError, match="nothing to export"):
        h.build_export(output_root=junk, destination=destination, local_root=local)
    assert list(tmp_path.rglob("*.zip")) == [] and not destination.exists()


@pytest.mark.parametrize("damage", ["edited-without-reseal", "unsealed", "wrong-schema"])
def test_export_refuses_an_edited_unsealed_or_foreign_member_and_writes_no_archive(h, export_world, damage):
    target = export_world.run / "summary.json"
    document = json.loads(target.read_text(encoding="utf-8"))
    if damage == "edited-without-reseal":
        document["kind"] = "edited after sealing"
    elif damage == "unsealed":
        document.pop("sha256")
    else:
        document = h.seal_document({"schema": "something-else/1", "kind": "summary.json"})
    _write_document(target, document)
    with pytest.raises(ValueError, match="refusing to export"):
        _export(h, export_world)
    assert not export_world.destination.exists() and list(export_world.destination.parent.parent.rglob("*.zip")) == []


def test_export_never_lists_the_o10_audit_directory_so_unknown_files_in_it_stay_out_of_the_archive(h, export_world):
    """``verify_unconditioned_audit`` ignores file names it does not know, so a stray secret or diagnostic dump placed INSIDE
    ``o10_audit`` passes verification. The export must take only the files the verified chain requires."""
    audit = export_world.root / O10_DIR / "o10_audit"
    (audit / ".env").write_text(f"HF_TOKEN={SECRET_TOKEN}\n", encoding="utf-8")
    _write_document(audit / "diagnostics.json", {"workstation": WORKSTATION_PATH, "token": SECRET_TOKEN})
    (audit / "notes.txt").write_text(f"scratch notes from {WORKSTATION_PATH}\n", encoding="utf-8")
    before = _tree_digest(audit)
    _export(h, export_world)
    with zipfile.ZipFile(export_world.destination) as archive:
        assert archive.testzip() is None
        blobs = {name: archive.read(name) for name in archive.namelist()}
    assert set(blobs) == export_world.expected and len(blobs) == len(export_world.expected)
    assert not {".env", "diagnostics.json", "notes.txt"} & {Path(name).name for name in blobs}
    for name, blob in {**blobs, **{name: name.encode("utf-8") for name in blobs}}.items():
        assert SECRET_TOKEN.encode() not in blob and b"secret_workstation" not in blob and WORKSTATION_PATH.encode() not in blob, name
    assert _tree_digest(audit) == before, "the strays are left exactly where they were"
    assert _tmp_siblings(export_world.destination.parent) == [] and list(export_world.local_root.iterdir()) == []


def _first_artifact(document):
    return document["artifacts"][sorted(document["artifacts"])[0]]


CUSTODY_TAMPERS = {
    "artifact-digest": lambda d: _first_artifact(d).update(sha256="0" * 64),
    "artifact-size": lambda d: _first_artifact(d).update(bytes=_first_artifact(d)["bytes"] + 1),
    "extra-claimed-file": lambda d: d["artifacts"].update({"diagnostics.json": {"bytes": 1, "sha256": "0" * 64}}),
    "claimed-file-missing": lambda d: d["artifacts"].pop(sorted(d["artifacts"])[0]),
    "audit-digest": lambda d: d.update(audit_sha256="0" * 64),
    "manifest-digest": lambda d: d.update(manifest_sha256="0" * 64),
    "protocol-unpinned": lambda d: d.pop("protocol_sha256"),
}


@pytest.mark.parametrize("tamper", sorted(CUSTODY_TAMPERS))
def test_export_refuses_a_resealed_custody_record_that_disagrees_with_the_audit_files(h, export_world, tamper):
    """The record is RE-SEALED after the edit, so only the cross-check against the verified chain and the files on disk can catch it."""
    path = export_world.root / O10_DIR / "completion.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    CUSTODY_TAMPERS[tamper](document)
    _write_document(path, _reseal(h, document))
    with pytest.raises(ValueError, match="refusing to export"):
        _export(h, export_world)
    assert not export_world.destination.exists() and list(export_world.destination.parent.parent.rglob("*.zip")) == []


@pytest.mark.parametrize("fault,error,message", READ_BACK_FAULTS, ids=[case[0] for case in READ_BACK_FAULTS])
def test_a_failed_read_back_of_the_export_archive_restores_the_previous_archive(h, export_world, monkeypatch, fault, error, message):
    _export(h, export_world)
    committed = export_world.destination.read_bytes()
    _write_document(export_world.run / "emi_k64_seed1.json", h.seal_document({"schema": "stage-a2-seed-savepoint/1", "kind": "new"}))
    with monkeypatch.context() as scoped:
        _inject_post_publication_fault(h, scoped, export_world.destination, fault)
        with pytest.raises(error, match=message):
            _export(h, export_world)
    assert export_world.destination.read_bytes() == committed, "the previously published archive must be restored byte for byte"
    assert _tmp_siblings(export_world.destination.parent) == [] and list(export_world.local_root.iterdir()) == []
    assert sorted(path.name for path in export_world.destination.parent.iterdir()) == [export_world.destination.name]
    assert _export(h, export_world)["members"] > 0  # once the fault clears, the same call publishes the new archive
    assert export_world.destination.read_bytes() != committed


def test_atomic_json_indent_is_optional_and_the_default_output_is_unchanged(h, tmp_path):
    document = {"b": [1, 2], "a": {"x": 1}}
    default, explicit, compact = tmp_path / "default.json", tmp_path / "explicit.json", tmp_path / "compact.json"
    h.atomic_json(default, document)
    h.atomic_json(explicit, document, indent=2)
    h.atomic_json(compact, document, indent=None)
    assert default.read_bytes() == explicit.read_bytes() == (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    assert compact.read_text(encoding="utf-8") == json.dumps(document, sort_keys=True) + "\n" and compact.read_text().count("\n") == 1
    assert json.loads(compact.read_text(encoding="utf-8")) == document and _tmp_siblings(tmp_path) == []
    with pytest.raises(ValueError):
        h.atomic_json(compact, {"x": float("nan")}, indent=None)
    assert json.loads(compact.read_text(encoding="utf-8")) == document, "an unserialisable document never touches the committed file"


def _write_emi_export_sources(root: Path) -> dict:
    """Minimal synthetic inputs for ``build_emibetuzumab_panel_json``: 3,945 UNIQUE heavy chains that differ from the parent at exactly
    the eight edit sites, the WT/fixed-light rows of the two source tables, and a real (tiny) ``.xlsx`` package."""
    import pandas as pd

    root.mkdir(parents=True, exist_ok=True)
    alphabet, parent, fixed_vl = "ACDEFHIKLMNPQRSTVWY", "G" * 130, "DIQMTQSPSSLSASVGDRVTITC"  # no glycine: every mutant differs at every site
    heavy = []
    for index in range(3945):
        chars = list(parent)
        for place, site in enumerate(EMI_SITES_VH):
            chars[site] = alphabet[(index // len(alphabet) ** place) % len(alphabet)]
        heavy.append("".join(chars))
    ids = [f"s{index:04d}" for index in range(3945)]
    roles = ["train" if index < 3000 else "test" for index in range(3945)]
    pd.DataFrame({"sequence_id": ids, "role": roles, "vh_sequence": heavy, "split": "three_site_groups"}).to_csv(root / "split.csv", index=False)
    pd.DataFrame({"VH Sequence": heavy, "ANT Binding": [index % 2 for index in range(3945)], "OVA Binding": [index % 3 % 2 for index in range(3945)],
                  "pI_seq": [7.0 + index / 10000 for index in range(3945)]}).to_csv(root / "emi.csv", index=False)
    pd.DataFrame({"Sample": ["WT", "mutant"], "VH Sequence": [parent, heavy[0]]}).to_csv(root / "iso.csv", index=False)
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    strings = "".join(f"<si><t>{text}</t></si>" for text in ("emibetuzumab", fixed_vl, parent))
    cells = "".join(f'<c r="{column}1" t="s"><v>{index}</v></c>' for index, column in enumerate("ABC"))
    with zipfile.ZipFile(root / "binding.xlsx", "w") as package:
        package.writestr("xl/sharedStrings.xml", f'<?xml version="1.0" encoding="UTF-8"?><sst xmlns="{ns}">{strings}</sst>')
        package.writestr("xl/worksheets/sheet1.xml",
                         f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{ns}"><sheetData><row r="1">{cells}</row></sheetData></worksheet>')
    return {"split_manifest_csv": root / "split.csv", "emi_binding_csv": root / "emi.csv", "iso_binding_csv": root / "iso.csv",
            "binding_xlsx": root / "binding.xlsx"}


def test_the_runner_exports_the_emi_panel_atomically_and_a_failed_export_keeps_the_previous_panel(h, r, tmp_path, monkeypatch):
    sources = _write_emi_export_sources(tmp_path / "sources")
    output = tmp_path / "portable" / "emibetuzumab_panel.json"
    argv = ["export-emi-panel", "--split-manifest-csv", str(sources["split_manifest_csv"]), "--emi-binding-csv", str(sources["emi_binding_csv"]),
            "--iso-binding-csv", str(sources["iso_binding_csv"]), "--binding-xlsx", str(sources["binding_xlsx"]), "--output-json", str(output)]
    assert r.main(argv) == 0
    published = output.read_bytes()
    text = published.decode("utf-8")
    panel = json.loads(text)
    assert panel["schema"] == "emibetuzumab-portable-panel/1" and panel["n_total"] == len(panel["rows"]) == 3945
    assert (panel["n_train"], panel["n_test"]) == (3000, 945) and panel["edit_sites_vh"] == EMI_SITES_VH and panel["fixed_vl"]
    assert text.endswith("\n") and text.count("\n") == 1, "one compact line, as before"
    assert _tmp_siblings(output.parent) == []
    assert r.build_emibetuzumab_panel_json(**sources, output_json=output) == output and output.read_bytes() == published, "deterministic"

    def failing(source, destination):
        raise OSError(errno.EIO, "simulated replace failure")

    with monkeypatch.context() as scoped:  # the publication step fails: the earlier, valid panel must survive untouched
        scoped.setattr(h, "_REPLACE_DELAY_SECONDS", 0.0)
        scoped.setattr(h.os, "replace", failing)
        with pytest.raises(OSError, match="simulated replace failure"):
            r.build_emibetuzumab_panel_json(**sources, output_json=output)
        fresh = tmp_path / "never" / "panel.json"
        with pytest.raises(OSError, match="simulated replace failure"):
            r.build_emibetuzumab_panel_json(**sources, output_json=fresh)
    assert output.read_bytes() == published, "a failed export must leave the previous panel byte-identical"
    assert not fresh.exists(), "a first export that fails leaves no half-written panel under its final name"
    assert _tmp_siblings(tmp_path) == []


def test_hardware_metadata_records_device_name_tier_memory_and_torch_on_cpu_and_on_a_simulated_gpu(r, monkeypatch):
    import torch

    assert r.hardware_metadata("cpu") == {"device": "cpu", "gpu_name": "cpu", "gpu_tier": "cpu", "total_memory_bytes": None,
                                           "torch_version": str(torch.__version__)}
    for name, total, tier in [("NVIDIA L4", int(22.5 * GIB), "l4_24gb"), ("NVIDIA A100-SXM4-40GB", 40 * GIB, "a100_40gb"),
                              ("NVIDIA A100-SXM4-80GB", 80 * GIB, "a100_80gb"), ("Tesla T4", 15 * GIB, "t4_16gb"),
                              ("NVIDIA H100", 80 * GIB, "other")]:
        with monkeypatch.context() as scoped:
            scoped.setattr(torch.cuda, "is_available", lambda: True)
            scoped.setattr(torch.cuda, "get_device_name", lambda device=None, name=name: name)
            scoped.setattr(torch.cuda, "get_device_properties", lambda device, total=total: SimpleNamespace(total_memory=total))
            assert r.hardware_metadata("cuda") == {"device": "cuda", "gpu_name": name, "gpu_tier": tier, "total_memory_bytes": total,
                                                    "torch_version": str(torch.__version__)}, name
    with monkeypatch.context() as scoped:  # CUDA requested but absent: recorded as the CPU it really is
        scoped.setattr(torch.cuda, "is_available", lambda: False)
        assert r.hardware_metadata("cuda")["gpu_tier"] == "cpu" and r.hardware_metadata("cuda")["total_memory_bytes"] is None


def test_execution_metadata_requires_tier_memory_and_a_timezone_aware_completion_time_and_keys_the_environment_on_all_of_them(r):
    good = {**A2_L4, "started_utc": "2026-01-01T00:00:00+00:00", "completed_utc": "2026-01-01T00:05:00+00:00", "elapsed_seconds": 1.0,
            "setup_seconds": 0.0}
    r._check_execution("unit", good)
    r._check_execution("unit", {**good, "gpu_name": "cpu", "gpu_tier": "cpu", "total_memory_bytes": None})
    for key in ("gpu_tier", "total_memory_bytes", "completed_utc"):
        with pytest.raises(ValueError):
            r._check_execution("unit", {name: value for name, value in good.items() if name != key})
    for bad_memory in (-1, "24", 1.5, True):
        with pytest.raises(ValueError, match="total_memory_bytes"):
            r._check_execution("unit", {**good, "total_memory_bytes": bad_memory})
    for bad_time in ("yesterday", "2026-01-01T00:05:00"):  # unparseable, and parseable but naive (not comparable with the others)
        with pytest.raises(ValueError, match="completed_utc"):
            r._check_execution("unit", {**good, "completed_utc": bad_time})
    keyed = json.loads(r._environment_key(good))
    assert keyed == {key: A2_L4[key] for key in ("device", "gpu_name", "gpu_tier", "total_memory_bytes", "torch_version")}
    assert r._environment_key({**good, "gpu_tier": "a100_40gb"}) != r._environment_key(good)
    assert r._environment_key({**good, "total_memory_bytes": 40 * GIB}) != r._environment_key(good)


# ======================================================================================================================
# Colab streaming, auth guard, and offline YM_0693 cache-hit regressions
# ======================================================================================================================


def _extract_notebook_function(notebook, cell_id: str, func_name: str):
    """Compile and return a single top-level helper defined in ``cell_id`` inside a clean stdlib namespace."""
    source = dict(notebook.code_cells)[cell_id]
    tree = ast.parse(source, filename=f"<cell {cell_id}>")
    fn_node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == func_name
    )
    from collections import deque
    import shlex

    namespace = {"deque": deque, "os": os, "shlex": shlex, "subprocess": subprocess, "sys": sys}
    module = ast.Module(body=[fn_node], type_ignores=[])
    exec(compile(module, filename=f"<cell {cell_id}:{func_name}>", mode="exec"), namespace)
    return namespace[func_name]


def test_notebook_run_argv_streams_child_stdout_and_stderr_and_captures_error_tail(notebook, capsys):
    run_argv = _extract_notebook_function(notebook, "a2-setup-env", "run_argv")

    ok = run_argv([
        sys.executable, "-B", "-c",
        "import sys; print('out-line'); print('err-line', file=sys.stderr)",
    ])
    captured = capsys.readouterr()
    assert ok.returncode == 0
    assert "out-line" in captured.out and "err-line" in captured.out
    assert "out-line" in ok.stdout and "err-line" in ok.stdout

    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        run_argv([
            sys.executable, "-B", "-c",
            "import sys; print('before-boom'); print('GatedRepoError: 401', file=sys.stderr); raise SystemExit(1)",
        ])
    captured = capsys.readouterr()
    assert exc_info.value.returncode == 1
    assert "GatedRepoError: 401" in captured.out
    assert "GatedRepoError: 401" in (exc_info.value.output or "")

    failed_unchecked = run_argv(
        [sys.executable, "-B", "-c", "import sys; print('soft-fail', file=sys.stderr); raise SystemExit(2)"],
        check=False,
    )
    captured = capsys.readouterr()
    assert failed_unchecked.returncode == 2
    assert "soft-fail" in captured.out and "soft-fail" in failed_unchecked.stdout

    many = run_argv([sys.executable, "-B", "-c", "for i in range(250): print(f'line-{i}')"])
    capsys.readouterr()
    tail_lines = many.stdout.splitlines()
    assert len(tail_lines) == 200 and tail_lines[0] == "line-50" and tail_lines[-1] == "line-249"


def test_ensure_workflow_dependencies_surfaces_captured_pip_and_probe_failures(h):
    calls: list[list[str]] = []

    def fake_run_pip_fails(argv, **kwargs):
        calls.append(list(argv))
        assert kwargs.get("capture_output") is True and kwargs.get("text") is True and kwargs.get("check") is False
        if "-m" in argv and "pip" in argv:
            return SimpleNamespace(returncode=1, stdout="", stderr="ERROR: Could not find a version for tabulate")
        return SimpleNamespace(returncode=0, stdout='{"tabulate": "ModuleNotFoundError: No module named tabulate"}\n', stderr="")

    with pytest.raises(RuntimeError, match="Could not find a version for tabulate"):
        h.ensure_workflow_dependencies(python="fake-python", run=fake_run_pip_fails)
    assert any("pip" in cmd and "--no-deps" in cmd and "tabulate" in cmd for cmd in calls)

    def fake_run_probe_fails(argv, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="ImportError: broken binary wheel")

    with pytest.raises(RuntimeError, match="broken binary wheel"):
        h.ensure_workflow_dependencies(python="fake-python", run=fake_run_probe_fails)


def test_ym0693_staging_cache_hit_skips_hub_metadata_and_repairs_corrupt_file(h, tmp_path, monkeypatch):
    content = b"PAR1-cached-offline-ym0693" * 20
    monkeypatch.setattr(h, "YM0693_SHA256", hashlib.sha256(content).hexdigest())
    data_root = tmp_path / "data"
    destination = data_root / h.YM0693_LOCAL_NAME
    data_root.mkdir(parents=True)
    destination.write_bytes(content)

    def forbid_metadata(*args):
        raise AssertionError("verified YM_0693 cache hit must not query Hub metadata")

    def forbid_download(*args):
        raise AssertionError("verified YM_0693 cache hit must not download")

    assert h.stage_ym0693(data_root=data_root, download=forbid_download, metadata=forbid_metadata) == "cached"

    # Flip one byte: offline short-circuit must NOT trust it; metadata + download must run to repair it.
    destination.write_bytes(_flip_first_byte(content))
    meta_calls, dl_calls = [], []

    def repair_metadata(*args):
        meta_calls.append(args)
        return {"size": len(content), "commit_hash": h.YM0693_REVISION}

    def repair_download(*args):
        dl_calls.append(args)
        src = tmp_path / "hub" / "data.parquet"
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(content)
        return src

    assert h.stage_ym0693(data_root=data_root, download=repair_download, metadata=repair_metadata) == "repaired"
    assert len(meta_calls) == 1 and len(dl_calls) == 1 and destination.read_bytes() == content


def test_notebook_hf_stage_cell_enforces_child_visible_local_token_and_surfaces_userdata_errors(
    notebook, h, tmp_path, monkeypatch, capsys
):
    stage_cell = dict(notebook.code_cells)["a2-hf-stage"]
    assert "userdata.NotebookAccessError" in stage_cell
    assert "userdata.SecretNotFoundError" in stage_cell
    assert 'if "drive" in str(hf_home).lower()' in stage_cell
    assert "hf_constants.HF_TOKEN_PATH" in stage_cell
    assert "0o600" in stage_cell
    assert "hf_token = None" in stage_cell
    assert "hf_token_visible=" in stage_cell
    assert "ym0693_cached" in stage_cell
    assert stage_cell.index("hf_token_visible=") < stage_cell.index("run_argv(stage_argv)")

    run_argv_fn = _extract_notebook_function(notebook, "a2-setup-env", "run_argv")
    compiled = compile(stage_cell, filename="<cell a2-hf-stage>", mode="exec")

    def exec_stage_cell(
        *,
        hf_home_dir: Path,
        data_dir: Path,
        fake_env_token: str | None,
        stage_calls: list,
        in_colab: bool = False,
        fake_userdata=None,
    ):
        fake_hf_constants = SimpleNamespace(
            HF_HOME=str(tmp_path / "wrong_home"),
            HF_TOKEN_PATH=str(tmp_path / "wrong_home" / "token"),
            HF_STORED_TOKENS_PATH=str(tmp_path / "wrong_home" / "stored_tokens"),
        )
        fake_hf_mod = SimpleNamespace(constants=fake_hf_constants, login=lambda **kwargs: None)
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)
        if fake_userdata is not None:
            fake_colab_mod = SimpleNamespace(userdata=fake_userdata)
            monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=fake_colab_mod))
            monkeypatch.setitem(sys.modules, "google.colab", fake_colab_mod)
        monkeypatch.setenv("HF_HOME", str(hf_home_dir))
        if fake_env_token is None:
            monkeypatch.delenv("HF_TOKEN", raising=False)
        else:
            monkeypatch.setenv("HF_TOKEN", fake_env_token)

        def intercept_run_argv(argv, *, check=True):
            if len(argv) >= 4 and argv[3] == "stage":
                stage_calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr=None)
            return run_argv_fn(argv, check=check)

        ns = {
            "os": os, "sys": sys, "json": json, "Path": Path,
            "IN_COLAB": in_colab,
            "WEIGHTS_ROOT": tmp_path / "weights",
            "DATA_ROOT": data_dir,
            "PINS_PATH": PINS_PATH,
            "HELPERS_SCRIPT": str(HELPERS_PATH),
            "STAGE_PIGGEN": False,
            "helpers": h,
            "hardware_refusal": lambda backbone: None,
            "run_argv": intercept_run_argv,
        }
        exec(compiled, ns)
        return ns, fake_hf_constants

    # 1. Refuses HF_HOME on Google Drive before touching auth or staging.
    calls: list = []
    with pytest.raises(RuntimeError, match="off Google Drive"):
        exec_stage_cell(hf_home_dir=tmp_path / "MyDrive" / "hf_cache", data_dir=tmp_path / "data1",
                        fake_env_token=None, stage_calls=calls)
    assert calls == []

    # 2. Missing child-visible token + uncached YM_0693 fails loudly BEFORE invoking cmd_stage.
    calls.clear()
    with pytest.raises(RuntimeError, match="No Hugging Face token is visible to child processes"):
        exec_stage_cell(hf_home_dir=tmp_path / "empty_hf", data_dir=tmp_path / "data2",
                        fake_env_token=None, stage_calls=calls)
    assert calls == []
    assert "hf_token_visible=False" in capsys.readouterr().out

    # 3. Colab NotebookAccessError is surfaced loudly when YM_0693 is not yet cached.
    class FakeNotebookAccessError(Exception):
        pass

    class FakeSecretNotFoundError(Exception):
        pass

    denied_userdata = SimpleNamespace(
        NotebookAccessError=FakeNotebookAccessError,
        SecretNotFoundError=FakeSecretNotFoundError,
        get=lambda name: (_ for _ in ()).throw(FakeNotebookAccessError("denied")),
    )
    calls.clear()
    with pytest.raises(RuntimeError, match="Notebook access is toggled OFF"):
        exec_stage_cell(hf_home_dir=tmp_path / "denied_hf", data_dir=tmp_path / "data2b",
                        fake_env_token=None, stage_calls=calls, in_colab=True, fake_userdata=denied_userdata)
    assert calls == []

    # 4. Colab userdata token (with NO HF_TOKEN env var!) is persisted to local HF_HOME/token and seen by the real child probe.
    secret = "synthetic-unit-test-credential-value"
    ok_userdata = SimpleNamespace(
        NotebookAccessError=FakeNotebookAccessError,
        SecretNotFoundError=FakeSecretNotFoundError,
        get=lambda name: secret,
    )
    calls.clear()
    hf_dir = tmp_path / "good_hf"
    ns, consts = exec_stage_cell(hf_home_dir=hf_dir, data_dir=tmp_path / "data3",
                                 fake_env_token=None, stage_calls=calls, in_colab=True, fake_userdata=ok_userdata)
    out = capsys.readouterr().out
    assert secret not in out, "the HF token must never appear in cell output"
    assert "hf_token_visible=True" in out
    assert ns["hf_token"] is None
    assert consts.HF_TOKEN_PATH == str(hf_dir / "token")
    assert (hf_dir / "token").read_text(encoding="utf-8") == secret
    assert len(calls) == 1

    # 5. Cached, SHA-256-verified YM_0693 allows proceeding even when no token is visible to child processes.
    data4 = tmp_path / "data4"
    data4.mkdir()
    cached_bytes = b"PAR1-verified-ym0693-bytes"
    monkeypatch.setattr(h, "YM0693_SHA256", hashlib.sha256(cached_bytes).hexdigest())
    (data4 / h.YM0693_LOCAL_NAME).write_bytes(cached_bytes)
    calls.clear()
    exec_stage_cell(hf_home_dir=tmp_path / "offline_hf", data_dir=data4, fake_env_token=None, stage_calls=calls)
    out = capsys.readouterr().out
    assert "already SHA-256 verified on Drive" in out and len(calls) == 1


# End of Tests 11-16.
# ======================================================================================================================
