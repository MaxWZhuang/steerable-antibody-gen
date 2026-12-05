#!/usr/bin/env python
"""Colab Stage A2 helpers: verified persistence, GPU tiering, staging, qualification, preflight and export.

The Colab notebook (``notebooks/colab_stage_a2.ipynb``) keeps its Jupyter kernel free of CUDA, models and training. Everything that
needs torch, weights or the repository packages runs here, in a child process::

    python -B scripts/colab_stage_a2_helpers.py gpu-info --output gpu.json
    python -B scripts/colab_stage_a2_helpers.py stage --weights-root W --data-root D --pins-path P --variants dplm_150m dplm_650m
    python -B scripts/colab_stage_a2_helpers.py publish-emi-panel --source S --destination D
    python -B scripts/colab_stage_a2_helpers.py parity --weights-dir W --pins-path P --output-dir O
    python -B scripts/colab_stage_a2_helpers.py ym-null --weights-dir W --pins-path P --parquet Y --output-dir O --device cuda --score-batch-size 16
    python -B scripts/colab_stage_a2_helpers.py preflight --report R -- run --benchmark ym0693 ...
    python -B scripts/colab_stage_a2_helpers.py export --output-root O --destination Z --local-root L

Importing this module is stdlib-only: it never imports torch, never initialises CUDA and never loads a model. ``scripts/run_stage_a2.py``
imports the persistence functions from here; this module imports ``run_stage_a2`` lazily, so there is no import cycle.

Scope notes that the notebook repeats:

* ``amp_bf16`` parity qualifies the bf16-autocast FORWARD pass only. Stage A2 training keeps fp32 storage with autocast off
  (``autocast_off``), so a passing parity record does not mean bf16 training was exercised.
* No tier has an automatic fallback ladder. A batch size is chosen once from the preset table (or an explicit operator override), is
  checked by the one-step preflight BEFORE a run, and is part of the run fingerprint, so a resume cannot silently change it.
* No secret ever appears in argv, in a persisted JSON document or in an exception message raised here. Hugging Face authentication
  is whatever ``huggingface_hub`` already finds (``HF_TOKEN`` or its credential store).
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

GIB = 1024 ** 3
CANONICAL_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
DEFAULT_PINS_PATH = ROOT / "configs" / "experiments" / "dplm_pins.json"
DEFAULT_PIGGEN_MANIFEST = ROOT / "specs" / "benchmarks" / "piggen_backbone.json"

YM0693_REPO = "aalphabio/open-alphaseq"
YM0693_REVISION = "3fb6b28b3ee758a7dfeaca5f14949dc505e90fda"
YM0693_FILENAME = "data/YM_0693/data.parquet"
YM0693_SHA256 = "6b82f9bb39c835ec160ca192ef0e1ba165a0d6651c520791081e800c485c907b"
YM0693_LOCAL_NAME = "YM_0693.parquet"
YM0693_LINKER = "GGGGSGGGGSGGGGS"
YM0693_PARENT_LENGTH = 247
YM0693_HEAVY_LENGTH = 125
YM0693_LIGHT_START = 140
YM0693_HCDR3_LO, YM0693_HCDR3_HI = 96, 113
YM0693_HUMAN_COLUMN = "TIGIT_22-137_POI-AGA2"
YM0693_MOUSE_COLUMN = "TIGIT_Mouse"
PIGGEN_REPO = "ollieturnbull/p-IgGen"
EMI_PANEL_NAME = "emibetuzumab_panel.json"
O10_AUDIT_DIRNAME = "o10_audit"
COMPLETION_NAME = "completion.json"
PARITY_VARIANT = "dplm_650m"
PARITY_SUMMARY_NAME = "portable_parity_summary.json"

PARITY_SUMMARY_SCHEMA = "stage-a2-portable-parity-summary/1"
O10_COMPLETION_SCHEMA = "stage-a2-o10-completion/1"
EXPORT_MANIFEST_SCHEMA = "stage-a2-export-manifest/1"
PREFLIGHT_SCHEMA = "stage-a2-preflight-report/1"
GPU_INFO_SCHEMA = "stage-a2-gpu-info/1"
PARITY_RATIONALE = (
    "Calibrated from the pinned DPLM-150M CUDA amp_bf16 dry-run (0.0 hidden, 0.0625 logit = 1 bf16 ULP) "
    "and fixed before any DPLM-650M comparison."
)
AMP_BF16_NOTE = (
    "amp_bf16 parity qualifies the bf16-autocast forward pass only; Stage A2 training keeps fp32 storage with autocast off "
    "(autocast_off), so this record does not imply bf16 training."
)

# ------------------------------------------------------------------------------------------------
# Verified, atomic persistence (shared with scripts/run_stage_a2.py)
# ------------------------------------------------------------------------------------------------

_REPLACE_ATTEMPTS = 4
_REPLACE_DELAY_SECONDS = 0.05
_TEMP_NAME = re.compile(r"^\..+\.\d+\.[0-9a-f]{32}\.tmp$")


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, streamed in 1 MiB chunks (never ``read_bytes``)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(document: dict) -> str:
    """SHA-256 of the canonical (sorted, compact, strict) JSON text of ``document``."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seal_document(body: dict) -> dict:
    """``body`` plus its own ``sha256`` (the canonical digest of everything else)."""
    return {**body, "sha256": canonical_sha256(body)}


def has_valid_seal(document: Any) -> bool:
    if not isinstance(document, dict) or "sha256" not in document:
        return False
    body = {key: value for key, value in document.items() if key != "sha256"}
    try:
        return document["sha256"] == canonical_sha256(body)
    except (TypeError, ValueError):
        return False


def _temp_sibling(destination: Path) -> Path:
    return destination.with_name(f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _replace_with_retry(source: Path, destination: Path) -> None:
    """``os.replace`` with a few bounded retries: a Drive FUSE mount can fail a rename transiently."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, destination)
            return
        except OSError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_DELAY_SECONDS * (attempt + 1))


def atomic_json(path: Path, document: dict, *, indent: int | None = 2) -> None:
    """Write strict, canonical JSON through a unique sibling temp file, ``fsync`` and ``os.replace``.

    ``indent`` is the ``json.dumps`` indent (2 by default; ``None`` writes one compact line, which suits a large machine-read panel).
    Serialisation happens first, so an unserialisable document raises before any file exists. On failure only this call's own temp
    file is removed: a previously committed ``path`` is untouched.
    """
    path = Path(path)
    payload = (json.dumps(document, indent=indent, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _temp_sibling(path)
    try:
        with temp.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_copy_verified(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str,
    expected_bytes: int,
    chunk_bytes: int = 8 << 20,
) -> Path:
    """Stream ``source`` to a unique sibling temp file, verify, then publish ``destination`` atomically.

    The source is read in ``chunk_bytes`` pieces (never ``read_bytes``) while the digest and byte count accumulate. The byte count
    and SHA-256 are checked BEFORE ``flush`` + ``fsync`` and any rename, so a truncated or corrupted source never touches a previous
    ``destination``.

    Publication keeps the previous ``destination`` recoverable until the NEW one has been read back: an existing file is first moved
    aside to a unique sibling, the temp file is renamed into place, and the result is verified (size, then SHA-256). Only then is the
    old file deleted. If any step after the move-aside fails (the rename, the ``stat``, the read, a size or digest mismatch) the
    previous file is moved back byte for byte, or, when there was none, the unverified file is removed, and the original error is
    re-raised. The one case that cannot be undone is a rollback rename that itself fails; that raises ``RuntimeError`` and leaves the
    previous version on disk under its sibling name rather than deleting the only good copy.
    """
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = _temp_sibling(destination)
    backup: Path | None = None
    try:
        digest = hashlib.sha256()
        copied = 0
        with source.open("rb") as reader, temp.open("wb") as writer:
            while True:
                chunk = reader.read(chunk_bytes)
                if not chunk:
                    break
                digest.update(chunk)
                writer.write(chunk)
                copied += len(chunk)
            if copied != expected_bytes:
                raise ValueError(f"{source.name}: copied {copied} bytes, expected {expected_bytes}")
            if digest.hexdigest() != expected_sha256:
                raise ValueError(f"{source.name}: SHA-256 {digest.hexdigest()} does not match the expected {expected_sha256}")
            writer.flush()
            os.fsync(writer.fileno())
        if destination.exists():
            aside = _temp_sibling(destination)
            _replace_with_retry(destination, aside)  # a failure here leaves the previous destination exactly where it was
            backup = aside
        published = False
        try:
            _replace_with_retry(temp, destination)
            published = True
            if destination.stat().st_size != expected_bytes or sha256_file(destination) != expected_sha256:
                raise RuntimeError(f"{destination.name} failed read-back verification after publication and was rolled back")
        except BaseException:
            try:
                if backup is not None:
                    _replace_with_retry(backup, destination)
                elif published:
                    destination.unlink(missing_ok=True)
            except OSError as rollback_error:
                kept = f"; the previous version is kept as {backup.name}" if backup is not None else ""
                raise RuntimeError(f"{destination.name} could not be rolled back after a failed publication{kept}") from rollback_error
            raise
        if backup is not None:
            backup.unlink(missing_ok=True)  # the new file is read back and verified: the old one is no longer needed
    finally:
        temp.unlink(missing_ok=True)
    return destination


def purge_abandoned_temps(directory: Path, *, min_age_seconds: float = 3600.0) -> list[str]:
    """Remove helper-pattern ``.tmp`` siblings older than ``min_age_seconds`` (left by a killed copy). Returns the names removed."""
    removed = []
    directory = Path(directory)
    if not directory.is_dir():
        return removed
    now = time.time()
    for entry in directory.iterdir():
        if entry.is_file() and _TEMP_NAME.match(entry.name) and now - entry.stat().st_mtime >= min_age_seconds:
            entry.unlink(missing_ok=True)
            removed.append(entry.name)
    return removed


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def release_cuda_memory() -> None:
    """``gc.collect()`` then ``torch.cuda.empty_cache()`` if torch is already loaded and CUDA is present. Never imports torch."""
    import gc

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite JSON constant {name} is not allowed")


def _reject_duplicate_keys(pairs: list) -> dict:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("JSON object repeats a key")
    return dict(pairs)


def strict_json_loads(text: str) -> Any:
    """``json.loads`` that refuses NaN/Infinity and repeated keys."""
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys)


# ------------------------------------------------------------------------------------------------
# GPU tiering and the preset table
# ------------------------------------------------------------------------------------------------

#: Ordered from most conservative to most capable; an override may only move LEFT (never promote a partition).
GPU_TIERS = ("cpu", "other", "t4_16gb", "l4_24gb", "a100_40gb", "a100_80gb")
DIAGNOSTIC_TIERS = ("cpu", "other")
_L4_TOKEN = re.compile(r"(?<![a-z0-9])l4(?![a-z0-9])")
_T4_TOKEN = re.compile(r"(?<![a-z0-9])t4(?![a-z0-9])")


def classify_gpu_tier(cuda_available: bool, name: str | None, total_bytes: int | None) -> str:
    """Tier from the device NAME and its usable CAPACITY. A smaller partition is never promoted to the larger named tier."""
    if not cuda_available:
        return "cpu"
    lowered = (name or "").lower()
    total_gib = (total_bytes or 0) / GIB
    if "a100" in lowered:
        if total_gib >= 70.0:
            return "a100_80gb"
        if total_gib >= 35.0:
            return "a100_40gb"
        return "other"
    if _L4_TOKEN.search(lowered):
        return "l4_24gb" if total_gib >= 20.0 else "other"
    if _T4_TOKEN.search(lowered):
        return "t4_16gb" if total_gib >= 14.0 else "other"
    return "other"


def apply_tier_override(detected: str, override: str) -> str:
    """``auto`` keeps the detected tier; an explicit tier may only be equally or MORE conservative than the detected one."""
    if override == "auto":
        return detected
    if override not in GPU_TIERS or detected not in GPU_TIERS:
        raise ValueError(f"tier must be one of {GPU_TIERS} (or 'auto'), got detected={detected!r} override={override!r}")
    if GPU_TIERS.index(override) > GPU_TIERS.index(detected):
        raise ValueError(f"cannot promote the detected tier {detected!r} to {override!r}; only a more conservative tier is allowed")
    return override


def collect_gpu_info() -> dict:
    """Probe the live device. Runs inside a child process: the notebook kernel never calls a CUDA API."""
    import torch

    available = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "schema": GPU_INFO_SCHEMA,
        "cuda_available": available,
        "torch_version": str(torch.__version__),
        "cuda_version": None if torch.version.cuda is None else str(torch.version.cuda),
        "name": None,
        "total_bytes": None,
        "free_bytes": None,
        "capability": None,
        "bf16_supported": False,
    }
    if available:
        properties = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        try:
            bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:  # older torch: the plain call is the only one
            bf16 = bool(torch.cuda.is_bf16_supported())
        info.update(
            name=torch.cuda.get_device_name(0),
            total_bytes=int(properties.total_memory),
            free_bytes=int(free),
            mem_get_info_total_bytes=int(total),
            capability=list(torch.cuda.get_device_capability(0)),
            bf16_supported=bf16,
        )
    info["tier"] = classify_gpu_tier(available, info["name"], info["total_bytes"])
    return info


#: ``(forward_batch_size, eval_batch_size, score_batch_size)`` per tier and backbone. ``fkl_samples`` is 8 everywhere.
_PRESET_TABLE: dict[str, dict[str, tuple[int, int, int]]] = {
    "a100_80gb": {"dplm_150m": (32, 64, 64), "dplm_650m": (32, 64, 64)},
    "a100_40gb": {"dplm_150m": (32, 64, 64), "dplm_650m": (16, 32, 32)},
    "l4_24gb": {"dplm_150m": (16, 32, 32), "dplm_650m": (4, 16, 16)},
    "t4_16gb": {"dplm_150m": (4, 8, 8), "dplm_650m": (2, 4, 4)},
    "cpu": {"dplm_150m": (1, 1, 1), "dplm_650m": (1, 1, 1)},
    "other": {"dplm_150m": (1, 1, 1), "dplm_650m": (1, 1, 1)},
}
PRESET_BACKBONES = ("dplm_150m", "dplm_650m")
FKL_SAMPLES = 8


def resolve_preset(
    tier: str,
    backbone: str,
    *,
    allow_t4_650m: bool = False,
    forward_batch_override: int | None = None,
) -> dict:
    """Memory chunk sizes for ``(tier, backbone)``. Only these change between tiers; the scientific recipe never does.

    There is no fallback ladder: an operator may pass ``forward_batch_override`` (say 8 on an L4 for 650M) before a NEW run, and
    the one-step preflight then judges it. T4 + 650M is refused unless ``allow_t4_650m`` is set explicitly.
    """
    if tier not in _PRESET_TABLE:
        raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(_PRESET_TABLE)}")
    if backbone not in PRESET_BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; expected one of {PRESET_BACKBONES}")
    if tier == "t4_16gb" and backbone == "dplm_650m" and not allow_t4_650m:
        raise ValueError("DPLM-650M on a 16 GB T4 is gated; set ALLOW_T4_650M=True to opt in explicitly (150M stays available)")
    forward, evaluate, score = _PRESET_TABLE[tier][backbone]
    if forward_batch_override is not None:
        if type(forward_batch_override) is not int or forward_batch_override < 1:
            raise ValueError(f"forward_batch_override is a positive integer, got {forward_batch_override!r}")
        forward = forward_batch_override
    diagnostic = tier in DIAGNOSTIC_TIERS
    return {
        "tier": tier,
        "backbone": backbone,
        "forward_batch_size": forward,
        "eval_batch_size": evaluate,
        "score_batch_size": score,
        "fkl_samples": FKL_SAMPLES,
        "diagnostic_only": diagnostic,
        "automatic_matrix": not diagnostic,
    }


#: The scientific recipe is IDENTICAL on every supported tier. These are the only knobs a recipe has.
COMMON_RECIPE: dict[str, Any] = {
    "methods": ["zeroshot", "sir", "dpo", "dpo_fkl", "dpo_fkl_sir", "rwr_fkl", "dpo_fkl_shuffled"],
    "seeds": [0, 1, 2],
    "temperatures": [0.5, 1.0],
    "dplm_lora_rank": 16,
    "train_batch_size": 32,
    "dpo_beta": 0.1,
    "rwr_temperature": 0.5,
    "fkl_weight": 0.5,
    "fkl_samples": FKL_SAMPLES,
    "max_pairs": 256,
    "n_proposals": 128,
    "n_select": 32,
    "n_open_samples": 64,
    "sir_reward_beta": 0.5,
    "max_grad_norm": 1.0,
}
SCIENTIFIC_RECIPES: dict[tuple[str, str], dict[str, Any]] = {
    ("ym0693", "dplm_150m"): {"budgets": [64, 128, 256], "train_steps": 40, "lr": 2e-4, "dplm_sample_steps": 6},
    ("ym0693", "dplm_650m"): {"budgets": [64, 256], "train_steps": 30, "lr": 1e-4, "dplm_sample_steps": 6},
    ("emibetuzumab", "dplm_150m"): {"budgets": [64, 256], "train_steps": 40, "lr": 2e-4, "dplm_sample_steps": 4},
    ("emibetuzumab", "dplm_650m"): {"budgets": [64, 256], "train_steps": 30, "lr": 1e-4, "dplm_sample_steps": 4},
}


def scientific_recipe(benchmark: str, backbone: str) -> dict:
    if (benchmark, backbone) not in SCIENTIFIC_RECIPES:
        raise ValueError(f"no Stage A2 recipe for benchmark={benchmark!r} backbone={backbone!r}")
    return copy.deepcopy({**COMMON_RECIPE, **SCIENTIFIC_RECIPES[(benchmark, backbone)]})


def build_run_argv(
    *,
    benchmark: str,
    backbone: str,
    preset: Mapping[str, Any],
    weights_dir: Path | str,
    output_dir: Path | str,
    data_path: Path | str,
    pins_path: Path | str | None = None,
    device: str = "cuda",
    resume: bool = True,
) -> list[str]:
    """The ``run`` argv for ``scripts/run_stage_a2.py`` (no interpreter, no script): ``["run", "--benchmark", ...]``.

    Tokens are discrete list items, so the caller never goes through a shell. ``preset`` supplies the memory chunk sizes; the rest is
    the fixed scientific recipe.
    """
    recipe = scientific_recipe(benchmark, backbone)
    data_flag = "--emi-panel-json" if benchmark == "emibetuzumab" else "--ym0693-parquet"
    argv = [
        "run", "--benchmark", benchmark, "--backbone", backbone,
        "--weights-dir", str(weights_dir), data_flag, str(data_path), "--output-dir", str(output_dir), "--device", device,
        "--methods", *recipe["methods"],
        "--budgets", *[str(k) for k in recipe["budgets"]],
        "--seeds", *[str(s) for s in recipe["seeds"]],
        "--temperatures", *[repr(float(t)) for t in recipe["temperatures"]],
        "--dplm-lora-rank", str(recipe["dplm_lora_rank"]),
        "--dplm-sample-steps", str(recipe["dplm_sample_steps"]),
        "--train-steps", str(recipe["train_steps"]),
        "--lr", repr(float(recipe["lr"])),
        "--dpo-beta", repr(float(recipe["dpo_beta"])),
        "--rwr-temperature", repr(float(recipe["rwr_temperature"])),
        "--fkl-weight", repr(float(recipe["fkl_weight"])),
        "--fkl-samples", str(preset["fkl_samples"]),
        "--max-pairs", str(recipe["max_pairs"]),
        "--train-batch-size", str(recipe["train_batch_size"]),
        "--forward-batch-size", str(preset["forward_batch_size"]),
        "--eval-batch-size", str(preset["eval_batch_size"]),
        "--max-grad-norm", repr(float(recipe["max_grad_norm"])),
        "--n-proposals", str(recipe["n_proposals"]),
        "--n-select", str(recipe["n_select"]),
        "--sir-reward-beta", repr(float(recipe["sir_reward_beta"])),
        "--n-open-samples", str(recipe["n_open_samples"]),
    ]
    if pins_path is not None:
        argv += ["--pins-path", str(pins_path)]
    if resume:
        argv.append("--resume")
    return argv


def _runner():
    """``scripts/run_stage_a2.py`` imported lazily (it imports torch); this module stays import-light."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import run_stage_a2

    return run_stage_a2


# ------------------------------------------------------------------------------------------------
# One-step VRAM preflight
# ------------------------------------------------------------------------------------------------

#: The reserved-memory ceiling as a fraction of the device total.
PEAK_RESERVED_FRACTION = 0.80
#: Hard caps on peak RESERVED memory that apply on top of the fraction (L4 24 GB and T4 16 GB parts).
TIER_PEAK_CAP_BYTES = {"l4_24gb": int(18.5 * GIB), "t4_16gb": int(12.0 * GIB)}
#: A device where more than this fraction of the total memory is already in use BEFORE the model loads is shared with another
#: process; the measurement would not describe a clean run.
BUSY_FRACTION = 0.25

TRAINED_GROUPS = ("dpo", "dpo_fkl", "rwr_fkl", "dpo_fkl_shuffled")


def is_cuda_oom(error: BaseException) -> bool:
    import torch

    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


class NullTelemetry:
    """CPU runs have no CUDA counters; the memory checks are skipped and the report says so."""

    def initial_memory(self):
        return None

    def reset_peak(self) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def peaks(self):
        return None


class CudaTelemetry:
    """The real CUDA counters, synchronised around every measurement."""

    def __init__(self, device: str):
        import torch

        self._torch = torch
        self._device = torch.device(device)

    def initial_memory(self) -> tuple[int, int]:
        free, total = self._torch.cuda.mem_get_info(self._device)
        return int(free), int(total)

    def reset_peak(self) -> None:
        self._torch.cuda.reset_peak_memory_stats(self._device)

    def synchronize(self) -> None:
        self._torch.cuda.synchronize(self._device)

    def peaks(self) -> tuple[int, int]:
        return (
            int(self._torch.cuda.max_memory_allocated(self._device)),
            int(self._torch.cuda.max_memory_reserved(self._device)),
        )


def make_telemetry(device: str):
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        return CudaTelemetry(device)
    return NullTelemetry()


def evaluate_headroom(measurements: Mapping[str, Any], tier: str) -> list[str]:
    """Reasons a measured run does not fit (empty when it does). Pure arithmetic on the recorded numbers."""
    reasons: list[str] = []
    total, free = measurements.get("total_bytes"), measurements.get("initial_free_bytes")
    reserved = measurements.get("peak_reserved_bytes")
    if total is None:
        return reasons  # no CUDA counters: nothing to judge
    if free is not None and total - free > BUSY_FRACTION * total:
        reasons.append(
            f"the GPU was already {(total - free) / GIB:.1f} GiB in use of {total / GIB:.1f} GiB before loading "
            f"(limit {BUSY_FRACTION:.0%}); another process holds it"
        )
    if reserved is not None:
        if reserved > PEAK_RESERVED_FRACTION * total:
            reasons.append(
                f"peak reserved {reserved / GIB:.2f} GiB exceeds {PEAK_RESERVED_FRACTION:.0%} of {total / GIB:.2f} GiB"
            )
        cap = TIER_PEAK_CAP_BYTES.get(tier)
        if cap is not None and reserved > cap:
            reasons.append(f"peak reserved {reserved / GIB:.2f} GiB exceeds the {tier} cap of {cap / GIB:.1f} GiB")
    return reasons


def _format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def estimate_eta(
    *,
    benchmark: str,
    train_steps: int,
    pending_trained_groups: int,
    pending_sir_groups: int,
    measurements: Mapping[str, Any],
) -> dict:
    """An APPROXIMATE training-time ETA from the measured step. Load and evaluation overhead are reported separately.

    ``step_seconds`` is one real ``dpo_fkl`` optimiser step (it includes the first-step CUDA warm-up and the fresh-draw forward KL),
    so it is an upper-leaning per-step figure for ``dpo`` and a fair one for ``dpo_fkl``/``rwr_fkl``. YM_0693 trains two requests per
    trained group; Emibetuzumab trains one.
    """
    requests = 2 if benchmark == "ym0693" else 1
    request_trainings = pending_trained_groups * requests
    training = float(measurements["step_seconds"]) * train_steps * request_trainings
    evaluation = float(measurements["eval_seconds"]) * (request_trainings + pending_sir_groups * requests)
    load = float(measurements["load_seconds"])
    total = training + evaluation + load
    return {
        "approximate": True,
        "basis": "one measured dpo_fkl optimiser step x remaining training steps, plus one measured evaluation block per remaining "
                 "trained request and SIR request; not a guarantee",
        "remaining_trained_group_requests": request_trainings,
        "remaining_training_steps": train_steps * request_trainings,
        "training_seconds": round(training, 1),
        "evaluation_overhead_seconds": round(evaluation, 1),
        "load_seconds": round(load, 1),
        "total_seconds": round(total, 1),
        "training_human": _format_duration(training),
        "total_human": _format_duration(total),
    }


def _preflight_inputs(runner, args, data: Mapping[str, Any]):
    """Representative real-shape inputs: the benchmark template, a training draw with preference pairs, and an evaluation set."""
    k = max(args.budgets)
    seed = min(args.seeds)
    if args.benchmark == "emibetuzumab":
        pool = data["train_seqs"]
        k = min(k, len(pool))
        rng = runner.np.random.default_rng(10000 + 97 * seed + k)
        idx = rng.choice(len(pool), size=k, replace=False)
        train_seqs = [pool[int(i)] for i in idx]
        train_y = data["train_ant"][idx].copy()
        pairs = runner.sample_balanced_binary_pairs(train_y, max_pairs=args.max_pairs, seed=seed + 11)
        eval_pool = data["test_seqs"]
    else:
        pool = data["seqs"]
        rng = runner.np.random.default_rng(20000 + 131 * seed)
        perm = rng.permutation(len(pool))
        train_idx = perm[:256][:k]
        train_seqs = [pool[int(i)] for i in train_idx]
        utilities = runner.np.arange(len(train_seqs), dtype=runner.np.float64)
        pairs = runner.sample_continuous_utility_pairs(utilities, max_pairs=args.max_pairs, seed=seed + 17)
        eval_pool = pool
    eval_seqs = list(eval_pool[: max(1, min(len(eval_pool), args.eval_batch_size))])
    return train_seqs, pairs, eval_seqs


def run_preflight_core(
    args,
    *,
    data: Mapping[str, Any],
    policy,
    ref_policy,
    hardware: Mapping[str, Any],
    load_seconds: float,
    initial_memory: tuple[int, int] | None,
    telemetry,
    pending: Mapping[str, Any],
) -> dict:
    """One real ``dpo_fkl`` step plus a representative evaluation block, measured. Never writes into ``--output-dir``.

    The step goes through ``train_steered_policy(train_steps=1)`` with the benchmark's real template and sequence lengths and the
    intended ``forward_batch_size`` / ``fkl_samples`` / LoRA rank / sample steps. Evaluation scores, extracts edit-site features
    and samples proposals at the resolved ``eval_batch_size``. A CUDA out-of-memory is a structured failure, not a crash.
    """
    runner = _runner()
    runner.normalize_args(args)
    template = data["template"]
    sample_steps = args.dplm_sample_steps if isinstance(policy, runner.DPLMPolicy) else None
    train_seqs, pairs, eval_seqs = _preflight_inputs(runner, args, data)
    batch_size = max(1, min(args.train_batch_size, len(pairs)))
    measurements: dict[str, Any] = {
        "load_seconds": round(float(load_seconds), 3),
        "step_seconds": None,
        "eval_seconds": None,
        "initial_free_bytes": None if initial_memory is None else initial_memory[0],
        "total_bytes": None if initial_memory is None else initial_memory[1],
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
    }
    report: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "benchmark": args.benchmark,
        "backbone": args.backbone,
        "tier": hardware.get("tier"),
        "gpu_name": hardware.get("name"),
        "forward_batch_size": args.forward_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "fkl_samples": args.fkl_samples,
        "dplm_lora_rank": args.dplm_lora_rank if args.backbone != "piggen" else None,
        "dplm_sample_steps": sample_steps,
        "train_batch_size": batch_size,
        "preflight_train_rows": len(train_seqs),
        "preflight_pairs": len(pairs),
        "created_utc": utc_now(),
    }
    telemetry.reset_peak()
    try:
        telemetry.synchronize()
        started = time.perf_counter()
        runner.train_steered_policy(
            policy, ref_policy, template, train_seqs,
            method="dpo_fkl", mode=args.objective_mode, pairs=pairs, rewards=None,
            piggen_top_k=args.piggen_top_k if isinstance(policy, runner.PIgGenPolicy) else None,
            train_steps=1, lr=args.lr, beta=args.dpo_beta, temperature=args.rwr_temperature,
            fkl_weight=args.fkl_weight, fkl_samples=args.fkl_samples, reference_steps=sample_steps,
            batch_size=batch_size, forward_batch_size=args.forward_batch_size, max_grad_norm=args.max_grad_norm, seed=3000,
        )
        telemetry.synchronize()
        measurements["step_seconds"] = round(time.perf_counter() - started, 3)

        started = time.perf_counter()
        runner.score_panel_detached(policy, eval_seqs, mode=args.objective_mode, batch_size=args.eval_batch_size)
        runner.extract_edit_site_features(ref_policy, eval_seqs, batch_size=args.eval_batch_size)
        policy.sample(
            template, n_samples=max(1, min(args.n_open_samples, args.eval_batch_size)), temperature=1.0, top_p=1.0,
            seed=4000, steps=sample_steps, batch_size=args.eval_batch_size,
        )
        telemetry.synchronize()
        measurements["eval_seconds"] = round(time.perf_counter() - started, 3)
    except RuntimeError as error:
        if not is_cuda_oom(error):
            raise
        peaks = telemetry.peaks()
        if peaks is not None:
            measurements["peak_allocated_bytes"], measurements["peak_reserved_bytes"] = peaks
        release_cuda_memory()
        return {**report, "status": "failed", "reason": "cuda_out_of_memory",
                "reasons": [f"CUDA out of memory at forward_batch_size={args.forward_batch_size}, "
                            f"eval_batch_size={args.eval_batch_size}; no automatic fallback is applied"],
                "measurements": measurements}

    peaks = telemetry.peaks()
    if peaks is not None:
        measurements["peak_allocated_bytes"], measurements["peak_reserved_bytes"] = peaks
    reasons = evaluate_headroom(measurements, str(hardware.get("tier")))
    pending_trained = sum(len([g for g in groups if g in TRAINED_GROUPS]) for groups in pending["units"].values())
    pending_sir = sum(1 for groups in pending["units"].values() if "sir" in groups)
    eta = estimate_eta(
        benchmark=args.benchmark, train_steps=args.train_steps, pending_trained_groups=pending_trained,
        pending_sir_groups=pending_sir, measurements=measurements,
    )
    return {
        **report,
        "status": "failed" if reasons else "passed",
        "reason": "headroom" if reasons else None,
        "reasons": reasons,
        "memory_checks": "skipped_no_cuda" if peaks is None else "applied",
        "limits": {
            "peak_reserved_fraction": PEAK_RESERVED_FRACTION,
            "tier_peak_cap_bytes": TIER_PEAK_CAP_BYTES.get(str(hardware.get("tier"))),
            "busy_fraction": BUSY_FRACTION,
        },
        "measurements": measurements,
        "pending": {"units": len(pending["units"]), "zeroshot": bool(pending["zeroshot"])},
        "eta": eta,
    }


def _print_preflight(report: Mapping[str, Any]) -> None:
    print(f"preflight {report['status']}: {report['benchmark']} {report['backbone']} on {report.get('tier')}")
    for reason in report.get("reasons") or []:
        print(f"  - {reason}")
    measured = report.get("measurements") or {}
    if measured.get("peak_reserved_bytes") is not None:
        print(f"  peak reserved {measured['peak_reserved_bytes'] / GIB:.2f} GiB of {(measured['total_bytes'] or 0) / GIB:.2f} GiB; "
              f"step {measured['step_seconds']}s, eval {measured['eval_seconds']}s, load {measured['load_seconds']}s")
    eta = report.get("eta")
    if eta:
        print(f"  APPROXIMATE training-time ETA {eta['training_human']} (total with load/eval overhead {eta['total_human']}); "
              f"{eta['remaining_training_steps']} training steps remain")


def preflight_failure_gate(hardware: Mapping[str, Any], backbone: str, *, allow_t4_650m: bool, allow_diagnostic: bool) -> str | None:
    """A reason the preflight/run must not start on this hardware, or ``None``."""
    tier = hardware["tier"]
    if tier == "t4_16gb" and backbone == "dplm_650m" and not allow_t4_650m:
        return "DPLM-650M on a 16 GB T4 is gated; opt in explicitly with --allow-t4-650m"
    if tier in DIAGNOSTIC_TIERS and not allow_diagnostic:
        return f"tier {tier!r} is diagnostic only; there is no automatic full matrix (use --allow-diagnostic for a diagnostic report)"
    return None


def cmd_preflight(args: argparse.Namespace) -> int:
    runner = _runner()
    runner_args = runner.build_parser().parse_args(args.runner_args)
    if runner_args.command != "run":
        raise SystemExit("preflight takes the runner's 'run' arguments after '--'")
    report_path = Path(args.report)
    plan = runner.prepare_run(runner_args)  # read-only: validates, loads the panel, inspects the directory
    pending = runner.pending_work(plan)
    base = {"schema": PREFLIGHT_SCHEMA, "benchmark": runner_args.benchmark, "backbone": runner_args.backbone, "created_utc": utc_now()}
    if not pending["units"] and not pending["zeroshot"]:
        report = {**base, "status": "skipped_complete", "reason": "every requested unit is already complete"}
        atomic_json(report_path, report)
        print("preflight skipped: every requested unit is already complete")
        return 0
    hardware = collect_gpu_info()
    refusal = preflight_failure_gate(hardware, runner_args.backbone, allow_t4_650m=args.allow_t4_650m,
                                     allow_diagnostic=args.allow_diagnostic)
    if refusal is not None:
        atomic_json(report_path, {**base, "tier": hardware["tier"], "status": "failed", "reason": "hardware_gate", "reasons": [refusal]})
        print(f"preflight failed: {refusal}")
        return 2
    telemetry = make_telemetry(runner_args.device)
    initial_memory = telemetry.initial_memory()
    policy = ref_policy = reset_state = None
    try:
        started = time.perf_counter()
        try:
            policy, ref_policy, reset_state = runner.load_trainable_policy(
                runner_args.backbone, Path(runner_args.weights_dir), device=runner_args.device, lora_rank=runner_args.dplm_lora_rank,
                score_batch_size=runner_args.eval_batch_size, pins_path=Path(runner_args.pins_path),
            )
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            report = {**base, "tier": hardware["tier"], "status": "failed", "reason": "cuda_out_of_memory",
                      "reasons": ["CUDA out of memory while loading the model"]}
            atomic_json(report_path, report)
            _print_preflight({**report, "measurements": {}})
            return 2
        telemetry.synchronize()
        report = run_preflight_core(
            runner_args, data=plan.data, policy=policy, ref_policy=ref_policy, hardware=hardware,
            load_seconds=time.perf_counter() - started, initial_memory=initial_memory, telemetry=telemetry, pending=pending,
        )
    finally:
        policy = ref_policy = reset_state = None
        release_cuda_memory()
    atomic_json(report_path, report)
    _print_preflight(report)
    return 0 if report["status"] == "passed" else 2


# ------------------------------------------------------------------------------------------------
# Verified staging of weights and data
# ------------------------------------------------------------------------------------------------

Fetcher = Callable[[], Path]


def hf_download(repo_id: str, filename: str, revision: str, repo_type: str) -> Path:
    """Download one pinned file into the local Hugging Face cache and return its path. Credentials come from ``huggingface_hub``."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, repo_type=repo_type))


def hf_file_metadata(repo_id: str, filename: str, revision: str, repo_type: str) -> dict:
    """``{"size": bytes, "commit_hash": ...}`` of one file at an exact revision, from the Hub metadata."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    metadata = get_hf_file_metadata(hf_hub_url(repo_id=repo_id, filename=filename, revision=revision, repo_type=repo_type))
    return {"size": int(metadata.size), "commit_hash": metadata.commit_hash}


def is_verified_file(path: Path, *, expected_bytes: int, expected_sha256: str) -> bool:
    path = Path(path)
    return path.is_file() and path.stat().st_size == expected_bytes and sha256_file(path) == expected_sha256


def ensure_verified_file(destination: Path, *, expected_bytes: int, expected_sha256: str, fetch: Fetcher) -> str:
    """``cached`` / ``downloaded`` / ``repaired``. A corrupt existing file is replaced only after a verified copy is staged beside it."""
    destination = Path(destination)
    existed = destination.exists()
    if is_verified_file(destination, expected_bytes=expected_bytes, expected_sha256=expected_sha256):
        return "cached"
    source = fetch()
    atomic_copy_verified(source, destination, expected_sha256=expected_sha256, expected_bytes=expected_bytes)
    return "repaired" if existed else "downloaded"


def load_dplm_pins(pins_path: Path) -> dict:
    document = json.loads(Path(pins_path).read_text(encoding="utf-8"))
    if document.get("schema") != "her2-routes-dplm-pins/1" or not isinstance(document.get("variants"), dict):
        raise ValueError(f"{pins_path} is not a her2-routes-dplm-pins/1 document")
    return document


def stage_dplm_variant(variant: str, *, weights_root: Path, pins: Mapping[str, Any], download: Callable[..., Path] = hf_download) -> dict:
    """Stage the three pinned files of one DPLM variant into ``weights_root/<variant>`` (and nothing else: no competing weights)."""
    entry = pins["variants"][variant]
    directory = Path(weights_root) / variant
    directory.mkdir(parents=True, exist_ok=True)
    purge_abandoned_temps(directory)
    status = {}
    for name, block in entry["files"].items():
        status[name] = ensure_verified_file(
            directory / name, expected_bytes=int(block["bytes"]), expected_sha256=block["sha256"],
            fetch=lambda name=name: download(entry["repo"], name, entry["revision"], "model"),
        )
    return status


def stage_ym0693(
    *,
    data_root: Path,
    download: Callable[..., Path] = hf_download,
    metadata: Callable[..., dict] = hf_file_metadata,
) -> str:
    """Stage ``YM_0693.parquet`` at the pinned revision.

    A locally present file whose streamed SHA-256 already equals ``YM0693_SHA256`` returns ``cached`` without querying the Hub,
    so resume sessions work offline while preserving exact byte custody. Otherwise the byte size comes from the Hub metadata and
    the digest is the pinned one.
    """
    destination = Path(data_root) / YM0693_LOCAL_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    purge_abandoned_temps(destination.parent)
    if destination.is_file() and sha256_file(destination) == YM0693_SHA256:
        return "cached"
    meta = metadata(YM0693_REPO, YM0693_FILENAME, YM0693_REVISION, "dataset")
    if meta.get("commit_hash") not in (None, YM0693_REVISION):
        raise ValueError(f"the Hub metadata is for commit {meta.get('commit_hash')}, not the pinned {YM0693_REVISION}")
    return ensure_verified_file(
        destination, expected_bytes=int(meta["size"]), expected_sha256=YM0693_SHA256,
        fetch=lambda: download(YM0693_REPO, YM0693_FILENAME, YM0693_REVISION, "dataset"),
    )


def stage_piggen(*, weights_root: Path, manifest_path: Path, download: Callable[..., Path] = hf_download) -> dict:
    """Stage all pinned p-IgGen files (sizes and digests from the benchmark manifest; the ``piggen/`` prefix is stripped for the Hub)."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    revision = manifest["release_version"]
    directory = Path(weights_root) / "piggen"
    directory.mkdir(parents=True, exist_ok=True)
    purge_abandoned_temps(directory)
    status = {}
    for entry in manifest["files"]:
        relative = entry["relative_path"]
        name = relative.removeprefix("piggen/")
        status[name] = ensure_verified_file(
            directory / name, expected_bytes=int(entry["size_bytes"]), expected_sha256=entry["sha256"],
            fetch=lambda name=name: download(PIGGEN_REPO, name, revision, "model"),
        )
    return status


def cmd_stage(args: argparse.Namespace) -> int:
    pins = load_dplm_pins(Path(args.pins_path))
    summary: dict[str, Any] = {"variants": {}}
    for variant in args.variants:
        summary["variants"][variant] = stage_dplm_variant(variant, weights_root=Path(args.weights_root), pins=pins)
    if not args.skip_ym0693:
        summary["ym0693"] = stage_ym0693(data_root=Path(args.data_root))
    if args.stage_piggen:
        summary["piggen"] = stage_piggen(weights_root=Path(args.weights_root), manifest_path=Path(args.piggen_manifest))
    panel = Path(args.data_root) / EMI_PANEL_NAME
    summary["emibetuzumab_panel"] = "present" if panel.is_file() else "missing"
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


# ------------------------------------------------------------------------------------------------
# Emibetuzumab panel validation
# ------------------------------------------------------------------------------------------------

EMI_SCHEMA = "emibetuzumab-portable-panel/1"
EMI_SPLIT = "three_site_groups"
EMI_EDIT_SITES = [32, 49, 54, 55, 56, 98, 100, 103]
EMI_N_TOTAL, EMI_N_TRAIN, EMI_N_TEST = 3945, 3302, 643
EMI_ROW_KEYS = ("sequence_id", "role", "vh_sequence", "ant_binding", "ova_binding", "pI_seq")


def _canonical_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and set(value) <= CANONICAL_RESIDUES


def validate_emibetuzumab_panel_data(document: Any) -> dict:
    """Validate a parsed portable Emibetuzumab panel; raises ``ValueError`` naming the first defect. Returns a small summary."""
    if not isinstance(document, dict):
        raise ValueError("the panel is not a JSON object")
    if document.get("schema") != EMI_SCHEMA:
        raise ValueError(f"schema must be {EMI_SCHEMA!r}, got {document.get('schema')!r}")
    if document.get("split") != EMI_SPLIT:
        raise ValueError(f"split must be {EMI_SPLIT!r}, got {document.get('split')!r}")
    parent, light = document.get("parent_vh"), document.get("fixed_vl")
    if not _canonical_text(parent):
        raise ValueError("parent_vh must be a nonempty canonical amino-acid string")
    if not _canonical_text(light):
        raise ValueError("fixed_vl must be a nonempty canonical amino-acid string")
    sites = document.get("edit_sites_vh")
    if not (isinstance(sites, list) and all(type(s) is int for s in sites) and sites == EMI_EDIT_SITES):
        raise ValueError(f"edit_sites_vh must be exactly {EMI_EDIT_SITES}")
    if not all(0 <= s < len(parent) for s in sites):
        raise ValueError("an edit site lies outside parent_vh")
    rows = document.get("rows")
    if not isinstance(rows, list) or len(rows) != EMI_N_TOTAL:
        raise ValueError(f"rows must be a list of {EMI_N_TOTAL}, got {len(rows) if isinstance(rows, list) else type(rows).__name__}")
    for key, expected in (("n_total", EMI_N_TOTAL), ("n_train", EMI_N_TRAIN), ("n_test", EMI_N_TEST)):
        if type(document.get(key)) is not int or document[key] != expected:
            raise ValueError(f"{key} must be the integer {expected}, got {document.get(key)!r}")
    allowed_sites = set(sites)
    roles = {"train": 0, "test": 0}
    seen_ids: set[str] = set()
    seen_sequences: set[str] = set()
    for position, row in enumerate(rows):
        label = f"rows[{position}]"
        if not isinstance(row, dict) or set(row) != set(EMI_ROW_KEYS):
            raise ValueError(f"{label} must be an object with exactly {list(EMI_ROW_KEYS)}")
        role = row["role"]
        if role not in roles:
            raise ValueError(f"{label} has role {role!r}; only 'train' and 'test' are valid")
        roles[role] += 1
        identifier = row["sequence_id"]
        if not (isinstance(identifier, str) and identifier) or identifier in seen_ids:
            raise ValueError(f"{label} has an empty or duplicate sequence_id {identifier!r}")
        seen_ids.add(identifier)
        sequence = row["vh_sequence"]
        if not _canonical_text(sequence):
            raise ValueError(f"{label} vh_sequence has non-canonical residues")
        if len(sequence) != len(parent):
            raise ValueError(f"{label} vh_sequence has length {len(sequence)}, parent_vh has {len(parent)}")
        if sequence in seen_sequences:
            raise ValueError(f"{label} repeats a vh_sequence")
        seen_sequences.add(sequence)
        changed = {i for i, (a, b) in enumerate(zip(parent, sequence)) if a != b}
        if not changed <= allowed_sites:
            raise ValueError(f"{label} differs from parent_vh outside the edit sites at {sorted(changed - allowed_sites)}")
        for key in ("ant_binding", "ova_binding"):
            if type(row[key]) is not int or row[key] not in (0, 1):
                raise ValueError(f"{label} {key} must be the integer 0 or 1, got {row[key]!r}")
        if type(row["pI_seq"]) not in (int, float) or not math.isfinite(row["pI_seq"]):
            raise ValueError(f"{label} pI_seq must be a finite number, got {row['pI_seq']!r}")
    if roles["train"] != EMI_N_TRAIN or roles["test"] != EMI_N_TEST:
        raise ValueError(f"role counts are {roles}, expected train={EMI_N_TRAIN} test={EMI_N_TEST}")
    return {"rows": len(rows), "n_train": roles["train"], "n_test": roles["test"], "parent_length": len(parent)}


def publish_emibetuzumab_panel(source: Path, destination: Path) -> str:
    """Validate ``source`` and publish it atomically at ``destination``. Returns the content SHA-256.

    Nothing is published when validation fails. A DIFFERENT existing panel is never silently replaced: the panel digest is part of
    every run fingerprint, so replacing it would orphan committed work.
    """
    source, destination = Path(source), Path(destination)
    data = source.read_bytes()  # the panel is ~1 MB
    try:
        document = strict_json_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"{source.name} is not strict JSON: {error}") from None
    validate_emibetuzumab_panel_data(document)
    digest = hashlib.sha256(data).hexdigest()
    if destination.exists():
        if destination.resolve() == source.resolve() or sha256_file(destination) == digest:
            return digest
        raise FileExistsError(f"{destination.name} already exists with different content; remove it deliberately to replace the panel")
    atomic_copy_verified(source, destination, expected_sha256=digest, expected_bytes=len(data))
    return digest


def cmd_publish_emi_panel(args: argparse.Namespace) -> int:
    digest = publish_emibetuzumab_panel(Path(args.source), Path(args.destination))
    print(json.dumps({"emibetuzumab_panel_sha256": digest, "destination": Path(args.destination).name}, sort_keys=True))
    return 0


# ------------------------------------------------------------------------------------------------
# Workflow dependencies (never touches torch/CUDA)
# ------------------------------------------------------------------------------------------------

WORKFLOW_PACKAGES = (
    ("torch", "torch"), ("numpy", "numpy"), ("pandas", "pandas"), ("pyarrow", "pyarrow"), ("scipy", "scipy"),
    ("sklearn", "scikit-learn"), ("transformers", "transformers"), ("safetensors", "safetensors"),
    ("huggingface_hub", "huggingface_hub"), ("yaml", "PyYAML"), ("tabulate", "tabulate"), ("tqdm", "tqdm"),
)
_IMPORT_PROBE = (
    "import importlib, json, sys\n"
    "failures = {}\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "    except Exception as error:\n"
    "        failures[name] = type(error).__name__ + ': ' + str(error)[:300]\n"
    "try:\n"
    "    from transformers import EsmForMaskedLM\n"
    "except Exception as error:\n"
    "    failures['transformers.EsmForMaskedLM'] = type(error).__name__ + ': ' + str(error)[:300]\n"
    "print(json.dumps(failures))\n"
)


def _tail_output(completed: Any, *, max_lines: int = 40) -> str:
    """Combine captured stdout/stderr into a short tail suitable for surfacing in a Colab RuntimeError."""
    parts = [text.strip() for text in (getattr(completed, "stdout", None), getattr(completed, "stderr", None)) if text and text.strip()]
    if not parts:
        return "(no child output captured)"
    lines = "\n".join(parts).splitlines()
    return "\n".join(lines[-max_lines:])


def probe_workflow_imports(python: str | None = None, run: Callable[..., Any] = subprocess.run) -> dict:
    """Import the 12 workflow packages (and ``EsmForMaskedLM``) in a child process; ``{name: failure}`` for each that fails."""
    modules = [module for module, _ in WORKFLOW_PACKAGES]
    completed = run(
        [python or sys.executable, "-B", "-c", _IMPORT_PROBE, *modules],
        capture_output=True, text=True, errors="replace", check=False,
    )
    if getattr(completed, "returncode", 0) != 0:
        raise RuntimeError(
            f"workflow import probe exited {completed.returncode}:\n{_tail_output(completed)}"
        )
    stdout = (getattr(completed, "stdout", "") or "").strip()
    if not stdout:
        raise RuntimeError(f"workflow import probe produced no JSON output:\n{_tail_output(completed)}")
    return json.loads(stdout.splitlines()[-1])


def ensure_workflow_dependencies(python: str | None = None, run: Callable[..., Any] = subprocess.run) -> dict:
    """Install ONLY missing packages with ``--no-deps`` (so torch, CUDA and binary wheels are never replaced), then re-check."""
    interpreter = python or sys.executable
    failures = probe_workflow_imports(interpreter, run)
    package_of = dict(WORKFLOW_PACKAGES)
    missing = [module for module in package_of if module in failures and failures[module].startswith("ModuleNotFoundError")]
    if "torch" in missing:
        raise RuntimeError("torch is missing: the Colab runtime must provide torch/CUDA; this notebook never installs or replaces them")
    if missing:
        install_cmd = [interpreter, "-m", "pip", "install", "-q", "--no-deps", *[package_of[m] for m in missing]]
        installed = run(install_cmd, capture_output=True, text=True, errors="replace", check=False)
        if getattr(installed, "returncode", 0) != 0:
            raise RuntimeError(
                f"installing missing workflow packages {missing} with --no-deps exited {installed.returncode}:\n"
                f"{_tail_output(installed)}"
            )
        failures = probe_workflow_imports(interpreter, run)
    if failures:
        detail = "; ".join(f"{name}: {message}" for name, message in sorted(failures.items()))
        raise RuntimeError(
            f"workflow imports still fail ({detail}). An installed version is incompatible with this runtime's torch/transformers; "
            "restart the runtime and reinstall the failing package at a compatible version before continuing"
        )
    return failures


# ------------------------------------------------------------------------------------------------
# DPLM-650M amp_bf16 parity qualification
# ------------------------------------------------------------------------------------------------


#: The prespecification keys a committed (or about to be reused) qualification must equal. ``seed`` is one of them: it fixes the
#: comparison inputs, so a report prespecified with another seed is a different experiment.
_PARITY_SCOPE_KEYS = ("native", "reference", "backend", "dtype", "device", "token_layout", "tolerance", "seed")
PARITY_SEED = 0


def expected_parity_scope(
    entry: Mapping[str, Any], reference: Mapping[str, str], *, seed: int = PARITY_SEED, pins_sha256: str | None = None
) -> dict:
    """The prespecification a pinned-650M ``amp_bf16`` qualification must carry: identities come from the pins and the live reference.

    ``seed`` is part of the scope (default 0). ``pins_sha256``, when supplied, rides along for the caller's own use (it is checked
    against the portable summary, not the prespecification, which does not record the pins document).
    """
    scope: dict[str, Any] = {
        "native": {
            "checkpoint_revision": entry["revision"],
            "tokenizer_revision": f"vocab-33@{entry['files']['vocab.txt']['sha256']}",
            "implementation": "DPLMEncoder",
        },
        "reference": {k: reference[k] for k in ("name", "implementation", "revision")},
        "backend": "torch-cuda",
        "dtype": "amp_bf16",
        "device": "cuda",
        "token_layout": "single_eos",
        "tolerance": {"hidden": 1e-2, "logits": 2e-1},
        "seed": int(seed),
    }
    if pins_sha256 is not None:
        scope["pins_sha256"] = pins_sha256
    return scope


def build_parity_prespec_argv(output: Path, expected: Mapping[str, Any], *, python: str | None = None, script: Path | None = None) -> list[str]:
    ref, native = expected["reference"], expected["native"]
    return [
        python or sys.executable, "-B", str(script or SCRIPTS_DIR / "dplm_parity.py"), "prespecify",
        "--output", str(output),
        "--checkpoint-revision", native["checkpoint_revision"],
        "--tokenizer-revision", native["tokenizer_revision"],
        "--implementation", native["implementation"],
        "--reference-name", ref["name"],
        "--reference-implementation", ref["implementation"],
        "--reference-revision", ref["revision"],
        "--backend", expected["backend"], "--dtype", expected["dtype"], "--device", expected["device"],
        "--token-layout", expected["token_layout"],
        "--tol-hidden", repr(float(expected["tolerance"]["hidden"])), "--tol-logits", repr(float(expected["tolerance"]["logits"])),
        "--seed", str(expected["seed"]),
        "--rationale", PARITY_RATIONALE,
    ]


def build_parity_run_argv(
    prespec: Path, report: Path, *, weights_dir: Path, pins_path: Path, variant: str = PARITY_VARIANT,
    python: str | None = None, script: Path | None = None,
) -> list[str]:
    return [
        python or sys.executable, "-B", str(script or SCRIPTS_DIR / "dplm_parity.py"), "run",
        "--prespec", str(prespec), "--weights-dir", str(weights_dir), "--variant", variant,
        "--output", str(report), "--pins", str(pins_path),
    ]


def validate_parity_report(report_path: Path, prespec_path: Path, *, expected: Mapping[str, Any]) -> dict:
    """Strictly validate a committed parity report against its prespecification and the expected identity/scope.

    Raises ``ValueError`` on any defect. Metrics are read defensively: a shape-mismatch case legitimately carries no ``metrics``, and
    that is neither a crash nor a pass. Returns the facts a portable summary needs, including the prespecified ``seed`` and what the
    report recorded about the machine and code that produced it (``device_name``, ``cuda_version``, ``harness``) so a caller can
    refuse to reuse it on different hardware or code.
    """
    from smallAntibodyGen.evaluation import portfolio
    from smallAntibodyGen.policies import parity

    spec = parity.load_prespecification(prespec_path)  # self-digest + body rules
    for key in _PARITY_SCOPE_KEYS:
        if spec[key] != expected[key]:
            raise ValueError(f"the prespecification's {key} {spec[key]!r} is not the expected {expected[key]!r}")
    try:
        report = portfolio.strict_json_loads(Path(report_path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"the parity report is not strict JSON ({error})") from None
    if not isinstance(report, dict) or report.get("schema") != parity.REPORT_SCHEMA:
        raise ValueError("not a dplm-parity-report/1 document")
    if not has_valid_seal(report):
        raise ValueError("the parity report does not match its own sha256: it was edited or truncated")
    if report["prespecification_sha256"] != spec["sha256"]:
        raise ValueError("the report is bound to a different prespecification")
    for key in ("native", "reference", "token_layout", "tolerance"):
        if report[key] != spec[key]:
            raise ValueError(f"the report's {key} differs from its prespecification")
    environment = report["environment"]
    for key in ("device", "dtype", "backend"):
        if environment.get(key) != spec[key]:
            raise ValueError(f"the report's environment {key} {environment.get(key)!r} differs from the prespecification {spec[key]!r}")
    status, cases = report["status"], report["cases"]
    if status not in ("passed", "failed", "incomplete"):
        raise ValueError(f"unknown parity status {status!r}")
    if status != "incomplete" and not (isinstance(cases, list) and cases):
        raise ValueError("a parity report that claims a verdict has no cases")
    regular = [c for c in cases if not c["adversarial"]]
    failed = [c for c in cases if c["status"] == "failed"]
    if status == "passed" and (failed or not regular or any(c["status"] != "passed" for c in regular)):
        raise ValueError("the report says passed, but its regular cases do not all pass or a case failed")
    if status == "failed" and not failed:
        raise ValueError("the report says failed, but no case failed")
    summary = report.get("summary", {})
    if status != "incomplete":
        recount = {s: sum(1 for c in cases if c["status"] == s) for s in ("passed", "failed", "documented_exception")}
        if summary != recount:
            raise ValueError(f"the report's summary {summary!r} does not match its cases {recount!r}")
    hidden_diffs, logit_diffs = [], []
    for case in cases:
        metrics = case.get("metrics") or {}
        for bucket, key in ((hidden_diffs, "hidden"), (logit_diffs, "logits")):
            value = (metrics.get(key) or {}).get("max_abs_difference")
            if value is not None:
                bucket.append(float(value))
    native_execution = report.get("native_execution")
    numerics = native_execution.get("numerics") if isinstance(native_execution, dict) else None
    numerics = numerics if isinstance(numerics, dict) else {}
    harness = report.get("harness")
    return {
        "seed": spec["seed"],
        "harness": harness if isinstance(harness, dict) else None,
        "device_name": numerics.get("device_name"),
        "cuda_version": numerics.get("cuda_version"),
        "status": status,
        "summary": summary,
        "case_count": len(cases),
        "max_abs_hidden_diff": max(hidden_diffs) if hidden_diffs else None,
        "max_abs_logits_diff": max(logit_diffs) if logit_diffs else None,
        "report_sha256": report["sha256"],
        "prespecification_sha256": spec["sha256"],
        "native": spec["native"],
        "reference": spec["reference"],
        "token_layout": spec["token_layout"],
        "tolerance": spec["tolerance"],
        "environment": {k: environment.get(k) for k in ("device", "dtype", "backend", "torch", "transformers", "python")},
    }


def portable_parity_summary(
    facts: Mapping[str, Any], *, report_file_sha256: str | None, pins_sha256: str | None = None, hardware: Mapping[str, Any] | None = None
) -> dict:
    """The exportable derivative of a raw parity report: identities, digests, status and metrics, and NO invocation or local path.

    Besides the verdict it records the scope a later reuse must still match: the prespecified ``seed``, the harness ``code_revision``
    and the ``hardware`` (device name, CUDA version, tier) the report was produced on, and the ``pins_sha256`` it was qualified against.
    """
    body = {
        "schema": PARITY_SUMMARY_SCHEMA,
        "variant": PARITY_VARIANT,
        "status": facts["status"],
        "summary": facts["summary"],
        "case_count": facts["case_count"],
        "max_abs_hidden_diff": facts["max_abs_hidden_diff"],
        "max_abs_logits_diff": facts["max_abs_logits_diff"],
        "source_report_sha256": facts["report_sha256"],
        "source_report_file_sha256": report_file_sha256,
        "prespecification_sha256": facts["prespecification_sha256"],
        "native": facts["native"],
        "reference": facts["reference"],
        "token_layout": facts["token_layout"],
        "tolerance": facts["tolerance"],
        "environment": facts["environment"],
        "seed": facts.get("seed"),
        "code_revision": facts.get("harness"),
        "hardware": {
            "device_name": facts.get("device_name"),
            "cuda_version": facts.get("cuda_version"),
            "tier": (hardware or {}).get("tier"),
        },
        "pins_sha256": pins_sha256,
        "note": AMP_BF16_NOTE + " The raw report.json (with its invocation) stays unmodified beside this derivative.",
    }
    return seal_document(body)


def skipped_parity_summary(hardware: Mapping[str, Any]) -> dict:
    body = {
        "schema": PARITY_SUMMARY_SCHEMA,
        "variant": PARITY_VARIANT,
        "status": "skipped_unsupported_gpu",
        "reason": "amp_bf16 parity needs a CUDA device with native bf16; none was found, so no parity is claimed",
        "gpu": {"name": hardware.get("name"), "tier": hardware.get("tier"), "bf16_supported": bool(hardware.get("bf16_supported"))},
        "note": AMP_BF16_NOTE,
    }
    return seal_document(body)


def _load_hardware(gpu_info_path: Path | None) -> dict:
    if gpu_info_path is not None:
        return json.loads(Path(gpu_info_path).read_text(encoding="utf-8"))
    return collect_gpu_info()


def _live_torch_version() -> str:
    import torch  # only reached in a child process: importing this module never imports torch

    return str(torch.__version__)


def _live_code_revision() -> dict:
    from smallAntibodyGen.code_revision import code_revision

    return code_revision()


def _require_current_qualification(
    facts: Mapping[str, Any], *, hardware: Mapping[str, Any], torch_version: str | None, code_revision: Mapping[str, Any]
) -> None:
    """Refuse to reuse a committed report that was produced on other hardware, other torch/CUDA or other code than the current ones.

    A record qualifies ONE machine and ONE code revision: an A100 report must not stand in for an L4 session, nor survive a torch or
    harness change. Every refusal names what differs and tells the operator to qualify again in a fresh output directory.
    """
    again = "; qualify again in a fresh output directory"
    recorded_device, current_device = facts.get("device_name"), hardware.get("name")
    if recorded_device != current_device:
        raise ValueError(f"the committed parity report was produced on {recorded_device!r}, not on the current device {current_device!r}{again}")
    recorded_torch = (facts.get("environment") or {}).get("torch")
    if recorded_torch != torch_version:
        raise ValueError(f"the committed parity report was produced with torch {recorded_torch!r}, not the current {torch_version!r}{again}")
    current_cuda = hardware.get("cuda_version")
    if current_cuda is not None and facts.get("cuda_version") != current_cuda:
        raise ValueError(f"the committed parity report was produced with CUDA {facts.get('cuda_version')!r}, not the current {current_cuda!r}{again}")
    recorded_commit = (facts.get("harness") or {}).get("git_commit")
    if recorded_commit != code_revision.get("git_commit"):
        raise ValueError(
            f"the committed parity report was produced at code revision {recorded_commit!r}, not the current "
            f"{code_revision.get('git_commit')!r}{again}"
        )


def _verify_existing_parity_summary(
    summary_path: Path, facts: Mapping[str, Any], *, report_file_sha256: str, pins_sha256: str
) -> dict | None:
    """The portable summary already beside a reused report: its document when it is valid and bound to THIS report and THESE pins.

    ``None`` means "write a fresh one": the file is absent, or it is the ``skipped_unsupported_gpu`` record an earlier session on a
    GPU without native bf16 left behind (the verified report supersedes it). A summary that is not strict, sealed JSON, or that is
    bound to another report or other pins, raises: it is never silently replaced.
    """
    if not summary_path.exists():
        return None
    document = strict_json_loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != PARITY_SUMMARY_SCHEMA or not has_valid_seal(document):
        raise ValueError(
            f"{summary_path.name} is not a sealed {PARITY_SUMMARY_SCHEMA} record (corrupt or edited); remove it deliberately "
            "or qualify again in a fresh output directory"
        )
    if document.get("status") == "skipped_unsupported_gpu":
        return None
    bindings = {
        "status": "passed",
        "source_report_sha256": facts["report_sha256"],
        "source_report_file_sha256": report_file_sha256,
        "prespecification_sha256": facts["prespecification_sha256"],
    }
    for key, value in bindings.items():
        if document.get(key) != value:
            raise ValueError(f"{summary_path.name} disagrees with the committed parity report on {key!r}; it was edited or belongs to another record")
    if document.get("pins_sha256") is not None and document["pins_sha256"] != pins_sha256:
        raise ValueError(f"{summary_path.name} was qualified against other DPLM pins than the current ones; qualify again in a fresh output directory")
    return document


def run_parity_qualification(
    *,
    weights_dir: Path,
    pins_path: Path,
    output_dir: Path,
    local_scratch_dir: Path | None = None,
    gpu_info_path: Path | None = None,
    run_command: Callable[..., Any] = subprocess.run,
    reference: Mapping[str, str] | None = None,
    current_code_revision: Mapping[str, Any] | None = None,
    current_torch_version: str | None = None,
) -> dict:
    """Run (or verify) the pinned DPLM-650M CUDA ``amp_bf16`` parity record under ``output_dir``.

    * No native-bf16 CUDA device -> ``skipped_unsupported_gpu``, never ``passed``.
    * A committed ``report.json`` is validated strictly against the CURRENT pins, reference identity and scope (including the
      prespecified seed). A valid ``passed`` record is a cache hit ONLY when it was also produced on the current device, torch,
      CUDA and code revision, and a portable summary already beside it matches its digests and the current pins; anything else
      raises (it is never silently reused or regenerated).
    * A ``prespec.json`` without a report is validated (seed included) and REUSED: its declaration timestamp is never regenerated.
    * A new report is computed in local scratch, validated, then published ``prespec -> report -> portable summary``; the raw
      ``report.json`` is immutable and never resealed.

    ``current_code_revision`` and ``current_torch_version`` default to the live repository revision and, in order, the probed
    ``torch_version`` or the imported torch; callers (and tests) may pass them explicitly.
    """
    output_dir = Path(output_dir)
    hardware = _load_hardware(gpu_info_path)
    if not (hardware.get("cuda_available") and hardware.get("bf16_supported")):
        summary = skipped_parity_summary(hardware)
        atomic_json(output_dir / PARITY_SUMMARY_NAME, summary)
        return summary
    from smallAntibodyGen.experiments import her2_routes_dplm_pins as pins_lib

    pins = load_dplm_pins(Path(pins_path))
    pins_sha256 = pins_lib.pins_digest(pins)
    if reference is None:
        from smallAntibodyGen.policies import dplm_hf_reference

        reference = dplm_hf_reference.reference_identity()
    expected = expected_parity_scope(pins["variants"][PARITY_VARIANT], reference, seed=PARITY_SEED, pins_sha256=pins_sha256)
    prespec_path, report_path = output_dir / "prespec.json", output_dir / "report.json"
    if report_path.exists():
        facts = validate_parity_report(report_path, prespec_path, expected=expected)
        if facts["status"] != "passed":
            raise ValueError(
                f"the committed parity report has status {facts['status']!r}; a failed or incomplete record is a finding, "
                "not a cache miss. Keep it and use a fresh output directory to qualify again"
            )
        torch_version = current_torch_version or hardware.get("torch_version") or _live_torch_version()
        code_rev = dict(current_code_revision) if current_code_revision is not None else _live_code_revision()
        _require_current_qualification(facts, hardware=hardware, torch_version=torch_version, code_revision=code_rev)
        report_digest = sha256_file(report_path)
        summary_path = output_dir / PARITY_SUMMARY_NAME
        summary = _verify_existing_parity_summary(summary_path, facts, report_file_sha256=report_digest, pins_sha256=pins_sha256)
        if summary is None:
            summary = portable_parity_summary(facts, report_file_sha256=report_digest, pins_sha256=pins_sha256, hardware=hardware)
            atomic_json(summary_path, summary)
        return {**summary, "outcome": "already_passed"}

    output_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="parity_", dir=None if local_scratch_dir is None else _ensure_dir(local_scratch_dir)))
    try:
        local_prespec, local_report = scratch / "prespec.json", scratch / "report.json"
        reuse_prespec = prespec_path.exists()
        if reuse_prespec:
            from smallAntibodyGen.policies import parity

            existing = parity.load_prespecification(prespec_path)
            for key in _PARITY_SCOPE_KEYS:
                if existing[key] != expected[key]:
                    raise ValueError(f"the existing prespecification's {key} is not the expected {expected[key]!r}; use a fresh directory")
            shutil.copyfile(prespec_path, local_prespec)
        else:
            run_command(build_parity_prespec_argv(local_prespec, expected), check=True)
        completed = run_command(
            build_parity_run_argv(local_prespec, local_report, weights_dir=Path(weights_dir), pins_path=Path(pins_path)), check=False
        )
        if not local_report.exists():
            raise RuntimeError(f"the parity runner exited {completed.returncode} without writing a report")
        facts = validate_parity_report(local_report, local_prespec, expected=expected)
        if not reuse_prespec:
            atomic_copy_verified(local_prespec, prespec_path, expected_sha256=sha256_file(local_prespec),
                                 expected_bytes=local_prespec.stat().st_size)
        report_digest = sha256_file(local_report)
        atomic_copy_verified(local_report, report_path, expected_sha256=report_digest, expected_bytes=local_report.stat().st_size)
        summary = portable_parity_summary(facts, report_file_sha256=report_digest, pins_sha256=pins_sha256, hardware=hardware)
        atomic_json(output_dir / PARITY_SUMMARY_NAME, summary)
        return {**summary, "outcome": "computed"}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _ensure_dir(path: Path) -> Path:
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def cmd_parity(args: argparse.Namespace) -> int:
    summary = run_parity_qualification(
        weights_dir=Path(args.weights_dir), pins_path=Path(args.pins_path), output_dir=Path(args.output_dir),
        local_scratch_dir=None if args.local_scratch_dir is None else Path(args.local_scratch_dir),
        gpu_info_path=None if args.gpu_info is None else Path(args.gpu_info),
    )
    print(json.dumps({k: summary.get(k) for k in ("status", "outcome", "summary", "max_abs_hidden_diff", "max_abs_logits_diff",
                                                     "source_report_sha256", "reason")}, indent=2, sort_keys=True))
    print(AMP_BF16_NOTE)
    return 2 if summary["status"] in ("failed", "incomplete") else 0


# ------------------------------------------------------------------------------------------------
# O10: DPLM-650M two-target YM_0693 request-blind null control
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedO10:
    frame: Any
    targets: list
    aliases: dict
    common: dict
    selector: Callable
    assay_loader: Callable
    protocol: Any
    evaluation_spec: dict
    cohort_ids: int
    unique_sequences: int


def prepare_ym0693_o10_cohort(df, *, panel_sha256: str, expected_cohort_ids: int | None = 935, slot_budget: int = 100) -> PreparedO10:
    """The O10 cohort, frame, targets, aliases, selector, assay loader and protocol from a YM_0693-format table.

    ``expected_cohort_ids`` (935 for the real release) is asserted when not ``None``; the WT/linker/window/dedup/alias/assay rules are
    the same on every table, real or synthetic. Duplicate scFv sequences collapse to the lexicographically first ``mata_description``
    and every other id of that sequence becomes an alias of it.
    """
    from smallAntibodyGen.eval_harness.base_audit import EligibleFrame
    from smallAntibodyGen.eval_harness.unconditioned_audit import (
        AuditTarget, UnconditionedAuditMode, build_unconditioned_protocol,
    )
    from smallAntibodyGen.policies import AntibodySequence

    wild_type = df[df["mata_description"].astype(str).str.startswith("wt_")]["mata_sequence"].dropna().unique()
    if len(wild_type) != 1:
        raise ValueError(f"expected exactly 1 WT scFv in the table, found {len(wild_type)}")
    parent = str(wild_type[0])
    if len(parent) != YM0693_PARENT_LENGTH:
        raise ValueError(f"the WT scFv has length {len(parent)}, expected {YM0693_PARENT_LENGTH}")
    if parent[YM0693_HEAVY_LENGTH:YM0693_LIGHT_START] != YM0693_LINKER:
        raise ValueError(f"the WT scFv has no {YM0693_LINKER} linker at [{YM0693_HEAVY_LENGTH}:{YM0693_LIGHT_START}]")
    sites = tuple(("H", i) for i in range(YM0693_HCDR3_LO, YM0693_HCDR3_HI + 1))

    binders = df.dropna(subset=["mata_sequence"])[["mata_description", "mata_sequence"]].drop_duplicates("mata_description")
    same_length = binders[binders["mata_sequence"].str.len() == len(parent)]
    in_window = same_length["mata_sequence"].map(
        lambda s: all(a == b or YM0693_HCDR3_LO <= i <= YM0693_HCDR3_HI for i, (a, b) in enumerate(zip(s, parent)))
    )
    cohort = same_length[in_window & (same_length["mata_sequence"] != parent)]
    if expected_cohort_ids is not None and len(cohort) != expected_cohort_ids:
        raise ValueError(f"expected {expected_cohort_ids} cohort ids, found {len(cohort)}")

    def usable_affinity(column: str) -> dict:
        subset = df[df["matalpha_description"].eq(column)]
        ok = subset["above_background"].eq(True) & subset["sufficient_replicate_observations"].eq(True) & subset["alphaseq_affinity"].notna()
        return subset.loc[ok].groupby("mata_description")["alphaseq_affinity"].mean().to_dict()

    affinity = {YM0693_HUMAN_COLUMN: usable_affinity(YM0693_HUMAN_COLUMN), YM0693_MOUSE_COLUMN: usable_affinity(YM0693_MOUSE_COLUMN)}
    ids: list[str] = []
    sequences: dict[str, Any] = {}
    aliases: dict[str, str] = {}
    tables: dict[str, dict] = {YM0693_HUMAN_COLUMN: {}, YM0693_MOUSE_COLUMN: {}}
    for sequence_text, group in cohort.groupby("mata_sequence", sort=True):
        members = sorted(group["mata_description"].astype(str).tolist())
        canonical = members[0]
        ids.append(canonical)
        sequences[canonical] = AntibodySequence(
            heavy=sequence_text[:YM0693_HEAVY_LENGTH], light=sequence_text[YM0693_LIGHT_START:], edit_sites=sites
        )
        for alternate in members[1:]:
            aliases[alternate] = canonical
        for member in members:
            for column, table in tables.items():
                value = affinity[column].get(member)
                table[member] = (bool(value <= 1.0), None) if value is not None else (None, None)
    if slot_budget > len(ids):
        raise ValueError(f"slot_budget {slot_budget} exceeds the {len(ids)} unique candidates; the selector books distinct ranks")

    frame = EligibleFrame(ids=tuple(sorted(ids)), sequences=sequences)
    targets = [AuditTarget("human_tigit", YM0693_HUMAN_COLUMN), AuditTarget("mouse_tigit", YM0693_MOUSE_COLUMN)]

    def top_k_selector(scores, draws):
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [None if draw is None else ranked[slot][0] for slot, draw in enumerate(draws)]

    def assay_loader(column: str):
        return column, tables[column], {"units": {"requested": None, "downstream": None}}

    evaluation_spec = {
        "panel_sha256": panel_sha256,
        "cohort_rules": {
            "parent_length": YM0693_PARENT_LENGTH,
            "linker": YM0693_LINKER,
            "hcdr3_window": [YM0693_HCDR3_LO, YM0693_HCDR3_HI],
            "dedup": "lexicographic_first_id",
        },
        "threshold": "log10 Kd (nM) <= 1.0",
        "panel_role": "dev_control",
        "downstream_status": "not_established",
        "downstream_endpoint": None,
    }
    common = dict(
        mode=UnconditionedAuditMode.REQUEST_BLIND_NULL_CONTROL,
        scorer_call_budget=len(frame.ids),
        slot_budget=slot_budget,
        draws=[0.0] * slot_budget,
        selector_spec={"name": "top_k_deterministic", "version": "1.0", "params": {"tie_break": "ascending_candidate_id"}},
        aggregation="all_pass",
        aliases=aliases,
        evaluation_spec=evaluation_spec,
    )
    protocol = build_unconditioned_protocol(frame, targets, **common)
    return PreparedO10(
        frame=frame, targets=targets, aliases=aliases, common=common, selector=top_k_selector, assay_loader=assay_loader,
        protocol=protocol, evaluation_spec=evaluation_spec, cohort_ids=len(cohort), unique_sequences=len(ids),
    )


def expected_dplm_base_identity(pins: Mapping[str, Any], variant: str) -> dict:
    """The ``base_identity`` a pinned fp32 DPLM policy records, computed from the pins without loading any model."""
    from smallAntibodyGen.experiments import her2_routes_dplm_pins as pins_lib

    entry = pins["variants"][variant]
    files = entry["files"]
    return {
        "variant": variant, "pretrained": True, "repo": entry["repo"], "revision": entry["revision"],
        "weights_sha256": files["pytorch_model.bin"].get("sha256"),
        "config_sha256": files["config.json"].get("sha256"),
        "config_git_blob_sha1": files["config.json"].get("git_blob_sha1"),
        "vocab_git_blob_sha1": files["vocab.txt"].get("git_blob_sha1"),
        "vocab_sha256": files["vocab.txt"].get("sha256"),
        "pins_sha256": pins_lib.pins_digest(pins),
        "storage_dtype": "torch.float32", "compute_dtype": "torch.float32",
    }


def _require_zero_contrasts(summary: Mapping[str, Any]) -> dict:
    from smallAntibodyGen.eval_harness.unconditioned_audit import HIT_KEYS

    contrasts = summary["diagonal_minus_off_diagonal"]
    if not isinstance(contrasts, dict) or set(contrasts) != set(HIT_KEYS) or any(contrasts[k] != 0 for k in HIT_KEYS):
        raise ValueError(f"the request-blind null contrasts are {contrasts!r}; every one must be exactly 0")
    return {k: contrasts[k] for k in HIT_KEYS}


def _directory_artifacts(directory: Path) -> dict:
    return {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(Path(directory).iterdir()) if path.is_file()
    }


def _verify_existing_o10(prepared: PreparedO10, audit_dir: Path, completion_path: Path, base_identity: Mapping[str, Any]) -> dict:
    """Verify a committed O10 chain and its custody record against THIS run's protocol, pins and code. Raises on any difference."""
    from smallAntibodyGen.code_revision import code_revision
    from smallAntibodyGen.eval_harness.unconditioned_audit import verify_unconditioned_audit

    verified = verify_unconditioned_audit(audit_dir, expected_protocol_sha256=prepared.protocol.sha256)
    contrasts = _require_zero_contrasts(verified)
    manifest = strict_json_loads((audit_dir / "freeze_manifest.json").read_text(encoding="utf-8"))
    recorded = manifest["policy"]["effective_config"]["base_identity"]
    if recorded != dict(base_identity):
        raise ValueError("the committed O10 audit was scored by a different policy/pin identity than this run expects")
    if not completion_path.exists():
        raise ValueError(f"{audit_dir.name} exists but {completion_path.name} does not: the earlier run did not finish; use a fresh directory")
    completion = strict_json_loads(completion_path.read_text(encoding="utf-8"))
    if not has_valid_seal(completion) or completion.get("schema") != O10_COMPLETION_SCHEMA:
        raise ValueError(f"{completion_path.name} is not a sealed {O10_COMPLETION_SCHEMA} record")
    expectations = {
        "protocol_sha256": prepared.protocol.sha256,
        "audit_sha256": verified["sha256"],
        "manifest_sha256": verified["manifest_sha256"],
        "base_identity": dict(base_identity),
        "code_revision": manifest["code_revision"],
        "panel_sha256": prepared.evaluation_spec["panel_sha256"],
    }
    for key, value in expectations.items():
        if completion.get(key) != value:
            raise ValueError(f"the O10 custody record disagrees with the audit on {key!r}")
    if completion.get("artifacts") != _directory_artifacts(audit_dir):
        raise ValueError("the O10 audit directory no longer matches the artifact digests in its custody record")
    if code_revision()["git_commit"] != manifest["code_revision"]["git_commit"]:
        raise ValueError("the committed O10 audit was produced at a different code revision than the one running now; use a fresh directory")
    return {"status": "verified_existing", "contrasts": contrasts, "audit_sha256": verified["sha256"],
            "protocol_sha256": prepared.protocol.sha256, "completion_sha256": completion["sha256"],
            "candidates": len(prepared.frame.ids), "slots": prepared.common["slot_budget"]}


def run_ym0693_null_control(
    *,
    weights_dir: Path,
    pins_path: Path,
    parquet: Path,
    output_dir: Path,
    device: str,
    score_batch_size: int,
    local_scratch_dir: Path | None = None,
    policy_factory: Callable[[], Any] | None = None,
    expected_base_identity: Mapping[str, Any] | None = None,
    expected_cohort_ids: int | None = 935,
    slot_budget: int = 100,
    expected_parquet_sha256: str | None = YM0693_SHA256,
) -> dict:
    """The DPLM-650M request-blind null control on YM_0693. A verified earlier result is returned BEFORE any policy is built.

    The audit is computed in local scratch, verified, copied to a temporary sibling on the destination volume, verified again there
    and only then promoted by one directory rename; ``completion.json`` (sealed, with every artifact digest) is written last.
    """
    import pandas as pd

    parquet, output_dir = Path(parquet), Path(output_dir)
    panel_sha256 = sha256_file(parquet)
    if expected_parquet_sha256 is not None and panel_sha256 != expected_parquet_sha256:
        raise ValueError(f"YM_0693 SHA-256 {panel_sha256} does not match the pinned {expected_parquet_sha256}")
    prepared = prepare_ym0693_o10_cohort(
        pd.read_parquet(parquet), panel_sha256=panel_sha256, expected_cohort_ids=expected_cohort_ids, slot_budget=slot_budget
    )
    base_identity = dict(expected_base_identity) if expected_base_identity is not None else expected_dplm_base_identity(
        load_dplm_pins(Path(pins_path)), PARITY_VARIANT
    )
    audit_dir, completion_path = output_dir / O10_AUDIT_DIRNAME, output_dir / COMPLETION_NAME
    if audit_dir.exists():
        return _verify_existing_o10(prepared, audit_dir, completion_path, base_identity)

    from smallAntibodyGen.code_revision import code_revision  # noqa: F401  (the manifest records it; imported to fail early)
    from smallAntibodyGen.eval_harness.unconditioned_audit import run_unconditioned_audit, verify_unconditioned_audit

    def default_factory():
        from smallAntibodyGen.policies import build_policy

        return build_policy(PARITY_VARIANT, weights_dir=str(weights_dir), pins_path=str(pins_path), device=device,
                            score_batch_size=score_batch_size)

    output_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="o10_", dir=None if local_scratch_dir is None else _ensure_dir(local_scratch_dir)))
    staged = output_dir / f".{O10_AUDIT_DIRNAME}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    policy = None
    try:
        policy = (policy_factory or default_factory)()
        work_dir = scratch / O10_AUDIT_DIRNAME
        run_unconditioned_audit(
            policy, prepared.frame, prepared.targets, selector=prepared.selector, assay_loader=prepared.assay_loader,
            directory=work_dir, expected_protocol_sha256=prepared.protocol.sha256, **prepared.common,
        )
        verified = verify_unconditioned_audit(work_dir, expected_protocol_sha256=prepared.protocol.sha256)
        contrasts = _require_zero_contrasts(verified)
        manifest = strict_json_loads((work_dir / "freeze_manifest.json").read_text(encoding="utf-8"))
        if manifest["policy"]["effective_config"]["base_identity"] != base_identity:
            raise ValueError("the policy that scored the audit does not carry the expected pinned base identity")
        staged.mkdir()
        for path in sorted(work_dir.iterdir()):
            atomic_copy_verified(path, staged / path.name, expected_sha256=sha256_file(path), expected_bytes=path.stat().st_size)
        verify_unconditioned_audit(staged, expected_protocol_sha256=prepared.protocol.sha256)
        _replace_with_retry(staged, audit_dir)
        completion = seal_document({
            "schema": O10_COMPLETION_SCHEMA,
            "variant": PARITY_VARIANT,
            "panel_sha256": panel_sha256,
            "protocol_sha256": prepared.protocol.sha256,
            "audit_sha256": verified["sha256"],
            "manifest_sha256": verified["manifest_sha256"],
            "policy_identity_sha256": verified["policy_identity_sha256"],
            "base_identity": base_identity,
            "code_revision": manifest["code_revision"],
            "contrasts": contrasts,
            "cohort_ids": prepared.cohort_ids,
            "candidates": len(prepared.frame.ids),
            "slots": prepared.common["slot_budget"],
            "artifacts": _directory_artifacts(audit_dir),
            "completed_utc": utc_now(),
        })
        atomic_json(completion_path, completion)
        return {"status": "completed", "contrasts": contrasts, "audit_sha256": verified["sha256"],
                "protocol_sha256": prepared.protocol.sha256, "completion_sha256": completion["sha256"],
                "candidates": len(prepared.frame.ids), "slots": prepared.common["slot_budget"]}
    finally:
        shutil.rmtree(staged, ignore_errors=True)
        policy = None
        release_cuda_memory()
        shutil.rmtree(scratch, ignore_errors=True)


def cmd_ym_null(args: argparse.Namespace) -> int:
    summary = run_ym0693_null_control(
        weights_dir=Path(args.weights_dir), pins_path=Path(args.pins_path), parquet=Path(args.parquet),
        output_dir=Path(args.output_dir), device=args.device, score_batch_size=args.score_batch_size,
        local_scratch_dir=None if args.local_scratch_dir is None else Path(args.local_scratch_dir),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


# ------------------------------------------------------------------------------------------------
# Explicit-inventory ZIP export
# ------------------------------------------------------------------------------------------------

_SEED_SAVEPOINT = re.compile(r"^(?:emi|ym0693)_k[0-9]+_seed[0-9]+\.json$")
_RUN_FILES = ("run_manifest.json", "emi_zeroshot.json", "summary.json")
_EXCLUDED_DIRECTORIES = ("preflight", "scratch")


def _read_sealed(path: Path, schema_prefix: str) -> dict:
    document = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not str(document.get("schema", "")).startswith(schema_prefix) or not has_valid_seal(document):
        raise ValueError(f"{path.name} is not a sealed {schema_prefix}* document (corrupt, edited or legacy); refusing to export it")
    return document


_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _o10_export_members(directory: Path) -> list[tuple[str, Path]]:
    """The custody record plus EXACTLY the audit files the verified chain requires, each cross-checked against the record.

    Nothing is discovered by listing ``o10_audit``: ``verify_unconditioned_audit`` ignores file names it does not know, so a stray
    ``.env`` or diagnostic dump placed there would otherwise ride into the archive. The required names are derived from the verified
    audit itself (protocol, manifest, summary, one freeze per target, one report per target pair); the sealed completion record must
    claim exactly those names, with the bytes and SHA-256 found on disk.
    """
    from smallAntibodyGen.eval_harness.unconditioned_audit import (
        AUDIT_FILE, MANIFEST_FILE, PROTOCOL_FILE, freeze_file, report_file, verify_unconditioned_audit,
    )

    audit_dir, completion_path = directory / O10_AUDIT_DIRNAME, directory / COMPLETION_NAME
    completion = _read_sealed(completion_path, "stage-a2-o10-completion")
    protocol_sha256 = completion.get("protocol_sha256")
    if not (isinstance(protocol_sha256, str) and _SHA256_HEX.fullmatch(protocol_sha256)):
        raise ValueError(f"{directory.name}/{COMPLETION_NAME} does not pin the audit protocol digest; refusing to export it")
    verified = verify_unconditioned_audit(audit_dir, expected_protocol_sha256=protocol_sha256)
    for key, actual in (("audit_sha256", verified["sha256"]), ("manifest_sha256", verified["manifest_sha256"])):
        if completion.get(key) != actual:
            raise ValueError(f"{directory.name}/{COMPLETION_NAME} disagrees with the verified audit on {key!r}; refusing to export it")
    count = len(verified["targets"])
    required = sorted([PROTOCOL_FILE, MANIFEST_FILE, AUDIT_FILE, *(freeze_file(i) for i in range(count)),
                       *(report_file(i, j) for i in range(count) for j in range(count))])
    artifacts = completion.get("artifacts")
    if not isinstance(artifacts, dict) or sorted(artifacts) != required:
        raise ValueError(
            f"{directory.name}/{COMPLETION_NAME} does not list exactly the {len(required)} files of its audit chain; refusing to export it"
        )
    members = [(str(PurePosixPath(directory.name, completion_path.name)), completion_path)]
    for name in required:
        path, recorded = audit_dir / name, artifacts[name]
        if (not path.is_file() or not isinstance(recorded, dict)
                or recorded.get("bytes") != path.stat().st_size or recorded.get("sha256") != sha256_file(path)):
            raise ValueError(
                f"{directory.name}/{O10_AUDIT_DIRNAME}/{name} does not match the digest in its custody record; refusing to export it"
            )
        members.append((str(PurePosixPath(directory.name, O10_AUDIT_DIRNAME, name)), path))
    return members


def collect_export_inventory(output_root: Path) -> list[tuple[str, Path]]:
    """``(archive name, path)`` for every exportable artifact. Explicit: nothing is picked up by a wildcard over the whole tree.

    Included: Stage A2 run manifests/savepoints/summaries, portable parity summaries and complete verified O10 chains (only the
    files the chain requires, as named by the sealed custody record). Excluded: credentials, weights, datasets, the HF cache,
    scratch/preflight directories, raw parity reports (they record absolute paths in ``invocation``) and every unrelated file,
    including unknown files inside ``o10_audit``.
    """
    output_root = Path(output_root)
    inventory: list[tuple[str, Path]] = []
    for directory in sorted(p for p in output_root.iterdir() if p.is_dir()):
        if directory.name.startswith(".") or directory.name in _EXCLUDED_DIRECTORIES:
            continue
        if (directory / "run_manifest.json").is_file():
            members = [directory / name for name in _RUN_FILES if (directory / name).is_file()]
            members += sorted(p for p in directory.iterdir() if p.is_file() and _SEED_SAVEPOINT.match(p.name))
            for path in members:
                _read_sealed(path, "stage-a2-")
                inventory.append((str(PurePosixPath(directory.name, path.name)), path))
        summary = directory / PARITY_SUMMARY_NAME
        if summary.is_file():
            _read_sealed(summary, "stage-a2-portable-parity-summary")
            inventory.append((str(PurePosixPath(directory.name, summary.name)), summary))
        if (directory / O10_AUDIT_DIRNAME).is_dir() and (directory / COMPLETION_NAME).is_file():
            inventory.extend(_o10_export_members(directory))
    return inventory


def build_export(*, output_root: Path, destination: Path, local_root: Path) -> dict:
    """Build the archive locally, test it, then publish it atomically at ``destination`` (a failure keeps any earlier archive)."""
    inventory = collect_export_inventory(output_root)
    if not inventory:
        raise ValueError(f"nothing to export: no completed Stage A2, qualification or O10 artifacts under {output_root}")
    members = [{"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)} for name, path in inventory]
    manifest = seal_document({"schema": EXPORT_MANIFEST_SCHEMA, "created_utc": utc_now(), "members": members})
    local_root = _ensure_dir(Path(local_root))
    local_zip = local_root / f"stage_a2_export_{uuid.uuid4().hex}.zip"
    try:
        with zipfile.ZipFile(local_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, path in inventory:
                archive.write(path, name)
            archive.writestr("export_manifest.json", json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
        with zipfile.ZipFile(local_zip) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("the export archive failed its CRC test")
            if sorted(archive.namelist()) != sorted([m["path"] for m in members] + ["export_manifest.json"]):
                raise RuntimeError("the export archive does not hold exactly the inventoried members")
        size, digest = local_zip.stat().st_size, sha256_file(local_zip)
        atomic_copy_verified(local_zip, Path(destination), expected_sha256=digest, expected_bytes=size)
    finally:
        local_zip.unlink(missing_ok=True)
    return {"destination": Path(destination).name, "members": len(members), "bytes": size, "sha256": digest}


def cmd_export(args: argparse.Namespace) -> int:
    result = build_export(output_root=Path(args.output_root), destination=Path(args.destination), local_root=Path(args.local_root))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


# ------------------------------------------------------------------------------------------------
# GPU probe command and CLI
# ------------------------------------------------------------------------------------------------


def cmd_gpu_info(args: argparse.Namespace) -> int:
    info = collect_gpu_info()
    atomic_json(Path(args.output), info)
    total = info["total_bytes"]
    print(f"GPU tier {info['tier']}: {info['name']} ({'n/a' if total is None else f'{total / GIB:.1f} GiB'}), "
          f"bf16 {'native' if info['bf16_supported'] else 'unavailable'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="colab_stage_a2_helpers.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    gpu = sub.add_parser("gpu-info", help="probe the GPU in this process and write its tier record")
    gpu.add_argument("--output", required=True)

    stage = sub.add_parser("stage", help="stage pinned weights and data with streaming SHA-256 verification")
    stage.add_argument("--weights-root", required=True)
    stage.add_argument("--data-root", required=True)
    stage.add_argument("--pins-path", default=str(DEFAULT_PINS_PATH))
    stage.add_argument("--variants", nargs="+", default=[], choices=PRESET_BACKBONES)
    stage.add_argument("--stage-piggen", action="store_true")
    stage.add_argument("--piggen-manifest", default=str(DEFAULT_PIGGEN_MANIFEST))
    stage.add_argument("--skip-ym0693", action="store_true")

    panel = sub.add_parser("publish-emi-panel", help="validate and atomically publish emibetuzumab_panel.json")
    panel.add_argument("--source", required=True)
    panel.add_argument("--destination", required=True)

    parity = sub.add_parser("parity", help="DPLM-650M CUDA amp_bf16 parity qualification")
    parity.add_argument("--weights-dir", required=True)
    parity.add_argument("--pins-path", default=str(DEFAULT_PINS_PATH))
    parity.add_argument("--output-dir", required=True)
    parity.add_argument("--local-scratch-dir", default=None)
    parity.add_argument("--gpu-info", default=None)

    null = sub.add_parser("ym-null", help="DPLM-650M YM_0693 O10 request-blind null control")
    null.add_argument("--weights-dir", required=True)
    null.add_argument("--pins-path", default=str(DEFAULT_PINS_PATH))
    null.add_argument("--parquet", required=True)
    null.add_argument("--output-dir", required=True)
    null.add_argument("--device", required=True)
    null.add_argument("--score-batch-size", type=int, required=True)
    null.add_argument("--local-scratch-dir", default=None)

    pre = sub.add_parser("preflight", help="one real dpo_fkl step + evaluation block; usage: preflight --report R -- run ...")
    pre.add_argument("--report", required=True)
    pre.add_argument("--allow-t4-650m", action="store_true")
    pre.add_argument("--allow-diagnostic", action="store_true")

    export = sub.add_parser("export", help="atomic, explicit-inventory ZIP of the verified results")
    export.add_argument("--output-root", required=True)
    export.add_argument("--destination", required=True)
    export.add_argument("--local-root", required=True)
    return parser


_COMMANDS = {
    "gpu-info": cmd_gpu_info,
    "stage": cmd_stage,
    "publish-emi-panel": cmd_publish_emi_panel,
    "parity": cmd_parity,
    "ym-null": cmd_ym_null,
    "preflight": cmd_preflight,
    "export": cmd_export,
}


def main(argv: Sequence[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    runner_tokens = None
    if "--" in tokens:  # everything after the first bare '--' belongs to the runner's own parser, not to this one
        split = tokens.index("--")
        tokens, runner_tokens = tokens[:split], tokens[split + 1:]
    parser = build_parser()
    args = parser.parse_args(tokens)
    if args.command == "preflight":
        if not runner_tokens:
            parser.error("preflight needs the runner arguments after '--', e.g. preflight --report R -- run --benchmark ...")
        args.runner_args = runner_tokens
    elif runner_tokens is not None:
        parser.error(f"'--' is only meaningful for preflight, not {args.command}")
    return _COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
