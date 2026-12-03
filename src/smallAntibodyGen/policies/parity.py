"""Forward-parity harness for a DPLM encoder against an independent reference (FIX-09).

This module is MACHINERY. It decides nothing about any backbone: with the tiny fixture it shows that
the comparison catches a changed token-dropout numerator, and nothing more. An authoritative 650M
record needs owner-authorised pinned weights, an independently implemented reference and a backend
the claim is made for; ``docs/DPLM_650M_PARITY_RUNBOOK.md`` says how to run it.

Order of use, which is the point:

1. :func:`prespecify` writes the tolerance, its rationale, the mask cases, the seed and the
   identities of both implementations to an immutable file BEFORE anything is compared.
2. :func:`run_parity` re-reads that file, refuses it if it was edited, builds the inputs, runs both
   implementations on identical native ids and padding, and writes a report that carries the
   prespecification digest, the realised counts, the environment and the exact invocation.
3. The report states its own scope (device and dtype) and a status of ``passed``, ``failed`` or
   ``incomplete``. A CPU fp32 pass is CPU fp32 evidence; a bf16 or GPU claim is a separate
   prespecification and a separate report.

Complete editable-residue masking (every EDITABLE site masked, special tokens retained) is a
different case from the adversarial input with EVERY nonpadding token masked; the reference is
undefined at that boundary (zero unmasked tokens), the native encoder deliberately stays finite, and
that is recorded as a documented exception, never as a pass.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ..code_revision import code_revision
from ..evaluation import portfolio
from ..evaluation.contrasts import save_json
from ..models import dplm_policy as dplm

PRESPEC_SCHEMA = "dplm-parity-prespec/1"
REPORT_SCHEMA = "dplm-parity-report/1"
#: Fraction of EDITABLE sites masked. The fractions are registered here so a run cannot quietly pick its own;
#: ``high`` is a judgement call to confirm (the registered cases are 0 / 15 / 50 / 100 percent).
REGISTERED_MASK_CASES = (("zero", 0.0), ("low", 0.15), ("intermediate", 0.5), ("high", 0.85), ("complete_editable", 1.0))
ADVERSARIAL_CASE = "all_nonpadding_tokens"
#: The layouts a parity record may qualify. ``legacy_double_eos`` is the COMPATIBILITY layout of the public AbLang-id boundary (CUT-11
#: isolates it to that path): a Track A qualification record is ``single_eos``. ``build_inputs`` still builds either, for the
#: tests that compare the two.
QUALIFIABLE_TOKEN_LAYOUTS = ("single_eos",)
#: What a prespecified ``dtype`` means. A PURE dtype is the model's own float storage with autocast OFF; ``amp_*`` is fp32 storage with
#: autocast ON in that dtype. The encoder returns float32 hidden states and logits even from bf16 storage (and a mix under
#: autocast), so output dtypes are RECORDED but are not what a reduced-precision claim is judged on: storage and autocast are.
_PURE_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
_AMP_DTYPES = {"amp_bf16": torch.bfloat16, "amp_fp16": torch.float16}
DTYPES = (*_PURE_DTYPES, *_AMP_DTYPES)
_DEVICE = re.compile(r"cpu|mps|cuda(:(0|[1-9][0-9]*))?")
_NATIVE_FIELDS = ("checkpoint_revision", "tokenizer_revision", "implementation")
_REFERENCE_FIELDS = ("name", "implementation", "revision")


def _require_qualifiable(token_layout) -> str:
    dplm.require_token_layout(token_layout)
    if token_layout not in QUALIFIABLE_TOKEN_LAYOUTS:
        raise ValueError(f"token_layout {token_layout!r} is the compatibility layout of the public AbLang-id boundary and cannot "
                         f"be qualified; a parity record is one of {QUALIFIABLE_TOKEN_LAYOUTS}")
    return token_layout


#: ``forward(native_ids) -> {"hidden": (B, T, H), "logits": (B, T, V)}`` as RAW tensors on whatever device and dtype ran; the
#: attention mask is ``ids != pad``. The harness observes device and dtype itself, then converts a copy on the CPU to compare.
Forward = Callable[[torch.Tensor], Mapping[str, torch.Tensor]]


class ReferenceUnavailable(RuntimeError):
    """The independent reference could not be built (missing library, weights, or authorisation)."""


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


# -- the prespecification: ONE validator for the writer and the reader -------------------------------------------------------------------

def _text(value: Any, label: str) -> str:
    if not (isinstance(value, str) and value and value == value.strip()):
        raise ValueError(f"{label} must be nonempty text without leading or trailing whitespace, got {value!r}")
    return value


def _identity(block: Any, label: str, fields: Sequence[str]) -> dict:
    if not isinstance(block, Mapping):
        raise ValueError(f"{label} must be a mapping naming {list(fields)}, got {type(block).__name__}")
    if set(block) != set(fields):
        raise ValueError(f"{label} must have exactly the fields {sorted(fields)}, got {sorted(block)}: a parity record without them "
                         "cannot be reproduced")
    for key, value in block.items():
        _text(value, f"{label}.{key}")
    return dict(block)


_PRESPEC_BODY_KEYS = ("schema", "native", "reference", "backend", "dtype", "device", "token_layout", "tolerance", "rationale", "seed",
                      "mask_cases", "adversarial_case", "declared_before_comparison", "declared_at")


def _check_prespecification_body(body: Mapping[str, Any]) -> None:
    """Everything a prespecification must be, except its digest. The writer is held to it before writing and the reader after reading,
    so a hand-made file with a correct digest and a malformed field fails the same rules."""
    if "token_layout" not in body:
        # Never defaulted: a prespecification that predates the field would silently run as whichever layout the code prefers.
        raise ValueError("the parity prespecification records no token_layout (it predates the field); write a new one")
    if set(body) != set(_PRESPEC_BODY_KEYS):
        raise ValueError(f"the parity prespecification has fields {sorted(body)}, expected {sorted(_PRESPEC_BODY_KEYS)}")
    _identity(body["native"], "the native identity", _NATIVE_FIELDS)
    _identity(body["reference"], "the reference identity", _REFERENCE_FIELDS)
    _text(body["backend"], "backend")
    if not (isinstance(body["dtype"], str) and body["dtype"] in DTYPES):
        raise ValueError(f"dtype must be one of {DTYPES}, got {body['dtype']!r}")
    if not (isinstance(body["device"], str) and _DEVICE.fullmatch(body["device"]) and str(torch.device(body["device"])) == body["device"]):
        raise ValueError(f"device must be cpu, mps or cuda[:N] exactly as torch reads it (cuda:256 is read as cuda:0), got {body['device']!r}")
    _require_qualifiable(body["token_layout"])
    tolerance = body["tolerance"]
    if not (isinstance(tolerance, Mapping) and set(tolerance) == {"hidden", "logits"}
            and all(type(v) is float and 0 < v < float("inf") for v in tolerance.values())):
        raise ValueError("the tolerance is a positive finite float (not an int or a bool) for each of 'hidden' and 'logits', and nothing else")
    if not (isinstance(body["rationale"], str) and body["rationale"] == body["rationale"].strip() and len(body["rationale"].split()) >= 5):
        raise ValueError("the tolerance needs a written rationale (at least a sentence), chosen before the results are seen")
    if type(body["seed"]) is not int:
        raise ValueError(f"the seed is an integer (not a bool, float or text), got {body['seed']!r}")
    registered = [list(case) for case in REGISTERED_MASK_CASES]
    try:
        same = _digest(body["mask_cases"]) == _digest(registered)
    except (TypeError, ValueError):
        same = False
    if not same:
        raise ValueError(f"the mask cases are exactly the registered ones {registered} (floats, in this order), so a run cannot pick its own")
    if body["adversarial_case"] != ADVERSARIAL_CASE:
        raise ValueError(f"the adversarial case is {ADVERSARIAL_CASE!r}")
    if body["declared_before_comparison"] is not True:
        raise ValueError("declared_before_comparison must be true: this file is the declaration")
    try:
        declared = datetime.fromisoformat(body["declared_at"])
        zoned_and_timed = declared.tzinfo is not None and "T" in body["declared_at"]
    except (TypeError, ValueError):
        zoned_and_timed = False
    if not zoned_and_timed:
        raise ValueError(f"declared_at must be an ISO timestamp with a time and a UTC offset, got {body['declared_at']!r}")


def prespecify(path: str | Path, *, native: Mapping[str, Any], reference: Mapping[str, Any], backend: str, dtype: str,
               device: str, token_layout: str, tolerance: Mapping[str, float], rationale: str, seed: int = 0,
               mask_cases: Sequence[tuple[str, float]] = REGISTERED_MASK_CASES) -> dict:
    """Write the parity prespecification, immutably, and return it. Nothing has been compared yet."""
    body = {"schema": PRESPEC_SCHEMA, "native": native, "reference": reference, "backend": backend, "dtype": dtype,
            "device": device, "token_layout": token_layout,
            "tolerance": dict(tolerance) if isinstance(tolerance, Mapping) else tolerance, "rationale": rationale, "seed": seed,
            "mask_cases": [list(case) for case in mask_cases], "adversarial_case": ADVERSARIAL_CASE,
            "declared_before_comparison": True, "declared_at": datetime.now(timezone.utc).isoformat()}
    _check_prespecification_body(body)                # BEFORE the digest: a value that cannot be hashed is refused for what it is
    document = {**body, "sha256": _digest(body)}
    save_json(path, document)
    return document


def load_prespecification(path: str | Path) -> dict:
    try:
        document = portfolio.strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"the parity prespecification is not strict JSON ({error})") from None
    if not isinstance(document, dict) or document.get("schema") != PRESPEC_SCHEMA:
        raise ValueError("not a parity prespecification")
    body = {k: v for k, v in document.items() if k != "sha256"}
    if document.get("sha256") != _digest(body):
        raise ValueError("the parity prespecification was edited after it was written; the tolerance is no longer prespecified")
    _check_prespecification_body(body)
    return document


# -- the inputs --------------------------------------------------------------------------------------------------------------------------

def _row_rng(seed: int, case: str, row: int) -> np.random.Generator:
    key = hashlib.sha256(f"{seed}|{case}|{row}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "little"))


def _tensor_into(hasher, tensor: torch.Tensor, chunk: int = 1 << 22) -> None:
    flat = tensor.detach().reshape(-1).contiguous().cpu()
    for start in range(0, flat.numel(), chunk):                # bounded host memory, whatever the tensor's size
        hasher.update(memoryview(flat[start:start + chunk].view(torch.uint8).numpy()))


def _tensor_digest(tensor: torch.Tensor) -> str:
    """sha256 of a tensor's dtype, shape and bytes: one changed token changes it, whatever the record ids and counts say."""
    hasher = hashlib.sha256(f"{tensor.dtype}|{tuple(tensor.shape)}|{sys.byteorder}".encode())
    _tensor_into(hasher, tensor)
    return hasher.hexdigest()


def weights_sha256(model: torch.nn.Module) -> str:
    """sha256 of the EXECUTED storage: every parameter and every buffer (the non-persistent ones too, which ``state_dict`` omits),
    by name, with dtype and shape, in the dtype they are actually held in (an upcast copy would hide a bf16 model)."""
    hasher = hashlib.sha256()
    items = [("parameter", name, tensor) for name, tensor in model.named_parameters(remove_duplicate=False)]
    items += [("buffer", name, tensor) for name, tensor in model.named_buffers(remove_duplicate=False)]
    for kind, name, tensor in sorted(items, key=lambda item: (item[0], item[1])):
        hasher.update(json.dumps([kind, name, str(tensor.dtype), list(tensor.shape), sys.byteorder]).encode())
        _tensor_into(hasher, tensor)
    return hasher.hexdigest()


def build_inputs(constructs: Sequence[Any], *, seed: int, token_layout: str, mask_cases: Sequence[tuple[str, float]] = REGISTERED_MASK_CASES,
                 include_adversarial: bool = True) -> list[dict]:
    """One padded native batch per mask case, over ALL constructs (different lengths, paired and heavy-only).

    A construct's ``sites`` are its editable residues. A case masks ``round(fraction * editable)`` of them,
    chosen by a seeded permutation; special tokens are never masked in a fraction case. The adversarial
    case masks every nonpadding token, special tokens included (so every editable site is masked). Every case
    records, per row, the realised editable, masked-editable, masked and nonpadding counts, so a requested
    percentage cannot silently differ from what ran.
    """
    if not constructs or any(not c.sites for c in constructs):
        raise ValueError("every parity construct needs editable sites")
    cases: list[tuple[str, float | None]] = [(n, f) for n, f in mask_cases]
    if include_adversarial:
        cases.append((ADVERSARIAL_CASE, None))
    out = []
    for name, fraction in cases:
        rows, per_row = [], []
        for index, construct in enumerate(constructs):
            editable = list(construct.sites)
            if fraction is None:
                chosen = tuple(editable)                                  # every editable site is masked here, and so is every special
                tokens = [dplm.DPLM_MASK_ID] * len(dplm.dplm_token_ids(construct, token_layout=token_layout))
            else:
                count = int(round(fraction * len(editable)))
                order = _row_rng(seed, name, index).permutation(len(editable))
                chosen = tuple(editable[i] for i in order[:count])
                tokens = list(dplm.dplm_token_ids(construct, token_layout=token_layout, masked_sites=chosen))
            rows.append(tokens)
            per_row.append({"construct": getattr(construct, "record_id", str(index)), "editable": len(editable),
                            "masked_editable": len(chosen), "length": len(tokens)})
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), dplm.DPLM_PAD_ID, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
        nonpad = ids.ne(dplm.DPLM_PAD_ID)
        for i, record in enumerate(per_row):
            record["masked"] = int(ids[i].eq(dplm.DPLM_MASK_ID).sum())
            record["nonpadding"] = int(nonpad[i].sum())
            record["padding"] = int(width - record["nonpadding"])
            record["requested_fraction"] = fraction
            record["realised_fraction"] = (record["masked_editable"] / record["editable"]) if fraction is not None else None
        lengths = sorted({r["length"] for r in per_row})
        out.append({"case": name, "fraction": fraction, "ids": ids, "rows": per_row, "lengths": lengths,
                    "adversarial": fraction is None})
    return out


def _require_exercising_constructs(constructs: Sequence[Any], token_layout: str) -> None:
    """What the inputs must contain for a parity record to mean anything: both chain shapes, and real padding."""
    if not any(not c.is_heavy_only for c in constructs):
        raise ValueError("a parity run needs at least one paired record")
    if not any(c.is_heavy_only for c in constructs):
        raise ValueError("a parity run needs at least one heavy-only record")
    if len({len(dplm.dplm_token_ids(c, token_layout=token_layout)) for c in constructs}) < 2:
        raise ValueError("a parity run needs records of at least two different lengths, so that real padding is exercised")


# -- observing what ran ------------------------------------------------------------------------------------------------------------------

def _device_matches(expected: torch.device, observed: torch.device) -> bool:
    """The type must match, and the index only if the prespecification names one (``mps:0`` is a run on ``mps``)."""
    return observed.type == expected.type and (expected.index is None or observed.index == expected.index)


def _numerics(device: torch.device) -> dict:
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "cuda_version": torch.version.cuda, "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def _native_device(handle: "NativeForward") -> torch.device:
    devices = {tensor.device for tensor in (*handle.model.parameters(), *handle.model.buffers())}
    if len(devices) != 1:
        raise ValueError(f"the native model is spread over several devices ({sorted(str(d) for d in devices)}); a parity run is on one")
    return next(iter(devices))


def _native_static(handle: "NativeForward") -> dict:
    """What the native model IS, read now from the model itself: device, parameter and buffer dtypes, structure, executed weights."""
    device, model = _native_device(handle), handle.model
    config, parameters = model.config, list(model.parameters())
    return {"device": str(device),
            "float_parameter_dtypes": sorted({str(p.dtype) for p in parameters if p.is_floating_point()}),
            "buffer_dtypes": sorted({str(b.dtype) for b in model.buffers() if b.is_floating_point()}),
            "autocast": {"enabled": handle.autocast_dtype is not None, "dtype": None if handle.autocast_dtype is None else str(handle.autocast_dtype)},
            "structure": {"num_hidden_layers": int(config.num_hidden_layers), "hidden_size": int(config.hidden_size),
                          "num_attention_heads": int(config.num_attention_heads), "vocab_size": int(config.vocab_size),
                          "parameters": sum(p.numel() for p in parameters)},
            "token_dropout": bool(config.token_dropout), "token_dropout_mask_ratio_train": dplm.TOKEN_DROPOUT_MASK_RATIO_TRAIN,
            "weights_sha256": weights_sha256(model), "numerics": _numerics(device)}


def _run_native(handle: "NativeForward", ids: torch.Tensor) -> tuple[dict, dict]:
    """One native forward, driven and observed by the HARNESS: ``(raw outputs, what happened inside the call)``.

    Evaluation mode, no gradient, ids moved to the model's device, every module's OWN train/eval flag restored (also when ``eval()``
    itself fails). A pure-dtype run enters an explicitly DISABLED autocast context, so an outer ``torch.autocast`` cannot leak in; an
    ``amp_*`` run enters the requested one. What autocast actually was INSIDE the call is read there, not taken from the request."""
    device, model = _native_device(handle), handle.model
    modes = [(module, module.training) for module in model.modules()]
    if handle.autocast_dtype is None:
        context = torch.autocast(device_type=device.type, enabled=False)
    else:
        context = torch.autocast(device_type=device.type, dtype=handle.autocast_dtype)
    try:
        model.eval()
        with torch.no_grad(), context:
            out = model(ids.to(device))
            enabled = bool(torch.is_autocast_enabled(device.type))
            dtype = str(torch.get_autocast_dtype(device.type)) if enabled else None
    finally:
        for module, flag in modes:
            module.training = flag
    call = {"device": str(out["logits"].device), "autocast": {"enabled": enabled, "dtype": dtype},
            "token_dropout_mask_ratio_train": dplm.TOKEN_DROPOUT_MASK_RATIO_TRAIN}
    handle.last_call = call
    return {"hidden": out["last_hidden_state"], "logits": out["logits"]}, call


class NativeForward:
    """A handle on the native encoder: the model, and the autocast dtype it is to run under (``None``: none).

    It holds no behaviour the harness trusts. ``run_parity`` accepts exactly this type and itself reads the model's state
    (:func:`_native_static`) and drives every forward (:func:`_run_native`), so a subclass cannot report a model it did not run.
    Calling the handle, or :meth:`static_execution`, is a convenience that goes through the same functions."""

    def __init__(self, model: torch.nn.Module, *, autocast_dtype: torch.dtype | None = None):
        if autocast_dtype not in (None, torch.bfloat16, torch.float16):
            raise ValueError(f"autocast_dtype is None, torch.bfloat16 or torch.float16, got {autocast_dtype!r}")
        self.model, self.autocast_dtype, self.last_call = model, autocast_dtype, None

    def static_execution(self) -> dict:
        return _native_static(self)

    def __call__(self, ids: torch.Tensor) -> Mapping[str, torch.Tensor]:
        return _run_native(self, ids)[0]


def native_forward(model: torch.nn.Module, *, autocast_dtype: torch.dtype | None = None) -> NativeForward:
    """The native encoder as a :class:`NativeForward` (the only kind of native side ``run_parity`` accepts)."""
    return NativeForward(model, autocast_dtype=autocast_dtype)


def _require_native_matches_prespec(spec: Mapping[str, Any], static: Mapping[str, Any]) -> None:
    """Before ANY case runs: what the native model is (device, storage dtype, autocast) must be what the prespecification says."""
    if not _device_matches(torch.device(spec["device"]), torch.device(static["device"])):
        raise ValueError(f"the native model is on {static['device']}, but the prespecification says {spec['device']}: "
                         "the report would claim a scope that did not run")
    dtype, storage, autocast = spec["dtype"], static["float_parameter_dtypes"], static["autocast"]
    if dtype in _PURE_DTYPES:
        if autocast["enabled"]:
            raise ValueError(f"autocast is on ({autocast['dtype']}), but the prespecification declares the pure dtype {dtype}")
        if storage != [str(_PURE_DTYPES[dtype])]:
            raise ValueError(f"the native float storage (parameters) is {storage}, but the prespecification declares {dtype}")
    else:
        if autocast != {"enabled": True, "dtype": str(_AMP_DTYPES[dtype])}:
            raise ValueError(f"the prespecification declares {dtype}, but autocast is {autocast}")
        if storage != [str(torch.float32)]:
            raise ValueError(f"the prespecification declares {dtype}, which runs over float32 storage, but the native storage is {storage}")


def _require_call_matches_prespec(spec: Mapping[str, Any], call: Mapping[str, Any], static: Mapping[str, Any] | None = None) -> None:
    """What autocast was INSIDE this native call must be what the prespecification declares (checked for every case, not once), and the
    token-dropout numerator it read must be the one the report binds (a module constant that can be rebound mid-run)."""
    if static is not None and call["token_dropout_mask_ratio_train"] != static["token_dropout_mask_ratio_train"]:
        raise ValueError(f"the token-dropout numerator changed during the run ({static['token_dropout_mask_ratio_train']} when the report "
                         f"was bound, {call['token_dropout_mask_ratio_train']} in this call)")
    autocast, dtype = call["autocast"], spec["dtype"]
    wanted = {"enabled": False, "dtype": None} if dtype in _PURE_DTYPES else {"enabled": True, "dtype": str(_AMP_DTYPES[dtype])}
    if autocast != wanted:
        raise ValueError(f"autocast was observed as {autocast} inside the native call, but the prespecification declares {dtype} "
                         f"(which means {wanted})")


def _observe(out: Any, ids: torch.Tensor, side: str) -> dict:
    """The forward contract, enforced: exactly hidden and logits, real 3-D tensors whose leading dims are the ids'."""
    if not isinstance(out, Mapping) or set(out) != {"hidden", "logits"}:
        raise ValueError(f"the {side} forward must return exactly 'hidden' and 'logits', got {sorted(out) if isinstance(out, Mapping) else type(out).__name__}")
    observed = {}
    for key in ("hidden", "logits"):
        tensor = out[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"the {side} {key} is not a tensor ({type(tensor).__name__})")
        if not tensor.is_floating_point():
            raise ValueError(f"the {side} {key} must be a real floating tensor, got {tensor.dtype} (a complex tensor would be compared by its real part)")
        if tensor.dim() != 3 or tuple(tensor.shape[:2]) != tuple(ids.shape):
            raise ValueError(f"the {side} {key} has shape {tuple(tensor.shape)}; it must be (batch, length, width) for ids of shape {tuple(ids.shape)}")
        observed[key] = {"device": str(tensor.device), "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
    return observed


def _require_outputs_match_prespec(spec: Mapping[str, Any], side: str, observed: Mapping[str, Mapping[str, Any]]) -> None:
    expected = torch.device(spec["device"])
    for key, facts in observed.items():
        if not _device_matches(expected, torch.device(facts["device"])):
            raise ValueError(f"the {side} {key} was produced on {facts['device']}, but the prespecification says {spec['device']}")
        if spec["dtype"] == "fp32" and facts["dtype"] != str(torch.float32):
            raise ValueError(f"the {side} {key} is {facts['dtype']}, but the prespecification declares fp32")


def _max_abs_difference(a: torch.Tensor, b: torch.Tensor) -> tuple[float | None, bool]:
    """``(difference, finite)`` over positions finite on both sides. An overflowing difference is a fact to record (``None, False``),
    not a value that can reach JSON, and no common finite position is ``(None, True)``."""
    both = torch.isfinite(a) & torch.isfinite(b)
    if not bool(both.any()):
        return None, True
    value = float((a - b).abs()[both].max())
    return (value, True) if math.isfinite(value) else (None, False)


def _snapshot(out: Mapping[str, torch.Tensor]) -> dict:
    """An independent CPU float64 copy, taken the moment a side returns: nothing the other side does can reach it (MPS has no float64,
    so the conversion happens on the CPU side of the copy)."""
    return {key: tensor.detach().to("cpu", copy=True).to(torch.float64) for key, tensor in out.items()}      # CPU first: MPS has no float64


def _compare_case(entry: dict, native: NativeForward, reference: Forward, spec: Mapping[str, Any], static: Mapping[str, Any] | None = None) -> dict:
    ids = entry["ids"]
    nonpad = ids.ne(dplm.DPLM_PAD_ID)
    ids_sha256 = _tensor_digest(ids)                                   # the input is bound BEFORE either side has touched anything
    got, call = _run_native(native, ids.clone())                       # each side gets its OWN copy of the ids
    observed_native = _observe(got, ids, "native")
    _require_outputs_match_prespec(spec, "native", observed_native)
    _require_call_matches_prespec(spec, call, static)
    a_all = _snapshot(got)                                             # BEFORE the reference runs: it may hold views of these tensors
    want = reference(ids.clone())
    observed_reference = _observe(want, ids, "reference")
    _require_outputs_match_prespec(spec, "reference", observed_reference)
    b_all = _snapshot(want)
    record: dict[str, Any] = {"case": entry["case"], "fraction": entry["fraction"], "rows": entry["rows"],
                              "lengths": entry["lengths"], "adversarial": entry["adversarial"],
                              "comparable_positions": int(nonpad.sum()), "ids_sha256": ids_sha256,
                              "observed": {"native": {**observed_native, "autocast": call["autocast"]}, "reference": observed_reference}}
    if any(observed_native[key]["shape"] != observed_reference[key]["shape"] for key in ("hidden", "logits")):
        record["status"] = "failed"
        record["why"] = (f"the native and reference outputs have different shapes (hidden {observed_native['hidden']['shape']} vs "
                         f"{observed_reference['hidden']['shape']}, logits {observed_native['logits']['shape']} vs "
                         f"{observed_reference['logits']['shape']}); nothing is broadcast")
        return record
    verdicts = {}
    for key in ("hidden", "logits"):
        a, b = a_all[key][nonpad], b_all[key][nonpad]
        native_finite, reference_finite = bool(torch.isfinite(a).all()), bool(torch.isfinite(b).all())
        difference, difference_finite = _max_abs_difference(a, b)
        tolerance = float(spec["tolerance"][key])
        verdicts[key] = {"native_finite": native_finite, "reference_finite": reference_finite, "max_abs_difference": difference,
                         "difference_finite": difference_finite, "tolerance": tolerance,
                         "within_tolerance": bool(native_finite and reference_finite and difference_finite
                                                  and difference is not None and difference <= tolerance)}
    record["metrics"] = verdicts
    native_ok = all(v["native_finite"] for v in verdicts.values())
    reference_ok = all(v["reference_finite"] for v in verdicts.values())
    # A measurable difference on the elements both sides returned finite is judged on its own, even when other elements of that same output (or
    # another output) are nonfinite and qualify for the documented exception.
    measurable = [key for key, v in verdicts.items() if v["native_finite"] and (
        not v["difference_finite"] or (v["max_abs_difference"] is not None and v["max_abs_difference"] > v["tolerance"]))]
    if not native_ok:
        record["status"], record["why"] = "failed", "the native output is not finite on comparable positions"
    elif measurable:
        record["status"], record["why"] = "failed", "a difference exceeds the prespecified tolerance"
        record["exceeding_outputs"] = measurable
    elif not reference_ok and entry["adversarial"]:
        record["status"] = "documented_exception"
        record["why"] = ("the reference is undefined with no unmasked token and returned nonfinite values; "
                         "the native encoder deliberately stays finite here (documented, not a pass)")
    elif not reference_ok:
        record["status"], record["why"] = "failed", "the reference is nonfinite on a supported input"
    else:
        record["status"], record["why"] = "passed", "hidden states and logits are within the prespecified tolerance"
    return record


def _environment(device: str, dtype: str, backend: str) -> dict:
    try:
        import transformers  # noqa: F401
        transformers_version = transformers.__version__
    except Exception:                                                     # noqa: BLE001 - absence is the answer
        transformers_version = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "transformers": transformers_version, "device": device, "dtype": dtype,
            "backend": backend}


def _harness_state() -> dict:
    """The harness's own git commit and whether the tree was dirty: best effort, ``None`` where git cannot say (never an error)."""
    return code_revision()


def run_parity(prespec_path: str | Path, native: NativeForward, reference: Forward | None, constructs: Sequence[Any], *,
               output: str | Path, invocation: str | None = None) -> dict:
    """Compare ``native`` with ``reference`` on the prespecified cases and write the report.

    The native side must be a :class:`NativeForward`: a plain callable cannot be observed, so a report could not say what ran. The
    native model is checked against the prespecification BEFORE the first case and even when ``reference`` is ``None``. A contradiction
    between what was declared and what is observed raises and writes nothing. ``reference=None`` (it could not be built) writes an
    ``incomplete`` report that names why no parity is claimed; it is never silently a pass.
    """
    spec = load_prespecification(prespec_path)
    if type(native) is not NativeForward:
        raise ValueError("the native side must be exactly a parity.native_forward(model) handle, not a plain callable and not a subclass: "
                         "the harness itself reads the model's state and drives every forward, so a report can say what ran")
    _require_exercising_constructs(constructs, spec["token_layout"])
    inputs = build_inputs(constructs, seed=spec["seed"], token_layout=spec["token_layout"], mask_cases=[tuple(c) for c in spec["mask_cases"]])
    static = _native_static(native)
    _require_native_matches_prespec(spec, static)
    structure = static["structure"]
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA, "prespecification_sha256": spec["sha256"], "token_layout": spec["token_layout"],
        "native": spec["native"], "reference": spec["reference"], "tolerance": spec["tolerance"], "rationale": spec["rationale"],
        "native_execution": static, "reference_execution": {"weights_sha256": None, "bound": False},
        "harness": _harness_state(), "environment": _environment(spec["device"], spec["dtype"], spec["backend"]),
        "invocation": invocation if invocation is not None else " ".join(sys.argv),
        "compared_at": datetime.now(timezone.utc).isoformat(),
        "scope": (f"forward parity of {spec['native']['implementation']} (operator-declared checkpoint_revision="
                  f"{spec['native']['checkpoint_revision']!r}; observed {structure['num_hidden_layers']}L/{structure['hidden_size']}H, "
                  f"{structure['parameters']} params, weights={static['weights_sha256'][:12]}, token_layout={spec['token_layout']!r}) against "
                  f"{spec['reference']['name']} (operator-declared implementation={spec['reference']['implementation']!r}, revision="
                  f"{spec['reference']['revision']!r}) observed on {static['device']} with float parameters {static['float_parameter_dtypes']} "
                  f"and autocast {static['autocast']['dtype']} (operator-declared backend {spec['backend']!r}) for the listed inputs only; "
                  "no claim about any other device, dtype, sampler, or training")}
    if reference is None:
        report.update(cases=[], status="incomplete", why="no reference implementation was available; no parity is claimed")
    else:
        cases = [_compare_case(entry, native, reference, spec, static) for entry in inputs]
        if weights_sha256(native.model) != static["weights_sha256"]:
            raise ValueError("the native weights changed during the run: the report's digest describes a model that did not produce "
                             "every case")
        regular = [c for c in cases if not c["adversarial"]]
        status = ("failed" if any(c["status"] == "failed" for c in cases)
                  else "passed" if regular and all(c["status"] == "passed" for c in regular) else "incomplete")
        report.update(cases=cases, status=status,
                      summary={s: sum(1 for c in cases if c["status"] == s)
                               for s in ("passed", "failed", "documented_exception")})
    report["sha256"] = _digest({k: v for k, v in report.items() if k != "sha256"})
    save_json(output, report)
    return report
