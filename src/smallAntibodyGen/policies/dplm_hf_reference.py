"""Independent Hugging Face ``EsmForMaskedLM`` reference adapter for DPLM parity (FIX-09).

Loads the exact pinned DPLM checkpoint directory from local disk (never fetches over the
network) into ``transformers.EsmForMaskedLM`` and exposes the ``parity.Forward`` contract:
``forward(native_ids) -> {"hidden": (B, T, H), "logits": (B, T, V)}``.

``transformers`` is imported lazily so the rest of the package remains ``transformers``-free.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any, Mapping

import torch

from ..experiments import her2_routes_dplm_pins as pins_lib
from ..models import dplm_policy as dplm
from . import parity

# Weight or adapter files that Transformers may prefer over (or merge with) the verified ``pytorch_model.bin``. The pins verify only
# config.json / vocab.txt / pytorch_model.bin, so any of these beside them is unpinned bytes that could silently become the reference.
_COMPETING_WEIGHT_PATTERNS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
    "adapter_config.json",
    "adapter_model.*",
)

_STORAGE_AND_AUTOCAST: dict[str, tuple[torch.dtype, torch.dtype | None]] = {
    "fp32": (torch.float32, None),
    "bf16": (torch.bfloat16, None),
    "fp16": (torch.float16, None),
    "amp_bf16": (torch.float32, torch.bfloat16),
    "amp_fp16": (torch.float32, torch.float16),
}


def resolve_dtype_mode(dtype: str) -> tuple[torch.dtype, torch.dtype | None]:
    """Map a prespecification dtype name to ``(storage_dtype, autocast_dtype)``."""
    if not isinstance(dtype, str) or dtype not in _STORAGE_AND_AUTOCAST:
        raise ValueError(f"dtype must be one of {tuple(_STORAGE_AND_AUTOCAST)}, got {dtype!r}")
    return _STORAGE_AND_AUTOCAST[dtype]


def _import_transformers():
    try:
        import transformers
        from transformers import EsmForMaskedLM
    except ImportError as error:
        raise parity.ReferenceUnavailable(
            f"transformers.EsmForMaskedLM is unavailable: {error}"
        ) from None
    return transformers, EsmForMaskedLM


def _refuse_competing_weights(directory: Path) -> None:
    """Fail closed when any unpinned weight or adapter file sits beside the pinned ``pytorch_model.bin``.

    Matching is case-insensitive (``fnmatchcase`` on the lowered name) so the answer does not depend on the filesystem's case rules.
    """
    competing = sorted(
        entry.name for entry in directory.iterdir()
        if any(fnmatch.fnmatchcase(entry.name.lower(), pattern) for pattern in _COMPETING_WEIGHT_PATTERNS)
    )
    if competing:
        raise ValueError(
            f"{directory} contains unpinned weight or adapter file(s) {competing} beside the pinned pytorch_model.bin; "
            "refusing to load, because Transformers could select them (or auto-load a PEFT adapter) instead of the verified checkpoint"
        )


def reference_identity() -> dict[str, str]:
    """Operator-declarable identity block for ``transformers.EsmForMaskedLM``."""
    transformers, _ = _import_transformers()
    return {
        "name": "transformers.EsmForMaskedLM",
        "implementation": "transformers.models.esm.modeling_esm.EsmForMaskedLM",
        "revision": f"transformers=={transformers.__version__}",
    }


class HFESMReferenceForward:
    """Callable wrapping an independently loaded ``transformers.EsmForMaskedLM``."""

    def __init__(self, model: torch.nn.Module, *, device: torch.device, autocast_dtype: torch.dtype | None,
                 identity: Mapping[str, str]):
        self.model = model
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.identity = dict(identity)

    def __call__(self, native_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        ids = native_ids.to(self.device)
        attention_mask = ids.ne(dplm.DPLM_PAD_ID).long()
        modes = [(module, module.training) for module in self.model.modules()]
        if self.autocast_dtype is None:
            context = torch.autocast(device_type=self.device.type, enabled=False)
        else:
            context = torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
        try:
            self.model.eval()
            with torch.no_grad(), context:
                outputs = self.model.esm(input_ids=ids, attention_mask=attention_mask)
                hidden = outputs.last_hidden_state
                logits = self.model.lm_head(hidden)
        finally:
            for module, flag in modes:
                module.training = flag
        return {"hidden": hidden, "logits": logits}


def load_hf_esm_reference(weights_dir: str | Path, *, pins: Mapping[str, Any], variant: str,
                          device: str = "cpu", dtype: str = "fp32") -> HFESMReferenceForward:
    """Verify pinned DPLM files and load them offline into ``transformers.EsmForMaskedLM``.

    Uses ``local_files_only=True`` after ``verify_variant_files`` succeeds, so tampered or
    missing files fail closed before ``transformers`` touches disk and no network call occurs.
    Any competing weight or adapter file beside the pinned ``pytorch_model.bin`` is refused before
    ``transformers`` is imported, and ``use_safetensors=False`` makes the resolver pick the verified ``.bin``.
    """
    pins_lib.validate_pins(pins, label="the DPLM pins")
    entry = pins_lib.variant_entry(pins, variant)
    directory = Path(weights_dir)
    pins_lib.verify_variant_files(directory, entry)
    _refuse_competing_weights(directory)
    storage_dtype, autocast_dtype = resolve_dtype_mode(dtype)
    target_device = torch.device(device)
    transformers, esm_cls = _import_transformers()
    identity = reference_identity()
    major = int(transformers.__version__.split(".", 1)[0])
    dtype_kwarg = {"dtype": storage_dtype} if major >= 5 else {"torch_dtype": storage_dtype}
    model = esm_cls.from_pretrained(
        str(directory),
        local_files_only=True,
        use_safetensors=False,
        low_cpu_mem_usage=True,
        **dtype_kwarg,
    )
    if getattr(model, "_hf_peft_config_loaded", False):
        raise ValueError("transformers auto-loaded a PEFT adapter into the base reference model")
    model = model.to(device=target_device)
    model.eval()
    return HFESMReferenceForward(
        model,
        device=target_device,
        autocast_dtype=autocast_dtype,
        identity=identity,
    )
