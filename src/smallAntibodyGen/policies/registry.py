"""The backbone registry: which pretrained backbones exist, what each one is, and how to build its policy.

``REGISTERED_BACKBONES`` is an immutable mapping of name to a frozen :class:`BackboneSpec` (metadata only), in a stable order.
:func:`list_backbones` and :func:`get_backbone_spec` read that metadata and nothing else. :func:`build_policy` resolves ONLY the
selected entry's local factory, importing it at call time, so importing this module, listing the backbones, reading a spec, or asking
for an unknown or planned entry never imports ``transformers`` or ``safetensors``, never reads a path, and never downloads anything.

Every factory is local and offline: it takes the directory of weights you already have on disk, verifies them against the project's
pins, and returns an :class:`~smallAntibodyGen.policies.base.AntibodyPolicy`.
"""
from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .base import PolicyCapabilities, ScoringMode, UnsupportedCapability

#: The token layout the DPLM backbones are scored in for Track A: one ``<eos>`` closes each chain.
TRACK_A_TOKEN_LAYOUT = "single_eos"
_PACKAGE = __package__ or "smallAntibodyGen.policies"


@dataclasses.dataclass(frozen=True)
class BackboneSpec:
    """What the registry knows about one backbone, without importing or loading it."""

    name: str
    family: str                              # ar_causal | masked_lm | masked_diffusion
    default_scoring_mode: str                # a ScoringMode value (for a planned entry: the mode it is planned to use)
    buildable: bool
    factory: str | None                      # ``"module:attribute.path"``, imported only by ``build_policy``
    required_arguments: tuple                # keyword arguments the local factory requires
    summary: str
    phase_step: str | None = None            # the Phase 3 step that owns the adapter, when that is not already landed

    def __post_init__(self):
        if self.family not in PolicyCapabilities.FAMILIES:
            raise ValueError(f"family {self.family!r} is not one of {PolicyCapabilities.FAMILIES}")
        ScoringMode(self.default_scoring_mode)                   # a ValueError for a value that is not a ScoringMode
        if self.buildable != (self.factory is not None):
            raise ValueError(f"{self.name}: a backbone is buildable exactly when it names a factory")

    def document(self) -> dict:
        return {**dataclasses.asdict(self), "required_arguments": list(self.required_arguments)}


REGISTERED_BACKBONES: Mapping[str, BackboneSpec] = MappingProxyType({spec.name: spec for spec in (
    BackboneSpec(
        name="dplm_650m", family="masked_diffusion", default_scoring_mode=ScoringMode.MASKED_PLL.value, buildable=True,
        factory=f"{_PACKAGE}.registry:build_dplm_650m", required_arguments=("weights_dir",),
        summary="DPLM 650M masked-diffusion protein LM, pinned variant dplm_650m, unconditioned, Track A single_eos layout"),
    BackboneSpec(
        name="dplm_150m", family="masked_diffusion", default_scoring_mode=ScoringMode.MASKED_PLL.value, buildable=True,
        factory=f"{_PACKAGE}.registry:build_dplm_150m", required_arguments=("weights_dir",),
        summary="DPLM 150M masked-diffusion protein LM, pinned variant dplm_150m, unconditioned, Track A single_eos layout"),
    BackboneSpec(
        name="ablang2", family="masked_lm", default_scoring_mode=ScoringMode.MASKED_PLL.value, buildable=True,
        factory=f"{_PACKAGE}.ablang2:AbLang2Policy.from_release", required_arguments=("weights_root", "package_root"),
        summary="AbLang2 paired antibody masked LM from the pinned release, unconditioned", phase_step="Phase 3 Step 1B"),
    BackboneSpec(
        name="piggen", family="ar_causal", default_scoring_mode=ScoringMode.EXACT_AR.value, buildable=True,
        factory=f"{_PACKAGE}.piggen:PIgGenPolicy.from_pretrained_dir", required_arguments=("weights_dir",),
        summary="p-IgGen autoregressive paired-antibody LM (22.1M), exact full-sequence log-likelihood", phase_step="Phase 3 Step 1C"),
    BackboneSpec(
        name="igbert", family="masked_lm", default_scoring_mode=ScoringMode.MASKED_PLL.value, buildable=False, factory=None,
        required_arguments=(), summary="IgBert paired antibody masked LM: registered as metadata only", phase_step="Phase 3 Step 2"),
)})


def list_backbones() -> tuple:
    """The registered backbone names, in the registry's stable order."""
    return tuple(REGISTERED_BACKBONES)


def get_backbone_spec(name: str) -> BackboneSpec:
    """The metadata record for ``name`` (nothing is imported or loaded). An unknown name is a ``KeyError`` listing the valid ones."""
    if not isinstance(name, str) or name not in REGISTERED_BACKBONES:
        raise KeyError(f"unknown backbone {name!r}; the registered backbones are {list(REGISTERED_BACKBONES)}")
    return REGISTERED_BACKBONES[name]


def _resolve_factory(spec: BackboneSpec):
    """Import the selected entry's factory, and only that one. A factory that is not there is reported as the missing dependency it is."""
    module_name, _, attribute = spec.factory.partition(":")
    owner = f" ({spec.phase_step})" if spec.phase_step else ""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == module_name:
            raise UnsupportedCapability(f"{spec.name}: its adapter module {module_name}{owner} is not available") from error
        raise
    target = module
    try:
        for part in attribute.split("."):
            target = getattr(target, part)
    except AttributeError as error:
        raise UnsupportedCapability(f"{spec.name}: its factory {module_name}:{attribute}{owner} is not available") from error
    return target


def build_policy(name: str, **kwargs):
    """Build the policy registered as ``name`` from LOCAL weights; ``kwargs`` go to that entry's factory unchanged.

    An unknown name is a ``KeyError`` listing the valid ones. A metadata-only entry (``igbert``) raises :class:`UnsupportedCapability`
    immediately, before any import, path access or download."""
    spec = get_backbone_spec(name)
    if not spec.buildable:
        raise UnsupportedCapability(
            f"{spec.name!r} is registered as metadata only: its adapter belongs to {spec.phase_step} and has not landed. Nothing was "
            "imported, read or downloaded.")
    return _resolve_factory(spec)(**kwargs)


# -- local factories --------------------------------------------------------------------------------------------------------------

def _default_dplm_pins_path() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "experiments" / "dplm_pins.json"


def _build_dplm(variant: str, *, weights_dir, pins_path=None, pins=None, device="cpu", lineage=None, max_positions=None,
                score_batch_size=None):
    """Verify and strictly load the pinned ``variant`` from ``weights_dir`` (that variant's own directory), wrap it unconditioned in
    the Track A ``single_eos`` layout, and return a ``DPLMPolicy`` named for the variant. The registry key fixes the variant."""
    if pins is not None and pins_path is not None:
        raise ValueError("pass the DPLM pins either as a parsed document (pins) or as a path (pins_path), not both")
    from ..experiments import her2_routes_dplm_pins as pins_lib
    from ..models import dplm_policy as dplm
    from . import dplm as adapter
    document = pins if pins is not None else pins_lib.load_pins(_default_dplm_pins_path() if pins_path is None else pins_path)
    native = dplm.load_pinned_dplm(weights_dir, pins=document, variant=variant, device=device)
    model = dplm.ConditionedDPLM(native, None, token_layout=TRACK_A_TOKEN_LAYOUT)
    return adapter.DPLMPolicy(model, name=variant, lineage=lineage, max_positions=max_positions, score_batch_size=score_batch_size)


def build_dplm_650m(**kwargs):
    """The local factory of the ``dplm_650m`` entry: :func:`_build_dplm` with the pinned ``dplm_650m`` variant."""
    return _build_dplm("dplm_650m", **kwargs)


def build_dplm_150m(**kwargs):
    """The local factory of the ``dplm_150m`` entry: :func:`_build_dplm` with the pinned ``dplm_150m`` variant."""
    return _build_dplm("dplm_150m", **kwargs)
