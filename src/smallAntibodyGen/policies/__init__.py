"""Pluggable antibody policies behind one interface.

Only what the first public runner exercises exists here; every other capability a policy lacks is
declared, not omitted, so extending the benchmark does not require another rename.

The p-IgGen adapter and the backbone registry are exported LAZILY (PEP 562): importing this package never imports them, and neither
they nor the eager exports ever import ``transformers`` or ``safetensors`` at import time.
"""
from .base import (  # noqa: F401
    AntibodyPolicy, AntibodySequence, ModelLineage, PolicyCapabilities, ScoreDirection, ScoredSequences,
    ScoringMode, UnsupportedCapability,
)
from .ablang2 import AbLang2Policy  # noqa: F401
from .dplm import DPLMPolicy  # noqa: F401

#: Lazy export name -> the submodule that defines it.
_LAZY_EXPORTS = {
    "PIgGenPolicy": "piggen", "load_pinned_piggen": "piggen",
    "REGISTERED_BACKBONES": "registry", "list_backbones": "registry", "get_backbone_spec": "registry", "build_policy": "registry",
}


def __getattr__(name):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    value = getattr(importlib.import_module(f".{module_name}", __name__), name)
    globals()[name] = value                      # resolved once; later lookups never reach this function
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
