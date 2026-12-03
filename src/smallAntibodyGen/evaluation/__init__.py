"""Frozen-input evaluation: judge what training CHANGES, not what a run reports.

Every number in this package is produced by scoring a checkpoint against a
**frozen artifact** -- corrupted inputs, labels, masks and donor assignments
materialized once and saved to disk. Scoring never regenerates a mask. Two
checkpoints compared through this package are therefore compared on byte
identical inputs, and a comparison stays reproducible across later changes to
the collator, which re-seeding alone would not survive.

See `frozen_inputs` for the artifact and its invariants.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# The frozen-input exports are LAZY: ``frozen_inputs`` imports torch, and the portfolio custody tools in this package
# (``portfolio``, ``contrasts``) are pure Python that must run where torch is not installed. Importing the package
# therefore imports nothing; the first use of an export (or of ``evaluation.frozen_inputs``) imports its module.
__all__ = [
    "ABSENT_CHAIN_REMOVED",
    "ABSENT_SYNTHETIC_FILLER",
    "CONDITIONS",
    "DIRECTIONS",
    "FROZEN_SCHEMA",
    "DonorPolicy",
    "EmptyProbeError",
    "ExclusionLedger",
    "FrozenCase",
    "FrozenInputsError",
    "PositionDriftError",
    "build_frozen_benchmark",
    "derive_artifact_id",
    "load_frozen",
    "save_frozen",
    "semantic_digest",
    "tensor_digest",
    "verify_frozen",
]

if TYPE_CHECKING:            # static analysis and IDEs still see the names; nothing here runs at import time
    from smallAntibodyGen.evaluation.frozen_inputs import (
        ABSENT_CHAIN_REMOVED,
        ABSENT_SYNTHETIC_FILLER,
        CONDITIONS,
        DIRECTIONS,
        FROZEN_SCHEMA,
        DonorPolicy,
        EmptyProbeError,
        ExclusionLedger,
        FrozenCase,
        FrozenInputsError,
        PositionDriftError,
        build_frozen_benchmark,
        derive_artifact_id,
        load_frozen,
        save_frozen,
        semantic_digest,
        tensor_digest,
        verify_frozen,
    )


def __getattr__(name):
    """Resolve an export (or the ``frozen_inputs`` submodule) on first use; anything else is an ``AttributeError``
    raised BEFORE any import, so an unknown name never costs (or needs) torch. Exports are returned as the original
    objects, not copies, and are not cached on the package, which keeps ``importlib.reload`` simple."""
    if name == "frozen_inputs":
        return importlib.import_module(".frozen_inputs", __name__)
    if name in __all__:
        return getattr(importlib.import_module(".frozen_inputs", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *__all__, "frozen_inputs"})
