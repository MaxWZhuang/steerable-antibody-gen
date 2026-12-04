"""The policy boundary: what a caller may say to a model, and what a model must say back.

Names follow the project's policy-interface design (``AntibodySequence``, ``PolicyCapabilities``,
``ModelLineage``, ``ScoringMode``). Only the operations the first public runner uses are defined:

* a request is a :class:`~smallAntibodyGen.experiments.her2_routes_conditions.Condition` and is
  bound to the model's own checked condition vocabulary (``condition_vocabulary``), never to a
  caller-invented index;
* heavy and light chains are separate fields, and raw token ids exist only inside an adapter;
* every score batch is tagged with its :class:`ScoringMode` and :class:`ScoreDirection`, so a number
  cannot travel without saying what it is;
* a capability a policy does not have is declared in :class:`PolicyCapabilities` and raises
  :class:`UnsupportedCapability` -- there is no silent fallback.
"""
from __future__ import annotations

import abc
import contextlib
import enum
import hashlib
import json
import math
import pickle
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch

from ..experiments.her2_data import CANONICAL
from ..experiments.her2_routes_conditions import Condition
from ..experiments.her2_routes_serial import CHAINS
from ..experiments.her2_support_paths import atomic_open

#: Torch's out-of-memory error is a ``RuntimeError`` subclass; it must never be mistaken for a corrupt checkpoint.
_OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


class UnsupportedCapability(NotImplementedError):
    """The policy declares it does not do this. Raised instead of returning an approximation."""


class ScoringMode(str, enum.Enum):
    """How a score was formed. The three benchmark modes are the project's; ``synthetic`` is for fixtures."""

    EXACT_AR = "exact_ar"                  # exact autoregressive log-likelihood
    MASKED_PLL = "masked_pll"              # pseudo-log-likelihood: each queried site masked on its own
    DIFFUSION_ELBO = "diffusion_elbo"      # a masked-diffusion evidence lower bound
    SYNTHETIC = "synthetic"                # a fixture's own arithmetic: never evidence about a model

    @property
    def is_benchmark(self) -> bool:
        return self is not ScoringMode.SYNTHETIC


class ScoreDirection(str, enum.Enum):
    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


@dataclass(frozen=True)
class AntibodySequence:
    """One paired (or heavy-only) antibody, the sites a policy may be asked about, and the request.

    ``heavy`` and ``light`` are individually represented; ``light=None`` is a heavy-only record.
    ``edit_sites`` are ``(chain, index)`` pairs (0-based within their chain). ``edit_spans`` is part
    of the planned signature and is not yet supported by any adapter. ``condition`` is the named
    request the score is wanted under, or ``None`` for an unconditioned score.
    """

    heavy: str
    light: str | None = None
    edit_spans: tuple = ()
    edit_sites: tuple = ()
    condition: Condition | None = None

    def __post_init__(self):
        if not (isinstance(self.heavy, str) and self.heavy):
            raise ValueError("an antibody needs a nonempty heavy chain")
        if self.light is not None and not isinstance(self.light, str):
            raise ValueError("the light chain is text, or None for a heavy-only record")
        # ``""`` and ``None`` both mean "no light chain": one spelling, so that a frame digest cannot tell them apart.
        light = self.light or None
        object.__setattr__(self, "light", light)
        for label, chain in (("heavy", self.heavy), ("light", light)):
            if chain is None:
                continue
            if "|" in chain:
                raise ValueError(f"the {label} chain contains '|', which is the heavy/light boundary of identity(): "
                                 "it would let one record spoof another's identity")
            unknown = sorted(set(chain) - set(CANONICAL))
            if unknown:
                raise ValueError(f"the {label} chain has non-canonical residues {unknown}; "
                                 f"the twenty canonical letters are {CANONICAL}")
        object.__setattr__(self, "edit_sites", self._checked_sites(self.edit_sites, len(self.heavy), len(light or "")))
        object.__setattr__(self, "edit_spans", _checked_spans(self.edit_spans))
        if self.condition is not None and not isinstance(self.condition, Condition):
            raise ValueError("a request is a Condition, not an index or a string")

    @staticmethod
    def _checked_sites(sites, heavy_length, light_length):
        """``((chain, index), ...)``: known chain, in-range integer index, no duplicates, the caller's order kept."""
        if isinstance(sites, (str, bytes)) or not isinstance(sites, (list, tuple)):
            raise ValueError(f"edit_sites is a sequence of (chain, index) pairs, got {type(sites).__name__}")
        lengths, checked, seen = {CHAINS[0]: heavy_length, CHAINS[1]: light_length}, [], set()
        for site in sites:
            if isinstance(site, (str, bytes)) or not isinstance(site, (list, tuple)) or len(site) != 2:
                raise ValueError(f"an edit site is a (chain, index) pair, got {site!r}")
            chain, index = site
            if not isinstance(chain, str) or chain not in lengths:
                raise ValueError(f"edit site {site!r} names an unknown chain; the chains are {CHAINS}")
            # (``np.timedelta64`` is a NumPy integer subtype: ``(H, np.timedelta64(1, "ns"))`` would otherwise be site 1.)
            if isinstance(index, (bool, np.bool_, np.timedelta64)) or not isinstance(index, (int, np.integer)):
                raise ValueError(f"edit site {site!r} needs an integer index, not {type(index).__name__}")
            index = int(index)
            if not 0 <= index < lengths[chain]:
                raise ValueError(f"edit site {site!r} lies outside the {chain} chain, which has {lengths[chain]} residues")
            if (chain, index) in seen:
                raise ValueError(f"edit site {site!r} is a duplicate")
            seen.add((chain, index))
            checked.append((chain, index))
        return tuple(checked)

    @property
    def paired(self) -> bool:
        return bool(self.light)

    def identity(self) -> str:
        """The exact sequence identity, chain boundaries explicit: ``VH|VL`` (``VH|`` when heavy-only)."""
        return f"{self.heavy}|{self.light or ''}"

    def document(self) -> dict:
        return {"heavy": self.heavy, "light": self.light, "edit_sites": [list(s) for s in self.edit_sites],
                "edit_spans": [list(s) for s in self.edit_spans]}


@dataclass(frozen=True)
class PolicyCapabilities:
    """What a policy can do, stated outright. ``False`` is a promise that the operation raises."""

    family: str                               # ar_causal | masked_lm | masked_diffusion
    default_scoring_mode: ScoringMode
    supports_exact_logprob: bool
    supports_bf16: bool
    supports_conditions: bool
    supports_paired: bool = True
    supports_variable_length: bool = True
    supports_sampling: bool = False
    supports_representation: bool = False

    FAMILIES = ("ar_causal", "masked_lm", "masked_diffusion")

    def __post_init__(self):
        if not isinstance(self.family, str) or self.family not in self.FAMILIES:
            raise ValueError(f"family {self.family!r} is not one of {self.FAMILIES}")
        if not isinstance(self.default_scoring_mode, ScoringMode):
            raise ValueError(f"default_scoring_mode is a ScoringMode, got {self.default_scoring_mode!r}")
        for name in self.__dataclass_fields__:
            if name not in ("family", "default_scoring_mode") and type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} is True or False, got {getattr(self, name)!r}")

    def document(self) -> dict:
        return {**{k: getattr(self, k) for k in self.__dataclass_fields__ if k != "default_scoring_mode"},
                "default_scoring_mode": self.default_scoring_mode.value}


@dataclass(frozen=True)
class ModelLineage:
    """Where a policy's weights came from. ``stage`` and ``adapter_kind`` use the project's vocabulary."""

    stage: str = "base"                        # base | midtrained | sft_parent | posttrained
    adapter_kind: str = "none"                 # none | full | lora | reft
    parent_checkpoint_sha256: str | None = None
    midtraining_spec_sha256: str | None = None
    merged_from_lora: bool = False

    STAGES = ("base", "midtrained", "sft_parent", "posttrained")
    ADAPTER_KINDS = ("none", "full", "lora", "reft")

    def __post_init__(self):
        if not isinstance(self.stage, str) or self.stage not in self.STAGES:
            raise ValueError(f"stage {self.stage!r} is not one of {self.STAGES}")
        if not isinstance(self.adapter_kind, str) or self.adapter_kind not in self.ADAPTER_KINDS:
            raise ValueError(f"adapter_kind {self.adapter_kind!r} is not one of {self.ADAPTER_KINDS}")
        for name in ("parent_checkpoint_sha256", "midtraining_spec_sha256"):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)):
                raise ValueError(f"{name} is None or 64 lowercase hex digits, got {value!r}")
        if type(self.merged_from_lora) is not bool:
            raise ValueError(f"merged_from_lora is True or False, got {self.merged_from_lora!r}")

    def document(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class ScoredSequences:
    """Scores for a batch, in input order, and the only way a number leaves a policy."""

    values: tuple
    mode: ScoringMode
    direction: ScoreDirection
    detail: str = ""
    calls: int = 0                             # candidate scorings performed (the unit a call budget counts)

    def __post_init__(self):
        values = self.values
        if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, (list, tuple)):
            raise ValueError(f"scores are an ordered sequence (list or tuple), not {type(values).__name__}: a string, "
                             "mapping or set would be iterated into scores in an arbitrary or meaningless order")
        if not all(isinstance(v, float) for v in values):
            raise ValueError("scores are Python floats")
        converted = tuple(float(v) for v in values)          # ONCE: a float subclass may convert to something else
        if not all(math.isfinite(v) for v in converted):
            raise ValueError("scores are finite: a NaN or infinite score cannot be ranked or booked")
        object.__setattr__(self, "values", converted)         # an immutable tuple of built-in floats
        if type(self.calls) is not int or self.calls != len(self.values):
            raise ValueError(f"{len(self.values)} scores but {self.calls!r} scoring calls were recorded")
        if not isinstance(self.mode, ScoringMode):
            raise ValueError(f"mode is a ScoringMode, got {self.mode!r}")
        if not isinstance(self.direction, ScoreDirection):
            raise ValueError(f"direction is a ScoreDirection, got {self.direction!r}")
        if not isinstance(self.detail, str):
            raise ValueError(f"detail is text, got {type(self.detail).__name__}")

    def document(self) -> dict:
        return {"mode": self.mode.value, "direction": self.direction.value, "detail": self.detail,
                "calls": self.calls}


def _checked_spans(spans) -> tuple:
    """``edit_spans`` as ``((chain, start, stop), ...)``, the shape the policy-interface design gives
    (``tuple[tuple[Literal["H","L"], int, int], ...]``). STRUCTURE only: whether an endpoint is inclusive, and the coordinate
    system, belong to a contract that does not exist yet, and every adapter refuses a nonempty span anyway."""
    if isinstance(spans, (str, bytes)) or not isinstance(spans, (list, tuple)):
        raise ValueError(f"edit_spans is a sequence of (chain, start, stop) rows, got {type(spans).__name__}")
    checked = []
    for row in spans:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"every row of edit_spans is a (chain, start, stop) triple, got {row!r}")
        chain, start, stop = row
        if not isinstance(chain, str) or chain not in CHAINS:
            raise ValueError(f"edit_spans row {row!r} names an unknown chain; the chains are {CHAINS}")
        for endpoint in (start, stop):
            if isinstance(endpoint, (bool, np.bool_, np.timedelta64)) or not isinstance(endpoint, (int, np.integer)):
                raise ValueError(f"edit_spans row {row!r} needs two integer endpoints, got {type(endpoint).__name__}")
        checked.append((chain, int(start), int(stop)))
    return tuple(checked)


def digest(document: Any) -> str:
    """sha256 of canonical JSON: the identity function for anything a freeze has to name."""
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@contextlib.contextmanager
def inference_scope(module: torch.nn.Module) -> Iterator[None]:
    """No-grad eval inference over ``module``, with EVERY submodule's own ``training`` flag restored afterwards.

    ``module.train(flag)`` on the root would set the whole tree (a frozen child held in eval inside a training root, or the inverse,
    would be clobbered), so each flag is snapshotted and restored individually, in ``finally``, on success and on every exception.
    ``eval()`` is called INSIDE the ``try`` so that a failing ``eval()`` still restores whatever it had already changed."""
    modes = [(child, child.training) for child in module.modules()]
    try:
        module.eval()
        with torch.no_grad():
            yield
    finally:
        for child, flag in modes:
            child.training = flag


def batched_readout(rows: Sequence[Sequence[int]], triples: Sequence, residue_slots: Sequence[Sequence[int]], *, pad_id: int,
                    hidden_size: int, device, dtype, per_residue: bool,
                    forward: Callable[[torch.Tensor, "torch.Tensor | None"], torch.Tensor]):
    """The ONE statement of the representation readout, shared by every adapter that advertises ``supports_representation``.

    ``rows[i]`` is candidate ``i``'s complete, UNMASKED serialised token row (already budget-checked); ``triples[i]`` is its
    ``(family, bin, assay)`` condition triple or ``None`` for an absent request; ``residue_slots[i]`` lists the serialised positions of its
    amino-acid residues in heavy-then-light biological order (delimiters have no residue coordinate). ``forward(tokens, indices)`` maps a
    padded ``(B, T)`` token matrix and a ``(B, 3)`` index matrix (``None`` for the absent group) to ``(B, T, hidden_size)`` final states.

    Requests are grouped, never mixed in one forward: an absent request is the group with NO injection, and a named one the group with
    index triples (an all-zero triple selects real embedding rows, so it cannot stand for "no request"). Outputs are scattered back to
    input order. Pooled output is the mean over every NON-PAD serialised token (native delimiters included) of that row alone, so a row's
    value cannot depend on the longest row beside it. Per-residue output is one ``(len(VH) + len(VL), hidden_size)`` tensor per row.
    An empty batch runs no forward."""
    count = len(rows)
    if count == 0:
        return [] if per_residue else torch.zeros((0, hidden_size), device=device, dtype=dtype)
    results: list = [None] * count
    for group in ([i for i in range(count) if triples[i] is None], [i for i in range(count) if triples[i] is not None]):
        if not group:
            continue
        width = max(len(rows[i]) for i in group)
        tokens = torch.full((len(group), width), int(pad_id), dtype=torch.long)
        for position, i in enumerate(group):
            tokens[position, :len(rows[i])] = torch.tensor(list(rows[i]), dtype=torch.long)
        indices = None if triples[group[0]] is None else torch.tensor([list(triples[i]) for i in group], dtype=torch.long)
        states = forward(tokens, indices)
        if tuple(states.shape) != (len(group), width, hidden_size):
            raise ValueError(f"the readout forward returned {tuple(states.shape)}, expected {(len(group), width, hidden_size)}")
        if per_residue:
            for position, i in enumerate(group):
                results[i] = states[position, torch.as_tensor(list(residue_slots[i]), dtype=torch.long, device=states.device)]
        else:
            weights = tokens.to(states.device).ne(int(pad_id)).unsqueeze(-1).to(torch.float32)
            pooled = (states.to(torch.float32) * weights).sum(dim=1) / weights.sum(dim=1)
            for position, i in enumerate(group):
                results[i] = pooled[position].to(states.dtype)
    return results if per_residue else torch.stack(results)


class AntibodyPolicy(abc.ABC):
    """The operations the first runner consumes. More are added when a runner needs them.

    A plain ABC on purpose, never an ``nn.Module``: a concrete adapter owns an initialised module through ``.model``, and a module base
    would have to initialise PyTorch's registries before the adapter assigns it (an existing receiver omits ``super().__init__()``)."""

    name: str = "policy"

    @property
    @abc.abstractmethod
    def capabilities(self) -> PolicyCapabilities: ...

    @property
    @abc.abstractmethod
    def lineage(self) -> ModelLineage: ...

    @abc.abstractmethod
    def condition_vocabulary(self) -> Mapping[str, Any]:
        """The ordered meaning of every request the policy can be asked, from its own checked tables."""

    @abc.abstractmethod
    def score_sequences(self, seqs: Sequence[AntibodySequence], *, mode: ScoringMode | None = None) -> ScoredSequences:
        """One score per sequence, under each sequence's own ``condition``. Never reorders or drops.

        ``mode=None`` is the policy's ``capabilities.default_scoring_mode``. Callers that want the default (the audit runners) call
        ``score_sequences(seqs)`` with no keyword, so an override with the old one-argument signature keeps working; the keyword is
        only passed by a caller that names a mode. An adapter resolves it with :meth:`_resolve_scoring_mode` BEFORE it looks at the
        batch, so a bad mode is refused on an empty batch too."""

    def _resolve_scoring_mode(self, mode, supported: Sequence[ScoringMode] | None = None) -> ScoringMode:
        """``mode`` (``None`` -> the default) as a :class:`ScoringMode` this policy supports, else an exception.

        ``ScoringMode`` is a ``str`` enum, so ``"masked_pll" == ScoringMode.MASKED_PLL`` is true: the ``isinstance`` check comes FIRST,
        and a raw string is a ``ValueError`` (a number must not travel under a mode that was never named). A valid member the adapter
        does not implement is an :class:`UnsupportedCapability`, not an approximation. ``supported`` defaults to the default mode only."""
        default = self.capabilities.default_scoring_mode
        if mode is None:
            mode = default
        if not isinstance(mode, ScoringMode):
            raise ValueError(f"mode is a ScoringMode (or None for the default {default.value!r}), got {mode!r}")
        allowed = (default,) if supported is None else tuple(supported)
        if mode not in allowed:
            raise UnsupportedCapability(f"{self.name} scores in {[m.value for m in allowed]}, not {mode.value!r}")
        return mode

    @abc.abstractmethod
    def checkpoint_state(self) -> tuple[dict, dict]:
        """``(tensors, metadata)``: everything needed to rebuild this policy's behaviour."""

    @abc.abstractmethod
    def load_checkpoint_state(self, state: Mapping, meta: Mapping) -> dict:
        """Restore :meth:`checkpoint_state`. Refuses a vocabulary or identity mismatch BEFORE any copy."""

    @abc.abstractmethod
    def state_sha256(self) -> str:
        """Digest of the WHOLE effective state this policy scores with: every tensor that decides its output, base weights included.

        For an adapter model that is MORE than the adapter tensors a checkpoint writes (two adapters over different bases must not
        share a digest). Settings that are not tensors (a LoRA ``alpha``, a position budget) are not in it: the identity binds them
        separately, in ``effective_config``."""

    def weight_fingerprint(self) -> str:
        """The name a model-comparison report gives :meth:`state_sha256`. Dynamic dispatch on purpose: a class-body alias
        (``weight_fingerprint = state_sha256``) would bind THIS abstract method and every subclass override would be bypassed."""
        return self.state_sha256()

    def frozen_reference(self) -> "AntibodyPolicy":
        """A POLICY around an independent, eval-mode, non-trainable copy of this one's model (equal identity, equal scores).

        Declared, not implemented, by default: a policy that cannot clone itself says so instead of returning ``self``."""
        raise UnsupportedCapability(f"{self.name} does not implement frozen_reference()")

    def save_checkpoint(self, path: str | Path) -> None:
        """Write :meth:`checkpoint_state` with ``torch.save`` (a real serialization round trip), ATOMICALLY.

        Written to an exclusive temporary beside ``path`` and renamed over it only on success, so a save that fails
        part-way leaves an existing valid checkpoint byte-identical and never a truncated one."""
        state, meta = self.checkpoint_state()
        with atomic_open(path, "wb") as stream:
            torch.save({"state": state, "meta": meta}, stream)

    def load_checkpoint(self, source) -> dict:
        """Read a file written by :meth:`save_checkpoint` into THIS policy (tensors only: ``weights_only``).

        ``source`` is a path, or a binary file object opened for reading (read from its current position). A caller that must know
        WHICH bytes were loaded opens the file once, hashes it, rewinds and passes the same handle: no second read of the path.

        A file that cannot be decoded, or that is not a ``state``/``meta`` pair of mappings, is a ``ValueError`` raised
        before the receiver is touched. A missing or unreadable file stays the ``OSError`` it is."""
        path = getattr(source, "name", "a checkpoint stream") if hasattr(source, "read") else source
        try:
            saved = torch.load(source, map_location="cpu", weights_only=True)
        except _OUT_OF_MEMORY:
            raise                                # an exhausted device is a RuntimeError subclass, not a corrupt checkpoint
        except (EOFError, pickle.UnpicklingError, zipfile.BadZipFile, RuntimeError, ValueError, IndexError) as error:   # IndexError: a truncated pickle pops an empty stack
            # What a truncated, garbled or refused (weights_only) file raises. Everything else stays loud: a missing or
            # unreadable file is an OSError, an exhausted host a MemoryError, a bug an AssertionError; none is listed here.
            raise ValueError(f"{path} is not a readable checkpoint ({type(error).__name__}: {str(error)[:120]})") from error
        if not (isinstance(saved, Mapping) and isinstance(saved.get("state"), Mapping) and isinstance(saved.get("meta"), Mapping)):
            raise ValueError(f"{path} is not a policy checkpoint: expected a mapping holding 'state' and 'meta' mappings")
        return self.load_checkpoint_state(saved["state"], saved["meta"])

    def identity(self) -> dict:
        """What a freeze records about the model that produced a list."""
        return {"policy": self.name, "capabilities": self.capabilities.document(),
                "lineage": self.lineage.document(), "state_sha256": self.state_sha256(),
                "condition_vocabulary_sha256": digest(self.condition_vocabulary())}

    # Declared, not implemented: the first runner does not use them (the policy-interface design, items 2-5).
    def sample(self, *args, **kwargs):
        raise UnsupportedCapability(f"{self.name} does not implement sample()")

    def representation(self, seqs: Sequence[AntibodySequence], *, per_residue: bool = False):
        """Pooled ``(B, hidden)`` or per-residue ``list`` of ``(len(VH) + len(VL), hidden)`` features. Declared, not implemented, here;
        a policy that advertises ``supports_representation`` overrides it."""
        raise UnsupportedCapability(f"{self.name} does not implement representation()")
