"""The AbLang2 adapter: the pinned native masked language model behind the policy boundary.

Callers hand over :class:`~smallAntibodyGen.policies.base.AntibodySequence` objects. Native token ids (start 0, pad 21, end 22,
mask 23, separator 25), the residue-to-id table, query slots, the condition tables and the position budget stay in this file and in
:mod:`smallAntibodyGen.models.ablang2_policy`.

Score: for each edit site of a candidate, mask THAT site only, leave every other residue of the paired sequence (the other edit
sites included) visible, and take the log probability of the candidate's own residue, renormalised over the twenty canonical residues
(a special token with a large logit must not move a score); sum over the edit sites. That is a pseudo log-likelihood restricted to
the edit sites (``ScoringMode.MASKED_PLL``). Higher is better. A request is optional: an UNCONDITIONED model (a pretrained antibody
language model has no condition tables) scores with ``condition=None`` and refuses a named request.

Representation: the complete UNMASKED sequence, read where the released model's own head reads it: the input of ``native.AbHead``,
i.e. AFTER ``layer_norm_after_encoder_blocks``. (``ConditionedAbLang2.representation`` is the earlier, pre-normalisation last-block
state, kept for its own callers.) Pooled output averages every non-pad serialised token, delimiters included; per-residue output
gathers the amino-acid positions only, heavy chain then light chain.

Rotary caches. The installed rotary implementation writes non-persistent ``cached_freqs`` (and a valid-length counter) during an
ordinary forward. Hashing them would make a cold model change identity on its first audit pass, so identity binds the semantic
buffers and the rotary SETTINGS and excludes every derived cache; every policy inference operation (and every weight restore) first
invalidates the cached lengths, so a stale cache can never decide a result.
"""
from __future__ import annotations

import json
import math
import re
from typing import Mapping, Sequence

import torch

from ..experiments import her2_routes_serial as serial
from ..experiments.her2_data import CANONICAL
from ..experiments.her2_routes_serial import Construct
from ..models import ablang2_policy as ab
from ..models.dplm_policy import _positive_int, state_tensors_digest
from .base import (
    AntibodyPolicy, AntibodySequence, ModelLineage, PolicyCapabilities, ScoreDirection, ScoredSequences, ScoringMode,
    UnsupportedCapability, batched_readout, digest, inference_scope,
)


# -- derived rotary caches ---------------------------------------------------------------------------------------------------------------

def _is_derived_cache(name: str) -> bool:
    """A buffer or attribute the rotary implementation DERIVES during a forward (``cached_freqs``, ``cached_freqs_seq_len``, ...)."""
    return name.rsplit(".", 1)[-1].startswith("cached_")


def _is_rotary(module: torch.nn.Module) -> bool:
    return "rotary" in type(module).__name__.lower() or hasattr(module, "cached_freqs")


_invalidate_rotary_caches = ab._invalidate_rotary_caches


_SYNTHETIC_ABLANG_NS = re.compile(r"^_smallantibodygen_ablang2_[0-9a-f]{64}(?=\.|$)")


def _logical_type_name(module: torch.nn.Module) -> str:
    """Path-independent ``module.qualname``: normalizes the private install-path import namespace back to ``ablang2``
    so the same pinned release produces identical ``effective_config_sha256`` across machines and mount paths."""
    mod = _SYNTHETIC_ABLANG_NS.sub("ablang2", type(module).__module__)
    return f"{mod}.{type(module).__qualname__}"


def _attr_value(value):
    """JSON-safe scalar or flat scalar tuple for live module attributes, else None to skip."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _scalar(value)
    if isinstance(value, tuple) and all(v is None or isinstance(v, (bool, int, float, str)) for v in value):
        return [_scalar(v) if isinstance(v, float) else v for v in value]
    return None


def _module_attrs(module: torch.nn.Module) -> dict:
    """Public scalar/tuple attributes of a live module, excluding derived rotary caches and transient training state."""
    attrs = {}
    for key, value in sorted(vars(module).items()):
        if key.startswith("_") or key == "training" or _is_derived_cache(key):
            continue
        encoded = _attr_value(value)
        if encoded is not None or value is None:
            attrs[key] = encoded
    return attrs


def _scalar(value):
    """A JSON-safe scalar for the identity: finite numbers stay numbers, anything else is named by its ``repr``."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def _plain(value):
    """``value`` as plain JSON data (detached from the live object), or a ``ValueError`` naming what could not be bound."""
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"the effective configuration must be finite JSON data: {error}") from None


def _unwrapped(block):
    """The encoder block beneath an activation-checkpoint wrapper (which keeps the native state_dict namespace)."""
    return getattr(block, "_checkpoint_wrapped_module", block)


def _executed_trunk(model: ab.ConditionedAbLang2) -> dict:
    """What the trunk that actually RUNS says about itself, read from the live modules and checked against what was declared.

    A value the module does not expose is recorded as ``None`` (never invented); a value it exposes that disagrees with the
    declaration (hyperparameters, or the tokenizer constants this adapter serialises with) is a ``ValueError``: the identity would
    otherwise describe a configuration the scorer does not read."""
    native, declared = model.native, model.hyperparameters
    representation = getattr(native, "AbRep", None)
    embedding = getattr(representation, "aa_embed_layer", None)

    def checked(label, found, expected):
        found = {key: int(value) for key, value in found.items() if value is not None}
        for key, value in found.items():
            if value != int(expected):
                raise ValueError(f"the live {label} id {key}={value} disagrees with the declared {int(expected)}: the serialisation "
                                 "this adapter writes would not be the one the trunk reads")
        return found

    pad = checked("pad", {"AbRep.padding_tkn": getattr(representation, "padding_tkn", None),
                          "AbRep.aa_embed_layer.padding_idx": getattr(embedding, "padding_idx", None)}, serial.ABLANG_PAD_ID)
    mask = checked("mask", {"AbRep.mask_tkn": getattr(representation, "mask_tkn", None)}, serial.ABLANG_MASK_ID)
    for key, expected in (("padding_tkn", serial.ABLANG_PAD_ID), ("mask_tkn", serial.ABLANG_MASK_ID)):
        if key in declared and int(declared[key]) != int(expected):
            raise ValueError(f"the declared {key}={declared[key]} disagrees with the serialisation's {int(expected)}")
    blocks = [_unwrapped(block) for block in getattr(representation, "encoder_blocks", [])]
    if "n_encoder_blocks" in declared and blocks and len(blocks) != int(declared["n_encoder_blocks"]):
        raise ValueError(f"the trunk runs {len(blocks)} encoder blocks and the declaration says {declared['n_encoder_blocks']}")
    layers = []
    for index, block in enumerate(blocks):
        attention = getattr(block, "multihead_attention", None)
        head_dim = getattr(attention, "head_dim", None)
        scaling = getattr(attention, "scaling", None)
        if head_dim is not None and "n_attn_heads" in declared and "hidden_embed_size" in declared \
                and int(head_dim) * int(declared["n_attn_heads"]) != int(declared["hidden_embed_size"]):
            raise ValueError(f"encoder block {index} has head_dim {head_dim}; {declared['n_attn_heads']} heads of that width do not "
                             f"make the declared hidden size {declared['hidden_embed_size']}")
        layers.append({"head_dim": None if head_dim is None else int(head_dim),
                       "query_scale": None if scaling is None else float(scaling),
                       "score_divisor": None if head_dim is None else math.sqrt(int(head_dim))})
    all_modules = [(name, module) for name, module in native.named_modules(remove_duplicate=False) if name]
    modules = {
        name: {"type": _logical_type_name(module), "attrs": _module_attrs(module)}
        for name, module in all_modules
    }
    return {"pad_ids": pad, "mask_ids": mask, "attention": layers,
            "layer_norm_eps": {name: float(module.eps) for name, module in all_modules
                               if isinstance(module, torch.nn.LayerNorm)},
            "activations": {name: _logical_type_name(module)
                            for name, module in all_modules
                            if type(module).__module__ == "torch.nn.modules.activation"
                            or name.endswith((".intermediate_layer.1", ".ff.1"))},
            "modules": modules,
            "declared_activation": declared.get("a_fn"),
            "rotary": {name: _module_attrs(module)
                       for name, module in all_modules if _is_rotary(module)}}


def _checked_lineage(given) -> ModelLineage:
    """The caller's provenance, kept as given for ``none`` / ``full``. This wrapper implements and verifies no adapter state, so a
    ``lora`` / ``reft`` claim, or a merged-from-LoRA one, is refused instead of recorded as something it cannot show."""
    lineage = ModelLineage() if given is None else given
    if not isinstance(lineage, ModelLineage):
        raise ValueError(f"lineage is a ModelLineage or None, got {type(lineage).__name__}")
    if lineage.adapter_kind in ("lora", "reft") or lineage.merged_from_lora:
        raise ValueError(f"the lineage says adapter_kind={lineage.adapter_kind!r}, merged_from_lora={lineage.merged_from_lora}, but this "
                         "wrapper has no adapter state to verify: only 'none' or 'full' can be recorded for it")
    return lineage


def _checked_budget(label: str, value):
    if value is None:
        return None
    checked = _positive_int(value)
    if checked is None:
        raise ValueError(f"{label} must be None or a positive integer (not a bool, float or text), got {value!r}")
    return checked


class AbLang2Policy(AntibodyPolicy):
    name = "ablang2"

    def __init__(self, model: ab.ConditionedAbLang2, *, name: str = "ablang2", lineage: ModelLineage | None = None,
                 max_positions: int | None = None, score_batch_size: int | None = None):
        if not isinstance(model, ab.ConditionedAbLang2):
            raise ValueError(f"an AbLang2 policy wraps a ConditionedAbLang2, got {type(model).__name__}")
        if not (isinstance(name, str) and name):
            raise ValueError(f"name is nonempty text, got {name!r}")
        self.model = model
        self.name = name
        self._lineage = _checked_lineage(lineage)
        #: The release declares no architectural position limit (``hparams.json`` has none), so ``None`` imposes no cap: neither the
        #: pointer table nor a rotary cache is a sequence limit. A caller may set a budget; equality with it succeeds.
        self.max_positions = _checked_budget("max_positions", max_positions)
        #: At most this many edit-site views go through the model in one forward (``None``: all of a candidate's at once).
        self.score_batch_size = _checked_budget("score_batch_size", score_batch_size)

    @classmethod
    def from_release(cls, weights_root, condition_spec=None, *, package_root, device="cpu", pointer_positions=512,
                     activation_checkpointing=False, name="ablang2", lineage=None, max_positions=None,
                     score_batch_size=None) -> "AbLang2Policy":
        """Strict-load the pinned release (through :meth:`ConditionedAbLang2.from_release`) and wrap it. ``condition_spec=None`` is the
        unconditioned model. The cheap arguments are checked BEFORE the weights are read."""
        _checked_lineage(lineage), _checked_budget("max_positions", max_positions), _checked_budget("score_batch_size", score_batch_size)
        model = ab.ConditionedAbLang2.from_release(
            weights_root, condition_spec, package_root=package_root, device=device, pointer_positions=pointer_positions,
            activation_checkpointing=activation_checkpointing)
        return cls(model, name=name, lineage=lineage, max_positions=max_positions, score_batch_size=score_batch_size)

    # -- declared properties ------------------------------------------------------------------
    @property
    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            family="masked_lm", default_scoring_mode=ScoringMode.MASKED_PLL, supports_exact_logprob=False, supports_bf16=False,
            supports_conditions=bool(self.model.use_conditions), supports_paired=True, supports_variable_length=True,
            supports_sampling=False, supports_representation=True)

    @property
    def lineage(self) -> ModelLineage:
        return self._lineage

    def condition_vocabulary(self) -> Mapping:
        return self.model.condition_vocabulary()

    # -- identity -----------------------------------------------------------------------------------
    def state_sha256(self) -> str:
        """The FULL live persistent state: the trunk, both named tied entries, the pointer table and every condition table. The release
        file digest is base provenance (``effective_config``), not a stand-in for it."""
        return state_tensors_digest(self.model.state_dict())

    def effective_config(self) -> dict:
        """Everything OTHER than the tensors that decides what this policy scores or reads out, from the LIVE model (never a recipe).

        Excluded on purpose: the name, the device, ``score_batch_size`` (a chunk size), transient training flags, hook ids and every
        derived rotary cache (contents and counters), none of which changes a score."""
        model = self.model
        tie = ab._declared_tie(model.native)                      # a broken tie is refused here, not described
        state = model.state_dict()
        scratch = {name: buffer for name, buffer in model.named_buffers() if name not in state and not _is_derived_cache(name)}
        record = model.load_record
        return _plain({
            "base_identity": model.checkpoint_identity(),
            "native_source_sha256": record.get("native_source_sha256"),
            "hyperparameters": dict(model.hyperparameters),
            "hyperparameter_mapping": record.get("mapping"),
            "native_layout": {"paired": "<start> VH <end> <sep> <start> VL <end>", "heavy_only": "<start> VH <end> <sep>",
                              "roles": {"start": serial.ABLANG_START_ID, "pad": serial.ABLANG_PAD_ID, "end": serial.ABLANG_END_ID,
                                        "mask": serial.ABLANG_MASK_ID, "unknown": serial.ABLANG_UNKNOWN_ID, "sep": serial.ABLANG_SEP_ID}},
            "residue_table": {"ids": dict(serial.ABLANG_RESIDUE_IDS), "canonical_order": list(CANONICAL)},
            "canonical_ids_live": [int(value) for value in model._canonical_ids.tolist()],
            "max_positions": self.max_positions,
            "conditions": {"enabled": bool(model.use_conditions), "injection_hook_attached": model.conditioning_hook_attached()},
            "pointer": {"positions": int(model._native_factory["pointer_positions"]), "enabled": bool(model.use_pointer)},
            "activation_checkpointing": bool(model.activation_checkpointing),
            "output_projection_tied": tie is not None,
            "scoring": {"mode": ScoringMode.MASKED_PLL.value,
                        "rule": "sum over edit sites of the float32 log-softmax over the twenty canonical residues at the masked slot"},
            "representation": {"capture": "input of native.AbHead (after layer_norm_after_encoder_blocks), complete unmasked sequence",
                               "pooled": "mean over every non-pad serialised token, delimiters included",
                               "per_residue": "amino-acid positions only, heavy then light"},
            "trunk": _executed_trunk(model),
            "buffers_sha256": state_tensors_digest(scratch)})

    def identity(self) -> dict:
        """The base identity (which includes the FULL state digest) plus the digest of the effective config, from ONE config snapshot.

        It is the identity of the model and its configuration under the execution conditions a report records (device, autocast,
        precision). A score or representation call leaves it unchanged."""
        config = self.effective_config()
        return {**super().identity(), "effective_config": config, "effective_config_sha256": digest(config)}

    # -- requests ---------------------------------------------------------------------------------
    def _condition_triple(self, seq: AntibodySequence):
        if seq.condition is None:
            return None
        if not self.model.use_conditions:
            raise UnsupportedCapability(f"{self.name} is unconditioned and cannot answer the request {seq.condition!r}")
        if not self.model.conditioning_hook_attached():
            raise ValueError(
                f"{self.name} has a detached condition-injection hook and cannot answer the named request {seq.condition!r}"
            )
        return self.model.condition_spec.encode(seq.condition)           # refuses an unenrolled assay

    # -- scoring ------------------------------------------------------------------------------------
    def _construct(self, seq: AntibodySequence) -> Construct:
        if seq.edit_spans:
            raise UnsupportedCapability(f"{self.name} scores edit_sites; edit_spans are not supported yet")
        if not seq.edit_sites:
            raise ValueError("a masked score needs at least one edit site; this sequence names none")
        return Construct(heavy=seq.heavy, light=seq.light or "", sites=seq.edit_sites, source="policy", record_id=seq.identity())

    def _prepare(self, seq: AntibodySequence):
        """Everything about one candidate that can be refused, refused BEFORE any forward: its sites and spans, its request, and the
        position budget of every one of its edit-site views. Returns ``(views, condition triple)``."""
        construct = self._construct(seq)
        triple = self._condition_triple(seq)
        views = [serial.ablang_serialization(construct, masked_sites=(site,), order=(site,), max_positions=self.max_positions)
                 for site in construct.sites]
        return views, triple

    def _score_prepared(self, views, triple) -> float:
        total, size = 0.0, self.score_batch_size or len(views)
        for start in range(0, len(views), size):
            chunk = views[start:start + size]
            tokens = torch.tensor([view.tokens for view in chunk], dtype=torch.long)
            indices = None if triple is None else torch.tensor([triple] * len(chunk), dtype=torch.long)
            log_probs = self.model.canonical_log_probs(tokens, [[view.query_slots[0]] for view in chunk], condition_indices=indices)
            rows = torch.arange(len(chunk), device=log_probs.device)
            targets = torch.as_tensor([view.targets[0] for view in chunk], dtype=torch.long, device=log_probs.device)
            total += float(log_probs[rows, 0, targets].sum())
        return total

    def score_sequences(self, seqs: Sequence[AntibodySequence], *, mode: ScoringMode | None = None) -> ScoredSequences:
        # The mode is judged before the batch is even read, so a bad one is refused on an empty batch too.
        self._resolve_scoring_mode(mode, supported=(ScoringMode.MASKED_PLL,))
        seqs = list(seqs)                                                 # materialised ONCE, before the first forward
        prepared = [self._prepare(seq) for seq in seqs]                   # every refusal happens here: no forward has run yet
        with inference_scope(self.model):
            _invalidate_rotary_caches(self.model)
            values = tuple(self._score_prepared(*item) for item in prepared)
        return ScoredSequences(
            values=values, mode=ScoringMode.MASKED_PLL, direction=ScoreDirection.HIGHER_IS_BETTER, calls=len(values),
            detail="sum over edit sites of the single-site canonical masked log probability: log p(candidate residue | rest of the "
                   "paired sequence, that site masked), renormalised over the twenty canonical residues, under the request's condition")

    # -- representation ---------------------------------------------------------------------------
    def _prepare_representation(self, seq: AntibodySequence):
        """Spans, the request and the position budget, refused BEFORE any forward. Returns ``(native row, triple, residue slots)``;
        the row is the complete UNMASKED sequence and ``seq.edit_sites`` is ignored (a site masks nothing here)."""
        if seq.edit_spans:
            raise UnsupportedCapability(f"{self.name} reads whole sequences; edit_spans are not supported yet")
        triple = self._condition_triple(seq)
        heavy, light = seq.heavy, seq.light or ""
        residues = tuple((serial.HEAVY, i) for i in range(len(heavy))) + tuple((serial.LIGHT, j) for j in range(len(light)))
        construct = Construct(heavy=heavy, light=light, sites=residues, source="policy", record_id=seq.identity())
        row = serial.ablang_token_ids(construct, masked_sites=())
        if self.max_positions is not None and len(row) > self.max_positions:
            raise ValueError(f"The serialised construct needs {len(row)} positions, budget {self.max_positions}")
        positions = serial.ablang_positions(construct)
        return row, triple, [positions[site] for site in residues]

    def representation(self, seqs: Sequence[AntibodySequence], *, per_residue: bool = False):
        """The head input of the complete unmasked sequence.

        ``per_residue=False``: ``(B, hidden_size)`` on the model's device, the mean over every non-pad serialised token (the native
        delimiters included) of each row alone. ``per_residue=True``: a list of ``B`` tensors, each ``(len(VH) + len(VL),
        hidden_size)``, amino-acid positions only, heavy chain then light chain. An empty batch is ``(0, hidden_size)`` or ``[]`` and
        runs no forward. A mixed batch groups absent requests apart from named ones and returns every row in input order. No
        gradient, eval mode, every module's own training flag restored afterwards."""
        if type(per_residue) is not bool:
            raise ValueError(f"per_residue is True or False, got {per_residue!r}")
        seqs = list(seqs)
        prepared = [self._prepare_representation(seq) for seq in seqs]    # every refusal happens here: no forward has run yet
        model = self.model
        table = model.condition_family.weight
        with inference_scope(model):
            _invalidate_rotary_caches(model)
            return batched_readout(
                [item[0] for item in prepared], [item[1] for item in prepared], [item[2] for item in prepared],
                pad_id=serial.ABLANG_PAD_ID, hidden_size=int(model.hyperparameters["hidden_embed_size"]), device=table.device,
                dtype=table.dtype, per_residue=per_residue,
                forward=lambda tokens, indices: model.head_input_states(tokens, condition_indices=indices))

    # -- reference ----------------------------------------------------------------------------------
    def frozen_reference(self) -> "AbLang2Policy":
        """A policy around the model's own :meth:`frozen_reference`: eval mode, no gradients, its own copy of the condition hook and
        tables, the tied projection still ONE object, with this policy's name, lineage, position budget and chunk size."""
        return AbLang2Policy(self.model.frozen_reference(), name=self.name, lineage=self._lineage,
                             max_positions=self.max_positions, score_batch_size=self.score_batch_size)

    # -- checkpoints ----------------------------------------------------------------------------------
    def checkpoint_state(self):
        return self.model.checkpoint_state()

    def load_checkpoint_state(self, state, meta):
        """An inference load: the training-time dropout may differ, the base identity and the condition vocabulary may not. Every
        refusal precedes the first copy; the commit is all-or-nothing. The rotary cache lengths are invalidated afterwards (on success
        AND on a rolled-back failure), because a cache computed under other weights must never decide a result."""
        try:
            return self.model.load_checkpoint_state(state, meta, for_inference=True)
        finally:
            _invalidate_rotary_caches(self.model)
