"""The DPLM adapter: the conditioned masked-diffusion model behind the policy boundary.

Callers hand over :class:`~smallAntibodyGen.policies.base.AntibodySequence` objects. Everything
below that line -- native token ids, mask ids, query slots, the canonical-residue table, the
position budget -- stays in this file.

Score: for each edit site of a candidate, mask THAT site only, leave every other residue of the
paired sequence (the other edit sites included) visible, and take the log probability of the
candidate's own residue under the request's condition; sum over the edit sites. That is a pseudo
log-likelihood restricted to the edit sites (``ScoringMode.MASKED_PLL``), one forward per site and a
single batch per candidate. Higher is better.

Sampling (``sample``): monotone unmasking. Every edit site starts as ``<mask>`` (nothing else is masked) and over ``steps`` forwards
``ceil(t * m / steps)`` of the ``m`` sites have been revealed after step ``t``. At each step the 20 canonical logits of every
still-masked site are transformed once (allowed residues, temperature, nucleus: ``base.canonical_categorical``); the sites to reveal
are CHOSEN first, by descending maximum transformed probability (ties to the earlier serialised position), and only then is one
residue drawn per chosen site from that same forward's distribution, all of them revealed together. A revealed or fixed token is never
re-masked or changed. No probability is returned: ``log_probs`` and ``proposal_log_probs`` are ``None`` because this decoder has no
exact sequence likelihood (its pseudo log-likelihood is a different quantity and is not computed here).

Representation: the complete UNMASKED sequence in the model's own token layout, the final hidden states of the native trunk, pooled
over every non-pad serialised token (``per_residue=False``) or gathered at the amino-acid positions in heavy-then-light order
(``per_residue=True``). Edit sites are ignored (they do not mask anything); edit spans are refused.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Mapping, Sequence

import torch

from ..experiments import her2_routes_serial as serial
from ..experiments.her2_routes_serial import Construct
from ..models import dplm_policy as dplm
from .base import (
    AntibodyPolicy, AntibodySequence, ModelLineage, PolicyCapabilities, SampledSequences, ScoreDirection, ScoredSequences,
    ScoringMode, UnsupportedCapability, allowed_mask, batched_readout, canonical_categorical, checked_sample_request, digest,
    draw_categorical, inference_scope, require_preserved, sampling_generator, substitute_sites,
)

SAMPLING_METHOD = "dplm_monotone_unmask/v1"


def _site_log_probs(logits: torch.Tensor, slots, targets, canonical: torch.Tensor) -> torch.Tensor:
    """``log p(target | row)`` at one slot per row, over the twenty canonical residues: shape ``(rows,)``.

    Every index tensor is created ON ``logits.device``. torch silently accepts CPU indices against an accelerator tensor, which
    is why a CPU ``arange`` here goes unnoticed: it is a hidden host-to-device copy (and a synchronisation) per call.
    ``canonical`` is the model's own buffer of canonical native ids, already on that device."""
    device = logits.device
    rows = torch.arange(len(slots), device=device)
    at_slot = logits[rows, torch.as_tensor(slots, dtype=torch.long, device=device)][:, canonical]
    return torch.log_softmax(at_slot.float(), dim=-1)[rows, torch.as_tensor(targets, dtype=torch.long, device=device)]


def _require_adapters_declared(model: dplm.ConditionedDPLM) -> None:
    """The wrapper's LoRA declaration must match the trunk it runs. Two wrappers can share one ``NativeDPLM``; attaching adapters through
    one changes what the other scores, in place, while its own identity says it has none. Refusing is cheaper than copying a 650M trunk."""
    present = bool(model.native.lora_modules())
    if present != bool(model.is_lora):
        raise ValueError(f"this wrapper declares {'a LoRA adapter' if model.is_lora else 'no LoRA adapter'}, but its trunk carries "
                         f"{'adapters' if present else 'no adapters'}: the trunk is shared with another wrapper, which attached or removed adapters in place")


def _resolve_lineage(model: dplm.ConditionedDPLM, given: ModelLineage | None, merged: bool | None = None) -> ModelLineage:
    """The lineage the model's CURRENT state supports, checked against what the caller said.

    A LoRA model is ``lora``; a loaded merged export is ``full`` + ``merged_from_lora``. A model with neither cannot say whether its
    weights are an untuned base (``none``) or a full fine-tune (``full``): that is the caller's provenance and is kept. A caller
    claim the model contradicts is an error, not something to overwrite. ``stage``, ``parent_checkpoint_sha256`` and
    ``midtraining_spec_sha256`` are provenance the model cannot know and always come from the caller."""
    given = given or ModelLineage()
    if merged is None:
        merged = (model.export_record or {}).get("merge_status") == "merged"
    if model.is_lora:
        if given.adapter_kind in ("full", "reft") or given.merged_from_lora:
            raise ValueError(f"the lineage says adapter_kind={given.adapter_kind!r}, merged_from_lora={given.merged_from_lora}, but the model "
                             "carries a live LoRA adapter")
        kind, merged_from_lora = "lora", False
    elif merged:
        if given.adapter_kind in ("lora", "reft"):
            raise ValueError(f"the lineage says adapter_kind={given.adapter_kind!r}, but the model holds a merged export (no live adapter)")
        kind, merged_from_lora = "full", True
    else:
        if given.adapter_kind in ("lora", "reft") or given.merged_from_lora:
            raise ValueError(f"the lineage says adapter_kind={given.adapter_kind!r}, merged_from_lora={given.merged_from_lora}, but the "
                             "model has no adapter and holds no merged export")
        kind, merged_from_lora = given.adapter_kind, False
    return dataclasses.replace(given, adapter_kind=kind, merged_from_lora=merged_from_lora)


class DPLMPolicy(AntibodyPolicy):
    name = "dplm"

    def __init__(self, model: dplm.ConditionedDPLM, *, name: str | None = None,
                 lineage: ModelLineage | None = None, max_positions: int | None = None,
                 score_batch_size: int | None = None):
        self.model = model
        if name is not None:
            self.name = name
        self._given_lineage = lineage
        _resolve_lineage(model, lineage)                   # a lineage the model contradicts is refused at construction
        #: The encoder's supported length, passed to every serialisation: nothing is silently truncated. A caller may only
        #: TIGHTEN it: a larger budget would let a sequence through that the position embedding cannot hold.
        limit = int(model.config.max_position_embeddings)
        if max_positions is None:
            self.max_positions = limit
        else:
            budget = dplm._positive_int(max_positions)
            if budget is None:
                raise ValueError(f"max_positions must be a positive integer (not a bool, float or text), got {max_positions!r}")
            if budget > limit:
                raise ValueError(f"max_positions {budget} is more than the encoder's {limit} positions: a caller may only tighten it")
            self.max_positions = budget
        #: At most this many edit-site views go through the model in one forward (``None``: all of a candidate's at once).
        self.score_batch_size = None
        if score_batch_size is not None:
            self.score_batch_size = dplm._positive_int(score_batch_size)
            if self.score_batch_size is None:
                raise ValueError(f"score_batch_size must be a positive integer (not a bool, float or text), got {score_batch_size!r}")

    # -- declared properties ------------------------------------------------------------------
    @property
    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            family="masked_diffusion", default_scoring_mode=ScoringMode.MASKED_PLL,
            supports_exact_logprob=False, supports_bf16=False, supports_conditions=bool(self.model.use_conditions),
            supports_sampling=True, supports_representation=True)

    @property
    def lineage(self) -> ModelLineage:
        return _resolve_lineage(self.model, self._given_lineage)               # live: a loaded merged export is reflected at once

    @property
    def token_layout(self) -> str:
        """The native token layout this policy scores in: the model's own (one source of truth, never a second setting)."""
        return self.model.token_layout

    def effective_config(self) -> dict:
        """Everything OTHER than the tensors that decides what this policy scores, read from the live model (never from a recipe).

        Dataclass settings go through ``dataclasses.asdict`` so a field added later cannot be forgotten (a test pins that every field
        reaches the identity); the LoRA block is read from the modules that actually run (rank, cached scaling, dropout, enabled
        flag, wrapped paths); the backbone config and the non-persistent buffers (absent from ``state_dict``) are hashed. Runtime
        knobs that change no score (``score_batch_size``, the device, a name) are deliberately absent."""
        model = self.model
        _require_adapters_declared(model)
        if model.native.config != model.config:
            raise ValueError("the executed encoder config (model.native.config) differs from the declared one (model.config): the identity "
                             "would describe a configuration the scorer does not read")
        state = model.state_dict()
        scratch = {name: buffer for name, buffer in model.named_buffers() if name not in state}
        lora = None
        if model.is_lora:
            settings = dataclasses.asdict(model.lora_settings)
            live = {name: [int(layer.lora_A.shape[0]), float(layer.lora_scaling), float(layer.lora_dropout.p), bool(layer.lora_enabled)]
                    for name, layer in model.native.lora_modules().items()}
            consistent = all(rank == settings["rank"] and math.isclose(scaling, settings["alpha"] / settings["rank"], rel_tol=1e-9)
                             and math.isclose(p, settings["dropout"], rel_tol=1e-9, abs_tol=1e-12) for rank, scaling, p, _ in live.values())
            lora = {"settings": settings, "modules": len(live), "live_sha256": digest(live), "consistent": consistent}
        return {"base_identity": copy.deepcopy(model.base_identity),
                "backbone_config_sha256": digest(dataclasses.asdict(model.native.config)),
                "token_dropout_mask_ratio_train": dplm.TOKEN_DROPOUT_MASK_RATIO_TRAIN,
                "layer_norm_eps_sha256": digest({name: float(module.eps) for name, module in model.named_modules()
                                                 if isinstance(module, torch.nn.LayerNorm)}),
                "residue_table_sha256": digest({"residues": dict(dplm.DPLM_RESIDUE_IDS), "canonical": list(dplm.DPLM_CANONICAL_IDS),
                                                "residue_order": [list(dplm.CANONICAL), list(serial.CANONICAL)]}),
                "token_roles_sha256": digest({"cls": dplm.DPLM_CLS_ID, "pad": dplm.DPLM_PAD_ID, "eos": dplm.DPLM_EOS_ID,
                                              "mask": dplm.DPLM_MASK_ID}),
                "lora": lora, "diffusion": dataclasses.asdict(model.diffusion), "conditions": {"enabled": bool(model.use_conditions)},
                "max_positions": self.max_positions, "token_layout": self.token_layout,
                "buffers_sha256": dplm.state_tensors_digest(scratch)}

    def identity(self) -> dict:
        """The base identity (which includes the FULL state digest) plus the token layout and the digest of the effective config.

        It is the identity of the model and its configuration under the execution conditions a report records (device, autocast,
        precision): ambient autocast, or a different ``score_batch_size``, can move a score by rounding without changing it."""
        config = self.effective_config()
        return {**super().identity(), "token_layout": self.token_layout, "effective_config": config,
                "effective_config_sha256": digest(config)}

    def condition_vocabulary(self) -> Mapping:
        return self.model.condition_vocabulary()

    # -- scoring --------------------------------------------------------------------------------
    def _condition_triple(self, seq: AntibodySequence):
        if seq.condition is None:
            return None
        if not self.model.use_conditions:
            raise UnsupportedCapability(f"{self.name} is unconditioned and cannot answer the request {seq.condition!r}")
        return self.model.condition_spec.encode(seq.condition)           # refuses an unenrolled assay

    def _construct(self, seq: AntibodySequence) -> Construct:
        if seq.edit_spans:
            raise UnsupportedCapability(f"{self.name} scores edit_sites; edit_spans are not supported yet")
        if not seq.edit_sites:
            raise ValueError("a masked score needs at least one edit site; this sequence names none")
        return Construct(heavy=seq.heavy, light=seq.light or "", sites=seq.edit_sites, source="policy",
                         record_id=seq.identity())

    def _prepare(self, seq: AntibodySequence):
        """Everything about one candidate that can be refused, refused BEFORE any forward: its sites and spans, its request, and
        the position budget of every one of its edit-site views. Returns ``(views, condition triple)``."""
        construct = self._construct(seq)
        triple = self._condition_triple(seq)
        views = [dplm.dplm_serialization(construct, token_layout=self.token_layout, masked_sites=(site,), order=(site,),
                                         max_positions=self.max_positions) for site in construct.sites]
        return views, triple

    @torch.no_grad()
    def _score_prepared(self, views, triple) -> float:
        total, size = 0.0, self.score_batch_size or len(views)
        for start in range(0, len(views), size):
            chunk = views[start:start + size]
            tokens = torch.tensor([view.tokens for view in chunk], dtype=torch.long)
            indices = None if triple is None else torch.tensor([triple] * len(chunk), dtype=torch.long)
            logits = self.model.logits_native_ids(tokens, condition_indices=indices)
            total += float(_site_log_probs(logits, [view.query_slots[0] for view in chunk], [view.targets[0] for view in chunk],
                                           self.model._canonical_native).sum())
        return total

    def score_sequences(self, seqs: Sequence[AntibodySequence], *, mode: ScoringMode | None = None) -> ScoredSequences:
        # The mode is judged before the batch is even read, so a bad one is refused on an empty batch too. This adapter's only mode is
        # the masked pseudo log-likelihood.
        self._resolve_scoring_mode(mode, supported=(ScoringMode.MASKED_PLL,))
        seqs = list(seqs)
        _require_adapters_declared(self.model)
        prepared = [self._prepare(seq) for seq in seqs]                   # every refusal happens here: no forward has run yet
        # Eval for the duration, and EVERY module's own flag restored afterwards: ``train(flag)`` on the root would set the
        # whole tree (a frozen child held in eval inside a training root, or the inverse, would be clobbered).
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()                                             # INSIDE the scope: a failing eval() restores what it changed
            values = tuple(self._score_prepared(*item) for item in prepared)
        finally:
            for module, flag in modes:
                module.training = flag
        return ScoredSequences(
            values=values, mode=ScoringMode.MASKED_PLL, direction=ScoreDirection.HIGHER_IS_BETTER, calls=len(values),
            detail="sum over edit sites of log p(candidate residue | rest of the paired sequence, that site masked), "
                   "under the request's condition")

    # -- sampling -------------------------------------------------------------------------------
    def sample(self, template: AntibodySequence, *, n_samples: int = 1, temperature: float = 1.0, top_p: float = 1.0,
               seed: "int | torch.Generator | None" = None, steps: int | None = None,
               allowed_residues_by_site: dict | None = None, batch_size: int = 32) -> SampledSequences:
        """``n_samples`` monotone-unmasking draws of the residues at ``template.edit_sites``; every other residue is the template's.

        ``steps`` is the number of forwards, ``1 <= steps <= len(template.edit_sites)`` (``None``: one site per forward). After step
        ``t``, ``ceil(t * m / steps)`` sites are revealed. Within a step the sites to reveal are chosen first (largest maximum
        transformed probability, ties to the earlier serialised position) and then drawn independently from that forward's
        distributions, all revealed together; nothing already revealed is changed. The template's ``condition`` is answered as in
        scoring: ``None`` passes no condition indices (never an all-zero triple). No probability is returned. ``batch_size`` bounds
        every forward pass. An integer ``seed`` or ``None`` uses a private generator; a ``torch.Generator`` is advanced in place.
        Every request is checked before any forward pass or random draw."""
        request = checked_sample_request(template, n_samples=n_samples, temperature=temperature, top_p=top_p, seed=seed,
                                         batch_size=batch_size, allowed_residues_by_site=allowed_residues_by_site)
        model = self.model
        _require_adapters_declared(model)
        sites = len(template.edit_sites)
        if steps is None:
            steps = sites
        elif type(steps) is not int:
            raise TypeError(f"steps is None or an int, got {type(steps).__name__}")
        elif not 1 <= steps <= sites:
            raise ValueError(f"steps is between 1 and the {sites} edit sites, got {steps}")
        triple = self._condition_triple(template)                 # a named request an unconditioned model cannot answer is refused here
        construct = self._construct(template)
        view = dplm.dplm_serialization(construct, token_layout=self.token_layout, masked_sites=construct.sites, order=construct.sites,
                                       max_positions=self.max_positions)
        positions = dplm.dplm_positions(construct, token_layout=self.token_layout)
        device = model._device()
        generator = sampling_generator(request.seed, device)      # the last preflight step: nothing above has drawn anything
        order = sorted(template.edit_sites, key=positions.__getitem__)          # ascending serialised position, the tie-break order
        slots = torch.tensor([positions[site] for site in order], dtype=torch.long, device=device)            # (m,)
        masks = torch.stack([allowed_mask(request.allowed[site], device) for site in order])                  # (m, 20)
        canonical = model._canonical_native                       # (20,) native ids in CANONICAL order
        residue_of = {native: residue for residue, native in dplm.DPLM_RESIDUE_IDS.items()}
        masked_row = torch.tensor(view.tokens, dtype=torch.long, device=device)       # every edit site, and only those, is <mask>
        sequences: list = []
        with inference_scope(model):
            for start in range(0, request.n_samples, request.batch_size):
                size = min(request.batch_size, request.n_samples - start)
                tokens = masked_row.repeat(size, 1)                                   # (size, L)
                remaining = torch.ones((size, sites), dtype=torch.bool, device=device)
                indices = None if triple is None else torch.tensor([triple] * size, dtype=torch.long)
                rows = torch.arange(size, device=device).unsqueeze(1)                 # (size, 1)
                revealed = 0
                for step in range(1, steps + 1):
                    target = (step * sites + steps - 1) // steps                       # ceil(step * m / steps)
                    count, revealed = target - revealed, target
                    logits = model.logits_native_ids(tokens, condition_indices=indices)             # (size, L, vocab)
                    probs, _ = canonical_categorical(logits[:, slots][..., canonical], masks,
                                                     temperature=request.temperature, top_p=request.top_p)   # (size, m, 20)
                    confidence = probs.amax(dim=-1).masked_fill(~remaining, float("-inf"))
                    chosen = torch.sort(confidence, dim=-1, descending=True, stable=True).indices[:, :count]   # (size, count), CHOSEN first
                    drawn = draw_categorical(probs[rows, chosen].reshape(-1, len(canonical)), generator).reshape(size, count)
                    tokens[rows, slots[chosen]] = canonical[drawn]                    # all of this step's reveals at once
                    remaining[rows, chosen] = False
                for row in tokens[:, slots].tolist():
                    sequences.append(substitute_sites(template, {site: residue_of[native] for site, native in zip(order, row)}))
        require_preserved(template, sequences, request.allowed)
        return SampledSequences(sequences=tuple(sequences), log_probs=None, proposal_log_probs=None, scoring_mode=None,
                                sampling_method=SAMPLING_METHOD)

    # -- representation -------------------------------------------------------------------------
    def _prepare_representation(self, seq: AntibodySequence):
        """Everything about one candidate that can be refused, refused BEFORE any forward: spans, the request and the position budget.
        Returns ``(native token row, condition triple, residue slots)``. The row is the complete UNMASKED sequence."""
        if seq.edit_spans:
            raise UnsupportedCapability(f"{self.name} reads whole sequences; edit_spans are not supported yet")
        triple = self._condition_triple(seq)
        heavy, light = seq.heavy, seq.light or ""
        residues = tuple((serial.HEAVY, i) for i in range(len(heavy))) + tuple((serial.LIGHT, j) for j in range(len(light)))
        # ``sites`` here only name the residue coordinates (to read their slots); no site is masked and ``seq.edit_sites`` is ignored.
        construct = Construct(heavy=heavy, light=light, sites=residues, source="policy", record_id=seq.identity())
        row = dplm.dplm_token_ids(construct, token_layout=self.token_layout, masked_sites=())
        if len(row) > self.max_positions:
            raise ValueError(f"The serialised construct needs {len(row)} positions, budget {self.max_positions}")
        positions = dplm.dplm_positions(construct, token_layout=self.token_layout)
        return row, triple, [positions[site] for site in residues]

    def representation(self, seqs: Sequence[AntibodySequence], *, per_residue: bool = False):
        """Final hidden states of the complete unmasked sequence.

        ``per_residue=False``: ``(B, hidden_size)`` on the model's device, the mean over every non-pad serialised token (the native
        ``<cls>``/``<eos>`` delimiters included) of each row alone. ``per_residue=True``: a list of ``B`` tensors, each
        ``(len(VH) + len(VL), hidden_size)``, the amino-acid positions only, heavy chain then light chain. An empty batch is
        ``(0, hidden_size)`` or ``[]`` and runs no forward. A mixed batch groups the absent requests apart from the named ones and
        returns every row in input order. No gradient, eval mode, every module's own training flag restored afterwards."""
        if type(per_residue) is not bool:
            raise ValueError(f"per_residue is True or False, got {per_residue!r}")
        seqs = list(seqs)
        _require_adapters_declared(self.model)
        prepared = [self._prepare_representation(seq) for seq in seqs]               # every refusal happens here: no forward has run yet
        model = self.model
        with inference_scope(model):
            return batched_readout(
                [item[0] for item in prepared], [item[1] for item in prepared], [item[2] for item in prepared],
                pad_id=dplm.DPLM_PAD_ID, hidden_size=model.hidden_size, device=model._device(), dtype=torch.float32,
                per_residue=per_residue,
                forward=lambda tokens, indices: model.forward_native_ids(tokens, condition_indices=indices)["last_hidden_state"])

    # -- reference ------------------------------------------------------------------------------
    def frozen_reference(self) -> "DPLMPolicy":
        """A policy around the model's own :meth:`frozen_reference` (eval mode, no gradients, the same weights and the same scores),
        with this policy's name, lineage inputs, position budget and chunk size. The model keeps its sharing contract: a LoRA
        reference shares the frozen base storage through distinct ``Parameter`` objects and clones adapters, tables and buffers."""
        return DPLMPolicy(self.model.frozen_reference(), name=self.name, lineage=self._given_lineage,
                          max_positions=self.max_positions, score_batch_size=self.score_batch_size)

    # -- checkpoints ------------------------------------------------------------------------------
    def checkpoint_state(self):
        return self.model.checkpoint_state()

    def load_checkpoint_state(self, state, meta):
        # An explicit lineage claim is checked against the state this load WILL produce, before any tensor is copied.
        if isinstance(meta, dict):
            block = self.model.export_block_after_load(meta)          # the loader's own rule: a /1 file's export block is not read
            _resolve_lineage(self.model, self._given_lineage, merged=isinstance(block, dict) and block.get("merge_status") == "merged")
        # An inference load: the decode settings may differ, the condition vocabulary may not.
        return self.model.load_checkpoint_state(state, meta, for_inference=True)

    def state_sha256(self) -> str:
        return dplm.state_tensors_digest(self.model.state_dict())          # the FULL state: base weights, adapters and condition tables
