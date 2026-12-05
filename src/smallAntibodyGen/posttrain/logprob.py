"""Differentiable policy scores and categorical forward-KL anchors for steered post-training.

Three objective modes name exactly what a number is (``ObjectiveMode``):

* ``"exact_ar_full"``    p-IgGen: ``sum_t log softmax_26(z_t)[y_t]`` over every residue and the terminal ``2`` of
  ``y = (1, VH, [VL], 2)``. The start token has no term; padding is excluded. Equals ``PIgGenPolicy.score_sequences``.
* ``"exact_ar_edit_tf"`` p-IgGen: the sum over the EDIT sites only of the 20-way canonical log-softmax at the position that
  predicts each site. This is exactly the log probability of the existing teacher-forced edit proposal at ``temperature=1``,
  ``top_p=1`` with every canonical residue allowed. It is NOT the full-context conditional likelihood.
* ``"masked_pll_edit"``  DPLM: each edit site masked on its own (every other residue visible), 20-way canonical log-softmax of
  the true residue, summed over the sites. A pseudo-log-likelihood surrogate, never an exact ``log p``.

Every forward reuses the policy's own serialisation and native logits path (``_prepare`` / ``_padded`` / ``_logits`` for
p-IgGen, ``_prepare`` / ``logits_native_ids`` / ``_canonical_native`` for DPLM), keeps the autograd graph, runs in eval mode
(dropout off, gradients on) with autocast disabled, and restores every submodule's own ``training`` flag in ``finally``.

``batch_size`` is the most NATIVE ROWS per forward: sequences for p-IgGen, masked edit-site views for DPLM. These functions
return values that carry their graph; the memory bound belongs to :func:`replay_weighted_scores` and
:func:`replay_forward_kl`, which backpropagate chunk by chunk.

Exact categorical KL is not automatically sequence-level KL: see ``KL_INTERPRETATIONS`` for what each mode estimates on fresh
reference draws.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
from dataclasses import dataclass
from typing import Callable, Literal, NamedTuple

import torch

from ..experiments.her2_data import CANONICAL
from ..experiments.her2_routes_serial import HEAVY, LIGHT
from ..policies.base import AntibodySequence, require_preserved
from ..policies.dplm import DPLMPolicy, _require_adapters_declared
from ..policies.piggen import PIgGenPolicy, _require_causal

Policy = PIgGenPolicy | DPLMPolicy
ObjectiveMode = Literal["exact_ar_full", "exact_ar_edit_tf", "masked_pll_edit"]

MODES = ("exact_ar_full", "exact_ar_edit_tf", "masked_pll_edit")
PIGGEN_MODES = ("exact_ar_full", "exact_ar_edit_tf")
DPLM_MODES = ("masked_pll_edit",)
POLICY_TYPES = (PIgGenPolicy, DPLMPolicy)

KL_KINDS = {
    "exact_ar_edit_tf": "teacher_forced_edit_proposal_categorical_kl",
    "exact_ar_full": "full_vocabulary_categorical_anchor",
    "masked_pll_edit": "masked_site_categorical_anchor",
}
KL_INTERPRETATIONS = {
    "exact_ar_edit_tf": ("20 canonical residues at each edit site. On fresh reference draws: an unbiased, action-marginalised "
                         "estimator of KL(q_TF,ref || q_TF,theta) for the teacher-forced edit proposal."),
    "exact_ar_full": ("all 26 tokens at every scored position, terminal position included. On fresh reference-proposal draws: the "
                      "exact categorical anchor averaged over reference-proposal contexts. NOT an unbiased estimator of the "
                      "full-joint or scaffold-conditioned sequence KL: the sampler supplies q_TF,ref, not ancestral draws."),
    "masked_pll_edit": ("20 canonical residues at each singly masked edit site. On fresh reference-decoder draws: the exact "
                        "masked-site categorical anchor averaged over decoder draws. NOT the KL between DPLM decoder marginals."),
}


# ---------------------------------------------------------------------------------------------------------------------------
# shared validation (narrow on purpose: a wrong type is a TypeError, a right type with a bad value a ValueError)
# ---------------------------------------------------------------------------------------------------------------------------

def check_int(name: str, value, *, minimum: int = 1) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} is an int (not a bool, float or text), got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} is at least {minimum}, got {value}")
    return value


def check_number(name: str, value, *, positive: bool = False, nonnegative: bool = False) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{name} is an int or a float (not a bool, tensor or text), got {type(value).__name__}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} is finite, got {value!r}")
    if positive and value <= 0:
        raise ValueError(f"{name} is positive, got {value!r}")
    if nonnegative and value < 0:
        raise ValueError(f"{name} is nonnegative, got {value!r}")
    return float(value)


def check_policy(name: str, value) -> None:
    if not isinstance(value, POLICY_TYPES):
        raise TypeError(f"{name} is a PIgGenPolicy or a DPLMPolicy, got {type(value).__name__}")


def check_antibodies(name: str, seqs, *, minimum: int = 1) -> list:
    if not isinstance(seqs, (list, tuple)):
        raise TypeError(f"{name} is a list or tuple of AntibodySequence, got {type(seqs).__name__}")
    items = list(seqs)
    if len(items) < minimum:
        raise ValueError(f"{name} holds at least {minimum} sequence(s), got {len(items)}")
    for index, item in enumerate(items):
        if not isinstance(item, AntibodySequence):
            raise TypeError(f"{name}[{index}] is an AntibodySequence, got {type(item).__name__}")
    return items


def check_template(template) -> None:
    if not isinstance(template, AntibodySequence):
        raise TypeError(f"template is an AntibodySequence, got {type(template).__name__}")
    if template.edit_spans:
        raise ValueError("Task 3B supports fixed-length edit_sites; edit_spans are not supported")
    if not template.edit_sites:
        raise ValueError("the template names no edit_sites")


def check_mode(policy, mode) -> str:
    if type(mode) is not str:
        raise TypeError(f"mode is one of {list(MODES)}, got {type(mode).__name__}")
    if mode not in MODES:
        raise ValueError(f"mode is one of {list(MODES)}, got {mode!r}")
    supported = PIGGEN_MODES if isinstance(policy, PIgGenPolicy) else DPLM_MODES
    if mode not in supported:
        raise ValueError(f"mode {mode!r} is not supported for {type(policy).__name__}; it supports {list(supported)}")
    return mode


def check_policy_pair(policy, ref_policy) -> None:
    check_policy("policy", policy)
    check_policy("ref_policy", ref_policy)
    if type(policy) is not type(ref_policy):
        raise ValueError(f"the policy is a {type(policy).__name__} but its reference is a {type(ref_policy).__name__}")
    if policy is ref_policy or policy.model is ref_policy.model:
        raise ValueError("the reference must be an independent frozen copy, not the policy being trained")
    if isinstance(policy, DPLMPolicy):
        if policy.token_layout != ref_policy.token_layout:
            raise ValueError(f"token layouts differ: policy {policy.token_layout!r}, reference {ref_policy.token_layout!r}")
    elif dict(policy.vocab) != dict(ref_policy.vocab):
        raise ValueError("the policy and its reference use different token maps")


def require_frozen_reference(ref_policy) -> None:
    """Every reference parameter has ``requires_grad=False`` and no accumulated gradient."""
    for name, parameter in ref_policy.model.named_parameters():
        if parameter.requires_grad:
            raise ValueError(f"the reference parameter {name} requires grad: a reference must be frozen")
        if parameter.grad is not None:
            raise ValueError(f"the reference parameter {name} holds an accumulated gradient")


def frame_failures(template: AntibodySequence, seqs) -> list:
    """Indices of ``seqs`` that break Law 9 against ``template``: chains, lengths, immutable residues, edit metadata, condition."""
    allowed = {site: frozenset(CANONICAL) for site in template.edit_sites}
    failing = []
    for index, seq in enumerate(seqs):
        try:
            require_preserved(template, [seq], allowed)
        except ValueError:
            failing.append(index)
    return failing


def require_common_frame(template: AntibodySequence, seqs, name: str) -> None:
    failing = frame_failures(template, seqs)
    if failing:
        raise ValueError(f"{len(failing)} of {len(seqs)} rows of {name} do not share the template's frame (chain lengths, immutable "
                         f"residues, edit_sites, condition); first failing index {failing[0]}")


def derive_seed(seed: int, label: str) -> int:
    """A 63-bit seed derived from ``seed`` and a stream label, so private streams never alias one another."""
    digest = hashlib.sha256(f"smallAntibodyGen.posttrain/{label}/{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2 ** 63 - 1)


# ---------------------------------------------------------------------------------------------------------------------------
# result records
# ---------------------------------------------------------------------------------------------------------------------------

def _check_value_vector(values, mode) -> None:
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"values is a Tensor, got {type(values).__name__}")
    if values.ndim != 1 or not values.is_floating_point():
        raise ValueError(f"values is a one-dimensional floating tensor [B], got shape {tuple(values.shape)} dtype {values.dtype}")
    if type(mode) is not str:
        raise TypeError(f"mode is text, got {type(mode).__name__}")
    if mode not in MODES:
        raise ValueError(f"mode is one of {list(MODES)}, got {mode!r}")


@dataclass(frozen=True, eq=False)
class LogProbBatch:
    """One differentiable score per sequence, in input order, tagged with the objective mode that formed it."""

    values: torch.Tensor
    mode: ObjectiveMode

    def __post_init__(self):
        _check_value_vector(self.values, self.mode)


@dataclass(frozen=True, eq=False)
class KLBatch:
    """One forward-KL value per sequence (summed over its scored positions or sites, not averaged) and the anchor's kind."""

    values: torch.Tensor
    mode: ObjectiveMode
    kind: str

    def __post_init__(self):
        _check_value_vector(self.values, self.mode)
        if type(self.kind) is not str or not self.kind:
            raise ValueError("kind names the categorical anchor and is not empty")


# ---------------------------------------------------------------------------------------------------------------------------
# execution scopes
# ---------------------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def eval_scope(*modules: torch.nn.Module):
    """Eval mode for every module given; autograd is left as the caller set it. EVERY submodule's own ``training`` flag is
    restored in ``finally`` (a root ``train(flag)`` would clobber a frozen child held in eval inside a training root)."""
    saved = [(child, child.training) for root in modules for child in root.modules()]
    try:
        for root in modules:
            root.eval()
        yield
    finally:
        for child, flag in saved:
            child.training = flag


@contextlib.contextmanager
def autocast_off(*devices: torch.device):
    with contextlib.ExitStack() as stack:
        for kind in sorted({device.type for device in devices}):
            if kind in ("cpu", "cuda"):
                stack.enter_context(torch.amp.autocast(kind, enabled=False))
        yield


def policy_device(policy) -> torch.device:
    return policy._device() if isinstance(policy, PIgGenPolicy) else policy.model._device()


# ---------------------------------------------------------------------------------------------------------------------------
# chunk plan: every refusal happens here, before any forward
# ---------------------------------------------------------------------------------------------------------------------------

class _Chunk(NamedTuple):
    owners: tuple      # per native row: index of the caller's sequence it belongs to
    rows: tuple        # per native row: native token ids
    triple: tuple | None   # DPLM: the condition triple every row of this chunk shares (None: no request)
    slots: tuple       # DPLM: the query slot of each row
    targets: tuple     # DPLM: canonical target of each row; p-IgGen edit mode: per row, ((logit time index, canonical target), ...)


def _pre_refuse(seqs, mode) -> None:
    for index, seq in enumerate(seqs):
        if seq.edit_spans:
            raise ValueError(f"seqs[{index}] names edit_spans; Task 3B supports fixed-length edit_sites only")
        if mode != "exact_ar_full" and not seq.edit_sites:
            raise ValueError(f"seqs[{index}] names no edit_sites, which mode {mode!r} needs")


def _plan_piggen(policy, seqs, mode, batch_size) -> list:
    _require_causal(policy.model)
    rows = [policy._prepare(seq) for seq in seqs]                # position budget and named-condition refusals live here
    edits = [()] * len(rows)
    if mode == "exact_ar_edit_tf":
        edits = []
        for seq in seqs:
            offsets = {HEAVY: 1, LIGHT: 1 + len(seq.heavy)}      # serialised: 1 VH VL 2
            pairs = []
            for chain, index in seq.edit_sites:
                residue = (seq.heavy if chain == HEAVY else seq.light)[index]
                # the logit at time (position - 1) predicts the token at ``position``
                pairs.append((offsets[chain] + index - 1, CANONICAL.index(residue)))
            edits.append(tuple(pairs))
    chunks = []
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        chunks.append(_Chunk(owners=tuple(range(start, stop)), rows=tuple(tuple(row) for row in rows[start:stop]), triple=None,
                             slots=(), targets=tuple(edits[start:stop])))
    return chunks


def _plan_dplm(policy, seqs, batch_size) -> list:
    _require_adapters_declared(policy.model)
    groups: dict = {}
    for owner, seq in enumerate(seqs):
        views, triple = policy._prepare(seq)                     # sites, spans, request and budget refused here
        key = None if triple is None else tuple(int(value) for value in triple)
        for view in views:                                       # one view per edit site: that site masked, all others visible
            groups.setdefault((key, len(view.tokens)), []).append((owner, view.tokens, view.query_slots[0], view.targets[0]))
    chunks = []
    for (triple, _), items in groups.items():                    # one condition and one length per group: no padding is needed
        for start in range(0, len(items), batch_size):
            part = items[start:start + batch_size]
            chunks.append(_Chunk(owners=tuple(item[0] for item in part), rows=tuple(tuple(item[1]) for item in part), triple=triple,
                                 slots=tuple(item[2] for item in part), targets=tuple(item[3] for item in part)))
    return chunks


def _plan(policy, seqs, mode, batch_size) -> list:
    _pre_refuse(seqs, mode)
    if isinstance(policy, PIgGenPolicy):
        return _plan_piggen(policy, seqs, mode, batch_size)
    return _plan_dplm(policy, seqs, batch_size)


def preflight_rows(policy, seqs, *, mode, batch_size) -> None:
    """Run every refusal a scoring call would run (serialisation, budget, request, spans) without any forward."""
    _plan(policy, seqs, mode, batch_size)


def _logits_piggen(policy, chunk, mode):
    ids, mask = policy._padded([list(row) for row in chunk.rows])
    logits = policy._logits(ids, mask)                           # (B, T, 26); the existing path restores return_dict in finally
    device = logits.device
    owners = torch.tensor(chunk.owners, dtype=torch.long, device=device)
    if mode == "exact_ar_full":
        valid = mask[:, 1:].bool()                               # every residue and the terminal token; padding excluded
        picked = logits[:, :-1, :][valid]                        # (n, 26)
        targets = ids[:, 1:][valid]
        return picked, targets, owners.unsqueeze(1).expand_as(valid)[valid]
    local, times, targets = [], [], []
    for row, edits in enumerate(chunk.targets):
        for time, target in edits:
            local.append(row)
            times.append(time)
            targets.append(target)
    local_index = torch.tensor(local, dtype=torch.long, device=device)
    canonical = torch.tensor([policy.vocab[residue] for residue in CANONICAL], dtype=torch.long, device=device)
    picked = logits[local_index, torch.tensor(times, dtype=torch.long, device=device)][:, canonical]      # (n, 20)
    return picked, torch.tensor(targets, dtype=torch.long, device=device), owners[local_index]


def _logits_dplm(policy, chunk):
    model = policy.model
    tokens = torch.tensor(chunk.rows, dtype=torch.long)
    indices = None if chunk.triple is None else torch.tensor([list(chunk.triple)] * len(chunk.rows), dtype=torch.long)
    logits = model.logits_native_ids(tokens, condition_indices=indices)       # (n, T, 33); None means NO request, never a zero triple
    device = logits.device
    rows = torch.arange(len(chunk.rows), device=device)
    slots = torch.tensor(chunk.slots, dtype=torch.long, device=device)
    picked = logits[rows, slots][:, model._canonical_native]                  # (n, 20) over the canonical residues
    return (picked, torch.tensor(chunk.targets, dtype=torch.long, device=device),
            torch.tensor(chunk.owners, dtype=torch.long, device=device))


def _chunk_logits(policy, chunk, mode):
    """``(logits (n, V), targets (n,), owners (n,))``: one row per scored context, with its graph."""
    if isinstance(policy, PIgGenPolicy):
        return _logits_piggen(policy, chunk, mode)
    return _logits_dplm(policy, chunk)


def _sum_by_owner(values: torch.Tensor, owners: torch.Tensor, size: int, *, chunk_fp32: bool = False) -> torch.Tensor:
    """float64 ``(size,)`` per-sequence totals of per-context ``values`` (differentiable). Apple MPS has no float64: accumulate on CPU.

    When ``chunk_fp32`` is true (matching DPLM's native chunk reduction), each chunk's terms are reduced in float32 before promotion
    to float64."""
    if values.device.type == "mps":
        values, owners = values.cpu(), owners.cpu()
    if chunk_fp32:
        reduced = torch.zeros(size, dtype=torch.float32, device=values.device).index_add(0, owners, values.to(torch.float32))
        return reduced.to(torch.float64)
    return torch.zeros(size, dtype=torch.float64, device=values.device).index_add(0, owners, values.to(torch.float64))


def _run_scores(policy, seqs, mode, batch_size, consume: Callable) -> None:
    plan = _plan(policy, seqs, mode, batch_size)
    with eval_scope(policy.model), autocast_off(policy_device(policy)):
        for chunk in plan:
            logits, targets, owners = _chunk_logits(policy, chunk, mode)
            log_probs = torch.log_softmax(logits.to(torch.float32), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            consume(log_probs, owners)


# ---------------------------------------------------------------------------------------------------------------------------
# sequence scores
# ---------------------------------------------------------------------------------------------------------------------------

def sequence_log_probs(policy: Policy, seqs: list, *, mode: ObjectiveMode, batch_size: int = 32) -> LogProbBatch:
    """One differentiable log-probability per sequence under ``mode`` (see the module docstring), in float64.

    Grad mode is the caller's: the default keeps the graph, ``torch.no_grad()`` drops it. The policy runs in eval mode."""
    check_policy("policy", policy)
    seqs = check_antibodies("seqs", seqs)
    mode = check_mode(policy, mode)
    batch_size = check_int("batch_size", batch_size)
    total = [None]

    def consume(log_probs, owners):
        part = _sum_by_owner(log_probs, owners, len(seqs), chunk_fp32=(mode == "masked_pll_edit"))
        total[0] = part if total[0] is None else total[0] + part

    _run_scores(policy, seqs, mode, batch_size, consume)
    return LogProbBatch(values=total[0], mode=mode)


def replay_weighted_scores(policy: Policy, seqs: list, weights: torch.Tensor, *, mode: ObjectiveMode, batch_size: int) -> torch.Tensor:
    """Backpropagate ``sum_i weights[i] * score_i`` chunk by chunk (each chunk's graph is freed before the next forward) and return
    the detached per-sequence scores. ``weights`` are detached analytical loss coefficients, one per sequence."""
    check_policy("policy", policy)
    seqs = check_antibodies("seqs", seqs)
    mode = check_mode(policy, mode)
    batch_size = check_int("batch_size", batch_size)
    if not isinstance(weights, torch.Tensor):
        raise TypeError(f"weights is a Tensor, got {type(weights).__name__}")
    if weights.ndim != 1 or weights.shape[0] != len(seqs) or not weights.is_floating_point():
        raise ValueError(f"weights is a floating vector with one entry per sequence ({len(seqs)}), got {tuple(weights.shape)}")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("weights are finite")
    weights = weights.detach().to(torch.float64)
    scores = [torch.zeros(len(seqs), dtype=torch.float64)]

    def consume(log_probs, owners):
        part = _sum_by_owner(log_probs, owners, len(seqs), chunk_fp32=(mode == "masked_pll_edit"))
        (weights.to(part.device) * part).sum().backward()
        scores[0] = scores[0] + part.detach().cpu()

    with torch.enable_grad():
        _run_scores(policy, seqs, mode, batch_size, consume)
    return scores[0]


# ---------------------------------------------------------------------------------------------------------------------------
# categorical forward KL
# ---------------------------------------------------------------------------------------------------------------------------

_TAYLOR_LIMIT = 0.1
_TAYLOR = tuple(1.0 / math.factorial(k) for k in range(2, 11))      # t^2/2! ... t^10/10!


def _expm1_minus_t_series(t: torch.Tensor) -> torch.Tensor:
    """``expm1(t) - t`` for small ``|t|`` without cancellation: ``t^2 * sum_{j>=0} t^j / (j+2)!`` (every term kept, none dropped)."""
    poly = _TAYLOR[-1]
    for coefficient in reversed(_TAYLOR[:-1]):
        poly = poly * t + coefficient
    return t * t * poly


def categorical_forward_kl(ref_logits: torch.Tensor, policy_logits: torch.Tensor) -> torch.Tensor:
    """``D(p || q) = sum_a p_a (log p_a - log q_a)`` with ``p = softmax(ref_logits)`` (detached) and ``q = softmax(policy_logits)``.

    Shape ``[..., V] -> [...]``, float64. Evaluated as the generalised-KL sum ``sum_a p_a [expm1(t_a) - t_a]`` with
    ``t_a = log q_a - log p_a``: every term is nonnegative, so no ``abs()`` or ``clamp`` is needed. Small ``|t|`` uses a series,
    large positive ``t`` the overflow-safe ``q [1 - (1 + t) e^{-t}]``. Identical logits give exactly 0.0 loss and 0.0 gradient."""
    for name, value in (("ref_logits", ref_logits), ("policy_logits", policy_logits)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} is a Tensor, got {type(value).__name__}")
        if not value.is_floating_point():
            raise ValueError(f"{name} is floating point, got {value.dtype}")
        if value.ndim < 1 or value.numel() == 0:
            raise ValueError(f"{name} is a nonempty [..., vocabulary] tensor, got shape {tuple(value.shape)}")
    if ref_logits.shape != policy_logits.shape:
        raise ValueError(f"logit shapes differ: reference {tuple(ref_logits.shape)}, policy {tuple(policy_logits.shape)}")
    if ref_logits.device != policy_logits.device:
        raise ValueError("reference and policy logits live on different devices")
    if not (bool(torch.isfinite(ref_logits).all()) and bool(torch.isfinite(policy_logits.detach()).all())):
        raise ValueError("logits are finite")
    log_p = torch.log_softmax(ref_logits.detach().to(torch.float64), dim=-1)
    log_q = torch.log_softmax(policy_logits.to(torch.float64), dim=-1)
    p, q = log_p.exp(), log_q.exp()
    t = log_q - log_p
    small = t.abs() <= _TAYLOR_LIMIT
    large = t > _TAYLOR_LIMIT
    small_t = torch.where(small, t, torch.zeros_like(t))                  # each branch sees only safe inputs where it is unused,
    large_t = torch.where(large, t, torch.ones_like(t))                   # so its (zero-weighted) backward cannot produce NaN
    other_t = torch.where(t < -_TAYLOR_LIMIT, t, -torch.ones_like(t))
    series = p * _expm1_minus_t_series(small_t)
    upper = q * (1.0 - (1.0 + large_t) * torch.exp(-large_t))
    lower = p * (torch.expm1(other_t) - other_t)
    return torch.where(small, series, torch.where(large, upper, lower)).sum(dim=-1)


def _run_kl(policy, ref_policy, seqs, mode, batch_size, consume: Callable) -> None:
    ref_plan = _plan(ref_policy, seqs, mode, batch_size)
    plan = _plan(policy, seqs, mode, batch_size)
    if [chunk.owners for chunk in ref_plan] != [chunk.owners for chunk in plan]:
        raise ValueError("the policy and its reference serialise these sequences into different native rows")
    with eval_scope(policy.model, ref_policy.model), autocast_off(policy_device(policy), policy_device(ref_policy)):
        for ref_chunk, chunk in zip(ref_plan, plan):
            with torch.no_grad():
                ref_logits, _, _ = _chunk_logits(ref_policy, ref_chunk, mode)
            with torch.enable_grad():
                policy_logits, _, owners = _chunk_logits(policy, chunk, mode)
            consume(categorical_forward_kl(ref_logits, policy_logits), owners)


def forward_kl(policy: Policy, ref_policy: Policy, seqs: list, *, mode: ObjectiveMode, batch_size: int = 32) -> KLBatch:
    """Per-sequence ``sum_s D(p_ref,s(.|c) || p_theta,s(.|c))`` over the scored positions/sites of ``seqs`` (not divided by their
    count). The caller owns the requirement that ``seqs`` are fresh reference draws; ``KLBatch.kind`` states what that makes it."""
    check_policy_pair(policy, ref_policy)
    seqs = check_antibodies("seqs", seqs)
    mode = check_mode(policy, mode)
    batch_size = check_int("batch_size", batch_size)
    require_frozen_reference(ref_policy)
    total = [None]

    def consume(kl, owners):
        part = _sum_by_owner(kl, owners, len(seqs))
        total[0] = part if total[0] is None else total[0] + part

    _run_kl(policy, ref_policy, seqs, mode, batch_size, consume)
    return KLBatch(values=total[0], mode=mode, kind=KL_KINDS[mode])


def replay_forward_kl(policy: Policy, ref_policy: Policy, seqs: list, *, mode: ObjectiveMode, batch_size: int,
                      scale: float) -> torch.Tensor:
    """Backpropagate ``scale * sum_i KL_i`` chunk by chunk and return the detached per-sequence KL values."""
    check_policy_pair(policy, ref_policy)
    seqs = check_antibodies("seqs", seqs)
    mode = check_mode(policy, mode)
    batch_size = check_int("batch_size", batch_size)
    scale = check_number("scale", scale, positive=True)
    require_frozen_reference(ref_policy)
    values = [torch.zeros(len(seqs), dtype=torch.float64)]

    def consume(kl, owners):
        part = _sum_by_owner(kl, owners, len(seqs))
        (scale * part.sum()).backward()
        values[0] = values[0] + part.detach().cpu()

    with torch.enable_grad():
        _run_kl(policy, ref_policy, seqs, mode, batch_size, consume)
    return values[0]
