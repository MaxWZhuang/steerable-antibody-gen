"""Sampling-importance-resampling (SIR) over one proposal pool from an existing policy.

``sir_sample`` calls ``policy.sample()`` ONCE, scores every proposal exactly once (duplicates included, no cache, no refill) with a
caller-supplied scorer, forms exact importance weights, and selects ``n_select`` indices.

* p-IgGen with ``include_piggen_cond_correction=True``: ``c_i = log p_theta(x_i) - log q(x_i)`` from the sampler's own complete-
  sequence and actual-proposal log probabilities (temperature, nucleus and allowed alphabets included), and
  ``l_i = c_i + r_i / beta``. The target is the reward tilt of the model's full-sequence distribution.
* Otherwise ``l_i = r_i / beta`` and ``cond_correction_applied=False``: the target is a reward tilt of the ACTUAL decoder
  proposal. DPLM's pseudo-log-likelihood is never substituted for an unavailable proposal probability.

Weights are normalised in CPU float64: ``log W_i = l_i - LSE(l)``, ``ESS(l) = exp(2 LSE(l) - LSE(2 l))``. The ESS values describe
the PROPOSAL POOL, not the resampled duplicates. Finite-proposal resampling only approximates the target; ``full_support`` is
``top_p == 1.0`` and means support within the declared fixed-length / site-alphabet constraints (nucleus truncation loses target
mass, and float underflow forbids a literal all-positive guarantee). ``"top_k_unique"`` is a deterministic ranking, not stochastic
SIR, and is tagged as such.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Callable, Literal

import torch

from ..policies.base import AntibodySequence, SampledSequences, ScoringMode
from ..policies.piggen import SAMPLING_METHOD as PIGGEN_SAMPLING_METHOD, PIgGenPolicy
from .logprob import Policy, check_int, check_number, check_policy, check_template, derive_seed

RESAMPLE_MODES = ("systematic", "multinomial", "top_k_unique")
_SELECTION_TAGS = {"systematic": "systematic_resampling", "multinomial": "multinomial_resampling",
                   "top_k_unique": "deterministic_ranking"}


def _log_weight_vector(log_weights) -> torch.Tensor:
    if not isinstance(log_weights, torch.Tensor):
        raise TypeError(f"log weights are a Tensor, got {type(log_weights).__name__}")
    if log_weights.ndim != 1 or log_weights.numel() == 0 or not log_weights.is_floating_point():
        raise ValueError(f"log weights are a nonempty one-dimensional floating tensor, got shape {tuple(log_weights.shape)}")
    values = log_weights.detach().to("cpu", torch.float64)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("log weights are finite")
    return values


def effective_sample_size(log_weights: torch.Tensor) -> float:
    """``ESS(l) = exp(2 LSE(l - max l) - LSE(2 (l - max l)))`` in CPU float64: ``(sum w)^2 / sum w^2`` for ``w = exp(l)``."""
    values = _log_weight_vector(log_weights)
    shifted = values - values.max()
    return float(torch.exp(2.0 * torch.logsumexp(shifted, dim=0) - torch.logsumexp(2.0 * shifted, dim=0)))


def normalize_log_weights(log_weights: torch.Tensor) -> tuple:
    """``(log W, W, LSE(l))``: normalised log weights, normalised weights and the log normaliser, in CPU float64."""
    values = _log_weight_vector(log_weights)
    peak = values.max()
    shifted = values - peak
    shifted_lse = torch.logsumexp(shifted, dim=0)
    log_normalised = shifted - shifted_lse
    return log_normalised, log_normalised.exp(), float(peak + shifted_lse)


@dataclass(frozen=True, eq=False)
class SIRResult:
    """One SIR call: the proposal pool, its rewards and weights, and what was selected (indices into the pool, repeats visible)."""

    sampled: SampledSequences
    rewards: tuple
    log_corrections: tuple | None          # c_i, present only when the p-IgGen correction was applied
    log_weights: tuple                     # l_i, unnormalised
    normalized_weights: tuple              # W_i, sums to one
    log_normalizer: float                  # LSE(l)
    selected_indices: tuple
    ess_total: float
    ess_fraction: float                    # ess_total / n_proposals
    ess_cond: float | None                 # ESS(c); None unless the correction was applied
    scorer_calls: int                      # proposals scored: always n_proposals
    scorer_batches: int                    # Python scorer invocations
    cond_correction_applied: bool
    full_support: bool
    selection: str
    target_semantics: str
    seed: int                              # resolved: the recorded seed even when the caller passed None
    config: dict

    @property
    def selected(self) -> tuple:
        return tuple(self.sampled.sequences[index] for index in self.selected_indices)

    def document(self) -> dict:
        """A fresh JSON-native dictionary; sequences go through ``SampledSequences.document()`` so conditions survive."""
        document = {name: getattr(self, name) for name in self.__dataclass_fields__ if name != "sampled"}
        document["sampled"] = self.sampled.document()
        return json.loads(json.dumps(document, allow_nan=False))


def _systematic(weights: torch.Tensor, n_select: int, generator: torch.Generator) -> list:
    cdf = torch.cumsum(weights, dim=0)
    cdf[-1] = 1.0                                                          # the final CDF entry is exactly one
    offset = float(torch.rand(1, generator=generator, dtype=torch.float64)[0]) / n_select      # u ~ U[0, 1/n_select)
    thresholds = offset + torch.arange(n_select, dtype=torch.float64) / n_select
    return torch.searchsorted(cdf, thresholds, right=True).clamp_max(len(weights) - 1).tolist()


def _top_k_unique(sequences, weights: torch.Tensor, n_select: int) -> list:
    mass: dict = {}
    first: dict = {}
    for index, (sequence, weight) in enumerate(zip(sequences, weights.tolist())):
        identity = sequence.identity()
        mass[identity] = mass.get(identity, 0.0) + weight
        first.setdefault(identity, index)
    ranked = sorted(mass, key=lambda identity: (-mass[identity], identity))[:n_select]       # mass descending, ties by identity
    return [first[identity] for identity in ranked]


def sir_sample(
    policy: Policy,
    template: AntibodySequence,
    scorer: Callable[[list], list],
    *,
    n_proposals: int,
    n_select: int,
    reward_beta: float,
    temperature: float = 1.0,
    top_p: float = 1.0,
    steps: int | None = None,
    allowed_residues_by_site: dict | None = None,
    include_piggen_cond_correction: bool = True,
    resample_mode: Literal["systematic", "multinomial", "top_k_unique"] = "systematic",
    seed: int | None = None,
    batch_size: int = 32,
) -> SIRResult:
    """Draw ``n_proposals`` once, score each once with ``scorer`` (a list of sequences in, one finite reward per sequence out, in
    order, called in batches of ``batch_size``), weight, and select ``n_select`` proposal indices. Higher reward is better."""
    check_policy("policy", policy)
    check_template(template)
    if not callable(scorer):
        raise TypeError(f"scorer is a callable, got {type(scorer).__name__}")
    n_proposals = check_int("n_proposals", n_proposals)
    n_select = check_int("n_select", n_select)
    reward_beta = check_number("reward_beta", reward_beta, positive=True)
    temperature = check_number("temperature", temperature, positive=True)
    top_p = check_number("top_p", top_p, positive=True)
    if top_p > 1.0:
        raise ValueError(f"top_p is in (0, 1], got {top_p!r}")
    if steps is not None and type(steps) is not int:
        raise TypeError(f"steps is None or an int, got {type(steps).__name__}")
    if allowed_residues_by_site is not None and type(allowed_residues_by_site) is not dict:
        raise TypeError(f"allowed_residues_by_site is a dict or None, got {type(allowed_residues_by_site).__name__}")
    if type(include_piggen_cond_correction) is not bool:
        raise TypeError(f"include_piggen_cond_correction is a bool, got {type(include_piggen_cond_correction).__name__}")
    if type(resample_mode) is not str:
        raise TypeError(f"resample_mode is text, got {type(resample_mode).__name__}")
    if resample_mode not in RESAMPLE_MODES:
        raise ValueError(f"resample_mode is one of {list(RESAMPLE_MODES)}, got {resample_mode!r}")
    if seed is not None:
        seed = check_int("seed", seed, minimum=0)
        if seed >= 2 ** 63:
            raise ValueError(f"seed is in [0, 2**63), got {seed}")
    batch_size = check_int("batch_size", batch_size)
    resolved_seed = seed if seed is not None else int.from_bytes(os.urandom(8), "little") & (2 ** 63 - 1)
    selection_generator = torch.Generator().manual_seed(derive_seed(resolved_seed, "sir-select"))      # private: never the sampler's stream

    sampled = policy.sample(template, n_samples=n_proposals, temperature=temperature, top_p=top_p, seed=resolved_seed, steps=steps,
                            allowed_residues_by_site=allowed_residues_by_site, batch_size=batch_size)
    sequences = sampled.sequences
    if len(sequences) != n_proposals:
        raise ValueError(f"the policy returned {len(sequences)} proposals, {n_proposals} were requested")
    corrected = isinstance(policy, PIgGenPolicy) and include_piggen_cond_correction
    log_corrections = None
    if corrected:
        if (sampled.sampling_method != PIGGEN_SAMPLING_METHOD or sampled.scoring_mode is not ScoringMode.EXACT_AR
                or sampled.log_probs is None or sampled.proposal_log_probs is None):
            raise ValueError("the p-IgGen correction needs the sampler's exact complete-sequence and proposal log probabilities; "
                             f"got method {sampled.sampling_method!r}, scoring mode {sampled.scoring_mode!r}")
        log_corrections = torch.tensor(sampled.log_probs, dtype=torch.float64) - torch.tensor(sampled.proposal_log_probs, dtype=torch.float64)
    if resample_mode == "top_k_unique":
        distinct = len({sequence.identity() for sequence in sequences})
        if distinct < n_select:                                            # refused BEFORE any scorer charge
            raise ValueError(f"top_k_unique needs {n_select} distinct identities but the pool holds {distinct}")

    rewards, batches = [], 0
    for start in range(0, n_proposals, batch_size):
        chunk = list(sequences[start:start + batch_size])
        returned = scorer(chunk)
        batches += 1
        if not isinstance(returned, (list, tuple)) or len(returned) != len(chunk):
            raise ValueError(f"the scorer returns one reward per sequence ({len(chunk)}) in a list or tuple, got {type(returned).__name__}")
        for value in returned:
            if type(value) not in (int, float):
                raise TypeError(f"a reward is a built-in int or float, got {type(value).__name__}")
            if not math.isfinite(value):
                raise ValueError(f"a reward is finite, got {value!r}")
            rewards.append(float(value))
    log_weights = torch.tensor(rewards, dtype=torch.float64) / reward_beta
    if corrected:
        log_weights = log_weights + log_corrections
    if not bool(torch.isfinite(log_weights).all()):
        raise ValueError("a log weight is not finite: reward / reward_beta overflowed")
    _, weights, log_normalizer = normalize_log_weights(log_weights)
    ess_total = effective_sample_size(log_weights)
    ess_cond = effective_sample_size(log_corrections) if corrected else None

    if resample_mode == "systematic":
        indices = _systematic(weights, n_select, selection_generator)
    elif resample_mode == "multinomial":
        indices = torch.multinomial(weights, n_select, replacement=True, generator=selection_generator).tolist()
    else:
        indices = _top_k_unique(sequences, weights, n_select)
    target = ("reward tilt of the model's full-sequence distribution via exact importance weights exp(log p - log q + r / beta); "
              "finite-proposal resampling approximates it" if corrected else
              "reward tilt of the ACTUAL decoder proposal (no proposal-probability correction); finite-proposal resampling approximates it")
    allowed = [] if allowed_residues_by_site is None else [[chain, index, "".join(sorted(letters))]
                                                           for (chain, index), letters in sorted(allowed_residues_by_site.items())]
    config = {"n_proposals": n_proposals, "n_select": n_select, "reward_beta": reward_beta, "temperature": temperature, "top_p": top_p,
              "steps": steps, "allowed_residues_by_site": allowed, "include_piggen_cond_correction": include_piggen_cond_correction,
              "resample_mode": resample_mode, "batch_size": batch_size, "policy": type(policy).__name__}
    return SIRResult(
        sampled=sampled, rewards=tuple(rewards), log_corrections=None if log_corrections is None else tuple(log_corrections.tolist()),
        log_weights=tuple(log_weights.tolist()), normalized_weights=tuple(weights.tolist()), log_normalizer=log_normalizer,
        selected_indices=tuple(int(index) for index in indices), ess_total=ess_total, ess_fraction=ess_total / n_proposals,
        ess_cond=ess_cond, scorer_calls=len(rewards), scorer_batches=batches, cond_correction_applied=corrected,
        full_support=top_p == 1.0, selection=_SELECTION_TAGS[resample_mode], target_semantics=target, seed=resolved_seed, config=config)
