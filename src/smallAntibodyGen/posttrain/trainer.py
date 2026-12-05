"""Parameter selection and memory-bounded optimisation for steered post-training.

``train_steered_policy`` optimises a policy against a frozen reference with one of three objectives:

* ``"dpo"``      explicit preference pairs, no anchor;
* ``"dpo_fkl"``  the same pairs plus a fresh-draw forward-KL anchor;
* ``"rwr_fkl"``  reward-weighted regression plus the same anchor.

Every anchored step draws FRESH samples from the frozen reference (``temperature=1``, ``top_p=1``, every canonical residue
allowed at every edit site) from a private CPU generator that advances across steps; the anchor is
``fkl_weight * mean_i KL_i`` with ``KL_i`` from :func:`~smallAntibodyGen.posttrain.logprob.forward_kl`. What that anchor means
statistically depends on the mode and is recorded in the result (``KL_INTERPRETATIONS``).

Memory. ``forward_batch_size`` bounds the NATIVE ROWS of every forward (sequences for p-IgGen, masked edit-site views for DPLM).
Eval mode disables the existing training-gated activation checkpointing, so the bound comes from real chunking: DPO first scores
the pairs without a graph, forms the analytical loss coefficients ``dL/ds`` on detached scores, then replays the scores chunk by
chunk and backpropagates each chunk immediately. No optimiser update happens between the passes and eval forwards are
deterministic, so this is the same gradient as ordinary DPO. RWR weights are computed ONCE over all ``N`` labelled rows and a
minibatch ``B`` contributes ``-(N / |B|) sum_{i in B} w_i s_theta(x_i)``.

The result holds metrics and provenance, never the model or optimiser. The caller keeps the updated policy and uses the existing
checkpoint APIs.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Literal

import torch

from ..policies.base import AntibodySequence, digest
from ..policies.dplm import _require_adapters_declared
from ..policies.piggen import PIgGenPolicy, _shares_storage
from .logprob import (
    KL_INTERPRETATIONS, KL_KINDS, ObjectiveMode, Policy, check_antibodies, check_int, check_mode, check_number, check_policy,
    check_policy_pair, check_template, derive_seed, preflight_rows, replay_forward_kl, replay_weighted_scores,
    require_common_frame, require_frozen_reference, sequence_log_probs,
)
from .objectives import dpo_loss, rwr_weights

METHODS = ("dpo", "dpo_fkl", "rwr_fkl")

_TASK_SEMANTICS = {
    ("dpo", "exact_ar_full"): "DPO over full-sequence AR log likelihood; a pair that shares one scaffold cancels the conditional normaliser",
    ("dpo", "exact_ar_edit_tf"): "DPO over teacher-forced edit-proposal log probabilities (not the full-context conditional likelihood)",
    ("dpo", "masked_pll_edit"): "DPO over DPLM masked pseudo-log-likelihood: a preference surrogate, not a likelihood",
    ("rwr", "exact_ar_full"): "reward-weighted JOINT log likelihood; not conditional MLE (the scaffold-dependent normaliser is omitted)",
    ("rwr", "exact_ar_edit_tf"): "reward-weighted teacher-forced edit-proposal log likelihood (not the full-context likelihood)",
    ("rwr", "masked_pll_edit"): "reward-weighted DPLM pseudo-log-likelihood surrogate",
}


# ---------------------------------------------------------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class PosttrainResult:
    """Metrics and provenance of one training run (never the model or the optimiser)."""

    method: str
    mode: str
    semantics: dict
    config: dict
    selected_parameter_names: tuple
    selected_tensors: int
    selected_elements: int
    parameter_aliases: dict
    completed_steps: int
    training_rows: int
    training_pairs: int
    fresh_reference_draws: int
    policy_sha256_before: str
    policy_sha256_after: str
    reference_sha256_before: str
    reference_sha256_after: str
    policy_config_sha256_before: str
    policy_config_sha256_after: str
    reference_config_sha256_before: str
    reference_config_sha256_after: str
    movement: dict
    history: tuple

    def document(self) -> dict:
        """A fresh JSON-native dictionary (accepted by ``json.dumps(..., allow_nan=False)``)."""
        document = {name: getattr(self, name) for name in self.__dataclass_fields__}
        return json.loads(json.dumps(document, allow_nan=False))


# ---------------------------------------------------------------------------------------------------------------------------
# parameter selection
# ---------------------------------------------------------------------------------------------------------------------------

def _names_by_id(model: torch.nn.Module) -> dict:
    names: dict = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(parameter), []).append(name)
    return names


def _storage_key(tensor: torch.Tensor):
    return tensor.device, tensor.untyped_storage().data_ptr()


def _require_distinct_storage(selected: list, names: list) -> None:
    groups: dict = {}
    for name, parameter in zip(names, selected):
        groups.setdefault(_storage_key(parameter), []).append((name, parameter))
    for group in groups.values():
        for index, (name, parameter) in enumerate(group):
            for other_name, other in group[index + 1:]:
                if _shares_storage(parameter, other):
                    raise ValueError(f"the selected parameters {name} and {other_name} overlap in storage: they would be updated twice")


def trainable_parameters(policy: Policy, *, parameters: list | None = None, piggen_top_k: int | None = None) -> list:
    """The parameters an optimiser may move.

    DPLM default: the ``lora_A`` / ``lora_B`` tensors of the declared attached adapters (condition tables only if passed
    explicitly). p-IgGen default: every model parameter; ``piggen_top_k=K``: the last ``K`` ``gpt_neox`` layers plus
    ``embed_out`` (final layer norm and lower layers stay frozen; a tied output head also selects its shared input embedding).
    An explicit list holds unique, nonempty, floating ``Parameter`` objects owned by this model; a tied alias of an already
    selected parameter is deduplicated by identity."""
    check_policy("policy", policy)
    model = policy.model
    names_by_id = _names_by_id(model)
    if parameters is not None:
        if piggen_top_k is not None:
            raise ValueError("pass an explicit parameters list or piggen_top_k, not both")
        if not isinstance(parameters, (list, tuple)):
            raise TypeError(f"parameters is a list of Parameter objects, got {type(parameters).__name__}")
        chosen, seen = [], set()
        for index, parameter in enumerate(parameters):
            if not isinstance(parameter, torch.nn.Parameter):
                raise TypeError(f"parameters[{index}] is a torch.nn.Parameter, got {type(parameter).__name__}")
            key = id(parameter)
            if key not in names_by_id:
                raise ValueError(f"parameters[{index}] is not a parameter of this policy's model")
            if key in seen:
                if len(names_by_id[key]) > 1:
                    continue                                    # an intentional tied alias of a parameter already selected
                raise ValueError(f"parameters[{index}] repeats an earlier entry")
            seen.add(key)
            chosen.append(parameter)
        if not chosen:
            raise ValueError("parameters is empty")
    elif isinstance(policy, PIgGenPolicy):
        if piggen_top_k is None:
            chosen = list(model.parameters())
        else:
            top_k = check_int("piggen_top_k", piggen_top_k)
            layers = list(model.gpt_neox.layers)
            if top_k > len(layers):
                raise ValueError(f"piggen_top_k={top_k} but the model has {len(layers)} layers")
            chosen, seen = [], set()
            for parameter in [p for layer in layers[-top_k:] for p in layer.parameters()] + list(model.embed_out.parameters()):
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    chosen.append(parameter)
    else:
        if piggen_top_k is not None:
            raise ValueError("piggen_top_k applies to a p-IgGen policy")
        _require_adapters_declared(model)
        modules = model.native.lora_modules() if model.is_lora else {}
        if not modules:
            raise ValueError("this DPLM policy declares no attached LoRA adapter: pass the parameters to train explicitly")
        chosen = [parameter for module in modules.values() for parameter in (module.lora_A, module.lora_B)]
    for parameter in chosen:
        if not parameter.is_floating_point() or parameter.numel() == 0:
            raise ValueError("a selected parameter is nonempty and floating point")
    names = [names_by_id[id(parameter)][0] for parameter in chosen]
    _require_distinct_storage(chosen, names)
    return chosen


def _names_and_aliases(model: torch.nn.Module, selected: list) -> tuple:
    names_by_id = _names_by_id(model)
    names, aliases = [], {}
    for parameter in selected:
        group = names_by_id[id(parameter)]
        names.append(group[0])
        if len(group) > 1:
            aliases[group[0]] = list(group[1:])
    return names, aliases


def _require_no_reference_overlap(selected: list, names: list, ref_model: torch.nn.Module) -> None:
    """Reject a selected tensor whose bytes overlap ANY reference parameter or buffer: a LoRA reference legitimately shares its
    frozen base storage with the policy, and unfreezing that base would corrupt the reference."""
    index: dict = {}
    members = [(f"parameter {name}", tensor) for name, tensor in ref_model.named_parameters(remove_duplicate=False)]
    members += [(f"buffer {name}", tensor) for name, tensor in ref_model.named_buffers(remove_duplicate=False)]
    for label, tensor in members:
        if tensor.numel():
            index.setdefault(_storage_key(tensor), []).append((label, tensor))
    for name, parameter in zip(names, selected):
        for label, tensor in index.get(_storage_key(parameter), ()):
            if _shares_storage(parameter, tensor):
                raise ValueError(f"the selected parameter {name} shares storage with the reference's {label}: training it would "
                                 "move the frozen reference")


def _require_truthful_lineage(policy) -> None:
    lineage = policy.lineage
    expected = "lora" if (not isinstance(policy, PIgGenPolicy) and policy.model.is_lora) else "full"
    if lineage.stage != "posttrained" or lineage.adapter_kind != expected:
        raise ValueError(f"the policy's lineage says stage={lineage.stage!r}, adapter_kind={lineage.adapter_kind!r}, but these weights are about "
                         f"to be updated: build the policy with ModelLineage(stage='posttrained', adapter_kind={expected!r})")


# ---------------------------------------------------------------------------------------------------------------------------
# input checks
# ---------------------------------------------------------------------------------------------------------------------------

def _check_pairs(pairs, rows: int) -> list:
    if pairs is None:
        raise ValueError("this method needs explicit preference pairs")
    if not isinstance(pairs, (list, tuple)):
        raise TypeError(f"pairs is a list of (positive_index, negative_index) tuples, got {type(pairs).__name__}")
    if not pairs:
        raise ValueError("pairs is nonempty")
    checked = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)):
            raise TypeError(f"pairs[{index}] is a (positive_index, negative_index) tuple, got {type(pair).__name__}")
        if len(pair) != 2:
            raise ValueError(f"pairs[{index}] holds two indices, got {len(pair)}")
        for value in pair:
            if type(value) is not int:
                raise TypeError(f"pairs[{index}] holds ints (not bool, float or text), got {type(value).__name__}")
        positive, negative = pair
        if not (0 <= positive < rows and 0 <= negative < rows):
            raise ValueError(f"pairs[{index}]={tuple(pair)} indexes outside the {rows} sequences")
        if positive == negative:
            raise ValueError(f"pairs[{index}] pairs a sequence with itself")
        checked.append((positive, negative))
    return checked


def _check_rewards(rewards, rows: int) -> torch.Tensor:
    if rewards is None:
        raise ValueError("rwr_fkl needs one reward per sequence")
    if not isinstance(rewards, torch.Tensor):
        raise TypeError(f"rewards is a Tensor, got {type(rewards).__name__}")
    if rewards.ndim != 1 or not rewards.is_floating_point() or rewards.shape[0] != rows:
        raise ValueError(f"rewards is a floating vector with one entry per sequence ({rows}), got shape {tuple(rewards.shape)} "
                         f"dtype {rewards.dtype}")
    if not bool(torch.isfinite(rewards).all()):
        raise ValueError("rewards are finite")
    return rewards.detach().to("cpu", torch.float64)


def _resolve_reference_steps(policy, template, steps):
    if isinstance(policy, PIgGenPolicy):
        if steps is not None:
            raise ValueError("p-IgGen is autoregressive: reference_steps is a DPLM decoding setting and must be None")
        return None
    sites = len(template.edit_sites)
    if steps is None:
        return sites
    steps = check_int("reference_steps", steps)
    if steps > sites:
        raise ValueError(f"reference_steps is between 1 and the {sites} edit sites, got {steps}")
    return steps


# ---------------------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------------------

def train_steered_policy(
    policy: Policy,
    ref_policy: Policy,
    template: AntibodySequence,
    sequences: list,
    *,
    method: Literal["dpo", "dpo_fkl", "rwr_fkl"],
    mode: ObjectiveMode,
    pairs: list | None = None,
    rewards: torch.Tensor | None = None,
    parameters: list | None = None,
    piggen_top_k: int | None = None,
    train_steps: int,
    lr: float,
    beta: float = 0.1,
    temperature: float = 1.0,
    fkl_weight: float = 0.0,
    fkl_samples: int = 8,
    reference_steps: int | None = None,
    batch_size: int = 32,
    forward_batch_size: int = 8,
    max_grad_norm: float = 1.0,
    seed: int = 0,
) -> PosttrainResult:
    """Train ``policy`` in place against the frozen ``ref_policy``.

    ``pairs`` are ``(positive_index, negative_index)`` into ``sequences``. ``temperature`` is the RWR reward temperature and
    ``beta`` the DPO inverse temperature. ``batch_size`` counts pairs (DPO) or rows (RWR) per optimiser step; minibatches walk a
    fresh private permutation per epoch, so the last one of an epoch can be smaller. Adam (betas ``(0.9, 0.999)``, eps ``1e-8``,
    no weight decay, no scheduler) steps once per minibatch after global-norm clipping. Everything is validated before any
    forward, draw or optimiser mutation that the arguments alone can decide."""
    check_policy_pair(policy, ref_policy)
    check_template(template)
    sequences = check_antibodies("sequences", sequences)
    if type(method) is not str:
        raise TypeError(f"method is text, got {type(method).__name__}")
    if method not in METHODS:
        raise ValueError(f"method is one of {list(METHODS)}, got {method!r}")
    mode = check_mode(policy, mode)
    train_steps = check_int("train_steps", train_steps)
    lr = check_number("lr", lr, positive=True)
    beta = check_number("beta", beta, positive=True)
    temperature = check_number("temperature", temperature, positive=True)
    fkl_weight = check_number("fkl_weight", fkl_weight, nonnegative=True)
    fkl_samples = check_int("fkl_samples", fkl_samples)
    batch_size = check_int("batch_size", batch_size)
    forward_batch_size = check_int("forward_batch_size", forward_batch_size)
    max_grad_norm = check_number("max_grad_norm", max_grad_norm, positive=True)
    seed = check_int("seed", seed, minimum=0)
    if seed >= 2 ** 64:
        raise ValueError(f"seed is in [0, 2**64), got {seed}")
    require_common_frame(template, sequences, "sequences")
    total_rows = len(sequences)
    if method == "rwr_fkl":
        if pairs is not None:
            raise ValueError("rwr_fkl takes one reward per sequence, not preference pairs")
        reward_vector, pair_list, rows = _check_rewards(rewards, total_rows), [], total_rows
    else:
        if rewards is not None:
            raise ValueError(f"{method} takes preference pairs, not rewards")
        reward_vector, pair_list = None, _check_pairs(pairs, total_rows)
        rows = len(pair_list)
    if method == "dpo" and fkl_weight != 0.0:
        raise ValueError("dpo has no anchor: fkl_weight must be 0 (use dpo_fkl)")
    if method != "dpo" and not fkl_weight > 0.0:
        raise ValueError(f"{method} needs fkl_weight > 0")
    anchored = fkl_weight > 0.0
    resolved_steps = _resolve_reference_steps(policy, template, reference_steps)

    _require_truthful_lineage(policy)
    selected = trainable_parameters(policy, parameters=parameters, piggen_top_k=piggen_top_k)
    names, aliases = _names_and_aliases(policy.model, selected)
    _require_no_reference_overlap(selected, names, ref_policy.model)
    require_frozen_reference(ref_policy)
    for name, parameter in zip(names, selected):
        if parameter.grad is not None:
            raise ValueError(f"the selected parameter {name} arrives with an accumulated gradient: clear it first")
    for held in (policy, ref_policy):                                  # every refusal a scoring call can raise, before any forward
        preflight_rows(held, sequences, mode=mode, batch_size=forward_batch_size)
        preflight_rows(held, [template], mode=mode, batch_size=forward_batch_size)

    policy_sha_before, reference_sha_before = policy.state_sha256(), ref_policy.state_sha256()
    policy_config_before, reference_config_before = digest(policy.effective_config()), digest(ref_policy.effective_config())

    order_seed, reference_seed = derive_seed(seed, "order"), derive_seed(seed, "reference")
    order_generator = torch.Generator().manual_seed(order_seed)
    reference_generator = torch.Generator().manual_seed(reference_seed)
    flags = [(parameter, parameter.requires_grad) for parameter in policy.model.parameters()]
    selected_ids = {id(parameter) for parameter in selected}
    history, fresh_draws, updated, degenerate = [], 0, 0, 0
    ever_moved = [False] * len(selected)
    queue: list = []
    try:
        for parameter, _ in flags:
            parameter.requires_grad_(id(parameter) in selected_ids)
        optimizer = torch.optim.Adam(selected, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        with torch.enable_grad():
            if method == "rwr_fkl":
                global_weights = rwr_weights(reward_vector, temperature)          # ONCE, over all N labelled rows
            else:
                used = sorted({index for pair in pair_list for index in pair})
                with torch.no_grad():
                    reference_values = sequence_log_probs(ref_policy, [sequences[i] for i in used], mode=mode,
                                                          batch_size=forward_batch_size).values
                reference_table = {index: reference_values[position] for position, index in enumerate(used)}
            for step in range(train_steps):
                optimizer.zero_grad(set_to_none=True)
                if not queue:
                    queue = torch.randperm(rows, generator=order_generator).tolist()
                batch, queue = queue[:batch_size], queue[batch_size:]
                record = {"step": step, "batch_rows": len(batch)}
                if method == "rwr_fkl":
                    coefficients = -(total_rows / len(batch)) * global_weights[batch]
                    scores = replay_weighted_scores(policy, [sequences[i] for i in batch], coefficients, mode=mode,
                                                    batch_size=forward_batch_size)
                    task_value = float((coefficients * scores).sum())
                    record["batch_weight_mass"] = float(global_weights[batch].sum())
                else:
                    positives = [sequences[pair_list[k][0]] for k in batch]
                    negatives = [sequences[pair_list[k][1]] for k in batch]
                    with torch.no_grad():
                        positive_scores = sequence_log_probs(policy, positives, mode=mode, batch_size=forward_batch_size).values
                        negative_scores = sequence_log_probs(policy, negatives, mode=mode, batch_size=forward_batch_size).values
                    device = positive_scores.device
                    reference_positive = torch.stack([reference_table[pair_list[k][0]] for k in batch]).to(device)
                    reference_negative = torch.stack([reference_table[pair_list[k][1]] for k in batch]).to(device)
                    leaf_positive = positive_scores.detach().clone().requires_grad_(True)
                    leaf_negative = negative_scores.detach().clone().requires_grad_(True)
                    result = dpo_loss(leaf_positive, leaf_negative, reference_positive, reference_negative, beta=beta)
                    result.loss.backward()                                     # analytical dL/ds on detached scores
                    replayed = replay_weighted_scores(policy, positives + negatives, torch.cat([leaf_positive.grad, leaf_negative.grad]),
                                                      mode=mode, batch_size=forward_batch_size)
                    if not bool(torch.isfinite(replayed).all()):
                        raise ValueError(f"step {step}: the replayed score is not finite; no step was taken")
                    task_value = float(result.loss.detach())
                    for key in ("mean_margin", "reward_accuracy", "tie_fraction"):
                        record[key] = result.metrics[key]
                anchor_value = 0.0
                if anchored:
                    drawn = ref_policy.sample(template, n_samples=fkl_samples, temperature=1.0, top_p=1.0, seed=reference_generator,
                                              steps=resolved_steps, allowed_residues_by_site=None, batch_size=forward_batch_size)
                    fresh_draws += len(drawn.sequences)
                    kl_values = replay_forward_kl(policy, ref_policy, list(drawn.sequences), mode=mode, batch_size=forward_batch_size,
                                                  scale=fkl_weight / len(drawn.sequences))
                    anchor_value = float(kl_values.mean())
                total_value = task_value + fkl_weight * anchor_value
                if not math.isfinite(total_value):
                    raise ValueError(f"step {step}: the loss is not finite (task {task_value!r}, anchor {anchor_value!r}); no step was taken")
                grad_norm = float(torch.nn.utils.clip_grad_norm_(selected, max_grad_norm))
                if not math.isfinite(grad_norm):
                    raise ValueError(f"step {step}: the gradient norm is not finite; no step was taken")
                moved = 0
                is_degenerate = grad_norm == 0.0
                if is_degenerate:
                    degenerate += 1                                            # nothing to follow: record it, take no optimiser step
                else:
                    before = [parameter.detach().clone() for parameter in selected]
                    optimizer.step()
                    changed = [not torch.equal(parameter.detach(), old) for parameter, old in zip(selected, before)]
                    moved = sum(changed)
                    if not moved:
                        raise RuntimeError(f"step {step}: a finite nonzero gradient (norm {grad_norm}) moved no selected parameter")
                    ever_moved = [seen or now for seen, now in zip(ever_moved, changed)]
                    updated += 1
                record.update({"task_loss": task_value, "anchor_kl_mean": anchor_value, "total_loss": total_value,
                               "grad_norm": grad_norm, "clipped": grad_norm > max_grad_norm, "degenerate": is_degenerate,
                               "moved_tensors": moved})
                history.append(record)
    finally:
        for parameter in selected:
            parameter.grad = None
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        reference_sha_after = ref_policy.state_sha256()
        reference_config_after = digest(ref_policy.effective_config())
        if reference_sha_after != reference_sha_before:
            raise RuntimeError("the frozen reference's state changed during training")
        if reference_config_after != reference_config_before:
            raise RuntimeError("the frozen reference's effective configuration changed during training")
        if any(parameter.grad is not None for parameter in ref_policy.model.parameters()):
            raise RuntimeError("the frozen reference accumulated a gradient during training")

    policy_sha_after = policy.state_sha256()
    policy_config_after = digest(policy.effective_config())
    if policy_config_after != policy_config_before:
        raise RuntimeError("the policy's effective configuration changed during training")
    if (policy_sha_after != policy_sha_before) != (updated > 0):
        raise RuntimeError(f"{updated} optimiser steps were taken but the policy state "
                           f"{'did not change' if updated else 'changed'}")
    semantics = {"task": _TASK_SEMANTICS[("rwr" if method == "rwr_fkl" else "dpo", mode)],
                 "anchor": ({"kind": KL_KINDS[mode], "interpretation": KL_INTERPRETATIONS[mode],
                             "weight": fkl_weight, "fresh_draws_per_step": fkl_samples,
                             "draw": "ref_policy.sample at temperature=1, top_p=1, every canonical residue allowed at every edit site"}
                            if anchored else None)}
    config = {"method": method, "mode": mode, "train_steps": train_steps, "lr": lr, "beta": beta, "temperature": temperature,
              "fkl_weight": fkl_weight, "fkl_samples": fkl_samples, "reference_steps": resolved_steps, "batch_size": batch_size,
              "forward_batch_size": forward_batch_size, "max_grad_norm": max_grad_norm, "seed": seed,
              "order_stream_seed": order_seed, "reference_stream_seed": reference_seed,
              "optimizer": {"name": "Adam", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "scheduler": None},
              "rwr_weights": "softmax over all labelled rows, computed once" if method == "rwr_fkl" else None,
              "lineage": policy.lineage.document(), "piggen_top_k": piggen_top_k, "explicit_parameters": parameters is not None}
    movement = {"updated_steps": updated, "degenerate_steps": degenerate, "selected_tensors": len(selected),
                "tensors_moved_at_least_once": sum(ever_moved), "policy_state_changed": policy_sha_after != policy_sha_before,
                "reference_state_changed": False}
    return PosttrainResult(
        method=method, mode=mode, semantics=semantics, config=config, selected_parameter_names=tuple(names),
        selected_tensors=len(selected), selected_elements=int(sum(parameter.numel() for parameter in selected)),
        parameter_aliases=aliases, completed_steps=train_steps, training_rows=total_rows, training_pairs=len(pair_list),
        fresh_reference_draws=fresh_draws, policy_sha256_before=policy_sha_before, policy_sha256_after=policy_sha_after,
        reference_sha256_before=reference_sha_before, reference_sha256_after=reference_sha_after,
        policy_config_sha256_before=policy_config_before, policy_config_sha256_after=policy_config_after,
        reference_config_sha256_before=reference_config_before, reference_config_sha256_after=reference_config_after,
        movement=movement, history=tuple(history))
