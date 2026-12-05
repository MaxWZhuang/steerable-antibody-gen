"""DPO and reward-weighted-regression (RWR) arithmetic on already-computed sequence scores.

Both losses take one-dimensional floating score tensors that are aligned (same shape, same device, no broadcasting), nonempty and
finite, and return a scalar loss with its graph plus detached float diagnostics. The policy score tensors keep their graph; every
reference score, reward and weight is detached.

* DPO:  ``m_i = beta [(s_theta(x+) - s_ref(x+)) - (s_theta(x-) - s_ref(x-))]``, ``L = -mean_i logsigmoid(m_i)``.
* RWR:  ``w = softmax((r - max r) / tau)`` over the WHOLE panel, ``L = -sum_i w_i s_theta(x_i)``. Over full-AR scores this is a
  weighted JOINT log likelihood, not conditional MLE (the scaffold-dependent normaliser is omitted). Over DPLM scores it is a
  weighted pseudo-log-likelihood surrogate.

A nonzero ``kl_coef`` is a narrow FINITE-PANEL regulariser, ``D(softmax(s_ref) || softmax(s_theta))`` over the rows supplied. It is
not the fresh-context KL anchor (that is :func:`~smallAntibodyGen.posttrain.logprob.forward_kl` on fresh reference draws); the
trainer therefore always uses ``kl_coef=0`` here and adds the fresh-draw anchor separately.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .logprob import categorical_forward_kl, check_number


@dataclass(frozen=True, eq=False)
class LossResult:
    """A scalar loss (with its graph) and detached diagnostics."""

    loss: torch.Tensor
    metrics: dict

    def __post_init__(self):
        if not isinstance(self.loss, torch.Tensor):
            raise TypeError(f"loss is a Tensor, got {type(self.loss).__name__}")
        if self.loss.ndim != 0 or not self.loss.is_floating_point():
            raise ValueError(f"loss is a scalar floating tensor, got shape {tuple(self.loss.shape)} dtype {self.loss.dtype}")
        if not isinstance(self.metrics, dict):
            raise TypeError(f"metrics is a dict, got {type(self.metrics).__name__}")
        for key, value in self.metrics.items():
            if type(key) is not str or type(value) is not float:
                raise TypeError(f"metrics maps text to built-in floats, got {key!r}: {type(value).__name__}")


def _check_vector(name: str, value) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} is a Tensor, got {type(value).__name__}")
    if value.ndim != 1:
        raise ValueError(f"{name} is one-dimensional, got shape {tuple(value.shape)}")
    if not value.is_floating_point():
        raise ValueError(f"{name} is floating point, got {value.dtype}")
    if value.numel() == 0:
        raise ValueError(f"{name} is nonempty")
    if not bool(torch.isfinite(value.detach()).all()):
        raise ValueError(f"{name} holds a NaN or infinite value")
    return value


def _check_aligned(**vectors: torch.Tensor) -> None:
    names = list(vectors)
    first = vectors[names[0]]
    for name in names[1:]:
        other = vectors[name]
        if other.shape != first.shape:
            raise ValueError(f"{name} has shape {tuple(other.shape)} but {names[0]} has {tuple(first.shape)}: nothing is broadcast")
        if other.device != first.device:
            raise ValueError(f"{name} is on {other.device} but {names[0]} is on {first.device}")


def dpo_loss(policy_pos: torch.Tensor, policy_neg: torch.Tensor, ref_pos: torch.Tensor, ref_neg: torch.Tensor, *,
             beta: float) -> LossResult:
    """DPO over aligned preference pairs. Metrics: ``mean_margin`` (mean of the beta-scaled margin ``m``), ``reward_accuracy``
    (``mean(m > 0)``: a tie is not a win), ``tie_fraction`` (``mean(m == 0)``) and ``loss``. Reference inputs are detached."""
    beta = check_number("beta", beta, positive=True)
    pp = _check_vector("policy_pos", policy_pos)
    pn = _check_vector("policy_neg", policy_neg)
    rp = _check_vector("ref_pos", ref_pos)
    rn = _check_vector("ref_neg", ref_neg)
    _check_aligned(policy_pos=pp, policy_neg=pn, ref_pos=rp, ref_neg=rn)
    margin = beta * ((pp.to(torch.float64) - rp.detach().to(torch.float64)) - (pn.to(torch.float64) - rn.detach().to(torch.float64)))
    loss = -F.logsigmoid(margin).mean()
    scaled = margin.detach()
    metrics = {"loss": float(loss.detach()), "mean_margin": float(scaled.mean()),
               "reward_accuracy": float((scaled > 0).to(torch.float64).mean()),
               "tie_fraction": float((scaled == 0).to(torch.float64).mean())}
    return LossResult(loss=loss, metrics=metrics)


def rwr_weights(rewards: torch.Tensor, temperature: float) -> torch.Tensor:
    """``softmax((r - max r) / temperature)`` in float64, detached: the Boltzmann weights over the WHOLE panel."""
    rewards = _check_vector("rewards", rewards)
    temperature = check_number("temperature", temperature, positive=True)
    r = rewards.detach().to(torch.float64)
    return torch.softmax((r - r.max()) / temperature, dim=0)


def rwr_loss(policy_lp: torch.Tensor, ref_lp: torch.Tensor, rewards: torch.Tensor, *, temperature: float,
             kl_coef: float = 0.0) -> LossResult:
    """``L = -sum_i w_i s_theta(x_i) + kl_coef * D(softmax(s_ref) || softmax(s_theta))`` with detached Boltzmann weights ``w``.

    Metrics: ``weight_ess`` (``1 / sum w^2``), ``weight_entropy`` (nats), ``weighted_reward``, ``weighted_log_prob``,
    ``rwr_loss`` and ``loss``, ``kl_coef``, and ``finite_panel_fkl``: the finite-panel forward KL of the supplied rows (a diagnostic
    when ``kl_coef == 0``; it enters the loss only when ``kl_coef > 0``)."""
    temperature = check_number("temperature", temperature, positive=True)
    kl_coef = check_number("kl_coef", kl_coef, nonnegative=True)
    s = _check_vector("policy_lp", policy_lp)
    ref = _check_vector("ref_lp", ref_lp)
    r = _check_vector("rewards", rewards)
    _check_aligned(policy_lp=s, ref_lp=ref, rewards=r)
    weights = rwr_weights(r, temperature).to(s.device)
    policy = s.to(torch.float64)
    task = -(weights * policy).sum()
    if kl_coef > 0.0:
        panel_kl = categorical_forward_kl(ref.detach(), policy)
        loss = task + kl_coef * panel_kl
    else:
        with torch.no_grad():
            panel_kl = categorical_forward_kl(ref.detach(), policy.detach())
        loss = task
    with torch.no_grad():
        r64 = r.detach().to(torch.float64)
        metrics = {"loss": float(loss.detach()), "rwr_loss": float(task.detach()), "kl_coef": float(kl_coef),
                   "finite_panel_fkl": float(panel_kl.detach()),
                   "weight_ess": float(1.0 / (weights * weights).sum()),
                   "weight_entropy": float(-torch.special.xlogy(weights, weights).sum()),
                   "weighted_reward": float((weights * r64.to(weights.device)).sum()),
                   "weighted_log_prob": float((weights * policy.detach()).sum())}
    return LossResult(loss=loss, metrics=metrics)
