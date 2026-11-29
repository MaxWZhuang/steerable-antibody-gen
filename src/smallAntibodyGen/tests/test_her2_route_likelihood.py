"""Analytic controls for the measured interval likelihood and its gradients."""
import math

import pytest
import torch

from smallAntibodyGen.models.her2_routes_heads import ObservationHeads, interval_log_probability


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_observation_kinds_share_analytic_values_and_point_gradient(dtype):
    mu = torch.zeros(5, dtype=dtype, requires_grad=True)
    scale = torch.ones_like(mu, requires_grad=True)
    lo = torch.tensor([1, -math.inf, 0, -math.inf, 0], dtype=dtype)
    hi = torch.tensor([1, 0, math.inf, math.inf, 0.00001], dtype=dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        values = interval_log_probability(mu, scale, lo, hi, finite_lower=lo.isfinite(),
                                          finite_upper=hi.isfinite())
    expected = [-0.5 - math.log(2*math.pi)/2, math.log(0.5), math.log(0.5), 0,
                math.log(math.erf(float(hi[-1]) / math.sqrt(2)) / 2)]
    assert values.tolist() == pytest.approx(expected, abs=2e-6)
    values.sum().backward()
    assert mu.grad[:4].tolist() == pytest.approx([1, -math.sqrt(2/math.pi),
                                                  math.sqrt(2/math.pi), 0], abs=0.003)
    assert scale.grad.isfinite().all() and scale.grad[0] == 0


def test_fractional_weight_and_ineligible_nan_through_actual_head():
    head = ObservationHeads(2, assays=["test"], width=3)
    x = torch.tensor([[1., -1.], [float("nan"), 0.]])
    lo = torch.tensor([1., 2.])
    hi = torch.tensor([1., 0.])
    finite = torch.tensor([True, True])
    ids = torch.tensor([0, -1])
    loss, count = head.interval_loss(x, lo, hi, finite, finite, ids, torch.tensor([.25, 0.]))
    expected = .5 * (1 - head.latent(x[:1]).item())**2 + .5 * math.log(2*math.pi)
    assert count == 1 and loss.item() == pytest.approx(expected)
    loss.backward()
    assert all(p.grad.isfinite().all() for p in head.parameters() if p.grad is not None)
    with pytest.raises(ValueError, match="Inverted"):
        head.interval_loss(x[:1], lo[:1] + 1, hi[:1], finite[:1], finite[:1], ids[:1],
                           torch.ones(1))


def test_extreme_right_tail_has_the_correct_location_gradient():
    mu = torch.tensor([0.], requires_grad=True)
    bound = torch.tensor([8000.])
    value = interval_log_probability(mu, torch.ones(1), bound, bound,
                                     finite_lower=torch.tensor([True]), finite_upper=torch.tensor([False]))
    value.backward()
    # For a standard normal, z < phi(z)/sf(z) < z + 1/z for positive z.
    assert mu.grad.item() == pytest.approx(8000., abs=.001)
