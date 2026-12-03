"""Claim-level regression checks using analytic answers and independently rescaled inputs."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from smallAntibodyGen.evaluation import paired_antigen as paired
from smallAntibodyGen.experiments.her2_data import nearest_training_labels
from smallAntibodyGen.experiments import her2_routes_conditions as conditions
from smallAntibodyGen.experiments import her2_routes_serial as serial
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel comparison requires a CUDA device")
def test_cuda_amp_interval_matches_unit_gaussian():
    # Some CPU-only CLI paths assert that their process has never initialized
    # CUDA. Keep the actual kernel check in a separate pytest process.
    if "SMALLANTIBODYGEN_INTERVAL_CUDA_CHILD" not in os.environ:
        subprocess.run([sys.executable, "-m", "pytest", "-q",
                        __file__ + "::test_cuda_amp_interval_matches_unit_gaussian"],
                       env={**os.environ, "SMALLANTIBODYGEN_INTERVAL_CUDA_CHILD": "1"}, check=True)
        return
    mu = torch.tensor([0.], device="cuda", dtype=torch.float16, requires_grad=True)
    lo = torch.tensor([0.], device="cuda", dtype=torch.float64)
    hi = lo + 0.005
    with torch.autocast("cuda", dtype=torch.float16):
        value = interval_log_probability(mu, torch.ones_like(mu), lo, hi, finite_lower=lo.isfinite(),
                                         finite_upper=hi.isfinite())
    assert value.item() == pytest.approx(math.log(math.erf(.005 / math.sqrt(2)) / 2))
    value.backward()
    assert mu.grad.item() == pytest.approx(.0025, abs=3e-6)


def test_affinity_cutpoint_ties_and_censored_intervals_are_unit_invariant():
    kd = conditions.BinThresholds("affinity", "study", 1., 10., 60, "nM", "lower_is_better")
    pkd = conditions.BinThresholds("affinity", "study", 8., 9., 60, "pKD", "higher_is_better")
    for value, expected in [(0.1, "high"), (1, "mid"), (10, "low"), (100, "low")]:
        assert conditions.assign_bin(kd, value=value) == expected
        assert conditions.assign_bin(pkd, value=9 - math.log10(value)) == expected
    assert conditions.assign_bin(kd, interval=(1, 10)) is None
    assert conditions.assign_bin(kd) is None
    assert conditions.assign_bin(kd, value=float("nan")) is None
    train = np.array([1., 4., 16., 64., 256.])
    def fitted(values, scale, direction):
        return conditions.fit_bin_thresholds(values, scale=scale, direction=direction,
                                             assay="study", family="affinity", minimum_support=5)
    kd = fitted(train, "nM", "lower_is_better")
    pkd = fitted(9 - np.log10(train), "pKD", "higher_is_better")
    for raw in [1., 4., 7., 16., 64., 256.]:
        assert conditions.assign_bin(kd, value=raw) == conditions.assign_bin(pkd, value=9-np.log10(raw))


def test_direct_construct_and_inference_position_limit(monkeypatch):
    for bad_sites in [(("H", -1),), (("?", 0),), (("L", 0), ("L", 0))]:
        with pytest.raises(ValueError):
            serial.Construct("AC", "G", bad_sites)
    for residue in ["", serial.CANONICAL[:2]]:
        with pytest.raises(ValueError):
            serial.canonical_index(residue)
    sites = (("H", 0), ("L", 0))
    construct = serial.Construct("AC", "G", sites)
    assert serial.Construct("AC", "G", sites[::-1]).sites == sites[::-1]
    with pytest.raises(ValueError):
        serial.ablang_serialization(construct, order=(sites[0], sites[0]))
    assert construct.with_residues((("H", 1),), "M").heavy == "AM"
    with pytest.raises(ValueError):
        construct.with_residues((("H", -1),), "M")
    monkeypatch.setattr(serial, "PIGGEN_ID_OF_RESIDUE", {"A": 1, "C": 2, "G": 3})
    # 3 residues, 3 special tokens and 1 previously emitted residue for the last query.
    assert serial.causal_serialization(construct, max_positions=7).query_slots == (5,)
    with pytest.raises(ValueError, match="needs 7 positions"):
        serial.causal_serialization(construct, max_positions=6)


def test_paired_offset_noise_and_invalid_cohorts_cannot_enter_significance():
    records = [paired.PairedMeasurement(str(i), 0., i*1., i*1.) for i in range(4)]
    def evaluate(a, b, **declared):
        return paired.evaluate_arm(arm="test", measurements=records, score_semantics="score",
                                   scores_a=dict(zip("0123", a)), scores_b=dict(zip("0123", b)),
                                   permutations=10, bootstrap=5, **declared)
    a = np.array([0.03, 1.04, 3.15, 18.2])
    # Changed expectation: this used to assert ``is_constant`` from an implicit float64-epsilon
    # rule applied at an UNDOCUMENTED precision. A spread is now called rounding only at a
    # documented precision, and it is reported as unresolved (spread kept), not as a raw constant.
    result = evaluate(a, a + 0.1, score_precision="fp64")
    assert result["sensitivity"]["resolution"] == "unresolved_at_precision"
    assert result["sensitivity"]["variation_unresolved"] and not result["sensitivity"]["is_constant"]
    assert result["sensitivity"]["sd_predicted_delta"] > 0  # the observed spread is retained
    assert result["agreement_primary"]["spearman_rho"] is None
    assert result["agreement_primary"]["permutation_p"] is None
    assert result["agreement_primary"]["bootstrap"]["usable_draws"] == 0
    # The same stored values with no documented precision are descriptive and say so.
    unknown = evaluate(a, a + 0.1)
    assert unknown["sensitivity"]["resolution"] == "precision_unknown"
    assert unknown["agreement_primary"]["inference_status"] in {"undefined", "descriptive_precision_unknown"}
    tiny = evaluate(np.zeros(4), np.arange(4)*1e-20, score_precision="fp64")
    assert tiny["agreement_primary"]["spearman_rho"] == pytest.approx(1)
    with pytest.raises(ValueError, match="finite"):
        evaluate(a, [0, 1, np.nan, 3])
    tiny["agreement_primary"]["spearman_rho"] = np.nan
    comparison = paired.compare_arms([tiny])
    assert comparison["ranked"] == [] and comparison["undefined"][0]["permutation_p"] is None


def test_neighbour_report_uses_the_search_radius():
    train = np.zeros((1, 10), dtype=int)
    query = np.ones((1, 10), dtype=int)
    result = nearest_training_labels(query, train, [1], max_distance=1)
    assert result.strata().tolist() == [">=2"]



def test_bfloat16_observation_head_resolves_a_sub_ulp_assay_interval():
    head = ObservationHeads(2, assays=["test"], width=2).to(dtype=torch.bfloat16)
    with torch.no_grad():
        head.score.weight.zero_()
        head.score.bias.fill_(7)
        head.log_scale.zero_()
    # Both endpoints round to 7 in the representation dtype. The assay still
    # describes an interval with the normal probability mass between its bounds.
    lower = torch.tensor([7.], dtype=torch.float64)
    upper = lower + 0.005
    finite = torch.tensor([True])
    loss, count = head.interval_loss(
        torch.zeros(1, 2, dtype=torch.bfloat16), lower, upper, finite, finite,
        torch.tensor([0]), torch.ones(1),
    )
    assert count == 1
    assert loss.item() == pytest.approx(-math.log(math.erf(0.005 / math.sqrt(2)) / 2), abs=1e-9)
    loss.backward()
    assert head.score.bias.grad.item() < 0


# ---------------------------------------------------------------------------
# FIX-04: interval probability, gradients and partially observed losses.
# ---------------------------------------------------------------------------
# The reference is independent of the implementation: the spec's own gradient formulas
#   d log P / d mu    = (phi(a) - phi(b)) / (sigma P)
#   d log P / d sigma = (a phi(a) - b phi(b)) / (sigma P),   a, b the standardized endpoints,
# evaluated by mpmath at 80 digits on the exact float inputs, with P taken as an erfc/erf DIFFERENCE
# at that precision (80 digits resolves the cancellation that float64 cannot). Plain quadrature of
# the density is NOT used: at x ~ 30 it is wrong in the sixth digit, which was found the hard way.

import torch.nn.functional  # noqa: E402,F401

from smallAntibodyGen.models import her2_routes_heads as heads  # noqa: E402

mp = pytest.importorskip("mpmath")
mp.mp.dps = 80
_EPS64 = float(np.finfo(np.float64).eps)


def _phi(x):
    return mp.e ** (-x * x / 2) / mp.sqrt(2 * mp.pi)


def reference_log_probability(mu, sigma, lower, upper):
    """``(log P, d/dmu, d/dsigma)`` of ``log P(lower <= Y <= upper)`` for the exact float inputs."""
    mu, sigma = mp.mpf(mu), mp.mpf(sigma)
    a = (mp.mpf(lower) - mu) / sigma if math.isfinite(lower) else -mp.inf
    b = (mp.mpf(upper) - mu) / sigma if math.isfinite(upper) else mp.inf
    root_two = mp.sqrt(2)
    if lower == upper:
        return (-a * a / 2 - mp.log(sigma) - mp.log(mp.sqrt(2 * mp.pi)), a / sigma, (a * a - 1) / sigma)
    if math.isfinite(lower) and math.isfinite(upper):
        if a >= 0:
            mass = (mp.erfc(a / root_two) - mp.erfc(b / root_two)) / 2
        elif b <= 0:
            mass = (mp.erfc(-b / root_two) - mp.erfc(-a / root_two)) / 2
        else:
            mass = (mp.erf(b / root_two) + mp.erf(-a / root_two)) / 2
        fa, fb = _phi(a), _phi(b)
        return mp.log(mass), (fa - fb) / (sigma * mass), (a * fa - b * fb) / (sigma * mass)
    if math.isfinite(lower):
        mass, fa = mp.erfc(a / root_two) / 2, _phi(a)
        return mp.log(mass), fa / (sigma * mass), a * fa / (sigma * mass)
    if math.isfinite(upper):
        mass, fb = mp.erfc(-b / root_two) / 2, _phi(b)
        return mp.log(mass), -fb / (sigma * mass), -b * fb / (sigma * mass)
    return mp.mpf(0), mp.mpf(0), mp.mpf(0)


def run_interval(mu, sigma, lower, upper, *, dtype=torch.float64, device="cpu"):
    m = torch.tensor([mu], dtype=dtype, device=device, requires_grad=True)
    s = torch.tensor([sigma], dtype=dtype, device=device, requires_grad=True)
    lo = torch.tensor([lower if math.isfinite(lower) else 0.0], dtype=dtype, device=device)
    hi = torch.tensor([upper if math.isfinite(upper) else 0.0], dtype=dtype, device=device)
    flags = (torch.tensor([math.isfinite(lower)], device=device), torch.tensor([math.isfinite(upper)], device=device))
    value = interval_log_probability(m, s, lo, hi, finite_lower=flags[0], finite_upper=flags[1])
    value.sum().backward()
    return value.item(), m.grad.item(), s.grad.item()


INTERVAL_CASES = {
    "reported example mu=1e4 sigma=1e-3 [0, 5e-13]": (1e4, 1e-3, 0.0, 5e-13),
    "deep tail where the midpoint rule fails [1e4, 1e4+1e-7]": (0.0, 1.0, 1e4, 1e4 + 1e-7),
    "deep right tail, wide [30, 30.5]": (0.0, 1.0, 30.0, 30.5),
    "deep left tail [-40, -39.9]": (0.0, 1.0, -40.0, -39.9),
    "left tail [-12, -11.9]": (0.0, 1.0, -12.0, -11.9),
    "right tail [8, 8.0001]": (0.0, 1.0, 8.0, 8.0001),
    "one-sided narrow [2, 2.001]": (0.0, 1.0, 2.0, 2.001),
    "one-sided shallow and wide [0.5, 6]": (0.0, 1.0, 0.5, 6.0),
    "central wide [-3, 4]": (0.0, 1.0, -3.0, 4.0),
    "narrow interval straddling the mean": (0.0, 1.0, -1e-9, 2e-9),
    "scaled central": (0.5, 0.3, 0.2, 1.7),
    "exact point": (0.1, 0.7, 0.3, 0.3),
    "right-censored": (0.1, 0.7, 1.2, math.inf),
    "left-censored": (0.1, 0.7, -math.inf, -0.4),
    "fully open bounds": (0.1, 0.7, -math.inf, math.inf),
    "extreme right-censored [1e4, inf)": (0.0, 1.0, 1e4, math.inf),
}


def assert_matches_reference(got, expected, *, value_eps=4 * _EPS64, gradient_rel=1e-11, gradient_abs=1e-13):
    """Precision-aware: a few ulp on the value, a relative tolerance on each gradient (plus a floor
    for gradients that are mathematically ~0)."""
    value, d_mu, d_sigma = got
    ref_value, ref_mu, ref_sigma = (float(x) for x in expected)
    assert math.isfinite(value) and math.isfinite(d_mu) and math.isfinite(d_sigma)
    assert abs(value - ref_value) <= value_eps * abs(ref_value) + 1e-15, (value, ref_value)
    assert d_mu == pytest.approx(ref_mu, rel=gradient_rel, abs=gradient_abs * max(1.0, abs(ref_mu) ** 0))
    assert d_sigma == pytest.approx(ref_sigma, rel=gradient_rel, abs=gradient_abs)


@pytest.mark.parametrize("name", list(INTERVAL_CASES))
def test_interval_value_and_both_gradients_match_the_independent_reference(name):
    # Baseline: the reported example evaluated to a non-finite value (the log difference of two
    # equal log-CDFs), and the deep-tail midpoint case was off by 1.9e-6 in the value.
    mu, sigma, lower, upper = INTERVAL_CASES[name]
    assert_matches_reference(run_interval(mu, sigma, lower, upper), reference_log_probability(mu, sigma, lower, upper))


def test_negative_log_likelihood_reverses_both_signs_and_log_scale_adds_a_factor_of_sigma():
    mu, sigma, lower, upper = 0.4, 0.37, 0.9, 1.3
    value, d_mu, d_sigma = run_interval(mu, sigma, lower, upper)
    _, ref_mu, ref_sigma = reference_log_probability(mu, sigma, lower, upper)
    # NLL = -log P: both signs reverse. Differentiating with respect to log(sigma) multiplies by sigma.
    assert -d_mu == pytest.approx(-float(ref_mu), rel=1e-11)
    assert -d_sigma * sigma == pytest.approx(-float(ref_sigma) * sigma, rel=1e-11)
    head = ObservationHeads(2, assays=["x"], width=2).to(torch.float64)
    with torch.no_grad():
        head.score.weight.zero_(); head.score.bias.fill_(mu); head.log_scale.fill_(math.log(sigma))
    live_sigma = math.exp(head.log_scale.item())
    ones = torch.ones(1, dtype=torch.bool)
    loss, _ = head.interval_loss(torch.zeros(1, 2, dtype=torch.float64), torch.tensor([lower], dtype=torch.float64),
                                 torch.tensor([upper], dtype=torch.float64), ones, ones, torch.tensor([0]), torch.ones(1))
    loss.backward()
    _, _, ref_sigma_live = reference_log_probability(mu, live_sigma, lower, upper)
    assert loss.item() == pytest.approx(-float(reference_log_probability(mu, live_sigma, lower, upper)[0]), rel=1e-12)
    assert head.log_scale.grad.item() == pytest.approx(-float(ref_sigma_live) * live_sigma, rel=1e-10)
    assert head.score.bias.grad.item() == pytest.approx(-float(reference_log_probability(mu, live_sigma, lower, upper)[1]), rel=1e-10)


@pytest.mark.parametrize("name", ["one-sided narrow [2, 2.001]", "right tail [8, 8.0001]", "left tail [-12, -11.9]"])
def test_narrow_interval_limits_match_the_stated_closed_forms(name):
    mu, sigma, lower, upper = INTERVAL_CASES[name]
    width = (upper - lower) / sigma
    m = ((lower + upper) / 2 - mu) / sigma
    _, d_mu, d_sigma = run_interval(mu, sigma, lower, upper)
    # d/dmu -> m / sigma and d/dsigma -> (m^2 - 1) / sigma as the width shrinks; the correction is O(width^2 m^2).
    slack = max(width * width * (1 + m * m), 1e-12)
    assert d_mu == pytest.approx(m / sigma, rel=slack * 3)
    assert d_sigma == pytest.approx((m * m - 1) / sigma, rel=slack * 3)


def test_the_midpoint_density_approximation_fails_where_this_implementation_does_not():
    # Deep tail, wide enough that the density changes by e^10 across the interval: the midpoint
    # rule is wrong by orders of magnitude in the VALUE, and the error depends on width AND depth.
    mu, sigma, lower, upper = 0.0, 1.0, 200.0, 200.05
    width, mid = (upper - lower) / sigma, (lower + upper) / 2
    midpoint_rule = math.log(width) - 0.5 * mid * mid - 0.5 * math.log(2 * math.pi)
    reference = float(reference_log_probability(mu, sigma, lower, upper)[0])
    assert abs(midpoint_rule - reference) > 1.0
    assert_matches_reference(run_interval(mu, sigma, lower, upper), reference_log_probability(mu, sigma, lower, upper))


def test_the_gauss_legendre_table_is_exact_and_the_deep_tail_rule_sits_at_the_float64_floor():
    nodes, weights = heads._gauss_legendre(torch.float64, torch.device("cpu"))
    assert nodes.shape == (32,) and weights.sum().item() == pytest.approx(2.0, abs=4e-16)
    numpy_nodes, numpy_weights = np.polynomial.legendre.leggauss(32)
    np.testing.assert_allclose(nodes.numpy(), numpy_nodes, rtol=0, atol=1e-14)
    np.testing.assert_allclose(weights.numpy(), numpy_weights, rtol=1e-12, atol=0)  # NumPy's are the less accurate ones
    for power in range(0, 63, 2):  # exact for polynomials up to degree 63: integral of x^k is 2/(k+1)
        assert float((weights * nodes ** power).sum()) == pytest.approx(2.0 / (power + 1), rel=2e-15)
    # The tail integral against 80-digit quadrature, over the grid where the single-panel rule of the
    # specification measured 2.6e-14 (it does not reach its stated 1e-15; three panels reach float64's floor).
    for c in (1.0, 2.0, 5.0, 40.0, 1e3, 1e7):
        for w in (1e-9, 1e-3, 0.5, 3.0, 40.0, 1e6):
            got = float(heads._log_tail_integral(torch.tensor([c], dtype=torch.float64),
                                                 torch.tensor([w], dtype=torch.float64)))
            integrand = lambda u: mp.e ** (-mp.mpf(c) * u - u * u / 2)
            top = min(mp.mpf(w), mp.mpf(60))
            marks = sorted({mp.mpf(0), top, *[p for p in (mp.mpf(1) / (c + 1), 5 / (c + 1), 40 / (c + 1), mp.mpf(8)) if 0 < p < top]})
            exact = float(mp.log(mp.quad(integrand, marks)))
            assert abs(got - exact) <= 6 * np.spacing(abs(exact)) + 1e-15, (c, w, got, exact)


def test_open_point_censored_and_interval_kinds_agree_at_their_shared_boundaries():
    mu = 0.25
    # An interval that grows to cover everything tends to the open case; one that shrinks tends to a point.
    wide = run_interval(mu, 1.0, -60.0, 60.0)[0]
    assert wide == pytest.approx(0.0, abs=1e-15)
    right = run_interval(mu, 1.0, 1.5, math.inf)[0]
    assert run_interval(mu, 1.0, 1.5, 80.0)[0] == pytest.approx(right, abs=1e-12)
    density = run_interval(mu, 1.0, 0.8, 0.8)[0]
    lower, upper = 0.8 - 5e-10, 0.8 + 5e-10
    narrow = run_interval(mu, 1.0, lower, upper)[0]
    # The width must be the one the floats actually have: ulp(0.8) is 1.1e-16, so the nominal 1e-9
    # is off by a relative 1e-7. Subtracting nearby floats is exact (Sterbenz), so this is exact.
    assert narrow == pytest.approx(density + math.log(upper - lower), abs=1e-9)


def test_an_underflowing_log_scale_is_floored_before_exponentiation_and_the_reported_error_survives():
    # Baseline: exp(-1000) is exactly 0 in float32, and a zero scale is rejected as an invalid Gaussian.
    head = ObservationHeads(2, assays=["x"], width=2)
    with torch.no_grad():
        head.score.weight.zero_(); head.score.bias.fill_(0.5); head.log_scale.fill_(-1000.0)
    ones = torch.ones(1, dtype=torch.bool)
    args = (torch.zeros(1, 2), torch.tensor([0.5]), torch.tensor([0.5]), ones, ones, torch.tensor([0]), torch.ones(1))
    loss, rows = head.interval_loss(*args)
    assert rows == 1 and torch.isfinite(loss)
    assert loss.item() == pytest.approx(math.log(heads.MIN_OBSERVATION_SCALE) + 0.5 * math.log(2 * math.pi), abs=1e-5)
    loss.backward()
    assert head.log_scale.grad.item() == 0.0  # below the floor the learned scale cannot move the loss
    assert head.assay_scale(torch.tensor([0])).item() == pytest.approx(heads.MIN_OBSERVATION_SCALE)
    # A reported error enters in quadrature with the (floored) learned scale: sqrt(1e-3^2 + 0.04^2).
    with_error, _ = head.interval_loss(*args, reported=torch.tensor([0.04]))
    effective = math.hypot(heads.MIN_OBSERVATION_SCALE, 0.04)
    assert with_error.item() == pytest.approx(math.log(effective) + 0.5 * math.log(2 * math.pi), abs=1e-5)
    # A non-finite or non-positive reported error contributes nothing, through the same code path.
    ignored, _ = head.interval_loss(*args, reported=torch.tensor([float("nan")]))
    assert ignored.item() == pytest.approx(loss.item(), abs=1e-7)


def _grads(head):
    return {name: parameter.grad.clone() for name, parameter in head.named_parameters() if parameter.grad is not None}


def test_a_masked_nonfinite_row_leaves_loss_and_gradients_equal_to_the_active_only_run():
    torch.manual_seed(0)
    active_rep = torch.randn(3, 4)
    poisoned = torch.cat([active_rep[:1], torch.full((1, 4), float("nan")), active_rep[1:]])
    finite = torch.ones(3, dtype=torch.bool)
    lower, upper = torch.tensor([0.2, -1.0, 0.5]), torch.tensor([0.9, 1.0, 0.5])
    ids = torch.tensor([0, 0, 1])
    def build():
        head = ObservationHeads(4, assays=["a", "b"], width=3)
        torch.manual_seed(1)
        for parameter in head.parameters():
            torch.nn.init.normal_(parameter, std=0.3)
        return head
    clean, dirty = build(), build()
    c_loss, c_rows = clean.interval_loss(active_rep, lower, upper, finite, finite, ids, torch.ones(3))
    c_loss.backward()
    nan_bounds = torch.tensor([float("nan")])
    d_loss, d_rows = dirty.interval_loss(
        poisoned, torch.cat([lower[:1], nan_bounds, lower[1:]]), torch.cat([upper[:1], nan_bounds, upper[1:]]),
        torch.cat([finite[:1], torch.tensor([True]), finite[1:]]), torch.cat([finite[:1], torch.tensor([True]), finite[1:]]),
        torch.cat([ids[:1], torch.tensor([-1]), ids[1:]]), torch.tensor([1.0, 0.0, 1.0, 1.0]),
        reported=torch.tensor([0.1, float("nan"), 0.1, 0.1]))
    d_loss.backward()
    assert d_rows == c_rows == 3
    # (reported differs between runs by construction, so compare against a clean run with the same errors)
    ref = build()
    r_loss, _ = ref.interval_loss(active_rep, lower, upper, finite, finite, ids, torch.ones(3), reported=torch.tensor([0.1, 0.1, 0.1]))
    r_loss.backward()
    assert d_loss.item() == pytest.approx(r_loss.item(), abs=0)
    for name, gradient in _grads(ref).items():
        assert torch.equal(_grads(dirty)[name], gradient), name


@pytest.mark.parametrize("which", ["interval", "ordinal", "enrichment"])
def test_a_positive_weight_invalid_observation_fails_explicitly_and_a_zero_weight_one_does_not(which):
    head = ObservationHeads(3, assays=["a"], width=3)
    rep = torch.randn(4, 3)
    bad_rep = rep.clone(); bad_rep[1] = float("nan")
    ok = torch.ones(4, dtype=torch.bool)
    def call(representation, weights, **kw):
        if which == "interval":
            return head.interval_loss(representation, kw.get("lower", torch.zeros(4)), torch.ones(4), ok, ok,
                                      torch.zeros(4, dtype=torch.long), weights)
        if which == "ordinal":
            return head.ordinal_loss(representation, kw.get("classes", torch.tensor([0, 1, 2, 1])), weights)
        return head.enrichment_loss(representation, torch.tensor([0, 1]), torch.tensor([2, 3]), weights[:2])
    weights = torch.ones(4)
    with pytest.raises(ValueError):
        call(bad_rep, weights)                                   # NaN input row, positive weight
    zero_weight = torch.tensor([1.0, 0.0, 1.0, 1.0]) if which != "enrichment" else torch.tensor([1.0, 0.0, 1, 1])
    loss, rows = call(bad_rep, zero_weight)                      # same row, zero weight: simply absent
    assert torch.isfinite(loss) and rows == (3 if which != "enrichment" else 1)
    loss.backward()
    assert all(p.grad.isfinite().all() for p in head.parameters() if p.grad is not None)
    if which == "interval":
        with pytest.raises(ValueError, match="finite value"):
            call(rep, weights, lower=torch.tensor([0.0, float("nan"), 0.0, 0.0]))
    if which == "ordinal":
        with pytest.raises(ValueError, match="outside"):
            call(rep, weights, classes=torch.tensor([0, 7, 2, 1]))
        _, rows = call(rep, torch.tensor([1.0, 0.0, 1.0, 1.0]), classes=torch.tensor([0, 7, 2, 1]))
        assert rows == 3                                         # the same label on a zero-weight row is ignored
        with pytest.raises(ValueError, match="integers"):
            call(rep, weights, classes=torch.tensor([0.0, 1.0, 2.0, 1.0]))


@pytest.mark.parametrize("weights", [[1.0, float("nan"), 1.0], [1.0, -0.5, 1.0], [1.0, float("inf"), 1.0], [1.0, 1.0]])
def test_invalid_weights_are_refused_by_every_head(weights):
    head = ObservationHeads(3, assays=["a"], width=3)
    rep = torch.randn(3, 3)
    w = torch.tensor(weights)
    ok = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError):
        head.ordinal_loss(rep, torch.tensor([0, 1, 2]), w)
    with pytest.raises(ValueError):
        head.interval_loss(rep, torch.zeros(3), torch.ones(3), ok, ok, torch.zeros(3, dtype=torch.long), w)
    with pytest.raises(ValueError):
        head.enrichment_loss(rep, torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]), w)


def test_ordinal_loss_normalises_by_the_active_weight_sum_for_fractional_and_nonuniform_weights():
    head = ObservationHeads(3, assays=["a"], ordinal_classes=3, width=3)
    torch.manual_seed(2)
    rep = torch.randn(5, 3)
    classes = torch.tensor([0, 2, 1, 1, 0])
    with torch.no_grad():
        nll = -head.ordinal_log_probabilities(head.latent(rep)).gather(1, classes[:, None]).squeeze(1)
    # Nonuniform weights: the weight-normalised mean, count = positive-weight rows.
    weights = torch.tensor([0.2, 0.0, 1.5, 0.3, 1.0])
    loss, rows = head.ordinal_loss(rep, classes, weights)
    expected = float((nll.double() * weights.double()).sum() / weights.double().sum())
    assert rows == 4 and loss.item() == pytest.approx(expected, rel=1e-6)
    # One row of weight 0.25 is that row's NLL. A divisor floored at 1.0 made it 0.25 * NLL.
    single, rows = head.ordinal_loss(rep, classes, torch.tensor([0.0, 0.0, 0.25, 0.0, 0.0]))
    assert rows == 1 and single.item() == pytest.approx(nll[2].item(), rel=1e-6)
    # Twelve equal fractional weights: the mean of the NLLs, and a count of 12. The weights sum to
    # 0.96, so a count taken as int(mask.sum()) would be 0 (the same trap occurs for twelve 1/12s on
    # platforms whose float32 sum lands just under one; this fixture does not depend on that).
    rep12, classes12 = torch.randn(12, 3), torch.arange(12) % 3
    fractional = torch.full((12,), 0.08)
    equal, rows = head.ordinal_loss(rep12, classes12, fractional)
    with torch.no_grad():
        mean = float(-head.ordinal_log_probabilities(head.latent(rep12)).gather(1, classes12[:, None]).mean())
    assert int(fractional.sum()) == 0
    assert rows == 12 and equal.item() == pytest.approx(mean, rel=1e-6)


def test_enrichment_loss_projects_each_referenced_row_once_and_weights_pairs():
    head = ObservationHeads(3, assays=["a"], width=3)
    torch.manual_seed(3)
    rep = torch.randn(6, 3)
    rep[5] = float("nan")                                        # a row no active pair references
    left, right = torch.tensor([0, 1, 0, 4]), torch.tensor([2, 2, 3, 5])
    weights = torch.tensor([0.5, 2.0, 0.25, 0.0])               # the pair that touches row 5 is inactive
    loss, count = head.enrichment_loss(rep, left, right, weights)
    loss.backward()
    with torch.no_grad():
        f = head.latent(rep[:5])
        per_pair = torch.nn.functional.softplus(-(f[left[:3]] - f[right[:3]]))
        expected = float((per_pair.double() * weights[:3].double()).sum() / weights[:3].double().sum())
    assert count == 3 and loss.item() == pytest.approx(expected, rel=1e-6)
    assert all(p.grad.isfinite().all() for p in head.parameters() if p.grad is not None)
    with pytest.raises(ValueError, match="outside"):
        head.enrichment_loss(rep, torch.tensor([0, 9]), torch.tensor([1, 2]), torch.ones(2))
    inactive_bad, count = head.enrichment_loss(rep, torch.tensor([0, 9]), torch.tensor([1, 2]), torch.tensor([1.0, 0.0]))
    assert count == 1 and torch.isfinite(inactive_bad)
    with pytest.raises(ValueError, match="integers"):
        head.enrichment_loss(rep, torch.tensor([0.0, 1.0]), torch.tensor([1, 2]), torch.ones(2))


def test_empty_eligible_subsets_return_a_differentiable_zero_and_count_zero():
    head = ObservationHeads(3, assays=["a"], width=3)
    rep = torch.randn(3, 3, requires_grad=True)
    ok = torch.ones(3, dtype=torch.bool)
    outputs = [
        head.ordinal_loss(rep, torch.tensor([0, 1, 2]), torch.zeros(3)),
        head.interval_loss(rep, torch.zeros(3), torch.ones(3), ok, ok, torch.zeros(3, dtype=torch.long), torch.zeros(3)),
        head.enrichment_loss(rep, torch.tensor([0, 1]), torch.tensor([1, 2]), torch.zeros(2)),
    ]
    for loss, count in outputs:
        assert loss.item() == 0.0 and count == 0 and loss.requires_grad
        loss.backward()
    assert rep.grad is not None and not rep.grad.any()


def test_weighted_accumulation_uses_float64_where_the_device_has_it():
    values = torch.full((2_000_000,), 0.1, dtype=torch.float32)
    mean = heads._weighted_mean(values, torch.ones_like(values))
    assert mean.dtype == torch.float32 and mean.item() == float(values[0])
    # A half-precision tensor cannot hold the SUM of these (1e5 > 65504): a float16 accumulator would
    # overflow to inf, so the finite answer shows the accumulation was done in higher precision.
    half = torch.full((100,), 1000.0, dtype=torch.float16)
    pooled = heads._weighted_mean(half, torch.ones_like(half))
    assert pooled.dtype == torch.float16 and pooled.item() == 1000.0
    # Under autocast on a bf16 representation the loss is still a float32 number computed from float32 pieces.
    head = ObservationHeads(3, assays=["a"], width=3).to(torch.bfloat16)
    rep = torch.randn(64, 3, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, rows = head.ordinal_loss(rep, torch.arange(64) % 3, torch.full((64,), 1 / 64))
    assert loss.dtype == torch.float32 and rows == 64 and torch.isfinite(loss)


def test_simulated_mps_dtype_constraint_without_mps_hardware(monkeypatch):
    """Simulation only: CPU tensors, with ``_supports_float64`` forced False. It exercises the
    float32 accumulation branch that an MPS device would take. It says nothing about the Apple
    backend; the actual-hardware test below does."""
    monkeypatch.setattr(heads, "_supports_float64", lambda device: False)
    values = torch.full((100_000,), 0.1, dtype=torch.float32)
    mean = heads._weighted_mean(values, torch.ones_like(values))
    assert mean.dtype == torch.float32 and torch.isfinite(mean)
    head = ObservationHeads(3, assays=["a"], width=3)
    loss, rows = head.ordinal_loss(torch.randn(8, 3), torch.arange(8) % 3, torch.ones(8))
    assert rows == 8 and loss.dtype == torch.float32 and torch.isfinite(loss)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="actual MPS hardware is not available")
def test_actual_mps_hardware_runs_every_head_and_matches_the_reference():
    """Runs on a real MPS device. At baseline the interval likelihood raised NotImplementedError
    here (``aten::special_log_ndtr`` has no MPS kernel), even for an exact point."""
    for name in ("deep right tail, wide [30, 30.5]", "reported example mu=1e4 sigma=1e-3 [0, 5e-13]",
                 "narrow interval straddling the mean", "one-sided shallow and wide [0.5, 6]", "exact point",
                 "right-censored", "fully open bounds"):
        mu, sigma, lower, upper = INTERVAL_CASES[name]
        got = run_interval(mu, sigma, lower, upper, dtype=torch.float32, device="mps")
        ref = [float(x) for x in reference_log_probability(float(np.float32(mu)), float(np.float32(sigma)),
                                                           float(np.float32(lower)) if math.isfinite(lower) else lower,
                                                           float(np.float32(upper)) if math.isfinite(upper) else upper)]
        # float32 inputs and a float32 result: a few float32 ulp on the value, 1e-4 relative on gradients.
        assert abs(got[0] - ref[0]) <= 4 * np.finfo(np.float32).eps * abs(ref[0]) + 1e-6, name
        assert got[1] == pytest.approx(ref[1], rel=1e-4, abs=1e-5), name
        assert got[2] == pytest.approx(ref[2], rel=1e-4, abs=1e-5), name
    device = torch.device("mps")
    head = ObservationHeads(4, assays=["a", "b"], width=4).to(device)
    rep = torch.randn(6, 4, device=device)
    ok = torch.ones(6, dtype=torch.bool, device=device)
    losses = [
        head.interval_loss(rep, torch.zeros(6, device=device), torch.ones(6, device=device), ok, ok,
                           torch.tensor([0, 1, 0, 1, 0, 1], device=device), torch.ones(6, device=device))[0],
        head.ordinal_loss(rep, torch.tensor([0, 1, 2, 1, 0, 2], device=device), torch.ones(6, device=device))[0],
        head.enrichment_loss(rep, torch.tensor([0, 1, 2], device=device), torch.tensor([3, 4, 5], device=device),
                             torch.ones(3, device=device))[0],
    ]
    sum(losses).backward()
    assert all(torch.isfinite(l) and l.device.type == "mps" for l in losses)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


# ---------------------------------------------------------------------------
# FIX-05: affinity classes agree across units, censoring and the tie convention.
# ---------------------------------------------------------------------------

from decimal import Decimal  # noqa: E402

from smallAntibodyGen.experiments import her2_data  # noqa: E402


def pkd_oracle(text, exponent):
    """pKD of the decimal ``text`` (a number in a unit of 10**exponent molar), from 50-digit mpmath."""
    with mp.workdps(50):
        return float(-mp.log10(mp.mpf(text) * mp.mpf(10) ** exponent))


def as_unit(value_nm, unit):
    """The same decimal number in another unit, exactly (no binary rounding in between)."""
    if unit == "nM":
        return value_nm
    if unit == "M":
        return float(Decimal(repr(value_nm)).scaleb(-9))
    raise AssertionError(unit)


NM_COHORT = [round(0.5 * 1.25 ** i, 4) for i in range(32)]          # 32 observations, 0.5 .. ~500 nM


def fit_cohort(values, scale):
    direction = "higher_is_better" if scale == "pKD" else "lower_is_better"
    return conditions.fit_bin_thresholds(values, scale=scale, direction=direction, assay="study",
                                         family="affinity", minimum_support=32)


def test_one_physical_cohort_fits_identically_in_molar_nanomolar_and_pkd():
    in_nm = fit_cohort(NM_COHORT, "nM")
    in_m = fit_cohort([as_unit(v, "M") for v in NM_COHORT], "M")
    in_pkd = fit_cohort([pkd_oracle(repr(v), -9) for v in NM_COHORT], "pKD")
    assert in_nm.support == in_m.support == in_pkd.support == 32
    # The same decimals convert to bit-identical canonical coordinates, so the cohort is the same
    # cohort (same digest) and the interpolated cuts are the same numbers.
    assert in_nm.cohort_sha256 == in_m.cohort_sha256
    assert in_nm.canonical_cuts == in_m.canonical_cuts
    assert in_nm.canonical_cuts == pytest.approx(in_pkd.canonical_cuts, abs=2e-15)
    # Original units survive in the record, and display cutoffs are DERIVED from the stored cuts.
    assert (in_nm.scale, in_m.scale, in_pkd.scale) == ("nM", "M", "pKD")
    assert in_nm.display("nM")["lower"] == pytest.approx(in_nm.lower)
    assert in_nm.display("M")["lower"] == pytest.approx(in_m.lower, rel=1e-12)
    assert in_nm.display("pKD")["upper"] == in_nm.canonical_cuts[1]
    low_mid, mid_high = in_nm.canonical_cuts
    expected = np.quantile([pkd_oracle(repr(v), -9) for v in NM_COHORT], [1 / 3, 2 / 3])
    assert (low_mid, mid_high) == pytest.approx(tuple(expected), abs=2e-15)  # interpolated, independently recomputed
    # A different cohort is a different identity, however close.
    assert fit_cohort(NM_COHORT[:-1] + [NM_COHORT[-1] * 1.0001], "nM").cohort_sha256 != in_nm.cohort_sha256
    document = in_nm.document()
    assert document["schema"] == "bin-thresholds/2" and document["scale"] == "nM"
    assert document["tie_convention"] == "lower_quality_class" and document["coordinate"] == "pKD"
    assert document["cohort_sha256"] == in_nm.cohort_sha256


def test_every_observed_row_gets_the_same_class_in_every_unit():
    in_nm = fit_cohort(NM_COHORT, "nM")
    in_m = fit_cohort([as_unit(v, "M") for v in NM_COHORT], "M")
    in_pkd = fit_cohort([pkd_oracle(repr(v), -9) for v in NM_COHORT], "pKD")
    counts = {"low": 0, "mid": 0, "high": 0}
    for v in NM_COHORT:
        route = {conditions.assign_bin(in_nm, value=v), conditions.assign_bin(in_nm, value=as_unit(v, "M"), unit="M"),
                 conditions.assign_bin(in_m, value=v, unit="nM"), conditions.assign_bin(in_m, value=as_unit(v, "M")),
                 conditions.assign_bin(in_pkd, value=pkd_oracle(repr(v), -9)),
                 conditions.assign_bin(in_nm, value=pkd_oracle(repr(v), -9), unit="pKD")}
        assert len(route) == 1 and None not in route, (v, route)
        counts[route.pop()] += 1
    assert sum(counts.values()) == 32 and min(counts.values()) >= 10  # thirds, give or take the interpolation


@pytest.fixture()
def decade():
    """T = 1 nM (pKD 9) and W = 10 nM (pKD 8): cuts that are exact decimals in every unit."""
    return conditions.BinThresholds("affinity", "study", 1.0, 10.0, 60, "nM", "lower_is_better")


def test_exact_cutoffs_and_values_one_representable_step_either_side_in_every_unit(decade):
    assert decade.canonical_cuts == (8.0, 9.0) and decade.interpretation == "legacy_raw_units_converted_to_pkd"
    for text, expected in [("1", "mid"), ("10", "low"), ("0.5", "high"), ("3", "mid"), ("100", "low")]:
        in_nm = float(text)
        for unit, value in [("nM", in_nm), ("M", as_unit(in_nm, "M")), ("pKD", pkd_oracle(text, -9))]:
            assert conditions.assign_bin(decade, value=value, unit=unit) == expected, (text, unit)
    # One representable step either side of the tight cut T = 1 nM. In nM and M that is a relative
    # 1e-14 (log10 offset 4e-15, two float64 steps of pKD at 9); in pKD it is the adjacent float.
    below, above = 1.0 - 1e-14, 1.0 + 1e-14
    for unit in ("nM", "M"):
        assert conditions.assign_bin(decade, value=as_unit(below, unit) if unit == "M" else below, unit=unit) == "high"
        assert conditions.assign_bin(decade, value=as_unit(above, unit) if unit == "M" else above, unit=unit) == "mid"
    assert conditions.assign_bin(decade, value=float(np.nextafter(9.0, np.inf)), unit="pKD") == "high"
    assert conditions.assign_bin(decade, value=float(np.nextafter(9.0, -np.inf)), unit="pKD") == "mid"
    assert conditions.assign_bin(decade, value=float(np.nextafter(8.0, np.inf)), unit="pKD") == "mid"
    assert conditions.assign_bin(decade, value=float(np.nextafter(8.0, -np.inf)), unit="pKD") == "low"


def test_the_three_regions_and_censored_limits_at_and_inside_each_class(decade):
    # KD < T is high, T <= KD < W is mid, KD >= W is low. Hence 0 < KD < T is high and 0 < KD <= T is not.
    cases = [  # (low, high, lower_inclusive, upper_inclusive, expected)
        (None, 1.0, True, False, "high"),     # 0 < KD < T
        (None, 1.0, True, True, None),        # 0 < KD <= T  reaches KD = T, which is mid
        (None, 0.99, True, True, "high"),
        (10.0, None, True, True, "low"),      # KD >= W
        (10.0, None, False, True, "low"),     # KD > W
        (20.0, None, True, True, "low"),
        (1.0, 10.0, True, True, None),        # [T, W] reaches the low class at W
        (1.0, 10.0, True, False, "mid"),      # [T, W): T <= KD < W is exactly the mid region
        (1.0, 10.0, False, False, "mid"),
        (2.0, 5.0, True, True, "mid"),
        (0.2, 0.8, True, True, "high"),
        (0.2, 1.0, True, True, None),
        (0.2, 1.0, True, False, "high"),
        (0.0, 1.0, True, False, "high"),      # an explicit zero lower end is "no lower bound on a positive KD"
    ]
    for low, high, lo_in, hi_in, expected in cases:
        results = {}
        results["nM"] = conditions.assign_bin(decade, interval=(low, high), lower_inclusive=lo_in, upper_inclusive=hi_in)
        results["M"] = conditions.assign_bin(decade, unit="M", lower_inclusive=lo_in, upper_inclusive=hi_in,
                                             interval=(None if low is None else as_unit(low, "M"),
                                                       None if high is None else as_unit(high, "M")))
        # In pKD the endpoints reverse, and so do which end each inclusivity flag applies to.
        pkd_low = None if high is None else pkd_oracle(repr(high), -9)
        pkd_high = None if low in (None, 0.0) else pkd_oracle(repr(low), -9)
        results["pKD"] = conditions.assign_bin(decade, unit="pKD", interval=(pkd_low, pkd_high),
                                               lower_inclusive=hi_in, upper_inclusive=lo_in if low not in (None, 0.0) else False)
        assert set(results.values()) == {expected}, ((low, high, lo_in, hi_in), results)
    detail = conditions.classify_bin(decade, interval=(None, 1.0), lower_inclusive=True, upper_inclusive=True)
    assert detail["status"] == "censored_spans_classes" and "'mid' through 'high'" in detail["reason"]
    assert detail["unit"] == "nM" and detail["raw"]["interval"] == (None, 1.0)  # the raw value and unit are echoed


def test_invalid_points_never_earn_a_class_and_each_says_why(decade):
    # Baseline: 0 M and -1 M both came back 'high', a negative lower endpoint 'high', (inf, inf) 'low'.
    for value, status in [(0.0, "invalid"), (-1.0, "invalid"), (float("inf"), "invalid"),
                          (float("-inf"), "invalid"), (float("nan"), "missing"), (None, "missing")]:
        for unit in ("nM", "M"):
            report = conditions.classify_bin(decade, value=value, unit=unit)
            assert report["class"] is None and report["status"] == status, (value, unit, report)
    for interval in [(-5.0, 0.5), (None, 0.0), (None, -1.0), (float("inf"), float("inf")),
                     (float("-inf"), float("-inf")), (1.0, float("-inf")), (float("inf"), 5.0)]:
        try:
            report = conditions.classify_bin(decade, interval=interval)
        except ValueError:
            continue                       # an inverted interval is refused outright
        assert report["class"] is None and report["status"] == "invalid", (interval, report)
    with pytest.raises(ValueError, match="Inverted"):
        conditions.assign_bin(decade, interval=(5.0, 1.0))
    assert conditions.classify_bin(decade, interval=(3.0, 3.0), upper_inclusive=False)["status"] == "invalid"  # empty
    assert conditions.assign_bin(decade, value=3.0, interval=None) == "mid"
    # Zero pKD is an ordinary transformed value (1 M), valid and classifiable; it is the weakest class here.
    assert conditions.assign_bin(decade, value=0.0, unit="pKD") == "low"
    assert conditions.assign_bin(decade, value=-3.0, unit="pKD") == "low"      # a negative pKD is a concentration above 1 M
    assert conditions.classify_bin(decade, value=1.0, unit="M")["class"] == "low"  # 1 M, the same point


def test_ambiguous_or_contradictory_metadata_is_refused_before_fitting():
    base = NM_COHORT
    for scale, direction, why in [("nm", "lower_is_better", "ambiguous affinity scale"),
                                  ("NM", "lower_is_better", "ambiguous affinity scale"),
                                  ("MM", "lower_is_better", "ambiguous affinity scale"),
                                  ("mol/L", "lower_is_better", "ambiguous affinity scale"),
                                  ("nM", "higher_is_better", "only coherent direction"),
                                  ("pKD", "lower_is_better", "only coherent direction")]:
        with pytest.raises(ValueError, match=why):
            conditions.fit_bin_thresholds(base, scale=scale, direction=direction, assay="s", family="affinity",
                                          minimum_support=5)
    with pytest.raises(ValueError, match="nonempty string"):
        conditions.fit_bin_thresholds(base, scale=None, direction="lower_is_better", assay="s", family="affinity")
    with pytest.raises(ValueError, match="must be positive"):
        conditions.fit_bin_thresholds([0.0, *base], scale="nM", direction="lower_is_better", assay="s",
                                      family="affinity", minimum_support=5)
    with pytest.raises(ValueError, match="must be positive"):
        conditions.fit_bin_thresholds([-1e-9, *[v * 1e-9 for v in base]], scale="M", direction="lower_is_better",
                                      assay="s", family="affinity", minimum_support=5)
    with pytest.raises(ValueError, match="infinite measurement"):
        conditions.fit_bin_thresholds([float("inf"), *base], scale="nM", direction="lower_is_better", assay="s",
                                      family="affinity", minimum_support=5)
    for unit in ("µM", "μM", "uM"):  # the micro sign, the Greek mu and the ASCII spelling are one unit
        assert conditions.to_pkd(5.0, unit) == pytest.approx(5.30103, abs=1e-5)
    assert conditions.to_pkd(1.0, "nM") == 9.0 and conditions.to_pkd(1.0, "M") == 0.0  # zero pKD: a valid result
    with pytest.raises(ValueError, match="Unsupported or ambiguous"):
        conditions.to_pkd(1.0, "nm")


def test_direct_construction_requires_finite_ordered_positive_cutoffs_and_valid_support():
    ok = dict(family="affinity", assay="s", lower=1.0, upper=10.0, support=60, scale="nM", direction="lower_is_better")
    conditions.BinThresholds(**ok)
    for change, why in [({"lower": 10.0}, "ordered"), ({"lower": 20.0}, "ordered"), ({"lower": float("nan")}, "finite"),
                        ({"upper": float("inf")}, "finite"), ({"lower": 0.0}, "positive"), ({"lower": -1.0}, "positive"),
                        ({"direction": "sideways"}, "Unknown direction"), ({"support": 0}, "positive integer"),
                        ({"support": True}, "positive integer"), ({"scale": "nm"}, "ambiguous"),
                        ({"direction": "higher_is_better"}, "only coherent direction")]:
        with pytest.raises(ValueError, match=why):
            conditions.BinThresholds(**{**ok, **change})
    with pytest.raises(ValueError, match="disagree with the stored canonical cuts"):
        conditions.BinThresholds(**ok, canonical_cuts=(7.0, 9.0))
    # A pKD record may have any real cutoffs, including zero and negative ones.
    zero = conditions.BinThresholds("affinity", "s", -1.0, 0.0, 60, "pKD", "higher_is_better")
    assert zero.canonical_cuts == (-1.0, 0.0)


def test_historical_threshold_records_are_read_with_an_explicit_interpretation():
    legacy = {"family": "affinity", "assay": "old", "parent": "*", "population": "affinity::old::*", "lower": 3.0,
              "upper": 12.0, "support": 40, "scale": "nM", "direction": "lower_is_better",
              "quantile_method": "linear_in_log_concentration"}
    record = conditions.BinThresholds.from_document(legacy)
    assert record.interpretation == "legacy_raw_units_converted_to_pkd" and record.cohort_sha256 is None
    assert record.canonical_cuts == (pytest.approx(pkd_oracle("12", -9), abs=2e-15), pytest.approx(pkd_oracle("3", -9), abs=2e-15))
    assert conditions.assign_bin(record, value=5.0) == "mid" and conditions.assign_bin(record, value=3.0) == "mid"
    modern = in_nm = fit_cohort(NM_COHORT, "nM")
    round_trip = conditions.BinThresholds.from_document(modern.document())
    assert round_trip.canonical_cuts == in_nm.canonical_cuts and round_trip.interpretation == "stored_canonical_pkd"
    assert round_trip.cohort_sha256 == in_nm.cohort_sha256
    with pytest.raises(ValueError, match="lacks"):
        conditions.BinThresholds.from_document({"family": "affinity"})
    with pytest.raises(ValueError, match="Unknown threshold schema"):
        conditions.BinThresholds.from_document({**legacy, "schema": "bin-thresholds/9"})


def test_degenerate_and_unsupported_populations_are_reported_not_nudged():
    assert fit_cohort([5.0] * 32, "nM") is None                       # equal fitted quantiles: no thirds
    assert conditions.fit_bin_thresholds(NM_COHORT[:10], scale="nM", direction="lower_is_better", assay="s",
                                         family="affinity", minimum_support=32) is None   # below support
    with_gaps = fit_cohort([float("nan"), *NM_COHORT], "nM")
    assert with_gaps.missing_dropped == 1 and with_gaps.support == 32
    assert with_gaps.cohort_sha256 == fit_cohort(NM_COHORT, "nM").cohort_sha256  # a missing value is not in the cohort
    # Ordinary historical pKD rows (non-affinity assays keep their own units and direction).
    display = conditions.fit_bin_thresholds(np.arange(40, dtype=float), scale="log_enrichment", direction="higher_is_better",
                                            assay="d", family="display", minimum_support=30)
    assert display.canonical_cuts is None and conditions.assign_bin(display, value=39.0) == "high"
    assert conditions.assign_bin(display, value=0.0) == "low"
    flipped = conditions.BinThresholds("display", "d", 10.0, 20.0, 50, "rank", "lower_is_better")
    assert [conditions.assign_bin(flipped, value=v) for v in (5.0, 10.0, 15.0, 20.0, 25.0)] == ["high", "mid", "mid", "low", "low"]


def test_published_precision_decides_what_a_boundary_value_can_be_called(decade):
    # 1.0 nM published to 3 significant digits stands for [0.9995, 1.0005]: it straddles T = 1 nM.
    report = conditions.classify_bin(decade, value=1.0, published_digits=3)
    assert report["class"] is None and report["status"] == "unresolved_boundary"
    assert "published precision" in report["reason"]
    # 3.5 nM to the same precision is comfortably inside the mid class; 0.9 nM inside high.
    assert conditions.assign_bin(decade, value=3.5, published_digits=3) == "mid"
    assert conditions.assign_bin(decade, value=0.9, published_digits=3) == "high"
    # With the digits it was really measured to, the same displayed value resolves by the tie rule.
    assert conditions.assign_bin(decade, value=1.0) == "mid"
    with pytest.raises(ValueError, match="published_digits"):
        conditions.assign_bin(decade, value=1.0, published_digits=0)


def test_cutpoint_disagreement_is_reported_apart_from_the_rows_whose_class_changes():
    first = fit_cohort(NM_COHORT, "nM")
    # The 1/3 quantile of 32 values interpolates between two interior order statistics (here KD
    # indices 20 and 21), so changing the LARGEST value would, correctly, move no cut at all.
    nudged = fit_cohort([*NM_COHORT[:20], NM_COHORT[20] * 1.01, *NM_COHORT[21:]], "nM")
    same = conditions.compare_thresholds(first, first, NM_COHORT, unit="nM")
    assert same["cutpoint_disagreement"] == {"low_mid": 0.0, "mid_high": 0.0, "coordinate": "pKD"}
    assert same["class_changes"] == 0 and same["fraction_changed"] == 0.0
    moved = conditions.compare_thresholds(first, nudged, NM_COHORT, unit="nM")
    assert moved["cutpoint_disagreement"]["low_mid"] > 1e-4 and moved["cutpoint_disagreement"]["mid_high"] == 0.0
    assert moved["observed_rows"] == 32 and moved["fraction_changed"] == 0.0  # the cut moved; no row did
    # Move the cuts a lot: now rows change class, and the two summaries are different numbers.
    shifted = conditions.BinThresholds("affinity", "study", 10.0, 100.0, 60, "nM", "lower_is_better")
    large = conditions.compare_thresholds(first, shifted, NM_COHORT, unit="nM")
    assert large["class_changes"] > 0 and 0 < large["fraction_changed"] <= 1
    # (10, 100) nM has canonical cuts (7.0, 8.0) exactly; the disagreement is the plain difference.
    assert shifted.canonical_cuts == (7.0, 8.0)
    assert large["cutpoint_disagreement"] == {"low_mid": abs(first.canonical_cuts[0] - 7.0),
                                              "mid_high": abs(first.canonical_cuts[1] - 8.0), "coordinate": "pKD"}
    unclassifiable = conditions.compare_thresholds(first, first, [1.0, 0.0, -2.0], unit="nM")
    assert unclassifiable["unclassified_rows"] == 2 and unclassifiable["classified_rows"] == 1


def test_the_workbook_kd_column_declares_molar_and_converts_to_the_canonical_coordinate():
    assert her2_data.workbook_column_unit("kd_molar") == "M"
    assert conditions.to_pkd(1e-9, her2_data.workbook_column_unit("kd_molar")) == 9.0   # 1 nM
    assert conditions.to_pkd(2.5e-8, her2_data.workbook_column_unit("kd_molar")) == pytest.approx(pkd_oracle("25", -9), abs=2e-15)
    with pytest.raises(ValueError, match="declares no unit"):
        her2_data.workbook_column_unit("heavy")


def test_one_decimal_value_is_one_coordinate_and_one_class_in_every_unit():
    # The same published decimal must give the same pKD in M, nM and pM. A float log10 route does
    # not: of 200,000 ordinary 3-5 digit decimals it disagreed across units for ~4% (e.g. 432.26 nM),
    # which flips a tie whenever a cut sits on such a value.
    for text in ["432.26", "337.2952", "879.28", "405.8154", "606.7703", "449.87"]:
        nm = float(text)
        coordinates = {conditions.to_pkd(nm, "nM"), conditions.to_pkd(as_unit(nm, "M"), "M"),
                       conditions.to_pkd(float(Decimal(text).scaleb(3)), "pM"),
                       conditions.to_pkd(float(Decimal(text).scaleb(-3)), "uM")}
        assert len(coordinates) == 1, (text, coordinates)
        assert coordinates.pop() == pytest.approx(pkd_oracle(text, -9), abs=2e-15)
        cut = conditions.to_pkd(nm, "nM")
        record = conditions.BinThresholds("affinity", "s", conditions.from_pkd(cut + 1.0, "nM"),
                                          conditions.from_pkd(cut, "nM"), 60, "nM", "lower_is_better",
                                          canonical_cuts=(cut, cut + 1.0))
        # The value sitting exactly on the low/mid cut is a tie, which belongs to the LOWER class,
        # whichever unit it is written in.
        for unit, value in [("nM", nm), ("M", as_unit(nm, "M")), ("pM", float(Decimal(text).scaleb(3))),
                            ("uM", float(Decimal(text).scaleb(-3))), ("pKD", cut)]:
            assert conditions.assign_bin(record, value=value, unit=unit) == "low", (text, unit)


# ---------------------------------------------------------------------------
# Cutover cleanup 3: tail gradients at a panel edge, the straddle midpoint, half-precision heads,
# and index validation before any projection.
# ---------------------------------------------------------------------------

def _next(x, toward):
    return float(np.nextafter(x, toward))


#: A deep-tail row ends at ``top = c * w`` standardized units. The rule has panels split at 4 and 16, so a row
#: whose ``top`` sits exactly on an edge has two panels that both claim the derivative there. Each case is
#: named by where ``c * w`` lands, and the neighbours one float either side are the continuity control.
EDGE_CASES = {
    "[4,5] top=4": (0.0, 1.0, 4.0, 5.0),
    "[16,17] top=16": (0.0, 1.0, 16.0, 17.0),
    "[2,4] top=4": (0.0, 1.0, 2.0, 4.0),
    "[4,8] top=16": (0.0, 1.0, 4.0, 8.0),
    "[8,10] top=16": (0.0, 1.0, 8.0, 10.0),
    "mirrored [-5,-4] top=4": (0.0, 1.0, -5.0, -4.0),
    "mirrored [-17,-16] top=16": (0.0, 1.0, -17.0, -16.0),
    "mirrored [-4,-2] top=4": (0.0, 1.0, -4.0, -2.0),
    "mirrored [-10,-8] top=16": (0.0, 1.0, -10.0, -8.0),
    "[4,5] just below the edge": (0.0, 1.0, 4.0, _next(5.0, 0.0)),
    "[4,5] just above the edge": (0.0, 1.0, 4.0, _next(5.0, 6.0)),
    "[16,17] just below the edge": (0.0, 1.0, 16.0, _next(17.0, 0.0)),
    "[16,17] just above the edge": (0.0, 1.0, 16.0, _next(17.0, 18.0)),
    "scaled [4,5] top=4": (1.0, 0.5, 3.0, 3.5),
    "[40,41] top=40 (the cutoff)": (0.0, 1.0, 40.0, 41.0),
}


@pytest.mark.parametrize("name", list(EDGE_CASES))
def test_the_deep_tail_derivative_is_counted_once_at_and_beside_a_panel_edge(name):
    mu, sigma, lower, upper = EDGE_CASES[name]
    assert_matches_reference(run_interval(mu, sigma, lower, upper), reference_log_probability(mu, sigma, lower, upper),
                             gradient_rel=1e-10, gradient_abs=1e-11)


def test_the_reference_gradients_at_the_first_edge_are_the_values_the_handoff_states():
    reference = reference_log_probability(0.0, 1.0, 4.0, 5.0)
    assert float(reference[1]) == pytest.approx(4.21683, rel=2e-6) and float(reference[2]) == pytest.approx(16.81995, rel=2e-6)
    got = run_interval(0.0, 1.0, 4.0, 5.0)
    assert got[1] == pytest.approx(4.21683, rel=2e-6) and got[2] == pytest.approx(16.81995, rel=2e-6)


def test_the_tail_integral_has_one_derivative_in_each_of_two_adjacent_panels():
    """The unit under test, directly: ``d log J / d w = exp(-c w - w^2/2) / J`` at ``c * w`` = 4 and 16.

    (A central difference cannot judge this: the derivative at c * w = 16 is ~1e-6 and the difference
    quotient's own rounding noise is ~2e-10, so the analytic form is the oracle.)"""
    for c, w in ((4.0, 1.0), (16.0, 1.0), (2.0, 2.0), (8.0, 2.0), (4.0, 4.0), (1.0, 4.0), (1.0, 16.0)):
        ct = torch.tensor([c], dtype=torch.float64)
        wt = torch.tensor([w], dtype=torch.float64, requires_grad=True)
        value = heads._log_tail_integral(ct, wt)
        value.sum().backward()
        analytic = float(mp.e ** (-mp.mpf(c) * w - mp.mpf(w) ** 2 / 2) / mp.e ** mp.mpf(float(value)))
        assert wt.grad.item() == pytest.approx(analytic, rel=1e-9), (c, w)


def test_a_narrow_interval_far_from_the_origin_keeps_its_location_signal():
    """``m = 1e11``, ``s = 1e-3`` and an interval of a few ulp(m): the sum of the raw endpoints loses it."""
    m, s = 1e11, 1e-3
    ulp = float(np.spacing(m))
    lower, upper = m - ulp, m + 2 * ulp
    got = run_interval(m, s, lower, upper)
    reference = reference_log_probability(m, s, lower, upper)
    assert got[1] == pytest.approx(7.62806, rel=1e-5)               # the handoff's stated value; the old code gave ~0
    assert_matches_reference(got, reference, gradient_rel=1e-9, gradient_abs=1e-9)
    # the same interval seen from the other side of the mean, and an interval wholly one-sided at this scale
    mirror = run_interval(m, s, m - 2 * ulp, m + ulp)
    assert mirror[1] == pytest.approx(-got[1], rel=1e-6)
    assert_matches_reference(run_interval(0.0, 1.0, -1e-9, 2e-9), reference_log_probability(0.0, 1.0, -1e-9, 2e-9))


# -- half precision -----------------------------------------------------------------------------------------

HALF = [torch.float16, torch.bfloat16]


def _identity_head(dtype, *, hidden=2, assays=("a", "b"), classes=3):
    """A head whose latent is read from a table by row id, so a test chooses the represented latents exactly."""
    head = ObservationHeads(hidden, assays=assays, ordinal_classes=classes, width=hidden).to(dtype)
    return head


def _read_latents_from(head, table):
    head.latent = lambda representation: table[representation[:, 0].long()]


def _rows(n, dtype):
    return torch.arange(n, dtype=dtype).unsqueeze(1).expand(n, 2).contiguous()


@pytest.mark.parametrize("dtype", HALF)
def test_half_precision_interval_and_ordinal_losses_match_float64_for_the_represented_latents(dtype):
    values = [-3.0, -0.5, 0.25, 1.5, 4.0, 7.0]
    table = torch.tensor(values, dtype=dtype, requires_grad=True)
    eps = float(torch.finfo(dtype).eps)
    # interval
    head = _identity_head(dtype)
    with torch.no_grad():
        head.log_scale.copy_(torch.tensor([math.log(0.5), math.log(2.0)], dtype=dtype))
    _read_latents_from(head, table)
    lower = torch.tensor([-1.0, -2.0, 0.0, 0.5, 3.0, -math.inf])
    upper = torch.tensor([1.0, 2.0, 0.0, math.inf, 6.0, 8.0])
    finite_lower, finite_upper = torch.isfinite(lower), torch.isfinite(upper)
    ids = torch.tensor([0, 1, 0, 1, 0, 1])
    weights = torch.tensor([1.0, 0.5, 1.0, 0.25, 1.0, 2.0])
    loss, rows = head.interval_loss(_rows(6, dtype), lower.nan_to_num(posinf=0.0, neginf=0.0), upper.nan_to_num(posinf=0.0, neginf=0.0),
                                    finite_lower, finite_upper, ids, weights)
    loss.backward()
    assert rows == 6 and loss.dtype == torch.float32 and torch.isfinite(loss)
    sigma = [float(head.log_scale[i].float().exp()) for i in ids.tolist()]
    logs = [reference_log_probability(float(v), s, float(lo), float(up)) for v, s, lo, up in zip(
        table.detach().double().tolist(), sigma, lower.tolist(), upper.tolist())]
    w = weights.double().tolist()
    expected = -sum(wi * float(entry[0]) for wi, entry in zip(w, logs)) / sum(w)
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    expected_grad = torch.tensor([-wi * float(entry[1]) / sum(w) for wi, entry in zip(w, logs)])
    assert table.grad.dtype == dtype and bool(torch.isfinite(table.grad).all())
    torch.testing.assert_close(table.grad.float(), expected_grad, rtol=2 * eps, atol=2 * eps * float(expected_grad.abs().max()) * 0.01)
    # ordinal, from the same table
    table.grad = None
    ordinal_head = _identity_head(dtype)
    _read_latents_from(ordinal_head, table)
    classes = torch.tensor([0, 0, 1, 2, 2, 1])
    ordinal_weights = torch.tensor([1.0, 1.0, 0.5, 1.0, 0.25, 1.0])
    loss, rows = ordinal_head.ordinal_loss(_rows(6, dtype), classes, ordinal_weights)
    loss.backward()
    f = table.detach().double()
    theta = torch.tensor([0.0, math.log(2.0)], dtype=torch.float64)
    cumulative = torch.sigmoid(theta.unsqueeze(0) - f.unsqueeze(1))
    probabilities = torch.cat([cumulative[:, :1], cumulative[:, 1:] - cumulative[:, :-1], 1 - cumulative[:, -1:]], dim=1)
    expected = float(-(torch.log(probabilities.gather(1, classes[:, None]).squeeze(1)) * ordinal_weights.double()).sum()
                     / ordinal_weights.double().sum())
    assert rows == 6 and loss.dtype == torch.float32 and loss.item() == pytest.approx(expected, rel=1e-5)
    assert table.grad.dtype == dtype and bool(torch.isfinite(table.grad).all())


@pytest.mark.parametrize("dtype", HALF)
def test_half_precision_enrichment_matches_float64_for_the_represented_latents(dtype):
    table = torch.tensor([-3.0, -0.5, 0.25, 1.5, 4.0, 7.0], dtype=dtype, requires_grad=True)
    head = _identity_head(dtype)
    _read_latents_from(head, table)
    left, right = torch.tensor([3, 5, 0, 4]), torch.tensor([0, 1, 2, 5])
    weights = torch.tensor([1.0, 0.5, 2.0, 0.25])
    loss, count = head.enrichment_loss(_rows(6, dtype), left, right, weights)
    loss.backward()
    f = table.detach().double()
    margin = f[left] - f[right]
    per_pair = torch.nn.functional.softplus(-margin)
    expected = float((per_pair * weights.double()).sum() / weights.double().sum())
    assert count == 4 and loss.dtype == torch.float32 and loss.item() == pytest.approx(expected, rel=1e-6)
    expected_grad = torch.zeros(6, dtype=torch.float64)
    sig = -torch.sigmoid(-margin) * weights.double() / weights.double().sum()
    expected_grad.index_add_(0, left, sig)
    expected_grad.index_add_(0, right, -sig)
    eps = float(torch.finfo(dtype).eps)
    torch.testing.assert_close(table.grad.double(), expected_grad.to(dtype).double(), rtol=2 * eps, atol=2 * eps * 0.1)


def _overflow_pair_head():
    """latents of exactly +-40000 for the two rows [1, -1] and [-1, 1]; their difference (80000) exceeds fp16's 65504."""
    head = ObservationHeads(2, assays=["a"], width=2)
    with torch.no_grad():
        head.trunk[0].weight.copy_(torch.eye(2)); head.trunk[0].bias.zero_()
        head.score.weight.copy_(torch.tensor([[20000.0, -20000.0]])); head.score.bias.zero_()
    return head.to(torch.float16)


def test_an_fp16_enrichment_pair_whose_subtraction_overflows_in_fp16_stays_finite_in_fp32():
    head = _overflow_pair_head()
    rep = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float16)
    latent = head.latent(rep).detach()
    assert latent.dtype == torch.float16 and latent.tolist() == [40000.0, -40000.0]
    assert not torch.isfinite((latent[1] - latent[0])), "in fp16 this difference overflows"   # the premise of the test
    # left = the row with latent -40000: the pair is badly ordered, so its loss is softplus(80000) = 80000 exactly.
    loss, count = head.enrichment_loss(rep, torch.tensor([1]), torch.tensor([0]), torch.ones(1))
    loss.backward()
    assert count == 1 and loss.dtype == torch.float32 and loss.item() == pytest.approx(80000.0, rel=1e-6)
    assert head.score.weight.grad.tolist() == [[2.0, -2.0]] and head.score.bias.grad.item() == 0.0
    assert all(bool(torch.isfinite(p.grad).all()) for p in head.parameters() if p.grad is not None)
    # the well-ordered pair has loss zero and zero gradient, not a NaN from inf - inf
    head.zero_grad()
    good, _ = head.enrichment_loss(rep, torch.tensor([0]), torch.tensor([1]), torch.ones(1))
    good.backward()
    assert good.item() == 0.0 and head.score.weight.grad.tolist() == [[0.0, 0.0]]


def test_the_real_half_precision_heads_run_forward_and_backward_and_agree_with_their_own_latents():
    for dtype in HALF:
        torch.manual_seed(7)
        head = ObservationHeads(4, assays=["a", "b"], width=4)
        for parameter in head.parameters():
            torch.nn.init.normal_(parameter, std=0.4)
        head = head.to(dtype)
        rep = torch.randn(6, 4).to(dtype)
        ok = torch.ones(6, dtype=torch.bool)
        losses = [
            head.interval_loss(rep, torch.linspace(-1, 0, 6), torch.linspace(0.5, 2, 6), ok, ok,
                               torch.tensor([0, 1, 0, 1, 0, 1]), torch.ones(6))[0],
            head.ordinal_loss(rep, torch.tensor([0, 1, 2, 1, 0, 2]), torch.ones(6))[0],
            head.enrichment_loss(rep, torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5]), torch.ones(3))[0],
        ]
        sum(losses).backward()
        assert all(l.dtype == torch.float32 and torch.isfinite(l) for l in losses), dtype
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) and p.grad.dtype == dtype
                   for p in head.parameters()), dtype
        f = head.latent(rep).detach().double()
        expected = float(torch.nn.functional.softplus(-(f[:3] - f[3:])).mean())
        assert losses[2].item() == pytest.approx(expected, rel=1e-6)


def test_a_device_without_float64_still_accumulates_half_precision_values_in_at_least_float32(monkeypatch):
    monkeypatch.setattr(heads, "_supports_float64", lambda device: False)
    half = torch.full((100,), 1000.0, dtype=torch.float16)
    pooled = heads._weighted_mean(half, torch.ones_like(half))
    assert pooled.dtype == torch.float16 and pooled.item() == 1000.0        # a float16 running sum (1e5) would be inf
    brain = torch.full((300,), 1000.0, dtype=torch.bfloat16)
    assert heads._weighted_mean(brain, torch.ones_like(brain)).item() == 1000.0
    single = torch.full((100_000,), 0.1, dtype=torch.float32)
    assert heads._weighted_mean(single, torch.ones_like(single)).item() == pytest.approx(0.1, rel=1e-6)


def test_a_half_precision_location_far_from_a_point_has_a_finite_float32_log_probability():
    """fp16 location 60, scale 0.125, exact point at zero: log P ~ -115199, far outside fp16's range."""
    mu = torch.tensor([60.0], dtype=torch.float16, requires_grad=True)
    scale = torch.tensor([0.125], dtype=torch.float16)
    zero = torch.zeros(1, dtype=torch.float16)
    ones = torch.ones(1, dtype=torch.bool)
    value = interval_log_probability(mu, scale, zero, zero, finite_lower=ones, finite_upper=ones)
    assert value.dtype == torch.float32 and bool(torch.isfinite(value))
    assert value.item() == pytest.approx(-0.5 * 480.0 ** 2 - math.log(0.125) - 0.5 * math.log(2 * math.pi), rel=1e-7)
    value.sum().backward()
    assert mu.grad.item() == pytest.approx(-60.0 / 0.125 ** 2, rel=1e-3)


def test_a_simulated_device_without_float64_gives_float32_accuracy_for_every_branch(monkeypatch):
    """Simulation only (CPU tensors, ``_supports_float64`` forced False): the arithmetic is float32, so it is
    judged at float32 accuracy against the float64 reference, with finite values and gradients. float32 inputs:
    an fp16 input could not even hold the 1e-9 bounds of the narrow case."""
    monkeypatch.setattr(heads, "_supports_float64", lambda device: False)
    for name in ("deep right tail, wide [30, 30.5]", "narrow interval straddling the mean", "one-sided shallow and wide [0.5, 6]",
                 "exact point", "right-censored", "fully open bounds", "central wide [-3, 4]"):
        mu, sigma, lower, upper = INTERVAL_CASES[name]
        got = run_interval(mu, sigma, lower, upper, dtype=torch.float32)
        ref = [float(x) for x in reference_log_probability(float(np.float32(mu)), float(np.float32(sigma)),
                                                           float(np.float32(lower)), float(np.float32(upper)))]
        assert all(math.isfinite(x) for x in got), name
        assert abs(got[0] - ref[0]) <= 1e-4 * max(1.0, abs(ref[0])), (name, got[0], ref[0])
        assert got[1] == pytest.approx(ref[1], rel=1e-3, abs=1e-4), name


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="actual MPS hardware is not available")
def test_actual_mps_keeps_a_finite_float32_log_probability_beyond_the_float16_range():
    device = torch.device("mps")
    mu = torch.tensor([60.0], dtype=torch.float16, device=device, requires_grad=True)
    scale = torch.tensor([0.125], dtype=torch.float16, device=device)
    zero = torch.zeros(1, dtype=torch.float16, device=device)
    ones = torch.ones(1, dtype=torch.bool, device=device)
    value = interval_log_probability(mu, scale, zero, zero, finite_lower=ones, finite_upper=ones)
    assert value.device.type == "mps" and value.dtype == torch.float32 and bool(torch.isfinite(value))
    assert value.item() == pytest.approx(-115198.8, abs=1.0)
    value.sum().backward()
    assert mu.grad is not None and bool(torch.isfinite(mu.grad).all())            # autograd survives the CPU round trip


# -- index validation ---------------------------------------------------------------------------------------

class Projection:
    """Records every call to the shared projection, so a test can say 'refused BEFORE it ran'."""

    def __init__(self, head):
        self.rows, self.real = [], head.latent
        head.latent = self

    def __call__(self, representation):
        self.rows.append(int(representation.shape[0]))
        return self.real(representation)


def _fresh(rows=4):
    head = ObservationHeads(3, assays=["a", "b"], width=3)
    return head, torch.randn(rows, 3), Projection(head)


def _interval_call(head, rep, assay_indices, weights=None):
    n = rep.shape[0]
    ok = torch.ones(n, dtype=torch.bool)
    return head.interval_loss(rep, torch.zeros(n), torch.ones(n), ok, ok, assay_indices,
                              torch.ones(n) if weights is None else weights)


BAD_INDEXES = {
    "float": lambda n: torch.zeros(n, dtype=torch.float32),
    "float64": lambda n: torch.zeros(n, dtype=torch.float64),
    "boolean": lambda n: torch.zeros(n, dtype=torch.bool),
    "complex": lambda n: torch.zeros(n, dtype=torch.complex64),
    "scalar": lambda n: torch.tensor(0),
    "matrix": lambda n: torch.zeros(n, 1, dtype=torch.long),
    "too short": lambda n: torch.zeros(n - 1, dtype=torch.long),
    "too long": lambda n: torch.zeros(n + 1, dtype=torch.long),
    "python bools": lambda n: [True] * n,
    "mixed python bool": lambda n: [0, True, 0, 0][:n],
}


@pytest.mark.parametrize("kind", list(BAD_INDEXES))
def test_every_assay_index_must_be_an_aligned_integral_vector_before_any_projection(kind):
    head, rep, spy = _fresh()
    with pytest.raises(ValueError):
        _interval_call(head, rep, BAD_INDEXES[kind](4))
    assert spy.rows == [], "the shared projection ran before the assay index was validated"


@pytest.mark.parametrize("kind", [k for k in BAD_INDEXES if k not in ("python bools", "mixed python bool")])
def test_every_ordinal_label_must_be_an_aligned_integral_vector_before_any_projection(kind):
    head, rep, spy = _fresh()
    with pytest.raises(ValueError):
        head.ordinal_loss(rep, BAD_INDEXES[kind](4), torch.ones(4))
    assert spy.rows == []


@pytest.mark.parametrize("kind", ["float", "boolean", "complex", "scalar", "matrix", "too short", "too long"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_every_pair_index_must_be_an_aligned_integral_vector_before_any_projection(kind, side):
    head, rep, spy = _fresh()
    good, bad = torch.tensor([0, 1]), BAD_INDEXES[kind](2)
    left, right = (bad, good) if side == "left" else (good, bad)
    with pytest.raises(ValueError):
        head.enrichment_loss(rep, left, right, torch.ones(2))
    assert spy.rows == []


def test_a_scalar_pair_index_is_a_value_error_and_not_an_index_error():
    head, rep, spy = _fresh()
    for left, right in ((torch.tensor(1), torch.tensor([2])), (torch.tensor([1]), torch.tensor(2)),
                        (torch.tensor(1), torch.tensor(2))):
        with pytest.raises(ValueError, match="one-dimensional"):
            head.enrichment_loss(rep, left, right, torch.ones(1))
    with pytest.raises(ValueError, match="aligned|one weight"):
        head.enrichment_loss(rep, torch.tensor([0, 1]), torch.tensor([1, 2]), torch.ones(3))
    assert spy.rows == []


def test_an_active_out_of_range_index_is_refused_before_the_projection_and_an_inactive_placeholder_is_not():
    head, rep, spy = _fresh()
    for call in (lambda w: _interval_call(head, rep, torch.tensor([0, 1, 5, 0]), w),
                 lambda w: _interval_call(head, rep, torch.tensor([0, 1, -1, 0]), w),
                 lambda w: head.ordinal_loss(rep, torch.tensor([0, 1, 9, 0]), w),
                 lambda w: head.ordinal_loss(rep, torch.tensor([0, 1, -1, 0]), w),
                 lambda w: head.enrichment_loss(rep, torch.tensor([0, 9]), torch.tensor([1, 2]), w[:2]),
                 lambda w: head.enrichment_loss(rep, torch.tensor([0, 1]), torch.tensor([1, -2]), w[:2])):
        with pytest.raises(ValueError):
            call(torch.ones(4))
    assert spy.rows == []
    # The same values at weight zero are unused placeholders: allowed, and the row is never projected.
    inactive = torch.tensor([1.0, 1.0, 0.0, 1.0])
    loss, rows = _interval_call(head, rep, torch.tensor([0, 1, 5, 0]), inactive)
    assert rows == 3 and spy.rows[-1] == 3 and bool(torch.isfinite(loss))
    loss, rows = head.ordinal_loss(rep, torch.tensor([0, 1, 9, 0]), inactive)
    assert rows == 3 and spy.rows[-1] == 3
    loss, rows = head.enrichment_loss(rep, torch.tensor([0, 9]), torch.tensor([1, 2]), torch.tensor([1.0, 0.0]))
    assert rows == 1 and spy.rows[-1] == 2          # only the two rows the ACTIVE pair names are projected


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8])
def test_ordinary_aligned_integer_vectors_of_every_integral_dtype_still_work(dtype):
    head, rep, spy = _fresh()
    loss, rows = _interval_call(head, rep, torch.tensor([0, 1, 0, 1], dtype=dtype))
    assert rows == 4 and bool(torch.isfinite(loss))
    loss, rows = head.ordinal_loss(rep, torch.tensor([0, 1, 2, 1], dtype=dtype), torch.ones(4))
    assert rows == 4 and bool(torch.isfinite(loss))
    loss, rows = head.enrichment_loss(rep, torch.tensor([0, 1], dtype=dtype), torch.tensor([2, 3], dtype=dtype), torch.ones(2))
    assert rows == 2 and bool(torch.isfinite(loss))
    plain, rows = head.enrichment_loss(rep, [0, 1], [2, 3], [1.0, 1.0])               # Python lists are accepted too
    assert rows == 2 and plain.item() == pytest.approx(loss.item(), rel=1e-6)


def test_inactive_rows_and_unreferenced_pair_rows_never_reach_the_shared_projection():
    head, rep, spy = _fresh(rows=6)
    rep[5] = float("nan")
    loss, rows = head.enrichment_loss(rep, torch.tensor([0, 1, 4]), torch.tensor([2, 2, 5]), torch.tensor([0.5, 2.0, 0.0]))
    assert rows == 2 and spy.rows == [3]                  # rows {0, 1, 2}: each referenced row once, no placeholder row
    assert bool(torch.isfinite(loss))
    spy.rows.clear()
    nan_rep = rep.clone(); nan_rep[2] = float("nan")
    loss, rows = _interval_call(head, nan_rep[:4], torch.zeros(4, dtype=torch.long), torch.tensor([1.0, 1.0, 0.0, 1.0]))
    assert rows == 3 and spy.rows == [3] and bool(torch.isfinite(loss))


def test_the_normalised_weighting_and_the_differentiable_zero_survive_the_validation():
    head, rep, spy = _fresh()
    rep.requires_grad_(True)
    ok = torch.ones(4, dtype=torch.bool)
    for loss, rows in (head.enrichment_loss(rep, torch.tensor([0, 1]), torch.tensor([1, 2]), torch.zeros(2)),
                       head.ordinal_loss(rep, torch.tensor([0, 1, 2, 1]), torch.zeros(4)),
                       _interval_call(head, rep, torch.zeros(4, dtype=torch.long), torch.zeros(4))):
        assert rows == 0 and loss.item() == 0.0 and loss.requires_grad
        loss.backward()
    single, rows = head.ordinal_loss(rep, torch.tensor([0, 1, 2, 1]), torch.tensor([0.0, 0.0, 0.25, 0.0]))
    with torch.no_grad():
        nll = -head.ordinal_log_probabilities(head.latent(rep[2:3]))[0, 2]
    assert rows == 1 and single.item() == pytest.approx(nll.item(), rel=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="actual MPS hardware is not available")
def test_actual_mps_accepts_a_cpu_weight_mask_for_device_resident_rows():
    device = torch.device("mps")
    head = ObservationHeads(3, assays=["a", "b"], width=3).to(device)
    rep = torch.randn(5, 3, device=device)
    weights = torch.tensor([1.0, 0.0, 1.0, 0.5, 1.0])                              # on the CPU, indexing MPS tensors
    ids = torch.tensor([0, 1, 0, 1, 0], device=device)
    ok = torch.ones(5, dtype=torch.bool, device=device)
    losses = [head.interval_loss(rep, torch.zeros(5, device=device), torch.ones(5, device=device), ok, ok, ids, weights)[0],
              head.ordinal_loss(rep, torch.tensor([0, 1, 2, 1, 0], device=device), weights)[0],
              head.enrichment_loss(rep, torch.tensor([0, 2], device=device), torch.tensor([3, 4], device=device),
                                   torch.tensor([1.0, 0.5]))[0]]
    sum(losses).backward()
    assert all(bool(torch.isfinite(l)) for l in losses)
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in head.parameters())


# ---------------------------------------------------------------------------
# Cutover cleanup 4: invalid observations are rejected, and bin boundaries keep their exact meaning.
# ---------------------------------------------------------------------------

from decimal import Context, ROUND_HALF_UP  # noqa: E402

NAN_TYPES = [float, np.float64, np.float32, np.float16]
LEGACY_NM = dict(family="affinity", assay="study", lower=5.0, upper=50.0, support=60, scale="nM",
                 direction="lower_is_better")


def nan_of(kind):
    return kind("nan")


def display_thresholds(direction="higher_is_better", lower=10.0, upper=20.0):
    return conditions.BinThresholds("display", "d", lower, upper, 50, "rank", direction)


@pytest.mark.parametrize("kind", NAN_TYPES)
@pytest.mark.parametrize("unit", ["nM", "M", "pKD"])
def test_a_nan_point_of_any_float_width_is_missing_and_never_a_class_for_an_affinity_assay(kind, unit, decade):
    report = conditions.classify_bin(decade, value=nan_of(kind), unit=unit)
    assert report["class"] is None and report["status"] == "missing", (kind, unit, report)


@pytest.mark.parametrize("kind", NAN_TYPES)
@pytest.mark.parametrize("direction", ["higher_is_better", "lower_is_better"])
def test_a_nan_point_of_any_float_width_is_missing_for_a_non_affinity_assay(kind, direction):
    report = conditions.classify_bin(display_thresholds(direction), value=nan_of(kind))
    assert report["class"] is None and report["status"] == "missing"


@pytest.mark.parametrize("kind", NAN_TYPES)
@pytest.mark.parametrize("shape", ["nan_low", "nan_high", "both", "nan_with_none_high", "none_with_nan_high"])
def test_a_nan_interval_endpoint_is_missing_evidence_wherever_it_sits(kind, shape, decade):
    nan = nan_of(kind)
    interval = {"nan_low": (nan, 9.0), "nan_high": (1.0, nan), "both": (nan, nan), "nan_with_none_high": (nan, None),
                "none_with_nan_high": (None, nan)}[shape]
    for thresholds, unit in ((decade, "nM"), (decade, "M"), (decade, "pKD"),
                             (display_thresholds("higher_is_better"), None), (display_thresholds("lower_is_better"), None)):
        for lower_inclusive in (True, False):
            report = conditions.classify_bin(thresholds, interval=interval, unit=unit, lower_inclusive=lower_inclusive)
            assert report["class"] is None and report["status"] == "missing", (kind, shape, unit, report)


def test_no_nan_endpoint_can_return_the_high_bin_and_a_none_endpoint_is_still_an_unbounded_limit(decade):
    # (NaN, None) used to compare as ``nan <= cut`` (False) all the way up and come back as the HIGH class.
    for thresholds in (display_thresholds("higher_is_better"), display_thresholds("lower_is_better")):
        assert conditions.assign_bin(thresholds, interval=(np.float32("nan"), None)) is None
    assert conditions.assign_bin(display_thresholds(), interval=(None, 5.0)) == "low"          # (None, cutoff): a real limit
    assert conditions.assign_bin(display_thresholds(), interval=(25.0, None)) == "high"
    assert conditions.assign_bin(decade, interval=(None, 0.5)) == "high"                         # 0 < KD <= 0.5 nM
    assert conditions.classify_bin(decade, interval=(None, 1.0))["status"] == "censored_spans_classes"
    with pytest.raises(ValueError, match="Inverted"):
        conditions.assign_bin(decade, interval=(5.0, 1.0))                                       # real endpoints still compare


@pytest.mark.parametrize("flag", [True, False, np.True_, np.False_])
def test_a_boolean_is_never_a_measurement(flag, decade):
    for thresholds in (decade, display_thresholds()):
        point = conditions.classify_bin(thresholds, value=flag)
        assert point["class"] is None and point["status"] == "invalid" and "boolean" in point["reason"]
        for interval in ((flag, 5.0), (1.0, flag), (flag, None), (None, flag)):
            report = conditions.classify_bin(thresholds, interval=interval)
            assert report["class"] is None and report["status"] == "invalid" and "boolean" in report["reason"], interval
    with pytest.raises(ValueError, match="boolean"):
        conditions.to_pkd(flag, "nM")
    with pytest.raises(ValueError, match="boolean"):
        conditions.fit_bin_thresholds([*NM_COHORT, flag], scale="nM", direction="lower_is_better", assay="s",
                                      family="affinity", minimum_support=5)
    assert conditions.assign_bin(decade, value=1.0) == "mid" and conditions.assign_bin(decade, value=np.float32(3.0)) == "mid"


def test_an_unknown_family_fails_at_both_entry_points_and_a_known_one_still_works():
    ok = dict(assay="s", lower=1.0, upper=10.0, support=60, scale="nM", direction="lower_is_better")
    for family in ("Affinity", "AFFINITY", "affinity ", "binding", "", None, 3):
        with pytest.raises(ValueError, match="family"):
            conditions.BinThresholds(family=family, **ok)
        with pytest.raises(ValueError, match="family"):
            conditions.fit_bin_thresholds(NM_COHORT, family=family, assay="s", scale="nM", direction="lower_is_better",
                                          minimum_support=5)
        with pytest.raises(ValueError, match="family"):                       # refused even when there is nothing to fit
            conditions.fit_bin_thresholds([], family=family, assay="s", scale="nM", direction="lower_is_better")
    for family in conditions.FAMILIES:
        scale, direction = ("nM", "lower_is_better") if family == "affinity" else ("rank", "higher_is_better")
        conditions.BinThresholds(family=family, assay="s", lower=1.0, upper=10.0, support=60, scale=scale, direction=direction)


def test_raw_concentrations_must_be_positive_before_the_minimum_support_early_return():
    for scale in ("nM", "M", "uM"):
        for values in ([-1.0, 0.0], [0.0], [5.0, -1e-9], [5.0, 0.0, 7.0]):
            with pytest.raises(ValueError, match="must be positive"):
                conditions.fit_bin_thresholds(values, scale=scale, direction="lower_is_better", assay="s",
                                              family="affinity", minimum_support=30)
    # valid low-support values still return no thresholds, and a missing value is dropped, not refused
    assert conditions.fit_bin_thresholds([1.0, 2.0, float("nan")], scale="nM", direction="lower_is_better", assay="s",
                                         family="affinity", minimum_support=30) is None
    assert conditions.fit_bin_thresholds([], scale="nM", direction="lower_is_better", assay="s", family="affinity") is None
    # a pKD of zero (1 M) or below is an ordinary transformed value
    assert conditions.fit_bin_thresholds([-1.0, 0.0], scale="pKD", direction="higher_is_better", assay="s",
                                         family="affinity", minimum_support=30) is None
    fitted = conditions.fit_bin_thresholds([0.0, *np.linspace(-1.0, 3.0, 40)], scale="pKD", direction="higher_is_better",
                                           assay="s", family="affinity", minimum_support=30)
    assert fitted is not None and fitted.canonical_cuts[0] < fitted.canonical_cuts[1]


@pytest.mark.parametrize("convention", ["higher_quality_class", "", None, "lower_quality_class ", 3])
def test_an_unsupported_tie_convention_in_a_saved_document_raises_for_every_kind_of_record(convention):
    affinity = fit_cohort(NM_COHORT, "nM").document()
    display = conditions.fit_bin_thresholds(np.arange(40, dtype=float), scale="log_enrichment", direction="higher_is_better",
                                            assay="d", family="display", minimum_support=30).document()
    historical = {key: value for key, value in affinity.items() if key not in ("schema", "canonical_cuts")}
    for document in (affinity, display, historical):
        with pytest.raises(ValueError, match="tie convention"):
            conditions.BinThresholds.from_document({**document, "tie_convention": convention})
        document = {key: value for key, value in document.items()}
    for document in (affinity, display, historical):                                 # the controls: the real convention, and none
        conditions.BinThresholds.from_document({**document, "tie_convention": "lower_quality_class"})
        conditions.BinThresholds.from_document({key: v for key, v in document.items() if key != "tie_convention"})


def test_a_current_non_affinity_record_keeps_its_cohort_digest_and_dropped_count_through_a_round_trip():
    values = np.concatenate([np.arange(40, dtype=float), [np.nan, np.nan, np.nan]])
    fitted = conditions.fit_bin_thresholds(values, scale="log_enrichment", direction="higher_is_better", assay="d",
                                           family="display", minimum_support=30)
    assert fitted.canonical_cuts is None and fitted.missing_dropped == 3 and fitted.cohort_sha256
    again = conditions.BinThresholds.from_document(fitted.document())
    assert again.cohort_sha256 == fitted.cohort_sha256 and again.missing_dropped == 3
    assert again.document() == fitted.document() and again == fitted
    affinity = fit_cohort([float("nan"), *NM_COHORT], "nM")                        # the existing affinity behaviour is unchanged
    back = conditions.BinThresholds.from_document(affinity.document())
    assert (back.cohort_sha256, back.missing_dropped, back.canonical_cuts) == (
        affinity.cohort_sha256, 1, affinity.canonical_cuts)
    historical = conditions.BinThresholds.from_document({"family": "display", "assay": "d", "lower": 1.0, "upper": 2.0,
                                                         "support": 40, "scale": "rank", "direction": "higher_is_better"})
    assert historical.cohort_sha256 is None and historical.missing_dropped == 0


# -- significant-digit rounding intervals ----------------------------------------------------------------------

def _rounds_to(x, value, digits):
    """Does the decimal ``x`` round (half up) to ``value`` at ``digits`` significant digits?"""
    return Context(prec=digits, rounding=ROUND_HALF_UP).create_decimal(x) == Decimal(repr(value))


@pytest.mark.parametrize("value", [1.0, -1.0, 10.0, -10.0, 0.1, 1e-3, -1e-3, 100.0, 1e-9, 3.0, -3.0, 2.5, 25.0, 0.045])
@pytest.mark.parametrize("digits", [1, 2, 3, 4])
def test_the_published_interval_is_exactly_the_set_of_decimals_that_round_to_the_value(value, digits):
    if digits < len(Decimal(repr(abs(value))).normalize().as_tuple().digits):
        pytest.skip("a value with more significant digits than were published is not a published value")
    low, high = conditions._published_interval(value, digits)
    low_d, high_d = Decimal(repr(low)), Decimal(repr(high))
    step = Decimal(10) ** (Decimal(repr(abs(value))).adjusted() - digits - 3)
    inside_low, inside_high = low_d + step, high_d - step
    assert _rounds_to(inside_low, value, digits) and _rounds_to(inside_high, value, digits), (value, digits, low, high)
    assert not _rounds_to(low_d - step, value, digits) and not _rounds_to(high_d + step, value, digits), (value, digits, low, high)


def test_one_significant_digit_gives_the_handoffs_intervals_for_a_signed_power_of_ten():
    assert conditions._published_interval(1.0, 1) == (0.95, 1.5)
    assert conditions._published_interval(-1.0, 1) == (-1.5, -0.95)
    assert conditions._published_interval(3.0, 1) == (2.5, 3.5)                      # not a power of ten: symmetric
    assert conditions._published_interval(0.0, 2) == (0.0, 0.0)
    assert conditions._published_interval(1e-3, 1) == (0.00095, 0.0015)
    assert conditions._published_interval(100.0, 2) == (99.5, 105.0)


def test_one_at_one_digit_is_wholly_above_a_cut_of_point_eight_and_the_mirror_wholly_below_minus_point_eight():
    above = display_thresholds("higher_is_better", lower=0.8, upper=3.0)
    report = conditions.classify_bin(above, value=1.0, published_digits=1)
    assert report["class"] == "mid" and report["status"] == "assigned"                  # the old symmetric [0.5, 1.5] straddled 0.8
    below = display_thresholds("higher_is_better", lower=-3.0, upper=-0.8)
    report = conditions.classify_bin(below, value=-1.0, published_digits=1)
    assert report["class"] == "mid" and report["status"] == "assigned"                  # [-1.5, -0.95] is below -0.8
    # the same two values under the opposite direction are the mirror image
    flipped = display_thresholds("lower_is_better", lower=0.8, upper=3.0)
    assert conditions.classify_bin(flipped, value=1.0, published_digits=1)["class"] == "mid"


def test_a_cut_inside_the_rounding_interval_stays_unresolved_and_one_outside_it_does_not():
    for cut in (0.96, 1.0, 1.2, 1.49):
        report = conditions.classify_bin(display_thresholds("higher_is_better", lower=cut, upper=3.0), value=1.0, published_digits=1)
        assert report["class"] is None and report["status"] == "unresolved_boundary", cut
    for cut in (-1.49, -1.0, -0.96):
        report = conditions.classify_bin(display_thresholds("higher_is_better", lower=-3.0, upper=cut), value=-1.0, published_digits=1)
        assert report["class"] is None and report["status"] == "unresolved_boundary", cut
    for cut in (0.94, 1.51):                                                             # just outside either end
        report = conditions.classify_bin(display_thresholds("higher_is_better", lower=cut if cut < 1 else 0.5, upper=cut if cut > 1 else 3.0),
                                         value=1.0, published_digits=1)
        assert report["status"] == "assigned", cut


def test_the_wide_side_of_a_power_of_ten_is_away_from_zero_in_a_concentration_unit(decade):
    # 1.0 nM published to one digit stands for [0.95, 1.5] nM and straddles T = 1 nM (unresolved) ...
    assert conditions.classify_bin(decade, value=1.0, published_digits=1)["status"] == "unresolved_boundary"
    # ... but 10 nM at one digit is [9.5, 15]: it straddles W = 10 nM too. 100 nM (a power of ten) is [95, 150], all 'low'.
    assert conditions.classify_bin(decade, value=100.0, published_digits=1)["class"] == "low"
    assert conditions.classify_bin(decade, value=0.1, published_digits=1)["class"] == "high"          # [0.095, 0.15] nM


# -- legacy raw cuts compared exactly -----------------------------------------------------------------------------

def _below(x):
    return float(np.nextafter(x, 0.0))


def _above(x):
    return float(np.nextafter(x, np.inf))


def _molar(nm):
    return float(Decimal(repr(nm)).scaleb(-9))


def test_pkd_collapses_neighbouring_raw_concentrations_which_is_why_a_legacy_cut_is_compared_raw():
    assert conditions.to_pkd(5.0, "nM") == conditions.to_pkd(_below(5.0), "nM") == conditions.to_pkd(_above(5.0), "nM")
    assert _below(5.0) < 5.0 < _above(5.0)


def test_a_legacy_raw_cut_ties_at_the_lower_class_and_the_float_just_below_it_is_stricter():
    legacy = conditions.BinThresholds(**LEGACY_NM)
    assert legacy.interpretation == "legacy_raw_units_converted_to_pkd"
    for tight, weak in ((5.0, 50.0),):
        in_unit = lambda nm: [("nM", nm), ("M", _molar(nm))]
        for unit, value in in_unit(tight):
            assert conditions.assign_bin(legacy, value=value, unit=unit) == "mid", (unit, value)               # a tie: the lower class
        for unit, value in in_unit(_below(tight)):
            assert conditions.assign_bin(legacy, value=value, unit=unit) == "high", (unit, value)              # strictly tighter
        for unit, value in in_unit(_above(tight)):
            assert conditions.assign_bin(legacy, value=value, unit=unit) == "mid", (unit, value)               # strictly weaker
        for unit, value in in_unit(weak):
            assert conditions.assign_bin(legacy, value=value, unit=unit) == "low", (unit, value)
        for unit, value in in_unit(_below(weak)):
            assert conditions.assign_bin(legacy, value=value, unit=unit) == "mid", (unit, value)
        for unit, value in in_unit(_above(weak)):
            assert conditions.assign_bin(legacy, value=value, unit=unit) == "low", (unit, value)
    assert conditions.assign_bin(legacy, value=conditions.to_pkd(5.0, "nM"), unit="pKD") == "mid"             # the pKD control
    assert conditions.assign_bin(legacy, value=2.0) == "high" and conditions.assign_bin(legacy, value=20.0) == "mid"
    assert conditions.assign_bin(legacy, value=500.0) == "low"


def test_a_legacy_cut_written_in_molar_is_compared_in_one_decimal_unit_with_a_value_written_in_nanomolar():
    legacy = conditions.BinThresholds("affinity", "study", 5e-9, 5e-8, 60, "M", "lower_is_better")
    assert conditions.assign_bin(legacy, value=5.0, unit="nM") == "mid" == conditions.assign_bin(legacy, value=5e-9, unit="M")
    assert conditions.assign_bin(legacy, value=_below(5.0), unit="nM") == "high"
    assert conditions.assign_bin(legacy, value=_above(5.0), unit="nM") == "mid"
    assert conditions.assign_bin(legacy, value=50.0, unit="nM") == "low" == conditions.assign_bin(legacy, value=5e-8, unit="M")
    assert conditions.assign_bin(legacy, value=_below(50.0), unit="nM") == "mid"


@pytest.mark.parametrize("lower_inclusive,upper_inclusive,expected", [
    (True, True, None), (True, False, "high"), (False, True, None), (False, False, "high")])
def test_endpoint_openness_survives_a_pair_of_endpoints_that_pkd_cannot_tell_apart(lower_inclusive, upper_inclusive, expected):
    legacy = conditions.BinThresholds(**LEGACY_NM)
    # [below(5), 5] reaches KD = 5 (a tie -> mid) only if the upper end is closed; as pKD both ends are one float.
    got = conditions.classify_bin(legacy, interval=(_below(5.0), 5.0), lower_inclusive=lower_inclusive,
                                  upper_inclusive=upper_inclusive)
    assert (got["class"], got["status"]) == ((expected, "assigned") if expected else (None, "censored_spans_classes")), got


def test_an_open_interval_between_two_floats_pkd_cannot_separate_is_not_called_empty():
    legacy = conditions.BinThresholds(**LEGACY_NM)
    wide = conditions.classify_bin(legacy, interval=(_below(5.0), 5.0), lower_inclusive=False, upper_inclusive=False)
    assert wide["status"] == "assigned" and wide["class"] == "high"                  # a real, nonempty set of KD < T
    point = conditions.classify_bin(legacy, interval=(5.0, 5.0), lower_inclusive=True, upper_inclusive=False)
    assert point["status"] == "invalid" and "empty" in point["reason"]                # a genuinely empty set is still invalid
    assert conditions.classify_bin(legacy, interval=(5.0, 5.0))["class"] == "mid"


def test_legacy_censoring_controls_are_unchanged_by_the_exact_comparison():
    legacy = conditions.BinThresholds(**LEGACY_NM)
    cases = [(None, 5.0, True, False, "high"), (None, 5.0, True, True, None), (None, 4.9, True, True, "high"),
             (50.0, None, True, True, "low"), (50.0, None, False, True, "low"), (5.0, 50.0, True, True, None),
             (5.0, 50.0, True, False, "mid"), (5.0, 50.0, False, False, "mid"), (10.0, 20.0, True, True, "mid"),
             (1.0, 4.0, True, True, "high"), (0.0, 5.0, True, False, "high")]
    for low, high, lo_in, hi_in, expected in cases:
        for unit, scale in (("nM", 1.0), ("M", 1e-9)):
            interval = (None if low is None else float(Decimal(repr(low)).scaleb(-9 if unit == "M" else 0)),
                        None if high is None else float(Decimal(repr(high)).scaleb(-9 if unit == "M" else 0)))
            assert conditions.assign_bin(legacy, interval=interval, unit=unit, lower_inclusive=lo_in,
                                         upper_inclusive=hi_in) == expected, (low, high, lo_in, hi_in, unit)
    # published precision that straddles the cut is still unresolved
    assert conditions.classify_bin(legacy, value=5.0, published_digits=1)["status"] == "unresolved_boundary"
    assert conditions.classify_bin(legacy, value=20.0, published_digits=2)["class"] == "mid"


def test_stored_canonical_cuts_stay_authoritative_for_a_current_record():
    current = fit_cohort(NM_COHORT, "nM")
    assert current.interpretation == "stored_canonical_pkd"
    low_mid, mid_high = current.canonical_cuts
    assert conditions.assign_bin(current, value=low_mid, unit="pKD") == "low"            # pKD tie: the lower class
    assert conditions.assign_bin(current, value=mid_high, unit="pKD") == "mid"
    assert conditions.assign_bin(current, value=float(np.nextafter(mid_high, np.inf)), unit="pKD") == "high"
    # a legacy-style cut that sits where a stored one does is judged by the stored coordinate, not re-derived raw
    twin = conditions.BinThresholds("affinity", "study", current.lower, current.upper, 60, "nM", "lower_is_better",
                                    canonical_cuts=current.canonical_cuts)
    assert twin.interpretation == "stored_canonical_pkd"


def test_a_value_equal_to_a_displayed_cutoff_is_a_tie_in_every_unit_even_when_the_display_conversion_is_off_by_an_ulp():
    """~1% of displayed cutoffs do not convert back to the stored pKD cut (e.g. 7.455045065257273 -> 35.0715479515105 nM
    -> 7.4550450652572735), which used to push a measurement AT its own displayed cutoff into the stricter class."""
    random_cuts = np.random.default_rng(0).uniform(4.0, 11.0, 4000)
    off_by_one = [c for c in random_cuts if conditions.to_pkd(conditions.from_pkd(float(c), "nM"), "nM") != float(c)]
    assert len(off_by_one) > 20, "the fixture must contain cuts whose display conversion does not round-trip"
    for cut in [*off_by_one[:25], 7.455045065257273, 5.325739299880492]:
        cut = float(cut)
        record = conditions.BinThresholds("affinity", "s", conditions.from_pkd(cut + 1.0, "nM"),
                                          conditions.from_pkd(cut, "nM"), 60, "nM", "lower_is_better",
                                          canonical_cuts=(cut, cut + 1.0))
        for unit in ("nM", "uM", "M"):
            shown = record.display(unit)
            assert conditions.assign_bin(record, value=shown["upper"], unit=unit) == "low", (cut, unit)      # the low/mid cut
            assert conditions.assign_bin(record, value=shown["lower"], unit=unit) == "mid", (cut, cut + 1.0, unit)  # the mid/high cut
    # a value strictly on either side of the displayed cutoff is not a tie
    record = conditions.BinThresholds("affinity", "s", conditions.from_pkd(9.0, "nM"), conditions.from_pkd(8.0, "nM"), 60,
                                      "nM", "lower_is_better", canonical_cuts=(8.0, 9.0))     # T = 1 nM, W = 10 nM
    assert conditions.assign_bin(record, value=1.0, unit="nM") == "mid"                       # at the tight cut: the lower class
    assert conditions.assign_bin(record, value=0.9999999, unit="nM") == "high"
    assert conditions.assign_bin(record, value=1.0000001, unit="nM") == "mid"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="actual MPS hardware is not available")
def test_actual_mps_accepts_a_device_weight_mask_for_host_resident_side_tensors():
    """The mask must live on the device of the tensor it indexes: weights on the accelerator, bounds and ids on the host."""
    device = torch.device("mps")
    head = ObservationHeads(3, assays=["a", "b"], width=3).to(device)
    rep = torch.randn(5, 3, device=device)
    weights = torch.tensor([1.0, 0.0, 1.0, 0.5, 1.0], device=device)
    ids = torch.tensor([0, 1, 0, 1, 0])                                              # host
    ok = torch.ones(5, dtype=torch.bool)
    loss, rows = head.interval_loss(rep, torch.zeros(5), torch.ones(5), ok, ok, ids, weights)
    assert rows == 4 and bool(torch.isfinite(loss))
    loss, rows = head.ordinal_loss(rep, torch.tensor([0, 1, 2, 1, 0]), weights)           # host labels
    assert rows == 4 and bool(torch.isfinite(loss))
    loss, rows = head.enrichment_loss(rep, torch.tensor([0, 2]), torch.tensor([3, 4]), torch.tensor([1.0, 0.5], device=device))
    assert rows == 2 and bool(torch.isfinite(loss))


# -- CUT-01: the saved cutoff representation is authoritative; NaN in any spelling is missing; record metadata -----
import json  # noqa: E402

#: A /2 document exactly as the pre-CUT-01 writer saved a LEGACY raw-unit record (5 nM / 50 nM, lower is better).
#: Frozen as a literal on purpose: it must not depend on the code under test. Its ``canonical_cuts`` are derived
#: from the raw fields and its ``display`` carries the writer's pKD round-trip error (5.000000000000003).
OLD_WRITER_LEGACY_DOCUMENT = {
    "schema": "bin-thresholds/2", "family": "affinity", "assay": "study", "parent": "*",
    "population": "affinity::study::*", "lower": 5.0, "upper": 50.0, "support": 60, "scale": "nM",
    "direction": "lower_is_better", "tie_convention": "lower_quality_class",
    "interpretation": "legacy_raw_units_converted_to_pkd", "coordinate": "pKD",
    "canonical_cuts": [7.301029995663981, 8.301029995663981],
    "display": {"unit": "nM", "lower": 5.000000000000003, "upper": 50.00000000000002},
    "cohort_sha256": None, "missing_dropped": 0}
LEGACY = "legacy_raw_units_converted_to_pkd"
#: (nM value, expected class) for a legacy 5 nM / 50 nM record: the float just below a raw cut is the STRICTER class.
LEGACY_EXPECTED = [(_below(5.0), "high"), (5.0, "mid"), (_above(5.0), "mid"),
                   (_below(50.0), "mid"), (50.0, "low"), (_above(50.0), "low")]


def _saved_and_reloaded(record):
    """A real save/load: through JSON text, as a stored document travels."""
    return conditions.BinThresholds.from_document(json.loads(json.dumps(record.document())))


def _assert_legacy_classes(record):
    for nm, expected in LEGACY_EXPECTED:
        for unit, value in (("nM", nm), ("M", _molar(nm))):
            assert conditions.assign_bin(record, value=value, unit=unit) == expected, (unit, repr(nm))


@pytest.mark.parametrize("source", ["old_writer_literal", "fresh_round_trip", "second_generation"])
def test_a_legacy_raw_record_keeps_its_interpretation_and_its_exact_classes_after_reload(source):
    legacy = conditions.BinThresholds(**LEGACY_NM)
    if source == "old_writer_literal":
        loaded = conditions.BinThresholds.from_document(dict(OLD_WRITER_LEGACY_DOCUMENT))
    elif source == "fresh_round_trip":
        loaded = _saved_and_reloaded(legacy)
    else:
        loaded = _saved_and_reloaded(_saved_and_reloaded(legacy))
    assert loaded.interpretation == LEGACY
    _assert_legacy_classes(loaded)                       # literal classes, not "same as the record it came from"
    _assert_legacy_classes(legacy)                       # and the source record itself: the oracle is not circular
    assert (loaded.lower, loaded.upper, loaded.canonical_cuts) == (legacy.lower, legacy.upper, legacy.canonical_cuts)


def test_a_legacy_record_written_in_molar_or_pkd_also_keeps_its_interpretation():
    in_molar = conditions.BinThresholds("affinity", "study", 5e-9, 5e-8, 60, "M", "lower_is_better")
    in_pkd = conditions.BinThresholds("affinity", "study", 8.0, 9.0, 60, "pKD", "higher_is_better")
    for record in (in_molar, in_pkd):
        assert record.interpretation == LEGACY
        assert _saved_and_reloaded(record).interpretation == LEGACY
        assert _saved_and_reloaded(record).document() == record.document()
    for nm, expected in LEGACY_EXPECTED:
        assert conditions.assign_bin(_saved_and_reloaded(in_molar), value=_molar(nm), unit="M") == expected


def test_a_fitted_record_still_reloads_as_stored_canonical_pkd_and_a_pkd_cut_is_still_judged_in_pkd():
    fitted = fit_cohort(NM_COHORT, "nM")
    assert fitted.interpretation == "stored_canonical_pkd"
    loaded = _saved_and_reloaded(fitted)
    assert loaded.interpretation == "stored_canonical_pkd" and loaded.canonical_cuts == fitted.canonical_cuts
    assert loaded.document() == fitted.document()
    low_mid, mid_high = fitted.canonical_cuts
    for record in (fitted, loaded):
        assert conditions.assign_bin(record, value=low_mid, unit="pKD") == "low"                      # a pKD tie: lower class
        assert conditions.assign_bin(record, value=float(np.nextafter(mid_high, np.inf)), unit="pKD") == "high"


def test_a_saved_interpretation_that_contradicts_its_own_cuts_or_family_is_refused():
    base = dict(OLD_WRITER_LEGACY_DOCUMENT)
    bad = [
        {**base, "interpretation": "something_else"},                                            # unknown tag
        {**base, "canonical_cuts": [7.0, 8.0]},                                                  # legacy tag, cuts disagree with raw
        {**base, "interpretation": "stored_canonical_pkd", "canonical_cuts": None},              # stored tag with no cuts
        {**conditions.BinThresholds("display", "d", 10.0, 20.0, 50, "rank", "higher_is_better").document(),
         "interpretation": "stored_canonical_pkd"},                                              # non-affinity cannot be stored-pKD
    ]
    for document in bad:
        with pytest.raises(ValueError):
            conditions.BinThresholds.from_document(document)
    # controls: the untouched literal, and a /2 document from before the tag existed, both still load
    assert conditions.BinThresholds.from_document(dict(base)).interpretation == LEGACY
    untagged = {k: v for k, v in base.items() if k != "interpretation"}
    legacy_untagged = conditions.BinThresholds.from_document(untagged)
    # an UNTAGGED /2 document cannot say which representation it meant, so its cuts are taken as stored: this pins
    # that documented compatibility behaviour rather than leaving "cuts is not None" true under either reading
    assert legacy_untagged.interpretation == "stored_canonical_pkd"
    assert conditions.assign_bin(legacy_untagged, value=_below(5.0), unit="nM") == "mid"
    # but a tag that is PRESENT and null is not an absent tag: it contradicts whatever the record reads as
    with pytest.raises(ValueError):
        conditions.BinThresholds.from_document({**base, "interpretation": None})


def test_a_legacy_record_displays_its_own_raw_cuts_in_its_own_unit_and_a_fitted_one_still_derives_them():
    legacy = conditions.BinThresholds(**LEGACY_NM)
    assert legacy.display() == {"unit": "nM", "lower": 5.0, "upper": 50.0}
    assert legacy.display("nM") == {"unit": "nM", "lower": 5.0, "upper": 50.0}
    assert legacy.document()["display"] == {"unit": "nM", "lower": 5.0, "upper": 50.0}
    assert legacy.display("pKD") == {"unit": "pKD", "lower": legacy.canonical_cuts[0], "upper": legacy.canonical_cuts[1]}
    assert legacy.display("uM")["lower"] == pytest.approx(0.005, rel=1e-12)                           # other units: derived
    fitted = fit_cohort(NM_COHORT, "nM")
    assert fitted.display("nM")["lower"] == pytest.approx(fitted.lower)
    assert fitted.display("pKD")["upper"] == fitted.canonical_cuts[1]
    # discriminating: the constructor admits display fields within 1e-9 of the stored cuts; a STORED record must still
    # DERIVE its display from the cuts (1.0 exactly), not echo the field it was given (1.0000000001)
    stored = conditions.BinThresholds("affinity", "s", 1.0000000001, 10.0, 60, "nM", "lower_is_better",
                                      canonical_cuts=(8.0, 9.0))
    assert stored.interpretation == "stored_canonical_pkd" and stored.display("nM")["lower"] == 1.0


NAN_SPELLINGS = [Decimal("NaN"), Decimal("sNaN"), "nan", "NaN", torch.tensor(float("nan")), np.float32("nan"),
                 np.float16("nan"), float("nan")]


def _nan_id(value):
    return f"{type(value).__name__}:{value}"


def _nan_thresholds(which):
    if which == "affinity_nM":
        return conditions.BinThresholds(**LEGACY_NM), "nM", 20.0
    if which == "affinity_pKD":
        return conditions.BinThresholds("affinity", "study", 8.0, 9.0, 60, "pKD", "higher_is_better"), "pKD", 8.5
    return conditions.BinThresholds("display", "d", 10.0, 20.0, 50, "rank", "higher_is_better"), None, 15.0


@pytest.mark.parametrize("nan", NAN_SPELLINGS, ids=_nan_id)
@pytest.mark.parametrize("shape", ["point", "nan_low", "nan_high", "finite_nan"])
@pytest.mark.parametrize("which", ["affinity_nM", "affinity_pKD", "display"])
def test_a_nan_in_any_spelling_is_missing_evidence_never_a_class(nan, shape, which):
    thresholds, unit, number = _nan_thresholds(which)
    kwargs = {"point": dict(value=nan), "nan_low": dict(interval=(nan, None)), "nan_high": dict(interval=(None, nan)),
              "finite_nan": dict(interval=(number, nan))}[shape]
    report = conditions.classify_bin(thresholds, unit=unit, **kwargs)
    assert report["class"] is None and report["status"] == "missing", report


@pytest.mark.parametrize("which", ["affinity_nM", "affinity_pKD", "display"])
def test_the_neighbours_of_a_nan_are_unchanged_booleans_infinities_open_ends_and_inverted_pairs(which):
    thresholds, unit, number = _nan_thresholds(which)
    assert conditions.classify_bin(thresholds, unit=unit, value=True)["status"] == "invalid"
    assert conditions.classify_bin(thresholds, unit=unit, value=np.bool_(True))["status"] == "invalid"
    assert conditions.classify_bin(thresholds, unit=unit, value=float("inf"))["status"] == "invalid"
    assert conditions.classify_bin(thresholds, unit=unit, value="inf")["status"] == "invalid"
    assert conditions.classify_bin(thresholds, unit=unit, value=None)["status"] == "missing"
    assert conditions.classify_bin(thresholds, unit=unit, interval=(number, None))["status"] == "censored_spans_classes"  # None: open end, not missing
    assert conditions.classify_bin(thresholds, unit=unit, value=number)["status"] == "assigned"
    with pytest.raises(ValueError):
        conditions.classify_bin(thresholds, unit=unit, interval=(number + 1, number))     # inverted finite pair


@pytest.mark.parametrize("bad", [True, False, None, -1, 1.5, "3", np.bool_(True), np.timedelta64(1, "D")])
def test_missing_dropped_must_be_a_nonnegative_integer_on_reload_and_on_construction(bad):
    display = conditions.BinThresholds("display", "d", 10.0, 20.0, 50, "rank", "higher_is_better")
    for document in (OLD_WRITER_LEGACY_DOCUMENT, display.document()):          # affinity AND non-affinity
        with pytest.raises(ValueError):
            conditions.BinThresholds.from_document({**document, "missing_dropped": bad})
    with pytest.raises(ValueError):
        conditions.BinThresholds(**LEGACY_NM, missing_dropped=bad)
    with pytest.raises(ValueError):
        conditions.BinThresholds("display", "d", 10.0, 20.0, 50, "rank", "higher_is_better", missing_dropped=bad)


def test_missing_dropped_zero_positive_and_absent_all_still_load():
    document = dict(OLD_WRITER_LEGACY_DOCUMENT)
    for good in (0, 3, np.int64(2), np.uint8(4)):
        record = conditions.BinThresholds.from_document({**document, "missing_dropped": good})
        assert record.missing_dropped == good and type(record.missing_dropped) is int      # stored as a plain int
    absent = {k: v for k, v in document.items() if k != "missing_dropped"}
    assert conditions.BinThresholds.from_document(absent).missing_dropped == 0


@pytest.mark.parametrize("cuts", [(1.0, 2.0), [1.0, 2.0], 5, "ab", (1.0,)])
def test_a_non_affinity_record_cannot_carry_canonical_cuts_whatever_their_shape(cuts):
    display = conditions.BinThresholds("display", "d", 10.0, 20.0, 50, "rank", "higher_is_better")
    with pytest.raises(ValueError):
        conditions.BinThresholds.from_document({**display.document(), "canonical_cuts": cuts})
    with pytest.raises(ValueError):
        conditions.BinThresholds("display", "d", 10.0, 20.0, 50, "rank", "higher_is_better", canonical_cuts=cuts)
    assert _saved_and_reloaded(display).canonical_cuts is None                           # control: the null form is normal
    assert _saved_and_reloaded(display).document() == display.document()


#: Malformed canonical cuts for the stored fixture below (a pKD record whose display fields are 1.0 / 2.0). Every
#: element-level case is numerically EQUIVALENT to the good pair (1.0, 2.0), so the only thing wrong with it is the
#: element's type or size: a case that disagreed with the display fields would be refused for that reason instead.
STORED_MALFORMED = [5, "ab", (1.0,), [1.0, 2.0, 3.0], (float("nan"), 2.0), (float("inf"), 2.0), (2.0, 1.0),
                    [True, 2.0], [np.bool_(True), 2.0], ["1.0", "2.0"], [[1.0], 2.0], [None, 2.0], [10 ** 400, 2.0]]
_LEGACY_CUTS = tuple(OLD_WRITER_LEGACY_DOCUMENT["canonical_cuts"])
LEGACY_CACHE_MALFORMED = [5, "ab", (_LEGACY_CUTS[0],), [*_LEGACY_CUTS, 9.0], (float("nan"), _LEGACY_CUTS[1]),
                          (float("inf"), _LEGACY_CUTS[1]), [str(_LEGACY_CUTS[0]), str(_LEGACY_CUTS[1])],
                          [[_LEGACY_CUTS[0]], _LEGACY_CUTS[1]], [None, _LEGACY_CUTS[1]], [10 ** 400, _LEGACY_CUTS[1]],
                          [np.bool_(True), _LEGACY_CUTS[1]]]


@pytest.mark.parametrize("cuts", STORED_MALFORMED, ids=repr)
def test_malformed_canonical_cuts_on_a_stored_record_are_a_value_error_never_another_exception_or_a_coercion(cuts):
    stored = conditions.BinThresholds("affinity", "s", 1.0, 2.0, 60, "pKD", "higher_is_better", canonical_cuts=(1.0, 2.0))
    assert stored.interpretation == "stored_canonical_pkd"                       # control: the same record, well formed
    assert _saved_and_reloaded(stored).canonical_cuts == (1.0, 2.0)
    with pytest.raises(ValueError):
        conditions.BinThresholds("affinity", "s", 1.0, 2.0, 60, "pKD", "higher_is_better", canonical_cuts=cuts)
    with pytest.raises(ValueError):
        conditions.BinThresholds.from_document({**stored.document(), "canonical_cuts": cuts})


@pytest.mark.parametrize("cuts", LEGACY_CACHE_MALFORMED, ids=repr)
def test_a_malformed_saved_cache_beside_a_legacy_record_is_refused_but_equal_derived_cuts_are_not(cuts):
    with pytest.raises(ValueError):
        conditions.BinThresholds.from_document({**OLD_WRITER_LEGACY_DOCUMENT, "canonical_cuts": cuts})


def test_two_raw_cutoffs_one_float_apart_derive_equal_cuts_and_that_legacy_record_still_reloads():
    """The cache check must not demand strict ordering (only the STORED branch does): this is a real legacy record."""
    close = conditions.BinThresholds("affinity", "s", 5.0, _above(5.0), 60, "nM", "lower_is_better")
    assert close.canonical_cuts[0] == close.canonical_cuts[1]
    assert _saved_and_reloaded(close).interpretation == LEGACY


def test_a_non_affinity_record_cannot_be_given_a_legacy_interpretation_by_hand():
    honest = conditions.BinThresholds("display", "d", 5.0, 50.0, 60, "nM", "higher_is_better")
    assert conditions.classify_bin(honest, value=1.0)["class"] == "low"                  # control
    with pytest.raises(ValueError):
        conditions.BinThresholds("display", "d", 5.0, 50.0, 60, "nM", "higher_is_better", interpretation=LEGACY)
    with pytest.raises(ValueError):
        conditions.BinThresholds("display", "d", 5.0, 50.0, 60, "nM", "higher_is_better",
                                 interpretation="stored_canonical_pkd")


@pytest.mark.parametrize("spelling", ["uM", "µM", "μM"])
def test_a_legacy_record_displays_every_concentration_unit_exactly_from_its_raw_cutoffs(spelling):
    legacy = conditions.BinThresholds("affinity", "s", 2.0, 20.0, 60, spelling, "lower_is_better")
    assert legacy.interpretation == LEGACY
    for target, (lower, upper) in {"uM": (2.0, 20.0), "µM": (2.0, 20.0), "μM": (2.0, 20.0), "nM": (2000.0, 20000.0),
                                   "mM": (0.002, 0.02), "M": (2e-6, 2e-5)}.items():
        shown = legacy.display(target)
        assert (shown["lower"], shown["upper"]) == (lower, upper), (spelling, target, shown)
        # feeding a displayed cutoff straight back is a TIE, which belongs to the lower-quality class
        assert conditions.assign_bin(legacy, value=shown["lower"], unit=target) == "mid", (spelling, target)
        assert conditions.assign_bin(legacy, value=shown["upper"], unit=target) == "low", (spelling, target)
    assert legacy.display("pKD")["lower"] == legacy.canonical_cuts[0]                  # pKD stays derived


def test_whitespace_around_an_affinity_scale_is_normalised_so_the_default_unit_works():
    spaced = conditions.BinThresholds("affinity", "s", 5.0, 50.0, 60, " nM ", "lower_is_better")
    assert spaced.scale == "nM"
    assert conditions.classify_bin(spaced, value=5.0)["class"] == "mid"                  # default unit: used to raise
    assert spaced.display() == {"unit": "nM", "lower": 5.0, "upper": 50.0}


def test_the_exact_comparison_does_not_depend_on_the_callers_decimal_context():
    import decimal
    legacy = conditions.BinThresholds(**LEGACY_NM)
    # Inputs are built OUTSIDE the low-precision context: ``_molar`` itself uses ``scaleb``, which would round the
    # test's own M-spelling and make the test measure its fixture instead of the code under test.
    cases = [(unit, value, expected) for nm, expected in LEGACY_EXPECTED
             for unit, value in (("nM", nm), ("M", _molar(nm)))]
    with decimal.localcontext() as context:
        context.prec = 6
        for unit, value, expected in cases:
            assert conditions.assign_bin(legacy, value=value, unit=unit) == expected, (unit, repr(value))
        assert conditions.classify_bin(legacy, interval=(_below(5.0), 5.0), lower_inclusive=False,
                                       upper_inclusive=False)["class"] == "high"


def test_a_signalling_decimal_nan_among_fitted_values_is_dropped_as_missing_like_any_other_nan():
    values = [Decimal("sNaN"), "nan", float("nan")] + [float(i) for i in range(1, 40)]
    fitted = conditions.fit_bin_thresholds(values, family="affinity", assay="s", scale="nM", direction="lower_is_better")
    assert fitted.missing_dropped == 3 and fitted.support == 39


# -- CUT-02: host float64 bounds on MPS, numpy booleans in index lists, finite flags, device placement, autocast ----
import copy  # noqa: E402

MPS_ONLY = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="actual MPS hardware is not available")
CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available (never run on the Mac)")


@MPS_ONLY
@pytest.mark.parametrize("bound_dtype", [torch.float32, torch.float64])
def test_actual_mps_interval_loss_takes_host_bounds_of_either_width_and_matches_the_independent_reference(bound_dtype):
    """The oracle is mpmath (``reference_log_probability``), NOT ``interval_loss`` run again on the CPU: a reference built
    from the code under test would collapse a narrowed bound identically and still agree with it."""
    torch.manual_seed(0)
    cpu_head = ObservationHeads(3, assays=["a", "b"], width=3)
    head = copy.deepcopy(cpu_head).to("mps")
    rep = torch.randn(6, 3)
    lower = torch.tensor([0.0, -1.0, 0.5, -2.0, 0.0, 1.0], dtype=torch.float64)
    # Row 5 is [1, 1 + 2**-30]: exact in float64, but a POINT in float32. Narrowing either bound on the way to the CPU
    # fallback turns an interval mass (log P ~ -20) into a point density (log P ~ -1), which this test must notice.
    upper = torch.tensor([1.0, 1.0, 0.5, 3.0, 2.0, 1.0 + 2.0 ** -30], dtype=torch.float64)
    if bound_dtype == torch.float32:
        upper[5] = 1.5                                            # a float32-representable twin of the same row
        lower, upper = lower.float(), upper.float()
    ok = torch.ones(6, dtype=torch.bool)
    ids = torch.tensor([0, 1, 0, 1, 0, 1])
    weights = torch.tensor([1.0, 0.5, 1.0, 1.0, 2.0, 1.0])
    loss, rows = head.interval_loss(rep.to("mps"), lower, upper, ok, ok, ids, weights.to("mps"))
    loss.backward()
    assert rows == 6 and bool(torch.isfinite(loss))

    mu = cpu_head.double().latent(rep.double()).detach()                          # the shared projection only
    sigma = cpu_head.log_scale.detach().double().exp()[ids]
    entries = [reference_log_probability(float(m), float(sg), float(lo), float(up))
               for m, sg, lo, up in zip(mu.tolist(), sigma.tolist(), lower.double().tolist(), upper.double().tolist())]
    w, total = weights.double().tolist(), float(weights.sum())
    expected = -sum(wi * float(e[0]) for wi, e in zip(w, entries)) / total
    assert loss.item() == pytest.approx(expected, rel=1e-4)
    expected_grad = torch.zeros(2, dtype=torch.float64)                           # d loss / d log_scale = sigma * d/dsigma
    for wi, e, a, sg in zip(w, entries, ids.tolist(), sigma.tolist()):
        expected_grad[a] += -wi * float(e[2]) * sg / total
    torch.testing.assert_close(head.log_scale.grad.cpu().double(), expected_grad, rtol=1e-3, atol=1e-5)


def _call_head(which, head, rep, indices, *, weights=None):
    ok = torch.ones(2, dtype=torch.bool)
    weights = torch.ones(2) if weights is None else weights
    if which == "interval":
        return head.interval_loss(rep, torch.zeros(2), torch.ones(2), ok, ok, indices, weights)
    if which == "ordinal":
        return head.ordinal_loss(rep, indices, weights)
    if which == "enrichment_left":
        return head.enrichment_loss(rep, indices, [1, 0], weights)
    return head.enrichment_loss(rep, [1, 0], indices, weights)


@pytest.mark.parametrize("which", ["interval", "ordinal", "enrichment_left", "enrichment_right"])
def test_a_numpy_boolean_inside_an_index_list_is_a_boolean_value_error_before_projection(which):
    head, rep, projection = _fresh(rows=2)
    for bad in ([0, np.bool_(True)], (0, np.bool_(True)), [np.bool_(False), 1], [0, True]):
        with pytest.raises(ValueError, match="boolean"):
            _call_head(which, head, rep, bad)
    assert projection.rows == []                                    # nothing was projected before the refusal
    loss, rows = _call_head(which, head, rep, [0, np.int64(1)])     # control: a NumPy INTEGER is an index
    assert rows == 2 and bool(torch.isfinite(loss)) and projection.rows == [2]


@pytest.mark.parametrize("bad", [torch.tensor([1, 0]), torch.tensor([1.0, 0.0]), [1, 0], torch.tensor([1, 0], dtype=torch.uint8)],
                         ids=["int64", "float", "int_list", "uint8"])
@pytest.mark.parametrize("which_flag", ["finite_lower", "finite_upper"])
@pytest.mark.parametrize("weights", [torch.ones(2), torch.zeros(2)], ids=["active", "all_inactive"])
def test_finite_flags_must_be_boolean_and_are_judged_before_projection_even_when_no_row_is_active(
        bad, which_flag, weights):
    head, rep, projection = _fresh(rows=2)
    flags = {"finite_lower": torch.ones(2, dtype=torch.bool), "finite_upper": torch.ones(2, dtype=torch.bool)}
    with pytest.raises(ValueError, match="boolean"):
        head.interval_loss(rep, torch.zeros(2), torch.ones(2), *(bad if k == which_flag else v for k, v in flags.items()),
                           torch.tensor([0, 1]), weights)
    assert projection.rows == []
    good = head.interval_loss(rep, torch.zeros(2), torch.ones(2), flags["finite_lower"], flags["finite_upper"],
                              torch.tensor([0, 1]), weights)                         # control: booleans work
    assert good[1] == int((weights > 0).sum())


def test_python_lists_of_booleans_are_valid_finite_flags_including_the_empty_batch():
    """``torch.as_tensor([])`` is float32 and ``as_tensor([np.bool_(True)])`` raises: neither may decide what a flag list is."""
    head = ObservationHeads(3, assays=["a", "b"], width=3)
    empty_ids, nothing = torch.zeros(0, dtype=torch.long), torch.zeros(0)
    loss, rows = head.interval_loss(torch.zeros(0, 3), nothing, nothing, [], [], empty_ids, nothing)
    assert rows == 0 and float(loss) == 0.0                                      # an empty batch with empty list flags
    rep = torch.randn(2, 3)
    for flags in ([True, True], (True, True), [np.bool_(True), np.bool_(True)]):
        loss, rows = head.interval_loss(rep, torch.zeros(2), torch.ones(2), flags, flags, torch.tensor([0, 1]), torch.ones(2))
        assert rows == 2 and bool(torch.isfinite(loss)), flags
    for bad in ([1, 0], [True, 0], [np.bool_(True), 1], [1.0, 0.0]):
        with pytest.raises(ValueError, match="boolean"):
            head.interval_loss(rep, torch.zeros(2), torch.ones(2), bad, [True, True], torch.tensor([0, 1]), torch.ones(2))
    with pytest.raises(ValueError, match="boolean"):                              # a TYPED empty integer tensor is still refused
        head.interval_loss(torch.zeros(0, 3), nothing, nothing, torch.zeros(0, dtype=torch.long), [], empty_ids, nothing)


def test_the_public_likelihood_refuses_non_boolean_finite_flags_too():
    mu, scale = torch.zeros(2), torch.ones(2)
    lower, upper = torch.zeros(2), torch.ones(2)
    ok = torch.ones(2, dtype=torch.bool)
    for bad in (torch.tensor([1, 0]), torch.tensor([1.0, 0.0])):
        with pytest.raises(ValueError, match="boolean"):
            interval_log_probability(mu, scale, lower, upper, finite_lower=bad, finite_upper=ok)
        with pytest.raises(ValueError, match="boolean"):
            interval_log_probability(mu, scale, lower, upper, finite_lower=ok, finite_upper=bad)
    assert bool(torch.isfinite(interval_log_probability(mu, scale, lower, upper, finite_lower=ok, finite_upper=ok)).all())


def _likelihood_operands():
    mu = torch.tensor([0.3, -1.0, 2.0, 0.0])
    scale = torch.tensor([0.5, 1.0, 2.0, 1.5])
    lower = torch.tensor([-1.0, 0.0, 1.0, -2.0])
    upper = torch.tensor([1.0, 0.0, 3.0, 0.0])                                   # row 1 is an exact point
    flags = torch.tensor([True, True, True, False])                              # row 3: open above
    return mu, scale, lower, upper, flags, torch.tensor([True, True, True, True])


def _mixed_device_likelihood(mean_device, side_device):
    mu, scale, lower, upper, finite_lower, finite_upper = _likelihood_operands()
    mu = mu.to(mean_device).requires_grad_(True)
    side_scale = scale.to(side_device).requires_grad_(True)
    value = interval_log_probability(mu, side_scale, lower.to(side_device), upper.to(side_device),
                                     finite_lower=finite_lower.to(side_device), finite_upper=finite_upper.to(side_device))
    value.sum().backward()
    return value, mu.grad, side_scale.grad


@MPS_ONLY
def test_the_likelihood_accepts_side_tensors_on_another_device_than_the_mean_and_matches_all_cpu():
    expected, expected_mu_grad, expected_scale_grad = _mixed_device_likelihood("cpu", "cpu")
    value, mu_grad, scale_grad = _mixed_device_likelihood("cpu", "mps")           # CPU mean, MPS everything else
    assert value.device.type == "cpu" and scale_grad.device.type == "mps"        # the gradient lands where the scale lives
    torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mu_grad, expected_mu_grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(scale_grad.cpu(), expected_scale_grad, rtol=1e-4, atol=1e-6)


@CUDA_ONLY
def test_cuda_likelihood_accepts_host_side_tensors_with_a_cuda_mean():
    """The opposite arrangement (CUDA mean, host side tensors). NOT executed on the development Mac."""
    # Some CPU-only CLI paths assert that their process has never initialized CUDA: keep the kernel check in a child.
    if "SMALLANTIBODYGEN_INTERVAL_CUDA_CHILD" not in os.environ:
        subprocess.run([sys.executable, "-m", "pytest", "-q",
                        __file__ + "::test_cuda_likelihood_accepts_host_side_tensors_with_a_cuda_mean"],
                       env={**os.environ, "SMALLANTIBODYGEN_INTERVAL_CUDA_CHILD": "1"}, check=True)
        return
    expected, expected_mu_grad, expected_scale_grad = _mixed_device_likelihood("cpu", "cpu")
    value, mu_grad, scale_grad = _mixed_device_likelihood("cuda", "cpu")
    torch.testing.assert_close(value.cpu(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mu_grad.cpu(), expected_mu_grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(scale_grad, expected_scale_grad, rtol=1e-4, atol=1e-6)


@MPS_ONLY
def test_the_full_precision_scope_turns_autocast_off_on_mps_and_restores_it_afterwards():
    device = torch.device("mps")
    if not torch.amp.is_autocast_available("mps"):
        pytest.skip("this torch build has no MPS autocast to disable (torch 2.4 does not)")
    assert not torch.is_autocast_enabled("mps")
    with torch.autocast("mps", dtype=torch.float16):
        assert torch.is_autocast_enabled("mps")
        with heads._full_precision_scope(device):
            assert not torch.is_autocast_enabled("mps")
        assert torch.is_autocast_enabled("mps")                                   # on -> off -> on
    assert not torch.is_autocast_enabled("mps")


@pytest.mark.parametrize("dtype", HALF)
def test_the_half_precision_ordinal_gradient_matches_an_independent_float32_oracle_for_every_latent(dtype):
    """Per element, not against one absolute tolerance sized by the largest entry (which let a zeroed small gradient pass)."""
    table = torch.tensor([-3.0, -0.5, 0.25, 1.5, 4.0, 7.0], dtype=dtype, requires_grad=True)
    head = _identity_head(dtype)
    _read_latents_from(head, table)
    classes = torch.tensor([0, 0, 1, 2, 2, 1])
    weights = torch.tensor([1.0, 1.0, 0.5, 1.0, 0.25, 1.0])
    loss, rows = head.ordinal_loss(_rows(6, dtype), classes, weights)
    loss.backward()
    leaves = table.detach().float().requires_grad_(True)                        # the latents the head actually saw
    theta = torch.tensor([0.0, math.log(2.0)])
    cumulative = torch.sigmoid(theta.unsqueeze(0) - leaves.unsqueeze(1))
    probabilities = torch.cat([cumulative[:, :1], cumulative[:, 1:] - cumulative[:, :-1], 1 - cumulative[:, -1:]], dim=1)
    oracle = -(torch.log(probabilities.gather(1, classes[:, None]).squeeze(1)) * weights).sum() / weights.sum()
    oracle.backward()
    assert rows == 6 and loss.item() == pytest.approx(oracle.item(), rel=1e-3)
    assert float(leaves.grad.abs().min()) > 0                                    # every latent really has a gradient to lose
    eps = float(torch.finfo(dtype).eps)
    torch.testing.assert_close(table.grad.float(), leaves.grad.to(dtype).float(), rtol=2 * eps, atol=0.0)
