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
    def evaluate(a, b):
        return paired.evaluate_arm(arm="test", measurements=records, score_semantics="score",
                                   scores_a=dict(zip("0123", a)), scores_b=dict(zip("0123", b)),
                                   permutations=10, bootstrap=5)
    a = np.array([0.03, 1.04, 3.15, 18.2])
    result = evaluate(a, a + 0.1)
    assert result["sensitivity"]["is_constant"]
    assert result["agreement_primary"]["permutation_p"] is None
    assert result["agreement_primary"]["bootstrap"]["usable_draws"] == 0
    tiny = evaluate(np.zeros(4), np.arange(4)*1e-20)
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
