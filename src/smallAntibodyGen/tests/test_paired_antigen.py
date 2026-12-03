"""
Tests for the paired cross-antigen evaluator.

The behaviours pinned here are the ones the memo review corrected, so a regression would
quietly reinstate a decision rule the owner rejected. Each test names the rule it protects.
"""

from __future__ import annotations

import math

import pytest

from smallAntibodyGen.evaluation.paired_antigen import (
    PairedMeasurement,
    compare_arms,
    evaluate_arm,
    measurements_from_manifest,
    sensitivity_screen,
)


def _cohort(n: int = 24) -> list[PairedMeasurement]:
    """A synthetic cohort with a target-wide shift plus a variant-dependent component."""
    out = []
    for i in range(n):
        variant_effect = (i - n / 2) / n
        delta = 0.5 + variant_effect  # 0.5 is the target-wide offset
        # The recorded differential is the float64 difference of the recorded operands, exactly as
        # the cohort manifest computes it (``affinity[mouse] - affinity[human]``). It used to be
        # written down separately from ``1.0 + delta``, which is one binary64 step away from
        # ``(1.0 + delta) - 1.0`` for some rows -- a record that disagrees with its own operands,
        # which the evaluator now refuses (no tolerance: the check is exact).
        measured_b = 1.0 + delta
        out.append(
            PairedMeasurement(
                variant=f"v{i}",
                measured_a=1.0,
                measured_b=measured_b,
                delta=measured_b - 1.0,
                paired_standard_error=0.1,
                exploratory=abs(variant_effect) > 0.25,
            )
        )
    return out


def _arm(measurements, fn, **kw):
    return evaluate_arm(
        arm=kw.pop("arm", "test"),
        measurements=measurements,
        scores_a={m.variant: 0.0 for m in measurements},
        scores_b={m.variant: fn(m) for m in measurements},
        score_semantics="synthetic",
        permutations=200,
        bootstrap=200,
        **kw,
    )


def _evaluate(predicted, measured, *, bootstrap=200):
    """A tiny cohort given as (predicted differential, measured differential) vectors."""
    measurements = [PairedMeasurement(variant=f"v{i}", measured_a=0.0, measured_b=float(m),
                                      delta=float(m)) for i, m in enumerate(measured)]
    return evaluate_arm(
        arm="tiny", measurements=measurements, scores_a={f"v{i}": 0.0 for i in range(len(measured))},
        scores_b={f"v{i}": float(p) for i, p in enumerate(predicted)}, score_semantics="synthetic",
        permutations=50, bootstrap=bootstrap, seed=7,
    )["agreement_primary"]


def test_undefined_bootstrap_draws_are_disclosed_and_survivors_are_only_conditional():
    """Three tied variants: the observed rho is -0.5, but many resamples are constant, so rho is
    undefined for them. The surviving draws must not be passed off as the 95% interval."""
    result = _evaluate([0, 0, 1], [0, 1, 0])
    assert result["spearman_rho"] == pytest.approx(-0.5)
    boot = result["bootstrap"]
    assert boot["requested_draws"] == 200
    assert boot["usable_draws"] + boot["undefined_draws"] == 200 and boot["undefined_draws"] > 0
    assert boot["defined_fraction"] == pytest.approx(boot["usable_draws"] / 200)
    assert boot["status"] == "undefined_draws" and "conditional" in boot["reason"]
    assert result["bootstrap_ci_95"] is None
    low, high = boot["conditional_interval"]
    assert -1.0 <= low <= high <= -0.5 + 1e-9


@pytest.mark.parametrize("predicted, measured, reason", [
    ([0, 0, 0], [0, 1, 2], "predicted differential is constant"),
    ([0, 1, 2], [1, 1, 1], "measured differential is constant"),
    ([0, 1], [0, 1], "fewer than 3 variants"),
])
def test_an_undefined_observed_correlation_says_why_and_makes_no_bootstrap_draws(
    predicted, measured, reason
):
    result = _evaluate(predicted, measured)
    boot = result["bootstrap"]
    assert result["spearman_rho"] is None and result["bootstrap_ci_95"] is None
    assert reason in result["undefined_reason"] and reason in boot["reason"]
    assert boot["status"] == "observed_undefined"
    assert (boot["usable_draws"], boot["undefined_draws"], boot["conditional_interval"]) == (0, 0, None)


def test_zero_requested_bootstrap_draws_is_reported_not_a_crash():
    result = _evaluate([0, 1, 2, 3], [0, 1, 2, 3], bootstrap=0)
    boot = result["bootstrap"]
    assert result["spearman_rho"] == pytest.approx(1.0) and result["bootstrap_ci_95"] is None
    assert boot["status"] == "no_defined_draws" and boot["requested_draws"] == 0
    assert boot["defined_fraction"] is None and "no bootstrap draws" in boot["reason"]


def test_constant_differential_yields_undefined_not_zero():
    """A0-style flat arm: rank correlation is undefined, and must never be emitted as 0.0."""
    result = _arm(_cohort(), lambda m: 0.0, arm="A0")

    assert result["sensitivity"]["is_constant"] is True
    assert result["agreement_primary"]["spearman_rho"] is None
    assert result["agreement_primary"]["permutation_p"] is None
    assert result["agreement_primary"]["concordance"] is None
    assert result["agreement_primary"]["undefined_reason"]


def test_flat_arm_is_retained_in_comparison_not_dropped():
    """Flat arms are baselines. Ranking must keep them visible with their reason."""
    flat = _arm(_cohort(), lambda m: 0.0, arm="A0")
    real = _arm(_cohort(), lambda m: m.delta, arm="A1")

    table = compare_arms([flat, real])

    assert [row["arm"] for row in table["ranked"]] == ["A1"]
    assert [row["arm"] for row in table["undefined"]] == ["A0"]
    assert table["undefined"][0]["undefined_reason"]
    # The flat arm must not have been coerced into the ranking as a zero.
    assert all(row["spearman_rho"] is not None for row in table["ranked"])


def test_perfect_agreement_recovers_rho_one():
    result = _arm(_cohort(), lambda m: m.delta, arm="oracle")

    assert result["agreement_primary"]["spearman_rho"] == pytest.approx(1.0)
    assert result["agreement_primary"]["sd_ratio"] == pytest.approx(1.0)
    low, high = result["agreement_primary"]["bootstrap_ci_95"]
    assert low > 0.9 and high <= 1.0
    # Every draw defined: the usual interval, with the accounting beside it and nothing conditional.
    boot = result["agreement_primary"]["bootstrap"]
    assert (boot["status"], boot["requested_draws"], boot["usable_draws"], boot["undefined_draws"]) == (
        "ok", 200, 200, 0)
    assert boot["conditional_interval"] is None and boot["reason"] is None


def test_target_wide_offset_alone_gives_no_agreement():
    """A model reproducing only the shift knows nothing about any variant."""
    result = _arm(_cohort(), lambda m: 0.5, arm="offset-only")

    assert result["sensitivity"]["is_constant"] is True
    assert result["agreement_primary"]["spearman_rho"] is None


def test_score_direction_reorients_rather_than_inverting():
    """A higher-is-tighter scorer must not come out anti-correlated."""
    measurements = _cohort()
    lower = _arm(measurements, lambda m: m.delta, arm="lower")
    higher = evaluate_arm(
        arm="higher",
        measurements=measurements,
        scores_a={m.variant: 0.0 for m in measurements},
        scores_b={m.variant: -m.delta for m in measurements},
        score_semantics="synthetic",
        score_direction="higher_is_tighter",
        permutations=200,
        bootstrap=200,
    )

    assert higher["agreement_primary"]["spearman_rho"] == pytest.approx(
        lower["agreement_primary"]["spearman_rho"]
    )


def test_sd_ratio_detects_narrowed_predictions_that_correlation_misses():
    """The range statistic exists because correlation survives a collapsed dynamic range."""
    result = _arm(_cohort(), lambda m: m.delta * 0.1, arm="narrow")

    assert result["agreement_primary"]["spearman_rho"] == pytest.approx(1.0)
    assert result["agreement_primary"]["sd_ratio"] == pytest.approx(0.1)


def test_missing_scores_are_refused_not_silently_reduced():
    measurements = _cohort()
    with pytest.raises(ValueError, match="missing scores"):
        evaluate_arm(
            arm="partial",
            measurements=measurements,
            scores_a={m.variant: 0.0 for m in measurements},
            scores_b={m.variant: 1.0 for m in measurements[:-1]},
            score_semantics="synthetic",
        )


def test_sensitivity_screen_is_undefined_without_decoys():
    result = _arm(_cohort(), lambda m: m.delta)
    assert sensitivity_screen(result, [])["passes"] is None


def test_sensitivity_screen_compares_against_decoy_spread():
    result = _arm(_cohort(), lambda m: m.delta)
    observed = result["sensitivity"]["sd_predicted_delta"]

    assert sensitivity_screen(result, [observed * 0.1] * 20)["passes"] is True
    assert sensitivity_screen(result, [observed * 10] * 20)["passes"] is False


def test_exploratory_subset_is_reported_separately_from_primary():
    measurements = _cohort()
    result = _arm(measurements, lambda m: m.delta)

    assert result["agreement_primary"]["n"] == len(measurements)
    assert 0 < result["agreement_exploratory"]["n"] < len(measurements)
    assert "claim_limit" in result["agreement_exploratory"]


def test_within_condition_is_reported_but_never_gates():
    result = _arm(_cohort(), lambda m: m.delta)
    within = result["within_condition"]

    # Condition A scores are constant here, so its ranking is undefined -- and that must not
    # suppress or invalidate the differential result, which is the D1 correction.
    assert within["condition_a"] is None
    assert result["agreement_primary"]["spearman_rho"] is not None


def test_manifest_schema_is_checked():
    with pytest.raises(ValueError, match="unexpected manifest schema"):
        measurements_from_manifest({"schema": "something-else/1", "variants": []})


def test_manifest_round_trip_from_real_cohort_shape():
    payload = {
        "schema": "ym0693-paired-cohort/1",
        "variants": [
            {
                "variant": "candidate_1",
                "affinity_human": 0.5,
                "affinity_mouse": 1.0,
                "delta_mouse_minus_human": 0.5,
                "paired_standard_error": 0.1,
                "exploratory_subset": True,
            }
        ],
    }
    (measurement,) = measurements_from_manifest(payload)

    assert measurement.variant == "candidate_1"
    assert math.isclose(measurement.delta, 0.5)
    assert measurement.exploratory is True


# ---------------------------------------------------------------------------------------------
# FIX-01: a resolvable differential versus a constant offset, judged at the scoring precision.
# ---------------------------------------------------------------------------------------------

import numpy as np
import torch

from smallAntibodyGen.evaluation.paired_antigen import manifest_conventions, precision_sensitivity

_FP32_STEP = float(np.spacing(np.float32(1.0)))  # 2**-23


def _cohort_from(a, b, measured, *, exploratory=(), measured_a=None, measured_b=None):
    """Variants ``v0..`` with the given scores (A, B) and measured differential."""
    n = len(measured)
    measurements = [
        PairedMeasurement(variant=f"v{i}",
                          measured_a=float(0.0 if measured_a is None else measured_a[i]),
                          measured_b=float(measured[i] if measured_b is None else measured_b[i]),
                          delta=float(measured[i]), exploratory=i in set(exploratory))
        for i in range(n)
    ]
    scores_a = {f"v{i}": float(a[i]) for i in range(n)}
    scores_b = {f"v{i}": float(b[i]) for i in range(n)}
    return measurements, scores_a, scores_b


def _run(a, b, measured, *, exploratory=(), **kw):
    measurements, scores_a, scores_b = _cohort_from(a, b, measured, exploratory=exploratory)
    return evaluate_arm(arm="t", measurements=measurements, scores_a=scores_a, scores_b=scores_b,
                        score_semantics="synthetic", permutations=100, bootstrap=100, seed=3, **kw)


def _float32_plus_offset():
    a = np.linspace(-34, -10, 20).astype(np.float32)
    return a, a + np.float32(0.3)  # float32 + float32 stays float32: the sum is rounded to fp32


@pytest.mark.parametrize("measured_seed", range(6))
@pytest.mark.parametrize("offset_model", ["exact_a_plus_offset", "separately_rounded"])
def test_float32_constant_offset_is_unresolved_and_gives_no_variant_evidence(measured_seed, offset_model):
    a, b = _float32_plus_offset()
    measured = np.random.default_rng(measured_seed).normal(size=20)
    result = _run(a, b, measured, score_precision="fp32", offset_model=offset_model)
    primary = result["agreement_primary"]
    # The baseline reports a finite rho and p from the float32 rounding of the sum (a spread of
    # about 1e-6 on scores near 30); a documented fp32 precision identifies that spread as rounding.
    assert result["sensitivity"]["resolution"] == "unresolved_at_precision"
    assert result["sensitivity"]["variation_unresolved"] is True
    assert result["sensitivity"]["sd_predicted_delta"] > 0  # the observed spread is retained
    assert primary["spearman_rho"] is None and primary["permutation_p"] is None
    assert primary["bootstrap_ci_95"] is None and primary["concordance"] is None
    assert primary["bootstrap"]["status"] == "observed_undefined"
    assert (primary["bootstrap"]["usable_draws"], primary["bootstrap"]["undefined_draws"]) == (0, 0)
    assert primary["sd_ratio"] is None
    assert "unresolved at fp32" in primary["undefined_reason"]
    assert primary["inference_status"] == "undefined"
    offsets = primary["resolution"]["predicted"]["common_offset"]
    assert offsets["low"] <= float(np.float32(0.3)) <= offsets["high"]
    # The observations are the inputs, unchanged.
    assert result["observations"]["scores_a"] == [float(x) for x in a]
    assert result["observations"]["scores_b"] == [float(x) for x in b]
    assert result["observations"]["variants"] == [f"v{i}" for i in range(20)]


def test_the_same_float32_data_with_undocumented_precision_is_descriptive_and_labelled():
    a, b = _float32_plus_offset()
    measured = np.random.default_rng(0).normal(size=20)
    result = _run(a, b, measured)
    primary = result["agreement_primary"]
    assert result["sensitivity"]["resolution"] == "precision_unknown"
    assert primary["spearman_rho"] is not None  # descriptive values are preserved...
    assert primary["inference_status"] == "descriptive_precision_unknown"  # ...but never confirmatory
    # The labelled sensitivity analysis shows what the unknown would change.
    assumed = primary["resolution"]["predicted"]["if_precision_were"]
    assert assumed["fp32"] == "unresolved_at_precision" and assumed["fp64"] == "resolved"
    assert assumed["fp16"] == "not_representable"  # fp32 values cannot have been rounded to fp16
    table = precision_sensitivity(arm="t", measurements=_cohort_from(a, b, measured)[0],
                                  scores_a=_cohort_from(a, b, measured)[1],
                                  scores_b=_cohort_from(a, b, measured)[2], score_semantics="s",
                                  permutations=20, bootstrap=20)
    assert table["assumed"]["fp32"]["status"] == "unresolved_at_precision"
    assert table["assumed"]["fp32"]["spearman_rho"] is None
    assert table["assumed"]["fp64"]["status"] == "resolved"
    assert table["assumed"]["fp16"]["status"] == "not_representable"
    assert "not a result" in table["label"]
    with pytest.raises(ValueError, match="left undeclared"):
        precision_sensitivity(score_precision="fp32")


def test_a_bf16_offset_is_unresolved_at_bf16_but_resolved_if_the_scores_were_really_fp32():
    values = torch.linspace(-34, -10, 20, dtype=torch.float64).to(torch.bfloat16)
    shifted = values + torch.tensor(0.3, dtype=torch.bfloat16)  # the sum is rounded to bf16
    a, b = values.double().numpy(), shifted.double().numpy()
    assert len(np.unique(b - a)) > 1  # a visible spread, far larger than fp32 rounding
    measured = np.random.default_rng(1).normal(size=20)
    at_bf16 = _run(a, b, measured, score_precision="bf16")
    assert at_bf16["sensitivity"]["resolution"] == "unresolved_at_precision"
    assert at_bf16["agreement_primary"]["spearman_rho"] is None
    # The conclusion depends on the documented precision, which is why it has to be documented.
    at_fp32 = _run(a, b, measured, score_precision="fp32")
    assert at_fp32["sensitivity"]["resolution"] == "resolved"
    assert at_fp32["agreement_primary"]["spearman_rho"] is not None


def test_a_genuinely_resolvable_fp64_shift_is_reported_with_full_statistics():
    rng = np.random.default_rng(5)
    a = rng.normal(size=30)
    measured = rng.normal(size=30)
    b = a + 0.3 + 1e-3 * measured  # a real, variant-dependent shift far above fp64 rounding
    result = _run(a, b, measured, score_precision="fp64")
    primary = result["agreement_primary"]
    assert result["sensitivity"]["resolution"] == "resolved"
    assert primary["spearman_rho"] == pytest.approx(1.0)
    assert primary["permutation_p"] is not None and primary["bootstrap_ci_95"] is not None
    assert primary["inference_status"] == "undefined" or primary["inference_status"] == "descriptive_precision_unknown"
    documented = _run(a, b, measured, score_precision="fp64", assay_precision="fp64")
    assert documented["agreement_primary"]["inference_status"] == "documented_precision"


def test_a_tiny_shift_near_zero_is_resolvable_and_agrees_across_statistics():
    a = np.zeros(6)
    b = np.arange(6) * 1e-20
    measured = np.arange(6, dtype=float)
    result = _run(a, b, measured, score_precision="fp64")
    primary = result["agreement_primary"]
    assert result["sensitivity"]["resolution"] == "resolved"
    assert primary["spearman_rho"] == pytest.approx(1.0)
    # With a documented precision the historical 1e-8 absolute tie band is not applied, so the
    # pairwise concordance agrees with the rank correlation instead of calling everything a tie.
    assert primary["concordance"]["score_tie_tolerance"] == 0.0
    assert primary["concordance"]["concordance"] == pytest.approx(1.0)
    legacy = _run(a, b, measured)  # precision undocumented: the historical band, labelled
    assert legacy["agreement_primary"]["concordance"]["score_tie_tolerance"] == 1e-8
    assert legacy["agreement_primary"]["concordance"]["concordance"] == pytest.approx(0.5)


def test_fp32_ladder_above_one_keeps_its_resolved_variation():
    """Five identical A values of 1.0 and B stepping 0..4 fp32 spacings above 1.0.

    A blanket 2*epsilon*magnitude rule would collapse these despite five different B values;
    the exact rounding intervals of adjacent floats do not overlap, so the variation survives.
    """
    a = np.ones(5)
    b = 1.0 + np.arange(5) * _FP32_STEP
    assert len(set(b.tolist())) == 5 and all(float(np.float32(x)) == x for x in b)
    measured = np.arange(5, dtype=float)
    for model in ("exact_a_plus_offset", "separately_rounded"):
        result = _run(a, b, measured, score_precision="fp32", offset_model=model)
        assert result["sensitivity"]["resolution"] == "resolved", model
        assert result["agreement_primary"]["spearman_rho"] == pytest.approx(1.0)
    # Adjacent floats must not collapse onto one offset either: two values one step apart.
    two = _run(np.ones(3), np.array([1.0, 1.0 + _FP32_STEP, 1.0 + 2 * _FP32_STEP]), np.arange(3.0),
               score_precision="fp32", offset_model="exact_a_plus_offset")
    assert two["sensitivity"]["resolution"] == "resolved"


def test_a_locally_flat_exploratory_subset_is_judged_on_its_own_operands():
    rng = np.random.default_rng(8)
    n = 24
    measured = np.linspace(-1, 1, n)
    a = np.zeros(n)
    b = measured.copy()
    exploratory = list(range(0, 6))
    b[exploratory] = 0.25  # locally flat: the subset's predicted differential is one value
    result = _run(a, b, measured, exploratory=exploratory)
    primary, ex = result["agreement_primary"], result["agreement_exploratory"]
    assert primary["spearman_rho"] is not None  # the globally varying cohort is fine
    assert ex["n"] == 6 and ex["spearman_rho"] is None and ex["sd_ratio"] == 0.0
    assert "predicted differential is constant" in ex["undefined_reason"]
    assert "Selected on the outcome variable" in ex["claim_limit"]


def test_an_exploratory_subset_within_rounding_is_unresolved_while_the_full_cohort_is_resolved():
    rng = np.random.default_rng(2)
    a = np.linspace(-34, -10, 20).astype(np.float32)
    # The subset must straddle float32 binades (|a| in 32-64, 16-32 and 8-16). Within one binade
    # a and a + 0.3 share a grid, b - a is then EXACTLY constant, and that is a raw constant,
    # which is a different (and correctly different) status from "unresolved at precision".
    exploratory = [0, 4, 8, 12, 16, 19]
    shift = np.where(np.isin(np.arange(20), exploratory), 0.3,
                     0.3 + rng.uniform(0.5, 3.0, 20)).astype(np.float32)
    b = a + shift  # the six exploratory rows share one offset; the rest do not
    measured = rng.normal(size=20)
    result = _run(a, b, measured, exploratory=exploratory, score_precision="fp32")
    assert result["sensitivity"]["resolution"] == "resolved"
    assert result["agreement_primary"]["spearman_rho"] is not None
    ex = result["agreement_exploratory"]
    assert ex["n"] == 6 and ex["spearman_rho"] is None
    assert ex["resolution"]["predicted"]["observed_spread"] > 0  # not a raw constant
    assert ex["resolution"]["predicted"]["status"] == "unresolved_at_precision"
    assert "unresolved at fp32" in ex["undefined_reason"] and ex["sd_ratio"] is None
    assert "Selected on the outcome variable" in ex["claim_limit"]


def test_unresolved_measured_denominator_gives_no_spread_ratio_and_zero_spread_gives_zero():
    rng = np.random.default_rng(4)
    a = rng.normal(size=12).astype(np.float32)
    b_varying = a + rng.normal(size=12).astype(np.float32)
    measured_a = np.linspace(-34, -10, 12).astype(np.float32)
    measured_b = measured_a + np.float32(0.3)
    measurements = [PairedMeasurement(f"v{i}", float(measured_a[i]), float(measured_b[i]),
                                      float(measured_b[i] - measured_a[i])) for i in range(12)]
    sa = {f"v{i}": float(a[i]) for i in range(12)}
    sb = {f"v{i}": float(b_varying[i]) for i in range(12)}
    result = evaluate_arm(arm="t", measurements=measurements, scores_a=sa, scores_b=sb,
                          score_semantics="s", permutations=20, bootstrap=20,
                          score_precision="fp32", assay_precision="fp32")
    primary = result["agreement_primary"]
    assert primary["resolution"]["measured"]["status"] == "unresolved_at_precision"
    assert primary["sd_ratio"] is None and primary["spearman_rho"] is None
    assert "measured differential is unresolved at fp32" in primary["undefined_reason"]
    # A truly constant prediction against a resolved positive measured spread is a ratio of zero.
    flat = evaluate_arm(arm="t", measurements=_cohort(), scores_a={m.variant: 0.0 for m in _cohort()},
                        scores_b={m.variant: 0.0 for m in _cohort()}, score_semantics="s",
                        permutations=20, bootstrap=20)
    assert flat["agreement_primary"]["sd_ratio"] == 0.0 and flat["sensitivity"]["is_constant"]


def test_declared_directions_agree_on_a_varying_control_and_a_flat_control_infers_nothing():
    measured = np.linspace(-2, 2, 16) ** 3
    a = np.random.default_rng(6).normal(size=16)
    b = a + 0.1 * measured  # nonconstant positive control
    lower = _run(a, b, measured, score_direction="lower_is_tighter", score_precision="fp64")
    higher = _run(-a, -b, measured, score_direction="higher_is_tighter", score_precision="fp64")
    assert lower["agreement_primary"] == higher["agreement_primary"]
    assert lower["agreement_primary"]["spearman_rho"] == pytest.approx(1.0)
    # The mis-declared direction is detectably wrong on the varying control (rho flips sign)...
    wrong = _run(a, b, measured, score_direction="higher_is_tighter", score_precision="fp64")
    assert wrong["agreement_primary"]["spearman_rho"] == pytest.approx(-1.0)
    # ...while a flat control is undefined under BOTH declarations: it cannot establish direction.
    for direction in ("lower_is_tighter", "higher_is_tighter"):
        flat = _run(a, a + 0.5, measured, score_direction=direction)
        assert flat["agreement_primary"]["spearman_rho"] is None


def test_assay_direction_and_antigen_order_convert_the_whole_varying_differential():
    n = 14
    measured = np.linspace(-1, 3, n) ** 2 - 1
    scores_a = np.zeros(n)
    scores_b = measured * 0.5
    reference = _run(scores_a, scores_b, measured)["agreement_primary"]
    # The same measurements recorded the other way round: delta = first minus second.
    flipped = [PairedMeasurement(f"v{i}", measured_a=float(measured[i]), measured_b=0.0,
                                 delta=float(-measured[i])) for i in range(n)]
    sa = {f"v{i}": 0.0 for i in range(n)}
    sb = {f"v{i}": float(scores_b[i]) for i in range(n)}
    kw = dict(arm="t", measurements=flipped, scores_a=sa, scores_b=sb, score_semantics="s",
              permutations=100, bootstrap=100, seed=3)
    converted = evaluate_arm(**kw, score_antigen_order=("human", "mouse"), assay_antigen_order=("mouse", "human"))
    assert converted["agreement_primary"]["spearman_rho"] == pytest.approx(reference["spearman_rho"])
    assert converted["provenance"]["antigen_order"].startswith("assay order reversed")
    # Without the declaration the same vector reads as the opposite ranking: nothing is guessed.
    undeclared = evaluate_arm(**kw)
    assert undeclared["agreement_primary"]["spearman_rho"] == pytest.approx(-reference["spearman_rho"])
    with pytest.raises(ValueError, match="for both scores and assay values"):
        evaluate_arm(**kw, assay_antigen_order=("mouse", "human"))
    with pytest.raises(ValueError, match="not the same pair"):
        evaluate_arm(**kw, score_antigen_order=("human", "mouse"), assay_antigen_order=("rat", "human"))
    # Assay direction: values recorded as higher-is-tighter are negated across the whole cohort.
    inverted = [PairedMeasurement(m.variant, -m.measured_a, -m.measured_b, -m.delta)
                for m in _cohort_from(scores_a, scores_b, measured)[0]]
    flipped_direction = evaluate_arm(arm="t", measurements=inverted, scores_a=sa, scores_b=sb,
                                     score_semantics="s", permutations=100, bootstrap=100, seed=3,
                                     assay_direction="higher_is_tighter")
    assert flipped_direction["agreement_primary"]["spearman_rho"] == pytest.approx(reference["spearman_rho"])
    with pytest.raises(ValueError, match="assay_direction"):
        evaluate_arm(**kw, assay_direction="sideways")


def test_declaring_a_precision_the_values_cannot_have_is_refused():
    a = np.array([0.1, 0.2, 0.3, 0.4])  # float64 literals, not float32-representable
    with pytest.raises(ValueError, match="scores were declared as fp32.*not representable"):
        _run(a, a + 1.0, np.arange(4.0), score_precision="fp32")
    with pytest.raises(ValueError, match="score_precision"):
        _run(a, a + 1.0, np.arange(4.0), score_precision="fp8")
    with pytest.raises(ValueError, match="offset_model"):
        _run(a, a + 1.0, np.arange(4.0), offset_model="vibes")


def test_sensitivity_screen_refuses_a_spread_that_is_only_rounding():
    a, b = _float32_plus_offset()
    arm = _run(a, b, np.random.default_rng(0).normal(size=20), score_precision="fp32")
    screen = sensitivity_screen(arm, [0.0] * 10)
    assert screen["passes"] is None and "rounding" in screen["undefined_reason"]
    assert compare_arms([arm])["undefined"][0]["resolution"] == "unresolved_at_precision"


def test_manifest_conventions_state_order_units_and_leave_precision_unknown():
    payload = {"schema": "ym0693-paired-cohort/1", "variants": [],
               "measurement": {"units": "log10 Kd (nM)", "direction": "lower is tighter"}}
    assert manifest_conventions(payload) == {
        "assay_antigen_order": ("human", "mouse"), "assay_units": "log10 Kd (nM)",
        "assay_precision": None, "assay_direction": "lower_is_tighter"}
    with pytest.raises(ValueError, match="unrecognised measurement direction"):
        manifest_conventions({**payload, "measurement": {"direction": "tighter-ish"}})
    with pytest.raises(ValueError, match="unexpected manifest schema"):
        manifest_conventions({"schema": "other/1"})


# ---------------------------------------------------------------------------
# FIX-01 (remaining): a recorded difference that conflicts with its operands supports no inference,
# and compared arms must share one cohort.
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402


def _operands(n=12, seed=3):
    rng = np.random.default_rng(seed)
    human = rng.uniform(1.0, 9.0, n)
    mouse = human + rng.normal(0.0, 1.5, n)
    return [f"v{i}" for i in range(n)], human, mouse


def _manifest_cohort(delta_of, *, exploratory=(), n=12):
    names, human, mouse = _operands(n)
    return [PairedMeasurement(variant=v, measured_a=float(h), measured_b=float(m),
                              delta=float(delta_of(i, h, m)), exploratory=i in exploratory)
            for i, (v, h, m) in enumerate(zip(names, human, mouse))]


def _score_arm(cohort, arm="a", *, sign=1.0, **kw):
    """Scores that follow the true differential (so a VALID cohort has rho = +1)."""
    return evaluate_arm(
        arm=arm, measurements=cohort, scores_a={m.variant: m.measured_a for m in cohort},
        scores_b={m.variant: m.measured_a + sign * (m.measured_b - m.measured_a) for m in cohort},
        score_semantics="synthetic", permutations=99, bootstrap=20, **kw)


@pytest.mark.parametrize("precision", [None, "fp64"])
@pytest.mark.parametrize("corruption", [
    "sign_reversed", "flat", "one_row", "scaled", "shifted"])
def test_a_recorded_difference_that_conflicts_with_its_operands_supports_no_inference(precision, corruption):
    delta_of = {
        "sign_reversed": lambda i, h, m: h - m,
        "flat": lambda i, h, m: 0.5,                            # varying operands, flat record
        "one_row": lambda i, h, m: (m - h) + (4.0 if i == 7 else 0.0),
        "scaled": lambda i, h, m: 2.0 * (m - h),
        "shifted": lambda i, h, m: (m - h) + 0.25,
    }[corruption]
    result = _score_arm(_manifest_cohort(delta_of), assay_precision=precision)
    primary = result["agreement_primary"]
    assert primary["resolution"]["measured"]["status"] == "operands_inconsistent"
    assert primary["spearman_rho"] is None and primary["permutation_p"] is None
    assert primary["bootstrap_ci_95"] is None and primary["bootstrap"]["status"] == "observed_undefined"
    assert primary["sd_ratio"] is None and primary["concordance"] is None
    assert primary["inference_status"] == "undefined"
    assert "conflicts with its own operands" in primary["undefined_reason"]
    assert primary["resolution"]["measured"]["conflicting"] >= 1
    # The conflicting variants are named so the corrupt record can be found.
    if corruption == "one_row":
        assert primary["resolution"]["measured"]["conflicting_variants"] == ["v7"]
        assert primary["resolution"]["measured"]["conflicting"] == 1
    # The within-condition correlations read the same recorded operands, so they stop as well.
    within = result["within_condition"]
    assert within["condition_a"] is None and within["condition_b"] is None
    assert "conflict" in within["undefined_reason"]
    # Nothing is replaced or dropped: the recorded values are still there to inspect.
    observations = result["observations"]
    assert len(observations["variants"]) == 12
    assert observations["measured_delta_as_recorded"] == [m.delta for m in
                                                          _manifest_cohort(delta_of)]


@pytest.mark.parametrize("precision", [None, "fp64"])
def test_a_valid_small_signal_still_produces_a_correlation_and_a_p_value(precision):
    """The control: a consistent cohort with a small but real differential is untouched."""
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    result = _score_arm(cohort, assay_precision=precision)
    primary = result["agreement_primary"]
    assert primary["resolution"]["measured"]["status"] in ("precision_unknown", "resolved")
    assert primary["spearman_rho"] == pytest.approx(1.0)
    assert primary["permutation_p"] is not None and primary["bootstrap_ci_95"] is not None
    assert primary["undefined_reason"] is None
    assert result["within_condition"]["condition_a"] is not None
    # A tiny, genuinely resolvable shift: operands differ by a few float64 steps, delta is their
    # exact difference, and it is information at fp64.
    base = 1.0
    tiny = [PairedMeasurement(variant=f"t{i}", measured_a=base, measured_b=base + (i + 1) * 2.0 ** -40,
                              delta=(base + (i + 1) * 2.0 ** -40) - base) for i in range(8)]
    small = evaluate_arm(arm="t", measurements=tiny, scores_a={m.variant: 0.0 for m in tiny},
                         scores_b={m.variant: float(i) for i, m in enumerate(tiny)},
                         score_semantics="synthetic", assay_precision=precision,
                         permutations=99, bootstrap=20)["agreement_primary"]
    assert small["spearman_rho"] == pytest.approx(1.0) and small["permutation_p"] is not None


def test_only_the_cohort_that_conflicts_loses_its_inference():
    """The exploratory subset is its own cohort: a conflict outside it does not stop it, and a
    conflict inside it does not stop the primary when the primary rows are consistent."""
    names, human, mouse = _operands()
    exploratory = {0, 1, 2, 3, 4}

    def build(corrupt):
        return [PairedMeasurement(
            variant=v, measured_a=float(h), measured_b=float(m),
            delta=float(m - h) + (3.0 if i in corrupt else 0.0), exploratory=i in exploratory)
            for i, (v, h, m) in enumerate(zip(names, human, mouse))]

    outside = _score_arm(build({9}))
    assert outside["agreement_primary"]["spearman_rho"] is None
    assert outside["agreement_exploratory"]["spearman_rho"] is not None      # rows 0-4 are clean
    inside = _score_arm(build({2}))
    assert inside["agreement_primary"]["spearman_rho"] is None               # row 2 is in the cohort
    assert inside["agreement_exploratory"]["spearman_rho"] is None
    assert "conflicts with its own operands" in inside["agreement_exploratory"]["undefined_reason"]


def test_a_conflicted_arm_is_listed_as_undefined_with_its_reason_not_ranked():
    bad = _score_arm(_manifest_cohort(lambda i, h, m: h - m), arm="bad")
    table = compare_arms([bad])
    assert table["ranked"] == []
    [row] = table["undefined"]
    assert row["arm"] == "bad" and row["spearman_rho"] is None and row["permutation_p"] is None
    assert "conflicts with its own operands" in row["undefined_reason"]


# -- compared arms must share one cohort ---------------------------------------------------------

def test_arms_over_the_same_candidates_and_outcomes_compare():
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    table = compare_arms([_score_arm(cohort, arm="up", sign=1.0), _score_arm(cohort, arm="down", sign=-1.0)])
    assert [row["arm"] for row in table["ranked"]] == ["up", "down"]


def test_arms_scored_on_different_candidates_are_refused():
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    relabelled = [PairedMeasurement(variant=f"w{i}", measured_a=m.measured_a, measured_b=m.measured_b,
                                    delta=m.delta) for i, m in enumerate(cohort)]
    with pytest.raises(ValueError, match="scored on different candidates"):
        compare_arms([_score_arm(cohort, arm="a"), _score_arm(relabelled, arm="b")])
    # A shared subset is still a different cohort: nothing is intersected silently.
    with pytest.raises(ValueError, match="different candidates"):
        compare_arms([_score_arm(cohort, arm="a"), _score_arm(cohort[:-1], arm="b")])


def test_arms_carrying_different_measured_outcomes_for_the_same_candidates_are_refused():
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    altered = [PairedMeasurement(variant=m.variant, measured_a=m.measured_a,
                                 measured_b=m.measured_b + (0.5 if i == 4 else 0.0),
                                 delta=m.delta + (0.5 if i == 4 else 0.0))
               for i, m in enumerate(cohort)]
    with pytest.raises(ValueError, match="different measured outcomes for 1 candidate"):
        compare_arms([_score_arm(cohort, arm="a"), _score_arm(altered, arm="b")])


@pytest.mark.parametrize("change, message", [
    # The same recorded numbers read as higher-is-tighter are DIFFERENT measurements.
    ({"assay_direction": "higher_is_tighter"}, "different measured outcomes"),
    ({"assay_units": "nM"}, "different conventions"),
    ({"assay_precision": "fp64"}, "different conventions")])
def test_arms_reading_the_assay_under_different_conventions_are_refused(change, message):
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    with pytest.raises(ValueError, match=message):
        compare_arms([_score_arm(cohort, arm="a"), _score_arm(cohort, arm="b", **change)])


def test_an_arm_that_carries_no_observations_cannot_be_verified():
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    legacy = {key: value for key, value in _score_arm(cohort, arm="old").items() if key != "observations"}
    with pytest.raises(ValueError, match="cohort cannot be verified"):
        compare_arms([_score_arm(cohort, arm="new"), legacy])


def test_the_same_rows_in_another_order_are_the_same_cohort():
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    shuffled = [cohort[i] for i in (5, 0, 11, 3, 8, 1, 10, 2, 9, 4, 7, 6)]
    table = compare_arms([_score_arm(cohort, arm="a", sign=1.0), _score_arm(shuffled, arm="b", sign=-1.0)])
    assert {row["arm"] for row in table["ranked"]} == {"a", "b"}


def test_explicitly_equivalent_assay_conventions_are_the_same_cohort():
    """One table written in (human, mouse) order and the same measurements written the other way
    round and as higher-is-tighter: the canonical frame is identical, so the arms compare."""
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    swapped = [PairedMeasurement(variant=m.variant, measured_a=m.measured_b, measured_b=m.measured_a,
                                 delta=-m.delta) for m in cohort]
    negated = [PairedMeasurement(variant=m.variant, measured_a=-m.measured_a, measured_b=-m.measured_b,
                                 delta=-m.delta) for m in cohort]
    order = ("human", "mouse")
    reference = _score_arm(cohort, arm="ref", assay_antigen_order=order, score_antigen_order=order)
    reversed_table = _score_arm(swapped, arm="rev", assay_antigen_order=order[::-1],
                                score_antigen_order=order[::-1])
    higher = _score_arm(negated, arm="high", assay_direction="higher_is_tighter",
                        assay_antigen_order=order, score_antigen_order=order)
    assert len(compare_arms([reference, reversed_table, higher])["ranked"]) == 3


def test_a_substituted_identity_or_one_substituted_measurement_is_refused_before_ranking():
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    renamed = [PairedMeasurement(variant=("zz" if i == 3 else m.variant), measured_a=m.measured_a,
                                 measured_b=m.measured_b, delta=m.delta) for i, m in enumerate(cohort)]
    with pytest.raises(ValueError, match="different candidates"):
        compare_arms([_score_arm(cohort, arm="a"), _score_arm(renamed, arm="b")])
    nudged = [PairedMeasurement(variant=m.variant, measured_a=m.measured_a, measured_b=m.measured_b,
                                delta=m.delta) for m in cohort]
    nudged[5] = PairedMeasurement(variant=nudged[5].variant, measured_a=nudged[5].measured_a + 1e-6,
                                  measured_b=nudged[5].measured_b,
                                  delta=nudged[5].measured_b - (nudged[5].measured_a + 1e-6))
    with pytest.raises(ValueError, match="different measured outcomes for 1 candidate"):
        compare_arms([_score_arm(cohort, arm="a"), _score_arm(nudged, arm="b")])


def test_arm_names_must_be_unique():
    cohort = _manifest_cohort(lambda i, h, m: m - h)
    with pytest.raises(ValueError, match="arm names must be unique"):
        compare_arms([_score_arm(cohort, arm="same"), _score_arm(cohort, arm="same", sign=-1.0)])
    with pytest.raises(ValueError, match="arm names must be unique"):
        compare_arms([_score_arm(cohort, arm="same"), _score_arm(cohort, arm="same")])


# -- declared precision is validated for every row, before any verdict about the spread ------------

import sys  # noqa: E402


@pytest.mark.parametrize("rows", [1, 2, 5])
def test_a_declared_precision_that_does_not_describe_constant_values_is_refused(rows):
    """``0.1`` in a Python float is not an fp32 value; a constant (or one-row) cohort gets no exit."""
    cohort = [PairedMeasurement(variant=f"v{i}", measured_a=0.1, measured_b=0.1, delta=0.0)
              for i in range(rows)]
    arguments = dict(arm="c", measurements=cohort, scores_a={m.variant: 0.1 for m in cohort},
                     scores_b={m.variant: 0.1 for m in cohort}, score_semantics="s",
                     permutations=20, bootstrap=20)
    with pytest.raises(ValueError, match="scores were declared as fp32"):
        evaluate_arm(**arguments, score_precision="fp32")
    with pytest.raises(ValueError, match="assay values were declared as fp32"):
        evaluate_arm(**arguments, assay_precision="fp32")
    # An undeclared precision keeps the labelled descriptive path, and fp64 describes any float.
    assert evaluate_arm(**arguments)["agreement_primary"]["resolution"]["predicted"]["status"] == "constant"
    assert evaluate_arm(**arguments, score_precision="fp64", assay_precision="fp64")["schema"]


def test_actual_fp32_values_are_the_positive_control_for_the_declared_precision():
    values = [float(np.float32(x)) for x in (0.1, 0.25, 0.1, 0.1)]
    cohort = [PairedMeasurement(variant=f"v{i}", measured_a=v, measured_b=v, delta=0.0)
              for i, v in enumerate(values)]
    result = evaluate_arm(arm="c", measurements=cohort, scores_a={m.variant: m.measured_a for m in cohort},
                          scores_b={m.variant: m.measured_b for m in cohort}, score_semantics="s",
                          score_precision="fp32", assay_precision="fp32", permutations=20, bootstrap=20)
    assert result["agreement_primary"]["resolution"]["predicted"]["status"] == "constant"


@pytest.mark.parametrize("delta_of", [lambda i: -float(i), lambda i: 0.0],
                         ids=["negated", "all-zero-so-the-constant-exit-cannot-hide-it"])
def test_a_recorded_difference_that_contradicts_a_zero_and_i_cohort_is_inconsistent(delta_of):
    cohort = [PairedMeasurement(variant=f"v{i}", measured_a=0.0, measured_b=float(i), delta=delta_of(i))
              for i in range(1, 5)]
    for precision in (None, "fp32", "fp64"):
        result = evaluate_arm(arm="c", measurements=cohort,
                              scores_a={m.variant: 0.0 for m in cohort},
                              scores_b={m.variant: float(j) for j, m in enumerate(cohort)},
                              score_semantics="s", assay_precision=precision, permutations=20, bootstrap=20)
        primary = result["agreement_primary"]
        assert primary["resolution"]["measured"]["status"] == "operands_inconsistent"
        for statistic in ("spearman_rho", "permutation_p", "bootstrap_ci_95", "sd_ratio", "concordance"):
            assert primary[statistic] is None, statistic
        assert primary["bootstrap"]["conditional_interval"] is None
        assert primary["inference_status"] == "undefined"
        assert result["agreement_exploratory"]["spearman_rho"] is None


def test_a_recorded_difference_rounded_to_the_declared_format_is_consistent_but_one_step_off_is_not():
    # Operands of very different size: their fp32 difference needs more than 24 bits, so rounding
    # it to fp32 changes it (two fp32 numbers within a factor of two subtract exactly).
    a = np.array([0.001, 0.7, 3.3, 0.13, 9.9], dtype=np.float32)
    b = np.array([1000.3, 2000.7, 12345.1, 777.7, 31.4], dtype=np.float32)
    exact = [float(x) - float(y) for x, y in zip(b, a)]
    rounded = [float(np.float32(x)) for x in exact]              # a valid rounding to fp32
    rounds = [i for i, (r, e) in enumerate(zip(rounded, exact)) if r != e]
    assert len(rounds) >= 3, "the fixture must exercise fp32 rounding on most rows"
    victim = rounds[0]

    def evaluate(deltas, precision):
        cohort = [PairedMeasurement(variant=f"v{i}", measured_a=float(a[i]), measured_b=float(b[i]),
                                    delta=d) for i, d in enumerate(deltas)]
        return evaluate_arm(arm="c", measurements=cohort,
                            scores_a={m.variant: float(j) for j, m in enumerate(cohort)},
                            scores_b={m.variant: float(j) ** 2 for j, m in enumerate(cohort)},
                            score_semantics="s", assay_precision=precision,
                            permutations=20, bootstrap=20)["agreement_primary"]["resolution"]["measured"]

    assert evaluate(exact, None)["status"] != "operands_inconsistent"            # the widened subtraction
    assert evaluate(exact, "fp32")["status"] != "operands_inconsistent"
    assert evaluate(rounded, "fp32")["status"] != "operands_inconsistent"        # rounded to the declared format
    assert evaluate(rounded, None)["status"] == "operands_inconsistent"          # nothing declares fp32
    off = list(exact)
    off[victim] = float(np.nextafter(exact[victim], np.inf))                     # one binary64 step
    assert evaluate(off, "fp64")["status"] == "operands_inconsistent"
    off32 = list(rounded)
    off32[victim] = float(np.nextafter(np.float32(rounded[victim]), np.float32(np.inf)))  # one fp32 step
    assert evaluate(off32, "fp32")["status"] == "operands_inconsistent"


def test_real_fp32_scores_that_differ_by_one_constant_are_unresolved_with_the_spread_preserved():
    a = np.array([-1.0, -0.3, -10.1, -22.3, -34.0], dtype=np.float32)
    b = (a + np.float32(1.3)).astype(np.float32)
    cohort = [PairedMeasurement(variant=f"v{i}", measured_a=float(i), measured_b=float(i) ** 2,
                                delta=float(i) ** 2 - float(i)) for i in range(5)]
    result = evaluate_arm(arm="c", measurements=cohort,
                          scores_a={m.variant: float(a[i]) for i, m in enumerate(cohort)},
                          scores_b={m.variant: float(b[i]) for i, m in enumerate(cohort)},
                          score_semantics="s", score_precision="fp32", permutations=20, bootstrap=20)
    predicted = result["agreement_primary"]["resolution"]["predicted"]
    assert predicted["status"] == "unresolved_at_precision"
    assert predicted["observed_spread"] > 0.0 and result["sensitivity"]["sd_predicted_delta"] > 0.0
    assert result["agreement_primary"]["spearman_rho"] is None
    # The widened stored subtraction is what is reported, not a fresh fp32 subtraction.
    assert result["observations"]["predicted_delta_as_scored"] == [float(y) - float(x) for x, y in zip(a, b)]
