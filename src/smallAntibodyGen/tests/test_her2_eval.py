"""Metrics, bootstrap point estimates, generation diagnostics, diversity gates, selection.

Pure numpy; no model, no GPU, no download.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from smallAntibodyGen.experiments import her2_eval as evaluation

SCORES_A = np.array([0.8, 0.7, 0.1, 0.2])
SCORES_B = np.array([0.1, 0.2, 0.8, 0.3])
LABELS = np.array([1, 0, 1, 0])
KEYS = np.array(["a", "b", "c", "d"])


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def test_a_constant_scorer_gets_the_prevalence_not_one_half():
    """At 50% prevalence the AP null and the AUROC null are both 0.5, so that
    fixture could not tell the two constants apart. Use 25% prevalence, where the
    right answer (0.25) and the wrong one (0.5) are different numbers."""
    labels = np.array([1, 0, 0, 0])
    constant = np.full(4, 0.5)
    assert evaluation.average_precision(constant, labels) == pytest.approx(0.25)
    assert evaluation.auroc(constant, labels) == pytest.approx(0.5)
    document = evaluation.rank_metrics(constant, labels, KEYS, k_values=(2,))
    assert document["constant_scorer"] is True
    assert document["prevalence"] == pytest.approx(0.25)
    assert document["average_precision"] == pytest.approx(0.25)


def test_auroc_is_undefined_with_a_single_class():
    assert evaluation.auroc(SCORES_A, np.ones(4)) is None
    document = evaluation.rank_metrics(SCORES_A, np.ones(4), KEYS, k_values=(2,))
    assert document["auroc"] is None
    assert document["auroc_note"] == evaluation.AUROC_UNDEFINED
    assert document["average_precision"] == pytest.approx(1.0)


def test_precision_at_k_breaks_ties_deterministically():
    # The first slot is earned by score; a/b/c tie for the remaining slot.
    # Only a is positive in that tie, so input order or reverse ordering changes
    # the answer. Permute whole rows to preserve each sequence's label.
    scores = np.array([1.0, 1.0, 1.0, 2.0])
    labels = np.array([1, 0, 0, 1])
    for order in itertools.permutations(range(4)):
        rows = list(order)
        assert evaluation.precision_at_k(scores[rows], labels[rows], KEYS[rows], 2) == 1.
        assert evaluation.precision_at_k(scores[rows], labels[rows], KEYS[rows], 3) == pytest.approx(2 / 3)
    assert evaluation.precision_at_k(scores, labels, KEYS, 99) is None


def test_rank_metrics_use_threshold_groups_and_half_credit_for_partial_ties():
    # Descending blocks have (positive, total) counts (1, 2), (1, 1), (0, 2).
    # AP = (1/2 recall gained)*(1/2 precision) + (1/2)*(2/3) = 7/12.
    # Across six positive/negative pairs there are four wins and one tie: 3/4 AUC.
    scores = np.array([3., 3., 2., 1., 1.])
    labels = np.array([1, 0, 1, 0, 0])
    keys = np.array(["a", "b", "c", "d", "e"])
    for order in itertools.permutations(range(5)):
        rows = list(order)
        result = evaluation.rank_metrics(scores[rows], labels[rows], keys[rows], k_values=(3,))
        assert result["average_precision"] == pytest.approx(7 / 12)
        assert result["auroc"] == pytest.approx(3 / 4)
        assert result["precision_at_k"]["3"] == pytest.approx(2 / 3)
        assert (result["n"], result["positives"], result["negatives"]) == (5, 2, 3)


def test_paired_bootstrap_cancels_identically_ranked_scorers_in_every_draw():
    # These have the same ranking, but mixed labels make each individual metric
    # vary with the sampled rows. Independent resampling invents a difference.
    scores = np.array([5., 1., 4., 2., 3.])
    result = evaluation.bootstrap_paired_differences(
        {"a": scores, "b": 7 * scores + 13}, np.array([1, 1, 0, 0, 1]),
        np.array(list("abcde")), [("a", "b")], draws=60, seed=19)
    assert 0 < result["draws_used"] <= 60
    for metric in ("auroc", "average_precision"):
        entry = result["differences"]["a_minus_b"][metric]
        assert [entry[key] for key in ("observed", "bootstrap_mean", "ci_low", "ci_high")] == [0.] * 4
        assert entry["excludes_zero"] is False


def test_bootstrap_observed_is_the_point_difference_not_the_bootstrap_mean():
    """Both scorers rank one positive first and one last, so the AP difference is 0."""
    summary = evaluation.bootstrap_paired_differences(
        {"a": SCORES_A, "b": SCORES_B}, LABELS, KEYS, [("a", "b")], draws=20, seed=3)
    entry = summary["differences"]["a_minus_b"]["average_precision"]
    assert entry["observed"] == pytest.approx(0.0)
    assert entry["bootstrap_mean"] is not None
    assert entry["bootstrap_mean"] != entry["observed"]
    assert summary["draws_used"] <= 20


def test_bootstrap_reports_an_interval_and_whether_it_excludes_zero():
    summary = evaluation.bootstrap_paired_differences(
        {"a": SCORES_A, "b": SCORES_B}, LABELS, KEYS, [("a", "b")], draws=50, seed=5)
    entry = summary["differences"]["a_minus_b"]["auroc"]
    assert entry["ci_low"] <= entry["ci_high"]
    assert isinstance(entry["excludes_zero"], bool)


# ---------------------------------------------------------------------------
# generation diagnostics
# ---------------------------------------------------------------------------

def test_per_split_hits_separate_memorized_training_rows_from_generalization():
    drawn = ["AAAAAAAAAA", "AAAAAAAAAA", "CCCCCCCCCC", "DDDDDDDDDD", "EEEEEEEEEE"]
    split_of = {"AAAAAAAAAA": "train", "CCCCCCCCCC": "val", "DDDDDDDDDD": "test"}
    class_of = {"AAAAAAAAAA": "high", "CCCCCCCCCC": "low", "DDDDDDDDDD": "high"}
    document = evaluation.split_conditional_hits(drawn, split_of, class_of)
    assert document["by_split"]["train"]["draws_matching"] == 2
    assert document["by_split"]["train"]["conditional_high"]["rate"] == pytest.approx(1.0)
    assert document["by_split"]["val"]["conditional_high"]["rate"] == pytest.approx(0.0)
    assert document["heldout"]["draws_matching"] == 2
    assert document["heldout"]["conditional_high"]["rate"] == pytest.approx(0.5)
    assert document["pooled"]["draws_matching"] == 4
    # the pooled rate is higher than the held-out one precisely because of the
    # memorized training positives, which is the confusion this split-out prevents
    assert document["pooled"]["conditional_high"]["rate"] > \
        document["heldout"]["conditional_high"]["rate"]


def test_zero_hits_are_reported_as_zero_with_an_interval():
    document = evaluation.split_conditional_hits(["AAAAAAAAAA"], {"CCCCCCCCCC": "val"},
                                                 {"CCCCCCCCCC": "high"})
    entry = document["by_split"]["val"]
    assert entry["draws_matching"] == 0
    assert entry["conditional_high"]["rate"] is None
    assert entry["hit_rate_over_all_draws"]["successes"] == 0
    assert entry["hit_rate_over_all_draws"]["ci_high"] > 0


def test_unlabelled_splits_are_counted_but_not_rated():
    """During validation the test split's sequences are known and its labels are not."""
    document = evaluation.split_conditional_hits(
        ["AAAAAAAAAA"], {"AAAAAAAAAA": "test"}, {})
    entry = document["by_split"]["test"]
    assert entry["draws_matching"] == 1
    assert entry["draws_with_labels"] == 0
    assert entry["labels_available"] is False
    assert entry["conditional_high"]["rate"] is None


def test_clopper_pearson_handles_the_zero_and_full_branches():
    # P(no successes)=(1-p)^10 and P(all successes)=p^10. Inverting
    # their 2.5% tails gives independent endpoints without a beta-CDF oracle.
    zero, full = evaluation.clopper_pearson(0, 10), evaluation.clopper_pearson(10, 10)
    assert zero["ci_low"] == 0.0
    assert zero["ci_high"] == pytest.approx(1 - 0.025 ** 0.1)
    assert full["ci_high"] == 1.0
    assert full["ci_low"] == pytest.approx(0.025 ** 0.1)
    assert evaluation.clopper_pearson(0, 0)["rate"] is None


def test_monte_carlo_kl_reports_sample_standard_error_over_draws():
    # Log ratios -2, 1, 4 have mean 1 and sample variance 9. This also
    # distinguishes standard deviation from SE, and sample from population variance.
    result = evaluation.monte_carlo_kl([-8., -4., -2.], [-6., -5., -6.])
    assert result["kl_nats"] == 1.
    assert result["standard_error"] == pytest.approx(math.sqrt(3))
    assert result["draws"] == 3


def test_generation_record_cannot_carry_an_affinity():
    with pytest.raises(ValueError, match="key set is closed"):
        evaluation.generation_record(kd_molar=1e-9)
    with pytest.raises(ValueError, match="Missing generation field"):
        evaluation.generation_record(draw_index=0, core="AAAAAAAAAA")
    record = evaluation.generation_record(
        draw_index=0, core="AAAAAAAAAA", sum_log_probability=-1.0, mean_log_probability=-0.1,
        classifier_proxy_p_high=0.2, library_split=None, library_class=None,
        min_train_hamming=2, wt_hamming=5)
    assert record["library_class"] is None
    with pytest.raises(ValueError, match="only defined for a draw that matches"):
        evaluation.generation_record(
            draw_index=0, core="AAAAAAAAAA", sum_log_probability=-1.0, mean_log_probability=-0.1,
            classifier_proxy_p_high=0.2, library_split=None, library_class="high",
            min_train_hamming=2, wt_hamming=5)


def test_monte_carlo_kl_may_come_out_negative_and_is_not_clamped():
    """Assert the sign, not just finiteness: a clamp to zero would pass 'is finite'.

    The estimator is a sample mean of ``log pi - log ref`` under the policy's own
    draws, so near KL 0 it lands on either side. Here the reference is uniformly
    the larger, which forces a negative estimate that must be reported as measured.
    """
    rng = np.random.default_rng(0)
    policy = rng.normal(size=500)
    reference = policy + np.abs(rng.normal(scale=0.1, size=500)) + 0.05
    document = evaluation.monte_carlo_kl(policy, reference)
    assert document["kl_nats"] < 0, "a negative estimate must survive, not be clamped to 0"
    assert document["kl_nats"] == pytest.approx(float(np.mean(policy - reference)))
    assert document["standard_error"] > 0
    assert document["draws"] == 500


# ---------------------------------------------------------------------------
# diversity gates
# ---------------------------------------------------------------------------

def diagnostics(**overrides):
    document = {"mean_pairwise_hamming": 8.0, "sum_site_entropy_nats": 20.0,
                "unique_fraction": 0.96, "max_single_core_frequency": 0.001,
                "exact_train_novelty": {"fraction_not_in_training_cores": 0.8}}
    document.update(overrides)
    return document


REFERENCE = {"mean_pairwise_hamming": 8.0, "sum_site_entropy_nats": 20.0, "unique_fraction": 0.96}


def test_a_healthy_policy_clears_every_gate():
    verdict = evaluation.diversity_eligibility(diagnostics(), training_reference=REFERENCE,
                                               parent_reference=REFERENCE)
    assert verdict["eligible"] is True
    assert verdict["failed_gates"] == []


def test_a_collapsed_policy_fails_every_gate_and_says_which():
    collapsed = diagnostics(mean_pairwise_hamming=0.5, sum_site_entropy_nats=1.0,
                            unique_fraction=0.05, max_single_core_frequency=0.7,
                            exact_train_novelty={"fraction_not_in_training_cores": 0.1})
    verdict = evaluation.diversity_eligibility(collapsed, training_reference=REFERENCE,
                                               parent_reference=REFERENCE)
    assert verdict["eligible"] is False
    assert set(verdict["failed_gates"]) == set(verdict["checks"])


def test_a_gate_must_clear_both_references_not_just_the_easier_one():
    easy = dict(REFERENCE, mean_pairwise_hamming=1.0, sum_site_entropy_nats=2.0)
    verdict = evaluation.diversity_eligibility(
        diagnostics(mean_pairwise_hamming=4.0, sum_site_entropy_nats=10.0),
        training_reference=REFERENCE, parent_reference=easy)
    assert verdict["eligible"] is False
    assert "mean_pairwise_hamming_vs_training" in verdict["failed_gates"]
    assert "mean_pairwise_hamming_vs_parent" not in verdict["failed_gates"]


# ---------------------------------------------------------------------------
# within-budget selection
# ---------------------------------------------------------------------------

def records():
    return {
        "b180": {"budget_seconds": 180.0, "eligible": True, "val_average_precision": 0.30},
        "b360": {"budget_seconds": 360.0, "eligible": True, "val_average_precision": 0.40},
        "b600": {"budget_seconds": 600.0, "eligible": False, "val_average_precision": 0.90},
    }


def test_selection_takes_the_best_eligible_checkpoint_within_the_budget():
    chosen = evaluation.select_within_budget(records(), budgets=[180, 360, 600])
    assert chosen["180"]["selected"] == "b180"
    assert chosen["360"]["selected"] == "b360"
    # b600 scores highest but failed the diversity gates, so the 600 s budget falls
    # back to the best eligible checkpoint at or below it, not to the ineligible one.
    assert chosen["600"]["selected"] == "b360"


def test_a_budget_with_nothing_eligible_is_recorded_as_a_failure_not_promoted():
    table = {"b180": {"budget_seconds": 180.0, "eligible": False,
                      "val_average_precision": 0.9}}
    chosen = evaluation.select_within_budget(table, budgets=[180])
    assert chosen["180"]["selected"] is None
    assert "no eligible checkpoint" in chosen["180"]["reason"]


def test_a_tie_is_broken_toward_the_earlier_budget():
    table = {"late": {"budget_seconds": 600.0, "eligible": True, "val_average_precision": 0.5},
             "early": {"budget_seconds": 180.0, "eligible": True, "val_average_precision": 0.5}}
    chosen = evaluation.select_within_budget(table, budgets=[600])
    assert chosen["600"]["selected"] == "early"


def test_equal_budget_equal_metric_selection_is_independent_of_record_order():
    table = {
        "zeta": {"budget_seconds": 180., "eligible": True, "val_average_precision": .7},
        "alpha": {"budget_seconds": 180., "eligible": True, "val_average_precision": .7},
        "higher": {"budget_seconds": 180., "eligible": False, "val_average_precision": .9},
    }
    for names in itertools.permutations(table):
        chosen = evaluation.select_within_budget({name: table[name] for name in names}, budgets=[180])
        assert chosen["180"]["selected"] == "alpha"
        assert chosen["180"]["value"] == .7


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_validation_metric_cannot_be_promoted_to_a_checkpoint_winner(invalid):
    # None already means unavailable. NaN/Infinity instead mean invalid evidence;
    # Rejecting the input or explicitly excluding the invalid record are both
    # acceptable. The contract is about the winner, not the exception policy.
    table = {
        "invalid": {"budget_seconds": 180., "eligible": True, "val_average_precision": invalid},
        "valid": {"budget_seconds": 180., "eligible": True, "val_average_precision": .7},
    }
    for candidates in (table, {"invalid": table["invalid"]}):
        try:
            result = evaluation.select_within_budget(candidates, budgets=[180])["180"]
        except ValueError:
            continue
        if "valid" in candidates:
            assert result["selected"] == "valid" and math.isfinite(result["value"])
        else:
            assert result["selected"] is None and result.get("reason"), (
                "an all-invalid population must have no winner and explain its absence")


def test_a_missing_metric_is_not_selectable():
    table = {"b180": {"budget_seconds": 180.0, "eligible": True, "val_average_precision": None}}
    chosen = evaluation.select_within_budget(table, budgets=[180])
    assert chosen["180"]["selected"] is None
    assert chosen["180"]["checkpoints_considered"] == ["b180"]


def test_selection_compares_the_nominal_budget_and_reports_the_measured_one():
    """The measured time overshoots its own target by design; comparing it would
    exclude a checkpoint from the budget that defines it."""
    table = {"b180": {"budget_seconds": 180.0, "actual_gpu_seconds": 180.42, "eligible": True,
                      "val_average_precision": 0.3}}
    chosen = evaluation.select_within_budget(table, budgets=[180])
    assert chosen["180"]["selected"] == "b180"
    assert chosen["180"]["budget_seconds"] == 180.0
    assert chosen["180"]["actual_gpu_seconds"] == pytest.approx(180.42)
    assert "nominal" in chosen["180"]["budget_basis"]


# ---------------------------------------------------------------------------
# reference-relative ranking diagnostic
# ---------------------------------------------------------------------------

def test_the_implicit_reward_ranking_is_a_different_order_from_raw_density():
    """Subtracting the parent can reorder completely; that is why it is separate.

    Raw density ranks the two positives last here; the difference from the parent
    ranks them first. Reporting only one of the two would be a choice about what
    the number means, so both are reported and neither selects anything.
    """
    policy = np.array([-5.0, -4.0, -3.0, -2.0])
    parent = np.array([-9.0, -4.1, -3.0, -1.0])
    labels = np.array([1, 1, 0, 0])
    raw = evaluation.rank_metrics(policy, labels, KEYS, k_values=(1,))
    relative = evaluation.implicit_reward_metrics(policy, parent, labels, KEYS, k_values=(1,),
                                                  reference_name="policy_sft_seed1")
    assert raw["auroc"] == pytest.approx(0.0)
    assert raw["precision_at_k"]["1"] == pytest.approx(0.0)
    assert relative["auroc"] == pytest.approx(1.0)
    assert relative["precision_at_k"]["1"] == pytest.approx(1.0)
    assert relative["reference_name"] == "policy_sft_seed1"
    assert relative["scoring_rule"] == "policy_minus_reference_log_density"


def test_a_positive_beta_cannot_change_the_implicit_reward_ranking():
    policy = np.array([-5.0, -4.0, -3.0, -2.0])
    parent = np.array([-9.0, -4.1, -3.0, -1.0])
    labels = np.array([1, 1, 0, 0])
    plain = evaluation.implicit_reward_metrics(policy, parent, labels, KEYS, k_values=(1,))
    scaled = evaluation.rank_metrics(0.1 * (policy - parent), labels, KEYS, k_values=(1,))
    assert plain["auroc"] == pytest.approx(scaled["auroc"])
    assert plain["average_precision"] == pytest.approx(scaled["average_precision"])


def test_implicit_reward_metrics_refuse_misaligned_inputs():
    with pytest.raises(ValueError, match="must align"):
        evaluation.implicit_reward_metrics(np.zeros(4), np.zeros(3), LABELS, KEYS)


# ---------------------------------------------------------------------------
# FIX-03: invalid ranking inputs are refused, denominators are preserved.
# ---------------------------------------------------------------------------

TIE_SCORES = np.array([0.9, 0.9, 0.5, 0.5, 0.1])
TIE_LABELS = np.array([1, 0, 1, 0, 1])
BAD_LABELS = [
    pytest.param([0, 1, float("nan")], id="nan-label"),
    pytest.param([0, 1, float("inf")], id="inf-label"),
    pytest.param(["a", "b", ""], id="strings"),
    pytest.param([0, 1, 2], id="out-of-range"),
    pytest.param([0, 1, None], id="none"),
    pytest.param([[0, 1, 0]], id="two-dimensional"),
]
PUBLIC_RANKERS = [
    pytest.param(lambda s, y: evaluation.auroc(s, y), id="auroc"),
    pytest.param(lambda s, y: evaluation.average_precision(s, y), id="average_precision"),
    pytest.param(lambda s, y: evaluation.precision_at_k(s, y, ["a", "b", "c"], 2), id="precision_at_k"),
    pytest.param(lambda s, y: evaluation.rank_metrics(s, y, ["a", "b", "c"], k_values=(2,)), id="rank_metrics"),
    pytest.param(lambda s, y: evaluation.stratified_metrics(s, y, ["a", "b", "c"], ["x", "x", "y"], k_values=(1,)),
                 id="stratified_metrics"),
]


def test_hand_computed_tie_aware_average_precision_is_unchanged():
    # Blocks at 0.9, 0.5, 0.1: (TP, rows) = (1, 2), (2, 4), (3, 5), recall steps of 1/3 each.
    # AP = (1/3)(1/2) + (1/3)(2/4) + (1/3)(3/5) = 8/15.
    assert evaluation.average_precision(TIE_SCORES, TIE_LABELS) == pytest.approx(8 / 15)
    assert evaluation.average_precision(TIE_SCORES, TIE_LABELS.astype(bool)) == pytest.approx(8 / 15)
    metrics = evaluation.rank_metrics(TIE_SCORES, TIE_LABELS, list("abcde"), k_values=(2, 9))
    assert metrics["average_precision"] == pytest.approx(8 / 15)
    assert metrics["precision_at_k"]["9"] is None  # the established unavailable result: k exceeds the cohort
    assert metrics["precision_at_k"]["2"] == pytest.approx(0.5)


@pytest.mark.parametrize("ranker", PUBLIC_RANKERS)
@pytest.mark.parametrize("labels", BAD_LABELS)
def test_invalid_labels_are_refused_at_every_public_caller(ranker, labels):
    with pytest.raises(ValueError):
        ranker(np.array([0.1, 0.2, 0.3]), labels)


@pytest.mark.parametrize("ranker", PUBLIC_RANKERS)
@pytest.mark.parametrize("scores", [
    pytest.param([0.1, float("nan"), 0.3], id="nan"), pytest.param([0.1, float("inf"), 0.3], id="inf"),
    pytest.param(["0.1", "0.2", "0.3"], id="numeric-strings"), pytest.param([0.1, 0.2, None], id="none"),
    pytest.param([True, False, True], id="booleans"),
])
def test_invalid_scores_are_refused_at_every_public_caller(ranker, scores):
    # Baseline: average_precision([0.1, nan, 0.3], [1, 0, 1]) returned 1.0 and auroc returned nan.
    with pytest.raises(ValueError):
        ranker(scores, [1, 0, 1])


@pytest.mark.parametrize("ranker", PUBLIC_RANKERS)
def test_unequal_lengths_are_refused_including_one_score_with_two_positive_labels(ranker):
    # Baseline: average_precision([0.5], [1, 1]) returned 0.5 and precision_at_k returned 1.0.
    with pytest.raises(ValueError, match="align|one entry per row"):
        ranker([0.5], [1, 1])
    with pytest.raises(ValueError, match="align|one entry per row"):
        ranker([0.1, 0.2, 0.3], [1, 0])


@pytest.mark.parametrize("k", [True, False, 0, -1, 1.5, 2.0, "2", None, np.bool_(True)])
def test_top_k_must_be_a_genuine_positive_integer(k):
    with pytest.raises(ValueError, match="top-k"):
        evaluation.precision_at_k([0.3, 0.2, 0.1], [1, 0, 1], list("abc"), k)
    with pytest.raises(ValueError, match="top-k"):
        evaluation.rank_metrics([0.3, 0.2, 0.1], [1, 0, 1], list("abc"), k_values=(k,))


def test_valid_top_k_forms_and_the_unavailable_result_are_preserved():
    for k in (1, np.int64(2), 3):
        assert evaluation.precision_at_k([0.3, 0.2, 0.1], [1, 0, 1], list("abc"), k) is not None
    assert evaluation.precision_at_k([0.3, 0.2, 0.1], [1, 0, 1], list("abc"), 4) is None


def test_identity_and_stratum_arrays_must_align_and_carry_no_missing_entries():
    with pytest.raises(ValueError, match="sequences"):
        evaluation.rank_metrics([0.3, 0.2, 0.1], [1, 0, 1], ["a", "b"], k_values=(1,))
    with pytest.raises(ValueError, match="strata"):
        evaluation.stratified_metrics([0.3, 0.2, 0.1], [1, 0, 1], list("abc"), ["x", "y"])
    with pytest.raises(ValueError, match="missing"):
        evaluation.stratified_metrics([0.3, 0.2, 0.1], [1, 0, 1], list("abc"), ["x", None, "y"])


def test_nonfinite_correlation_input_is_refused_not_given_the_smallest_attainable_p():
    # Baseline: x = [0, 1, nan] with 99 permutations returned p = 1/100, the smallest attainable
    # value, because every comparison against a NaN observed statistic is false.
    for x in ([0, 1, np.nan], [0, 1, np.inf]):
        with pytest.raises(ValueError, match="finite"):
            evaluation.permutation_p_value(x, [0, 1, 2], draws=99, seed=1)
        with pytest.raises(ValueError, match="finite"):
            evaluation.bootstrap_spearman([0, 1, 2], x, draws=20, seed=1)
        with pytest.raises(ValueError, match="finite"):
            evaluation.spearman(x, [0, 1, 2])
    with pytest.raises(ValueError, match="at least three aligned pairs"):
        evaluation.permutation_p_value([0, 1], [0, 1], draws=9, seed=1)


def test_a_constant_finite_vector_has_an_undefined_correlation_with_a_stated_reason():
    assert evaluation.spearman([1.0, 1.0, 1.0], [1, 2, 3]) is None
    p = evaluation.permutation_p_value([1.0, 1.0, 1.0], [1, 2, 3], draws=99, seed=1)
    assert p["p_value"] is None and "x is constant" in p["undefined_reason"]
    boot = evaluation.bootstrap_spearman([1, 2, 3], [5.0, 5.0, 5.0], draws=50, seed=1)
    assert boot["spearman"] is None and boot["ci_status"] == "observed_undefined"
    assert boot["draws_used"] == 0 and "y is constant" in boot["undefined_reason"]


@pytest.mark.parametrize("draws", [-1, True, 2.5, "10", None])
def test_resampling_counts_are_validated(draws):
    for call in (evaluation.bootstrap_spearman, evaluation.permutation_p_value):
        with pytest.raises(ValueError, match="draws"):
            call([1, 2, 3], [1, 2, 4], draws=draws, seed=1)
    with pytest.raises(ValueError, match="draws"):
        evaluation.bootstrap_paired_differences({"a": SCORES_A, "b": SCORES_B}, LABELS, KEYS,
                                                [("a", "b")], draws=draws, seed=1)


@pytest.mark.parametrize("confidence", [0, 1, 1.5, -0.1, float("nan"), True, "0.9"])
def test_confidence_must_lie_strictly_between_zero_and_one(confidence):
    with pytest.raises(ValueError, match="confidence"):
        evaluation.bootstrap_spearman([1, 2, 3], [1, 2, 4], draws=5, seed=1, confidence=confidence)


def test_zero_draws_identify_inference_as_disabled():
    boot = evaluation.bootstrap_spearman([1, 2, 3, 4], [1, 2, 4, 3], draws=0, seed=1)
    assert boot["spearman"] == pytest.approx(0.8) and boot["ci_status"] == "disabled"
    assert boot["inference"].startswith("disabled") and boot["ci_low"] is None
    perm = evaluation.permutation_p_value([1, 2, 3, 4], [1, 2, 4, 3], draws=0, seed=1)
    assert perm["p_value"] is None and perm["note"] == "inference_disabled_zero_draws"
    paired = evaluation.bootstrap_paired_differences({"a": SCORES_A, "b": SCORES_B}, LABELS, KEYS,
                                                     [("a", "b")], draws=0, seed=1)
    assert paired["inference"].startswith("disabled") and paired["draws_used"] == 0


def test_degenerate_bootstrap_draws_are_counted_and_the_interval_is_labelled_conditional():
    # Three rows with a tie in each vector: many resamples are constant, so their rho is undefined.
    boot = evaluation.bootstrap_spearman([0, 0, 1], [0, 1, 0], draws=300, seed=7)
    assert boot["spearman"] == pytest.approx(-0.5)
    assert boot["draws_requested"] == 300
    assert boot["draws_used"] + boot["draws_undefined"] == 300 and boot["draws_undefined"] > 0
    assert boot["ci_status"] == "conditional_on_usable_draws"
    assert "conditional on the" in boot["interval_conditioning"] and "usable draws" in boot["interval_conditioning"]
    clean = evaluation.bootstrap_spearman(list(range(30)), [v * v for v in range(30)], draws=50, seed=7)
    assert clean["ci_status"] == "all_draws_defined" and clean["draws_undefined"] == 0
    assert clean["interval_conditioning"] == "all requested draws"
    # A well-formed permutation null: perfect monotone association of three pairs, p ~ 2/6.
    perm = evaluation.permutation_p_value([1, 2, 3], [1, 2, 3], draws=3000, seed=2)
    assert perm["p_value"] == pytest.approx(1 / 3, abs=0.04) and perm["draws"] == 3000


def _record(**fields):
    return {"budget_seconds": 180.0, "eligible": True, "val_average_precision": 0.5, **fields}


@pytest.mark.parametrize("fields", [
    pytest.param({"eligible": "false"}, id="eligible-string-false"),
    pytest.param({"eligible": "true"}, id="eligible-string-true"),
    pytest.param({"eligible": 1}, id="eligible-int"),
    pytest.param({"eligible": None}, id="eligible-none"),
    pytest.param({"budget_seconds": float("-inf")}, id="cost-negative-infinity"),
    pytest.param({"budget_seconds": float("inf")}, id="cost-infinity"),
    pytest.param({"budget_seconds": float("nan")}, id="cost-nan"),
    pytest.param({"budget_seconds": -1.0}, id="cost-negative"),
    pytest.param({"budget_seconds": True}, id="cost-bool"),
    pytest.param({"budget_seconds": "180"}, id="cost-string"),
    pytest.param({"val_average_precision": "0.5"}, id="metric-string"),
    pytest.param({"val_average_precision": True}, id="metric-bool"),
])
def test_malformed_checkpoint_metadata_is_refused_even_outside_the_requested_budget(fields):
    # Baseline: eligible="false" and budget_seconds=-inf were both SELECTED.
    for table in ({"bad": _record(**fields)},
                  {"good": _record(), "bad": _record(**{"budget_seconds": 9999.0, **fields})}):
        with pytest.raises(ValueError):
            evaluation.select_within_budget(table, budgets=[180])


@pytest.mark.parametrize("budget", [float("-inf"), float("inf"), float("nan"), -1, True, "180", None])
def test_budgets_must_be_finite_nonnegative_numbers(budget):
    with pytest.raises(ValueError, match="budget"):
        evaluation.select_within_budget({"a": _record()}, budgets=[180, budget])


def test_selection_keeps_its_established_behaviour_for_valid_records():
    table = {"a": _record(val_average_precision=None), "b": _record(val_average_precision=float("nan")),
             "c": _record(eligible=np.bool_(True), val_average_precision=0.7),
             "d": _record(budget_seconds=0, val_average_precision=0.6), "e": _record(eligible=False,
                                                                                        val_average_precision=0.99)}
    chosen = evaluation.select_within_budget(table, budgets=[0, 180])
    assert chosen["0"]["selected"] == "d" and chosen["180"]["selected"] == "c"  # None/NaN metrics unavailable
    assert evaluation.select_within_budget({"a": _record(eligible=False)}, budgets=[180])["180"]["selected"] is None


def test_measured_cohort_keeps_unknown_and_excluded_identities_in_its_denominators():
    frame = ["a", "b", "c", "d", "e", "f"]
    outcomes = {"a": True, "b": False, "c": None, "d": True, "zz": True}  # e, f unmeasured; zz off-frame
    cohort = evaluation.measured_cohort(frame, outcomes, exclusions={"f": "duplicate alias of a"})
    assert cohort["counts"] == {"frame": 6, "excluded": 1, "eligible": 5, "measured": 3, "unknown": 2,
                                "positives": 2, "outcomes_outside_frame": 1}
    assert cohort["unknown"] == ["c", "e"] and cohort["measured"] == ["a", "b", "d"]
    assert cohort["exclusion_reasons"] == {"duplicate alias of a": 1} and cohort["positives"] == ["a", "d"]
    with pytest.raises(ValueError, match="not one string"):
        evaluation.measured_cohort("abc", {})
    with pytest.raises(ValueError, match="more than once"):
        evaluation.measured_cohort(["a", "a"], {})
    with pytest.raises(ValueError, match="outside the frame"):
        evaluation.measured_cohort(frame, {}, exclusions={"q": "x"})
    with pytest.raises(ValueError, match="stated reason"):
        evaluation.measured_cohort(frame, {}, exclusions={"a": " "})
    with pytest.raises(ValueError, match="measured boolean or None"):
        evaluation.measured_cohort(frame, {"a": "yes"})


def test_arms_are_ranked_on_the_same_identities_and_a_partial_arm_is_refused_not_flattered():
    frame = list("abcdef")
    cohort = evaluation.measured_cohort(frame, {"a": True, "b": False, "c": True, "d": False})
    full = {i: s for i, s in zip(frame, [0.9, 0.2, 0.8, 0.1, 0.5, 0.5])}
    report = evaluation.rank_arms_on_cohort(cohort, {"model": full, "flat": {i: 0.5 for i in frame}},
                                            k_values=(2,))
    assert report["cohort"]["counts"]["unknown"] == 2 and report["arms"]["model"]["n"] == 4
    assert report["arms"]["model"]["average_precision"] == pytest.approx(1.0)
    assert report["arms"]["flat"]["average_precision"] == pytest.approx(0.5)  # prevalence of the SAME 4 rows
    # An arm that dropped the hard cases would look better on an easier cohort; it is refused.
    skipped = {i: s for i, s in full.items() if i not in ("b", "d")}
    with pytest.raises(ValueError, match="no score for 2 eligible identities"):
        evaluation.rank_arms_on_cohort(cohort, {"model": full, "selective": skipped})
    extra = evaluation.rank_arms_on_cohort(cohort, {"m": {**full, "off-frame": 1.0}})
    assert extra["arms"]["m"]["ignored_scores"] == 1
    empty = evaluation.measured_cohort(frame, {})
    assert evaluation.rank_arms_on_cohort(empty, {"m": full})["arms"]["m"]["status"] == "no measured identities"


# ---------------------------------------------------------------------------
# FIX-03 (remaining): every ELIGIBLE candidate's score and the requested k are validated before the
# measured subset is selected, so an unknown assay cannot hide a bad score.
# ---------------------------------------------------------------------------

def _unknown_cohort():
    frame = list("abcd")
    # a, b measured; c, d eligible with an unknown outcome
    return evaluation.measured_cohort(frame, {"a": True, "b": False}), frame


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "high", True, None])
@pytest.mark.parametrize("victim", ["c", "d"])
def test_an_eligible_score_is_validated_even_when_its_assay_is_unknown(bad, victim):
    cohort, frame = _unknown_cohort()
    scores = {"a": 0.9, "b": 0.1, "c": 0.5, "d": 0.4}
    assert cohort["unknown"] == ["c", "d"]
    with pytest.raises(ValueError, match="Arm 'x' scores for the eligible identities"):
        evaluation.rank_arms_on_cohort(cohort, {"x": {**scores, victim: bad}}, k_values=(2,))


def test_a_bad_score_in_a_later_arm_stops_the_whole_report():
    cohort, frame = _unknown_cohort()
    good = {"a": 0.9, "b": 0.1, "c": 0.5, "d": 0.4}
    with pytest.raises(ValueError, match="Arm 'bad'"):
        evaluation.rank_arms_on_cohort(cohort, {"good": good, "bad": {**good, "c": float("nan")}})


def test_a_score_for_an_identity_outside_the_eligible_set_is_still_only_counted():
    """The control: an excluded or off-frame identity is not eligible, so its score is not read."""
    frame = list("abcd")
    cohort = evaluation.measured_cohort(frame, {"a": True, "b": False}, exclusions={"d": "duplicate of a"})
    scores = {"a": 0.9, "b": 0.1, "c": 0.5, "d": float("nan"), "off-frame": float("nan")}
    report = evaluation.rank_arms_on_cohort(cohort, {"x": scores}, k_values=(2,))
    assert report["arms"]["x"]["ignored_scores"] == 2


@pytest.mark.parametrize("k", [0, -3, True, 2.0, "2", None])
def test_the_requested_k_is_validated_even_when_nothing_is_measured(k):
    nothing = evaluation.measured_cohort(list("ab"), {})
    with pytest.raises(ValueError, match="top-k requires an integer k >= 1"):
        evaluation.rank_arms_on_cohort(nothing, {"x": {"a": 1.0, "b": 0.5}}, k_values=(k,))
    cohort, _ = _unknown_cohort()
    with pytest.raises(ValueError, match="top-k requires an integer k >= 1"):
        evaluation.rank_arms_on_cohort(cohort, {"x": {"a": 1.0, "b": 0.5, "c": 0.2, "d": 0.1}},
                                       k_values=(2, k))


def test_a_valid_unknown_outcome_stays_visible_in_the_denominator_report():
    cohort, _ = _unknown_cohort()
    report = evaluation.rank_arms_on_cohort(
        cohort, {"x": {"a": 0.9, "b": 0.1, "c": 0.5, "d": 0.4}}, k_values=(2,))
    assert report["cohort"]["unknown"] == ["c", "d"] and report["cohort"]["counts"]["unknown"] == 2
    arm = report["arms"]["x"]
    assert arm["n"] == 2, "the metric is over the two measured identities"
    assert arm["eligible_scored"] == 4 and arm["unknown_scored"] == 2
    nothing = evaluation.measured_cohort(list("ab"), {})
    status = evaluation.rank_arms_on_cohort(nothing, {"x": {"a": 1.0, "b": 0.5}})["arms"]["x"]
    assert status["status"] == "no measured identities"
    assert status["eligible_scored"] == 2 and status["unknown_scored"] == 2


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_a_nonfinite_numeric_identity_or_stratum_is_refused_before_it_becomes_text(bad):
    scores, labels = [0.9, 0.5, 0.1], [True, False, False]
    sequences, strata = np.array([1.0, 2.0, bad]), np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="NaN or infinity"):
        evaluation.precision_at_k(scores, labels, sequences, 2)
    with pytest.raises(ValueError, match="NaN or infinity"):
        evaluation.stratified_metrics(scores, labels, ["a", "b", "c"], np.array([1.0, 2.0, bad]))
    # Valid numeric and string identities and strata are untouched (the controls).
    assert evaluation.precision_at_k(scores, labels, np.array([1.0, 2.0, 3.0]), 2) == pytest.approx(0.5)
    assert evaluation.stratified_metrics(scores, labels, ["a", "b", "c"], strata)["1.0"]["n"] == 1
    assert evaluation.stratified_metrics(scores, labels, ["a", "b", "c"], ["x", "x", "y"])["x"]["n"] == 2


@pytest.mark.parametrize("operand", ["policy", "reference"])
@pytest.mark.parametrize("bad", [["1.5", "2.5", "3.5"], [True, 0.0, 1.0], [np.nan, 1.0, 2.0],
                                 [np.inf, 1.0, 2.0], [1, "x", 2]])
def test_each_implicit_reward_operand_is_validated_before_the_subtraction(operand, bad):
    good = [-10.0, -11.0, -12.0]
    arguments = {"policy_scores": bad if operand == "policy" else good,
                 "reference_scores": bad if operand == "reference" else good}
    with pytest.raises(ValueError, match=f"{operand} scores must be"):
        evaluation.implicit_reward_metrics(**arguments, labels=[True, False, False],
                                           sequences=["a", "b", "c"], k_values=(2,))


def test_implicit_reward_metrics_keep_their_value_on_valid_operands():
    policy, reference = np.array([-10.0, -11.0, -12.0]), np.array([-12.0, -11.0, -10.0])
    document = evaluation.implicit_reward_metrics(policy, reference, [True, False, False],
                                                  ["a", "b", "c"], k_values=(1,),
                                                  reference_name="parent")
    assert document["average_precision"] == pytest.approx(1.0)       # [2, 0, -2] ranks the positive first
    assert document["precision_at_k"]["1"] == 1.0 and document["reference_name"] == "parent"


def test_an_all_unknown_cohort_still_validates_its_scores_and_its_k():
    nothing = evaluation.measured_cohort(list("ab"), {})
    valid = evaluation.rank_arms_on_cohort(nothing, {"x": {"a": 1.0, "b": 0.5}}, k_values=(2,))
    assert valid["arms"]["x"]["status"] == "no measured identities"        # the control
    with pytest.raises(ValueError, match="Arm 'x' scores for the eligible identities"):
        evaluation.rank_arms_on_cohort(nothing, {"x": {"a": float("nan"), "b": 0.5}}, k_values=(2,))
    with pytest.raises(ValueError, match="Arm 'x' scores for the eligible identities"):
        evaluation.rank_arms_on_cohort(nothing, {"x": {"a": 1.0, "b": True}}, k_values=(2,))


def test_a_fixed_denominator_gives_the_hand_computed_ap_and_a_small_cohort_keeps_top_k_unavailable():
    frame = list("abcdef")
    cohort = evaluation.measured_cohort(frame, {"a": True, "b": False, "c": True, "d": False})
    scores = dict(zip(frame, [0.9, 0.8, 0.7, 0.1, 0.5, 0.4]))
    arm = evaluation.rank_arms_on_cohort(cohort, {"x": scores}, k_values=(2, 1000))["arms"]["x"]
    # measured order by score: a(+) b(-) c(+) d(-): AP = (1/1 + 2/3) / 2
    assert arm["average_precision"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert arm["precision_at_k"]["1000"] is None        # fewer measured rows than a legal k stays unavailable
    assert arm["precision_at_k"]["2"] == pytest.approx(0.5)
