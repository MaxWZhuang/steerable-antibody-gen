"""One metric implementation for every HER2 scorer, plus generation and assay endpoints.

Every comparator -- prior, distance, nearest neighbour, linear, CNN, zero-shot
p-IgGen, both post-trained arms -- passes through :func:`rank_metrics` on the
*same rows*. That is the point of the module: a difference between two scorers
here can never be a difference between two metric implementations.

Conventions that are fixed rather than discovered:

* **Ties are handled, not broken by luck.** AUROC uses average ranks; average
  precision accumulates at distinct-score group boundaries; precision@k sorts by
  ``(-score, sequence)`` so the reported set is reproducible byte for byte.
* **Degenerate strata are stated, not hidden.** With one class present AUROC is
  undefined and reported as ``None`` with a reason; average precision is the
  prevalence (1.0 for a positives-only cohort), which is a constant, not a score.
* **A bootstrap interval and a permutation interval are different objects.** The
  Spearman confidence interval comes from resampling pairs; a permutation
  distribution is a null, and if it is reported it is reported as a p-value under
  a separate name.
* **Monte Carlo KL and entropy use the SUM log probability** over the ten
  positions -- the quantity whose expectation is the entropy -- while ranking and
  per-residue NLL use the mean. Both are recorded under names that say which.
* **No measured affinity is ever attached to an unassayed sequence.**
  :func:`generation_record` has a closed key set and refuses affinity-valued
  fields outright.

Scope note (Codex, round 3): the three-class CNN and the additive linear model are
**auxiliary ranking comparators on labelled populations only** -- the reserved test
split and the independent assay cohort. They are not the generator, not a reward
model, not a preference source and not a selection criterion. Scoring *generated*
draws with them is optional and is deliberately **not** produced: a proxy
probability on an unassayed design is not a measurement, and leaving it out keeps
the generation tables to counts, distances and measured catalogue lookups.
:data:`GENERATION_RECORD_FIELDS` still reserves ``classifier_proxy_p_high`` for a
caller that wants it, but nothing in this pipeline emits it.
"""
from __future__ import annotations

import numpy as np

from .her2_data import (CORE_LENGTH, WT_CORE, decode_cores, encode_cores, hamming_to,
                        mean_pairwise_hamming, nearest_training_labels, site_entropy)
from .her2_runtime import require

DEFAULT_K_VALUES = (32, 100, 1000)
AUROC_UNDEFINED = "auroc_undefined_single_class"


def _is_integer(value):
    """A genuine integer: ``True`` is not one, and neither is ``2.0``."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _scores(scores, name="scores"):
    """A finite one-dimensional float64 vector, or a refusal that names what is wrong.

    Validation comes BEFORE any conversion, sort or early return: ``bool(nan)`` is true, a NaN in
    an argsort lands at an arbitrary end, and a rank statistic of a nonfinite vector is a
    number about nothing.
    """
    # ``np.asarray([0.9, True])`` is a float array: a boolean among numbers is coerced before any
    # dtype check can see it, so a list is inspected element by element first.
    if isinstance(scores, (list, tuple)):
        require(not any(isinstance(entry, (bool, np.bool_)) for entry in scores),
                f"{name} must be numeric; a boolean entry is refused (it would be read as 0.0 or 1.0)")
    values = np.asarray(scores)
    require(values.ndim == 1, f"{name} must be a one-dimensional array, got shape {values.shape}")
    require(values.dtype.kind in "iuf",
            f"{name} must be numeric; got dtype {values.dtype} (strings, objects and booleans are refused)")
    values = values.astype(np.float64)
    require(bool(np.isfinite(values).all()), f"{name} must be finite; found NaN or infinity")
    return values


def _positives(labels):
    """Binary labels as a boolean vector: booleans, or numeric 0/1. Nothing else is a label."""
    values = np.asarray(labels)
    require(values.ndim == 1, f"labels must be a one-dimensional array, got shape {values.shape}")
    if values.dtype == bool:
        return values
    require(values.dtype.kind in "iuf",
            f"Binary labels must be boolean or numeric 0/1; got dtype {values.dtype}")
    require(bool(np.isin(values, (0, 1)).all()),
            "Binary labels must be 0/1 or boolean; NaN, infinity and any other value are refused")
    return values.astype(bool)


def _aligned(scores, labels):
    """Validated ``(scores, labels)`` of equal length."""
    values, positive = _scores(scores), _positives(labels)
    require(values.shape == positive.shape,
            f"Scores and labels must align: {values.size} scores, {positive.size} labels")
    return values, positive


def _keys(values, size, name):
    """A one-dimensional identity or stratum vector aligned to ``size`` rows, with no missing entry."""
    keys = np.asarray(values)
    require(keys.ndim == 1 and keys.size == size,
            f"{name} must be one entry per row: expected {size}, got shape {keys.shape}")
    require(keys.dtype.kind != "O", f"{name} must not contain missing or mixed-type entries")
    # Finiteness only where the dtype is numeric, and BEFORE any conversion to strings: once
    # ``inf`` has become the text "inf" it is an ordinary identity or stratum.
    require(not (keys.dtype.kind == "f" and not np.isfinite(keys).all()),
            f"{name} must not contain NaN or infinity")
    return keys


def _count(value, name, *, minimum):
    require(_is_integer(value) and int(value) >= minimum,
            f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _confidence(value):
    require(isinstance(value, (int, float, np.floating)) and not isinstance(value, (bool, np.bool_))
            and np.isfinite(value) and 0.0 < float(value) < 1.0,
            f"confidence must be strictly between 0 and 1, got {value!r}")
    return float(value)


def _top_k(k):
    """A genuine positive integer count. ``True``, ``0``, negatives and floats are not one."""
    require(_is_integer(k) and int(k) >= 1, f"top-k requires an integer k >= 1, got {k!r}")
    return int(k)


def auroc(scores, labels):
    """Tie-aware AUROC by average ranks. ``None`` when only one class is present."""
    from scipy.stats import rankdata
    values, positive = _aligned(scores, labels)
    n_pos = int(positive.sum())
    n_neg = int(positive.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(values)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores, labels):
    """Tie-aware AP: precision/recall are evaluated at distinct-score boundaries.

    Ranking within a block of equal scores is arbitrary, so the block is scored as
    a block. A constant scorer therefore returns exactly the prevalence -- not
    0.5, which is the AUROC null and a different number.
    """
    values, positive = _aligned(scores, labels)
    n_pos = int(positive.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-values, kind="stable")
    ordered_scores = values[order]
    hits = np.cumsum(positive[order])
    ends = np.concatenate([np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1,
                           [values.size]])
    true_positive = hits[ends - 1]
    precision = true_positive / ends
    recall = true_positive / n_pos
    previous = np.concatenate([[0.0], recall[:-1]])
    return float(((recall - previous) * precision).sum())


def precision_at_k(scores, labels, sequences, k):
    """Deterministic top-k precision: ``(-score, sequence)`` ordering, no random tie-break.

    ``None`` (unavailable) when the cohort has fewer than ``k`` rows; an invalid ``k`` is refused.
    """
    k = _top_k(k)
    values, positive = _aligned(scores, labels)
    keys = _keys(sequences, values.size, "sequences").astype(str)
    if k > values.size:
        return None
    order = np.lexsort((keys, -values))[:k]
    return float(positive[order].mean())


def rank_metrics(scores, labels, sequences, *, k_values=DEFAULT_K_VALUES):
    """The single metric function. Every scorer and every stratum goes through it."""
    values, positive = _aligned(scores, labels)
    require(values.size > 0, "rank_metrics needs at least one row")
    _keys(sequences, values.size, "sequences")
    k_values = tuple(_top_k(k) for k in k_values)
    n_pos = int(positive.sum())
    document = {
        "n": int(values.size), "positives": n_pos, "negatives": int(values.size - n_pos),
        "prevalence": float(positive.mean()) if values.size else None,
        "auroc": auroc(values, positive),
        "average_precision": average_precision(values, positive),
        "precision_at_k": {str(k): precision_at_k(values, positive, sequences, k)
                           for k in k_values},
        "distinct_scores": int(np.unique(values).size),
    }
    if document["auroc"] is None:
        document["auroc_note"] = AUROC_UNDEFINED
    if document["distinct_scores"] == 1:
        document["constant_scorer"] = True
    return document


def measured_cohort(frame_ids, outcomes, *, exclusions=None):
    """The prespecified cohort one comparison is scored on, with every denominator kept.

    A missing assay is a legitimate experimental outcome, not a reason to shrink the table. The
    frame is the ordered set of identities fixed BEFORE any outcome was read. Each is exactly
    one of: excluded for a stated reason, measured (``True``/``False``), or unknown (eligible
    but unmeasured). Unknown is not negative, and it is never deleted from inside a metric,
    where it would flatter whichever arm happened to be missing the hard cases.

    ``outcomes`` maps identity to ``True``/``False``/``None``; an identity absent from it is
    unmeasured. Outcomes for identities outside the frame are counted, not scored.
    """
    from collections.abc import Mapping
    require(not isinstance(frame_ids, (str, bytes)), "frame_ids must be a sequence of identities, not one string")
    ids = list(frame_ids)
    require(ids and all(isinstance(i, str) and i for i in ids), "The frame needs nonempty string identities")
    require(len(set(ids)) == len(ids), "The frame lists an identity more than once")
    require(isinstance(outcomes, Mapping), "outcomes must map identity to a measured boolean or None")
    exclusions = dict(exclusions or {})
    require(set(exclusions) <= set(ids), f"Exclusions name identities outside the frame: "
                                         f"{sorted(set(exclusions) - set(ids))[:3]}")
    require(all(isinstance(r, str) and r.strip() for r in exclusions.values()),
            "Every exclusion needs a stated reason")
    eligible, measured, unknown, positives = [], [], [], []
    for identity in ids:
        if identity in exclusions:
            continue
        eligible.append(identity)
        outcome = outcomes.get(identity)
        require(outcome is None or isinstance(outcome, (bool, np.bool_)),
                f"The outcome for {identity!r} must be a measured boolean or None, got {outcome!r}")
        if outcome is None:
            unknown.append(identity)
            continue
        measured.append(identity)
        if bool(outcome):
            positives.append(identity)
    reasons = {}
    for reason in exclusions.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    return {"frame": ids, "eligible": eligible, "measured": measured, "unknown": unknown,
            "positives": positives, "excluded": exclusions, "exclusion_reasons": reasons,
            "counts": {"frame": len(ids), "excluded": len(exclusions), "eligible": len(eligible),
                       "measured": len(measured), "unknown": len(unknown),
                       "positives": len(positives),
                       "outcomes_outside_frame": len(set(outcomes) - set(ids))},
            "note": "unknown (eligible, unmeasured) is not negative; denominators are the counts above"}


def rank_arms_on_cohort(cohort, arms, *, k_values=DEFAULT_K_VALUES):
    """Rank every arm on the SAME measured identities, refusing an arm that did not score them all.

    ``arms`` maps arm name to ``{identity: score}``. An arm must score every eligible identity:
    one that skipped a hard case would otherwise be compared on an easier cohort and look
    better. Scores for identities outside the eligible set are ignored and counted.
    """
    from collections.abc import Mapping
    require(isinstance(arms, Mapping) and arms, "arms must map each arm name to its identity scores")
    # Everything that could be refused is refused BEFORE the measured subset is selected, so a bad
    # request or a bad score cannot be hidden by the subset (or an empty one) never reaching it:
    # the requested k first, then every ELIGIBLE candidate's score for every arm, measured or not.
    k_values = tuple(_top_k(k) for k in k_values)
    eligible, measured = cohort["eligible"], cohort["measured"]
    for name, scores in arms.items():
        require(isinstance(scores, Mapping), f"Arm {name!r} must map identity to score")
        missing = [i for i in eligible if i not in scores]
        require(not missing, f"Arm {name!r} has no score for {len(missing)} eligible identit"
                             f"{'y' if len(missing) == 1 else 'ies'}, e.g. {missing[:3]}; every arm "
                             "must be scored on the same eligible identities")
        if eligible:
            _scores([scores[i] for i in eligible], name=f"Arm {name!r} scores for the eligible identities")
    report = {"cohort": {"counts": dict(cohort["counts"]),
                         "exclusion_reasons": dict(cohort["exclusion_reasons"]),
                         "unknown": list(cohort["unknown"])},
              "arms": {}}
    positives = set(cohort["positives"])
    for name, scores in arms.items():
        ignored = len(set(scores) - set(eligible))
        # The denominators this arm was held to: every eligible identity was scored and checked,
        # including the unknown ones that no metric below will read.
        coverage = {"eligible_scored": len(eligible), "unknown_scored": len(cohort["unknown"]),
                    "ignored_scores": ignored}
        if not measured:
            report["arms"][name] = {"status": "no measured identities", **coverage}
            continue
        block = rank_metrics([scores[i] for i in measured], [i in positives for i in measured],
                             measured, k_values=k_values)
        report["arms"][name] = {**block, **coverage}
    return report


def require_reference_diagnostics(records, artifacts):
    """Refuse a freeze made after individual scoring but before the reference pass.

    Validation persists each policy before measuring KL and relative rankings.
    An interruption between those steps leaves valid files but incomplete evidence.
    Both the freezer and final evaluator call this before reserved outcomes open.
    """
    zero = "piggen_zeroshot"
    for name, entry in artifacts.items():
        record = records[name]
        generation = record.get("generation") or {}
        expected = [("kl_to_zero_shot", zero)]
        parent = entry.get("parent_name")
        if parent:
            expected.append(("kl_to_sft_parent", parent))
        for key, reference in expected:
            measured = generation.get(key) or {}
            require(measured.get("reference_name") == reference
                    and measured.get("reference_sha256") == artifacts[reference]["sha256"]
                    and measured.get("draws_sha256") == record["generation_samples"]["sha256"]
                    and isinstance(measured.get("kl_nats"), (int, float))
                    and np.isfinite(measured["kl_nats"]),
                    f"{name}: incomplete or stale {key}; finish validation before freezing")
        for key, reference in (("val_metrics_minus_zero_shot", zero),
                               ("val_metrics_minus_parent", parent)):
            if reference and reference != name:
                measured = record.get(key) or {}
                require(measured.get("reference_name") == reference
                        and "average_precision" in measured,
                        f"{name}: incomplete {key}; finish validation before freezing")


def implicit_reward_metrics(policy_scores, reference_scores, labels, sequences, *,
                            k_values=DEFAULT_K_VALUES, reference_name=None):
    """Ranking metrics for ``log pi - log pi_ref`` -- DPO's implicit reward.

    DPO's implicit reward is ``beta * (log pi - log pi_ref)``, and ``beta`` is
    positive, so it is a rescaling that cannot reorder anything: the difference is
    the ranking, and it is reported without a beta rather than with an arbitrary
    one. Which reference is subtracted decides what the number means -- the
    policy's *own* SFT parent gives the quantity the objective actually optimized,
    while the zero-shot model gives the effect of the whole post-training path.
    Both are reported, under names that say which.

    This is a diagnostic. Selection is by raw-density validation average precision
    and that rule is unchanged; picking whichever scoring rule ranks best would be
    the selection-on-the-outcome this whole protocol is arranged to avoid.
    """
    # Each side is validated before the subtraction: ``inf - inf`` is NaN and ``True - 0.5`` is a
    # number, and neither says anything about the policy.
    left = _scores(policy_scores, name="policy scores")
    right = _scores(reference_scores, name="reference scores")
    require(left.shape == right.shape, "Policy and reference scores must align")
    document = rank_metrics(left - right, labels, sequences, k_values=k_values)
    document["scoring_rule"] = "policy_minus_reference_log_density"
    document["reference_name"] = reference_name
    document["note"] = ("DPO implicit-reward ranking, beta omitted because a positive scale "
                        "cannot change an order; diagnostic only, never the selection rule")
    return document


def stratified_metrics(scores, labels, sequences, strata, *, k_values=(32,), categories=None):
    """Per-stratum metrics; a declared-but-empty stratum is reported, not dropped.

    Pass ``categories`` when the stratum set is fixed in advance -- an absent
    stratum then shows up as ``n: 0`` instead of silently vanishing from the
    table, which is how a missing population becomes invisible.
    """
    values, positive = _aligned(scores, labels)
    keys = _keys(strata, values.size, "strata").astype(str)
    sequence_array = _keys(sequences, values.size, "sequences").astype(str)
    wanted = sorted(set(keys.tolist()) | set(categories or ()))
    out = {}
    for key in wanted:
        mask = keys == key
        if not mask.any():
            out[key] = {"n": 0, "note": "empty_stratum"}
            continue
        out[key] = rank_metrics(values[mask], positive[mask], sequence_array[mask],
                                k_values=k_values)
    return out


def bootstrap_paired_differences(score_map, labels, sequences, pairs, *, draws=1000, seed,
                                 confidence=0.95):
    """Paired bootstrap over rows, with common random numbers across scorers.

    The same resampled row set is used for every scorer inside one draw, which is
    what makes the difference paired. Percentile intervals; no bias correction is
    claimed.
    """
    positive = _positives(labels)
    keys = _keys(sequences, positive.size, "sequences").astype(str)
    needed = sorted({name for pair in pairs for name in pair})
    for name in needed:
        require(name in score_map, f"Bootstrap needs a score vector for {name!r}")
    score_map = {name: _aligned(score_map[name], positive)[0] for name in needed}
    draws = _count(draws, "draws", minimum=0)
    confidence = _confidence(confidence)
    rng = np.random.default_rng(seed)
    total = positive.size
    # The OBSERVED difference is computed once on the original sample. The mean of
    # the bootstrap replicates is a different quantity -- it carries the resampling
    # bias -- so it is reported separately under its own name rather than standing
    # in for the point estimate.
    point = {name: (auroc(score_map[name], positive), average_precision(score_map[name], positive))
             for name in needed}
    collected = {f"{a}_minus_{b}": {"auroc": [], "average_precision": []} for a, b in pairs}
    usable = 0
    for _ in range(draws):
        rows = rng.integers(0, total, total)
        sample_labels = positive[rows]
        if sample_labels.all() or not sample_labels.any():
            continue
        usable += 1
        sample_sequences = keys[rows]
        cache = {name: (auroc(score_map[name][rows], sample_labels),
                        average_precision(score_map[name][rows], sample_labels))
                 for name in needed}
        for a, b in pairs:
            collected[f"{a}_minus_{b}"]["auroc"].append(cache[a][0] - cache[b][0])
            collected[f"{a}_minus_{b}"]["average_precision"].append(cache[a][1] - cache[b][1])
    low, high = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    summary = {"draws_requested": int(draws), "draws_used": usable, "confidence": confidence,
               "inference": "disabled: zero draws requested" if draws == 0 else "enabled",
               "observed_is": "difference on the original sample, not the bootstrap mean",
               "differences": {}}
    metric_position = {"auroc": 0, "average_precision": 1}
    for (a, b) in pairs:
        name = f"{a}_minus_{b}"
        entry = {}
        for metric, samples in collected[name].items():
            left, right = point[a][metric_position[metric]], point[b][metric_position[metric]]
            observed = None if left is None or right is None else float(left - right)
            entry[metric] = {
                "observed": observed,
                "bootstrap_mean": float(np.mean(samples)) if samples else None,
                "ci_low": float(np.percentile(samples, low)) if samples else None,
                "ci_high": float(np.percentile(samples, high)) if samples else None,
                "excludes_zero": bool(samples) and bool(
                    np.percentile(samples, low) > 0 or np.percentile(samples, high) < 0)}
        summary["differences"][name] = entry
    return summary


# ---------------------------------------------------------------------------
# correlation with bootstrap interval
# ---------------------------------------------------------------------------

def _paired_vectors(x, y):
    """Validated aligned finite vectors for a rank correlation, or a refusal.

    The pair-count contract is unchanged (at least three aligned pairs). What is new is that
    nonfinite input is refused rather than ranked: ``rankdata`` propagates NaN, the resulting
    coefficient is NaN, and every comparison against it is false.
    """
    a, b = _scores(x, "x"), _scores(y, "y")
    require(a.shape == b.shape and a.size >= 3, "Spearman needs at least three aligned pairs")
    return a, b


def spearman(x, y):
    """Spearman rho, or ``None`` when either vector is constant (a ranking that does not exist)."""
    from scipy.stats import rankdata
    a, b = _paired_vectors(x, y)
    ra, rb = rankdata(a), rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _constant_reason(a, b):
    if np.ptp(a) == 0:
        return "x is constant, so its ranking is undefined"
    if np.ptp(b) == 0:
        return "y is constant, so its ranking is undefined"
    return None


def bootstrap_spearman(x, y, *, draws=2000, seed, confidence=0.95):
    """Percentile CI by resampling pairs. This is a confidence interval.

    A permutation distribution answers a different question (what rho looks like
    under no association) and its quantiles are a null interval, not a CI. If a
    permutation p-value is wanted it is computed separately and named separately.

    Every requested draw is accounted for. Resampling a small or tied cohort can produce a
    degenerate draw whose rho is undefined; those are counted (``draws_undefined``) and the
    interval says whether it describes all draws or only the usable ones. Zero draws is allowed
    and reports inference as disabled. A constant input has no observed rho, so nothing is drawn.
    """
    a, b = _paired_vectors(x, y)
    draws = _count(draws, "draws", minimum=0)
    confidence = _confidence(confidence)
    point = spearman(a, b)
    base = {"spearman": point, "n": int(a.size), "draws_requested": draws, "draws_used": 0,
            "draws_undefined": 0, "confidence": confidence, "ci_low": None, "ci_high": None,
            "interval_kind": "bootstrap_percentile_confidence_interval"}
    if point is None:
        return {**base, "inference": "undefined", "ci_status": "observed_undefined",
                "undefined_reason": _constant_reason(a, b)}
    if draws == 0:
        return {**base, "inference": "disabled: zero draws requested", "ci_status": "disabled"}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        rows = rng.integers(0, a.size, a.size)
        value = spearman(a[rows], b[rows])
        if value is not None:
            samples.append(value)
    low, high = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    undefined = draws - len(samples)
    if not samples:
        status = "no_usable_draws"
    elif undefined:
        status = "conditional_on_usable_draws"
    else:
        status = "all_draws_defined"
    return {**base, "draws_used": len(samples), "draws_undefined": undefined,
            "inference": "enabled", "ci_status": status,
            "interval_conditioning": (None if not samples else
                                      "all requested draws" if not undefined else
                                      f"conditional on the {len(samples)} usable draws of "
                                      f"{draws}; {undefined} resamples had an undefined rho"),
            "ci_low": float(np.percentile(samples, low)) if samples else None,
            "ci_high": float(np.percentile(samples, high)) if samples else None}


def permutation_p_value(x, y, *, draws=2000, seed):
    """Two-sided permutation p-value for Spearman. A null, reported as a p-value.

    Exceedances are counted only against a defined observed statistic, under a permutation null
    whose every draw is defined (permuting one vector keeps both rankings non-degenerate).
    """
    a, b = _paired_vectors(x, y)
    draws = _count(draws, "draws", minimum=0)
    observed = spearman(a, b)
    if observed is None:
        return {"p_value": None, "note": "degenerate_ranks", "undefined_reason": _constant_reason(a, b),
                "draws": draws}
    if draws == 0:
        return {"p_value": None, "note": "inference_disabled_zero_draws", "draws": 0}
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(draws):
        value = spearman(a, rng.permutation(b))
        require(value is not None, "A permutation of a non-constant vector cannot be constant")
        if abs(value) >= abs(observed):
            extreme += 1
    return {"p_value": (extreme + 1) / (draws + 1), "draws": int(draws),
            "interval_kind": "permutation_null_not_a_confidence_interval"}


def clopper_pearson(successes, trials, *, confidence=0.95):
    """Exact binomial interval, including the ``successes == 0`` branch."""
    from scipy.stats import beta
    k, n = int(successes), int(trials)
    require(0 <= k <= n, "Invalid binomial counts")
    if n == 0:
        return {"rate": None, "ci_low": None, "ci_high": None, "successes": k, "trials": 0}
    alpha = 1 - confidence
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return {"rate": k / n, "ci_low": low, "ci_high": high, "successes": k, "trials": n,
            "confidence": confidence}


# ---------------------------------------------------------------------------
# generation diagnostics
# ---------------------------------------------------------------------------

def monte_carlo_kl(policy_sum_log_probability, reference_sum_log_probability):
    """MC estimate of KL(policy || reference) from policy draws, with its SE.

    This is an estimate from a finite draw count, not an exact KL: the support is
    20^10, so no exhaustive sum exists. Under fixed IID draws the sample mean is
    unbiased for the KL, so the SE below is the whole story about the sampling
    error -- there is no separate finite-N bias term to quote. The estimate can
    come out negative when the true KL is near zero; that is sampling error and
    is reported as measured rather than clamped to a false exact nonnegativity.
    """
    policy = np.asarray(policy_sum_log_probability, dtype=np.float64)
    reference = np.asarray(reference_sum_log_probability, dtype=np.float64)
    require(policy.shape == reference.shape and policy.size > 1, "Aligned draw log probabilities")
    difference = policy - reference
    return {"kl_nats": float(difference.mean()),
            "standard_error": float(difference.std(ddof=1) / np.sqrt(difference.size)),
            "draws": int(difference.size), "estimator": "monte_carlo_sum_log_probability"}


def empirical_entropy(sum_log_probability):
    values = np.asarray(sum_log_probability, dtype=np.float64)
    return {"entropy_nats": float(-values.mean()),
            "standard_error": float(values.std(ddof=1) / np.sqrt(values.size)),
            "draws": int(values.size), "estimator": "monte_carlo_sum_log_probability"}


def split_conditional_hits(cores, split_of, class_of, *, heldout_splits=("val", "test")):
    """Exact catalogue hits and conditional high rate, **per split** and held-out only.

    Pooling the three splits is the specific mistake this replaces: a policy that
    has memorized its training positives produces a high pooled conditional rate
    that says nothing about generalization. Every split is reported separately,
    the held-out splits are aggregated on their own, and the pooled number is kept
    only under a name that says it is pooled.

    These are exact catalogue lookups of sequences that already carry a published
    bin. No new assay is performed and no unmeasured sequence acquires a label.
    """
    draws = len(cores)
    per_split, matched_total, high_total, labelled_total = {}, 0, 0, 0
    heldout_labelled, heldout_high, heldout_matched = 0, 0, 0
    labelled_heldout_splits = []
    for name in sorted(set(split_of.values())):
        hits = [core for core in cores if split_of.get(core) == name]
        labelled = [core for core in hits if core in class_of]
        high = sum(1 for core in labelled if class_of[core] == "high")
        per_split[name] = {"draws_matching": len(hits),
                           "unique_cores_matching": len(set(hits)),
                           "labels_available": bool(len(labelled) == len(hits)),
                           "draws_with_labels": len(labelled),
                           "conditional_high": clopper_pearson(high, len(labelled)),
                           "hit_rate_over_all_draws": clopper_pearson(len(hits), draws)}
        matched_total += len(hits)
        labelled_total += len(labelled)
        high_total += high
        if name in heldout_splits:
            heldout_matched += len(hits)
            heldout_labelled += len(labelled)
            heldout_high += high
            if len(labelled) == len(hits):
                labelled_heldout_splits.append(name)
    return {
        "draws": draws,
        "by_split": per_split,
        "heldout": {"splits": list(heldout_splits),
                    "splits_with_labels_read": sorted(labelled_heldout_splits),
                    "draws_matching": heldout_matched,
                    "draws_with_labels": heldout_labelled,
                    "conditional_high": clopper_pearson(heldout_high, heldout_labelled),
                    "hit_rate_over_all_draws": clopper_pearson(heldout_matched, draws)},
        "pooled": {"draws_matching": matched_total,
                   "draws_with_labels": labelled_total,
                   "conditional_high": clopper_pearson(high_total, labelled_total),
                   "note": ("pooled across every split whose labels this stage may read; it "
                            "includes memorized training rows and is NOT a generalization "
                            "measurement. Use `heldout`.")},
        "note": ("counts over exact matches to published catalogue rows, which already carry a "
                 "published bin -- no new assay is performed. An empty intersection is reported "
                 "as zero with an exact interval, never as a missing key."),
    }


def diversity_reference(index):
    """The three distribution statistics every diversity gate is expressed against."""
    values = np.asarray(index)
    return {"mean_pairwise_hamming": mean_pairwise_hamming(values),
            "sum_site_entropy_nats": float(sum(site_entropy(values))),
            "unique_fraction": float(len(set(decode_cores(values))) / values.shape[0])}


def generation_diagnostics(index, sum_log_probability, *, catalogs, train_index, train_labels,
                           split_of, class_of, reference_sum_log_probability=None,
                           parent_sum_log_probability=None, max_train_distance=2,
                           heldout_splits=("val", "test")):
    """Distribution, novelty and measured-overlap statistics for one policy's draws.

    ``split_of``/``class_of`` map a core to the split it came from and its
    published bin, so overlap is reported per split rather than pooled. Draws that
    match nothing are reported as an explicit zero with an interval, never as a
    missing key, because "no overlap" is the outcome most likely to be silently
    dropped.
    """
    values = np.asarray(index)
    cores = decode_cores(values)
    counts = {}
    for core in cores:
        counts[core] = counts.get(core, 0) + 1
    unique = set(cores)
    lookup = nearest_training_labels(values, np.asarray(train_index), np.asarray(train_labels),
                                     max_distance=max_train_distance)
    wt_distance = hamming_to(values, encode_cores([WT_CORE])[0])
    train_catalog = set(catalogs.get("train", ()))
    not_exact_train = sum(1 for core in cores if core not in train_catalog)
    entropy_per_site = site_entropy(values)
    document = {
        "draws": len(cores), "unique_cores": len(unique),
        "duplicate_draws": len(cores) - len(unique),
        "unique_fraction": float(len(unique) / len(cores)),
        "max_single_core_frequency": float(max(counts.values()) / len(cores)),
        "max_single_core_count": int(max(counts.values())),
        "duplicates_retained": True,
        "catalog_overlap": {name: {"draws_in_catalog": int(sum(1 for c in cores if c in catalog)),
                                   "unique_cores_in_catalog": int(len(unique & set(catalog)))}
                            for name, catalog in catalogs.items()},
        "exact_train_novelty": {
            "draws_not_in_training_cores": int(not_exact_train),
            "fraction_not_in_training_cores": float(not_exact_train / len(cores))},
        "labelled_hits": split_conditional_hits(cores, split_of, class_of,
                                                heldout_splits=heldout_splits),
        "min_train_hamming": {
            "distribution": {str(k): int(v) for k, v in
                             zip(*np.unique(lookup.strata(), return_counts=True))},
            "mean_resolved": (float(lookup.distance[lookup.distance >= 0].mean())
                              if bool((lookup.distance >= 0).any()) else None),
            "cap": max_train_distance,
            "note": f"distances above {max_train_distance} are reported as >= and not resolved"},
        "wt_hamming": {"mean": float(wt_distance.mean()),
                       "distribution": {str(int(k)): int(v) for k, v in
                                        zip(*np.unique(wt_distance, return_counts=True))}},
        "site_entropy_nats": entropy_per_site,
        "sum_site_entropy_nats": float(sum(entropy_per_site)),
        "mean_pairwise_hamming": mean_pairwise_hamming(values),
        "entropy": empirical_entropy(sum_log_probability),
    }
    if reference_sum_log_probability is not None:
        document["kl_to_zero_shot"] = monte_carlo_kl(sum_log_probability,
                                                     reference_sum_log_probability)
    if parent_sum_log_probability is not None:
        document["kl_to_sft_parent"] = monte_carlo_kl(sum_log_probability,
                                                      parent_sum_log_probability)
    return document


# ---------------------------------------------------------------------------
# preregistered diversity eligibility
# ---------------------------------------------------------------------------

#: Fixed before any checkpoint was fitted. These are operational heuristics for
#: "this policy has not collapsed", not a guarantee of anything biological.
DIVERSITY_GATES = {"relative_floor": 0.90, "min_unique_fraction": 0.90,
                   "max_single_core_frequency": 0.01, "min_fraction_not_in_training": 0.50}


def diversity_eligibility(diagnostics, *, training_reference, parent_reference,
                          gates=DIVERSITY_GATES):
    """Apply the preregistered eligibility gates to one checkpoint's draws.

    ``training_reference`` is computed from the exact full training-high one-site
    counts; ``parent_reference`` from the policy's own initial-SFT parent, drawn
    under the same rule and draw count. A checkpoint must clear the relative floor
    against **both**, so improving on one reference cannot excuse collapsing
    relative to the other.

    Thresholds were fixed in advance and are not revisited after looking at the
    results. A checkpoint that fails is reported as failing, with the numbers.
    """
    floor = gates["relative_floor"]
    checks = {}
    for metric in ("mean_pairwise_hamming", "sum_site_entropy_nats"):
        observed = float(diagnostics[metric])
        for label, reference in (("training", training_reference), ("parent", parent_reference)):
            bound = floor * float(reference[metric])
            checks[f"{metric}_vs_{label}"] = {
                "observed": observed, "reference": float(reference[metric]),
                "threshold": bound, "passes": bool(observed >= bound)}
    checks["unique_fraction"] = {
        "observed": float(diagnostics["unique_fraction"]),
        "threshold": gates["min_unique_fraction"],
        "passes": bool(diagnostics["unique_fraction"] >= gates["min_unique_fraction"])}
    checks["max_single_core_frequency"] = {
        "observed": float(diagnostics["max_single_core_frequency"]),
        "threshold": gates["max_single_core_frequency"],
        "passes": bool(diagnostics["max_single_core_frequency"]
                       <= gates["max_single_core_frequency"])}
    checks["fraction_not_in_training_cores"] = {
        "observed": float(diagnostics["exact_train_novelty"]["fraction_not_in_training_cores"]),
        "threshold": gates["min_fraction_not_in_training"],
        "passes": bool(diagnostics["exact_train_novelty"]["fraction_not_in_training_cores"]
                       >= gates["min_fraction_not_in_training"])}
    failed = sorted(name for name, check in checks.items() if not check["passes"])
    return {"eligible": not failed, "failed_gates": failed, "checks": checks,
            "gates": dict(gates),
            "note": ("preregistered operational heuristics for distributional collapse; not a "
                     "guarantee of functional diversity")}


def _is_finite_nonnegative(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)) and bool(np.isfinite(value)) and value >= 0)


def select_within_budget(records, *, budgets, metric="val_average_precision"):
    """Best eligible checkpoint at or below each budget, earlier budget breaking ties.

    ``records`` is ``{checkpoint_name: {"budget_seconds": float, "eligible": bool,
    metric: float|None}}``, where ``budget_seconds`` is the **nominal** target the
    checkpoint was dropped at -- not the measured time, which overshoots it by at
    most one update. Comparing against the nominal target is what keeps a
    checkpoint from being excluded from its own budget by the overshoot that
    defines it; the measured value travels alongside under
    ``actual_gpu_seconds`` and is reported, never compared.

    The rule is fixed: among checkpoints at or below the budget whose diversity
    gates passed, take the highest ``metric``; break ties toward the cheaper budget
    and then the lexicographically smaller name, so the outcome does not depend on
    dict order.

    A budget at which nothing is eligible yields ``None`` with the reason, and the
    caller is expected to report that rather than quietly promoting the zero-budget
    parent into the winner's slot.
    """
    from collections.abc import Mapping
    require(isinstance(records, Mapping), "records must map checkpoint name to its record")
    budgets = list(budgets)
    for budget in budgets:
        require(_is_finite_nonnegative(budget), f"A budget must be a finite nonnegative number, got {budget!r}")
    # Every record is checked, including those beyond every budget asked for: a malformed
    # record that happens not to be reached today is the one that is selected tomorrow.
    for name, record in records.items():
        require(isinstance(record, Mapping), f"The record for {name!r} is not a mapping")
        require(_is_finite_nonnegative(record.get("budget_seconds")),
                f"{name!r}: budget_seconds must be a finite nonnegative number, got "
                f"{record.get('budget_seconds')!r}")
        require(isinstance(record.get("eligible"), (bool, np.bool_)),
                f"{name!r}: eligible must be a genuine boolean, got {record.get('eligible')!r} "
                f"({type(record.get('eligible')).__name__}); a string such as 'false' is truthy")
        value = record.get(metric)
        require(value is None or (isinstance(value, (int, float, np.integer, np.floating))
                                  and not isinstance(value, (bool, np.bool_))),
                f"{name!r}: {metric} must be a number or None (unavailable), got {value!r}")
    out = {}
    for budget in budgets:
        candidates = [(name, record) for name, record in records.items()
                      if record["budget_seconds"] <= budget + 1e-9
                      and record.get("eligible") and record.get(metric) is not None
                      and np.isfinite(float(record[metric]))]
        if not candidates:
            considered = [name for name, record in records.items()
                          if record["budget_seconds"] <= budget + 1e-9]
            out[str(budget)] = {
                "selected": None, "metric": metric,
                "reason": ("no eligible checkpoint at or below this budget"
                           if considered else "no checkpoint reached this budget"),
                "checkpoints_considered": sorted(considered)}
            continue
        best = min(candidates, key=lambda item: (-item[1][metric], item[1]["budget_seconds"],
                                                 item[0]))
        out[str(budget)] = {"selected": best[0], "metric": metric,
                            "value": float(best[1][metric]),
                            "budget_seconds": float(best[1]["budget_seconds"]),
                            "budget_basis": "nominal target; actual GPU seconds reported beside it",
                            "actual_gpu_seconds": (None if best[1].get("actual_gpu_seconds") is None
                                                   else float(best[1]["actual_gpu_seconds"])),
                            "checkpoints_considered": sorted(name for name, _ in candidates)}
    return out


# ---------------------------------------------------------------------------
# campaign naming: one source of truth for what the freeze must contain
# ---------------------------------------------------------------------------

def checkpoint_name(method, seed, budget):
    """The name a raw budget checkpoint carries everywhere: artifact, freeze, table."""
    return f"{method}_seed{seed}_budget{int(budget)}"


def initial_policy_names(config):
    return sorted(f"policy_{arm}_seed{seed}" for arm in config["policy"]["arms"]
                  for seed in config["policy"]["seeds"])


def raw_budget_names(config):
    continuation = config["continuation"]
    return sorted(checkpoint_name(method, seed, budget)
                  for method in continuation["methods"]
                  for seed in continuation["seeds"]
                  for budget in continuation["budgets_gpu_seconds"][method])


def required_artifact_sets(config):
    """The exact names every stage must account for -- sets, not counts.

    A count check passes when one arm is missing and another is duplicated. Both
    the freeze that writes this block and the evaluation that reads it compare the
    same sorted name lists, built here from the config, so "24 raw checkpoints"
    cannot stand in for "these 24 raw checkpoints".
    """
    continuation = config["continuation"]
    return {"methods": list(continuation["methods"]),
            "seeds": list(continuation["seeds"]),
            "budgets_gpu_seconds": dict(continuation["budgets_gpu_seconds"]),
            # "initial" is the ROLE, which covers the fitted initial-SFT policies and
            # the pinned zero-shot model: both sit at budget 0 and both are scored.
            "initial_policies": sorted(initial_policy_names(config) + ["piggen_zeroshot"]),
            "raw_budget_checkpoints": raw_budget_names(config)}


def expected_selection_names(config):
    """Every artifact the FINAL freeze must name, policies and comparators alike."""
    names = set(initial_policy_names(config)) | set(raw_budget_names(config))
    names |= {f"cnn_3class_seed{seed}" for seed in config["classifier"]["seeds"]}
    names |= {"piggen_zeroshot", "linear_3class"}
    return sorted(names)


#: The closed key set for a per-draw record. ``classifier_proxy_p_high`` is
#: reserved but **not produced** by this pipeline: the CNN scores measured
#: populations only, and a proxy probability on an unassayed design is not a
#: measurement. The persisted draw files carry the four density/identity columns.
GENERATION_RECORD_FIELDS = ("draw_index", "core", "sum_log_probability", "mean_log_probability",
                            "classifier_proxy_p_high", "library_split", "library_class",
                            "min_train_hamming", "wt_hamming")
#: Name fragments that would mean somebody attached an affinity to an unassayed design.
FORBIDDEN_RECORD_TOKENS = ("kd", "affinity", "ic50", "ec50", "molar", "nm")

# The guard is on the FIELD LIST itself, checked at import. A later edit that adds
# an affinity-shaped column to the closed set fails on import rather than on the
# day somebody reads the artifact and believes the number.
for _field in GENERATION_RECORD_FIELDS:
    if set(_field.lower().split("_")) & set(FORBIDDEN_RECORD_TOKENS):
        raise ValueError(f"{_field!r} is an affinity-shaped field; generated sequences are "
                         "unassayed and carry no measurement")


def generation_record(**fields):
    """Build one per-draw record. A KD-valued field is not expressible here.

    The library class is present only for a draw that exactly matches a library
    row, and is ``None`` otherwise -- there is no path by which a generated,
    unassayed sequence acquires a measurement.
    """
    unknown = sorted(set(fields) - set(GENERATION_RECORD_FIELDS))
    require(not unknown, f"Unknown generation field(s) {unknown}; the key set is closed")
    missing = sorted(set(GENERATION_RECORD_FIELDS) - set(fields))
    require(not missing, f"Missing generation field(s) {missing}")
    if fields["library_split"] is None:
        require(fields["library_class"] is None,
                "library_class is only defined for a draw that matches a library row")
    return {name: fields[name] for name in GENERATION_RECORD_FIELDS}


# ---------------------------------------------------------------------------
# independent assay endpoint
# ---------------------------------------------------------------------------

def assay_endpoints(frame, score_column, *, seed, draws=2000, method_column="design_label"):
    """Quantitative and binary endpoints on one cohort, plus per-method strata.

    Quantitative: Spearman between the score and ``-log10(KD)`` over rows with a
    finite KD only. Binary: binding (quantitative or ``I.C.``) versus ``N.B.``.
    ``I.C.`` rows enter the binary endpoint as observed binders and are excluded
    from the correlation; they never receive a fabricated KD and are never
    counted as negatives.

    Within-method strata reduce the confound that each design method has its own
    generative bias. They do not remove selection bias: these designs were chosen
    by their authors, not drawn at random from sequence space.
    """
    quantitative = frame[frame.outcome_class == "quantitative"]
    document = {"cohort_rows": int(len(frame)),
                "outcome_class_counts": {k: int(v) for k, v in
                                         frame.outcome_class.value_counts().items()}}
    if len(quantitative) >= 3:
        strength = -np.log10(quantitative.kd_molar.to_numpy(dtype=np.float64))
        document["quantitative"] = bootstrap_spearman(
            quantitative[score_column].to_numpy(dtype=np.float64), strength,
            draws=draws, seed=seed)
        document["quantitative"]["endpoint"] = "spearman_score_vs_negative_log10_kd"
    else:
        document["quantitative"] = {"spearman": None, "n": int(len(quantitative)),
                                    "note": "fewer than three finite KD fits"}

    binary = frame[frame.outcome_class.isin(["quantitative", "binding_unquantified",
                                             "non_binding"])]
    positive = binary.outcome_class.isin(["quantitative", "binding_unquantified"]).to_numpy()
    if positive.any() and not positive.all():
        document["binary"] = rank_metrics(binary[score_column].to_numpy(dtype=np.float64),
                                          positive, binary.core.to_numpy(dtype=str),
                                          k_values=(32,))
    else:
        document["binary"] = {"n": int(len(binary)), "positives": int(positive.sum()),
                              "auroc": None, "auroc_note": AUROC_UNDEFINED}
    document["binary"]["definition"] = "binding = quantitative or I.C.; non-binding = N.B."

    document["by_method"] = {}
    for method, group in frame.groupby(method_column):
        rows = group[group.outcome_class == "quantitative"]
        document["by_method"][str(method)] = {
            "rows": int(len(group)), "quantitative_rows": int(len(rows)),
            "spearman": spearman(rows[score_column].to_numpy(dtype=np.float64),
                                 -np.log10(rows.kd_molar.to_numpy(dtype=np.float64)))
            if len(rows) >= 3 else None}
    document["selection_bias_note"] = (
        "Within-method comparison mitigates cross-method generative bias; it does NOT make this "
        "cohort selection-bias free. These designs were produced and chosen by the Buzz authors, "
        "and this endpoint tests our scorer on other people's designs -- it measures nothing "
        "about sequences this policy generated.")
    return document


def wt_distance_strata(index):
    return hamming_to(np.asarray(index), encode_cores([WT_CORE])[0]).astype(str)


def core_length_check(cores):
    require(all(len(core) == CORE_LENGTH for core in cores), "Every core must be a 10-mer")
    return True
