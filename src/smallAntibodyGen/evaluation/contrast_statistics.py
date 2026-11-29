"""Statistical protocol (v2) for the frozen HCDR3 contrast benchmark.

This module reads the *cached* score artifact and recomputes the endpoints; it
never touches a model, so a full re-analysis costs seconds and cannot perturb
the frozen inputs that `contrast_scoring` produced. `verify_scores` authenticates that
artifact against its manifest (and `analyze` applies it) before anything is computed.

Why it exists. The v1 headline was `mean_group_concordance` pooled over every
scored group, and on the first real run that number was dominated twice over:
579 of 956 groups contributed exactly one pairwise comparison (so their group
score could only be 0 or 1), while a single TIGIT panel supplied 50,086 of the
57,903 comparisons. Averaging groups and pooling pairs therefore answer two
different questions, and neither answers "does this checkpoint rank variants
across design backgrounds".

The endpoints here separate those questions deliberately:

- **Primary** (`primary_endpoint`): equal-target, equal-group concordance. Every
  target contributes equally, and within a target every background contributes
  equally, so no single oversized panel can carry the benchmark.
- **Secondary** (`pair_pooled_by_target`): pair-pooled concordance *within* a
  target. Comparisons are never pooled between groups or between targets --
  variants in different backgrounds were never measured against each other.
- **Diagnostics**: `weight_concentration` reports how concentrated the pair mass
  is, and `drop_largest_group` re-runs the endpoints without each target's
  biggest panel.

Every reported interval is a cluster bootstrap over *groups*, stratified by
target, because groups -- not pairs -- are the independent unit. Across-group
uncertainty requires at least two groups in every retained target stratum;
singleton strata retain their point estimate but have no interval or SE. The
analytic SE and power simulation use sample variance (ddof=1).

Floors (change-control Rule 4). A constant scorer earns exactly 0.500 on both
endpoints: `contrasts.concordance` excludes measured ties and counts score ties
as half, so a scorer with no resolution lands on the floor by construction, not
by convention. `permutation_null` gives the empirical null for a given set of
group sizes, and `power_simulation` is an approximate sensitivity diagnostic for that set: it
does not establish which effects are detectable.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from numbers import Real
from statistics import NormalDist, fmean, variance
from typing import Any, Callable, Iterable, Sequence

from .contrasts import concordance, verify_manifest

#: Schema of the artifact `contrast_scoring.score_manifest` writes.
SCORES_SCHEMA = "hcdr3-contrast-scores/1"
#: Folds the scorer can be asked for; "all" scores every manifest group.
SCORE_FOLDS = frozenset({"train", "validation", "test", "all"})
#: Why a whole group may be absent from a score artifact. The scorer writes exactly one reason:
#: the complete antibody does not fit the checkpoint's context. Any other reason is not a
#: legal population change and is refused rather than trusted.
CONTEXT_EXCLUSION_REASONS = frozenset({"complete_antibody_exceeds_checkpoint_context"})

#: Two variants with one comparable measurement pair is the smallest rankable
#: panel. Single-pair groups are noisy but carry real information, so they are
#: kept in the primary population; raising this threshold defines a *secondary*
#: population and must be pre-registered rather than chosen after looking.
DEFAULT_MIN_VARIANTS = 2

#: Pairs per group above which the power simulation switches from exact
#: Bernoulli draws to a normal approximation (one real panel has >50k pairs).
_EXACT_BINOMIAL_LIMIT = 200
UNCERTAINTY_RULE = ("fixed target strata; independent groups within each target; at least two "
                    "groups per target for across-group uncertainty; analytic sample variance ddof=1")


@dataclass(frozen=True)
class GroupStat:
    """One contrast group's recomputed ranking counts."""

    target: str
    group_id: str
    concordant: int
    discordant: int
    score_ties: int
    comparable_pairs: int
    n_variants: int

    @property
    def concordance(self) -> float:
        """Order agreement with score ties counted half; 0.5 for a constant scorer."""
        if not self.comparable_pairs:
            raise ValueError("group {!r} has no comparable pairs".format(self.group_id))
        return (self.concordant + self.score_ties / 2) / self.comparable_pairs


def _directions(manifest_doc: dict) -> dict[str, str]:
    """Map group id to measurement direction, refusing to guess a missing one."""
    out = {}
    for group in manifest_doc["groups"]:
        direction = group.get("direction")
        if direction not in ("higher", "lower"):
            raise ValueError(
                "group {!r} has no usable measurement direction; refusing to assume "
                "one because the sign decides every concordance".format(group.get("group_id"))
            )
        if group["group_id"] in out:
            raise ValueError("duplicate manifest group {!r}".format(group["group_id"]))
        out[group["group_id"]] = direction
    return out


def _declares_control(group: dict) -> bool:
    if "antigen_control" not in group:
        raise ValueError("group {!r} is missing its antigen_control declaration".format(group["group_id"]))
    control = group["antigen_control"]
    if control is None:
        return False
    if (not isinstance(control, dict)
            or not isinstance(control.get("target"), str) or not control["target"]
            or not isinstance(control.get("sequence"), str) or not control["sequence"]):
        raise ValueError("group {!r} has a malformed antigen_control declaration".format(group["group_id"]))
    return True


def control_population(stats: Sequence[GroupStat], manifest_doc: dict) -> dict[str, Any]:
    """Declare the matched control subset without changing the native population."""
    groups = {group["group_id"]: group for group in manifest_doc["groups"]}
    included, excluded = [], []
    for stat in sorted(stats, key=lambda s: (s.target, s.group_id)):
        group = groups[stat.group_id]
        if group["target"] != stat.target:
            raise ValueError("scored target differs from the manifest for {!r}".format(stat.group_id))
        destination = included if _declares_control(group) else excluded
        destination.append({"target": stat.target, "group_id": stat.group_id})
    included_targets = sorted({row["target"] for row in included})
    excluded_targets = sorted({row["target"] for row in excluded})
    return {"rule": "only manifest-declared controls; native primary retains all eligible groups",
            "included_groups": included, "excluded_groups": excluded,
            "n_included_groups": len(included), "n_excluded_groups": len(excluded),
            "included_targets": included_targets, "excluded_targets": excluded_targets,
            "n_included_targets": len(included_targets), "n_excluded_targets": len(excluded_targets)}


def _finite_number(value, where):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{where} must be a finite numeric value")
    return float(value)


def _variant_values(variants, group_id, score_key):
    values, scores = [], []
    for index, variant in enumerate(variants):
        where = f"group {group_id!r} variant {index}"
        values.append(_finite_number(variant["measurement"], f"{where} measurement"))
        if not isinstance(variant.get("scores"), dict) or score_key not in variant["scores"]:
            raise ValueError(f"{where} is missing its declared {score_key} score")
        scores.append(_finite_number(variant["scores"][score_key], f"{where} {score_key} score"))
    return values, scores


def verify_scores(scores_doc: dict, manifest_doc: dict) -> dict[str, Any]:
    """Authenticate a cached score artifact against its frozen manifest; return a receipt.

    Every statistic in this module is only as good as the population it is computed on, and a
    score file that silently lost its losing groups still computes. So before any analysis
    filter (``fold``, ``min_variants``) is applied this requires:

    - the manifest verifies (its own checksum), and the score file names that exact manifest;
    - the score schema and fold are the scorer's;
    - the selected population -- manifest groups in the score file's fold -- equals the scored
      groups plus the explicitly excluded ones, with nothing unknown, duplicated, overlapping
      or missing, and every exclusion carrying a legal reason;
    - each scored group has the manifest's target and fold, and every variant is the
      manifest's variant field for field (the scorer copies it and only adds ``scores``);
    - the native score of every variant is finite, and so is the substituted-antigen score
      wherever the manifest declares a control.

    Nothing else is required: ``scoring_mode`` and ``provenance`` are optional (older
    artifacts omit ``scoring_mode`` and mean ``full_span``; raw ``score_manifest`` output has
    no ``provenance``). The numerical helpers below stay usable on synthetic documents; this
    is the gate for real artifacts, applied by :func:`analyze`, the readout comparison and the
    linear-ranker probe.
    """
    for group in manifest_doc.get("groups") or []:
        _declares_control(group)  # a descriptive error before verify_manifest's bare KeyError
    verify_manifest(manifest_doc)
    if scores_doc.get("schema") != SCORES_SCHEMA:
        raise ValueError("unsupported score artifact schema {!r}; expected {!r}".format(
            scores_doc.get("schema"), SCORES_SCHEMA))
    if scores_doc.get("manifest_sha256") != manifest_doc["manifest_sha256"]:
        raise ValueError("the scores were produced from a different manifest than the one "
                         "supplied (manifest digest mismatch)")
    fold = scores_doc.get("fold")
    if fold not in SCORE_FOLDS:
        raise ValueError("score artifact has illegal fold {!r}".format(fold))
    manifest_groups = {group["group_id"]: group for group in manifest_doc["groups"]}
    selected = {gid for gid, group in manifest_groups.items()
                if fold == "all" or group["fold"] == fold}
    scored: set[str] = set()
    for group in scores_doc.get("groups") or []:
        gid = group.get("group_id")
        if gid in scored:
            raise ValueError("duplicate scored group {!r}".format(gid))
        if gid not in selected:
            raise ValueError("group {!r} is scored but is not a manifest group of fold {!r}".format(
                gid, fold))
        scored.add(gid)
        expected = manifest_groups[gid]
        if group.get("target") != expected["target"] or group.get("fold") != expected["fold"]:
            raise ValueError("scored target or fold differs from the manifest for {!r}".format(gid))
        by_hcdr3 = {variant["hcdr3"]: variant for variant in expected["variants"]}
        seen: set[str] = set()
        for index, variant in enumerate(group.get("variants") or []):
            where = "group {!r} variant {}".format(gid, index)
            frozen = by_hcdr3.get(variant.get("hcdr3")) if isinstance(variant, dict) else None
            if frozen is None or variant["hcdr3"] in seen:
                raise ValueError("{} is not a distinct manifest variant".format(where))
            seen.add(variant["hcdr3"])
            if {key: value for key, value in variant.items() if key != "scores"} != frozen:
                raise ValueError("{} differs from the frozen manifest".format(where))
        if seen != set(by_hcdr3):
            raise ValueError("group {!r} does not carry exactly the manifest's variants".format(gid))
        _variant_values(group["variants"], gid, "native")
        if _declares_control(expected):
            _variant_values(group["variants"], gid, "substituted_unmeasured")
    excluded: set[str] = set()
    for entry in scores_doc.get("excluded") or []:
        if not isinstance(entry, dict):
            raise ValueError("malformed exclusion record {!r}".format(entry))
        gid = entry.get("group_id")
        if entry.get("reason") not in CONTEXT_EXCLUSION_REASONS:
            raise ValueError("group {!r} has illegal exclusion reason {!r}".format(
                gid, entry.get("reason")))
        if gid not in selected or gid in scored or gid in excluded:
            raise ValueError("excluded group {!r} is unknown, duplicated, or also scored".format(gid))
        if entry.get("target") != manifest_groups[gid]["target"]:
            raise ValueError("excluded target differs from the manifest for {!r}".format(gid))
        excluded.add(gid)
    missing = sorted(selected - scored - excluded)
    if missing:
        raise ValueError(
            "{} selected group(s) are neither scored nor explicitly excluded, e.g. {}; the score "
            "file does not cover the manifest's {!r} population".format(len(missing), missing[:3], fold))
    return {"fold": fold, "manifest_sha256": manifest_doc["manifest_sha256"],
            "selected_groups": len(selected), "scored_groups": len(scored),
            "context_excluded_groups": len(excluded),
            "context_excluded_targets": sorted({manifest_groups[gid]["target"] for gid in excluded})}


def group_stats(scores_doc: dict, manifest_doc: dict, *, score_key: str = "native",
                min_variants: int = DEFAULT_MIN_VARIANTS, fold: str | None = None,
                verify: bool = True) -> list[GroupStat]:
    """Recompute per-group ranking counts from the cached per-variant scores.

    With ``score_key="native"`` and ``verify=True`` the recomputation is checked
    against the counts the scoring run froze into the artifact. A disagreement
    means the artifact and this code no longer describe the same experiment, so
    it raises instead of silently reporting the newer arithmetic.
    """
    directions = _directions(manifest_doc)
    manifest_groups = {group["group_id"]: group for group in manifest_doc["groups"]}
    stats: list[GroupStat] = []
    seen = set()
    for group in scores_doc["groups"]:
        if fold is not None and group.get("fold") != fold:
            continue
        group_id = group["group_id"]
        if group_id not in directions:
            raise ValueError("group {!r} is scored but absent from the manifest".format(group_id))
        if group_id in seen:
            raise ValueError("duplicate scored group {!r}".format(group_id))
        seen.add(group_id)
        if group["target"] != manifest_groups[group_id]["target"]:
            raise ValueError("scored target differs from the manifest for {!r}".format(group_id))
        variants = group["variants"]
        if len(variants) < min_variants:
            continue
        if score_key == "substituted_unmeasured" and not _declares_control(manifest_groups[group_id]):
            continue
        values, scores = _variant_values(variants, group_id, score_key)
        counts = concordance(values, scores, direction=directions[group_id])
        if verify and score_key == "native":
            cached = group["native_ranking"]
            for key in ("concordant", "discordant", "score_ties",
                        "measurement_ties", "comparable_pairs"):
                if cached.get(key) != counts[key]:
                    raise ValueError(
                        "recomputed {} for group {!r} disagrees with the frozen artifact "
                        "({} vs {}); the cached scores and this code describe different "
                        "experiments".format(key, group_id, counts[key], cached.get(key))
                    )
        if not counts["comparable_pairs"]:
            continue
        stats.append(GroupStat(target=group["target"], group_id=group_id,
                               concordant=counts["concordant"], discordant=counts["discordant"],
                               score_ties=counts["score_ties"],
                               comparable_pairs=counts["comparable_pairs"],
                               n_variants=len(variants)))
    return stats


# --- endpoints -------------------------------------------------------------

def _equal_target_mean(pairs: Sequence[tuple[str, float]]) -> float:
    """Mean over targets of the mean over that target's groups."""
    if not pairs:
        raise ValueError("no groups survive the population filters")
    by_target: dict[str, list[float]] = defaultdict(list)
    for target, value in pairs:
        by_target[target].append(value)
    return fmean([fmean(values) for _, values in sorted(by_target.items())])


def _as_pairs(stats: Iterable[GroupStat]) -> list[tuple[str, float]]:
    return [(s.target, s.concordance) for s in stats]


def equal_group_by_target(stats: Iterable[GroupStat]) -> dict[str, float]:
    """Per target, the unweighted mean of its groups' concordances."""
    by_target: dict[str, list[float]] = defaultdict(list)
    for stat in stats:
        by_target[stat.target].append(stat.concordance)
    return {target: fmean(values) for target, values in sorted(by_target.items())}


def primary_endpoint(stats: Iterable[GroupStat]) -> float:
    """Equal-target, equal-group concordance. Floor 0.5, perfect 1.0."""
    return _equal_target_mean(_as_pairs(stats))


def _stratified_se(by_target: dict[str, list[float]]) -> float | None:
    if not by_target:
        raise ValueError("no groups survive the population filters")
    if any(len(values) < 2 for values in by_target.values()):
        return None
    return math.sqrt(sum(variance(values) / len(values)
                         for values in by_target.values())) / len(by_target)


def _uncertainty_status(by_target):
    singletons = sorted(target for target, values in by_target.items() if len(values) < 2)
    return {"status": "not_estimable" if singletons else "ok",
            "reason": ("across-group uncertainty needs at least two groups in every target; "
                       f"singleton targets: {singletons}" if singletons else None),
            "groups_by_target": {target: len(values) for target, values in sorted(by_target.items())},
            "singleton_targets": singletons, "uncertainty_rule": UNCERTAINTY_RULE,
            "variance_ddof": 1}


def primary_endpoint_se(stats: Iterable[GroupStat]) -> float | None:
    """Across-group sample SE, unavailable when any target stratum is a singleton."""
    by_target: dict[str, list[float]] = defaultdict(list)
    for stat in stats:
        by_target[stat.target].append(stat.concordance)
    return _stratified_se(by_target)


def pair_pooled_by_target(stats: Iterable[GroupStat]) -> dict[str, float]:
    """Pair-pooled concordance within each target. Never pooled across targets."""
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for stat in stats:
        totals[stat.target][0] += stat.concordant + stat.score_ties / 2
        totals[stat.target][1] += stat.comparable_pairs
    return {target: won / total for target, (won, total) in sorted(totals.items()) if total}


def weight_concentration(stats: Iterable[GroupStat]) -> dict[str, dict[str, Any]]:
    """How much of each target's pair mass sits in its largest panels."""
    by_target: dict[str, list[GroupStat]] = defaultdict(list)
    for stat in stats:
        by_target[stat.target].append(stat)
    report = {}
    for target, group in sorted(by_target.items()):
        ordered = sorted(group, key=lambda s: (-s.comparable_pairs, s.group_id))
        total = sum(s.comparable_pairs for s in ordered)
        report[target] = {
            "groups": len(ordered),
            "comparable_pairs": total,
            "largest_group_id": ordered[0].group_id,
            "largest_group_pair_share": ordered[0].comparable_pairs / total,
            "top5_pair_share": sum(s.comparable_pairs for s in ordered[:5]) / total,
            "herfindahl": sum((s.comparable_pairs / total) ** 2 for s in ordered),
            "median_pairs_per_group": sorted(s.comparable_pairs for s in ordered)[len(ordered) // 2],
        }
    return report


def drop_largest_group(stats: Sequence[GroupStat]) -> list[GroupStat]:
    """Every group except each target's largest panel, in the original order."""
    largest = {}
    for stat in stats:
        current = largest.get(stat.target)
        if current is None or stat.comparable_pairs > current.comparable_pairs:
            largest[stat.target] = stat
    dropped = {(s.target, s.group_id) for s in largest.values()}
    return [s for s in stats if (s.target, s.group_id) not in dropped]


# --- inference -------------------------------------------------------------

def _quantile(ordered: Sequence[float], q: float) -> float:
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _bootstrap_pairs(pairs: Sequence[tuple[str, float]], *, n_resamples: int, seed: int,
                     alpha: float) -> dict[str, Any]:
    """Cluster bootstrap over groups, resampling within each target stratum."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and in (0, 1)")
    estimate = _equal_target_mean(pairs)
    rng = random.Random(seed)
    by_target: dict[str, list[float]] = defaultdict(list)
    for target, value in pairs:
        by_target[target].append(value)
    status = _uncertainty_status(by_target)
    base = {"estimate": estimate, "low": None, "high": None,
            "n_groups": len(pairs), "n_resamples": n_resamples, "seed": seed, **status}
    if status["status"] != "ok":
        return base
    strata = [(target, values) for target, values in sorted(by_target.items())]
    draws = []
    for _ in range(n_resamples):
        draws.append(fmean([
            fmean([values[rng.randrange(len(values))] for _ in range(len(values))])
            for _, values in strata
        ]))
    draws.sort()
    return {**base,
            "low": _quantile(draws, alpha / 2), "high": _quantile(draws, 1 - alpha / 2),
            "n_groups": len(pairs), "n_resamples": n_resamples, "seed": seed}


def cluster_bootstrap(stats: Sequence[GroupStat], *, n_resamples: int = 20000, seed: int = 42,
                      alpha: float = 0.05) -> dict[str, Any]:
    """Target-stratified cluster-bootstrap interval for `primary_endpoint`."""
    return _bootstrap_pairs(_as_pairs(stats), n_resamples=n_resamples, seed=seed, alpha=alpha)


def permutation_null(scores_doc: dict, manifest_doc: dict, *, n_permutations: int = 2000,
                     seed: int = 42, score_key: str = "native",
                     min_variants: int = DEFAULT_MIN_VARIANTS, fold: str | None = None,
                     alpha: float = 0.05) -> dict[str, Any]:
    """Empirical null from shuffling scores among variants inside each group.

    Permuting *within* a group preserves that group's size, its measured ties and
    its score multiset, so the null keeps the dependence structure that a
    per-pair coin-flip model would throw away.
    """
    directions = _directions(manifest_doc)
    retained = {(s.target, s.group_id) for s in group_stats(
        scores_doc, manifest_doc, score_key=score_key, min_variants=min_variants,
        fold=fold, verify=False)}
    panels = []
    for group in scores_doc["groups"]:
        if fold is not None and group.get("fold") != fold:
            continue
        if (group["target"], group["group_id"]) not in retained:
            continue
        variants = group["variants"]
        if len(variants) < min_variants:
            continue
        values, scores = _variant_values(variants, group["group_id"], score_key)
        if concordance(values, scores, direction=directions[group["group_id"]])["comparable_pairs"]:
            panels.append((group["target"], values, scores, directions[group["group_id"]]))
    if not panels:
        raise ValueError("no groups survive the population filters")

    observed = _equal_target_mean([
        (target, concordance(values, scores, direction=direction)["concordance"])
        for target, values, scores, direction in panels
    ])
    rng = random.Random(seed)
    draws = []
    for _ in range(n_permutations):
        shuffled = []
        for target, values, scores, direction in panels:
            permuted = list(scores)
            rng.shuffle(permuted)
            shuffled.append((target, concordance(values, permuted, direction=direction)["concordance"]))
        draws.append(_equal_target_mean(shuffled))
    draws.sort()
    extreme = sum(1 for d in draws if abs(d - 0.5) >= abs(observed - 0.5))
    return {"observed": observed, "null_mean": fmean(draws),
            "low": _quantile(draws, alpha / 2), "high": _quantile(draws, 1 - alpha / 2),
            "p_value": (1 + extreme) / (1 + len(draws)),
            "n_permutations": n_permutations, "seed": seed}


def power_simulation(stats: Sequence[GroupStat], *, effect: float = 0.03,
                     n_simulations: int = 2000, seed: int = 42,
                     alpha: float = 0.05) -> dict[str, Any]:
    """Approximate sensitivity of this group population to a `effect`-sized shift off the floor.

    Each group's pairs are simulated as independent draws at ``0.5 + effect``, with the same
    effect in every group, and the equal-target estimate is tested with a Wald z against a
    normal critical value. That is a diagnostic, not a bound, and not the analysis's decision
    rule (the cluster bootstrap). Independent pairs can understate within-group variance when
    pairs within a group are positively dependent, a common effect omits heterogeneity between
    groups, and the normal rule can be poorly calibrated with few groups. No guaranteed
    direction or bound on the rate follows from any of these, and the nominal ``alpha`` is
    uncalibrated.

    A draw whose across-group SE is exactly zero has no z statistic. Every such draw is counted
    in ``zero_se_simulations``. If there is any, ``power`` is withheld (``None``, status
    ``not_estimable``) and only ``conditional_power`` -- the rejection rate over the remaining
    ``usable_simulations`` draws, P(reject | SE > 0) -- is reported. It is not the requested
    power. With no such draw the result is the plain rejection rate and ``conditional_power``
    is ``None``.
    """
    if not 0.0 <= 0.5 + effect <= 1.0:
        raise ValueError("effect must keep the success probability inside [0, 1]")
    if n_simulations < 1:
        raise ValueError("n_simulations must be positive")
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and in (0, 1)")
    rng = random.Random(seed)
    critical = NormalDist().inv_cdf(1 - alpha / 2)
    probability = 0.5 + effect
    sizes = [(s.target, s.comparable_pairs) for s in stats]
    if not sizes:
        raise ValueError("no groups survive the population filters")
    design = defaultdict(list)
    for target, pairs in sizes:
        design[target].append(pairs)
    status = _uncertainty_status(design)
    base = {"effect": effect, "alpha": alpha, "n_groups": len(sizes),
            "n_simulations": n_simulations, "seed": seed, **status,
            "caveat": "approximate sensitivity diagnostic, not a bound and not the bootstrap "
                      "decision rule: pairs are simulated as independent draws with a common "
                      "effect in every group and tested with a Wald z against a normal critical "
                      "value, so the nominal alpha is uncalibrated and no direction or bound on "
                      "the rate is guaranteed"}
    if status["status"] != "ok":
        return {**base, "power": None, "completed_simulations": 0, "zero_se_simulations": 0,
                "usable_simulations": 0, "conditional_power": None}
    rejections = 0
    zero_se = 0
    for _ in range(n_simulations):
        simulated = []
        for target, pairs in sizes:
            if pairs <= _EXACT_BINOMIAL_LIMIT:
                wins = sum(1 for _ in range(pairs) if rng.random() < probability)
            else:  # normal approximation keeps 50k-pair panels tractable
                mean = pairs * probability
                spread = math.sqrt(pairs * probability * (1 - probability))
                wins = min(pairs, max(0, int(round(rng.gauss(mean, spread)))))
            simulated.append((target, wins / pairs))
        estimate = _equal_target_mean(simulated)
        by_target: dict[str, list[float]] = defaultdict(list)
        for target, value in simulated:
            by_target[target].append(value)
        error = _stratified_se(by_target)
        if error == 0:
            # Exact: ``variance`` of identical floats is 0.0, and unequal simulated concordances
            # differ by far more than rounding, so a positive SE cannot underflow to this.
            zero_se += 1
        elif abs(estimate - 0.5) > critical * error:
            rejections += 1
    usable = n_simulations - zero_se
    draws = {"completed_simulations": n_simulations, "zero_se_simulations": zero_se,
             "usable_simulations": usable}
    if zero_se == 0:
        return {**base, "power": rejections / n_simulations, **draws, "conditional_power": None}
    return {**base, "power": None, "status": "not_estimable",
            "reason": (f"{zero_se} of {n_simulations} draws had zero across-group SE; "
                       "conditional_power is P(reject | SE>0), not the requested power"),
            **draws, "conditional_power": rejections / usable if usable else None}


def paired_contrast(stats_a: Sequence[GroupStat], stats_b: Sequence[GroupStat], *,
                    n_resamples: int = 20000, seed: int = 42,
                    alpha: float = 0.05) -> dict[str, Any]:
    """Per-group difference `a - b` on the groups both populations share."""
    lookup = {(s.target, s.group_id): s for s in stats_b}
    differences = [(a.target, a.concordance - lookup[(a.target, a.group_id)].concordance)
                   for a in stats_a if (a.target, a.group_id) in lookup]
    if not differences:
        raise ValueError("the two populations share no groups")
    return _bootstrap_pairs(differences, n_resamples=n_resamples, seed=seed, alpha=alpha)


def analyze(scores_doc: dict, manifest_doc: dict, *, min_variants: int = DEFAULT_MIN_VARIANTS,
            fold: str | None = None, n_resamples: int = 20000, n_permutations: int = 2000,
            n_simulations: int = 2000, effect: float = 0.03, seed: int = 42,
            alpha: float = 0.05) -> dict[str, Any]:
    """Run the whole v2 protocol over a cached scoring run.

    The artifact is authenticated first (:func:`verify_scores`): analysis filters such as
    ``min_variants`` and ``fold`` may shrink the population on purpose, but the score file
    itself must already account for every selected manifest group. The receipt is returned as
    ``scored_population``. The helpers this calls (``group_stats``, ``permutation_null``, the
    endpoints) are mathematical and trust their inputs.
    """
    receipt = verify_scores(scores_doc, manifest_doc)
    native = group_stats(scores_doc, manifest_doc, score_key="native",
                         min_variants=min_variants, fold=fold)
    primary = cluster_bootstrap(native, n_resamples=n_resamples, seed=seed, alpha=alpha)
    controls = control_population(native, manifest_doc)
    substituted = group_stats(scores_doc, manifest_doc, score_key="substituted_unmeasured",
                              min_variants=min_variants, fold=fold, verify=False)
    without_largest = drop_largest_group(native)
    missing_targets = sorted({s.target for s in native} - {s.target for s in without_largest})
    leave_largest = ({"estimate": None, "low": None, "high": None, "status": "not_estimable",
                      "reason": "dropping largest groups removes an entire target",
                      "missing_targets": missing_targets, "n_groups": len(without_largest)}
                     if missing_targets else cluster_bootstrap(
                         without_largest, n_resamples=n_resamples, seed=seed, alpha=alpha))
    expected = {(row["target"], row["group_id"]) for row in controls["included_groups"]}
    if {(s.target, s.group_id) for s in substituted} != expected:
        raise ValueError("rankable control groups differ from the declared matched population")
    contrast = (paired_contrast(native, substituted, n_resamples=n_resamples, seed=seed, alpha=alpha)
                if expected else {"estimate": None, "low": None, "high": None,
                                  "n_groups": 0, "status": "not_available",
                                  "reason": "no retained group has a manifest-declared antigen control"})
    contrast["population"] = controls
    return {
        "protocol": {"primary": "equal-target, equal-group concordance",
                     "secondary": "pair-pooled concordance within target",
                     "floor": 0.5, "min_variants": min_variants, "fold": fold,
                     "seed": seed, "alpha": alpha, "uncertainty_rule": UNCERTAINTY_RULE},
        "population": {"groups": len(native),
                       "comparable_pairs": sum(s.comparable_pairs for s in native),
                       "targets": sorted({s.target for s in native})},
        "scored_population": receipt,
        "primary": primary,
        "primary_se": primary_endpoint_se(native),
        "by_target": {
            "equal_group": equal_group_by_target(native),
            "pair_pooled": pair_pooled_by_target(native),
            "bootstrap": {
                target: cluster_bootstrap([s for s in native if s.target == target],
                                          n_resamples=n_resamples, seed=seed, alpha=alpha)
                for target in sorted({s.target for s in native})
            },
        },
        "weight_concentration": weight_concentration(native),
        "leave_largest_group_out": leave_largest,
        "permutation_null": permutation_null(scores_doc, manifest_doc,
                                             n_permutations=n_permutations, seed=seed,
                                             min_variants=min_variants, fold=fold, alpha=alpha),
        "power": power_simulation(native, effect=effect, n_simulations=n_simulations,
                                  seed=seed, alpha=alpha),
        "native_minus_substituted": contrast,
        "claims": {
            "antigen_correctness_established": False,
            "interpretation": "native-variant ranking on a frozen scoring run; the "
                              "substituted-antigen arm has no measured labels and is an "
                              "input ablation, not a specificity measurement",
        },
    }
