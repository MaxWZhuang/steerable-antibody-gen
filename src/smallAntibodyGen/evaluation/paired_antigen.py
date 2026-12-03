"""
Paired cross-antigen evaluation: does a score differential track a measured one?

Step 2 of the agreed order of work in ``docs/research-followup/MEMO.md`` §4e. The evaluator
is deliberately model-agnostic. It accepts **two scores per variant** -- one per antigen
condition -- from anything: a released affinity regressor, a language-model pseudo-likelihood,
a conditioned policy's per-position readout reduced to a scalar, or a constant. Nothing here
imports a model.

The question it answers, for one antibody background and one antigen pair:

    Does the model's predicted human-versus-mouse difference track the measured difference?

Three rules from the memo review are load-bearing and are enforced here rather than left to
the caller.

**The target-wide shift is removed before anything is asked of a variant.** Nearly every
variant in the reference cohort binds one antigen more tightly than the other, so the raw
differential is dominated by an offset carrying no variant-specific information. A model can
reproduce that offset while knowing nothing about any variant.

**Sensitivity is a screen, never a criterion.** ``sensitivity`` reports whether a model's
differential varies with the variant at all. Clearing it licenses nothing about usefulness;
a mechanism can move its output further than another and be confidently wrong. Agreement with
measurement is the criterion, and it is a separate field.

**Flat arms stay in the output.** An antigen-blind arm has a constant differential by
construction, and a real arm can come out constant too. Rank correlation on a constant vector
is undefined, not zero. Undefined statistics are returned as ``None`` beside an explicit
``undefined_reason``, never as 0.0 and never by dropping the row -- those baselines are the
reference the whole comparison is read against.

**A spread is information only if it exceeds the rounding of the values that produced it.** A
model that adds one constant to every score still shows a spread in ``B - A`` once the sums are
rounded to float32, and a rank statistic computed from that spread is a statement about
rounding. Whether a spread is rounding is a property of the format the scores were last rounded
to, which the caller must document (``score_precision``): widening to float64 or round-tripping
through JSON does not recover it. At a documented precision every stored value carries an
exact rounding interval (:mod:`.rounding`), and a cohort whose differentials all fit one common
offset is reported as **unresolved at that precision**: the observed spread is kept, and no
rank statistic, permutation p-value, bootstrap interval or spread ratio is computed from it. At
an undocumented precision the values are reported descriptively and labelled
``precision_unknown``; that is never a confirmatory result.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from .contrasts import concordance
from .rounding import FORMATS, OFFSET_MODELS, common_offset, rounding_interval

# /2: ``is_constant`` now means a raw constant only, a spread within rounding is reported as
# ``unresolved_at_precision`` with the spread retained, and every report carries its provenance.
SCHEMA = "paired-antigen-evaluation/2"

DEFAULT_PERMUTATIONS = 10_000
DEFAULT_BOOTSTRAP = 10_000
DEFAULT_SEED = 20260910


class SequencePairScorer(Protocol):
    """Anything that turns one (binder, antigen) pair into one scalar.

    Deliberately minimal: a scorer needs no residue head, no sampling interface, and no
    structural input. A policy with a per-position head participates by reducing its readout
    to a scalar, and must say in ``score_semantics`` how it did so.
    """

    def score(self, binder_sequence: str, antigen_sequence: str) -> float: ...


@dataclass(frozen=True)
class PairedMeasurement:
    """One variant's measured pair. ``delta`` follows the manifest's stated direction."""

    variant: str
    measured_a: float
    measured_b: float
    delta: float
    paired_standard_error: float | None = None
    exploratory: bool = False


def measurements_from_manifest(payload: Mapping[str, Any]) -> list[PairedMeasurement]:
    """Read the cohort manifest written by ``scripts/reproduce_ym0693_cohort.py``."""
    if payload.get("schema") != "ym0693-paired-cohort/1":
        raise ValueError(f"unexpected manifest schema {payload.get('schema')!r}")
    return [
        PairedMeasurement(
            variant=row["variant"],
            measured_a=row["affinity_human"],
            measured_b=row["affinity_mouse"],
            delta=row["delta_mouse_minus_human"],
            paired_standard_error=row.get("paired_standard_error"),
            exploratory=bool(row.get("exploratory_subset", False)),
        )
        for row in payload["variants"]
    ]


def manifest_conventions(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The conventions a cohort manifest declares, as keyword arguments for ``evaluate_arm``.

    The manifest names its differential ``delta_mouse_minus_human``, which fixes the antigen
    order, and states the unit and direction of the measurement. Precision is not recorded by the
    manifest, so it stays ``None`` (unknown) here: only the owner of the run can document it.
    """
    if payload.get("schema") != "ym0693-paired-cohort/1":
        raise ValueError(f"unexpected manifest schema {payload.get('schema')!r}")
    measurement = payload.get("measurement") or {}
    stated = measurement.get("direction")
    directions = {"lower is tighter": "lower_is_tighter", "higher is tighter": "higher_is_tighter"}
    if stated is not None and stated not in directions:
        raise ValueError(f"unrecognised measurement direction {stated!r}")
    conventions: dict[str, Any] = {"assay_antigen_order": ("human", "mouse"),
                                   "assay_units": measurement.get("units"), "assay_precision": None}
    if stated is not None:
        conventions["assay_direction"] = directions[stated]
    return conventions


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Spearman rho, or None when either vector is constant.

    Returning None rather than 0.0 or NaN is the point: a constant vector has no ranking, so
    the statistic is undefined, and an undefined statistic rendered as zero is indistinguishable
    from a measured null.
    """
    if (len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.ptp(x) == 0 or np.ptp(y) == 0):
        return None
    from scipy.stats import rankdata

    rx, ry = rankdata(x), rankdata(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _permutation_p(x: np.ndarray, y: np.ndarray, observed: float, *, n: int, rng: np.random.Generator) -> float | None:
    """Two-sided permutation p for the rank association, shuffling the paired unit."""
    if (n == 0 or observed is None or not np.isfinite(observed) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or np.ptp(x) == 0 or np.ptp(y) == 0):
        return None
    from scipy.stats import rankdata

    rx, ry = rankdata(x), rankdata(y)
    target = abs(float(np.corrcoef(rx, ry)[0, 1]))
    hits = 0
    for _ in range(n):
        if abs(float(np.corrcoef(rng.permutation(rx), ry)[0, 1])) >= target:
            hits += 1
    # Add-one correction: with a finite number of permutations a p of exactly zero is not
    # attainable evidence, only an unresolved upper bound.
    return float((hits + 1) / (n + 1))


PRECISIONS = ("unknown", *FORMATS)
DIRECTIONS = ("lower_is_tighter", "higher_is_tighter")
# Two assay measurements are two independent observations, each stored on its own.
ASSAY_OFFSET_MODEL = "separately_rounded"
# Historical absolute tolerance for calling two predicted differences a tie in ``concordance``.
# It is a blanket rule, so it is kept only where the precision is undocumented.
UNDOCUMENTED_SCORE_TIE_TOLERANCE = 1e-8

CONSTANT = "constant"                          # raw spread is exactly zero
UNRESOLVED = "unresolved_at_precision"         # spread fits one offset at the documented precision
RESOLVED = "resolved"                          # spread exceeds what that rounding can explain
PRECISION_UNKNOWN = "precision_unknown"        # no documented precision: descriptive only
OPERANDS_INCONSISTENT = "operands_inconsistent"  # stored differences disagree with their own operands


def _precision(value: str | None, name: str) -> str:
    if value is None:
        return "unknown"
    if value not in PRECISIONS:
        raise ValueError(f"{name} must be None or one of {PRECISIONS}, got {value!r}")
    return value


def _status_under_each_precision(a: np.ndarray, b: np.ndarray, offset_model: str) -> dict[str, str]:
    """What a spread of unknown provenance would be, were it rounded at each supported precision.

    A labelled sensitivity analysis, never a result: it shows how much the inference depends on a
    fact the caller has not documented. A format that cannot represent the stored values at all
    is reported as such rather than guessed around.
    """
    out: dict[str, str] = {}
    for fmt in FORMATS:
        try:
            offsets = common_offset(a.tolist(), b.tolist(), fmt=fmt, offset_model=offset_model)
        except ValueError:
            out[fmt] = "not_representable"
            continue
        out[fmt] = RESOLVED if offsets is None else UNRESOLVED
    return out


def _operand_conflicts(a: np.ndarray, b: np.ndarray, delta: np.ndarray, precision: str) -> np.ndarray:
    """Which recorded differences are NOT the difference of their own stored operands.

    The oracle is exact. A recorded ``delta`` is consistent with ``a`` and ``b`` when the exact
    rational difference ``b - a`` rounds to it:

    * in binary64, which is the stored widened subtraction ``b - a`` (IEEE subtraction is
      correctly rounded, so equality with it IS membership in delta's binary64 rounding
      interval, ties included), or
    * in the declared format, when ``delta`` is a value of that format and the exact difference
      lies in its rounding interval (a delta that was rounded to the declared precision).

    Nothing is tolerance-based: a difference one binary64 step off is a conflict. A conflict means
    one of the three stored values is wrong, and nothing here can tell which.
    """
    with np.errstate(all="ignore"):
        conflicts = ~((b - a) == delta)
    if precision not in ("unknown", "fp64") and bool(conflicts.any()):
        for i in np.flatnonzero(conflicts):
            try:
                interval = rounding_interval(float(delta[i]), precision)
            except ValueError:
                continue                     # not a value of the declared format: stays a conflict
            if interval.contains(Fraction(float(b[i])) - Fraction(float(a[i]))):
                conflicts[i] = False
    return conflicts


def _require_representable(a: np.ndarray, b: np.ndarray, *, precision: str, side: str) -> None:
    """At a declared precision, every stored operand must be a value of that format.

    Asked of EVERY row and BEFORE any verdict about the spread: a constant (or one-row) cohort
    gets no early exit, because a declaration that does not describe the stored values is wrong
    whether or not the values happen to vary. ``0.1`` held in a Python float is not an fp32 value.
    """
    if precision in ("unknown", "fp64"):
        return
    for name, values in (("first operand", a), ("second operand", b)):
        for index, value in enumerate(values):
            try:
                rounding_interval(float(value), precision)
            except ValueError as exc:
                raise ValueError(f"{side} were declared as {precision}, but the {name} of row "
                                 f"{index} is not such a value: {exc}") from exc


def _resolve_differential(
    a: np.ndarray, b: np.ndarray, delta: np.ndarray, *, precision: str, offset_model: str, side: str,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Say whether the spread of ``delta`` is information, rounding, or of unknown provenance.

    ``a`` and ``b`` are the stored operands and ``delta`` the stored differential. A differential
    that conflicts with its own operands is reported as such FIRST, at any precision and whatever
    its spread: a flat recorded delta over varying operands is not a constant, it is a record that
    disagrees with itself. Otherwise the decision uses only the raw spread and, at a documented
    precision, whether one offset fits every pair. It never replaces ``delta``: the observed values
    stay available whatever the verdict.
    """
    n = int(len(delta))
    spread = float(np.ptp(delta)) if n else 0.0
    record: dict[str, Any] = {
        "status": None, "precision": precision, "n": n, "observed_spread": spread,
        "offset_model": None if precision == "unknown" else offset_model, "common_offset": None,
    }
    _require_representable(a, b, precision=precision, side=side)
    conflicts = _operand_conflicts(a, b, delta, precision)
    if bool(conflicts.any()):
        positions = np.flatnonzero(conflicts)
        names = [str(labels[i]) if labels is not None else int(i) for i in positions[:5]]
        return {**record, "status": OPERANDS_INCONSISTENT, "conflicting": int(conflicts.sum()),
                "max_abs_conflict": float(np.max(np.abs((b - a) - delta))),
                "conflicting_variants": names}
    if spread == 0.0:
        return {**record, "status": CONSTANT}
    if precision == "unknown":
        return {**record, "status": PRECISION_UNKNOWN,
                "if_precision_were": _status_under_each_precision(a, b, offset_model)}
    try:
        offsets = common_offset(a.tolist(), b.tolist(), fmt=precision, offset_model=offset_model)
    except ValueError as exc:
        raise ValueError(f"{side} were declared as {precision}, but {exc}") from exc
    if offsets is None:
        return {**record, "status": RESOLVED}
    return {**record, "status": UNRESOLVED, "common_offset": offsets.as_report()}


def _unresolved_text(side: str, resolution: Mapping[str, Any]) -> str:
    return (f"{side} differential is unresolved at {resolution['precision']}: its observed spread of "
            f"{resolution['observed_spread']:.3g} fits one constant offset under the "
            f"{resolution['offset_model']} rounding model, so it carries no variant-specific information")


def _inconsistent_text(side: str, resolution: Mapping[str, Any]) -> str:
    return (f"{side} differential conflicts with its own operands in {resolution['conflicting']} of "
            f"{resolution['n']} variants (largest disagreement {resolution['max_abs_conflict']:.3g}, "
            f"e.g. {resolution['conflicting_variants']}); one of the stored values is wrong and "
            "no inference is drawn from any of them")


def _conflicted(*resolutions: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return next((r for r in resolutions if r["status"] == OPERANDS_INCONSISTENT), None)


def _observed_undefined_reason(
    predicted: np.ndarray, measured: np.ndarray,
    predicted_resolution: Mapping[str, Any], measured_resolution: Mapping[str, Any],
) -> str | None:
    """Why the observed Spearman rho is undefined for this cohort, or ``None`` when it is defined."""
    if not (np.isfinite(predicted).all() and np.isfinite(measured).all()):
        return "non-finite differential"
    if predicted_resolution["status"] == OPERANDS_INCONSISTENT:
        return _inconsistent_text("predicted", predicted_resolution)
    if measured_resolution["status"] == OPERANDS_INCONSISTENT:
        return _inconsistent_text("measured", measured_resolution)
    if predicted_resolution["status"] == CONSTANT:
        return "predicted differential is constant across variants"
    if predicted_resolution["status"] == UNRESOLVED:
        return _unresolved_text("predicted", predicted_resolution)
    if measured_resolution["status"] == CONSTANT:
        return "measured differential is constant across variants"
    if measured_resolution["status"] == UNRESOLVED:
        return _unresolved_text("measured", measured_resolution)
    if len(predicted) < 3:
        return "fewer than 3 variants: a rank correlation is undefined"
    return None


def _spread_ratio(
    predicted: np.ndarray, measured: np.ndarray,
    predicted_resolution: Mapping[str, Any], measured_resolution: Mapping[str, Any],
) -> tuple[float | None, str | None]:
    """Predicted over measured spread, with the reason when it has no value.

    An unresolved or constant measured denominator gives no ratio. A truly zero predicted spread
    against a resolved positive measured spread is a ratio of zero. A predicted spread that is
    merely unresolved is not zero, and is not a spread either, so it gives no ratio.
    """
    for side, resolution in (("predicted", predicted_resolution), ("measured", measured_resolution)):
        if resolution["status"] == OPERANDS_INCONSISTENT:
            return None, _inconsistent_text(side, resolution)
    if measured_resolution["status"] == CONSTANT:
        return None, "measured differential is constant across variants"
    if measured_resolution["status"] == UNRESOLVED:
        return None, _unresolved_text("measured", measured_resolution)
    if predicted_resolution["status"] == CONSTANT:
        return 0.0, None
    if predicted_resolution["status"] == UNRESOLVED:
        return None, _unresolved_text("predicted", predicted_resolution)
    return float(np.std(predicted) / np.std(measured)), None


def _inference_status(rho: float | None, predicted_resolution: Mapping[str, Any],
                      measured_resolution: Mapping[str, Any]) -> str:
    """Whether a defined statistic may be read confirmatorily.

    The resolved/unresolved distinction depends on documented precision on BOTH sides, so a
    statistic computed while either is unknown is descriptive however it looks.
    """
    if rho is None:
        return "undefined"
    if "unknown" in (predicted_resolution["precision"], measured_resolution["precision"]):
        return "descriptive_precision_unknown"
    return "documented_precision"


def _bootstrap_interval(
    x: np.ndarray, y: np.ndarray, *, n: int, rng: np.random.Generator,
    undefined_reason: str | None, level: float = 0.95,
) -> dict[str, Any]:
    """Percentile bootstrap of Spearman rho over resampled variants, with every draw accounted for.

    A resample of a small cohort can be constant (or all one value) so its rho is undefined.
    Quantiles of the *surviving* draws are the distribution of rho **conditional on being
    defined**, not an interval for the resampling law that was asked for, so they are never the
    primary interval: ``interval`` is set only when all ``n`` draws were defined, and otherwise
    the survivors appear as ``conditional_interval`` beside the counts. Draw order and RNG use
    are unchanged (and nothing is drawn when the observed rho is itself undefined).
    """
    base: dict[str, Any] = {"requested_draws": int(n), "usable_draws": 0, "undefined_draws": 0,
                            "defined_fraction": None, "status": "observed_undefined",
                            "reason": None, "interval": None, "conditional_interval": None}
    if undefined_reason is not None:
        return {**base, "reason": undefined_reason}
    values: list[float] = []
    size = len(x)
    for _ in range(n):
        idx = rng.integers(0, size, size)
        rho = _spearman(x[idx], y[idx])
        if rho is not None and not np.isnan(rho):
            values.append(rho)
    usable = len(values)
    undefined = n - usable
    tail = (1.0 - level) / 2.0
    survivors = (
        (float(np.quantile(values, tail)), float(np.quantile(values, 1.0 - tail))) if values else None
    )
    reason: str | None = None
    if n == 0:
        status, reason = "no_defined_draws", "no bootstrap draws were requested"
    elif not values:
        status, reason = "no_defined_draws", f"all {n} bootstrap draws have an undefined correlation"
    elif undefined:
        status = "undefined_draws"
        reason = (f"{undefined} of {n} bootstrap draws have an undefined correlation; the "
                  "conditional interval describes the defined draws only and is not a "
                  "95% interval for the resampling law")
    else:
        status = "ok"
    return {**base, "usable_draws": usable, "undefined_draws": undefined,
            "defined_fraction": usable / n if n else None, "status": status, "reason": reason,
            "interval": survivors if status == "ok" else None,
            "conditional_interval": survivors if status == "undefined_draws" else None}


def _antigen_order_swap(score_order: Sequence[str] | None, assay_order: Sequence[str] | None) -> tuple[bool, str]:
    """Whether the assay columns must be swapped (and its differential negated) to match the scores.

    Undeclared on both sides keeps the historical contract: both follow the manifest. Declaring
    one side only is refused, since a convention that is half stated cannot be checked.
    """
    if score_order is None and assay_order is None:
        return False, "undeclared: both sides follow the manifest's order"
    if score_order is None or assay_order is None:
        raise ValueError("declare the antigen order for both scores and assay values, or for neither")
    scores, assay = tuple(score_order), tuple(assay_order)
    for name, order in (("score", scores), ("assay", assay)):
        if len(order) != 2 or len(set(order)) != 2:
            raise ValueError(f"{name} antigen order must name two distinct antigens, got {order!r}")
    if scores == assay:
        return False, "declared identical"
    if scores == assay[::-1]:
        return True, "assay order reversed to the score order; its differential was negated"
    raise ValueError(f"score antigens {scores} and assay antigens {assay} are not the same pair")


def evaluate_arm(
    *,
    arm: str,
    measurements: Sequence[PairedMeasurement],
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    score_semantics: str,
    score_direction: str = "lower_is_tighter",
    permutations: int = DEFAULT_PERMUTATIONS,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    score_precision: str | None = None,
    assay_precision: str | None = None,
    offset_model: str = "separately_rounded",
    score_units: str | None = None,
    assay_units: str | None = None,
    assay_direction: str = "lower_is_tighter",
    score_antigen_order: Sequence[str] | None = None,
    assay_antigen_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one arm's paired scores against the measured differential.

    ``scores_a`` / ``scores_b`` map variant to that model's scalar under antigen condition A
    and B, in the same order the manifest defines ``delta``. Every variant in ``measurements``
    must be present in both; a partial arm is a different cohort and is refused rather than
    silently reduced, because a shrinking denominator across arms makes them incomparable.

    Conventions are declared separately for the scores and the assay values, and the whole
    cohort is normalised to ``lower_is_tighter`` before anything is ranked:

    ``score_direction`` / ``assay_direction``: which way is tighter binding.
    ``score_antigen_order`` / ``assay_antigen_order``: (first, second) antigens, with the
        differential being second minus first. Declare both or neither; a reversed assay order is
        converted on the whole vector, so it also holds on a varying differential. A flat control
        cannot establish a direction, so nothing is ever inferred from one.
    ``score_precision`` / ``assay_precision``: the format each side was last rounded to
        (``fp16``, ``bf16``, ``fp32``, ``fp64``), or ``None`` for "unknown", which is the
        historical default. Widening a tensor or reading JSON does not recover it.
    ``offset_model``: whether A was the exact stored input to an addition
        (``exact_a_plus_offset``) or both scores were rounded separately
        (``separately_rounded``, the wider and more conservative of the two). The assay pair is
        always two separate observations.

    The original scores, measured differences and variant IDs are returned unchanged under
    ``observations``; no verdict replaces them.
    """
    missing = [m.variant for m in measurements if m.variant not in scores_a or m.variant not in scores_b]
    if missing:
        raise ValueError(
            f"arm {arm!r} is missing scores for {len(missing)} variant(s), e.g. {missing[:3]}; "
            "score every variant in the cohort or build a smaller cohort explicitly"
        )
    if score_direction not in DIRECTIONS:
        raise ValueError("score_direction must be 'lower_is_tighter' or 'higher_is_tighter'")
    if assay_direction not in DIRECTIONS:
        raise ValueError("assay_direction must be 'lower_is_tighter' or 'higher_is_tighter'")
    if offset_model not in OFFSET_MODELS:
        raise ValueError(f"offset_model must be one of {OFFSET_MODELS}")
    score_precision = _precision(score_precision, "score_precision")
    assay_precision = _precision(assay_precision, "assay_precision")
    if permutations < 0 or bootstrap < 0:
        raise ValueError("Resampling counts must be nonnegative")
    swap_assay, order_note = _antigen_order_swap(score_antigen_order, assay_antigen_order)

    variants = [m.variant for m in measurements]
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("paired evaluation requires a nonempty cohort with unique variant IDs")
    recorded_delta = np.array([m.delta for m in measurements], dtype=float)
    recorded_a = np.array([m.measured_a for m in measurements], dtype=float)
    recorded_b = np.array([m.measured_b for m in measurements], dtype=float)
    stored_a = np.array([float(scores_a[v]) for v in variants], dtype=float)
    stored_b = np.array([float(scores_b[v]) for v in variants], dtype=float)
    if not all(np.isfinite(vector).all() for vector in
               (stored_a, stored_b, stored_b - stored_a, recorded_a, recorded_b, recorded_delta)):
        raise ValueError(f"arm {arm!r} requires finite scores, measurements and differentials")

    # Normalise the whole cohort to lower-is-tighter, in the scores' antigen order, BEFORE any
    # resolution or ranking. Negation and swapping are exact in floating point, so the rounding
    # intervals of the normalised values are those of the stored ones.
    a, b = (-stored_a, -stored_b) if score_direction == "higher_is_tighter" else (stored_a, stored_b)
    measured_a, measured_b, measured_delta = recorded_a, recorded_b, recorded_delta
    if swap_assay:
        measured_a, measured_b, measured_delta = recorded_b, recorded_a, -recorded_delta
    if assay_direction == "higher_is_tighter":
        measured_a, measured_b, measured_delta = -measured_a, -measured_b, -measured_delta
    predicted_delta = b - a

    predicted_resolution = _resolve_differential(
        a, b, predicted_delta, precision=score_precision, offset_model=offset_model, side="scores",
        labels=variants)
    measured_resolution = _resolve_differential(
        measured_a, measured_b, measured_delta, precision=assay_precision,
        offset_model=ASSAY_OFFSET_MODEL, side="assay values", labels=variants)

    rng = np.random.default_rng(seed)
    is_constant = predicted_resolution["status"] == CONSTANT
    undefined_reason = _observed_undefined_reason(
        predicted_delta, measured_delta, predicted_resolution, measured_resolution)

    rho = None if undefined_reason is not None else _spearman(predicted_delta, measured_delta)
    permutation_p = (
        None if rho is None
        else _permutation_p(predicted_delta, measured_delta, rho, n=permutations, rng=rng)
    )
    # After the permutation test, exactly as before: both consume the one seeded generator.
    boot = _bootstrap_interval(predicted_delta, measured_delta, n=bootstrap, rng=rng,
                               undefined_reason=undefined_reason)
    ratio, ratio_reason = _spread_ratio(predicted_delta, measured_delta, predicted_resolution,
                                        measured_resolution)
    # concordance() returns its full decomposition (wins/losses/ties/measured ties), which is the
    # point of using it here -- a bare agreement fraction hides how many pairs were excluded as
    # measured ties. "higher" means a larger measured delta should get a larger predicted delta,
    # which holds after the normalisation above. A spread that is only rounding has no ordering to
    # agree with, and a documented precision makes the historical 1e-8 absolute tie band a
    # second, unjustified blanket rule, so it applies only where the precision is unknown.
    concordance_result = None
    if (_conflicted(predicted_resolution, measured_resolution) is None
            and predicted_resolution["status"] not in (CONSTANT, UNRESOLVED)
            and measured_resolution["status"] != UNRESOLVED):
        tolerance = (UNDOCUMENTED_SCORE_TIE_TOLERANCE if predicted_resolution["precision"] == "unknown"
                     else 0.0)
        concordance_result = {
            **concordance(list(measured_delta), list(predicted_delta), direction="higher",
                          score_tolerance=tolerance),
            "score_tie_tolerance": tolerance,
        }
    result_primary: dict[str, Any] = {
        "n": len(variants),
        "spearman_rho": rho,
        "permutation_p": permutation_p,
        # Null unless EVERY bootstrap draw was defined; the draw accounting (and, if some draws
        # were undefined, an explicitly conditional interval) is in ``bootstrap``.
        "bootstrap_ci_95": boot["interval"],
        "bootstrap": {key: value for key, value in boot.items() if key != "interval"},
        "sd_ratio": ratio,
        "sd_ratio_undefined_reason": ratio_reason,
        "concordance": concordance_result,
        "undefined_reason": undefined_reason,
        "resolution": {"predicted": predicted_resolution, "measured": measured_resolution},
        "inference_status": _inference_status(rho, predicted_resolution, measured_resolution),
    }

    # The exploratory subset is its own cohort: the same rule, applied after slicing the operands,
    # because a subset can be flat or within rounding while the full cohort is not.
    exploratory_idx = [i for i, m in enumerate(measurements) if m.exploratory]
    exploratory_claim_limit = (
        "Selected on the outcome variable, so it inflates apparent agreement. Secondary to "
        "the full-cohort result above, never the headline."
    )
    if exploratory_idx:
        ex = np.array(exploratory_idx)
        ex_pred, ex_meas = predicted_delta[ex], measured_delta[ex]
        ex_labels = [variants[i] for i in exploratory_idx]
        ex_pred_res = _resolve_differential(
            a[ex], b[ex], ex_pred, precision=score_precision, offset_model=offset_model, side="scores",
            labels=ex_labels)
        ex_meas_res = _resolve_differential(
            measured_a[ex], measured_b[ex], ex_meas, precision=assay_precision,
            offset_model=ASSAY_OFFSET_MODEL, side="assay values", labels=ex_labels)
        ex_reason = _observed_undefined_reason(ex_pred, ex_meas, ex_pred_res, ex_meas_res)
        ex_rho = None if ex_reason is not None else _spearman(ex_pred, ex_meas)
        ex_ratio, ex_ratio_reason = _spread_ratio(ex_pred, ex_meas, ex_pred_res, ex_meas_res)
        result_exploratory: dict[str, Any] = {
            "n": len(exploratory_idx),
            "spearman_rho": ex_rho,
            "sd_ratio": ex_ratio,
            "sd_ratio_undefined_reason": ex_ratio_reason,
            "undefined_reason": ex_reason,
            "resolution": {"predicted": ex_pred_res, "measured": ex_meas_res},
            "inference_status": _inference_status(ex_rho, ex_pred_res, ex_meas_res),
            "claim_limit": exploratory_claim_limit,
        }
    else:
        result_exploratory = {
            "n": 0,
            "spearman_rho": None,
            "sd_ratio": None,
            "undefined_reason": "no variants flagged exploratory",
            "inference_status": "undefined",
            "claim_limit": exploratory_claim_limit,
        }

    conflict = _conflicted(predicted_resolution, measured_resolution)
    within = {
        # A conflict means one of a, b and the recorded differential is wrong and cannot be told
        # apart; the within-condition correlations read the same recorded operands, so they stop too.
        "condition_a": None if conflict is not None else _spearman(a, measured_a),
        "condition_b": None if conflict is not None else _spearman(b, measured_b),
        "undefined_reason": (None if conflict is None else
                             "recorded operands conflict with the recorded differential; see "
                             "agreement_primary.undefined_reason"),
        "orientation": "scores oriented to lower-is-tighter measurements; positive means agreement",
        "note": (
            "Reported beside the differential, never as a gate on it. A model with no usable "
            "within-condition ranking makes a null differential ambiguous between 'no antigen "
            "conditioning' and 'no usable signal at all'."
        ),
    }

    return {
        "schema": SCHEMA,
        "arm": arm,
        "score_semantics": score_semantics,
        "score_direction": score_direction,
        "provenance": {
            "scores": {"direction": score_direction, "units": score_units, "precision": score_precision,
                       "offset_model": offset_model,
                       "antigen_order": None if score_antigen_order is None else list(score_antigen_order)},
            "assay": {"direction": assay_direction, "units": assay_units, "precision": assay_precision,
                      "offset_model": ASSAY_OFFSET_MODEL,
                      "antigen_order": None if assay_antigen_order is None else list(assay_antigen_order)},
            "antigen_order": order_note,
            "differential": "second antigen minus first, lower is tighter, after normalisation",
        },
        "observations": {
            "variants": variants,
            "scores_a": stored_a.tolist(),
            "scores_b": stored_b.tolist(),
            "predicted_delta_as_scored": (stored_b - stored_a).tolist(),
            "measured_a": recorded_a.tolist(),
            "measured_b": recorded_b.tolist(),
            "measured_delta_as_recorded": recorded_delta.tolist(),
        },
        "sensitivity": {
            # The observed spread is kept even when it is only rounding; ``resolution`` says so.
            "sd_predicted_delta": 0.0 if is_constant else float(np.std(predicted_delta)),
            "is_constant": is_constant,
            "resolution": predicted_resolution["status"],
            "variation_unresolved": predicted_resolution["status"] == UNRESOLVED,
            "claim_limit": (
                "A screen, not a criterion. It reports rung (a) only: whether the model's output "
                "varies with the variant. A larger value does not make an arm better."
            ),
        },
        "agreement_primary": result_primary,
        "agreement_exploratory": result_exploratory,
        "within_condition": within,
        "seed": seed,
    }


def precision_sensitivity(
    *, precisions: Sequence[str] = ("fp16", "bf16", "fp32", "fp64"), **kwargs: Any
) -> dict[str, Any]:
    """Re-run one evaluation under each assumed score precision, as a labelled sensitivity analysis.

    For historical records whose precision was never documented. Each assumption is a hypothesis
    about the past, so the output says so and withholds a headline: it shows whether the
    conclusion depends on the unknown, and a confirmatory reading still needs the documented
    precision. An assumption that cannot represent the stored values is reported as such.
    """
    if kwargs.get("score_precision") is not None:
        raise ValueError("a sensitivity analysis over precisions needs score_precision left undeclared")
    rows: dict[str, Any] = {}
    for fmt in precisions:
        try:
            result = evaluate_arm(**kwargs, score_precision=fmt)
        except ValueError as exc:
            if "were declared as" not in str(exc):
                raise
            rows[fmt] = {"status": "not_representable", "reason": str(exc)}
            continue
        primary = result["agreement_primary"]
        rows[fmt] = {"status": result["sensitivity"]["resolution"],
                     "spearman_rho": primary["spearman_rho"],
                     "permutation_p": primary["permutation_p"],
                     "undefined_reason": primary["undefined_reason"]}
    return {
        "label": "sensitivity analysis over assumed score precisions; not a result",
        "assumed": rows,
        "claim_limit": "Each row assumes a precision that was not documented. Do not interpret any "
                       "row confirmatorily; document the precision and re-run.",
    }


def sensitivity_screen(
    arm_result: Mapping[str, Any], null_sds: Sequence[float], *, quantile: float = 0.95
) -> dict[str, Any]:
    """Compare an arm's differential spread against decoy arms.

    ``null_sds`` are ``sensitivity.sd_predicted_delta`` values from composition-matched decoy
    runs. Passing means the arm's differential varies more with the variant than under decoys.

    It does **not** mean the model read the antigen. Decoy controls narrow that gap; they do
    not close it, and no result here should be described as separating antigen-reading from
    generic perturbation.

    An arm whose spread is unresolved at its documented precision is refused: that spread is
    rounding, so its size says nothing about whether the output varies with the variant.
    """
    if arm_result["sensitivity"].get("variation_unresolved"):
        return {"passes": None,
                "undefined_reason": "the arm's spread is unresolved at its documented precision; "
                                    "it is rounding, not variation with the variant"}
    if len(null_sds) == 0:
        return {"passes": None, "undefined_reason": "no decoy runs supplied"}
    decoys = np.asarray(null_sds, dtype=float)
    observed = float(arm_result["sensitivity"]["sd_predicted_delta"])
    if not np.isfinite(observed) or not np.isfinite(decoys).all():
        raise ValueError("Sensitivity comparisons require finite observed and decoy spreads")
    threshold = float(np.quantile(decoys, quantile))
    return {
        "observed_sd": observed,
        "decoy_threshold": threshold,
        "n_decoys": len(null_sds),
        "passes": bool(observed > threshold),
        "claim_limit": (
            "Clearing this screen establishes rung (a) for this cohort. It licenses nothing about "
            "agreement with measurement, and does not identify the mechanism."
        ),
    }


def _cohort(result: Mapping[str, Any]) -> dict[str, Any]:
    """What an arm was measured against, in a canonical frame.

    Candidate IDs and the recorded measured values, brought to ONE convention before comparison:
    lower-is-tighter (negation is exact) and, when the antigen order was declared, the antigens in
    alphabetical order (swapping the operands and negating the differential is exact). Two tables
    that state the same measurements under explicitly equivalent conventions therefore have the
    same cohort; a changed ID, a changed value or a different unit does not.
    """
    arm = result.get("arm")
    observations = result.get("observations")
    assay = (result.get("provenance") or {}).get("assay")
    if not observations or "variants" not in observations or not isinstance(assay, Mapping):
        raise ValueError(f"arm {arm!r} carries no observations or assay provenance, so its cohort "
                         "cannot be verified; re-run it through evaluate_arm")
    sign = -1.0 if assay.get("direction") == "higher_is_tighter" else 1.0
    order = None if assay.get("antigen_order") is None else tuple(assay["antigen_order"])
    swap = order is not None and order != tuple(sorted(order))
    measured = {}
    for variant, a, b, delta in zip(observations["variants"], observations["measured_a"],
                                    observations["measured_b"],
                                    observations["measured_delta_as_recorded"]):
        a, b, delta = sign * a, sign * b, sign * delta
        measured[variant] = (b, a, -delta) if swap else (a, b, delta)
    return {"variants": set(measured), "measured": measured,
            "convention": {"antigen_order": None if order is None else sorted(order),
                           "units": assay.get("units"), "precision": assay.get("precision")}}


def require_one_cohort(arm_results: Sequence[Mapping[str, Any]]) -> None:
    """Refuse arms that were not scored against the same candidates, outcomes and assay conventions.

    A ranking across arms is a statement about one cohort. If one arm was scored on other
    variants, against other measured values, or with the assay in other units, a higher
    correlation can come from the cohort and not the arm. Arm names must be unique, and the
    comparison is by candidate ID, so the same rows in another order are the same cohort.
    """
    names = [result.get("arm") for result in arm_results]
    duplicated = sorted({str(name) for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"arm names must be unique; {duplicated} appear more than once, so a "
                         "ranking row could not say which arm it is")
    if len(arm_results) < 2:
        return
    reference_arm = arm_results[0].get("arm")
    reference = _cohort(arm_results[0])
    for result in arm_results[1:]:
        other = _cohort(result)
        label = f"arms {reference_arm!r} and {result.get('arm')!r}"
        if other["variants"] != reference["variants"]:
            only_reference = sorted(reference["variants"] - other["variants"])
            only_other = sorted(other["variants"] - reference["variants"])
            raise ValueError(
                f"{label} were scored on different candidates ({len(only_reference)} only in the "
                f"first, e.g. {only_reference[:3]}; {len(only_other)} only in the second, e.g. "
                f"{only_other[:3]}); they are not comparable")
        differing = sorted(v for v in reference["variants"]
                           if reference["measured"][v] != other["measured"][v])
        if differing:
            raise ValueError(
                f"{label} carry different measured outcomes for {len(differing)} candidate(s), "
                f"e.g. {differing[:3]}; they were not measured against one assay table")
        if other["convention"] != reference["convention"]:
            raise ValueError(
                f"{label} read the assay under different conventions "
                f"({reference['convention']} versus {other['convention']}); they are not comparable")


def compare_arms(arm_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rank arms by agreement with measurement, keeping flat arms visible.

    Arms with an undefined primary correlation are retained in ``undefined`` with their reason,
    never sorted into the ranking as zeros. Arms must share candidate IDs, measured outcomes and
    assay conventions (:func:`require_one_cohort`); otherwise nothing is ranked.
    """
    require_one_cohort(arm_results)
    ranked, undefined = [], []
    for result in arm_results:
        rho = result["agreement_primary"]["spearman_rho"]
        row = {
            "arm": result["arm"],
            "spearman_rho": rho,
            "sd_ratio": result["agreement_primary"]["sd_ratio"],
            "permutation_p": result["agreement_primary"]["permutation_p"],
            "sd_predicted_delta": result["sensitivity"]["sd_predicted_delta"],
            "is_constant": result["sensitivity"]["is_constant"],
            "resolution": result["sensitivity"].get("resolution"),
            "inference_status": result["agreement_primary"].get("inference_status"),
        }
        if rho is None or not np.isfinite(rho):
            reason = result["agreement_primary"].get("undefined_reason") or "non-finite correlation"
            undefined.append({**row, "spearman_rho": None, "permutation_p": None,
                              "undefined_reason": reason})
        else:
            ranked.append(row)
    ranked.sort(key=lambda r: r["spearman_rho"], reverse=True)
    return {
        "schema": SCHEMA,
        "criterion": "agreement with the measured differential; sensitivity is reported but does not rank",
        "ranked": ranked,
        "undefined": undefined,
        "note": (
            "Arms in 'undefined' are baselines, not failures. An antigen-blind arm has a constant "
            "differential by construction and is the reference the ranking is read against."
        ),
    }
