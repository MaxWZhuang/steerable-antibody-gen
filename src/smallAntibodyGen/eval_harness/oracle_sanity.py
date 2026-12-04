"""North Star Law 2, synthetic oracle monotonicity: the REAL public audit paths must reach the bounds a known oracle can attain.

The battery passes only when the real audit outputs reach the fixture's analytical bounds at every budget and floor, and every
intermediate four-draw mean equals its declared value. A correct endpoint or a favorable overall trend cannot compensate for a reversed
metric, a wrong denominator, or an interior regression.

What runs, and what is NOT re-implemented here. Every number the battery compares comes out of a production entry point:

* ``run_base_audit`` (two requests, a 2 x 2 matrix; the conditioned contrast is computed from the four REPORTED cells),
* ``run_unconditioned_audit`` (``single_request`` and ``request_blind_null_control``; its return value is the verified summary),
* ``portfolio.portfolio_report`` (the denominator fixture) and ``paired_antigen.evaluate_arm`` (the spread ratio).

Joins, replicate handling, hit counting, recounts and artifact verification stay in those paths. This module owns only a fixture (a
policy, a selector, a panel, an assay loader) and the arithmetic of what that fixture MUST produce.

The panel: 200 identities, ``A001..A100`` and ``B001..B100`` (index ``i`` is one-based).

=========  ============================  ============================  ================================================
identity   requested pass in column_a     requested pass in column_b     shared downstream measurement (synthetic units)
=========  ============================  ============================  ================================================
``A_i``    ``i <= 75``                    False                          2 for ``i == 1``, 1 for ``2 <= i <= 30``, else 0
``B_i``    False                          ``i <= 60``                    2 for ``i <= 2``, 1 for ``3 <= i <= 12``, else 0
=========  ============================  ============================  ================================================

A downstream floor ``f`` (1 or 2) is inclusive: a measurement passes when it is ``>= f``. Under request A the scorer ranks ``A_i`` at
``201 - i`` and ``B_i`` at ``i``; under request B the groups are exchanged. For ``N`` slots the clean oracle's attainable counts are
``a`` (its own column, the A ranking) and ``b`` (the B ranking): ``requested_hits`` ``min(N, 75)`` and ``min(N, 60)``; hits at floor 1
``min(N, 30)`` and ``min(N, 12)``; hits at floor 2 ``min(N, 1)`` and ``min(N, 2)``.

Controlled corruption. Level ``p = m / 4`` (``m = 0..4``) and four deterministic draws ``k = 0..3``. At zero-based slot ``j`` the shared
draw is ``(((k + j) % 4) + 0.5) / 4``. The selector sorts by descending score (ties: ascending id) and books rank ``j`` normally, or the
mirror rank ``199 - j`` when ``(floor(4 * draw) + shift[m]) % 4 < m`` with ``shift = (0, 0, 2, 0, 0)``. Each slot is therefore corrupted
in exactly ``m`` of the four draws, so every four-draw mean is an exact finite number and the comparison has ZERO statistical
tolerance: integer sums are compared against ``4 * expected_mean``. The shift moves WHICH draws corrupt a slot at ``m = 2``, so a single
draw can legitimately improve between adjacent levels (floor 2, draw 0: zero joint hits at ``p = 1/4``, one at ``p = 1/2``); only the
four-draw aggregate is required to be non-increasing.

Known limits, stated so they are not mistaken for guarantees. This is an implementation check of the harness on a synthetic panel: it
says nothing about any model, assay or antibody. A selector or metric defect that happens to preserve every compared number would
pass; the mutation tests pin two realistic faults, not a coverage percentage. The battery shells out to ``git`` through the real
``code_revision`` once per audit, so its runtime depends on that call.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..evaluation import paired_antigen, portfolio
from ..experiments.her2_routes_conditions import Condition
from ..policies.base import (
    AntibodyPolicy, AntibodySequence, ModelLineage, PolicyCapabilities, ScoredSequences, ScoreDirection, ScoringMode, digest,
)
from .base_audit import AUDIT_FILE, MANIFEST_FILE, PROTOCOL_FILE, AuditRequest, EligibleFrame, freeze_file, run_base_audit
from .unconditioned_audit import AuditTarget, UnconditionedAuditMode, load_frozen_unconditioned_audit, run_unconditioned_audit

FIXTURE_VERSION = "oracle-sanity/1"
DEFAULT_SLOT_BUDGETS = (20, 50, 100)
MAX_SLOT_BUDGET = 100
FLOORS = (1, 2)
LEVELS = (0, 1, 2, 3, 4)                    # the corruption numerator m: the level is p = m / 4
DRAWS = (0, 1, 2, 3)
STEPS = 4                                   # the denominator of every level, and the period of the draw grid
SHIFT = (0, 0, 2, 0, 0)
PANEL = 100                                 # identities per group
SCORER_CALLS = 2 * PANEL                    # the fixed score budget: one call per eligible candidate, per pass
HIT_KEYS = ("requested_hits", "joint_hits", "distinct_joint_hits")
COLUMNS = ("column_a", "column_b")
REQUESTS = ("request_a", "request_b")
TARGETS = ("target_a", "target_b")
ASSAYS = ("assay_a", "assay_b")
CALIBRATION_BIN_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0)

_BINS = len(CALIBRATION_BIN_EDGES) - 1
_FAMILY, _BIN = "affinity", "high"
_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
_REQUESTED_LIMIT = {"A": 75, "B": 60}

#: The denominator fixture: booked ``[J, J, R, P, F, U, U, None]``. ``J`` passes both, ``R`` passes the requested property and fails the
#: downstream one, ``P`` passes the requested property with no downstream measurement, ``F`` fails the requested property with no
#: downstream measurement, and ``U`` has no assay row at all. Every number below is worked by hand from those five outcomes.
EDGE_COLUMN, EDGE_TARGET = "edge_column", "edge_target"
EDGE_BOOKINGS = ("J", "J", "R", "P", "F", "U", "U", None)
EDGE_TABLE = {"J": (True, True), "R": (True, False), "P": (True, None), "F": (False, None)}
EDGE_COUNTS = {"slots": 8, "requested_hits": 4, "joint_hits": 2, "confirmed_misses": 2, "unresolved": 3, "unfilled": 1,
               "repeat_bookings": 2, "distinct_joint_hits": 1, "unresolved_distinct": 2, "possible_joint_hits": 5,
               "possible_distinct_joint_hits": 3}
EDGE_DENOMINATORS = {"slots": 8, "requested_hits": "4/8", "joint_hits": "2/8", "distinct_booked": 5, "distinct_joint_range": [1, 3],
                     "slot_upper_bound": 5}
EDGE_STATUSES = ["joint_hit", "joint_hit", "confirmed_miss", "unresolved", "confirmed_miss", "unresolved", "unresolved", "empty"]
EDGE_REPEATS = [False, True, False, False, False, False, True, False]
#: Probability vectors for the calibration diagnostic, declared apart from any report: three positives (J, R, P) and one negative (F).
EDGE_PROBABILITIES = {
    "perfect": ({"J": 1.0, "R": 1.0, "P": 1.0, "F": 0.0}, 0.0, [1, 0, 0, 3]),
    "half": ({"J": 0.5, "R": 0.5, "P": 0.5, "F": 0.25}, 7 / 16, [0, 1, 3, 0]),
    "inverted": ({"J": 0.0, "R": 0.0, "P": 0.0, "F": 1.0}, 1.0, [3, 0, 0, 1]),
}

_NO_PROBABILITIES = ("no explicit probabilities were supplied: raw policy scores are not probabilities, so no calibration error exists")
_NO_SUPPORT = "no booked identity has a measured requested outcome, so there is nothing to calibrate against"


# -- the evidence a failure carries --------------------------------------------------------------------------------------------------

class OracleSanityFailure(AssertionError):
    """A compared number was not the one the fixture requires, or a production audit path raised.

    ``case`` and ``metric`` say WHAT was compared, ``expected`` and ``observed`` the two values (means, written as exact binary
    fractions), and ``where`` the budget, floor, corruption level and draw that were being run when it was known. When a production
    audit raised, ``__cause__`` is that exception."""

    def __init__(self, case: str, metric: str, expected: Any, observed: Any, **where: Any):
        self.case, self.metric, self.expected, self.observed = case, metric, expected, observed
        self.where = {key: value for key, value in where.items() if value is not None}
        place = "".join(f", {key}={value}" for key, value in self.where.items())
        super().__init__(f"oracle sanity failed: case {case!r}, metric {metric!r}{place}: expected {expected!r}, observed {observed!r}")

    def __reduce__(self):                          # an exception with this signature does not unpickle by default (xdist, spawn)
        return (_restore_failure, (self.case, self.metric, self.expected, self.observed, self.where))


def _restore_failure(case, metric, expected, observed, where):
    return OracleSanityFailure(case, metric, expected, observed, **where)


@dataclass(frozen=True)
class OracleCheck:
    """One aggregate comparison that PASSED (a failing one raises). Means are the four-draw sum divided by four, exactly."""

    case: str
    metric: str
    expected: Any
    observed: Any
    budget: int | None = None
    floor: int | None = None
    level: int | None = None


@dataclass(frozen=True)
class OracleObservation:
    """What ONE draw of ONE audit reported: the hit matrices (rows are bookings, columns are assay columns) and the contrast.

    ``contrast`` is ``None`` for a single request (what the production summary returns), the ``(M00 - M10) + (M11 - M01)`` of the four
    REPORTED cells for the conditioned audit, and the production summary's own dictionary for the request-blind null control."""

    case: str
    budget: int
    floor: int
    level: int
    draw: int
    matrices: Mapping[str, list]
    contrast: Any
    path: str


@dataclass(frozen=True)
class OracleSanityReport:
    """Everything the battery ran and compared. A report exists only when every comparison passed."""

    fixture_version: str
    slot_budgets: tuple
    floors: tuple
    corruption_numerators: tuple
    corruption_denominator: int
    draw_schedule: Mapping[str, Any]
    observations: tuple
    checks: tuple
    audit_paths: tuple                # relative to the directory given to ``run_oracle_sanity``, one fresh directory per audit

    def check(self, case: str, metric: str, *, budget: int | None = None, floor: int | None = None,
              level: int | None = None) -> OracleCheck:
        found = [c for c in self.checks if (c.case, c.metric, c.budget, c.floor, c.level) == (case, metric, budget, floor, level)]
        if len(found) != 1:
            raise KeyError(f"{len(found)} checks match case={case!r} metric={metric!r} budget={budget} floor={floor} level={level}")
        return found[0]

    def observation(self, case: str, *, budget: int, floor: int, level: int, draw: int) -> OracleObservation:
        found = [o for o in self.observations
                 if (o.case, o.budget, o.floor, o.level, o.draw) == (case, budget, floor, level, draw)]
        if len(found) != 1:
            raise KeyError(f"{len(found)} observations match case={case!r} budget={budget} floor={floor} level={level} draw={draw}")
        return found[0]


# -- the calibration diagnostic -------------------------------------------------------------------------------------------------------

def _measured_requested_outcomes(report) -> dict:
    """Canonical booked identity -> its measured REQUESTED outcome, one entry per identity, in first-booked order. An identity whose
    requested outcome is unmeasured (``None``) has no observation to calibrate against and is left out."""
    if not isinstance(report, Mapping) or report.get("schema") != portfolio.REPORT_SCHEMA or not isinstance(report.get("slots"), list):
        raise ValueError(f"a calibration is computed from a {portfolio.REPORT_SCHEMA} report with its slot rows")
    outcomes: dict = {}
    seen: set = set()
    for slot in report["slots"]:
        identity = slot["identity"]
        if identity is None or identity in seen:               # an empty slot books nothing; a repeat is the same observation
            continue
        seen.add(identity)
        requested = slot["requested"]
        if requested is None:
            continue
        if type(requested) is not bool:
            raise ValueError(f"slot {slot['slot']} has the requested outcome {requested!r}, not True, False or None")
        outcomes[identity] = requested
    return outcomes


def probability_calibration(report, probabilities) -> dict:
    """Expected calibration error of explicitly supplied probabilities against the measured REQUESTED outcome.

    One observation per canonical booked identity with a measured requested outcome (a repeat booking is the same observation; an
    unmeasured one is not an observation). ``probabilities`` maps each such identity to a probability in ``[0, 1]``. Four frozen bins
    with edges ``0, .25, .5, .75, 1``, left-inclusive, ``1`` falling in the last. ECE is the support-weighted mean of
    ``|bin mean probability - bin event rate|``, computed in exact rational arithmetic.

    None of the booking APIs produces a probability, so nothing is inferred from a policy score: ``probabilities=None`` (raw policy
    scores alone) and zero measured support both return ``ece=None`` with an explicit ``undefined_reason``, never 0.0. A supplied
    value outside ``[0, 1]`` is a ``ValueError``, not an undefined result: it is a malformed input, not a missing one."""
    outcomes = _measured_requested_outcomes(report)
    support = len(outcomes)
    edges = list(CALIBRATION_BIN_EDGES)

    def undefined(reason: str) -> dict:
        return {"ece": None, "measured_support": support, "bin_edges": edges, "bin_support": [0] * _BINS, "bins": [],
                "undefined_reason": reason}

    if support == 0:
        return undefined(_NO_SUPPORT)
    if probabilities is None:
        return undefined(_NO_PROBABILITIES)
    if not isinstance(probabilities, Mapping):
        raise ValueError(f"probabilities map each measured identity to a number in [0, 1], got {type(probabilities).__name__}")
    members: list = [[] for _ in range(_BINS)]
    for identity, event in outcomes.items():
        if identity not in probabilities:
            raise ValueError(f"no probability was supplied for the measured identity {identity!r}")
        value = probabilities[identity]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"the probability for {identity!r} is {value!r}: it must be a finite number in [0, 1] "
                             "(a raw policy score is not a probability)")
        members[min(int(value * _BINS), _BINS - 1)].append((Fraction(value), event))      # value * 4 is exact in binary floating point
    ece = Fraction(0)
    bins = []
    for number, group in enumerate(members):
        size = len(group)
        if size:
            mean = sum((p for p, _ in group), Fraction(0)) / size
            rate = Fraction(sum(1 for _, event in group if event), size)
            ece += Fraction(size, support) * abs(mean - rate)
        bins.append({"lower": edges[number], "upper": edges[number + 1], "support": size,
                     "mean_probability": float(mean) if size else None, "event_rate": float(rate) if size else None})
    return {"ece": float(ece), "measured_support": support, "bin_edges": edges, "bin_support": [len(group) for group in members],
            "bins": bins, "undefined_reason": None}


# -- the fixture: panel, tables, policy, selector ------------------------------------------------------------------------------------

def _measurement(group: str, index: int) -> int:
    """The shared downstream measurement of ``group`` identity ``index`` (one-based), in synthetic units."""
    if group == "A":
        return 2 if index == 1 else 1 if index <= 30 else 0
    return 2 if index <= 2 else 1 if index <= 12 else 0


def _attainable(key: str, floor: int, budget: int) -> tuple:
    """``(a, b)``: the most hits the A-ranked and the B-ranked CLEAN booking can reach in its own column, at ``budget`` slots.

    Written from the panel's thresholds, not read back from the tables: the first ``N`` ranks attain them because every identity that
    passes a property precedes every identity that fails it."""
    if key == "requested_hits":
        limits = (_REQUESTED_LIMIT["A"], _REQUESTED_LIMIT["B"])
    elif floor == 1:
        limits = (30, 12)
    elif floor == 2:
        limits = (1, 2)
    else:
        raise ValueError(f"the downstream floor is 1 or 2, got {floor!r}")
    return min(budget, limits[0]), min(budget, limits[1])


def _candidate(group: str, index: int) -> str:
    return f"{group}{index:03d}"


def _build_frame() -> EligibleFrame:
    """200 distinct, condition-free sequences, ids in frame order ``A001..A100, B001..B100``."""
    sequences = {}
    for number, group in enumerate("AB"):
        for index in range(1, PANEL + 1):
            position = number * PANEL + index - 1
            sequences[_candidate(group, index)] = AntibodySequence("EVQL" + _RESIDUES[position // 20] + _RESIDUES[position % 20], "DIQMTQSP")
    return EligibleFrame.lock(sequences)


def _ranking(identity: Mapping[str, str], first: str, *, reverse: bool = False) -> dict:
    """Identity -> score. The ``first`` group scores ``201 - i`` and the other ``i``; ``reverse`` negates every score."""
    scores = {}
    for group in "AB":
        for index in range(1, PANEL + 1):
            value = 201.0 - index if group == first else float(index)
            scores[identity[_candidate(group, index)]] = -value if reverse else value
    return scores


def _tables(floor: int) -> dict:
    """Column -> {candidate id: (requested passes, downstream passes)}: all 200 identities in both columns, one shared downstream."""
    tables: dict = {column: {} for column in COLUMNS}
    for group in "AB":
        for index in range(1, PANEL + 1):
            candidate, downstream = _candidate(group, index), _measurement(group, index) >= floor
            tables[COLUMNS[0]][candidate] = (group == "A" and index <= _REQUESTED_LIMIT["A"], downstream)
            tables[COLUMNS[1]][candidate] = (group == "B" and index <= _REQUESTED_LIMIT["B"], downstream)
    return tables


class _FixturePolicy(AntibodyPolicy):
    """A deterministic policy with the REAL ``AntibodyPolicy`` identity plumbing and a fixed synthetic ranking.

    ``scores`` maps a request's assay name (``None`` for no request) to ``{VH|VL identity: score}``. One charged call per candidate,
    every pass; the score depends on nothing but the sequence and the decoded request."""

    name = "oracle-sanity-fixture"

    def __init__(self, label: str, scores: Mapping, *, conditioned: bool):
        self._label, self._scores, self._conditioned = label, scores, conditioned
        self._state = digest({"fixture": FIXTURE_VERSION, "label": label,
                              "scores": {str(key): sorted(table.items()) for key, table in scores.items()}})

    @property
    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(family="masked_lm", default_scoring_mode=ScoringMode.SYNTHETIC, supports_exact_logprob=False,
                                  supports_bf16=False, supports_conditions=self._conditioned)

    @property
    def lineage(self) -> ModelLineage:
        return ModelLineage()

    def condition_vocabulary(self) -> Mapping[str, Any]:
        if self._conditioned:
            return {"conditioned": True, "families": [_FAMILY], "bins": [_BIN], "assays": list(ASSAYS)}
        return {"conditioned": False, "assays": []}

    def score_sequences(self, seqs: Sequence[AntibodySequence]) -> ScoredSequences:
        values = [float(self._scores[None if seq.condition is None else seq.condition.assay][seq.identity()]) for seq in seqs]
        return ScoredSequences(tuple(values), ScoringMode.SYNTHETIC, ScoreDirection.HIGHER_IS_BETTER,
                               detail="oracle-sanity synthetic ranking", calls=len(values))

    def checkpoint_state(self) -> tuple:
        return {}, {"fixture": FIXTURE_VERSION, "label": self._label}

    def load_checkpoint_state(self, state: Mapping, meta: Mapping) -> dict:
        return {}

    def state_sha256(self) -> str:
        return self._state


def _draw_value(draw: int, slot: int) -> float:
    return (((draw + slot) % STEPS) + 0.5) / STEPS


def _draw_vector(draw: int, slots: int) -> tuple:
    return tuple(_draw_value(draw, slot) for slot in range(slots))


def _is_corrupted(level: int, draw: float) -> bool:
    """The corruption rule: slot books its mirror rank when ``(floor(4 * draw) + shift[m]) % 4 < m``. Module level on purpose, so a
    test can break it and watch the battery refuse."""
    return (math.floor(STEPS * draw) + SHIFT[level]) % STEPS < level


def _mirror_selector(level: int) -> Callable:
    """``selector(scores, draws)``: descending score (ties: ascending id), rank ``j`` or its mirror ``n - 1 - j``. Sees scores and draws only."""
    def select(scores, draws):
        order = sorted(scores, key=lambda candidate: (-scores[candidate], candidate))
        booked = []
        for slot, draw in enumerate(draws):
            if draw is None:
                booked.append(None)
            elif _is_corrupted(level, draw):
                booked.append(order[len(order) - 1 - slot])
            else:
                booked.append(order[slot])
        return tuple(booked)
    return select


def _selector_spec(level: int) -> dict:
    return {"name": "oracle-sanity-mirror-rank", "version": FIXTURE_VERSION,
            "params": {"level_numerator": level, "level_denominator": STEPS, "shift": SHIFT[level],
                       "rule": "mirror rank n-1-j when (floor(4*draw) + shift) % 4 < level_numerator",
                       "tie_break": "ascending candidate id"}}


def _evaluation_spec(floor: int) -> dict:
    return {"fixture": FIXTURE_VERSION, "downstream_floor": floor, "downstream_rule": "inclusive: measurement >= floor",
            "units": "synthetic units", "requested_rule": "column_a: A_i with i <= 75; column_b: B_i with i <= 60"}


def _first_rank_selector(scores, draws):
    first = min(scores, key=lambda candidate: (-scores[candidate], candidate))
    return tuple(None if draw is None else first for draw in draws)


_FIRST_RANK_SPEC = {"name": "oracle-sanity-first-rank", "version": FIXTURE_VERSION,
                    "params": {"rule": "the top-ranked candidate in every slot whose draw is not null"}}
_EDGE_RANKS = (0, 0, 1, 2, 3, 4, 4, 0)             # the last slot has a null draw, so its rank is never used


def _edge_selector(scores, draws):
    order = sorted(scores, key=lambda candidate: (-scores[candidate], candidate))
    return tuple(None if draw is None else order[rank] for rank, draw in zip(_EDGE_RANKS, draws))


_EDGE_SPEC = {"name": "oracle-sanity-edge-ranks", "version": FIXTURE_VERSION,
              "params": {"ranks": list(_EDGE_RANKS[:7]), "empty": "a slot whose draw is null stays empty"}}


# -- running a production path ----------------------------------------------------------------------------------------------------------

def _produce(case: str, where: Mapping, build: Callable) -> Any:
    """Run ``build`` (a call into a public audit path plus the reading of its result). A production exception fails the run and keeps
    its original exception as ``__cause__``; a failure this module raised itself passes through unchanged."""
    try:
        return build()
    except OracleSanityFailure:
        raise
    except Exception as error:
        raise OracleSanityFailure(case, "production_audit", "the public audit path completes", f"{type(error).__name__}: {error}",
                                  **where) from error


def _count(value) -> int:
    if type(value) is not int:
        raise TypeError(f"a reported count is a JSON integer, got {value!r}")
    return value


def _observed_contrast(metric: str, matrix: Sequence[Sequence[int]]) -> int:
    """The unnormalized count contrast ``(M00 - M10) + (M11 - M01)`` of the four REPORTED cells of one hit matrix. The runner has no
    such return field, so the battery derives it from the cells. Module level on purpose, so a test can invert it."""
    return (matrix[0][0] - matrix[1][0]) + (matrix[1][1] - matrix[0][1])


def _mean(total: int) -> float:
    return total / STEPS                       # a four-draw sum over four: an exact binary fraction


def _mean_matrix(matrix: Sequence[Sequence[int]]) -> list:
    return [[_mean(cell) for cell in row] for row in matrix]


class _Loader:
    """The held-back assay side of one audit. On EVERY call, before it reads a table, it requires that the manifest, the protocol and
    every expected freeze are on disk and that no report or summary has been written; and it requires that the columns arrive once
    each, in protocol order. ``finish`` requires that all of them did."""

    def __init__(self, lab: "_Lab", directory: Path, columns: Sequence[str], tables: Mapping, *, case: str, where: Mapping, freezes: int,
                 unconditioned: bool, options: Mapping | None = None):
        self.lab, self.directory, self.columns, self.tables = lab, directory, tuple(columns), tables
        self.case, self.where, self.freezes, self.unconditioned = case, dict(where), freezes, unconditioned
        self.options = options or {}
        self.calls: list = []

    def _custody(self) -> None:
        listing = sorted(entry.name for entry in self.directory.iterdir())
        required = [PROTOCOL_FILE, MANIFEST_FILE, *(freeze_file(index) for index in range(self.freezes))]
        present = [name for name in required if name in listing]
        written = [name for name in listing if name == AUDIT_FILE or name.startswith("report_")]
        if present != required or written:
            raise OracleSanityFailure(self.case, "loader.custody", {"frozen_before_first_read": required, "reports_written": []},
                                      {"frozen_before_first_read": present, "reports_written": written}, **self.where)

    def __call__(self, column: str):
        self._custody()
        if len(self.calls) >= len(self.columns) or column != self.columns[len(self.calls)]:
            raise OracleSanityFailure(self.case, "loader.column_order", list(self.columns), [*self.calls, column], **self.where)
        self.calls.append(column)
        table = self.tables[column]
        if self.unconditioned:
            return column, table, dict(self.options.get(column, {}))
        return table

    def finish(self) -> None:
        if self.calls != list(self.columns):
            raise OracleSanityFailure(self.case, "loader.calls", list(self.columns), self.calls, **self.where)
        self.lab.verified += 1


# -- the battery --------------------------------------------------------------------------------------------------------------------------

class _Lab:
    """One run: the panel and policies, the directory every fresh audit goes under, and what has been observed and compared so far."""

    def __init__(self, root: Path):
        self.root = root
        self.frame = _build_frame()
        identity = {candidate: sequence.identity() for candidate, sequence in self.frame.sequences.items()}
        a_first, b_first = _ranking(identity, "A"), _ranking(identity, "B")
        self.policies = {
            "conditioned": _FixturePolicy("conditioned", {ASSAYS[0]: a_first, ASSAYS[1]: b_first}, conditioned=True),
            "swapped": _FixturePolicy("swapped", {ASSAYS[0]: b_first, ASSAYS[1]: a_first}, conditioned=True),
            "single": _FixturePolicy("single", {None: a_first}, conditioned=False),
            "reversed": _FixturePolicy("reversed", {None: _ranking(identity, "A", reverse=True)}, conditioned=False),
            "flat": _FixturePolicy("flat", {None: dict.fromkeys(identity.values(), 0.0)}, conditioned=False),
        }
        self.requests = [AuditRequest(REQUESTS[number], Condition(_FAMILY, _BIN, ASSAYS[number]), COLUMNS[number]) for number in range(2)]
        self.tables_by_floor: dict = {}
        self.checks: list = []
        self.observations: list = []
        self.paths: list = []
        self.verified = 0

    # -- plumbing

    def tables(self, floor: int) -> dict:
        if floor not in self.tables_by_floor:
            self.tables_by_floor[floor] = _tables(floor)
        return self.tables_by_floor[floor]

    def directory(self, name: str) -> Path:
        self.paths.append(name)
        return self.root / name

    def require(self, case: str, metric: str, expected: Any, observed: Any, *, ok: bool | None = None,
                budget: int | None = None, floor: int | None = None, level: int | None = None) -> None:
        passed = (expected == observed) if ok is None else ok
        if not passed:
            raise OracleSanityFailure(case, metric, expected, observed, budget=budget, floor=floor, level=level)
        self.checks.append(OracleCheck(case, metric, expected, observed, budget, floor, level))

    # -- one audit per call, each in a fresh directory

    def run_single(self, *, case: str, tag: str, policy: _FixturePolicy, level: int, budget: int, floor: int, draw: int) -> OracleObservation:
        where = {"budget": budget, "floor": floor, "level": level, "draw": draw}
        name = f"n{budget:03d}-f{floor}-m{level}-k{draw}-{tag}"
        directory = self.directory(name)
        loader = _Loader(self, directory, COLUMNS[:1], self.tables(floor), case=case, where=where, freezes=1, unconditioned=True)

        def build():
            audit = run_unconditioned_audit(
                policy, self.frame, [AuditTarget(TARGETS[0], COLUMNS[0])], mode=UnconditionedAuditMode.SINGLE_REQUEST,
                scorer_call_budget=SCORER_CALLS, slot_budget=budget, draws=_draw_vector(draw, budget), selector=_mirror_selector(level),
                selector_spec=_selector_spec(level), assay_loader=loader, directory=directory, evaluation_spec=_evaluation_spec(floor))
            loader.finish()
            return OracleObservation(case, budget, floor, level, draw,
                                     {key: [[_count(audit[key][TARGETS[0]][COLUMNS[0]])]] for key in HIT_KEYS},
                                     audit["diagonal_minus_off_diagonal"], name)
        observation = _produce(case, where, build)
        self.observations.append(observation)
        return observation

    def run_conditioned(self, *, case: str, name: str, policy: _FixturePolicy, selector: Callable, spec: Mapping, slots: int,
                        draws: Sequence, floor: int, where: Mapping) -> dict:
        directory = self.directory(name)
        loader = _Loader(self, directory, COLUMNS, self.tables(floor), case=case, where=where, freezes=2, unconditioned=False)

        def build():
            result = run_base_audit(
                policy, self.frame, self.requests, scorer_call_budget=SCORER_CALLS, slot_budget=slots, draws=draws, selector=selector,
                selector_spec=spec, assay_loader=loader, directory=directory, evaluation_spec=_evaluation_spec(floor))
            loader.finish()
            reports = result["reports"]
            return {key: [[_count(reports[request][column]["counts"][key]) for column in COLUMNS] for request in REQUESTS]
                    for key in HIT_KEYS}
        return _produce(case, where, build)

    def run_conditioned_draw(self, *, case: str, tag: str, policy: _FixturePolicy, level: int, budget: int, floor: int,
                             draw: int) -> OracleObservation:
        where = {"budget": budget, "floor": floor, "level": level, "draw": draw}
        matrices = self.run_conditioned(
            case=case, name=f"n{budget:03d}-f{floor}-m{level}-k{draw}-{tag}", policy=policy, selector=_mirror_selector(level),
            spec=_selector_spec(level), slots=budget, draws=_draw_vector(draw, budget), floor=floor, where=where)
        contrast = {key: _observed_contrast(key, matrices[key]) for key in HIT_KEYS}
        observation = OracleObservation(case, budget, floor, level, draw, matrices, contrast, self.paths[-1])
        self.observations.append(observation)
        return observation

    def run_null(self, *, budget: int, floor: int) -> tuple:
        case, where = "request_blind_null_control", {"budget": budget, "floor": floor, "level": 0, "draw": 0}
        directory = self.directory(f"n{budget:03d}-f{floor}-m0-k0-null")
        loader = _Loader(self, directory, COLUMNS, self.tables(floor), case=case, where=where, freezes=2, unconditioned=True)

        def build():
            audit = run_unconditioned_audit(
                self.policies["flat"], self.frame, [AuditTarget(TARGETS[number], COLUMNS[number]) for number in range(2)],
                mode=UnconditionedAuditMode.REQUEST_BLIND_NULL_CONTROL, scorer_call_budget=SCORER_CALLS, slot_budget=budget,
                draws=_draw_vector(0, budget), selector=_mirror_selector(0), selector_spec=_selector_spec(0), assay_loader=loader,
                directory=directory, evaluation_spec=_evaluation_spec(floor))
            loader.finish()
            frozen = load_frozen_unconditioned_audit(directory)
            return (audit, [list(freeze["artifact"]["bookings"]) for freeze in frozen.freezes])
        audit, bookings = _produce(case, where, build)

        def read():
            return {key: [[_count(audit[key][target][column]) for column in COLUMNS] for target in TARGETS] for key in HIT_KEYS}
        matrices = _produce(case, where, read)
        self.observations.append(OracleObservation(case, budget, floor, 0, 0, matrices, audit["diagonal_minus_off_diagonal"], self.paths[-1]))
        return audit, matrices, bookings

    # -- the grid: every budget, floor, level and draw

    def grid(self, budget: int, floor: int) -> None:
        single_sums = {key: [] for key in HIT_KEYS}
        contrast_sums = {key: [] for key in HIT_KEYS}
        for level in LEVELS:
            single = [self.run_single(case="single_request", tag="single", policy=self.policies["single"], level=level, budget=budget,
                                      floor=floor, draw=draw) for draw in DRAWS]
            conditioned = [self.run_conditioned_draw(case="conditioned", tag="cond", policy=self.policies["conditioned"], level=level,
                                                     budget=budget, floor=floor, draw=draw) for draw in DRAWS]
            scope = {"budget": budget, "floor": floor, "level": level}
            clean = STEPS - level                                 # draws in which a slot is NOT corrupted
            for key in HIT_KEYS:
                a, b = _attainable(key, floor, budget)
                total = sum(o.matrices[key][0][0] for o in single)
                single_sums[key].append(total)
                self.require("single_request", key, _mean(clean * a), _mean(total), ok=total == clean * a, **scope)
            self.require("single_request", "diagonal_minus_off_diagonal", [None] * len(DRAWS), [o.contrast for o in single], **scope)
            if floor == 2 and level == 2:    # the legitimate single-draw improvement: monotonicity is judged on the four-draw aggregate
                before = _single_at(self.observations, budget, floor, 1, 0)
                after = _single_at(self.observations, budget, floor, 2, 0)
                self.require("single_request", "joint_hits.single_draw_improvement", [0, 1], [before, after], **scope)
            for key in HIT_KEYS:
                a, b = _attainable(key, floor, budget)
                wanted = [[clean * a, level * b], [level * a, clean * b]]
                sums = [[sum(o.matrices[key][row][column] for o in conditioned) for column in range(2)] for row in range(2)]
                self.require("conditioned", f"{key}.mean_matrix", _mean_matrix(wanted), _mean_matrix(sums), ok=sums == wanted, **scope)
                total = sum(o.contrast[key] for o in conditioned)
                contrast_sums[key].append(total)
                wanted_total = (STEPS - 2 * level) * (a + b)
                self.require("conditioned", f"{key}.contrast", _mean(wanted_total), _mean(total), ok=total == wanted_total, **scope)
        scope = {"budget": budget, "floor": floor}
        for case, sums, label in (("single_request", single_sums, ""), ("conditioned", contrast_sums, ".contrast")):
            for key in HIT_KEYS:
                series = sums[key]
                means = [_mean(total) for total in series]
                self.require(case, f"{key}{label}.non_increasing", "never rises as the corruption level grows", means,
                             ok=all(left >= right for left, right in zip(series, series[1:])), **scope)
                self.require(case, f"{key}{label}.clean_to_full_drop", "strictly lower at p=1 than at p=0", means,
                             ok=series[0] > series[-1], **scope)

    # -- the controls: a reversed ranking, a swapped request fault, and the request-blind null

    def controls(self, budget: int, floor: int) -> None:
        scope = {"budget": budget, "floor": floor, "level": 0}
        reversed_run = self.run_single(case="single_request_reversed", tag="rev", policy=self.policies["reversed"], level=0, budget=budget,
                                       floor=floor, draw=0)
        for key in HIT_KEYS:
            self.require("single_request_reversed", key, 0, reversed_run.matrices[key][0][0], **scope)
        swapped = self.run_conditioned_draw(case="swapped_request_fault", tag="swap", policy=self.policies["swapped"], level=0,
                                            budget=budget, floor=floor, draw=0)
        for key in HIT_KEYS:
            a, b = _attainable(key, floor, budget)
            self.require("swapped_request_fault", f"{key}.matrix", [[0, b], [a, 0]], swapped.matrices[key], **scope)
            self.require("swapped_request_fault", f"{key}.contrast", -(a + b), swapped.contrast[key],
                         ok=swapped.contrast[key] == -(a + b) and swapped.contrast[key] < 0, **scope)
        audit, matrices, bookings = self.run_null(budget=budget, floor=floor)
        first = [_candidate("A", index) for index in range(1, budget + 1)]
        self.require("request_blind_null_control", "frozen_bookings", [first, first], bookings, **scope)
        for key in HIT_KEYS:
            a, _ = _attainable(key, floor, budget)
            matrix = matrices[key]
            self.require("request_blind_null_control", f"{key}.matrix", [[a, 0], [a, 0]], matrix, **scope)
            self.require("request_blind_null_control", f"{key}.within_column_differences", [0, 0],
                         [matrix[0][0] - matrix[1][0], matrix[1][1] - matrix[0][1]], **scope)
            self.require("request_blind_null_control", f"{key}.contrast", 0, audit["diagonal_minus_off_diagonal"][key], **scope)

    # -- denominators, repeats and unresolved slots

    def _edge_slots(self, case: str, report: Mapping) -> None:
        self.require(case, "counts", EDGE_COUNTS, report["counts"])
        self.require(case, "denominators", EDGE_DENOMINATORS, report["denominators"])
        self.require(case, "slot_statuses", EDGE_STATUSES, [slot["status"] for slot in report["slots"]])
        self.require(case, "repeat_flags", EDGE_REPEATS, [slot["repeat"] for slot in report["slots"]])
        self.require(case, "off_panel_values", {"U": 1.0}, report["off_panel_predictions"]["values"])

    def denominators(self) -> Mapping:
        case = "denominators"
        bookings = list(EDGE_BOOKINGS)

        def direct(prediction: float):
            return _produce(case, {}, lambda: portfolio.portfolio_report("edge", bookings, EDGE_TABLE, evaluation_column=EDGE_COLUMN,
                                                                         off_panel_predictions={"U": prediction}))
        report, other = direct(1.0), direct(0.0)
        self._edge_slots(case, report)

        def without_values(document: Mapping) -> dict:
            return {**document, "off_panel_predictions": {k: v for k, v in document["off_panel_predictions"].items() if k != "values"}}
        self.require(case, "prediction_change_touches_only_the_values", True, without_values(report) == without_values(other))
        self.require(case, "prediction_values_after_the_change", {"U": 0.0}, other["off_panel_predictions"]["values"])

        # The same bookings through the public single_request path: its SAVED cell must say the same thing.
        case = "denominators_single_request"
        sequences = {name: AntibodySequence("EVQL" + _RESIDUES[number] + "A", "DIQMTQSP") for number, name in enumerate("JRPFU")}
        frame = EligibleFrame.lock(sequences)
        scores = {sequence.identity(): float(5 - number) for number, sequence in enumerate(sequences.values())}      # J=5 ... U=1
        policy = _FixturePolicy("edge", {None: scores}, conditioned=False)
        directory = self.directory("edge-single")
        loader = _Loader(self, directory, (EDGE_COLUMN,), {EDGE_COLUMN: EDGE_TABLE}, case=case, where={}, freezes=1, unconditioned=True,
                         options={EDGE_COLUMN: {"off_panel_predictions": {"U": 1.0}}})

        def build():
            audit = run_unconditioned_audit(
                policy, frame, [AuditTarget(EDGE_TARGET, EDGE_COLUMN)], mode=UnconditionedAuditMode.SINGLE_REQUEST,
                scorer_call_budget=len(sequences), slot_budget=len(EDGE_BOOKINGS), draws=(0.125,) * (len(EDGE_BOOKINGS) - 1) + (None,),
                selector=_edge_selector, selector_spec=_EDGE_SPEC, assay_loader=loader, directory=directory,
                evaluation_spec={"fixture": FIXTURE_VERSION, "outcomes": "literal five-identity edge table"})
            loader.finish()
            return audit, portfolio.load_portfolio_report(directory / audit["reports"][0]["path"])
        audit, cell = _produce(case, {}, build)
        self._edge_slots(case, cell)
        for key, wanted in (("requested_hits", 4), ("joint_hits", 2), ("distinct_joint_hits", 1)):
            self.require(case, f"{key}.matrix", {EDGE_TARGET: {EDGE_COLUMN: wanted}}, audit[key])
        self.require(case, "diagonal_minus_off_diagonal", None, audit["diagonal_minus_off_diagonal"])
        return report

    def distinct_versus_slot(self) -> None:
        """One conditioned booking of ``[first rank, first rank, None]`` per request at floor 2: slot hits count the repeat, distinct
        hits do not. A summary that substituted slot hits for distinct hits would report 2I where the answer is I."""
        case, floor, where = "conditioned_distinct_vs_slot", 2, {"floor": 2}
        matrices = self.run_conditioned(case=case, name="edge-cond", policy=self.policies["conditioned"], selector=_first_rank_selector,
                                        spec=_FIRST_RANK_SPEC, slots=3, draws=(_draw_value(0, 0), _draw_value(0, 0), None), floor=floor,
                                        where=where)
        published = _produce(case, where, lambda: json.loads((self.root / "edge-cond" / AUDIT_FILE).read_text(encoding="utf-8")))
        for key, wanted in (("requested_hits", [[2, 0], [0, 2]]), ("joint_hits", [[2, 0], [0, 2]]),
                            ("distinct_joint_hits", [[1, 0], [0, 1]])):
            self.require(case, f"{key}.matrix", wanted, matrices[key], floor=floor)
            published_matrix = _produce(
                case, where,
                lambda k=key: [[_count(published[k][request][column]) for column in COLUMNS] for request in REQUESTS],
            )
            self.require(case, f"{key}.published_matrix", wanted, published_matrix, floor=floor)

    # -- calibration and spread

    def calibration(self, edge_report: Mapping) -> None:
        case = "calibration"
        for label, (probabilities, ece, bin_support) in EDGE_PROBABILITIES.items():
            result = _produce(case, {}, lambda: probability_calibration(edge_report, probabilities))
            self.require(case, f"{label}.ece", ece, result["ece"])
            self.require(case, f"{label}.measured_support", 4, result["measured_support"])
            self.require(case, f"{label}.bin_support", bin_support, result["bin_support"])
        raw = _produce(case, {}, lambda: probability_calibration(edge_report, None))
        self.require(case, "raw_scores.ece", None, raw["ece"])
        self.require(case, "raw_scores.undefined_reason", "a reason that names the missing probabilities", raw["undefined_reason"],
                     ok=isinstance(raw["undefined_reason"], str) and "probabilities" in raw["undefined_reason"])
        unmeasured = _produce(case, {}, lambda: portfolio.portfolio_report("unmeasured", ["U"], {}, evaluation_column=EDGE_COLUMN))
        empty = _produce(case, {}, lambda: probability_calibration(unmeasured, {"U": 0.5}))
        self.require(case, "zero_support.ece", None, empty["ece"])
        self.require(case, "zero_support.measured_support", 0, empty["measured_support"])
        self.require(case, "zero_support.undefined_reason", "a reason that names the missing measured support", empty["undefined_reason"],
                     ok=isinstance(empty["undefined_reason"], str) and "measured" in empty["undefined_reason"])

    def spread(self) -> None:
        case = "spread"
        measured = [1.0, 2.0, 3.0, 4.0]
        arms = (("identical", measured, measured, 1.0, 1.0), ("quarter", [0.25 * value for value in measured], measured, 0.25, 1.0),
                ("flat", [0.0] * 4, measured, 0.0, None), ("constant_measured", measured, [2.0] * 4, None, None))
        reasons = {}
        for label, predicted, observed_b, ratio, rho in arms:
            primary = _produce(case, {}, lambda: _spread_arm(label, predicted, observed_b))["agreement_primary"]
            reasons[label] = primary["sd_ratio_undefined_reason"]
            for metric, wanted, got in (("sd_ratio", ratio, primary["sd_ratio"]), ("spearman_rho", rho, primary["spearman_rho"])):
                ok = got is None if wanted is None else (got is not None and math.isclose(got, wanted, rel_tol=1e-12, abs_tol=0.0))
                self.require(case, f"{label}.{metric}", wanted, got, ok=ok)
        reason = reasons["constant_measured"]
        self.require(case, "constant_measured.sd_ratio_undefined_reason", "a reason that names the constant measured denominator", reason,
                     ok=isinstance(reason, str) and "measured" in reason and "constant" in reason)

    def custody(self) -> None:
        self.require("loader_custody", "audits_with_verified_freeze_before_read", len(self.paths), self.verified)


def _single_at(observations: Sequence[OracleObservation], budget: int, floor: int, level: int, draw: int) -> int:
    """The ``joint_hits`` of one single-request draw already observed (used only to state the legitimate single-draw improvement)."""
    (found,) = [o for o in observations if (o.case, o.budget, o.floor, o.level, o.draw) == ("single_request", budget, floor, level, draw)]
    return found.matrices["joint_hits"][0][0]


def _spread_arm(label: str, predicted: Sequence[float], measured_b: Sequence[float]) -> dict:
    """``paired_antigen.evaluate_arm`` on declared ``fp64`` synthetic units: A operands zero, measured B values as given."""
    measurements = [paired_antigen.PairedMeasurement(variant=f"v{number}", measured_a=0.0, measured_b=value, delta=value)
                    for number, value in enumerate(measured_b)]
    return paired_antigen.evaluate_arm(
        arm=label, measurements=measurements, scores_a={m.variant: 0.0 for m in measurements},
        scores_b={m.variant: value for m, value in zip(measurements, predicted)}, score_semantics="oracle-sanity synthetic units (fp64)",
        permutations=0, bootstrap=0, score_precision="fp64", assay_precision="fp64", score_units="synthetic units",
        assay_units="synthetic units")


def _checked_budgets(slot_budgets) -> tuple:
    if isinstance(slot_budgets, (str, bytes)) or not isinstance(slot_budgets, (list, tuple)):
        raise ValueError(f"slot_budgets is a tuple of distinct integers in 1..{MAX_SLOT_BUDGET}, got {type(slot_budgets).__name__}")
    budgets = tuple(slot_budgets)
    if not budgets:
        raise ValueError("slot_budgets is empty: at least one slot budget is required")
    for budget in budgets:
        if type(budget) is not int or not 1 <= budget <= MAX_SLOT_BUDGET:
            raise ValueError(f"a slot budget is an integer in 1..{MAX_SLOT_BUDGET} (a bool or a float is not one), got {budget!r}")
    if len(set(budgets)) != len(budgets):
        raise ValueError(f"slot budgets must be distinct, got {budgets}")
    return budgets


def run_oracle_sanity(directory: str | Path, *, slot_budgets: tuple[int, ...] = DEFAULT_SLOT_BUDGETS) -> OracleSanityReport:
    """Run the whole battery through the public audit paths, one fresh audit subdirectory per case under ``directory``.

    ``slot_budgets`` is a nonempty tuple of distinct integers in ``1..100``. Raises :class:`OracleSanityFailure` (an
    ``AssertionError``) at the first comparison that is not exact, carrying the case, metric, expected and observed values; a
    production audit exception also fails the run and is kept as the failure's ``__cause__``. Returns the report otherwise."""
    budgets = _checked_budgets(slot_budgets)
    lab = _Lab(Path(directory))
    for budget in budgets:
        for floor in FLOORS:
            lab.grid(budget, floor)
            lab.controls(budget, floor)
    edge_report = lab.denominators()
    lab.distinct_versus_slot()
    lab.calibration(edge_report)
    lab.spread()
    lab.custody()
    return OracleSanityReport(
        fixture_version=FIXTURE_VERSION, slot_budgets=budgets, floors=FLOORS, corruption_numerators=LEVELS,
        corruption_denominator=STEPS,
        draw_schedule={"rule": "slot j of draw k carries (((k + j) % 4) + 0.5) / 4",
                       "draws": {draw: [_draw_value(draw, slot) for slot in range(STEPS)] for draw in DRAWS}, "period": STEPS},
        observations=tuple(lab.observations), checks=tuple(lab.checks), audit_paths=tuple(lab.paths))
