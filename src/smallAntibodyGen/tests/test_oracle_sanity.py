"""North Star Law 2, synthetic oracle monotonicity (``eval_harness/oracle_sanity.py``): what the battery must establish, and that it can fail.

Contract under test. ``run_oracle_sanity`` drives the REAL public custody paths (``run_base_audit``, ``run_unconditioned_audit``,
``portfolio.portfolio_report``, ``paired_antigen.evaluate_arm``) on one 200-identity synthetic panel and passes only when every
four-draw mean equals its declared value at every budget, floor and corruption level, not only at the two endpoints.

Oracles. Every expected number below is worked by hand from the panel's rules and written as a literal; none is read back from the
module. Panel: ``A_i`` is requested-pass in column_a iff ``i <= 75``; ``B_i`` in column_b iff ``i <= 60``; downstream measurements are
A: 2 (i=1), 1 (2..30), else 0 and B: 2 (i<=2), 1 (3..12), else 0, passing a floor ``f`` when ``>= f``. At ``N`` slots the clean
oracle attains ``a``/``b`` = ``min(N,75)``/``min(N,60)`` requested, ``min(N,30)``/``min(N,12)`` joint at floor 1 and ``min(N,1)``/
``min(N,2)`` joint at floor 2. Level ``p = m/4`` corrupts each slot in exactly ``m`` of four draws, so the mean matrix is
``[[(1-p)a, pb], [pa, (1-p)b]]`` and the contrast ``(1-2p)(a+b)``. At ``N=20``, floor 1, ``p=1/4``: ``a=20``, ``b=12`` and the matrix
is ``[[15, 3], [5, 9]]`` (``D=16``), derived slot by slot: each residue class of ``j`` mod 4 holds 5 of 20 slots and 3 of the first 12.
The denominator fixture ``[J, J, R, P, F, U, U, None]`` is worked from the five outcomes in the module's own table of expectations
(restated here independently).

Discriminating inputs. A selector that stops corrupting at ``p = 1/2`` keeps both endpoints right (``p=0`` and ``p=1``) but gives the
single-request mean 20 where 10 is required (and 15 -> 20 is a rise). A conditioned contrast with its sign inverted gives -32 where
+32 is required at the clean floor-1 oracle. An endpoint-only check passes fault 1, so only the interior mean exposes it.

Boundary, stated so it is not mistaken for coverage. This is an implementation check on a synthetic panel; it is not evidence about any
model. The positive test is also the positive control for the mutation test (the same budget-20 battery passes unmutated). The mutation
test pins two realistic faults, not a coverage percentage. No fault is injected into ``base_audit``, ``unconditioned_audit``,
``portfolio`` or ``paired_antigen``: their own suites own that. The battery calls the real ``code_revision`` once per audit, so its
runtime depends on how quickly ``git`` answers.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from smallAntibodyGen.eval_harness import OracleSanityFailure, OracleSanityReport, probability_calibration, run_oracle_sanity
from smallAntibodyGen.eval_harness import oracle_sanity
from smallAntibodyGen.evaluation import portfolio

BUDGETS, FLOORS, LEVELS, DRAWS = (20, 50, 100), (1, 2), (0, 1, 2, 3, 4), (0, 1, 2, 3)
HIT_KEYS = ("requested_hits", "joint_hits", "distinct_joint_hits")
EDGE_TABLE = {"J": (True, True), "R": (True, False), "P": (True, None), "F": (False, None)}
EDGE_BOOKINGS = ["J", "J", "R", "P", "F", "U", "U", None]
EDGE_COUNTS = {"slots": 8, "requested_hits": 4, "joint_hits": 2, "confirmed_misses": 2, "unresolved": 3, "unfilled": 1,
               "repeat_bookings": 2, "distinct_joint_hits": 1, "unresolved_distinct": 2, "possible_joint_hits": 5,
               "possible_distinct_joint_hits": 3}
EDGE_DENOMINATORS = {"slots": 8, "requested_hits": "4/8", "joint_hits": "2/8", "distinct_booked": 5, "distinct_joint_range": [1, 3],
                     "slot_upper_bound": 5}
EDGE_STATUSES = ["joint_hit", "joint_hit", "confirmed_miss", "unresolved", "confirmed_miss", "unresolved", "unresolved", "empty"]
EDGE_REPEATS = [False, True, False, False, False, False, True, False]


def test_the_default_battery_reaches_every_analytical_bound_and_every_interior_mean(tmp_path):
    """One run at the default budgets (20, 50, 100): coverage, the interior cell matrix, the legitimate single-draw improvement, the
    controls, the literal denominator case, the calibration examples and the spread ratios; then the refusals around that run."""
    root = tmp_path / "o"
    report = run_oracle_sanity(root)
    assert isinstance(report, OracleSanityReport)

    # -- coverage: every budget, floor, level and draw, each in its own fresh audit directory
    assert (report.slot_budgets, report.floors) == ((20, 50, 100), (1, 2))
    assert (report.corruption_numerators, report.corruption_denominator) == ((0, 1, 2, 3, 4), 4)
    assert report.draw_schedule["draws"][0] == [0.125, 0.375, 0.625, 0.875]       # (((k + j) % 4) + 0.5) / 4
    assert report.draw_schedule["draws"][1] == [0.375, 0.625, 0.875, 0.125]
    grid = [(o.case, o.budget, o.floor, o.level, o.draw) for o in report.observations if o.case in ("single_request", "conditioned")]
    assert len(grid) == 240 and set(grid) == {(case, n, f, m, k) for case in ("single_request", "conditioned") for n in BUDGETS
                                              for f in FLOORS for m in LEVELS for k in DRAWS}
    assert len(report.audit_paths) == 260 == len(set(report.audit_paths))          # 240 grid + 3 controls x 6 + 2 edge audits
    assert all(not Path(p).is_absolute() and (root / p / "audit.json").is_file() for p in report.audit_paths)
    assert report.check("loader_custody", "audits_with_verified_freeze_before_read").observed == 260

    # -- the intermediate means, not just the endpoints
    def mean_of(case, metric, n, f):
        return [report.check(case, metric, budget=n, floor=f, level=m).observed for m in LEVELS]
    assert mean_of("single_request", "joint_hits", 20, 1) == [20, 15, 10, 5, 0]
    assert mean_of("single_request", "joint_hits", 50, 1) == [30, 22.5, 15, 7.5, 0]
    assert mean_of("single_request", "requested_hits", 100, 1) == [75, 56.25, 37.5, 18.75, 0]
    assert mean_of("single_request", "joint_hits", 100, 2) == [1, 0.75, 0.5, 0.25, 0]
    assert mean_of("conditioned", "joint_hits.contrast", 20, 1) == [32, 16, 0, -16, -32]      # (1 - 2p)(a + b), a + b = 32

    # -- the interior cell matrix [[15, 3], [5, 9]] (D = 16), in the check AND in every draw the production audit saved to disk
    interior = report.check("conditioned", "joint_hits.mean_matrix", budget=20, floor=1, level=1)
    assert interior.observed == [[15, 3], [5, 9]] == interior.expected
    assert report.check("conditioned", "joint_hits.contrast", budget=20, floor=1, level=1).observed == 16
    for draw in DRAWS:
        saved = json.loads((root / report.observation("conditioned", budget=20, floor=1, level=1, draw=draw).path / "audit.json").read_text())
        assert saved["joint_hits"] == {"request_a": {"column_a": 15, "column_b": 3}, "request_b": {"column_a": 5, "column_b": 9}}

    # -- a single draw may legitimately IMPROVE between adjacent levels (floor 2: slot 0 is corrupted at p=1/4, kept at p=1/2)
    for n in BUDGETS:
        draw_zero = [report.observation("single_request", budget=n, floor=2, level=m, draw=0).matrices["joint_hits"][0][0] for m in LEVELS]
        assert draw_zero == [1, 0, 1, 0, 0]
        assert report.check("single_request", "joint_hits.single_draw_improvement", budget=n, floor=2, level=2).observed == [0, 1]
        assert mean_of("single_request", "joint_hits", n, 2) == [1, 0.75, 0.5, 0.25, 0]       # while the four-draw aggregate never rises

    # -- controls: reversed ranking and full corruption reach 0; the swapped-request fault is negative; the null is exactly flat
    for n in BUDGETS:
        for f in FLOORS:
            for key in HIT_KEYS:
                assert report.check("single_request_reversed", key, budget=n, floor=f, level=0).observed == 0
                assert report.check("single_request", key, budget=n, floor=f, level=4).observed == 0
    assert report.check("swapped_request_fault", "joint_hits.matrix", budget=20, floor=1, level=0).observed == [[0, 12], [20, 0]]
    assert report.check("swapped_request_fault", "joint_hits.contrast", budget=20, floor=1, level=0).observed == -32
    assert report.check("swapped_request_fault", "requested_hits.matrix", budget=100, floor=2, level=0).observed == [[0, 60], [75, 0]]
    assert report.check("swapped_request_fault", "joint_hits.contrast", budget=100, floor=2, level=0).observed == -3
    first_twenty = [f"A{i:03d}" for i in range(1, 21)]
    assert report.check("request_blind_null_control", "frozen_bookings", budget=20, floor=1, level=0).observed == [first_twenty, first_twenty]
    assert report.check("request_blind_null_control", "joint_hits.matrix", budget=20, floor=1, level=0).observed == [[20, 0], [20, 0]]
    assert report.check("request_blind_null_control", "joint_hits.matrix", budget=50, floor=2, level=0).observed == [[1, 0], [1, 0]]
    assert report.check("request_blind_null_control", "requested_hits.matrix", budget=100, floor=1, level=0).observed == [[75, 0], [75, 0]]
    for key in HIT_KEYS:
        assert report.check("request_blind_null_control", f"{key}.contrast", budget=20, floor=1, level=0).observed == 0
        assert report.check("request_blind_null_control", f"{key}.within_column_differences", budget=20, floor=1, level=0).observed == [0, 0]

    # -- the literal 8-slot denominator case, directly and through the public single_request path's SAVED cell
    for case in ("denominators", "denominators_single_request"):
        assert report.check(case, "counts").observed == EDGE_COUNTS
        assert report.check(case, "denominators").observed == EDGE_DENOMINATORS
        assert report.check(case, "slot_statuses").observed == EDGE_STATUSES
        assert report.check(case, "repeat_flags").observed == EDGE_REPEATS
        assert report.check(case, "off_panel_values").observed == {"U": 1.0}
    assert report.check("denominators", "prediction_change_touches_only_the_values").observed is True
    assert report.check("denominators", "prediction_values_after_the_change").observed == {"U": 0.0}
    for key, wanted in (("requested_hits", 4), ("joint_hits", 2), ("distinct_joint_hits", 1)):
        assert report.check("denominators_single_request", f"{key}.matrix").observed == {"edge_target": {"edge_column": wanted}}
    assert report.check("denominators_single_request", "diagonal_minus_off_diagonal").observed is None
    #    [first, first, None] per request at floor 2: slot hits are 2I, distinct hits are I (both in cell reports AND saved audit.json)
    assert report.check("conditioned_distinct_vs_slot", "requested_hits.matrix", floor=2).observed == [[2, 0], [0, 2]]
    assert report.check("conditioned_distinct_vs_slot", "joint_hits.matrix", floor=2).observed == [[2, 0], [0, 2]]
    assert report.check("conditioned_distinct_vs_slot", "distinct_joint_hits.matrix", floor=2).observed == [[1, 0], [0, 1]]
    assert report.check("conditioned_distinct_vs_slot", "requested_hits.published_matrix", floor=2).observed == [[2, 0], [0, 2]]
    assert report.check("conditioned_distinct_vs_slot", "joint_hits.published_matrix", floor=2).observed == [[2, 0], [0, 2]]
    assert report.check("conditioned_distinct_vs_slot", "distinct_joint_hits.published_matrix", floor=2).observed == [[1, 0], [0, 1]]

    # -- calibration, on probability vectors declared here and a report built here (three positives J, R, P and one negative F)
    edge = portfolio.portfolio_report("edge", EDGE_BOOKINGS, EDGE_TABLE, evaluation_column="edge")
    perfect = probability_calibration(edge, {"J": 1.0, "R": 1.0, "P": 1.0, "F": 0.0})
    assert (perfect["ece"], perfect["measured_support"], perfect["bin_support"]) == (0.0, 4, [1, 0, 0, 3])
    half = probability_calibration(edge, {"J": 0.5, "R": 0.5, "P": 0.5, "F": 0.25})        # 0.25 is left-inclusive: bin [.25, .5)
    assert (half["ece"], half["bin_support"]) == (7 / 16, [0, 1, 3, 0])
    inverted = probability_calibration(edge, {"J": 0.0, "R": 0.0, "P": 0.0, "F": 1.0})       # 1.0 falls in the last bin
    assert (inverted["ece"], inverted["bin_support"]) == (1.0, [3, 0, 0, 1])
    raw = probability_calibration(edge, None)
    assert raw["ece"] is None and raw["measured_support"] == 4 and raw["undefined_reason"]
    unmeasured = probability_calibration(portfolio.portfolio_report("none", ["U"], {}, evaluation_column="edge"), {"U": 0.5})
    assert unmeasured["ece"] is None and unmeasured["measured_support"] == 0 and unmeasured["undefined_reason"]
    with pytest.raises(ValueError, match="probability"):                                     # raw policy scores are not probabilities
        probability_calibration(edge, {"J": 5.0, "R": 4.0, "P": 3.0, "F": 2.0})
    assert report.check("calibration", "half.ece").observed == 7 / 16
    assert report.check("calibration", "perfect.bin_support").observed == [1, 0, 0, 3]
    assert report.check("calibration", "inverted.ece").observed == 1.0
    assert report.check("calibration", "raw_scores.ece").observed is None
    assert report.check("calibration", "zero_support.measured_support").observed == 0

    # -- spread, through paired_antigen.evaluate_arm on declared fp64 synthetic units
    assert report.check("spread", "identical.sd_ratio").observed == pytest.approx(1.0, rel=1e-12)
    assert report.check("spread", "quarter.sd_ratio").observed == pytest.approx(0.25, rel=1e-12)
    assert report.check("spread", "flat.sd_ratio").observed == 0.0
    assert report.check("spread", "constant_measured.sd_ratio").observed is None
    assert "measured" in report.check("spread", "constant_measured.sd_ratio_undefined_reason").observed
    assert report.check("spread", "identical.spearman_rho").observed == pytest.approx(1.0, rel=1e-12)
    assert report.check("spread", "quarter.spearman_rho").observed == pytest.approx(1.0, rel=1e-12)
    assert report.check("spread", "flat.spearman_rho").observed is None

    # -- the refusals: a malformed budget set is refused before any audit; a reused directory is a production error, kept as the cause
    for bad in ((), [], (0,), (101,), (True,), (20.0,), (20, 20), (20, "x"), "20", 20, None):
        with pytest.raises(ValueError):
            run_oracle_sanity(tmp_path / "unused", slot_budgets=bad)
    assert not (tmp_path / "unused").exists()
    with pytest.raises(OracleSanityFailure) as reused:
        run_oracle_sanity(root, slot_budgets=(20,))
    assert reused.value.metric == "production_audit" and isinstance(reused.value.__cause__, FileExistsError)


def _break_the_selector_at_half(monkeypatch):
    """The selector stops corrupting at p = 1/2 only: both endpoints (p = 0 and p = 1) still pass."""
    real = oracle_sanity._is_corrupted
    monkeypatch.setattr(oracle_sanity, "_is_corrupted", lambda level, draw: False if level == 2 else real(level, draw))


def _invert_the_conditioned_joint_contrast(monkeypatch):
    """The OBSERVED conditioned joint contrast is negated; the reported cells, the audit calls and the expected values are untouched."""
    real = oracle_sanity._observed_contrast
    monkeypatch.setattr(oracle_sanity, "_observed_contrast",
                        lambda metric, matrix: -real(metric, matrix) if metric == "joint_hits" else real(metric, matrix))


def _substitute_published_distinct_with_slot_hits(monkeypatch):
    """The published audit summary copies joint_hits into distinct_joint_hits while cell reports remain accurate."""
    from smallAntibodyGen.eval_harness import base_audit
    real_summary = base_audit._summary_body

    def mutated(*args, **kwargs):
        doc = dict(real_summary(*args, **kwargs))
        doc["distinct_joint_hits"] = doc["joint_hits"]
        return doc

    monkeypatch.setattr(base_audit, "_summary_body", mutated)


@pytest.mark.parametrize("inject, case, metric, expected, observed, where", [
    pytest.param(_break_the_selector_at_half, "single_request", "requested_hits", 10, 20, {"budget": 20, "floor": 1, "level": 2},
                 id="selector-stops-corrupting-at-p-half"),
    pytest.param(_invert_the_conditioned_joint_contrast, "conditioned", "joint_hits.contrast", 32, -32,
                 {"budget": 20, "floor": 1, "level": 0}, id="inverted-conditioned-joint-contrast"),
    pytest.param(_substitute_published_distinct_with_slot_hits, "conditioned_distinct_vs_slot", "distinct_joint_hits.published_matrix",
                 [[1, 0], [0, 1]], [[2, 0], [0, 2]], {"floor": 2}, id="published-distinct-substituted-with-slot-hits"),
])
def test_the_battery_refuses_each_isolated_fault_with_structured_evidence(inject, case, metric, expected, observed, where, tmp_path,
                                                                           monkeypatch):
    """Fault 1 (budget 20, floor 1, p=1/2): the single-request mean is 20 where (1 - 1/2) * 20 = 10 is required, and 20 is up from 15 at
    p=1/4. Fault 2 (the clean floor-1 oracle, p=0): D = (20 - 0) + (12 - 0) = +32 is required, and the inverted metric reports -32.
    The positive control is the budget-20 part of the positive test above: the same battery, unmutated, passes. Only the corruption rule
    or the observed contrast is replaced; the public audit and report calls and the expected values are the production ones."""
    inject(monkeypatch)
    with pytest.raises(OracleSanityFailure) as caught:
        run_oracle_sanity(tmp_path / "o", slot_budgets=(20,))
    failure = caught.value
    assert isinstance(failure, AssertionError)
    assert (failure.case, failure.metric, failure.expected, failure.observed, failure.where) == (case, metric, expected, observed, where)
    assert metric in str(failure) and case in str(failure)
