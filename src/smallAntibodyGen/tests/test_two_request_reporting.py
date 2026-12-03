"""The first acceptance check: do two named requests survive the whole reporting path?

A tiny deterministic conditioned model is saved, reloaded into a freshly constructed receiver,
asked to nominate under request A and request B, and the frozen ordered lists are joined to a
held-back synthetic assay table by candidate identity. It exercises request encoding, the
checkpoint round trip (FIX-02), the portfolio report (FIX-06) and the paired evaluator (FIX-01).

What is real here: the model, the condition tables and their decoding, ``torch.save`` /
``torch.load``, ``load_checkpoint_state``, the booking artifact (``freeze_bookings``), the reporting
entry point (``report_frozen_bookings`` and ``scripts/report_portfolio.py``) and ``evaluate_arm``.
Every count below comes out of that entry point, from a saved artifact, with the held-back assay
table behind a spy that fails any read made before the bookings are frozen.

What is a stand-in: ``book`` and the feature vectors. The experiment's booking interface and
scorer do not exist at this baseline, so ``book`` is the smallest deterministic interface with
the property the fixture needs -- it receives scores and per-slot draws and NOTHING ELSE. It never
sees the request string or an assay value, which is what makes the on-request advantage evidence
of the model's decoded condition row rather than of the harness. Replace it with the experiment's
selector when that exists; the expectations below do not change.

The fixture needs no learned affinity: the condition rows are set by hand so the request
decides the ranking, which tests whether the request survives the pipeline, nothing more.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from smallAntibodyGen.evaluation.paired_antigen import PairedMeasurement, evaluate_arm
import importlib.util
import json
from itertools import count as _counter
from pathlib import Path

from smallAntibodyGen.evaluation.portfolio import (
    freeze_bookings, load_portfolio_report, portfolio_report, recount_from_inputs, recount_report,
    report_frozen_bookings,
)
from smallAntibodyGen.experiments.her2_routes_conditions import Condition, ConditionSpec

from test_dplm_policy import conditioned

TARGET_A, TARGET_B = "tA", "tB"
SPEC = ConditionSpec(assays=(TARGET_A, TARGET_B))
REQUEST = {"A": Condition(family="affinity", bin="high", assay=TARGET_A),
           "B": Condition(family="affinity", bin="high", assay=TARGET_B)}
THRESHOLD_NM = 10.0  # inclusive: a binary fixture rule. FIX-05 documents the separate tie policy.

# Held-back assay table: (target A KD nM, target B KD nM, downstream pass). 'u' was never measured.
KD = {"a": (2.0, 80.0, True), "b": (70.0, 4.0, True), "c": (55.0, 5.0, False), "s": (5.0, 7.0, True)}
# Candidate "features" for the stand-in scorer: (weight under request A, weight under request B).
# They are independent of the assay table above and are only read through the decoded condition row.
FEATURES = {"a": (40.0, 2.0), "b": (10.0, 28.0), "c": (10.0, 8.0), "s": (20.0, 32.0), "u": (20.0, 30.0)}
# ONE shared sequence of per-slot draws in [0, 1), applied identically to both requests (None leaves the slot explicitly empty).
# The audit refuses per-request draws: with them a list can differ because of the DRAWS and not because of the request, which is
# a confound a specificity comparison cannot afford. This vector reproduces the bookings the old per-request draws gave.
DRAWS = (0.10, 0.35, 0.65, 0.90, None)
SELECTOR_SPEC = {"name": "inverse-cdf-proportional", "version": "1", "params": {}}


def assays_for(request: str):
    """``(requested property passes, downstream passes)`` per measured candidate; u has no row."""
    column = 0 if request == "A" else 1
    return {name: (kd[column] <= THRESHOLD_NM, kd[2]) for name, kd in KD.items()}


def set_condition_rows(model, *, swapped=False):
    """Request A decodes to e0 and request B to e1, through the model's own assay tables.

    ``swapped`` is the intentional fault: the two ENCODED rows exchange places and nothing else moves."""
    with torch.no_grad():
        for table in model._tables():
            table.weight.zero_()
        for name, direction in ((TARGET_A, 1 if swapped else 0), (TARGET_B, 0 if swapped else 1)):
            model.condition_assay.weight[model.condition_spec.assay_order.index(name), direction] = 1.0


def scores_under(model, condition, *, calls=None):
    """Candidate scores that depend on the model's DECODED condition row for ``condition``."""
    if calls is not None:
        calls.append(condition)
    row = model.condition_vector(torch.tensor([model.condition_spec.encode(condition)]))[0, 0, :2]
    return {name: float(torch.dot(torch.tensor(feature), row)) for name, feature in FEATURES.items()}


def book(scores, draws):
    """Stand-in selector. Input: scores and per-slot draws only. Output: the frozen ordered list.

    Each slot picks a candidate with probability proportional to its score, by inverse CDF over
    the candidates in identity order. Identity order (not score order) keeps the draw intervals
    fixed, so the same draw can land on a different candidate under a different request, and a
    candidate can be booked more than once.
    """
    names = sorted(scores)
    total = sum(scores.values())
    edges, running = [], 0.0
    for name in names:
        running += scores[name] / total
        edges.append(running)
    return tuple(None if draw is None else next(n for n, edge in zip(names, edges) if draw < edge)
                 for draw in draws)


class SpyAssays(dict):
    """The held-back assay table. Any read made before the booking artifact exists is a failure."""

    def __init__(self, table, *, frozen_path, reads):
        super().__init__(table)
        self._frozen, self._reads = Path(frozen_path), reads

    def _touch(self, how):
        assert self._frozen.exists(), f"assay outcomes were read ({how}) before the bookings were frozen"
        self._reads.append(how)

    def items(self):
        self._touch("items")
        return super().items()

    def keys(self):
        self._touch("keys")
        return super().keys()

    def values(self):
        self._touch("values")
        return super().values()

    def get(self, key, default=None):
        self._touch("get")
        return super().get(key, default)

    def __getitem__(self, key):
        self._touch("getitem")
        return super().__getitem__(key)

    def __iter__(self):
        self._touch("iter")
        return super().__iter__()


WORKDIR: list = []
_NAMES = _counter()


@pytest.fixture(autouse=True)
def _workdir(tmp_path):
    WORKDIR[:] = [tmp_path]
    yield
    WORKDIR.clear()


def entry_report(booked, own, assay_request):
    """Freeze ``booked`` as ``own``'s list, then report it against ``assay_request``'s thresholds.

    The two calls are separate on purpose, and the assay table is handed over only to the second."""
    frozen = WORKDIR[0] / f"frozen_{own}_{next(_NAMES)}.json"
    freeze_bookings(frozen, own, booked)
    reads: list = []
    spy = SpyAssays(assays_for(assay_request), frozen_path=frozen, reads=reads)
    report = report_frozen_bookings(frozen, spy, aggregation=None)
    assert reads, "the report must actually have read the assay table"
    return report


def count(booked, request, own=None):
    return entry_report(booked, own or request, request)["counts"]


@pytest.fixture()
def models(tmp_path):
    source = conditioned(SPEC)
    set_condition_rows(source)
    state, meta = source.checkpoint_state()
    path = tmp_path / "request-model.pt"
    torch.save({"state": state, "meta": meta}, path)  # a real serialization round trip
    saved = torch.load(path, map_location="cpu", weights_only=True)
    receiver = conditioned(ConditionSpec(assays=(TARGET_B, TARGET_A)))  # same mapping, other input order
    assert torch.equal(receiver.condition_assay.weight, torch.zeros_like(receiver.condition_assay.weight))
    receiver.load_checkpoint_state(saved["state"], saved["meta"])
    return source, receiver, saved


def test_named_requests_give_equivalent_scores_and_bookings_before_and_after_a_real_reload(models):
    source, receiver, _ = models
    for name in "AB":
        before, after = scores_under(source, REQUEST[name]), scores_under(receiver, REQUEST[name])
        assert before == after
        assert book(before, DRAWS) == book(after, DRAWS)
    # The two requests really do decode differently, or the fixture would prove nothing.
    assert scores_under(receiver, REQUEST["A"]) != scores_under(receiver, REQUEST["B"])


def test_a_mismatched_assay_vocabulary_on_reload_is_refused_before_any_scoring(models):
    _, _, saved = models
    calls: list = []
    wrong = conditioned(ConditionSpec(assays=(TARGET_A, "tC")))
    with pytest.raises(ValueError, match="Condition vocabulary mismatch"):
        wrong.load_checkpoint_state(saved["state"], saved["meta"])
        scores_under(wrong, REQUEST["A"], calls=calls)  # never reached
    assert calls == []
    # The refused receiver still holds its untouched zero tables, so even a careless scorer
    # could not have produced a booking from a half-loaded model.
    assert float(wrong.condition_assay.weight.abs().sum()) == 0.0


def test_frozen_bookings_and_the_two_request_report_table(models, tmp_path):
    _, receiver, _ = models
    booked = {name: book(scores_under(receiver, REQUEST[name]), DRAWS) for name in "AB"}
    assert booked["A"] == ("a", "a", "s", "u", None)
    assert booked["B"] == ("b", "c", "s", "u", None)
    rows = {}
    for own in "AB":
        under = {request: count(booked[own], request, own=own) for request in "AB"}
        frozen = tmp_path / f"frozen_{own}.json"
        freeze_bookings(frozen, own, booked[own], provenance={"model": "request-model.pt", "slots": 5})
        path = tmp_path / f"{own}.json"
        report_frozen_bookings(frozen, assays_for(own), output=path)
        saved = load_portfolio_report(path)
        assert recount_report(saved)["matches"] is True  # checked from the saved report, not just the helper
        assert recount_from_inputs(saved, frozen, assays_for(own))["matches"] is True
        counts = saved["counts"]
        rows[own] = (under["A"]["requested_hits"], under["B"]["requested_hits"], counts["joint_hits"],
                     counts["distinct_joint_hits"], counts["possible_distinct_joint_hits"],
                     (counts["repeat_bookings"], counts["unresolved"], counts["unfilled"]))
        assert counts["slots"] == 5 and saved["denominators"]["slots"] == 5
    assert rows["A"] == (3, 1, 3, 2, 3, (1, 1, 1))
    assert rows["B"] == (1, 3, 2, 2, 3, (0, 1, 1))
    # The A column favours the A bookings and the B column favours the B bookings.
    assert rows["A"][0] > rows["B"][0] and rows["B"][1] > rows["A"][1]


def diagonal_advantage(lists):
    """Own-request hits minus the other request's list under the same request, summed over requests."""
    under = {(who, request): count(lists[who], request, own=who)["requested_hits"]
             for who in "AB" for request in "AB"}
    return (under["A", "A"] - under["B", "A"]) + (under["B", "B"] - under["A", "B"])


def test_swapping_only_the_condition_rows_removes_the_advantage_and_the_labels_stay_fixed(models):
    _, receiver, _ = models
    correct = {name: book(scores_under(receiver, REQUEST[name]), DRAWS) for name in "AB"}
    # The intentional fault: each request's slots are filled from the OTHER request's decoded row.
    # The evaluator's row and column labels, assay values and thresholds are not touched.
    faulty = {"A": book(scores_under(receiver, REQUEST["B"]), DRAWS),
              "B": book(scores_under(receiver, REQUEST["A"]), DRAWS)}
    # With ONE shared draw vector the fault is an exact EXCHANGE of the two lists: nothing else can have changed them.
    assert faulty == {"A": correct["B"], "B": correct["A"]}
    assert faulty == {"A": ("b", "c", "s", "u", None), "B": ("a", "a", "s", "u", None)}
    for name in "AB":
        right, wrong = count(correct[name], name), count(faulty[name], name)
        assert right["requested_hits"] == 3 and wrong["requested_hits"] == 1       # 3/5 -> 1/5
        assert right["slots"] == wrong["slots"] == 5
    assert count(correct["A"], "A")["joint_hits"] == 3 and count(correct["B"], "B")["joint_hits"] == 2
    for name in "AB":
        wrong = count(faulty[name], name)
        assert wrong["joint_hits"] == 1 and wrong["distinct_joint_hits"] == 1            # distinct 2 -> 1
        assert count(correct[name], name)["distinct_joint_hits"] == 2
    # Returning the same list for both requests removes the diagonal advantage entirely.
    assert diagonal_advantage(correct) == 4
    assert diagonal_advantage({"A": correct["A"], "B": correct["A"]}) == 0
    assert diagonal_advantage({"A": correct["B"], "B": correct["B"]}) == 0
    assert diagonal_advantage(faulty) < 0  # the fault inverts it: each list now favours the other request


def _measured_cohort():
    """The four measured candidates, as the paired evaluator sees them: log10 KD per target."""
    names = list(KD)
    measured_a = np.array([np.log10(KD[n][0]) for n in names])
    measured_b = np.array([np.log10(KD[n][1]) for n in names])
    return names, measured_a, measured_b, [PairedMeasurement(n, float(x), float(y), float(y - x))
                                          for n, x, y in zip(names, measured_a, measured_b)]


def test_the_paired_evaluator_gives_no_variant_evidence_for_a_float32_constant_offset_but_keeps_a_real_signal():
    names, _, _, measurements = _measured_cohort()
    # Null: the paired scores differ only by a constant added in float32, then rounded.
    a32 = np.array([-34.0, -27.6, -22.3, -10.1], dtype=np.float32)
    b32 = a32 + np.float32(0.3)
    null = evaluate_arm(arm="constant-offset", measurements=measurements, score_semantics="synthetic",
                        scores_a=dict(zip(names, map(float, a32))), scores_b=dict(zip(names, map(float, b32))),
                        score_precision="fp32", permutations=200, bootstrap=200, seed=1)
    primary = null["agreement_primary"]
    assert primary["spearman_rho"] is None and primary["permutation_p"] is None
    assert primary["bootstrap_ci_95"] is None and null["sensitivity"]["resolution"] in {
        "unresolved_at_precision", "constant"}
    # FIX-01's small resolvable signal, on the same evaluator and the same cohort, is preserved.
    delta = np.array([m.delta for m in measurements])
    a64 = np.array([-34.0, -27.6, -22.3, -10.1])
    signal = evaluate_arm(arm="signal", measurements=measurements, score_semantics="synthetic",
                          scores_a=dict(zip(names, a64.tolist())),
                          scores_b=dict(zip(names, (a64 + 0.3 + 1e-3 * delta).tolist())),
                          score_precision="fp64", permutations=200, bootstrap=200, seed=1)
    assert signal["sensitivity"]["resolution"] == "resolved"
    assert signal["agreement_primary"]["spearman_rho"] == pytest.approx(1.0)
    assert signal["agreement_primary"]["permutation_p"] is not None


def test_a_spy_that_would_catch_an_assay_read_before_the_bookings_are_frozen_does_fire(tmp_path):
    """The control for the spy itself: the OLD helper reads outcomes with no artifact in sight."""
    spy = SpyAssays(assays_for("A"), frozen_path=tmp_path / "never-frozen.json", reads=[])
    with pytest.raises(AssertionError, match="before the bookings were frozen"):
        portfolio_report("A", ("a",), spy)


def test_the_reporter_is_never_given_a_way_to_change_the_frozen_order(models, tmp_path):
    _, receiver, _ = models
    booked = book(scores_under(receiver, REQUEST["A"]), DRAWS)
    frozen = tmp_path / "frozen.json"
    freeze_bookings(frozen, "A", booked)
    report = report_frozen_bookings(frozen, assays_for("A"))
    assert [row["booked"] for row in report["slots"]] == list(booked)          # same order, empty slot kept
    assert report["slots"][-1]["status"] == "empty" and report["slots"][-1]["booked"] is None


def _script():
    path = Path(__file__).resolve().parents[3] / "scripts" / "report_portfolio.py"
    spec = importlib.util.spec_from_file_location("report_portfolio_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_command_line_freezes_reports_and_recounts_both_requests(models, tmp_path, capsys):
    cli = _script()
    _, receiver, _ = models
    for own in "AB":
        booked = book(scores_under(receiver, REQUEST[own]), DRAWS)
        (tmp_path / f"list_{own}.json").write_text(json.dumps(list(booked)))
        (tmp_path / f"assays_{own}.json").write_text(json.dumps(
            {k: list(v) for k, v in assays_for(own).items()}))
        assert cli.main(["freeze", "--request", own, "--bookings", str(tmp_path / f"list_{own}.json"),
                         "--output", str(tmp_path / f"frozen_{own}.json")]) == 0
        assert cli.main(["report", "--bookings", str(tmp_path / f"frozen_{own}.json"),
                         "--assays", str(tmp_path / f"assays_{own}.json"),
                         "--output", str(tmp_path / f"report_{own}.json")]) == 0
        assert cli.main(["recount", "--report", str(tmp_path / f"report_{own}.json"),
                         "--bookings", str(tmp_path / f"frozen_{own}.json"),
                         "--assays", str(tmp_path / f"assays_{own}.json")]) == 0
    saved = {own: json.loads((tmp_path / f"report_{own}.json").read_text()) for own in "AB"}
    assert (saved["A"]["counts"]["requested_hits"], saved["A"]["counts"]["joint_hits"]) == (3, 3)
    assert (saved["B"]["counts"]["requested_hits"], saved["B"]["counts"]["joint_hits"]) == (3, 2)
    assert saved["A"]["denominators"]["requested_hits"] == "3/5"
    capsys.readouterr()

    # An edited 0/1 -> 1/1: take the one-slot report of a confirmed miss and edit its denominator.
    (tmp_path / "list_m.json").write_text(json.dumps(["c"]))
    (tmp_path / "assays_m.json").write_text(json.dumps({"c": [False, None]}))
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list_m.json"),
                     "--output", str(tmp_path / "frozen_m.json")]) == 0
    assert cli.main(["report", "--bookings", str(tmp_path / "frozen_m.json"),
                     "--assays", str(tmp_path / "assays_m.json"), "--output", str(tmp_path / "report_m.json")]) == 0
    report = json.loads((tmp_path / "report_m.json").read_text())
    assert report["denominators"]["requested_hits"] == "0/1"
    report["denominators"]["requested_hits"] = "1/1"
    (tmp_path / "edited_m.json").write_text(json.dumps(report))
    capsys.readouterr()
    assert cli.main(["recount", "--report", str(tmp_path / "edited_m.json")]) == 2
    assert '"matches": false' in capsys.readouterr().out


def test_the_command_line_refuses_an_edited_artifact_a_replaced_file_and_a_half_specified_recount(
        models, tmp_path, capsys):
    cli = _script()
    (tmp_path / "list.json").write_text(json.dumps(["a", None]))
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 0
    (tmp_path / "other.json").write_text(json.dumps(["b", None]))
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "other.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 2          # a different list at the same path
    document = json.loads((tmp_path / "frozen.json").read_text())
    document["bookings"][0] = "b"
    (tmp_path / "edited.json").write_text(json.dumps(document))
    (tmp_path / "assays.json").write_text(json.dumps({"a": [True, True]}))
    assert cli.main(["report", "--bookings", str(tmp_path / "edited.json"),
                     "--assays", str(tmp_path / "assays.json"), "--output", str(tmp_path / "r.json")]) == 2
    assert not (tmp_path / "r.json").exists()
    assert cli.main(["report", "--bookings", str(tmp_path / "frozen.json"),
                     "--assays", str(tmp_path / "assays.json"), "--output", str(tmp_path / "r.json")]) == 0
    assert cli.main(["recount", "--report", str(tmp_path / "r.json"),
                     "--bookings", str(tmp_path / "frozen.json")]) == 2          # --assays missing
    assert "needs both --bookings and --assays" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Cutover cleanup 1: the booking freeze is validated BEFORE any assay file is opened.
# The spy sits on the file-read boundary itself (``Path.open`` and ``builtins.open``), so it sees a premature
# read whichever helper makes it, and every negative case supplies REAL files for it to catch.
# ---------------------------------------------------------------------------

import builtins
import hashlib

FREEZE_BODY = {"schema": "frozen-bookings/1", "request": "A", "slots": 3, "bookings": ["a", None, "b"],
               "provenance": {}}


def _sha(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def signed(**changes):
    """A freeze document whose digest is CORRECT for its (possibly ill-typed) content."""
    body = {**FREEZE_BODY, **changes}
    return {**body, "sha256": _sha(body)}


class FileReads:
    """Every read of a file under ``root``, in order, taken at the lowest boundary the process has."""

    def __init__(self, monkeypatch, root):
        self.root, self.names = Path(root), []
        real_open, real_path_open = builtins.open, Path.open

        def reading(mode):
            return "r" in mode and not any(flag in mode for flag in "wax+")

        def record(path, mode):
            try:
                inside = Path(path).resolve().is_relative_to(self.root.resolve())
            except (OSError, TypeError, ValueError):
                inside = False
            if inside and reading(mode):
                self.names.append(Path(path).name)

        def spy_open(file, mode="r", *args, **kwargs):
            record(file, mode)
            return real_open(file, mode, *args, **kwargs)

        def spy_path_open(path, mode="r", *args, **kwargs):
            record(path, mode)
            return real_path_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", spy_open)
        monkeypatch.setattr(Path, "open", spy_path_open)

    def of(self, *names):
        return [name for name in self.names if name in names]


INPUT_FILES = ("assays.json", "aliases.json", "raw.json", "units.json", "offpanel.json")


def write_inputs(root):
    """Real held-back and optional report-input files, all valid, so only the freeze can be at fault."""
    (root / "assays.json").write_text(json.dumps({"a": [True, True], "b": [True, False], "a2": [True, True]}))
    (root / "aliases.json").write_text(json.dumps({"a2": "a"}))
    (root / "raw.json").write_text(json.dumps({"a": {"kd": 5.0}, "b": {"kd": 40.0}}))
    (root / "units.json").write_text(json.dumps({"kd": "nM"}))
    (root / "offpanel.json").write_text(json.dumps({"z": 0.25}))


def input_flags(root):
    return ["--aliases", str(root / "aliases.json"), "--aggregation", "all_pass", "--raw", str(root / "raw.json"),
            "--units", str(root / "units.json"), "--off-panel", str(root / "offpanel.json")]


def bad_freezes(root):
    """Name -> a path holding a freeze that must be refused. Each case stands alone."""
    cases = {"missing": root / "no_such_freeze.json"}
    texts = {"truncated": '{"schema": "frozen-bookings/1", "boo', "not_an_object": json.dumps(["a", None]),
             "digest_mismatch": json.dumps({**signed(), "bookings": ["b", None, "a"]}),
             "nan_inside": json.dumps(signed()).replace('"provenance": {}', '"provenance": {"x": NaN}'),
             "empty_request": json.dumps(signed(request="")),
             "request_not_text": json.dumps(signed(request=7)),
             "bookings_a_string": json.dumps(signed(bookings="abc", slots=3)),
             "bookings_a_mapping": json.dumps(signed(bookings={"0": "a"}, slots=1)),
             "booking_not_text": json.dumps(signed(bookings=["a", 5, "b"])),
             "provenance_a_list": json.dumps(signed(provenance=["x"])),
             "provenance_null": json.dumps(signed(provenance=None)),
             "slots_is_boolean": json.dumps(signed(bookings=["a"], slots=True)),
             "slots_is_float": json.dumps(signed(slots=3.0)),
             "slots_negative": json.dumps(signed(bookings=[], slots=-1)),
             "slots_too_many": json.dumps(signed(slots=4))}
    for name, text in texts.items():
        cases[name] = root / f"freeze_{name}.json"
        cases[name].write_text(text)
    return cases


BAD_FREEZE_NAMES = ["missing", "truncated", "not_an_object", "digest_mismatch", "nan_inside", "empty_request",
                    "request_not_text", "bookings_a_string", "bookings_a_mapping", "booking_not_text",
                    "provenance_a_list", "provenance_null", "slots_is_boolean", "slots_is_float",
                    "slots_negative", "slots_too_many"]


@pytest.mark.parametrize("case", BAD_FREEZE_NAMES)
def test_report_refuses_a_bad_freeze_without_opening_a_single_assay_file(case, tmp_path, monkeypatch, capsys):
    cli = _script()
    write_inputs(tmp_path)
    frozen = bad_freezes(tmp_path)[case]
    reads = FileReads(monkeypatch, tmp_path)
    code = cli.main(["report", "--bookings", str(frozen), "--assays", str(tmp_path / "assays.json"),
                     *input_flags(tmp_path), "--output", str(tmp_path / "report.json")])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused:") and "Traceback" not in err
    assert reads.of(*INPUT_FILES) == [], f"{case}: read {reads.of(*INPUT_FILES)} before refusing the freeze"
    assert not (tmp_path / "report.json").exists()


def good_report(cli, root):
    """A saved, correct report beside the frozen list and inputs it came from."""
    write_inputs(root)
    (root / "list.json").write_text(json.dumps(["a", None, "b", "a2"]))
    assert cli.main(["freeze", "--request", "A", "--bookings", str(root / "list.json"),
                     "--output", str(root / "frozen.json")]) == 0
    assert cli.main(["report", "--bookings", str(root / "frozen.json"), "--assays", str(root / "assays.json"),
                     *input_flags(root), "--output", str(root / "saved.json")]) == 0
    return root / "saved.json"


@pytest.mark.parametrize("case", BAD_FREEZE_NAMES)
def test_recount_refuses_a_bad_freeze_without_opening_a_single_assay_file(case, tmp_path, monkeypatch, capsys):
    cli = _script()
    saved = good_report(cli, tmp_path)
    frozen = bad_freezes(tmp_path)[case]
    capsys.readouterr()
    reads = FileReads(monkeypatch, tmp_path)
    code = cli.main(["recount", "--report", str(saved), "--bookings", str(frozen),
                     "--assays", str(tmp_path / "assays.json"), *input_flags(tmp_path)])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused:") and "Traceback" not in err
    assert reads.of(*INPUT_FILES) == [], f"{case}: read {reads.of(*INPUT_FILES)} before refusing the freeze"


def test_a_valid_freeze_is_read_before_each_input_and_every_input_is_read_exactly_once(
        tmp_path, monkeypatch, capsys):
    cli = _script()
    write_inputs(tmp_path)
    (tmp_path / "list.json").write_text(json.dumps(["a", None, "b", "a2"]))
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 0
    reads = FileReads(monkeypatch, tmp_path)
    assert cli.main(["report", "--bookings", str(tmp_path / "frozen.json"),
                     "--assays", str(tmp_path / "assays.json"), *input_flags(tmp_path),
                     "--output", str(tmp_path / "saved.json")]) == 0
    expected = ["frozen.json", "assays.json", "aliases.json", "raw.json", "units.json", "offpanel.json"]
    assert [n for n in reads.names if n in expected] == expected     # freeze first, then each input once
    assert reads.names.count("frozen.json") == 1
    saved = json.loads((tmp_path / "saved.json").read_text())
    assert [row["booked"] for row in saved["slots"]] == ["a", None, "b", "a2"]     # frozen order survives

    reads.names.clear()
    capsys.readouterr()
    assert cli.main(["recount", "--report", str(tmp_path / "saved.json"), "--bookings",
                     str(tmp_path / "frozen.json"), "--assays", str(tmp_path / "assays.json"),
                     *input_flags(tmp_path)]) == 0
    mine = [n for n in reads.names if n in ["saved.json", *expected]]
    assert mine == ["saved.json", *expected]
    assert '"matches": true' in capsys.readouterr().out


@pytest.mark.parametrize("text", ["[]", "null", "123", '"report"', "true"])
def test_a_saved_report_that_is_not_an_object_is_refused_not_a_traceback(text, tmp_path, capsys):
    cli = _script()
    (tmp_path / "saved.json").write_text(text)
    assert cli.main(["recount", "--report", str(tmp_path / "saved.json")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "Traceback" not in err


def test_a_saved_report_of_the_wrong_schema_is_still_refused_by_the_schema_check(tmp_path, capsys):
    cli = _script()
    (tmp_path / "saved.json").write_text(json.dumps({"schema": "something-else/1"}))
    assert cli.main(["recount", "--report", str(tmp_path / "saved.json")]) == 2
    assert "unexpected portfolio report schema" in capsys.readouterr().err


OPTION_FLAGS = [("--aliases", "aliases.json"), ("--aggregation", "all_pass"), ("--raw", "raw.json"),
                ("--units", "units.json"), ("--off-panel", "offpanel.json")]


@pytest.mark.parametrize("flag,value", OPTION_FLAGS)
def test_a_table_only_recount_refuses_each_option_that_only_applies_when_rebuilding(
        flag, value, tmp_path, monkeypatch, capsys):
    cli = _script()
    saved = good_report(cli, tmp_path)
    capsys.readouterr()
    reads = FileReads(monkeypatch, tmp_path)
    argument = value if flag == "--aggregation" else str(tmp_path / value)
    assert cli.main(["recount", "--report", str(saved), flag, argument]) == 2
    assert flag in capsys.readouterr().err
    assert reads.of(*INPUT_FILES) == []


def test_an_ordinary_table_only_recount_still_passes_and_reads_nothing_but_the_report(
        tmp_path, monkeypatch, capsys):
    cli = _script()
    saved = good_report(cli, tmp_path)
    capsys.readouterr()
    reads = FileReads(monkeypatch, tmp_path)
    assert cli.main(["recount", "--report", str(saved)]) == 0
    assert reads.names == ["saved.json"]
    assert '"matches": true' in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["--bookings", "--assays"])
def test_a_recount_given_only_one_of_bookings_and_assays_reads_neither(flag, tmp_path, monkeypatch, capsys):
    cli = _script()
    saved = good_report(cli, tmp_path)
    capsys.readouterr()
    reads = FileReads(monkeypatch, tmp_path)
    target = "frozen.json" if flag == "--bookings" else "assays.json"
    assert cli.main(["recount", "--report", str(saved), flag, str(tmp_path / target)]) == 2
    assert "needs both --bookings and --assays" in capsys.readouterr().err
    assert reads.names == [] or reads.names == ["saved.json"]
    assert reads.of("frozen.json", *INPUT_FILES) == []


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e400", "-1e400"])
@pytest.mark.parametrize("field", ["raw", "assays", "aliases", "units", "off_panel"])
def test_a_nonfinite_number_in_any_input_file_is_refused_and_nothing_is_written(
        field, token, tmp_path, capsys):
    cli = _script()
    write_inputs(tmp_path)
    (tmp_path / "list.json").write_text(json.dumps(["a", "b"]))
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 0
    poisoned = {"raw": ("raw.json", '{"a": {"kd": %s}}'), "assays": ("assays.json", '{"a": [true, %s]}'),
                "aliases": ("aliases.json", '{"a2": %s}'), "units": ("units.json", '{"kd": %s}'),
                "off_panel": ("offpanel.json", '{"z": %s}')}[field]
    (tmp_path / poisoned[0]).write_text(poisoned[1] % token)
    capsys.readouterr()
    assert cli.main(["report", "--bookings", str(tmp_path / "frozen.json"),
                     "--assays", str(tmp_path / "assays.json"), *input_flags(tmp_path),
                     "--output", str(tmp_path / "report.json")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "Traceback" not in err
    assert not (tmp_path / "report.json").exists() and not list(tmp_path.glob("report*.tmp"))


@pytest.mark.parametrize("token", ["NaN", "Infinity", "1e400"])
def test_a_nonfinite_number_in_a_freeze_input_or_provenance_is_refused(token, tmp_path, capsys):
    cli = _script()
    (tmp_path / "list.json").write_text('["a", %s]' % token)
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 2
    (tmp_path / "list.json").write_text('["a"]')
    (tmp_path / "provenance.json").write_text('{"calls": %s}' % token)
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                     "--provenance", str(tmp_path / "provenance.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 2
    assert not (tmp_path / "frozen.json").exists()
    assert capsys.readouterr().err.count("refused:") == 2


def test_a_finite_number_that_is_merely_large_or_exact_is_still_accepted(tmp_path):
    cli = _script()
    write_inputs(tmp_path)
    (tmp_path / "raw.json").write_text('{"a": {"kd": 1.7976931348623157e308, "k2": 1e-320, "n": 12345678901234567890}}')
    (tmp_path / "units.json").write_text('{"kd": "nM", "k2": "nM", "n": null}')
    (tmp_path / "list.json").write_text('["a"]')
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 0
    assert cli.main(["report", "--bookings", str(tmp_path / "frozen.json"), "--assays", str(tmp_path / "assays.json"),
                     "--raw", str(tmp_path / "raw.json"), "--units", str(tmp_path / "units.json"),
                     "--output", str(tmp_path / "report.json")]) == 0


@pytest.mark.parametrize("command,flag,text", [
    ("freeze", "--bookings", '{"a": 1}'), ("freeze", "--bookings", '"a"'), ("freeze", "--bookings", "null"),
    ("freeze", "--provenance", "[]"), ("freeze", "--provenance", "7"),
    ("report", "--assays", "[]"), ("report", "--assays", "null"), ("report", "--aliases", "[]"),
    ("report", "--raw", "[1]"), ("report", "--units", '"nM"'), ("report", "--off-panel", "[]"),
    ("recount", "--assays", "[]"), ("recount", "--raw", "[]"),
])
def test_every_input_file_is_checked_for_its_top_level_json_type(command, flag, text, tmp_path, capsys):
    cli = _script()
    saved = good_report(cli, tmp_path)
    (tmp_path / "wrong.json").write_text(text)
    capsys.readouterr()
    wrong = str(tmp_path / "wrong.json")
    if command == "freeze":
        files = {"--bookings": str(tmp_path / "list.json")}
        files[flag] = wrong
        argv = ["freeze", "--request", "A", *[x for kv in files.items() for x in kv],
                "--output", str(tmp_path / "again.json")]
    elif command == "report":
        files = {"--bookings": str(tmp_path / "frozen.json"), "--assays": str(tmp_path / "assays.json")}
        files[flag] = wrong
        argv = ["report", *[x for kv in files.items() for x in kv], "--output", str(tmp_path / "again.json")]
    else:
        files = {"--bookings": str(tmp_path / "frozen.json"), "--assays": str(tmp_path / "assays.json")}
        files[flag] = wrong
        argv = ["recount", "--report", str(saved), *[x for kv in files.items() for x in kv]]
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "JSON" in err and "Traceback" not in err
    assert not (tmp_path / "again.json").exists()


def test_a_json_object_with_a_repeated_key_is_refused_rather_than_silently_keeping_the_last(tmp_path, capsys):
    cli = _script()
    write_inputs(tmp_path)
    (tmp_path / "list.json").write_text('["a"]')
    assert cli.main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                     "--output", str(tmp_path / "frozen.json")]) == 0
    (tmp_path / "assays.json").write_text('{"a": [false, false], "a": [true, true]}')
    capsys.readouterr()
    assert cli.main(["report", "--bookings", str(tmp_path / "frozen.json"),
                     "--assays", str(tmp_path / "assays.json"), "--output", str(tmp_path / "r.json")]) == 2
    assert "repeats the key" in capsys.readouterr().err and not (tmp_path / "r.json").exists()


# ---------------------------------------------------------------------------
# The first public runner (``eval_harness.base_audit``): the same two requests, now through ONE entry point
# that reloads a saved policy, scores, selects, freezes, and only then reads assays to report a two-by-two table.
#
# What is real: the conditioned model and its condition tables, ``save_checkpoint`` / ``load_checkpoint``
# (``torch.save``), the vocabulary check on reload, the freeze and the deferred-read report.
# What is a stand-in: the per-candidate FEATURES (a candidate's score is its feature vector dotted with the
# DECODED condition row, exactly as above), the selector ``book``, and the assay table. The scoring mode is
# therefore tagged ``synthetic``: this is an implementation check, not evidence about any model or panel.
# ---------------------------------------------------------------------------

from smallAntibodyGen.eval_harness import AuditRequest, EligibleFrame, freeze_requests, report_requests, run_base_audit
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.policies import (
    AntibodySequence, PolicyCapabilities, ScoreDirection, ScoredSequences, ScoringMode,
)
from smallAntibodyGen.policies.dplm import DPLMPolicy

H, L = serial.HEAVY, serial.LIGHT
#: Paired, variable-length candidates. Chains and edit sites differ in length and number, on purpose.
SEQS = {
    "a": AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2))),
    "b": AntibodySequence("QVQLQESGPGLVKPSE", "EIVLTQSPG", edit_sites=((H, 5),)),
    "c": AntibodySequence("EVQLVESGGGLVQ", "DIVMTQSPDSLAV", edit_sites=((H, 4), (H, 6))),
    "s": AntibodySequence("QVQLVQSGAEVK", "SYELTQPPSV", edit_sites=((L, 3),)),
    "u": AntibodySequence("EVQLLESGGGLVQPGG", "AIQLTQSPSS", edit_sites=((H, 8), (L, 1))),
}
FEATURE_OF = {SEQS[name].identity(): FEATURES[name] for name in SEQS}
REQUESTS = [AuditRequest("A", REQUEST["A"], "kd_tA"), AuditRequest("B", REQUEST["B"], "kd_tB")]
COLUMN_REQUEST = {"kd_tA": "A", "kd_tB": "B"}
SCORER_CALL_BUDGET, SLOT_BUDGET = 5, 5


class RowPolicy(DPLMPolicy):
    """The real adapter (checkpoints, vocabulary, identity) with the fixture's own scoring arithmetic."""

    def __init__(self, model, events=None):
        super().__init__(model, name="condition-row-fixture")
        self.scoring_calls, self.events = 0, [] if events is None else events

    @property
    def capabilities(self):
        return PolicyCapabilities(family="masked_diffusion", default_scoring_mode=ScoringMode.SYNTHETIC,
                                  supports_exact_logprob=False, supports_bf16=False, supports_conditions=True)

    def score_sequences(self, seqs):
        self.scoring_calls += len(seqs)
        values = []
        for seq in seqs:
            self.events.append(f"score:{seq.condition.assay}")
            row = self.model.condition_vector(torch.tensor([self.model.condition_spec.encode(seq.condition)]))[0, 0, :2]
            values.append(float(torch.dot(torch.tensor(FEATURE_OF[seq.identity()]), row)))
        return ScoredSequences(tuple(values), ScoringMode.SYNTHETIC, ScoreDirection.HIGHER_IS_BETTER, calls=len(values),
                               detail="fixture: candidate feature vector . decoded condition row")


class TracedLoader:
    """The held-back assay tables. A read made before every freeze is on disk is a failure."""

    def __init__(self, directory, events=None):
        self.directory, self.columns, self.events = Path(directory), [], [] if events is None else events

    def __call__(self, column):
        # The FIRST statement: a call is recorded before anything can raise, so a refused audit cannot hide a read behind an assertion.
        self.columns.append(column)
        self.events.append(f"read:{column}")
        frozen = sorted(self.directory.glob("frozen_*.json"))
        assert len(frozen) == 2, f"assay column {column!r} was read with {len(frozen)} of 2 lists frozen"
        return assays_for(COLUMN_REQUEST[column])


def stand_in_selector(scores, draws):
    """Scores and draws only: this function never sees a request name or an assay value."""
    return book(dict(scores), draws)


def make_frame():
    return EligibleFrame.lock(SEQS)


@pytest.fixture()
def saved_policy(tmp_path):
    source = conditioned(SPEC)
    set_condition_rows(source)
    path = tmp_path / "request-model.pt"
    RowPolicy(source).save_checkpoint(path)
    return path


def fresh_receiver(events=None, spec=None):
    return RowPolicy(conditioned(spec or ConditionSpec(assays=(TARGET_B, TARGET_A))), events)


def audit(tmp_path, checkpoint, *, selector=stand_in_selector, receiver=None, events=None, **overrides):
    events = [] if events is None else events
    receiver = receiver or fresh_receiver(events)
    loader = TracedLoader(tmp_path, events)
    result = run_base_audit(
        receiver, make_frame(), REQUESTS, scorer_call_budget=SCORER_CALL_BUDGET, slot_budget=SLOT_BUDGET,
        draws=DRAWS, selector=selector, selector_spec=SELECTOR_SPEC, assay_loader=loader, directory=tmp_path,
        checkpoint=checkpoint, **overrides)
    return result, receiver, loader, events


def test_the_public_runner_reports_the_expected_two_by_two_table_from_a_fresh_reload(tmp_path, saved_policy):
    result, receiver, loader, events = audit(tmp_path, saved_policy)
    hits = result["requested_hits"]
    assert [[hits[own][column] for column in ("kd_tA", "kd_tB")] for own in "AB"] == [[3, 1], [1, 3]]
    assert (result["joint_hits"]["A"]["kd_tA"], result["joint_hits"]["B"]["kd_tB"]) == (3, 2)
    own = {name: result["reports"][name][f"kd_t{name}"]["counts"] for name in "AB"}
    assert [own[n]["distinct_joint_hits"] for n in "AB"] == [2, 2]
    assert [(own[n]["repeat_bookings"], own[n]["unresolved"], own[n]["unfilled"]) for n in "AB"] == [(1, 1, 1), (0, 1, 1)]
    assert all(counts["slots"] == 5 for counts in own.values())
    booked = {n: tuple(row["booked"] for row in result["reports"][n][f"kd_t{n}"]["slots"]) for n in "AB"}
    assert booked == {"A": ("a", "a", "s", "u", None), "B": ("b", "c", "s", "u", None)}       # the frozen order, empty slot kept
    assert receiver.scoring_calls == 10                                                          # 5 candidates x 2 requests


def test_the_audit_binds_request_model_frame_budget_and_the_separate_evaluation_column(tmp_path, saved_policy):
    result, receiver, loader, _ = audit(tmp_path, saved_policy)
    summary = json.loads(Path(result["audit"]).read_text())
    protocol = json.loads((tmp_path / "evaluation_protocol.json").read_text())
    manifest = json.loads((tmp_path / "freeze_manifest.json").read_text())
    assert summary["schema"] == "base-audit/1" and protocol["eligible_frame_sha256"] == make_frame().digest()
    assert [(r["name"], r["column"]) for r in protocol["requests"]] == [("A", "kd_tA"), ("B", "kd_tB")]
    assert protocol["draws"]["values"] == list(DRAWS) and protocol["selector"] == SELECTOR_SPEC | {"params": {}}
    freezes = {entry["request"]: portfolio_artifact(tmp_path / entry["path"]) for entry in manifest["freezes"]}
    assert [entry["path"] for entry in manifest["freezes"]] == ["frozen_0.json", "frozen_1.json"]    # index-based names
    for name, artifact in freezes.items():
        provenance = artifact["provenance"]
        assert artifact["request"] == name                                                       # the booking request
        assert provenance["eligible_frame_sha256"] == protocol["eligible_frame_sha256"]
        assert provenance["evaluation_protocol_sha256"] == protocol["sha256"]                    # the rules are bound INTO the freeze
        assert provenance["scorer_call_budget"] == 5 and provenance["scorer_calls"] == 5 and provenance["slot_budget"] == 5
        assert provenance["model"]["state_sha256"] == receiver.state_sha256() == manifest["policy"]["state_sha256"]
        assert provenance["model"]["condition_vocabulary_sha256"]
        assert provenance["scoring"]["mode"] == "synthetic" and provenance["scoring"]["direction"] == "higher_is_better"
        assert provenance["benchmark_grade"] is False and manifest["benchmark_grade"] is False   # a fixture says so, in the freeze
        assert provenance["checkpoint_sha256"] == hashlib.sha256(saved_policy.read_bytes()).hexdigest() == manifest["checkpoint_sha256"]
        assert "kd_t" not in json.dumps(provenance)                                              # the column is not in the freeze
        assert provenance["booked_identities"] == {i: SEQS[i].identity() for i in set(artifact["bookings"]) - {None}}
    assert {a["provenance"]["draws_sha256"] for a in freezes.values()} == {portfolio_digest(list(DRAWS))}
    rows = {(r["booking_request"], r["evaluation_column"]): r for r in summary["reports"]}
    assert set(rows) == {("A", "kd_tA"), ("A", "kd_tB"), ("B", "kd_tA"), ("B", "kd_tB")}
    for (own, column), row in rows.items():
        assert row["freeze_sha256"] == freezes[own]["sha256"]                                    # booking identity preserved
        assert row["path"] == f"report_{'AB'.index(own)}_{('kd_tA', 'kd_tB').index(column)}.json"   # index-based: names live in the JSON
        assert not Path(row["path"]).is_absolute() and "/" not in row["path"]
    assert rows["A", "kd_tA"]["assay_table_sha256"] == rows["B", "kd_tA"]["assay_table_sha256"]   # one table per column
    assert rows["A", "kd_tA"]["assay_table_sha256"] != rows["A", "kd_tB"]["assay_table_sha256"]
    for (own, column), row in rows.items():                                                      # each saved report recounts from its inputs
        saved = load_portfolio_report(tmp_path / row["path"])
        assert saved["evaluation_column"] == column and saved["request"] == own
        assert recount_report(saved)["matches"] is True
        assert recount_from_inputs(saved, tmp_path / ("frozen_0.json" if own == "A" else "frozen_1.json"),
                                   assays_for(COLUMN_REQUEST[column]), evaluation_column=column)["matches"] is True


def portfolio_artifact(path):
    return json.loads(Path(path).read_text())


def portfolio_digest(value):
    from smallAntibodyGen.policies.base import digest
    return digest(value)


def test_no_assay_is_read_until_both_lists_are_frozen_and_each_column_is_read_once(tmp_path, saved_policy):
    events: list = []
    result, _, loader, events = audit(tmp_path, saved_policy, events=events)
    first_read = next(i for i, e in enumerate(events) if e.startswith("read:"))
    assert all(e.startswith("score:") for e in events[:first_read]) and first_read == 10        # all scoring precedes any read
    assert sorted(loader.columns) == ["kd_tA", "kd_tB"] and result["assay_columns_read"] == loader.columns


def _booked_lists(result):
    return {name: tuple(row["booked"] for row in result["reports"][name][f"kd_t{name}"]["slots"]) for name in "AB"}


def test_swapping_only_the_encoded_condition_rows_exchanges_the_two_lists_and_drops_own_and_joint_hits_to_one_in_five(
        tmp_path, saved_policy):
    (tmp_path / "normal").mkdir()
    (tmp_path / "swapped").mkdir()
    normal, *_ = audit(tmp_path / "normal", saved_policy)
    swapped = conditioned(SPEC)
    set_condition_rows(swapped, swapped=True)
    path = tmp_path / "swapped.pt"
    RowPolicy(swapped).save_checkpoint(path)
    result, *_ = audit(tmp_path / "swapped", path)
    assert (result["requested_hits"]["A"]["kd_tA"], result["requested_hits"]["B"]["kd_tB"]) == (1, 1)
    assert (result["joint_hits"]["A"]["kd_tA"], result["joint_hits"]["B"]["kd_tB"]) == (1, 1)
    # draws, request labels and assay columns are the ones used above; only the encoded rows differ. With ONE shared draw vector
    # that changes nothing but WHICH row each request decodes to, so the two lists are exactly exchanged.
    assert [r.column for r in REQUESTS] == ["kd_tA", "kd_tB"] and DRAWS == (0.10, 0.35, 0.65, 0.90, None)
    assert _booked_lists(result) == {"A": _booked_lists(normal)["B"], "B": _booked_lists(normal)["A"]}
    # The fault inverts the advantage: each list now favours the OTHER request's column. The row-reversal of the correct
    # [[3,1],[1,3]] is [[1,3],[3,1]]; the old [[1,3],[4,1]] existed only because the requests used different draws.
    hits = result["requested_hits"]
    assert [[hits[own][column] for column in ("kd_tA", "kd_tB")] for own in "AB"] == [[1, 3], [3, 1]]


def test_the_same_booking_list_under_both_requests_has_zero_diagonal_advantage(tmp_path, saved_policy):
    constant = ("a", "a", "s", "u", None)
    result, *_ = audit(tmp_path, saved_policy, selector=lambda scores, draws: constant)
    hits = result["requested_hits"]
    assert hits["A"] == hits["B"]
    assert (hits["A"]["kd_tA"] - hits["B"]["kd_tA"]) + (hits["B"]["kd_tB"] - hits["A"]["kd_tB"]) == 0


def test_a_same_size_incompatible_checkpoint_vocabulary_is_refused_with_zero_scoring_calls(tmp_path, saved_policy):
    events: list = []
    wrong = fresh_receiver(events, spec=ConditionSpec(assays=(TARGET_A, "tC")))        # two assays, like the checkpoint's
    loader = TracedLoader(tmp_path, events)
    with pytest.raises(ValueError, match="Condition vocabulary mismatch"):
        run_base_audit(wrong, make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector_spec=SELECTOR_SPEC,
                       selector=stand_in_selector, assay_loader=loader, directory=tmp_path, checkpoint=saved_policy)
    assert wrong.scoring_calls == 0 and events == [] and loader.columns == []
    assert not list(tmp_path.glob("frozen_*.json")) and not list(tmp_path.glob("report_*.json"))
    assert float(wrong.model.condition_assay.weight.abs().sum()) == 0.0                         # still the untouched zero tables


def test_a_policy_that_does_not_name_a_requested_assay_is_refused_before_scoring(tmp_path):
    events: list = []
    unaware = fresh_receiver(events, spec=ConditionSpec(assays=(TARGET_A, "tC")))              # no tB row at all
    with pytest.raises(ValueError, match="not in the policy's condition vocabulary"):
        freeze_requests(unaware, make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector_spec=SELECTOR_SPEC,
                        selector=stand_in_selector, directory=tmp_path)
    assert unaware.scoring_calls == 0 and not list(tmp_path.glob("frozen_*.json"))


@pytest.mark.parametrize("damage", ["edited", "replaced_by_another_valid_list", "missing", "garbled"])
def test_an_invalid_freeze_is_refused_before_a_single_assay_read(damage, tmp_path, saved_policy):
    policy = fresh_receiver()
    policy.load_checkpoint(saved_policy)
    frozen = freeze_requests(policy, make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector_spec=SELECTOR_SPEC,
                             selector=stand_in_selector, directory=tmp_path)
    target = frozen.directory / frozen.freezes[1]["path"]                                        # the SECOND list: A alone is fine
    if damage == "edited":
        document = json.loads(target.read_text())
        document["bookings"][0] = "a"
        target.write_text(json.dumps(document))
    elif damage == "replaced_by_another_valid_list":
        other = tmp_path / "other"
        other.mkdir()
        freeze_bookings(other / "frozen_B.json", "B", ["a", "a", "a", "a", "a"])      # a VALID artifact, but not the frozen one
        target.write_bytes((other / "frozen_B.json").read_bytes())
    elif damage == "missing":
        target.unlink()
    else:
        target.write_text("{not json")
    loader = TracedLoader(tmp_path)
    with pytest.raises((ValueError, OSError)):
        report_requests(frozen, loader)
    assert loader.columns == [] and not list(tmp_path.glob("report_*.json")) and not (tmp_path / "audit.json").exists()


def test_a_wrong_eligible_frame_a_low_budget_and_a_bad_draw_are_refused_before_scoring(tmp_path, saved_policy):
    policy = fresh_receiver()
    policy.load_checkpoint(saved_policy)
    kwargs = dict(scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector=stand_in_selector, selector_spec=SELECTOR_SPEC,
                  directory=tmp_path)
    with pytest.raises(ValueError, match="not the locked one"):
        freeze_requests(policy, make_frame(), REQUESTS, expected_frame_sha256="0" * 64, **kwargs)
    with pytest.raises(ValueError, match="cannot score"):
        freeze_requests(policy, make_frame(), REQUESTS, **{**kwargs, "scorer_call_budget": 4})
    with pytest.raises(ValueError, match="draws"):
        freeze_requests(policy, make_frame(), REQUESTS, **{**kwargs, "slot_budget": 4})
    with pytest.raises(ValueError, match="draw is None or"):
        freeze_requests(policy, make_frame(), REQUESTS, **{**kwargs, "draws": (0.1, 0.2, 1.5, 0.3, None)})
    with pytest.raises(ValueError, match="two named requests"):
        freeze_requests(policy, make_frame(), REQUESTS[:1], **kwargs)
    with pytest.raises(ValueError, match="same condition"):
        freeze_requests(policy, make_frame(), [REQUESTS[0], AuditRequest("B", REQUEST["A"], "kd_tB")], **kwargs)
    assert policy.scoring_calls == 0 and not list(tmp_path.glob("frozen_*.json"))      # every refusal above came first
    # A selector's answer can only be judged after scoring; it is still refused before ANY list is written.
    with pytest.raises(ValueError, match="eligible id"):
        freeze_requests(policy, make_frame(), REQUESTS, **{**kwargs, "selector": lambda scores, draws: ("zz",) * 5})
    assert not list(tmp_path.glob("frozen_*.json"))
    expected = make_frame().digest()
    freeze_requests(policy, make_frame(), REQUESTS, expected_frame_sha256=expected, **kwargs)     # the control: all valid


def test_a_frame_must_be_one_candidate_per_id_with_no_request_attached():
    with pytest.raises(ValueError, match="repeats"):
        EligibleFrame(("a", "a"), {"a": SEQS["a"]})
    with pytest.raises(ValueError, match="exactly one sequence"):
        EligibleFrame(("a", "b"), {"a": SEQS["a"]})
    with pytest.raises(ValueError, match="carries no request"):
        EligibleFrame.lock({"a": AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3),), condition=REQUEST["A"])})
    assert make_frame().digest() != EligibleFrame.lock({**SEQS, "u": SEQS["u"].__class__("EVQLLESGGGLVQPGA", "AIQLTQSPSS", edit_sites=((H, 8),))}).digest()


def test_a_selector_sees_only_scores_and_draws_so_the_request_cannot_reach_a_list_except_through_the_model(tmp_path, saved_policy):
    seen = []

    def spy(scores, draws):
        seen.append((dict(scores), tuple(draws)))
        return book(dict(scores), draws)

    audit(tmp_path, saved_policy, selector=spy)
    # Four calls: A then B, then B then A AGAIN. The repeat is the check that the selector is a pure function of what it is
    # given (a selector with a counter or its own randomness could otherwise tell its first call from its second).
    assert [set(scores) for scores, _ in seen] == [set("abcsu")] * 4
    assert [draws for _, draws in seen] == [DRAWS] * 4                                          # ONE shared vector, every call
    assert all(isinstance(v, float) for scores, _ in seen for v in scores.values())
    assert seen[0][0] != seen[1][0]                                                              # the two requests scored differently
    assert seen[2] == seen[1] and seen[3] == seen[0]                                             # and a repeat sees exactly what it saw
