import numpy as np
import pytest

from smallAntibodyGen.evaluation.portfolio import (
    freeze_bookings, load_frozen_bookings, load_portfolio_report, measured_portfolio, portfolio_report,
    recount_from_inputs, recount_report, report_frozen_bookings, save_portfolio_report,
)


def test_oracle_and_progressively_corrupted_bookings_at_fixed_primary_yield():
    assays = {"a": (True, True), "b": (True, True), "c": (True, False), "d": (True, False)}
    batches = [("a", "b"), ("a", "c"), ("c", "d")]
    runs = [measured_portfolio(batch, assays) for batch in batches]
    assert [run["requested_hits"] for run in runs] == [2, 2, 2]
    assert [run["distinct_joint_hits"] for run in runs] == [2, 1, 0]
    repeated = measured_portfolio(["a", "a"], assays)
    assert repeated["distinct_joint_hits"] == 1 and repeated["joint_hits"] == 2


def test_missing_measurements_known_failures_and_empty_slots():
    assays = {"a": (np.bool_(True), True), "b": (True, None), "c": (False, None), "d": (None, False)}
    # Changed expectation: the report now also states the distinct-identity unresolved count and
    # the distinct upper bound. By hand: unresolved identities are {b, unseen} = 2, and the
    # distinct upper bound is |{a} U {b, unseen}| = 3. Every slot-level value is unchanged.
    assert measured_portfolio(["a", "a", "b", "c", "d", "unseen", None], assays) == {
        "slots": 7, "requested_hits": 3, "joint_hits": 2, "confirmed_misses": 2,
        "unresolved": 2, "unfilled": 1, "repeat_bookings": 1, "distinct_joint_hits": 1,
        "possible_joint_hits": 4, "unresolved_distinct": 2, "possible_distinct_joint_hits": 3,
    }
    with pytest.raises(ValueError):
        measured_portfolio(["x"], {"x": ("negative", True)})


# ---------------------------------------------------------------------------
# FIX-06: slots versus distinct identities, from the helper and from the saved report.
# ---------------------------------------------------------------------------

def test_two_bookings_of_one_confirmed_hit_are_two_slots_and_one_distinct_hit():
    counts = measured_portfolio(["a", "a"], {"a": (True, True)})
    assert (counts["joint_hits"], counts["repeat_bookings"], counts["distinct_joint_hits"],
            counts["possible_distinct_joint_hits"], counts["possible_joint_hits"]) == (2, 1, 1, 1, 2)


MIXED = ["a", "a", "b", "b", "c", None]
MIXED_ASSAYS = {"a": (True, True), "b": (True, None), "c": (False, None)}


def test_the_mixed_ticket_example_from_the_helper_and_from_the_saved_report(tmp_path):
    expected = {"slots": 6, "requested_hits": 4, "joint_hits": 2, "unresolved": 2, "confirmed_misses": 1,
                "unfilled": 1, "repeat_bookings": 2, "possible_joint_hits": 4, "distinct_joint_hits": 1,
                "unresolved_distinct": 1, "possible_distinct_joint_hits": 2}
    assert measured_portfolio(MIXED, MIXED_ASSAYS) == expected
    report = portfolio_report("request-A", MIXED, MIXED_ASSAYS,
                              raw_values={"a": {"kd_nM": 2.0}, "b": {"kd_nM": 4.0}, "c": {"kd_nM": 55.0}},
                              units={"kd_nM": "nM"}, off_panel_predictions={"z": 0.7})
    path = tmp_path / "report.json"
    save_portfolio_report(path, report)
    saved = load_portfolio_report(path)
    assert saved["counts"] == expected
    assert saved["denominators"]["requested_hits"] == "4/6" and saved["denominators"]["joint_hits"] == "2/6"
    assert saved["denominators"]["distinct_joint_range"] == [1, 2]  # "1 to 2", as the ticket states
    assert saved["denominators"]["slot_upper_bound"] == 4
    # An independent recount from the saved slot table agrees, and so does a tampered report not.
    # Changed expectation: the recount also returns the denominators it derived and a (here empty)
    # list of mismatches, so a failure says which stored value disagrees and with what.
    recount = recount_report(saved)
    assert recount["matches"] is True and recount["recomputed"] == expected and recount["mismatches"] == []
    assert recount["recomputed_denominators"]["distinct_joint_range"] == [1, 2]
    saved["counts"]["joint_hits"] += 1
    assert recount_report(saved)["matches"] is False
    # Raw values and units sit beside the verdicts; predictions stay out of every count.
    first = saved["slots"][0]
    assert first["raw"] == {"kd_nM": 2.0} and saved["units"] == {"kd_nM": "nM"}
    assert saved["slots"][-1]["status"] == "empty" and saved["slots"][-1]["raw"] is None
    assert saved["off_panel_predictions"]["values"] == {"z": 0.7}
    assert "z" not in {row["identity"] for row in saved["slots"]}
    save_portfolio_report(path, report)  # an identical rewrite is fine...
    with pytest.raises(FileExistsError):
        save_portfolio_report(path, portfolio_report("request-A", ["a"], MIXED_ASSAYS))  # ...a different one is not


def test_an_unresolved_booking_still_consumes_a_slot_in_every_denominator():
    # FIX-03's "report with an unresolved booking that still consumes a slot".
    counts = measured_portfolio(["a", "u", None], {"a": (True, True)})
    assert counts["slots"] == 3 and counts["unresolved"] == 1 and counts["unfilled"] == 1
    assert counts["joint_hits"] == 1 and counts["possible_joint_hits"] == 2
    report = portfolio_report("A", ["a", "u", None], {"a": (True, True)})
    assert report["denominators"]["joint_hits"] == "1/3" and len(report["slots"]) == 3


@pytest.mark.parametrize("bad", ["abc", b"abc", bytearray(b"ab"), {"a", "b"}, {"a": 1}, 7, iter(())])
def test_bookings_must_be_an_ordered_sequence_not_a_string_or_a_set(bad):
    with pytest.raises(ValueError, match="ordered sequence"):
        measured_portfolio(bad, {"a": (True, True)})


@pytest.mark.parametrize("entry", ["", 3, b"a", ("a",)])
def test_a_booked_entry_must_be_a_nonempty_identity_or_the_explicit_empty_value(entry):
    with pytest.raises(ValueError, match="nonempty identity"):
        measured_portfolio(["a", entry], {"a": (True, True)})


def test_aliases_are_normalised_before_distinct_counting_and_chains_are_refused():
    assays = {"canon": (True, True), "other": (True, None)}
    counts = measured_portfolio(["canon", "alias-1", "alias-2", "other"], assays,
                                aliases={"alias-1": "canon", "alias-2": "canon"})
    assert counts["joint_hits"] == 3 and counts["repeat_bookings"] == 2
    assert counts["distinct_joint_hits"] == 1 and counts["possible_distinct_joint_hits"] == 2
    without = measured_portfolio(["canon", "alias-1", "alias-2", "other"], assays)
    assert without["distinct_joint_hits"] == 1 and without["unresolved_distinct"] == 3  # aliases looked like new antibodies
    with pytest.raises(ValueError, match="chains"):
        measured_portfolio(["a"], {}, aliases={"a": "b", "b": "c"})
    with pytest.raises(ValueError, match="nonempty identity strings"):
        measured_portfolio(["a"], {}, aliases={"a": ""})


def test_alias_rows_that_disagree_are_a_visible_ambiguous_join_decided_by_the_frozen_rule():
    # One antibody assayed under two names, with conflicting results.
    assays = {"alias": (True, True), "canon": (False, True)}
    aliases = {"alias": "canon"}
    with pytest.raises(ValueError, match="freeze the aggregation rule"):
        measured_portfolio(["alias"], assays, aliases=aliases)
    strict = portfolio_report("A", ["alias", "canon"], assays, aliases=aliases, aggregation="all_pass")
    lenient = portfolio_report("A", ["alias", "canon"], assays, aliases=aliases, aggregation="any_pass")
    assert strict["counts"]["confirmed_misses"] == 2 and strict["counts"]["joint_hits"] == 0
    assert lenient["counts"]["joint_hits"] == 2 and lenient["counts"]["distinct_joint_hits"] == 1
    for report in (strict, lenient):
        assert report["joins"]["ambiguous"][0]["identity"] == "canon"
        assert report["joins"]["ambiguous"][0]["assay_keys"] == ["alias", "canon"]
        assert report["joins"]["merged_rows"] == [{"identity": "canon", "assay_keys": ["alias", "canon"]}]
    # Agreeing rows merge without being called ambiguous.
    agree = portfolio_report("A", ["alias"], {"alias": (True, True), "canon": (True, True)},
                             aliases=aliases, aggregation="all_pass")
    assert agree["joins"]["ambiguous"] == [] and len(agree["joins"]["merged_rows"]) == 1


def test_replicate_measurements_need_a_rule_frozen_before_scoring():
    assays = {"a": [(True, True), (True, False)], "b": [(True, None), (True, True)], "c": [(False, True), (True, True)]}
    with pytest.raises(ValueError, match="freeze the aggregation rule"):
        measured_portfolio(["a", "b", "c"], assays)
    strict = measured_portfolio(["a", "b", "c"], assays, aggregation="all_pass")
    # all_pass: a downstream fails -> miss; b has an unknown requested-pass replicate? no: [T, T] -> requested
    # True and downstream [None, True] -> unknown, so unresolved; c requested has a known failure -> miss.
    assert (strict["confirmed_misses"], strict["unresolved"], strict["joint_hits"]) == (2, 1, 0)
    lenient = measured_portfolio(["a", "b", "c"], assays, aggregation="any_pass")
    assert (lenient["confirmed_misses"], lenient["unresolved"], lenient["joint_hits"]) == (0, 0, 3)
    with pytest.raises(ValueError, match="aggregation must be one of"):
        measured_portfolio(["a"], {"a": (True, True)}, aggregation="majority")
    assert portfolio_report("A", ["a"], {"a": (True, True)}, aggregation="all_pass")["aggregation"] == "all_pass"



# ---------------------------------------------------------------------------
# FIX-06 (remaining): the frozen booking artifact, the reporting entry point, and a recount that
# derives every verdict, repeat, count and denominator from the slot rows.
# ---------------------------------------------------------------------------

import copy  # noqa: E402
import json  # noqa: E402

SIX = ["a", "a", "b", "b", "c", None]
SIX_ASSAYS = {"a": (True, True), "b": (True, None), "c": (False, None)}


def _entry_report(tmp_path, bookings=SIX, assays=SIX_ASSAYS, **options):
    path = tmp_path / "frozen.json"
    freeze_bookings(path, "A", bookings)
    return report_frozen_bookings(path, assays, **options), path


def test_the_six_slot_control_through_the_entry_point_and_its_saved_report(tmp_path):
    report, frozen = _entry_report(tmp_path, output=tmp_path / "report.json")
    saved = load_portfolio_report(tmp_path / "report.json")
    assert saved == report
    assert saved["counts"] == {
        "slots": 6, "requested_hits": 4, "joint_hits": 2, "unresolved": 2, "confirmed_misses": 1,
        "unfilled": 1, "repeat_bookings": 2, "possible_joint_hits": 4, "distinct_joint_hits": 1,
        "unresolved_distinct": 1, "possible_distinct_joint_hits": 2}
    assert saved["denominators"]["distinct_joint_range"] == [1, 2]            # "1 to 2"
    assert saved["denominators"]["slot_upper_bound"] == 4
    assert saved["inputs"]["bookings_sha256"] == load_frozen_bookings(frozen)["sha256"]
    assert recount_report(saved)["matches"] is True
    assert recount_from_inputs(saved, frozen, SIX_ASSAYS) == {"matches": True, "differs": []}


def test_the_booking_artifact_is_immutable_digest_bound_and_keeps_empty_slots(tmp_path):
    path = tmp_path / "frozen.json"
    artifact = freeze_bookings(path, "A", ["a", None, "b"], provenance={"model": "m1", "scorer_calls": 12})
    assert artifact["bookings"] == ["a", None, "b"] and artifact["slots"] == 3
    assert load_frozen_bookings(path) == artifact
    freeze_bookings(path, "A", ["a", None, "b"], provenance={"model": "m1", "scorer_calls": 12})  # identical: fine
    with pytest.raises(FileExistsError):
        freeze_bookings(path, "A", ["b", "a", None], provenance={"model": "m1", "scorer_calls": 12})
    for edit in (lambda d: d["bookings"].__setitem__(0, "z"),               # reorder or substitute
                 lambda d: d.__setitem__("request", "B"),
                 lambda d: d["provenance"].__setitem__("model", "m2"),
                 lambda d: d.__setitem__("sha256", "0" * 64)):
        document = json.loads(path.read_text())
        edit(document)
        (tmp_path / "edited.json").write_text(json.dumps(document))
        with pytest.raises(ValueError, match="recorded digest"):
            load_frozen_bookings(tmp_path / "edited.json")
    document = json.loads(path.read_text())
    (tmp_path / "other.json").write_text(json.dumps({**document, "schema": "x/1"}))
    with pytest.raises(ValueError, match="unexpected booking artifact schema"):
        load_frozen_bookings(tmp_path / "other.json")
    (tmp_path / "extra.json").write_text(json.dumps({**document, "note": "added later"}))
    with pytest.raises(ValueError, match="not what freeze_bookings writes"):
        load_frozen_bookings(tmp_path / "extra.json")
    for bad in ("abc", {"a", "b"}, iter(["a"]), [""], [3]):
        with pytest.raises(ValueError):
            freeze_bookings(tmp_path / "bad.json", "A", bad)
    with pytest.raises(ValueError, match="names its request"):
        freeze_bookings(tmp_path / "bad.json", "", ["a"])


def test_the_entry_point_reads_nothing_from_the_assay_table_until_the_artifact_is_verified(tmp_path):
    reads = []

    class Spy(dict):
        def items(self):
            reads.append("items")
            return super().items()

    path = tmp_path / "frozen.json"
    with pytest.raises((OSError, ValueError)):
        report_frozen_bookings(path, Spy(SIX_ASSAYS))              # nothing frozen yet
    assert reads == [], "the assay table was read although no booking artifact existed"
    freeze_bookings(path, "A", SIX)
    tampered = json.loads(path.read_text())
    tampered["bookings"][0] = "c"
    (tmp_path / "tampered.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError):
        report_frozen_bookings(tmp_path / "tampered.json", Spy(SIX_ASSAYS))
    assert reads == []
    report_frozen_bookings(path, Spy(SIX_ASSAYS))
    assert reads, "a verified artifact is then joined to the table"


def _tamper(report, **edits):
    report = copy.deepcopy(report)
    for path, value in edits.items():
        target = report
        *parents, leaf = path.split(".")
        for part in parents:
            target = target[int(part)] if part.isdigit() else target[part]
        target[int(leaf) if leaf.isdigit() else leaf] = value
    return report


def test_an_edited_zero_of_one_report_fails_its_recount(tmp_path):
    report, frozen = _entry_report(tmp_path, bookings=["c"], assays={"c": (False, None)})
    assert report["denominators"]["requested_hits"] == "0/1" and report["counts"]["requested_hits"] == 0
    assert recount_report(report)["matches"] is True
    edited = _tamper(report, **{"denominators.requested_hits": "1/1"})
    result = recount_report(edited)
    assert result["matches"] is False
    assert {"where": "denominators", "field": "requested_hits", "stored": "1/1", "derived": "0/1"} in result["mismatches"]
    # ...with the count edited to match, the denominator still disagrees with the row it came from.
    both = _tamper(report, **{"denominators.requested_hits": "1/1", "counts.requested_hits": 1})
    assert recount_report(both)["matches"] is False
    # ...and with the ROW edited too (the outcome turned into a pass) the table is self-consistent,
    # which only the frozen inputs can refute.
    everything = _tamper(report, **{"denominators.requested_hits": "1/1", "counts.requested_hits": 1,
                                    "slots.0.requested": True})
    assert recount_report(everything)["matches"] is False             # status was still confirmed_miss, derived: unresolved
    consistent = _tamper(everything, **{"slots.0.status": "unresolved", "counts.confirmed_misses": 0,
                                        "counts.unresolved": 1, "counts.possible_joint_hits": 1,
                                        "counts.unresolved_distinct": 1, "counts.possible_distinct_joint_hits": 1,
                                        "denominators.slot_upper_bound": 1,
                                        "denominators.distinct_joint_range": [0, 1]})
    assert recount_report(consistent)["matches"] is True              # a lie that agrees with itself...
    assert recount_from_inputs(consistent, frozen, {"c": (False, None)})["matches"] is False   # ...but not with the inputs
    assert "slots" in recount_from_inputs(consistent, frozen, {"c": (False, None)})["differs"]


@pytest.mark.parametrize("edits, field", [
    ({"denominators.joint_hits": "3/6"}, "joint_hits"),
    ({"denominators.slots": 7}, "slots"),
    ({"denominators.distinct_booked": 4}, "distinct_booked"),
    ({"denominators.distinct_joint_range": [1, 3]}, "distinct_joint_range"),
    ({"denominators.slot_upper_bound": 5}, "slot_upper_bound"),
    ({"counts.unresolved": 3}, "unresolved"),
])
def test_each_stored_count_and_denominator_is_checked_independently(tmp_path, edits, field):
    report, _ = _entry_report(tmp_path)
    result = recount_report(_tamper(report, **edits))
    assert result["matches"] is False and field in {m["field"] for m in result["mismatches"]}


def test_a_status_edited_together_with_the_count_that_would_mask_it_is_still_caught(tmp_path):
    report, _ = _entry_report(tmp_path)
    miss = next(i for i, row in enumerate(report["slots"]) if row["status"] == "confirmed_miss")
    edited = _tamper(report, **{f"slots.{miss}.status": "joint_hit", "counts.joint_hits": 3,
                                "counts.confirmed_misses": 0, "counts.distinct_joint_hits": 2,
                                "counts.possible_joint_hits": 5, "counts.possible_distinct_joint_hits": 3})
    result = recount_report(edited)
    assert result["matches"] is False
    assert {"where": f"slot {miss}", "field": "status", "stored": "joint_hit",
            "derived": "confirmed_miss"} in result["mismatches"]


def test_a_repeat_flag_edited_together_with_the_repeat_count_is_still_caught(tmp_path):
    report, _ = _entry_report(tmp_path)
    first_repeat = next(i for i, row in enumerate(report["slots"]) if row["repeat"])
    edited = _tamper(report, **{f"slots.{first_repeat}.repeat": False,
                                "counts.repeat_bookings": report["counts"]["repeat_bookings"] - 1})
    result = recount_report(edited)
    assert result["matches"] is False
    assert any(m["field"] == "repeat" and m["where"] == f"slot {first_repeat}" for m in result["mismatches"])


def test_a_corrupted_empty_slot_or_alias_field_is_caught(tmp_path):
    report, _ = _entry_report(tmp_path, aliases={"a2": "a"}, bookings=["a", "a2", None],
                              assays={"a": (True, True)})
    assert recount_report(report)["matches"] is True
    assert report["slots"][1]["identity"] == "a" and report["slots"][1]["repeat"] is True
    for edits, field in (({"slots.2.identity": "a"}, "identity"),               # an empty slot that names someone
                         ({"slots.2.status": "unresolved"}, "status"),
                         ({"slots.2.repeat": True}, "repeat"),
                         ({"slots.1.identity": "a2"}, "identity"),               # alias no longer normalised
                         ({"joins.aliases_applied": {}}, "identity"),            # the alias map itself dropped
                         ({"slots.1.slot": 5}, "slot")):
        result = recount_report(_tamper(report, **edits))
        assert result["matches"] is False and field in {m["field"] for m in result["mismatches"]}, edits


@pytest.mark.parametrize("damage", [
    lambda r: {**r, "schema": "measured-portfolio-report/2"},
    lambda r: {k: v for k, v in r.items() if k != "slots"},
    lambda r: {k: v for k, v in r.items() if k != "joins"},
    lambda r: {**r, "slots": "not rows"},
    lambda r: {**r, "counts": {**r["counts"], "joint_hits": "2"}},
    lambda r: {**r, "counts": {k: v for k, v in r["counts"].items() if k != "slots"}},
    lambda r: _tamper(r, **{"slots.0.requested": "yes"}),
    lambda r: _tamper(r, **{"slots.0.requested": 1}),
    lambda r: {**r, "slots": [{"slot": 0}] + r["slots"][1:]},
    lambda r: _tamper(r, **{"slots.0.booked": 17}),
])
def test_a_malformed_report_is_refused_not_compared(tmp_path, damage):
    report, _ = _entry_report(tmp_path)
    with pytest.raises(ValueError, match="malformed portfolio report"):
        recount_report(damage(report))
    assert recount_report(report)["matches"] is True                           # the control
    with pytest.raises(ValueError, match="malformed portfolio report"):
        recount_report(None)


def test_raw_values_must_come_with_a_unit_for_every_field():
    with pytest.raises(ValueError, match="no declared unit"):
        portfolio_report("A", ["a"], {"a": (True, True)}, raw_values={"a": {"kd_nM": 2.0, "class": "high"}},
                         units={"kd_nM": "nM"})
    report = portfolio_report("A", ["a"], {"a": (True, True)}, raw_values={"a": {"kd_nM": 2.0, "class": "high"}},
                              units={"kd_nM": "nM", "class": None})            # None: a measured class
    assert report["slots"][0]["raw"] == {"kd_nM": 2.0, "class": "high"} and report["units"]["class"] is None


# ---------------------------------------------------------------------------
# Cutover cleanup 1 at the library boundary: validate the freeze, then resolve the deferred inputs ONCE.
# ---------------------------------------------------------------------------

import json as _json

from smallAntibodyGen.evaluation.portfolio import read_json_document, strict_json_loads


def _frozen(tmp_path, bookings=("a", None, "b")):
    path = tmp_path / "frozen.json"
    freeze_bookings(path, "A", list(bookings))
    return path


class Loader:
    def __init__(self, table, options=None):
        self.calls, self.table, self.options = 0, table, options or {}

    def __call__(self):
        self.calls += 1
        return self.table, self.options


def test_a_deferred_loader_is_called_once_and_gives_the_same_report_as_direct_inputs(tmp_path):
    frozen = _frozen(tmp_path)
    options = {"aliases": {"a2": "a"}, "aggregation": "all_pass", "raw_values": {"a": {"kd": 5.0}},
               "units": {"kd": "nM"}, "off_panel_predictions": {"z": 0.1}}
    table = {"a": (True, True), "a2": (True, True), "b": (True, False)}
    loader = Loader(table, options)
    deferred = report_frozen_bookings(frozen, load_inputs=loader)
    assert loader.calls == 1
    assert deferred == report_frozen_bookings(frozen, table, **options)
    assert [row["booked"] for row in deferred["slots"]] == ["a", None, "b"]


def test_the_deferred_loader_is_never_called_when_the_freeze_is_refused(tmp_path):
    loader = Loader({"a": (True, True)})
    with pytest.raises(OSError):
        report_frozen_bookings(tmp_path / "missing.json", load_inputs=loader)
    frozen = _frozen(tmp_path)
    document = _json.loads(frozen.read_text())
    document["bookings"][0] = "b"
    (tmp_path / "edited.json").write_text(_json.dumps(document))
    with pytest.raises(ValueError, match="digest"):
        report_frozen_bookings(tmp_path / "edited.json", load_inputs=loader)
    with pytest.raises(ValueError, match="digest"):
        recount_from_inputs({}, tmp_path / "edited.json", load_inputs=loader)
    assert loader.calls == 0


@pytest.mark.parametrize("direct", [{"assays": {"a": (True, True)}}, {"aggregation": "all_pass"},
                                    {"aliases": {"a2": "a"}}, {"raw_values": {}}, {"units": {}},
                                    {"off_panel_predictions": {}}])
def test_direct_inputs_and_a_deferred_loader_are_mutually_exclusive(direct, tmp_path):
    frozen = _frozen(tmp_path)
    loader = Loader({"a": (True, True)})
    assays = direct.pop("assays", None)
    with pytest.raises(ValueError, match="not both"):
        report_frozen_bookings(frozen, assays, load_inputs=loader, **direct)
    with pytest.raises(ValueError, match="not both"):
        recount_from_inputs({}, frozen, assays, load_inputs=loader, **direct)
    assert loader.calls == 0


def test_neither_direct_inputs_nor_a_loader_is_a_refusal_not_a_silent_empty_report(tmp_path):
    with pytest.raises(ValueError, match="assay table"):
        report_frozen_bookings(_frozen(tmp_path))


@pytest.mark.parametrize("loaded", [None, {"a": (True, True)}, ({"a": (True, True)},), ({"a": (True, True)}, [1]),
                                    (None, {}), ({"a": (True, True)}, {"surprise": 1})])
def test_a_deferred_loader_must_return_a_table_and_a_known_options_mapping(loaded, tmp_path):
    with pytest.raises(ValueError):
        report_frozen_bookings(_frozen(tmp_path), load_inputs=lambda: loaded)


def test_recount_from_inputs_with_a_loader_agrees_with_the_direct_form(tmp_path):
    frozen = _frozen(tmp_path)
    table = {"a": (True, True), "b": (True, False)}
    saved = report_frozen_bookings(frozen, table)
    loader = Loader(table)
    assert recount_from_inputs(saved, frozen, load_inputs=loader) == {"matches": True, "differs": []}
    assert loader.calls == 1
    edited = _json.loads(_json.dumps(saved))
    edited["slots"][2]["downstream"] = True
    assert recount_from_inputs(edited, frozen, load_inputs=Loader(table))["matches"] is False
    for not_a_report in ([], None, 123):
        with pytest.raises(ValueError, match="malformed portfolio report"):
            recount_from_inputs(not_a_report, frozen, table)


def _signed_freeze(path, **changes):
    import hashlib
    body = {"schema": "frozen-bookings/1", "request": "A", "slots": 1, "bookings": ["a"], "provenance": {},
            **changes}
    digest = hashlib.sha256(_json.dumps(body, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()).hexdigest()
    path.write_text(_json.dumps({**body, "sha256": digest}))
    return path


def test_a_correctly_hashed_freeze_is_the_valid_control_for_the_ill_typed_ones(tmp_path):
    assert load_frozen_bookings(_signed_freeze(tmp_path / "good.json"))["slots"] == 1
    assert load_frozen_bookings(_signed_freeze(tmp_path / "empty.json", bookings=[], slots=0))["bookings"] == []


@pytest.mark.parametrize("changes,message", [
    ({"slots": True}, "slot count"), ({"slots": 1.0}, "slot count"), ({"slots": -1, "bookings": []}, "slot count"),
    ({"slots": 2}, "slot count"), ({"slots": "1"}, "slot count"), ({"slots": None}, "slot count"),
    ({"request": ""}, "request"), ({"request": 3}, "request"), ({"request": None}, "request"),
    ({"bookings": "a", "slots": 1}, "array"), ({"bookings": {"0": "a"}}, "array"), ({"bookings": None}, "array"),
    ({"bookings": [3]}, "nonempty identity"), ({"bookings": [""]}, "nonempty identity"),
    ({"provenance": []}, "provenance"), ({"provenance": None}, "provenance"), ({"provenance": "x"}, "provenance"),
])
def test_a_freeze_with_a_correct_digest_but_the_wrong_types_is_refused(changes, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        load_frozen_bookings(_signed_freeze(tmp_path / "bad.json", **changes))


def test_strict_json_refuses_nonfinite_numbers_repeated_keys_and_the_wrong_top_level(tmp_path):
    for text in ("NaN", "Infinity", "-Infinity", "[1e400]", "[-1e400]", '{"a": 1, "a": 2}', '{"a": {"b": 1, "b": 1}}'):
        with pytest.raises(ValueError):
            strict_json_loads(text)
    assert strict_json_loads("[1e308, 1e-320, 12345678901234567890, -0.0, true, null]")[:2] == [1e308, 1e-320]
    path = tmp_path / "x.json"
    path.write_text("[1]")
    with pytest.raises(ValueError, match="must be a JSON object, not array"):
        read_json_document(path, expect="object", what="the thing")
    path.write_text("[" * 100000 + "]" * 100000)
    with pytest.raises(ValueError, match="nested too deeply"):
        read_json_document(path, expect="array", what="the thing")
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="strict JSON"):
        read_json_document(path, expect="array", what="the thing")
    with pytest.raises(OSError):
        read_json_document(tmp_path / "absent.json", expect="array", what="the thing")
