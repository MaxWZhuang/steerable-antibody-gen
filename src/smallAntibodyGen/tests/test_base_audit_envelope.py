"""CUT-05 / CUT-06 / CUT-07, the on-disk half: the protocol, the manifest, the chain a separate process verifies, and the report phase.

The properties pinned here, each by a test that could fail:

* the rules (request -> column, replicate rule, aliases, budgets, draws, selector) are committed BEFORE any assay is read, and a
  change to any of them, however carefully its file is re-hashed, is refused with ZERO assay reads;
* the audit can be reported from its directory alone, in another process, and relocated;
* the shared downstream endpoint is one measurement: a table that disagrees with another is refused before a report exists;
* a failed write leaves exactly what was there before; a failed report phase leaves the freezes.

The loader spy records a call as its FIRST statement, so a refusal can never hide a read behind an assertion.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from smallAntibodyGen.eval_harness import (
    AuditRequest, FrozenAudit, build_protocol, freeze_requests, load_frozen_audit, report_requests, verify_audit,
)
from smallAntibodyGen.eval_harness import base_audit
from smallAntibodyGen.evaluation import portfolio
from smallAntibodyGen.policies.base import digest
from test_dplm_policy import conditioned
from test_two_request_reporting import (  # noqa: F401  (saved_policy is a fixture, used by name)
    COLUMN_REQUEST, DRAWS, REQUEST, REQUESTS, SELECTOR_SPEC, SEQS, SPEC, RowPolicy, assays_for, fresh_receiver, make_frame,
    saved_policy, set_condition_rows, stand_in_selector,
)

ROOT = Path(__file__).resolve().parents[3]


# -- helpers -----------------------------------------------------------------------------------------------------------------------

class Loader:
    """The held-back assay tables. A call is recorded as the FIRST statement, before anything can raise."""

    def __init__(self, tables=None, on_call=None):
        self.columns, self.tables, self.on_call = [], tables, on_call

    def __call__(self, column):
        self.columns.append(column)
        if self.on_call is not None:
            self.on_call(column, len(self.columns))
        return self.tables[column] if self.tables is not None else assays_for(COLUMN_REQUEST[column])


def freeze(directory, checkpoint, *, receiver=None, **overrides):
    receiver = receiver or fresh_receiver()
    arguments = dict(scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector=stand_in_selector, selector_spec=SELECTOR_SPEC,
                     directory=directory, checkpoint=checkpoint)
    arguments.update(overrides)
    return freeze_requests(receiver, make_frame(), REQUESTS, **arguments)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, document):
    Path(path).write_text(json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n")


def sealed(document):
    """The document with its OWN digest recomputed: what a careful editor produces, so only a CROSS-check can catch the edit."""
    body = {key: value for key, value in document.items() if key != "sha256"}
    return {**body, "sha256": digest(body)}


def rewrite_protocol(directory, mutate):
    """Edit the protocol and re-seal it AND the manifest that points at it. Both files are internally consistent afterwards."""
    directory = Path(directory)
    protocol = read(directory / "evaluation_protocol.json")
    mutate(protocol)
    protocol = sealed(protocol)
    write(directory / "evaluation_protocol.json", protocol)
    manifest = read(directory / "freeze_manifest.json")
    manifest["protocol"]["sha256"] = protocol["sha256"]
    write(directory / "freeze_manifest.json", sealed(manifest))
    return protocol


def audit_files(directory):
    return sorted(path.name for path in Path(directory).iterdir() if path.name.startswith(("frozen_", "report_", "evaluation_", "freeze_", "audit")))


FREEZE_FILES = ["evaluation_protocol.json", "freeze_manifest.json", "frozen_0.json", "frozen_1.json"]


# -- the layout and the order it is written in ---------------------------------------------------------------------------------------

def test_a_freeze_writes_the_protocol_then_both_lists_then_the_manifest_and_nothing_else(tmp_path, saved_policy, monkeypatch):
    order, real = [], base_audit._Publisher.write

    def spy(self, path, document):
        order.append(Path(path).name)
        return real(self, path, document)

    monkeypatch.setattr(base_audit._Publisher, "write", spy)
    frozen = freeze(tmp_path, saved_policy)
    assert order == ["evaluation_protocol.json", "frozen_0.json", "frozen_1.json", "freeze_manifest.json"]    # the manifest is LAST
    assert audit_files(tmp_path) == FREEZE_FILES
    assert isinstance(frozen, FrozenAudit) and frozen.requests == ("A", "B") and frozen.columns == ("kd_tA", "kd_tB")


def test_what_freeze_returns_is_what_a_fresh_reader_loads_from_disk(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    again = load_frozen_audit(tmp_path)
    assert (again.protocol, again.manifest, again.freezes) == (frozen.protocol, frozen.manifest, frozen.freezes)


def test_a_directory_without_a_manifest_is_not_a_complete_audit_and_nothing_is_read(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    (tmp_path / "freeze_manifest.json").unlink()
    loader = Loader()
    with pytest.raises(ValueError, match="not a complete audit"):
        report_requests(tmp_path, loader)
    assert loader.columns == [] and not list(tmp_path.glob("report_*.json")) and not (tmp_path / "audit.json").exists()


# -- a failed write leaves what was there before ----------------------------------------------------------------------------------------

class _FailingHandle:
    """Wraps the handle of an exclusively created file: ``prefix`` bytes reach the disk, then the write raises."""

    def __init__(self, handle, prefix):
        self.handle, self.prefix = handle, prefix

    def __enter__(self):
        self.handle.__enter__()
        return self

    def __exit__(self, *exc):
        return self.handle.__exit__(*exc)

    def write(self, data):
        self.handle.write(self.prefix)
        raise OSError("disk full")


def _fail_while_writing(monkeypatch, name, prefix=b'{"truncated": '):
    """The REAL publisher runs: the file is created exclusively, ``prefix`` is written, then the write fails. Returns the names
    of the files the injection fired on (so a test can see the failure really happened where it meant)."""
    real, fired = Path.open, []

    def flaky(self, mode="r", *args, **kwargs):
        handle = real(self, mode, *args, **kwargs)
        if self.name == name and mode == "xb":
            fired.append(self.name)
            return _FailingHandle(handle, prefix)
        return handle

    monkeypatch.setattr(Path, "open", flaky)
    return fired


@pytest.mark.parametrize("prefix", [b"", b'{"truncated": '], ids=["zero_bytes", "prefix_written"])
@pytest.mark.parametrize("name", ["evaluation_protocol.json", "frozen_0.json", "frozen_1.json", "freeze_manifest.json"])
def test_a_write_that_fails_at_any_point_removes_what_this_call_created_and_a_retry_succeeds(name, prefix, tmp_path, saved_policy, monkeypatch):
    sentinel = tmp_path / "notes.txt"
    sentinel.write_text("unrelated")
    before = sorted(path.name for path in tmp_path.iterdir())
    receiver = fresh_receiver()
    fired = _fail_while_writing(monkeypatch, name, prefix)
    with pytest.raises(OSError, match="disk full"):
        freeze(tmp_path, saved_policy, receiver=receiver)
    assert fired == [name]
    assert (receiver.scoring_calls == 0) is (name == "evaluation_protocol.json")      # the protocol is the one file written before scoring
    assert sorted(path.name for path in tmp_path.iterdir()) == before and sentinel.read_text() == "unrelated"
    monkeypatch.undo()
    freeze(tmp_path, saved_policy)                                                    # nothing was stranded, so the retry is clean
    assert audit_files(tmp_path) == FREEZE_FILES


def test_every_directory_the_failed_run_created_is_removed_with_it(tmp_path, saved_policy, monkeypatch):
    fresh = tmp_path / "does" / "not" / "exist"
    _fail_while_writing(monkeypatch, "frozen_0.json")
    with pytest.raises(OSError, match="disk full"):
        freeze(fresh, saved_policy)
    assert not (tmp_path / "does").exists()                                           # the whole chain the call itself made is gone
    (tmp_path / "kept").mkdir()
    with pytest.raises(OSError, match="disk full"):
        freeze(tmp_path / "kept" / "inner", saved_policy)
    assert (tmp_path / "kept").is_dir() and not (tmp_path / "kept" / "inner").exists()      # a directory that was already there stays


def test_an_existing_target_is_refused_before_anything_is_scored_and_its_bytes_survive(tmp_path, saved_policy):
    victim = tmp_path / "frozen_1.json"
    victim.write_text("somebody else's file")
    receiver = fresh_receiver()
    with pytest.raises(FileExistsError, match="already exists"):
        freeze(tmp_path, saved_policy, receiver=receiver)
    assert receiver.scoring_calls == 0 and victim.read_text() == "somebody else's file"
    assert not (tmp_path / "evaluation_protocol.json").exists() and not (tmp_path / "freeze_manifest.json").exists()


def test_a_second_freeze_into_a_finished_audit_directory_is_refused(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    before = {name: (tmp_path / name).read_bytes() for name in FREEZE_FILES}
    with pytest.raises(FileExistsError):
        freeze(tmp_path, saved_policy)
    assert {name: (tmp_path / name).read_bytes() for name in FREEZE_FILES} == before


# -- the rules are committed BEFORE the assay is read: every edit is refused with ZERO assay reads ----------------------------------

def _refused_with_zero_reads(directory, *, aliases=None, frozen=None, **pins):
    loader = Loader()
    with pytest.raises((ValueError, OSError)):
        report_requests(frozen if frozen is not None else directory, loader, aliases=aliases, **pins)
    assert loader.columns == [], "an assay was read although the audit does not verify"
    assert not list(Path(directory).glob("report_*.json")) and not (Path(directory) / "audit.json").exists()


def test_swapping_the_request_to_column_assignment_after_the_freeze_is_refused_even_when_every_file_is_re_hashed(tmp_path, saved_policy):
    """The pre-fix audit reported this without complaint (freeze hashes unchanged, own-column hits silently reversed)."""
    freeze(tmp_path, saved_policy)
    rewrite_protocol(tmp_path, lambda p: (p["requests"][0].update(column="kd_tB"), p["requests"][1].update(column="kd_tA")))
    _refused_with_zero_reads(tmp_path)


def test_changing_the_replicate_rule_after_the_freeze_is_refused_even_when_every_file_is_re_hashed(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy, aggregation="all_pass")
    rewrite_protocol(tmp_path, lambda p: p.update(aggregation="any_pass"))
    _refused_with_zero_reads(tmp_path)


@pytest.mark.parametrize("field,value", [("slot_budget", 6), ("scorer_call_budget_per_request", 9), ("candidates", 4),
                                         ("eligible_frame_sha256", "1" * 64)], ids=lambda v: str(v)[:20])
def test_any_committed_rule_edited_after_the_freeze_breaks_the_binding_the_freezes_carry(field, value, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rewrite_protocol(tmp_path, lambda p: p.update({field: value}))
    _refused_with_zero_reads(tmp_path)


def test_a_selector_or_draw_edit_after_the_freeze_is_refused_too(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rewrite_protocol(tmp_path, lambda p: p["selector"].update(version="2"))
    _refused_with_zero_reads(tmp_path)


def test_the_aliases_are_an_evaluation_rule_so_a_different_map_or_a_late_one_is_refused_before_any_read(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)                                                    # committed: NO aliases
    _refused_with_zero_reads(tmp_path, aliases={"s_ext": "s"})
    other = tmp_path / "other"
    other.mkdir()
    freeze(other, saved_policy, aliases={"s_ext": "s"})
    _refused_with_zero_reads(other)                                                   # committed an alias map, supplied none
    _refused_with_zero_reads(other, aliases={"s_ext": "b"})                           # a DIFFERENT map


def test_an_edited_protocol_file_that_was_not_re_hashed_is_refused(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    protocol = read(tmp_path / "evaluation_protocol.json")
    protocol["aggregation"] = "any_pass"
    write(tmp_path / "evaluation_protocol.json", protocol)
    _refused_with_zero_reads(tmp_path)


def test_an_edited_manifest_or_a_replaced_protocol_is_refused(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    manifest = read(tmp_path / "freeze_manifest.json")
    manifest["checkpoint_sha256"] = "2" * 64
    write(tmp_path / "freeze_manifest.json", manifest)                                # not re-sealed
    _refused_with_zero_reads(tmp_path)
    write(tmp_path / "freeze_manifest.json", sealed(manifest))                         # re-sealed: the freezes' own provenance disagrees
    _refused_with_zero_reads(tmp_path)


@pytest.mark.parametrize("bad", ["../frozen_0.json", "/etc/passwd", "sub/frozen_0.json", "C:frozen_0.json", "..\\frozen_0.json",
                                 ".hidden", "", "frozen_1.json"], ids=lambda v: v or "empty")
def test_a_manifest_path_that_is_not_the_plain_expected_file_name_is_refused(bad, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    manifest = read(tmp_path / "freeze_manifest.json")
    manifest["freezes"][0]["path"] = bad
    write(tmp_path / "freeze_manifest.json", sealed(manifest))
    _refused_with_zero_reads(tmp_path)


def test_a_freeze_edited_replaced_garbled_or_missing_is_refused_with_zero_reads(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    target = tmp_path / "frozen_1.json"
    original = target.read_bytes()
    document = json.loads(original)
    document["bookings"][0] = "s"                                                     # an id this list already has an identity for
    target.write_text(json.dumps(document))                                           # edited, digest stale
    _refused_with_zero_reads(tmp_path, frozen=frozen)
    write(target, sealed(document))                                                   # edited AND re-sealed: the manifest's entry disagrees
    _refused_with_zero_reads(tmp_path, frozen=frozen)
    target.write_text("{not json")
    _refused_with_zero_reads(tmp_path, frozen=frozen)
    target.unlink()
    _refused_with_zero_reads(tmp_path, frozen=frozen)


def _forge_replacement_for_second_list(directory):
    """A VALID second list for the SAME request under the SAME protocol, with different bookings, and a manifest re-sealed to match."""
    artifact = portfolio.load_frozen_bookings(directory / "frozen_1.json")
    forged = portfolio.build_frozen_bookings("B", ["a"] * 5, provenance={**artifact["provenance"], "booked_identities": {"a": SEQS["a"].identity()}})
    write(directory / "frozen_1.json", forged)
    manifest = read(directory / "freeze_manifest.json")
    manifest["freezes"][1]["sha256"] = forged["sha256"]
    write(directory / "freeze_manifest.json", sealed(manifest))
    return forged


def test_a_valid_replacement_list_under_the_same_protocol_is_refused_when_the_exact_freeze_is_pinned(tmp_path, saved_policy):
    """Two different pairs of lists satisfy ONE protocol, so the protocol digest alone cannot say which lists were frozen: the
    manifest digest can, and a FrozenAudit (or an explicit pin) carries it."""
    frozen = freeze(tmp_path, saved_policy)
    _forge_replacement_for_second_list(tmp_path)
    _refused_with_zero_reads(tmp_path, frozen=frozen)                                 # the object pins the manifest it was loaded with
    _refused_with_zero_reads(tmp_path, expected_manifest_sha256=frozen.manifest_sha256)
    assert load_frozen_audit(tmp_path).requests == ("A", "B")                         # WITHOUT a trusted digest it is self-consistent: the stated limit


def test_a_pre_registered_protocol_digest_pins_the_reader(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    _refused_with_zero_reads(tmp_path, expected_protocol_sha256="3" * 64)
    assert load_frozen_audit(tmp_path, expected_protocol_sha256=frozen.protocol_sha256).protocol_sha256 == frozen.protocol_sha256


# -- pre-registration ---------------------------------------------------------------------------------------------------------------------

def test_the_protocol_is_pre_registrable_and_does_not_depend_on_the_model(tmp_path, saved_policy):
    """A protocol that named the model could be neither registered before training nor shared by a base model, its child and a control."""
    registered = build_protocol(make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS,
                                selector_spec=SELECTOR_SPEC, aggregation="all_pass")
    swapped = conditioned(SPEC)
    set_condition_rows(swapped, swapped=True)
    other_checkpoint = tmp_path / "swapped-model.pt"
    RowPolicy(swapped).save_checkpoint(other_checkpoint)
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    first = freeze(tmp_path / "one", saved_policy, aggregation="all_pass", expected_protocol_sha256=registered.sha256)
    second = freeze(tmp_path / "two", other_checkpoint, aggregation="all_pass", expected_protocol_sha256=registered.sha256)
    assert first.protocol_sha256 == second.protocol_sha256 == registered.sha256       # two DIFFERENT models, one protocol
    assert first.manifest["policy"]["state_sha256"] != second.manifest["policy"]["state_sha256"]
    assert first.manifest_sha256 != second.manifest_sha256 and "policy" not in first.protocol   # the model is the manifest's business


@pytest.mark.parametrize("change", [{"aggregation": "any_pass"}, {"draws": (0.2, 0.35, 0.65, 0.9, None)},
                                    {"selector_spec": {**SELECTOR_SPEC, "version": "9"}}, {"aliases": {"s_ext": "s"}},
                                    {"slot_budget": 6, "draws": DRAWS + (0.5,)}],
                         ids=["aggregation", "draws", "selector", "aliases", "slots"])
def test_a_run_under_any_other_rules_than_the_registered_ones_is_refused_before_a_single_score(change, tmp_path, saved_policy):
    registered = build_protocol(make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS,
                                selector_spec=SELECTOR_SPEC, aggregation="all_pass")
    receiver = fresh_receiver()
    with pytest.raises(ValueError, match="pre-registered"):
        freeze(tmp_path, saved_policy, receiver=receiver, **{"aggregation": "all_pass", **change, "expected_protocol_sha256": registered.sha256})
    assert receiver.scoring_calls == 0 and audit_files(tmp_path) == []


def test_aliases_that_map_one_eligible_candidate_onto_another_are_refused_but_an_external_name_is_not(tmp_path, saved_policy):
    receiver = fresh_receiver()
    with pytest.raises(ValueError, match="merge candidates"):
        freeze(tmp_path, saved_policy, receiver=receiver, aliases={"a": "b"})
    assert receiver.scoring_calls == 0
    freeze(tmp_path, saved_policy, aliases={"s_ext": "s"})                            # an assay-side name for ONE eligible candidate


def test_an_empty_alias_map_is_no_alias_map(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy, aliases={})
    assert frozen.protocol["aliases_sha256"] is None
    report_requests(frozen, Loader(), aliases={})                                     # {} and None are one thing


# -- the request names and the file names -------------------------------------------------------------------------------------------------

def test_request_and_column_names_collide_case_insensitively_and_dot_names_are_not_names():
    with pytest.raises(ValueError, match="distinct names"):
        base_audit._check_requests([AuditRequest("A", REQUEST["A"], "kd_tA"), AuditRequest("a", REQUEST["B"], "kd_tB")])
    with pytest.raises(ValueError, match="distinct names"):
        base_audit._check_requests([AuditRequest("A", REQUEST["A"], "kd_tA"), AuditRequest("B", REQUEST["B"], "KD_TA")])
    for bad in (".", "..", ".hidden", "-x", "_x", "a/b", "a b", ""):
        with pytest.raises(ValueError, match="simple identifier"):
            AuditRequest(bad, REQUEST["A"], "kd_tA")
    AuditRequest("a.b-c_d", REQUEST["A"], "kd_tA")                                     # control: dots, dashes and underscores inside are fine


def test_files_are_named_by_position_so_no_pair_of_names_can_collide(tmp_path, saved_policy):
    """``report_A_on_B_on_C`` used to be both ('A_on_B', 'C') and ('A', 'B_on_C'); a position names exactly one cell."""
    requests = [AuditRequest("A_on_B", REQUEST["A"], "C"), AuditRequest("A", REQUEST["B"], "B_on_C")]
    receiver = fresh_receiver()
    base = dict(scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector=stand_in_selector, selector_spec=SELECTOR_SPEC)
    frozen = freeze_requests(receiver, make_frame(), requests, directory=tmp_path, checkpoint=saved_policy, **base)
    tables = {"C": assays_for("A"), "B_on_C": assays_for("B")}
    result = report_requests(frozen, Loader(tables))
    assert sorted(p.name for p in tmp_path.glob("report_*.json")) == ["report_0_0.json", "report_0_1.json", "report_1_0.json", "report_1_1.json"]
    assert set(result["reports"]) == {"A_on_B", "A"}


# -- the report phase ------------------------------------------------------------------------------------------------------------------------

def test_the_report_phase_reads_each_column_once_in_protocol_order_and_writes_the_reports_then_the_summary_last(tmp_path, saved_policy, monkeypatch):
    frozen = freeze(tmp_path, saved_policy)
    order, real = [], base_audit._Publisher.write

    def spy(self, path, document):
        order.append(Path(path).name)
        return real(self, path, document)

    monkeypatch.setattr(base_audit._Publisher, "write", spy)
    loader = Loader()
    result = report_requests(frozen, loader)
    assert loader.columns == ["kd_tA", "kd_tB"]
    assert order == ["report_0_0.json", "report_0_1.json", "report_1_0.json", "report_1_1.json", "audit.json"]
    hits = result["requested_hits"]
    assert [[hits[own][column] for column in ("kd_tA", "kd_tB")] for own in "AB"] == [[3, 1], [1, 3]]


def test_a_report_phase_that_fails_leaves_the_freezes_and_a_retry_succeeds(tmp_path, saved_policy, monkeypatch):
    frozen = freeze(tmp_path, saved_policy)
    before = {name: (tmp_path / name).read_bytes() for name in FREEZE_FILES}
    fired = _fail_while_writing(monkeypatch, "report_1_1.json")                       # the LAST report: three are already on disk
    loader = Loader()
    with pytest.raises(OSError, match="disk full"):
        report_requests(frozen, loader)
    assert fired == ["report_1_1.json"]
    assert audit_files(tmp_path) == FREEZE_FILES                                      # no report, no summary, no truncated file
    assert {name: (tmp_path / name).read_bytes() for name in FREEZE_FILES} == before
    monkeypatch.undo()
    report_requests(frozen, Loader())
    assert verify_audit(tmp_path)["ok"] is True


def test_an_existing_report_file_is_refused_before_any_assay_is_read(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    (tmp_path / "report_1_0.json").write_text("in the way")
    loader = Loader()
    with pytest.raises(FileExistsError):
        report_requests(frozen, loader)
    assert loader.columns == [] and (tmp_path / "report_1_0.json").read_text() == "in the way"


def test_a_list_replaced_inside_the_loader_is_caught_by_the_report_builders_own_re_read(tmp_path, saved_policy):
    """The real time-of-check/time-of-use case: the audit has verified both lists, THEN the loader runs, and the list on disk changes
    to another VALID one under the same protocol. The loader count is positive here: the loader is what causes the change."""
    frozen = freeze(tmp_path, saved_policy)
    artifact = portfolio.load_frozen_bookings(tmp_path / "frozen_1.json")

    def swap(column, call):
        if call == 2:
            forged = portfolio.build_frozen_bookings("B", ["a"] * 5, provenance=artifact["provenance"])
            os.replace(_write_aside(tmp_path / "aside.json", forged), tmp_path / "frozen_1.json")

    loader = Loader(on_call=swap)
    with pytest.raises(ValueError, match="changed after it was verified"):
        report_requests(frozen, loader)
    assert loader.columns == ["kd_tA", "kd_tB"]
    assert not list(tmp_path.glob("report_*.json")) and not (tmp_path / "audit.json").exists()


def _write_aside(path, document):
    write(path, document)
    return path


# -- the shared downstream endpoint ---------------------------------------------------------------------------------------------------------

def _tables(**changes):
    tables = {"kd_tA": dict(assays_for("A")), "kd_tB": dict(assays_for("B"))}
    for column, edits in changes.items():
        tables["kd_t" + column].update(edits)
    return tables


def test_a_downstream_verdict_that_differs_between_the_two_tables_is_refused_before_any_report(tmp_path, saved_policy):
    """The pre-fix audit reported this (5 joint hits under one column, 0 under the other) and the recounts agreed."""
    frozen = freeze(tmp_path, saved_policy)
    loader = Loader(_tables(A={"a": (True, True)}, B={"a": (False, False)}))
    with pytest.raises(ValueError, match="shared downstream endpoint"):
        report_requests(frozen, loader)
    assert loader.columns == ["kd_tA", "kd_tB"] and not list(tmp_path.glob("report_*.json")) and not (tmp_path / "audit.json").exists()


@pytest.mark.parametrize("a_row,b_row", [((True, True), (True, None)), ((True, None), (True, False))], ids=["known_vs_none", "none_vs_known"])
def test_known_against_unmeasured_is_a_conflict_too_and_an_unbooked_identity_is_checked(a_row, b_row, tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    loader = Loader(_tables(A={"zz_unbooked": a_row}, B={"zz_unbooked": b_row}))       # an identity that no list booked, and no frame has
    with pytest.raises(ValueError, match="shared downstream endpoint"):
        report_requests(frozen, loader)
    assert not list(tmp_path.glob("report_*.json"))


def test_a_row_missing_from_one_table_is_not_a_conflict_and_different_requested_outcomes_are_the_point(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    only_a = _tables()
    del only_a["kd_tB"]["c"]                                                          # the B table never measured c at all
    result = report_requests(frozen, Loader(only_a))
    assert result["requested_hits"]["A"]["kd_tA"] == 3 and result["requested_hits"]["B"]["kd_tB"] == 2    # c is unresolved under B only


def test_replicates_with_no_frozen_rule_are_refused_and_with_one_they_combine_as_scoring_does(tmp_path, saved_policy):
    replicated = _tables(A={"a": [(True, True), (True, False)]}, B={"a": [(False, True), (False, False)]})
    refused = tmp_path / "refused"
    refused.mkdir()
    frozen = freeze(refused, saved_policy)                                            # aggregation None
    with pytest.raises(ValueError, match="aggregation rule"):
        report_requests(frozen, Loader(replicated))
    assert not list(refused.glob("report_*.json"))
    ruled = tmp_path / "ruled"
    ruled.mkdir()
    frozen = freeze(ruled, saved_policy, aggregation="all_pass")
    result = report_requests(frozen, Loader(replicated))
    assert result["joint_hits"]["A"]["kd_tA"] == 1                                    # a: all_pass downstream False -> two 'a' slots are misses
    assert read(ruled / "report_0_0.json")["aggregation"] == "all_pass"


def test_aliases_committed_at_the_freeze_join_an_external_assay_name_to_its_candidate(tmp_path, saved_policy):
    aliases = {"s_ext": "s"}
    frozen = freeze(tmp_path, saved_policy, aliases=aliases)
    tables = _tables()
    for column in tables:
        tables[column]["s_ext"] = tables[column].pop("s")
    result = report_requests(frozen, Loader(tables), aliases=aliases)
    assert result["requested_hits"]["A"]["kd_tA"] == 3 and read(tmp_path / "report_0_0.json")["joins"]["aliases_applied"] == aliases


# -- per-column descriptive inputs -------------------------------------------------------------------------------------------------------------

def test_raw_values_units_and_off_panel_predictions_are_per_column_and_land_in_that_columns_reports(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    tables = _tables()
    extras = {"kd_tA": {"raw_values": {"a": {"kd": 2.0}, "s": {"kd": 5.0}}, "units": {"kd": "nM"}, "off_panel_predictions": {"zz": 0.1}},
              "kd_tB": {"raw_values": {"b": {"kd": 4.0}}, "units": {"kd": "nM"}}}
    result = report_requests(frozen, Loader({column: (tables[column], extras[column]) for column in tables}))
    first, second = result["reports"]["A"]["kd_tA"], result["reports"]["A"]["kd_tB"]
    assert first["slots"][0]["raw"] == {"kd": 2.0} and first["off_panel_predictions"]["values"] == {"zz": 0.1}
    assert second["slots"][0]["raw"] is None and second["off_panel_predictions"]["values"] == {}      # column A's metadata is not smeared onto B
    assert result["reports"]["B"]["kd_tB"]["slots"][0]["raw"] == {"kd": 4.0}
    with pytest.raises(ValueError, match="per-column inputs"):
        other = tmp_path / "other"
        other.mkdir()
        report_requests(freeze(other, saved_policy), Loader({c: (tables[c], {"unknown": 1}) for c in tables}))


def test_a_loader_that_reuses_and_mutates_one_dict_cannot_change_a_table_it_already_returned(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    shared = {}

    def loader(column):
        shared.clear()
        shared.update(assays_for(COLUMN_REQUEST[column]))
        return shared                                                                 # the SAME dict, refilled for the next column

    result = report_requests(frozen, loader)
    hits = result["requested_hits"]
    assert [[hits[own][column] for column in ("kd_tA", "kd_tB")] for own in "AB"] == [[3, 1], [1, 3]]
    assert read(tmp_path / "report_0_0.json")["inputs"]["assay_table_sha256"] != read(tmp_path / "report_0_1.json")["inputs"]["assay_table_sha256"]


# -- the whole chain, from another process ------------------------------------------------------------------------------------------------------

def test_a_relocated_audit_is_reported_and_verified_by_a_fresh_interpreter_that_never_saw_the_freeze(tmp_path, saved_policy):
    frozen_dir, moved = tmp_path / "frozen", tmp_path / "moved"
    frozen_dir.mkdir()
    freeze(frozen_dir, saved_policy)
    for name in FREEZE_FILES:                                                         # relocate: copy the audit files, nothing else
        moved.mkdir(exist_ok=True)
        (moved / name).write_bytes((frozen_dir / name).read_bytes())
    tables = tmp_path / "tables.json"
    tables.write_text(json.dumps({column: assays_for(COLUMN_REQUEST[column]) for column in ("kd_tA", "kd_tB")}))
    code = f"""
import json, sys
sys.path.insert(0, {str(ROOT / 'src')!r})
from smallAntibodyGen.eval_harness import report_requests, verify_audit
tables = json.load(open({str(tables)!r}))
calls = []
def loader(column):
    calls.append(column)
    return tables[column]
result = report_requests({str(moved)!r}, loader)
print(json.dumps({{"hits": result["requested_hits"], "calls": calls, "verified": verify_audit({str(moved)!r})["ok"]}}))
"""
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-1500:]
    summary = json.loads(done.stdout.strip().splitlines()[-1])
    assert summary == {"hits": {"A": {"kd_tA": 3, "kd_tB": 1}, "B": {"kd_tA": 1, "kd_tB": 3}}, "calls": ["kd_tA", "kd_tB"], "verified": True}
    assert not any((frozen_dir / name).exists() for name in ("audit.json", "report_0_0.json"))     # the original was never touched


def test_verify_audit_walks_the_whole_chain_and_names_what_broke(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    with pytest.raises(ValueError, match="never reported"):
        verify_audit(tmp_path)
    report_requests(frozen, Loader())
    summary = verify_audit(tmp_path, expected_protocol_sha256=frozen.protocol_sha256, expected_manifest_sha256=frozen.manifest_sha256)
    assert summary["ok"] is True and summary["requested_hits"] == {"A": {"kd_tA": 3, "kd_tB": 1}, "B": {"kd_tA": 1, "kd_tB": 3}}

    def broken(mutate, match):
        copy = tmp_path.parent / (tmp_path.name + "_copy")
        copy.mkdir(exist_ok=True)
        for path in tmp_path.iterdir():
            if path.name.startswith(("frozen_", "report_", "evaluation_", "freeze_", "audit")):
                (copy / path.name).write_bytes(path.read_bytes())
        mutate(copy)
        with pytest.raises(ValueError, match=match):
            verify_audit(copy)
        for path in copy.iterdir():
            path.unlink()

    def edit_report(directory):                                                       # one report edited: its counts no longer recount
        document = read(directory / "report_0_1.json")
        document["counts"]["requested_hits"] = 0
        write(directory / "report_0_1.json", document)

    def swap_reports(directory):                                                      # two valid reports exchanged: positions are bound
        first, second = (directory / "report_0_0.json").read_bytes(), (directory / "report_0_1.json").read_bytes()
        (directory / "report_0_0.json").write_bytes(second)
        (directory / "report_0_1.json").write_bytes(first)

    def edit_summary(directory):
        document = read(directory / "audit.json")
        document["requested_hits"]["A"]["kd_tA"] = 0
        write(directory / "audit.json", document)                                     # not re-sealed

    def reseal_summary(directory):                                                    # re-sealed: the matrices no longer match the reports
        document = read(directory / "audit.json")
        document["requested_hits"]["A"]["kd_tA"] = 0
        write(directory / "audit.json", sealed(document))

    def lie_about_a_path(directory):                                                  # re-sealed, so only the stored path itself can give it away
        document = read(directory / "audit.json")
        document["reports"][0]["path"] = "report_9_9.json"
        write(directory / "audit.json", sealed(document))

    broken(lie_about_a_path, "not what its chain derives")
    broken(edit_report, "does not recount from its own rows")
    broken(swap_reports, "evaluation_column")
    broken(edit_summary, "own digest")
    broken(reseal_summary, "not what its chain derives")
    with pytest.raises(ValueError, match="not the expected one"):
        verify_audit(tmp_path, expected_audit_sha256="4" * 64)


# -- ownership: a file somebody else made is never ours to delete ---------------------------------------------------------------------------

def test_a_file_made_by_someone_else_between_the_check_and_the_write_is_never_deleted_by_the_cleanup(tmp_path, saved_policy, monkeypatch):
    """The pre-check passed; then a concurrent writer created ``frozen_0.json``. Our exclusive create must fail, the file must not
    be recorded as ours, and the rollback must remove only what WE wrote (the protocol), never the other writer's file."""
    victim = tmp_path / "frozen_0.json"
    real = base_audit._require_absent

    def check_then_let_somebody_else_win(paths):
        real(paths)
        victim.write_text("written by a concurrent run")

    monkeypatch.setattr(base_audit, "_require_absent", check_then_let_somebody_else_win)
    with pytest.raises(FileExistsError):
        freeze(tmp_path, saved_policy)
    assert victim.read_text() == "written by a concurrent run"
    assert not (tmp_path / "evaluation_protocol.json").exists()                          # ours: removed


# -- more of the chain ----------------------------------------------------------------------------------------------------------------------

def test_a_protocol_replaced_by_another_sealed_one_that_the_manifest_does_not_reference_is_refused(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    protocol = read(tmp_path / "evaluation_protocol.json")
    protocol["aggregation"] = "any_pass"
    write(tmp_path / "evaluation_protocol.json", sealed(protocol))                       # self-consistent, but not the one the manifest names
    with pytest.raises(ValueError, match="not the one the freeze manifest was written against"):
        load_frozen_audit(tmp_path)
    _refused_with_zero_reads(tmp_path)


def _reseal_second_list(directory, mutate):
    artifact = portfolio.load_frozen_bookings(directory / "frozen_1.json")
    provenance = json.loads(json.dumps(artifact["provenance"]))
    mutate(provenance)
    rebuilt = portfolio.build_frozen_bookings("B", artifact["bookings"], provenance=provenance)
    write(directory / "frozen_1.json", rebuilt)
    manifest = read(directory / "freeze_manifest.json")
    manifest["freezes"][1]["sha256"] = rebuilt["sha256"]
    write(directory / "freeze_manifest.json", sealed(manifest))


def test_two_lists_scored_in_different_modes_or_booking_an_id_with_no_recorded_identity_do_not_verify(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    _reseal_second_list(tmp_path, lambda p: p["scoring"].update(mode="masked_pll"))
    with pytest.raises(ValueError, match="scoring mode|one mode|disagrees"):
        load_frozen_audit(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    freeze(other, saved_policy)
    _reseal_second_list(other, lambda p: p["booked_identities"].pop(next(iter(p["booked_identities"]))))
    with pytest.raises(ValueError, match="no recorded VH.VL identity"):
        load_frozen_audit(other)


def test_a_policy_or_checkpoint_that_the_two_freezes_do_not_share_with_the_manifest_does_not_verify(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    _reseal_second_list(tmp_path, lambda p: p.update(checkpoint_sha256="5" * 64))
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        load_frozen_audit(tmp_path)


# -- the report phase refuses to publish what does not recount, and builds everything before it writes anything ------------------------

def test_a_report_that_fails_either_recount_is_never_published(tmp_path, saved_policy, monkeypatch):
    frozen = freeze(tmp_path, saved_policy)
    real_table = portfolio.recount_report
    monkeypatch.setattr(portfolio, "recount_report", lambda report: {"matches": False, "mismatches": []})
    with pytest.raises(ValueError, match="own rows"):
        report_requests(frozen, Loader())
    monkeypatch.setattr(portfolio, "recount_report", real_table)
    monkeypatch.setattr(portfolio, "recount_from_inputs", lambda *a, **k: {"matches": False, "differs": ["counts"]})
    with pytest.raises(ValueError, match="frozen inputs"):
        report_requests(frozen, Loader())
    assert audit_files(tmp_path) == FREEZE_FILES


def test_every_report_is_built_and_checked_in_memory_before_any_file_is_written(tmp_path, saved_policy, monkeypatch):
    frozen = freeze(tmp_path, saved_policy)
    real_build, real_write = portfolio.report_frozen_bookings, base_audit._Publisher.write
    built, written = [], []

    def build(freeze_path, table, **options):
        cell = (Path(freeze_path).name, options["evaluation_column"])
        built.append(cell)
        if cell == ("frozen_1.json", "kd_tB"):                                      # the LAST cell, its first (builder) call
            raise RuntimeError("the last report cannot be built")
        return real_build(freeze_path, table, **options)

    monkeypatch.setattr(portfolio, "report_frozen_bookings", build)
    monkeypatch.setattr(base_audit._Publisher, "write", lambda self, path, document: (written.append(Path(path).name), real_write(self, path, document))[1])
    with pytest.raises(RuntimeError, match="last report"):
        report_requests(frozen, Loader())
    assert ("frozen_0.json", "kd_tA") in built and built[-1] == ("frozen_1.json", "kd_tB")      # earlier cells WERE built...
    assert written == []                                                                         # ...and nothing was attempted on disk


# -- the protocol schema, judged on its own (cross-binding would otherwise mask every one of these) ------------------------------------------

def read_protocol_document():
    return json.loads(json.dumps(build_protocol(make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS,
                                                selector_spec=SELECTOR_SPEC, aggregation="all_pass", aliases={"s_ext": "s"}).document()))


def _protocol(**edits):
    document = read_protocol_document()
    document.update(edits)
    return sealed(document)


def _request_edit(index, **changes):
    document = read_protocol_document()
    document["requests"][index].update(changes)
    return sealed(document)


def _draws_edit(**changes):
    """A draws block whose INNER digest is recomputed, so only the rule under test can refuse it."""
    draws = {**read_protocol_document()["draws"], **changes}
    if "sha256" not in changes:
        draws["sha256"] = digest(draws["values"])
    return _protocol(draws=draws)


_FIRST = lambda: read_protocol_document()["requests"][0]   # noqa: E731

MALFORMED_PROTOCOLS = {
    "wrong_schema": (lambda: _protocol(schema="base-audit-protocol/0"), "not a base-audit protocol"),
    "extra_field": (lambda: _protocol(extra=1), "fields"),
    "not_a_sha": (lambda: _protocol(eligible_frame_sha256="xyz"), "eligible frame digest"),
    "uppercase_sha": (lambda: _protocol(eligible_frame_sha256="A" * 64), "eligible frame digest"),
    "zero_candidates": (lambda: _protocol(candidates=0), "positive integers"),
    "bool_candidates": (lambda: _protocol(candidates=True), "positive integers"),
    "zero_slots": (lambda: _protocol(slot_budget=0), "positive integers"),
    "budget_below_candidates": (lambda: _protocol(scorer_call_budget_per_request=4), "at least one call per candidate"),
    "one_request": (lambda: _protocol(requests=[_FIRST()]), "exactly two"),
    "four_requests": (lambda: _protocol(requests=read_protocol_document()["requests"] * 2), "exactly two"),
    "requests_not_a_list": (lambda: _protocol(requests="AB"), "requests are a list"),
    "request_extra_key": (lambda: _request_edit(0, extra=1), "fields"),
    "request_bad_name": (lambda: _request_edit(0, name=".."), "simple identifier"),
    "request_bad_column": (lambda: _request_edit(1, column=""), "simple identifier"),
    "request_condition_not_a_dict": (lambda: _request_edit(0, condition="high"), "condition"),
    "request_condition_empty": (lambda: _request_edit(0, condition={}), "condition"),
    "request_condition_unknown_family": (lambda: _request_edit(0, condition={"family": "nope", "bin": "high", "assay": "tA"}), "family"),
    "names_collide_case_insensitively": (lambda: _request_edit(1, name="a"), "distinct names"),
    "columns_collide_case_insensitively": (lambda: _request_edit(1, column="KD_TA"), "distinct names"),
    "same_condition": (lambda: _request_edit(1, condition=_FIRST()["condition"]), "same condition"),
    "unknown_aggregation": (lambda: _protocol(aggregation="median"), "aggregation"),
    "bad_aliases_digest": (lambda: _protocol(aliases_sha256="abc"), "aliases digest"),
    "draws_not_shared": (lambda: _draws_edit(shared=False), "one shared list"),
    "draws_wrong_length": (lambda: _draws_edit(values=[0.1]), "draws for a slot budget"),
    "draw_out_of_range": (lambda: _draws_edit(values=[0.1, 0.2, 1.5, 0.3, None]), "in \\[0, 1\\)"),
    "draw_is_int": (lambda: _draws_edit(values=[0, 0.2, 0.3, 0.4, None]), "canonical"),
    "draw_is_negative_zero": (lambda: _draws_edit(values=[-0.0, 0.2, 0.3, 0.4, None]), "canonical"),
    "draws_digest_stale": (lambda: _draws_edit(sha256="6" * 64), "do not match their digest"),
    "selector_not_normalised": (lambda: _protocol(selector={"name": "m", "version": "1"}), "normalised selector"),
    "digest_stale": (lambda: {**read_protocol_document(), "slot_budget": 6}, "own digest"),
}


def test_the_protocol_validator_accepts_what_the_writer_writes():
    assert base_audit._check_protocol_document(read_protocol_document())["aliases_sha256"] is not None


@pytest.mark.parametrize("name", sorted(MALFORMED_PROTOCOLS))
def test_the_protocol_validator_refuses_each_malformed_form_for_the_reason_under_test(name):
    build, match = MALFORMED_PROTOCOLS[name]
    with pytest.raises(ValueError, match=match):
        base_audit._check_protocol_document(build())


# -- a SELF-CONSISTENT chain with an invalid protocol, and manifests that lie in ways the digests cannot see ----------------------------------

def rebuild_chain(directory, *, protocol=None, provenance=None, manifest=None):
    """Edit the protocol / each freeze's provenance / the manifest, then make EVERY file consistent with the edited protocol:
    freezes carry its digest, selector, draws and request conditions, and the manifest names the re-built freezes. Only the
    reader's OWN rules can refuse the result, because every cross-check between files passes."""
    directory = Path(directory)
    document = read(directory / "evaluation_protocol.json")
    if protocol:
        protocol(document)
    document = sealed(document)
    write(directory / "evaluation_protocol.json", document)
    pointer = read(directory / "freeze_manifest.json")
    pointer["protocol"]["sha256"] = document["sha256"]
    for index, entry in enumerate(pointer["freezes"]):
        artifact = portfolio.load_frozen_bookings(directory / entry["path"])
        edited = json.loads(json.dumps(artifact["provenance"]))
        edited.update(evaluation_protocol_sha256=document["sha256"], draws_sha256=document["draws"]["sha256"],
                      selector=document["selector"], request_condition=document["requests"][index]["condition"])
        if provenance:
            provenance(index, edited)
        rebuilt = portfolio.build_frozen_bookings(artifact["request"], artifact["bookings"], provenance=edited)
        write(directory / entry["path"], rebuilt)
        entry["sha256"] = rebuilt["sha256"]
    if manifest:
        manifest(pointer)
    write(directory / "freeze_manifest.json", sealed(pointer))


def test_a_protocol_that_every_other_file_agrees_with_is_still_refused_when_its_own_rules_are_broken(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, protocol=lambda p: p.update(aggregation="median"))
    with pytest.raises(ValueError, match="aggregation"):
        load_frozen_audit(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    freeze(other, saved_policy)
    rebuild_chain(other, protocol=lambda p: p["draws"]["values"].__setitem__(2, 1.5) or p["draws"].update(sha256=digest(p["draws"]["values"])))
    with pytest.raises(ValueError, match="draw"):
        load_frozen_audit(other)


def _reseal_manifest(directory, mutate):
    manifest = read(directory / "freeze_manifest.json")
    mutate(manifest)
    write(directory / "freeze_manifest.json", sealed(manifest))


@pytest.mark.parametrize("name,mutate,match", [
    ("one_freeze_listed", lambda m: m["freezes"].pop(), "one freeze per protocol request"),
    ("freezes_swapped", lambda m: m["freezes"].reverse(), "in protocol order"),
    ("policy_digest_stale", lambda m: m.update(policy_identity_sha256="7" * 64), "identity does not match its digest"),
    ("benchmark_grade_lies", lambda m: m.update(benchmark_grade=True), "one mode"),
    ("mode_edited", lambda m: m.update(scoring_mode="masked_pll"), "one mode"),
    ("protocol_path_elsewhere", lambda m: m["protocol"].update(path="other.json"), "evaluation_protocol.json"),
    ("extra_field", lambda m: m.update(note="x"), "fields"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_a_manifest_that_is_correctly_sealed_but_wrong_about_the_chain_is_refused(name, mutate, match, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    _reseal_manifest(tmp_path, mutate)
    with pytest.raises(ValueError, match=match):
        load_frozen_audit(tmp_path)
    _refused_with_zero_reads(tmp_path)


def test_a_list_that_records_no_scoring_block_does_not_verify(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    _reseal_second_list(tmp_path, lambda p: p.update(scoring="none recorded"))
    with pytest.raises(ValueError, match="no scoring mode"):
        load_frozen_audit(tmp_path)
