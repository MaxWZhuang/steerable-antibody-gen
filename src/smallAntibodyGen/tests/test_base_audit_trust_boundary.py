"""The base audit's TRUST BOUNDARY: every way a file, a loader or a policy could make the chain say something it did not verify.

Each defect here was reproduced on the pre-fix code first (a re-sealed forgery that verified, a report that was published after the
chain broke, an alias map that merged two antibodies) and is pinned by a test that fails on that code. The loader spy records a call
as its FIRST statement, so a refusal cannot hide a read behind an assertion.
"""
from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from unittest import mock
from types import MappingProxyType

import pytest

from smallAntibodyGen.code_revision import is_code_revision
from smallAntibodyGen.eval_harness import build_protocol, load_frozen_audit, report_requests, verify_audit
from smallAntibodyGen.eval_harness import base_audit
from smallAntibodyGen.evaluation import portfolio
from smallAntibodyGen.policies.base import digest
from test_base_audit_envelope import (
    FREEZE_FILES, Loader, _forge_replacement_for_second_list, _refused_with_zero_reads, _tables, freeze, read, rebuild_chain, sealed, write,
)
from test_base_audit_hardening import ConditionBlind, FlatScores, _receiver
from test_dplm_policy import conditioned
from test_two_request_reporting import (  # noqa: F401
    DRAWS, REQUESTS, SELECTOR_SPEC, SEQS, SPEC, RowPolicy, fresh_receiver, make_frame, saved_policy, set_condition_rows,
)


def files_of(directory):
    """What is in the audit directory, apart from the saved model the ``saved_policy`` fixture drops there."""
    return sorted(path.name for path in Path(directory).iterdir() if path.name != "request-model.pt")


def reported(directory, checkpoint, **freeze_overrides):
    """A complete audit: freeze + report. Returns the FrozenAudit."""
    frozen = freeze(directory, checkpoint, **freeze_overrides)
    report_requests(frozen, Loader())
    return frozen


def reseal_report(directory, mutate, cell=(0, 0)):
    """Edit one saved report and make the audit summary agree with the new file bytes (re-sealed, so only a CROSS-check can object)."""
    path = Path(directory) / base_audit.report_file(*cell)
    report = read(path)
    mutate(report)
    write(path, report)
    summary = read(Path(directory) / "audit.json")
    for entry in summary["reports"]:
        if (entry["booking_index"], entry["evaluation_index"]) == cell:
            entry["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(Path(directory) / "audit.json", sealed(summary))


def rederive_summary(directory):
    """Write the audit summary a careful forger would: derived HONESTLY from the files as they now are, so only the reports'
    own consistency with the chain can object."""
    loaded = load_frozen_audit(directory)
    reports, shas = {}, {}
    for i in range(2):
        for j in range(2):
            reports[i, j], shas[i, j] = base_audit._read_once(Path(directory) / base_audit.report_file(i, j), "report")
    write(Path(directory) / "audit.json", sealed(base_audit._summary_body(loaded, reports, shas)))


# -- verify_audit must derive what it checks, not compare the file to itself -------------------------------------------------------------

def test_verify_audit_refuses_a_report_that_books_a_different_antibody_than_the_verified_freeze(tmp_path, saved_policy):
    """Reproduced: the booked ids and identities in a saved report were replaced, the summary re-sealed, and verification passed even
    against the ORIGINAL manifest pin, because the verifier compared the report's claimed freeze digest but never its booked vector."""
    frozen = reported(tmp_path, saved_policy)
    assert verify_audit(tmp_path, expected_manifest_sha256=frozen.manifest_sha256)["ok"] is True      # control: untouched

    def swap(report):
        for slot in report["slots"]:
            if slot["booked"] == "a":
                slot["booked"] = slot["identity"] = "never-booked"

    reseal_report(tmp_path, swap)
    with pytest.raises(ValueError, match="booked"):
        verify_audit(tmp_path, expected_manifest_sha256=frozen.manifest_sha256)


def _copy_audit_files(source, destination, prefixes):
    for path in Path(source).iterdir():
        if path.name.startswith(prefixes):
            (Path(destination) / path.name).write_bytes(path.read_bytes())


def test_the_report_phase_refuses_a_different_valid_publication_of_the_same_manifest(tmp_path, saved_policy, monkeypatch):
    """Reproduced: another internally valid set of reports and summary for the SAME manifest appeared right after audit.json was
    written; the report phase returned 3 hits while the file on disk said 0. The publication is pinned by its own digest."""
    real, other = tmp_path / "real", tmp_path / "other"
    real.mkdir()
    other.mkdir()
    frozen = freeze(real, saved_policy)
    _copy_audit_files(real, other, ("frozen_", "freeze_", "evaluation_"))
    zero = {column: {identity: (False, False) for identity in table} for column, table in _tables().items()}
    report_requests(other, Loader(zero))                                              # a genuine audit of the same freeze
    original = base_audit._Publisher.write

    def swap_after_the_summary(self, path, document):
        digest_of_file = original(self, path, document)
        if Path(path).name == "audit.json":
            _copy_audit_files(other, real, ("report_", "audit"))
        return digest_of_file

    monkeypatch.setattr(base_audit._Publisher, "write", swap_after_the_summary)
    with pytest.raises(ValueError, match="expected"):
        report_requests(frozen, Loader())
    assert not list(real.glob("report_*.json")) and not (real / "audit.json").exists()


def test_the_audit_summary_carries_the_model_and_checkpoint_the_manifest_records(tmp_path, saved_policy):
    """A positive assertion about what the writer EMITS, from independent sources (the checkpoint's own bytes, the report files),
    so removing a field from the summary cannot hide behind a tamper test that adds a key."""
    frozen = reported(tmp_path, saved_policy)
    summary = read(tmp_path / "audit.json")
    assert summary["checkpoint_sha256"] == hashlib.sha256(Path(saved_policy).read_bytes()).hexdigest()
    assert summary["policy_identity_sha256"] == frozen.manifest["policy_identity_sha256"]
    assert set(summary) == {"schema", "protocol_sha256", "manifest_sha256", "requests", "aggregation", "aliases_sha256", "scoring_mode",
                            "benchmark_grade", "policy_identity_sha256", "checkpoint_sha256", "assay_tables", "assay_columns_read",
                            "evaluation_spec_sha256", "code_revision",
                            "reports", "requested_hits", "joint_hits", "distinct_joint_hits", "sha256"}
    for key in ("requested_hits", "joint_hits", "distinct_joint_hits"):
        by_files = {name: {column: read(tmp_path / f"report_{i}_{j}.json")["counts"][key] for j, column in enumerate(("kd_tA", "kd_tB"))}
                    for i, name in enumerate(("A", "B"))}
        assert summary[key] == by_files


@pytest.mark.parametrize("name,mutate", [
    ("benchmark_grade", lambda s: s.update(benchmark_grade=True)),
    ("scoring_mode", lambda s: s.update(scoring_mode="exact_ar")),
    ("requests_emptied", lambda s: s.update(requests=[])),
    ("request_column_renamed", lambda s: s["requests"][0].update(column="elsewhere")),
    ("entry_count_forged", lambda s: s["reports"][0]["counts"].update(joint_hits=999)),
    ("aliases_digest", lambda s: s.update(aliases_sha256="a" * 64)),
    ("aggregation", lambda s: s.update(aggregation="any_pass")),
    ("assay_columns_read", lambda s: s.update(assay_columns_read=[])),
    ("assay_table_digest", lambda s: s["assay_tables"]["kd_tA"].update(sha256="b" * 64)),
    ("extra_field", lambda s: s.update(note="added later")),
    ("matrix_forged", lambda s: s["requested_hits"]["A"].update(kd_tA=0)),
    ("policy_identity", lambda s: s.update(policy_identity_sha256="c" * 64)),
    ("checkpoint", lambda s: s.update(checkpoint_sha256="d" * 64)),
    ("distinct_matrix", lambda s: s["distinct_joint_hits"]["A"].update(kd_tA=0)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_re_sealed_audit_summary_is_refused_when_any_claim_in_it_is_not_what_the_chain_derives(name, mutate, tmp_path, saved_policy):
    """The summary is DERIVED from the verified freezes, protocol and reports and compared whole; a claim nothing recomputes is a
    claim anyone can re-seal."""
    reported(tmp_path, saved_policy)
    summary = read(tmp_path / "audit.json")
    mutate(summary)
    write(tmp_path / "audit.json", sealed(summary))
    with pytest.raises(ValueError):
        verify_audit(tmp_path)


def test_a_report_that_is_not_a_portfolio_report_or_lacks_a_section_is_refused(tmp_path, saved_policy):
    reported(tmp_path, saved_policy)
    report = read(tmp_path / "report_1_1.json")
    report["schema"] = "measured-portfolio-report/0"
    write(tmp_path / "report_1_1.json", report)
    rederive_summary(tmp_path)                                                       # the summary agrees with the files as they are
    with pytest.raises(ValueError, match="is not a measured-portfolio-report"):
        verify_audit(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    reported(other, saved_policy)
    reseal_report(other, lambda r: r.pop("inputs"))
    with pytest.raises(ValueError, match="malformed"):
        verify_audit(other)


@pytest.mark.parametrize("name,edit", [
    ("bogus_table_digest_on_both_reports_of_a_column", lambda r: r["inputs"].update(assay_table_sha256="bogus")),
    ("missing_table_digest", lambda r: r["inputs"].pop("assay_table_sha256")),
    ("wrong_slot_count", lambda r: r["inputs"].update(bookings_slots=999)),
    ("bool_slot_count", lambda r: r["inputs"].update(bookings_slots=True)),
    ("inputs_is_a_list", lambda r: r.update(inputs=[])),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_report_whose_inputs_are_not_real_is_refused_as_a_value_error(name, edit, tmp_path, saved_policy):
    """Reproduced: ``bookings_slots=999`` and two ``bogus`` table digests verified; a missing digest escaped as a KeyError and a
    list as a TypeError, outside the function that exists to turn these into refusals."""
    reported(tmp_path, saved_policy)
    for cell in ((0, 0), (1, 0)):                                                    # both reports of the column, so they agree
        reseal_report(tmp_path, edit, cell=cell)
    with pytest.raises(ValueError, match="inputs"):
        verify_audit(tmp_path)


def test_a_bool_is_not_a_slot_count_even_when_the_protocol_has_one_slot(tmp_path, saved_policy):
    """``True == 1``: with a single slot an equality against the slot budget would accept ``bookings_slots: true``."""
    frozen = freeze(tmp_path, saved_policy, slot_budget=1, draws=(0.1,))
    report_requests(frozen, Loader())
    assert verify_audit(tmp_path)["ok"] is True                                       # control: a one-slot audit is legitimate
    for cell in ((0, 0), (1, 0)):
        reseal_report(tmp_path, lambda report: report["inputs"].update(bookings_slots=True), cell=cell)
    with pytest.raises(ValueError, match="inputs"):
        verify_audit(tmp_path)


def _forged_from_another_table(directory, request_index, column_index, change):
    """The report an honest builder would write for this frozen list from a DIFFERENT table, carrying the REAL table's digest,
    so it recounts, its summary can be re-derived, and only a comparison between reports can notice."""
    directory = Path(directory)
    column = ("kd_tA", "kd_tB")[column_index]
    table = dict(_tables()[column])
    change(table)
    report = portfolio.report_frozen_bookings(directory / f"frozen_{request_index}.json", table, aliases=None, aggregation=None,
                                              evaluation_column=column, raw_values=None, units=None, off_panel_predictions=None)
    assert portfolio.recount_report(report)["matches"]
    report["inputs"]["assay_table_sha256"] = read(directory / f"report_{request_index}_{column_index}.json")["inputs"]["assay_table_sha256"]
    return report


def test_two_reports_on_one_column_cannot_disagree_about_a_candidate(tmp_path, saved_policy):
    """Reproduced: report 0_0 said ``s`` fails, report 1_0 (same column, same table digest) said it passes, every report recounted
    and the re-derived summary matched, so the audit verified under the original manifest pin."""
    frozen = reported(tmp_path, saved_policy)
    forged = _forged_from_another_table(tmp_path, 0, 0, lambda table: table.update(s=(False, True)))     # ONLY ``requested`` differs
    reseal_report(tmp_path, lambda report: (report.clear(), report.update(forged)), cell=(0, 0))
    rederive_summary(tmp_path)
    with pytest.raises(ValueError, match="contradict"):
        verify_audit(tmp_path, expected_manifest_sha256=frozen.manifest_sha256)


def test_a_known_downstream_verdict_cannot_differ_between_columns(tmp_path, saved_policy):
    """Both reports on the second column are forged alike, so the two columns' reports agree among themselves; only the shared
    downstream endpoint (one measurement) gives it away. A candidate with no row in a column stays allowed (a documented limit)."""
    frozen = reported(tmp_path, saved_policy)
    for request_index in (0, 1):
        forged = _forged_from_another_table(tmp_path, request_index, 1, lambda table: table.update(s=(True, False)))
        reseal_report(tmp_path, lambda report, forged=forged: (report.clear(), report.update(forged)), cell=(request_index, 1))
    rederive_summary(tmp_path)
    with pytest.raises(ValueError, match="contradict"):
        verify_audit(tmp_path, expected_manifest_sha256=frozen.manifest_sha256)


def test_an_unmeasured_downstream_verdict_contradicts_a_measured_one_when_the_row_provably_exists(tmp_path, saved_policy):
    """Column A says (requested, downstream) = (True, True) and column B says (True, None) for one candidate. B's measured
    ``requested`` proves the row EXISTS, so the absent-row exception cannot explain the None; the writer refuses these tables."""
    frozen = reported(tmp_path, saved_policy)
    for request_index in (0, 1):
        forged = _forged_from_another_table(tmp_path, request_index, 1, lambda table: table.update(s=(True, None)))
        reseal_report(tmp_path, lambda report, forged=forged: (report.clear(), report.update(forged)), cell=(request_index, 1))
    rederive_summary(tmp_path)
    with pytest.raises(ValueError, match="contradict"):
        verify_audit(tmp_path, expected_manifest_sha256=frozen.manifest_sha256)


def test_an_alias_map_that_sends_two_booked_ids_to_one_name_is_refused_on_reload_and_on_verify(tmp_path, saved_policy):
    """The writer's injectivity rule needs the whole frame; the reader has the booked ids, which is enough to refuse it."""
    aliases = {"a": "x", "b": "x"}                                  # booked: a in list A, b in list B (two different VH|VL)
    frozen = freeze(tmp_path, saved_policy)                          # a protocol that committed NO aliases...
    rebuild_chain(tmp_path, protocol=lambda p: p.update(aliases_sha256=digest(aliases)))        # ...re-sealed to commit this map
    loader = Loader()
    with pytest.raises(ValueError, match="merge"):
        report_requests(tmp_path, loader, aliases=aliases)
    assert loader.columns == []                                      # refused BEFORE any assay was read


def test_a_report_whose_applied_aliases_merge_two_booked_candidates_is_refused_by_the_verifier(tmp_path, saved_policy):
    """The careful forger: re-seal the protocol and rebuild the freezes and manifest, then build all four reports with the HONEST builder
    under the merged map and re-derive the summary, so every digest and every recount is consistent."""
    reported(tmp_path, saved_policy)
    merged = {"a": "x", "b": "x"}
    rebuild_chain(tmp_path, protocol=lambda p: p.update(aliases_sha256=digest(merged)))
    for i in range(2):
        for j, column in enumerate(("kd_tA", "kd_tB")):
            table = {("x" if identity in merged else identity): pair for identity, pair in _tables()[column].items()}
            report = portfolio.report_frozen_bookings(tmp_path / f"frozen_{i}.json", table, aliases=merged, aggregation=None,
                                                      evaluation_column=column, raw_values=None, units=None, off_panel_predictions=None)
            report["inputs"]["assay_table_sha256"] = digest(column)                  # one digest per column, the same on both reports
            write(tmp_path / f"report_{i}_{j}.json", report)
    rederive_summary(tmp_path)
    with pytest.raises(ValueError, match="merge"):
        verify_audit(tmp_path)


def test_a_plain_copy_goes_through_lists_and_tuples_and_keeps_their_kind():
    """Reproduced: a mapping proxy inside a list still raised TypeError, so 'at any depth' overstated the first fix. A table row is a
    tuple (a pair) or a list (replicates): the copy must not turn one into the other."""
    source = {"a": [MappingProxyType({"k": 1}), (MappingProxyType({"k": 2}), [MappingProxyType({"k": 3})])], "pair": (True, False)}
    copy_ = base_audit._own(source)
    assert copy_ == {"a": [{"k": 1}, ({"k": 2}, [{"k": 3}])], "pair": (True, False)}
    assert type(copy_["a"]) is list and type(copy_["a"][1]) is tuple and type(copy_["a"][1][1]) is list and type(copy_["pair"]) is tuple
    assert type(copy_["a"][0]) is dict and type(copy_["a"][1][0]) is dict                         # no proxy survives


def test_provenance_and_report_fields_are_compared_exactly_not_by_python_equality(tmp_path, saved_policy):
    """``False == 0`` and a missing key ``== None``: a ``booking_index: false`` or a report with no ``aggregation`` key is not the value
    the writer wrote."""
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, p: p.update(booking_index=False) if index == 0 else None)
    with pytest.raises(ValueError, match="disagrees"):
        load_frozen_audit(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    reported(other, saved_policy)
    reseal_report(other, lambda report: report.pop("aggregation"))
    with pytest.raises(ValueError, match="says aggregation"):
        verify_audit(other)


def test_a_report_that_applied_a_different_alias_map_than_the_protocol_committed_is_refused(tmp_path, saved_policy):
    """recount_report cannot see this: the rows of a forged report still recount, so only the committed digest can object."""
    reported(tmp_path, saved_policy)                                                 # the protocol committed NO aliases
    reseal_report(tmp_path, lambda r: r["joins"].update(aliases_applied={"zz": "a"}))
    with pytest.raises(ValueError, match="alias map"):
        verify_audit(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    aliases = {"s_ext": "s"}
    frozen = freeze(other, saved_policy, aliases=aliases)                            # the protocol committed {s_ext: s}
    tables = _tables()
    for table in tables.values():
        table["s_ext"] = table.pop("s")
    report_requests(frozen, Loader(tables), aliases=aliases)
    assert verify_audit(other)["ok"] is True                                         # control
    reseal_report(other, lambda r: r["joins"].update(aliases_applied={}))
    with pytest.raises(ValueError, match="alias map"):
        verify_audit(other)


def test_reports_on_one_column_that_were_built_from_different_assay_tables_are_refused(tmp_path, saved_policy):
    reported(tmp_path, saved_policy)
    report = read(tmp_path / "report_1_0.json")
    report["inputs"]["assay_table_sha256"] = "f" * 64
    write(tmp_path / "report_1_0.json", report)
    rederive_summary(tmp_path)                                                       # every digest in the summary is the honest one
    with pytest.raises(ValueError, match="one assay table"):
        verify_audit(tmp_path)


def test_verify_audit_reads_every_file_once_so_the_bytes_that_were_hashed_are_the_bytes_that_were_parsed(tmp_path, saved_policy, monkeypatch):
    reported(tmp_path, saved_policy)
    opened = []

    def counting(real):
        def wrapper(file, *args, **kwargs):
            opened.append(Path(os.fspath(file)).name)
            return real(file, *args, **kwargs)
        return wrapper

    monkeypatch.setattr(builtins, "open", counting(builtins.open))
    real_path_open = Path.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: (opened.append(self.name), real_path_open(self, *a, **k))[1])
    verify_audit(tmp_path)
    for name in ("report_0_0.json", "report_0_1.json", "report_1_0.json", "report_1_1.json", "audit.json", "freeze_manifest.json",
                 "evaluation_protocol.json", "frozen_0.json", "frozen_1.json"):
        assert opened.count(name) == 1, f"{name} was opened {opened.count(name)} times"


# -- the reader is the trust boundary: a self-consistent forgery must meet the writer's own rules ----------------------------------------

BAD_CONDITIONS = {
    "empty": {},
    "unknown_family": {"family": "nope", "bin": "high", "assay": "tA"},
    "unknown_bin": {"family": "affinity", "bin": "nope", "assay": "tA"},
    "extra_key": {"family": "affinity", "bin": "high", "assay": "tA", "extra": 1},
    "assay_not_text": {"family": "affinity", "bin": "high", "assay": 5},
}


@pytest.mark.parametrize("name", sorted(BAD_CONDITIONS))
def test_a_request_condition_that_is_not_a_real_condition_is_refused_on_load(name, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, protocol=lambda p: p["requests"][0].update(condition=BAD_CONDITIONS[name]))
    with pytest.raises(ValueError, match="condition"):
        load_frozen_audit(tmp_path)
    _refused_with_zero_reads(tmp_path)


def test_an_invented_scoring_mode_marked_benchmark_grade_is_refused_on_load(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)

    def everywhere(index, provenance):
        provenance["scoring"] = {**provenance["scoring"], "mode": "bogus"}
        provenance["benchmark_grade"] = True

    rebuild_chain(tmp_path, provenance=everywhere, manifest=lambda m: m.update(scoring_mode="bogus", benchmark_grade=True))
    with pytest.raises(ValueError, match="scoring mode"):
        load_frozen_audit(tmp_path)


@pytest.mark.parametrize("name,edit", [
    ("negative_calls", lambda p: p.update(scorer_calls=-1)),
    ("calls_not_the_candidate_count", lambda p: p.update(scorer_calls=99)),
    ("bool_calls", lambda p: p.update(scorer_calls=True)),
    ("calls_and_scoring_block_agree_on_the_wrong_number", lambda p: (p.update(scorer_calls=4), p["scoring"].update(calls=4))),
    ("budget_not_the_protocols", lambda p: p.update(scorer_call_budget=99)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_impossible_scorer_call_counts_are_refused_on_load(name, edit, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, provenance: edit(provenance) if index == 0 else None)
    with pytest.raises(ValueError, match="scorer.call"):
        load_frozen_audit(tmp_path)


@pytest.mark.parametrize("name,edit", [
    ("null_identity", lambda ids: ids.update(a=None)),
    ("number_identity", lambda ids: ids.update(a=5)),
    ("no_chain_boundary", lambda ids: ids.update(a="QVQLVESGGG")),
    ("an_id_that_was_never_booked", lambda ids: ids.update(zz="QVQ|DIQ")),
    ("empty_heavy_chain", lambda ids: ids.update(a="|DIQMTQSPSS")),
    ("two_chain_boundaries", lambda ids: ids.update(a="QVQ|DIQ|X")),
    ("heavy_not_amino_acids", lambda ids: ids.update(a="!|?")),
    ("light_not_amino_acids", lambda ids: ids.update(a="QVQLVESGGG|D!Q")),
], ids=lambda value: value if isinstance(value, str) else "")
def test_booked_identities_must_be_exactly_the_booked_ids_with_real_identities(name, edit, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, provenance: edit(provenance["booked_identities"]) if index == 0 else None)
    with pytest.raises(ValueError, match="identit"):
        load_frozen_audit(tmp_path)


def test_two_ids_cannot_name_one_physical_sequence(tmp_path, saved_policy):
    """Reproduced: ``a`` and ``b`` both recorded as ``A|`` reloaded and were counted as two distinct hits for one antibody."""
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, provenance: provenance["booked_identities"].update({"a": "A|"} if index == 0 else {"b": "A|"}))
    with pytest.raises(ValueError, match="same VH.VL sequence"):
        load_frozen_audit(tmp_path)


def test_the_two_lists_cannot_book_more_distinct_ids_than_the_protocol_has_candidates(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)                       # list A books {a,s,u}, list B books {b,c,s,u}: five ids between them

    def four_candidates(index, provenance):
        provenance.update(eligible_candidates=4, scorer_calls=4)
        provenance["scoring"] = {**provenance["scoring"], "calls": 4}

    rebuild_chain(tmp_path, protocol=lambda p: p.update(candidates=4), provenance=four_candidates)
    with pytest.raises(ValueError, match="more distinct ids than"):
        load_frozen_audit(tmp_path)


def test_one_id_cannot_name_two_different_sequences_in_the_two_lists(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, provenance: provenance["booked_identities"].update(s="QVQ|DIQ") if index == 1 else None)
    with pytest.raises(ValueError, match="identit"):
        load_frozen_audit(tmp_path)


@pytest.mark.parametrize("name,edit", [
    ("bool_in_the_freeze", lambda p: p.update(scorer_calls=True)),
    ("integral_float_in_both_places", lambda p: (p.update(scorer_calls=5.0), p["scoring"].update(calls=5.0))),
    ("integral_float_in_the_scoring_block_only", lambda p: p["scoring"].update(calls=5.0)),
    ("bool_in_the_scoring_block_only", lambda p: p["scoring"].update(calls=True)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_scorer_call_counts_are_whole_numbers_in_both_places(name, edit, tmp_path, saved_policy):
    """``True == 1`` and ``5.0 == 5``: an equality with the candidate count cannot be the only guard."""
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, provenance: edit(provenance) if index == 0 else None)
    with pytest.raises(ValueError, match="whole number"):
        load_frozen_audit(tmp_path)


@pytest.mark.parametrize("name,edit,match", [
    ("scoring_block_counts_other_calls", lambda p: p["scoring"].update(calls=4), "scorer calls"),
    ("score_direction_lower", lambda p: p["scoring"].update(direction="lower_is_better"), "direction or benchmark"),
    ("benchmark_grade_contradicts_the_mode", lambda p: p.update(benchmark_grade=True), "direction or benchmark"),
], ids=lambda value: value if isinstance(value, str) else "")
def test_freeze_metadata_that_contradicts_itself_is_refused_on_load(name, edit, match, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, provenance: edit(provenance) if index == 0 else None)
    with pytest.raises(ValueError, match=match):
        load_frozen_audit(tmp_path)


def test_freezes_scored_in_a_mode_the_manifest_does_not_declare_are_refused_even_when_each_freeze_is_consistent(tmp_path, saved_policy):
    """Each list says masked_pll and is graded as a benchmark, so every per-list rule passes; only the manifest, which says
    synthetic, can object."""
    freeze(tmp_path, saved_policy)

    def masked(index, provenance):
        provenance["scoring"] = {**provenance["scoring"], "mode": "masked_pll"}
        provenance["benchmark_grade"] = True

    rebuild_chain(tmp_path, provenance=masked)
    with pytest.raises(ValueError, match="one mode"):
        load_frozen_audit(tmp_path)


def test_a_checkpoint_digest_that_is_not_a_sha256_is_refused_even_when_manifest_and_freezes_agree(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, provenance=lambda index, provenance: provenance.update(checkpoint_sha256="xyz"),
                  manifest=lambda manifest: manifest.update(checkpoint_sha256="xyz"))
    with pytest.raises(ValueError, match="checkpoint digest"):
        load_frozen_audit(tmp_path)


def test_a_negative_zero_draw_is_not_the_canonical_form_the_writer_produces(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)

    def negative_zero(document):
        document["draws"]["values"][0] = -0.0
        document["draws"]["sha256"] = digest(document["draws"]["values"])

    rebuild_chain(tmp_path, protocol=negative_zero)
    with pytest.raises(ValueError, match="draws"):
        load_frozen_audit(tmp_path)


def test_selector_parameters_with_a_repeated_key_are_refused_and_not_silently_collapsed():
    with pytest.raises(ValueError, match="repeats the key|repeat"):
        base_audit._selector_spec({"name": "m", "version": "1", "params": {1: 7, "1": 9}})
    assert base_audit._selector_spec({"name": "m", "version": "1", "params": {"k": 3}})["params"] == {"k": 3}      # control


# -- aliases may not make two eligible candidates one antibody -------------------------------------------------------------------------

def _protocol_with(aliases):
    return build_protocol(make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector_spec=SELECTOR_SPEC, aliases=aliases)


def test_aliases_that_send_two_eligible_candidates_to_one_name_are_refused():
    """Reproduced: ``{"a": "x", "b": "x"}`` was accepted, booking a and b then counted one distinct hit and one repeat, and two tables
    that each measured only one of them looked like a downstream conflict."""
    with pytest.raises(ValueError, match="merge"):
        _protocol_with({"a": "x", "b": "x"})
    with pytest.raises(ValueError, match="merge"):
        _protocol_with({"a": "b"})                                                   # still refused: a candidate onto another
    with pytest.raises(ValueError, match="merge"):
        _protocol_with({"a": "s", "b": "x"})                                         # a renamed onto s, which is itself a candidate
    with pytest.raises(ValueError, match="chains"):
        _protocol_with({"a": "b", "b": "c"})                                         # a chain is refused earlier, by the alias normaliser


@pytest.mark.parametrize("aliases", [{"s_ext": "s"}, {"s_ext": "s", "s_old": "s"}, {"s_ext": "s", "u_ext": "u"}, {"a": "a_ext"}],
                         ids=["one_external_name", "two_external_names_one_candidate", "two_candidates_each_renamed", "candidate_renamed"])
def test_aliases_that_keep_every_eligible_candidate_distinct_are_accepted(aliases):
    assert _protocol_with(aliases).aliases_sha256 is not None


# -- the report phase: the chain must still verify AFTER the loader has run and the reports are written ----------------------------------

def test_a_chain_broken_inside_the_loader_is_never_published(tmp_path, saved_policy):
    """Reproduced: the loader overwrote the manifest on its first call; the report phase still published audit.json, and
    verify_audit refused it only afterwards."""
    frozen = freeze(tmp_path, saved_policy)
    loader = Loader(on_call=lambda column, call: write(tmp_path / "freeze_manifest.json", {}) if call == 1 else None)
    with pytest.raises(ValueError):
        report_requests(frozen, loader)
    assert not list(tmp_path.glob("report_*.json")) and not (tmp_path / "audit.json").exists()


def test_a_read_only_mapping_is_a_legitimate_assay_table(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    tables = _tables()
    result = report_requests(frozen, Loader({column: MappingProxyType(table) for column, table in tables.items()}))
    assert result["requested_hits"]["A"]["kd_tA"] == 3 and verify_audit(tmp_path)["ok"] is True


def test_read_only_mappings_are_legitimate_inside_the_per_column_inputs_too(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    extras = {"units": MappingProxyType({"kd": "nM"}), "raw_values": MappingProxyType({"a": MappingProxyType({"kd": 2.0})})}
    result = report_requests(frozen, Loader({column: (table, extras) for column, table in _tables().items()}))
    assert result["reports"]["A"]["kd_tA"]["units"] == {"kd": "nM"} and verify_audit(tmp_path)["ok"] is True


def test_a_malformed_row_in_the_first_column_is_refused_before_the_second_column_is_read(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    tables = _tables(A={"a": "junk"})
    loader = Loader(tables)
    with pytest.raises(ValueError):
        report_requests(frozen, loader)
    assert loader.columns == ["kd_tA"]                                                # the second assay was never opened
    assert not list(tmp_path.glob("report_*.json"))


def test_an_explicit_pin_that_disagrees_with_the_audit_objects_own_pin_is_refused_before_any_read(tmp_path, saved_policy):
    """Reproduced: an old FrozenAudit plus an explicit pin for a REPLACEMENT manifest accepted the replacement."""
    frozen = freeze(tmp_path, saved_policy)
    _forge_replacement_for_second_list(tmp_path)
    replacement = read(tmp_path / "freeze_manifest.json")["sha256"]
    loader = Loader()
    with pytest.raises(ValueError, match="pin"):
        report_requests(frozen, loader, expected_manifest_sha256=replacement)
    assert loader.columns == [] and not list(tmp_path.glob("report_*.json"))
    with pytest.raises(ValueError, match="pin"):
        report_requests(frozen, Loader(), expected_protocol_sha256="e" * 64)         # a protocol pin that is not this audit's protocol


# -- selection: the same scores and the same draws must give the same list ---------------------------------------------------------------

def test_a_selector_that_books_differently_for_identical_scores_and_draws_is_refused(tmp_path, saved_policy):
    """Reproduced: the answers a, b, b, a on four successive calls passed the reverse-order replay, and request A booked ``a``
    while request B booked ``b`` for IDENTICAL score vectors and shared draws."""
    lists = iter([("a", "a", "s", "u", None), ("b", "b", "s", "u", None), ("b", "b", "s", "u", None), ("a", "a", "s", "u", None)])
    with pytest.raises(ValueError, match="identical scores"):
        freeze(tmp_path, saved_policy, receiver=_receiver(ConditionBlind), selector=lambda scores, draws: next(lists))
    assert files_of(tmp_path) == []


def test_equal_scores_with_a_deterministic_selector_still_freeze(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy, receiver=_receiver(FlatScores))                    # control: identical scores, identical lists
    assert files_of(tmp_path) == FREEZE_FILES


# -- the publisher ---------------------------------------------------------------------------------------------------------------------

def test_rollback_tries_every_file_it_owns_and_keeps_the_failure_that_started_it(tmp_path, monkeypatch):
    """Reproduced: an unlink that failed on the first file stranded both and replaced the original disk-full error."""
    first, second = tmp_path / "one.json", tmp_path / "two.json"
    real_unlink = Path.unlink

    def busy(self, *args, **kwargs):
        if self.name == "two.json":
            raise PermissionError("another process holds this file")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", busy)
    with pytest.raises(OSError, match="disk full") as caught:
        with base_audit._publishing() as publisher:
            publisher.write(first, {"a": 1})
            publisher.write(second, {"b": 2})
            raise OSError("disk full")
    assert not first.exists() and second.exists()                                      # the one that could be removed was removed
    assert any("two.json" in note for note in caught.value.__notes__)                # and the leftover is named


def test_a_parent_directory_another_writer_created_meanwhile_is_not_ours_to_remove(tmp_path, monkeypatch):
    """Reproduced: with ``mkdir(parents=True)`` the rollback later removed a parent that a concurrent writer had created."""
    leaf = tmp_path / "parent" / "leaf"
    real_mkdir = Path.mkdir

    def somebody_else_wins_the_parent(self, *args, **kwargs):
        if self.name == "parent":
            real_mkdir(self)                                                           # the other writer creates it first
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", somebody_else_wins_the_parent)
    with pytest.raises(OSError, match="disk full"):
        with base_audit._publishing() as publisher:
            publisher.ensure_directory(leaf)
            assert leaf.is_dir()
            raise OSError("disk full")
    assert (tmp_path / "parent").is_dir() and not leaf.exists()                         # only what WE created is gone


def test_a_directory_chain_that_fails_part_way_leaves_no_parent_behind(tmp_path, monkeypatch):
    leaf = tmp_path / "one" / "two" / "leaf"
    real_mkdir = Path.mkdir

    def fail_on_the_leaf(self, *args, **kwargs):
        if self.name == "leaf":
            real_mkdir(self.parent, parents=True, exist_ok=True)       # a recursive mkdir has already made the parents...
            raise OSError("no space for the leaf")                     # ...when the leaf itself fails
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_on_the_leaf)
    with pytest.raises(OSError, match="no space"):
        with base_audit._publishing() as publisher:
            publisher.ensure_directory(leaf)
    assert not (tmp_path / "one").exists()                                              # the parents this call made are not stranded


# -- CUT-05: the protocol file exists BEFORE the first score -------------------------------------------------------------------------

def test_the_protocol_file_is_written_and_verifiable_before_the_policy_scores_anything(tmp_path, saved_policy):
    registered = build_protocol(make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector_spec=SELECTOR_SPEC)
    from test_two_request_reporting import fresh_receiver
    receiver = fresh_receiver()
    seen = []
    real = receiver.score_sequences

    def spy(seqs):
        protocol_path = tmp_path / "evaluation_protocol.json"
        seen.append((protocol_path.is_file() and base_audit._read_self_hashed(protocol_path, base_audit.PROTOCOL_SCHEMA, "protocol")["sha256"],
                     (tmp_path / "freeze_manifest.json").exists(), sorted(path.name for path in tmp_path.glob("frozen_*.json"))))
        return real(seqs)

    receiver.score_sequences = spy
    freeze(tmp_path, saved_policy, receiver=receiver, expected_protocol_sha256=registered.sha256)
    assert seen and all(entry == (registered.sha256, False, []) for entry in seen[:1])          # before the FIRST score: protocol only
    assert len(seen) == 2                                                                         # one scoring pass per request


def test_a_scoring_failure_removes_the_protocol_file_that_was_written_before_it(tmp_path, saved_policy):
    from test_two_request_reporting import fresh_receiver
    receiver = fresh_receiver()

    def exploding(seqs):
        raise RuntimeError("the model fell over")

    receiver.score_sequences = exploding
    with pytest.raises(RuntimeError, match="fell over"):
        freeze(tmp_path, saved_policy, receiver=receiver)
    assert files_of(tmp_path) == []                                                               # nothing of ours is left behind


# -- a documented limit, pinned so it cannot change silently ----------------------------------------------------------

def test_a_downstream_failure_known_in_one_table_is_not_carried_into_a_table_with_no_row_for_that_candidate(tmp_path, saved_policy):
    """A documented limit: only identities present in BOTH tables are compared. So ``a`` fails downstream in the first table and has
    no row in the second: under the second column it is UNRESOLVED (it widens that cell's ceiling) and not a confirmed miss. The
    interval is looser than it could be, never wrong. Carrying the known failure across would tighten it; that changes what a
    report means, so it is a policy decision."""
    frozen = freeze(tmp_path, saved_policy)
    tables = _tables(A={"a": (True, False)})
    del tables["kd_tB"]["a"]
    result = report_requests(frozen, Loader(tables))
    first, second = result["reports"]["A"]["kd_tA"]["counts"], result["reports"]["A"]["kd_tB"]["counts"]
    assert first["confirmed_misses"] == 2 and second["unresolved"] == 3 and second["confirmed_misses"] == 0


# -- the checkpoint the freeze records is the checkpoint it loaded (closed by CUT-08) -----------------------------------------------------

def test_the_checkpoint_is_opened_once_and_its_digest_is_of_the_bytes_that_were_loaded(tmp_path, saved_policy, monkeypatch):
    opened, real_open = [], Path.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: (opened.append(self.name), real_open(self, *a, **k))[1])
    frozen = freeze(tmp_path, saved_policy)
    monkeypatch.undo()
    assert opened.count("request-model.pt") == 1
    assert frozen.manifest["checkpoint_sha256"] == hashlib.sha256(Path(saved_policy).read_bytes()).hexdigest()


def test_a_checkpoint_replaced_between_the_digest_and_the_load_cannot_split_them(tmp_path, saved_policy):
    """Reproduced: the file was hashed, then ``load_checkpoint(path)`` read the path AGAIN, so a replacement in between produced a freeze that
    recorded the digest of weights the policy never held. The load now reads the SAME open handle the digest was taken from."""
    original_bytes = Path(saved_policy).read_bytes()
    swapped = conditioned(SPEC, seed=1)
    set_condition_rows(swapped, swapped=True)
    other = tmp_path / "other-model.pt"
    RowPolicy(swapped).save_checkpoint(other)
    assert other.read_bytes() != original_bytes
    receiver = fresh_receiver()
    real = receiver.load_checkpoint

    def replace_then_load(source):
        try:
            os.replace(other, saved_policy)                                               # the path now names DIFFERENT weights
        except PermissionError:
            # Windows locks an open file against os.replace, which only triggers
            # when freeze_requests kept the digested handle open (the buggy
            # close-then-reopen path lets os.replace succeed and fails below).
            if os.name != "nt":
                raise
            assert hasattr(source, "read") and not isinstance(source, (str, os.PathLike))
        return real(source)

    receiver.load_checkpoint = replace_then_load
    frozen = freeze(tmp_path, saved_policy, receiver=receiver)
    reference = fresh_receiver()
    reference.load_checkpoint(io.BytesIO(original_bytes))
    assert frozen.manifest["checkpoint_sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert receiver.state_sha256() == reference.state_sha256()                           # the weights it held ARE the ones whose digest was recorded


def test_a_checkpoint_loads_from_a_path_or_an_open_stream_and_a_bad_stream_is_named(tmp_path, saved_policy):
    by_path, by_stream = fresh_receiver(), fresh_receiver()
    by_path.load_checkpoint(saved_policy)
    with Path(saved_policy).open("rb") as handle:
        by_stream.load_checkpoint(handle)
    assert by_path.state_sha256() == by_stream.state_sha256()
    for garbage in (b"not a checkpoint", b"broken", b"", b"PK\x03\x04 truncated"):          # b"broken" leaked an IndexError from the unpickler
        with pytest.raises(ValueError, match="not a readable checkpoint"):
            fresh_receiver().load_checkpoint(io.BytesIO(garbage))


# -- what the first real freeze cannot be without: the evaluation spec's digest and the code revision (additive, nullable) --------------------------------

SPEC_DOC = {"requested": {"column": "kd", "threshold_nM": 10.0, "direction": "lower_is_better"}, "downstream": {"endpoint": "expression", "min": 0.5}}


def test_a_committed_evaluation_spec_is_part_of_the_protocol_and_must_be_handed_back_at_report_time(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy, evaluation_spec=SPEC_DOC)
    assert frozen.protocol["evaluation_spec_sha256"] == digest(SPEC_DOC)
    loader = Loader()
    for wrong in (None, {**SPEC_DOC, "requested": {**SPEC_DOC["requested"], "threshold_nM": 50.0}}):          # none, or a cutoff tuned afterwards
        with pytest.raises(ValueError, match="evaluation spec"):
            report_requests(frozen, loader, evaluation_spec=wrong)
    assert loader.columns == []                                                      # refused BEFORE any assay was read
    result = report_requests(frozen, Loader(), evaluation_spec=SPEC_DOC)
    assert read(tmp_path / "audit.json")["evaluation_spec_sha256"] == digest(SPEC_DOC) and verify_audit(tmp_path)["ok"] is True
    assert result["requested_hits"]["A"]["kd_tA"] == 3


def test_no_evaluation_spec_is_visible_as_null_and_cannot_be_supplied_later(tmp_path, saved_policy):
    frozen = freeze(tmp_path, saved_policy)
    assert frozen.protocol["evaluation_spec_sha256"] is None
    with pytest.raises(ValueError, match="evaluation spec"):
        report_requests(frozen, Loader(), evaluation_spec=SPEC_DOC)                  # a spec invented after the freeze is not a commitment
    report_requests(frozen, Loader())
    assert read(tmp_path / "audit.json")["evaluation_spec_sha256"] is None


def test_the_evaluation_spec_is_covered_by_pre_registration(tmp_path, saved_policy):
    registered = build_protocol(make_frame(), REQUESTS, scorer_call_budget=5, slot_budget=5, draws=DRAWS, selector_spec=SELECTOR_SPEC,
                                evaluation_spec=SPEC_DOC)
    freeze(tmp_path, saved_policy, evaluation_spec=SPEC_DOC, expected_protocol_sha256=registered.sha256)
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="pre-registered"):
        freeze(other, saved_policy, evaluation_spec={**SPEC_DOC, "downstream": {"endpoint": "expression", "min": 0.9}},
               expected_protocol_sha256=registered.sha256)


@pytest.mark.parametrize("bad", [{}, [], "text", {"x": float("nan")}, {"x": object()}])
def test_an_evaluation_spec_must_be_a_nonempty_finite_json_mapping(bad, tmp_path, saved_policy):
    with pytest.raises(ValueError, match="evaluation spec"):
        freeze(tmp_path, saved_policy, evaluation_spec=bad)


def test_a_protocol_whose_evaluation_spec_digest_is_not_a_sha256_is_refused_on_load(tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, protocol=lambda p: p.update(evaluation_spec_sha256="not-a-digest"))
    with pytest.raises(ValueError, match="evaluation-spec digest"):
        load_frozen_audit(tmp_path)


def test_the_manifest_records_the_code_revision_and_the_summary_carries_it(tmp_path, saved_policy):
    frozen = reported(tmp_path, saved_policy)
    revision = frozen.manifest["code_revision"]
    assert set(revision) == {"git_commit", "git_dirty"} and read(tmp_path / "audit.json")["code_revision"] == revision


def test_a_missing_git_is_recorded_as_unknown_and_never_stops_a_freeze(tmp_path, saved_policy, monkeypatch):
    monkeypatch.setattr(subprocess, "run", mock.Mock(side_effect=FileNotFoundError("no git")))
    frozen = freeze(tmp_path, saved_policy)
    assert frozen.manifest["code_revision"] == {"git_commit": None, "git_dirty": None}


@pytest.mark.parametrize("bad", [{"git_commit": "xyz", "git_dirty": False}, {"git_commit": None, "git_dirty": 1}, {"git_commit": None},
                                 {"git_commit": "a" * 40, "git_dirty": None, "extra": 1}, None, "main"])
def test_a_manifest_with_a_malformed_code_revision_is_refused_even_when_re_sealed(bad, tmp_path, saved_policy):
    freeze(tmp_path, saved_policy)
    rebuild_chain(tmp_path, manifest=lambda manifest: manifest.update(code_revision=bad))
    with pytest.raises(ValueError, match="code revision"):
        load_frozen_audit(tmp_path)
    assert is_code_revision({"git_commit": "a" * 40, "git_dirty": True}) and is_code_revision({"git_commit": None, "git_dirty": None})


def test_an_evaluation_spec_is_judged_on_what_it_contains_not_on_its_truthiness():
    """Reproduced (the earlier alias-mapping defect again): a truthy empty ``UserDict`` committed the digest of ``{}`` and a falsy populated one was refused."""
    from collections import UserDict

    class Falsy(UserDict):
        def __bool__(self):
            return False

    with pytest.raises(ValueError, match="evaluation spec"):
        base_audit._evaluation_spec_digest(UserDict())
    assert base_audit._evaluation_spec_digest(Falsy(SPEC_DOC)) == base_audit._evaluation_spec_digest(SPEC_DOC) == digest(SPEC_DOC)
