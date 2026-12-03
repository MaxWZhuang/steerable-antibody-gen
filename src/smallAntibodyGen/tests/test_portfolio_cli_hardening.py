"""CUT-03: the portfolio library and its command line refuse malformed input deliberately, and import without torch.

Kept apart from ``test_two_request_reporting.py`` on purpose: that module imports the Track A runner and the DPLM
policy at module scope, so anything placed in it cannot be collected without the runner. These tests need only the
portfolio library and ``scripts/report_portfolio.py``.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
from collections import UserDict
from pathlib import Path

import pytest

from smallAntibodyGen.evaluation import portfolio

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "report_portfolio.py"
SRC = ROOT / "src"


def cli():
    spec = importlib.util.spec_from_file_location("report_portfolio_cli_cut03", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ASSAYS = {"a": [True, True], "b": [True, False], "c": [True, True]}


@pytest.fixture()
def frozen(tmp_path):
    """A real frozen booking list ``a, b, c`` and the held-back assay table, as files."""
    (tmp_path / "list.json").write_text(json.dumps(["a", "b", "c"]))
    (tmp_path / "assays.json").write_text(json.dumps(ASSAYS))
    assert cli().main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                       "--output", str(tmp_path / "frozen.json")]) == 0
    return tmp_path


def report_with(frozen_dir, *flags, output="report.json"):
    return cli().main(["report", "--bookings", str(frozen_dir / "frozen.json"), "--assays", str(frozen_dir / "assays.json"),
                       *flags, "--output", str(frozen_dir / output)])


# -- 1. --raw: every candidate's recorded values are an object ----------------------------------------------------------

UNITS_FOR_ABC = {"a": None, "b": None, "c": None}      # units for the fields "abc" would be split into: the OLD code accepts the row


@pytest.mark.parametrize("raw_text", ['{"a": 5.0}', '{"a": "abc"}', '{"a": [1, 2]}', '{"a": null}', '{"a": true}'])
def test_a_raw_file_whose_candidate_entry_is_not_an_object_is_refused_not_a_traceback_or_garbage(raw_text, frozen, capsys):
    (frozen / "raw.json").write_text(raw_text)
    (frozen / "units.json").write_text(json.dumps(UNITS_FOR_ABC))
    capsys.readouterr()
    assert report_with(frozen, "--raw", str(frozen / "raw.json"), "--units", str(frozen / "units.json")) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "Traceback" not in err
    assert "'a'" in err and "object" in err                                   # names the candidate and what it must be
    assert not (frozen / "report.json").exists()


def test_a_valid_nested_raw_file_still_reports(frozen):
    (frozen / "raw.json").write_text(json.dumps({"a": {"kd": 5.0}, "b": {"kd": 40.0}}))
    (frozen / "units.json").write_text(json.dumps({"kd": "nM"}))
    assert report_with(frozen, "--raw", str(frozen / "raw.json"), "--units", str(frozen / "units.json")) == 0
    report = json.loads((frozen / "report.json").read_text())
    assert report["slots"][0]["raw"] == {"kd": 5.0}


@pytest.mark.parametrize("name", ["raw_values", "units", "aliases", "off_panel_predictions"])
@pytest.mark.parametrize("bad", [[], "abc"], ids=["falsy_empty_list", "nonempty_str"])
def test_an_optional_mapping_input_that_is_not_a_mapping_is_refused_even_when_it_is_falsy(name, bad):
    """``raw or {}`` used to turn ``[]`` into 'absent'; ``None`` is absent, nothing else is."""
    with pytest.raises(ValueError, match=name):
        portfolio.portfolio_report("A", ["a"], ASSAYS, **{name: bad})
    portfolio.portfolio_report("A", ["a"], ASSAYS, **{name: None})            # control: None is absent


def test_a_candidate_entry_of_raw_values_must_be_a_mapping_and_a_mapping_that_is_not_a_dict_is_materialised():
    for bad in ({"a": 5.0}, {"a": "abc"}, {"a": [1]}, {"a": None}):
        with pytest.raises(ValueError, match="'a'"):
            portfolio.portfolio_report("A", ["a"], ASSAYS, raw_values=bad, units={"x": None, "y": None, "z": None})
    report = portfolio.portfolio_report("A", ["a"], ASSAYS, raw_values={"a": UserDict({"kd": 5.0})}, units={"kd": "nM"})
    assert report["slots"][0]["raw"] == {"kd": 5.0}
    json.dumps(report, allow_nan=False)                                       # serialisable: a UserDict was not left in it


# -- 2. the assay table is a mapping on BOTH routes ---------------------------------------------------------------------

@pytest.mark.parametrize("bad", [[], "abc", 5, [("a", True)]], ids=["empty_list", "str", "int", "pairs"])
def test_an_assay_table_that_is_not_a_mapping_is_refused_directly_and_through_a_deferred_loader(bad, frozen):
    path = frozen / "frozen.json"
    with pytest.raises(ValueError, match="assay table"):
        portfolio.report_frozen_bookings(path, bad)
    with pytest.raises(ValueError, match="assay table"):
        portfolio.report_frozen_bookings(path, load_inputs=lambda: (bad, {}))


def test_an_empty_mapping_is_a_valid_assay_table_on_both_routes(frozen):
    path = frozen / "frozen.json"
    direct = portfolio.report_frozen_bookings(path, {})
    deferred = portfolio.report_frozen_bookings(path, load_inputs=lambda: ({}, {}))
    assert direct["counts"] == deferred["counts"] and direct["counts"]["unresolved"] == 3     # nothing measured


def test_a_deferred_loader_with_unorderable_unknown_option_keys_is_a_value_error_not_a_type_error(frozen):
    """The diagnostic sorts the offending keys; a mix of an int and a str key made ``sorted`` itself raise."""
    with pytest.raises(ValueError, match="unknown report inputs"):
        portfolio.report_frozen_bookings(frozen / "frozen.json", load_inputs=lambda: ({}, {1: "x", "bogus": "y"}))


# -- 3. recount_from_inputs forwards only the report inputs --------------------------------------------------------------

class CountingLoader:
    def __init__(self, table):
        self.table, self.calls = table, 0

    def __call__(self):
        self.calls += 1
        return self.table, {}


@pytest.mark.parametrize("options", [{"output": "out.json"}, {"bogus": 1}, {"output": "out.json", "aggregation": "all_pass"}],
                         ids=["output", "unknown", "output_with_a_valid_option"])
def test_recount_from_inputs_refuses_any_option_that_is_not_a_report_input_before_anything_is_read_or_written(options, frozen):
    saved = portfolio.report_frozen_bookings(frozen / "frozen.json", ASSAYS)
    loader = CountingLoader(ASSAYS)
    options = {k: (str(frozen / v) if k == "output" else v) for k, v in options.items()}
    with pytest.raises(ValueError, match="report input"):
        portfolio.recount_from_inputs(saved, frozen / "frozen.json", load_inputs=loader, **options)
    assert loader.calls == 0 and not (frozen / "out.json").exists()
    # control: a real report input IS still forwarded. Disagreeing replicates cannot be scored without the frozen
    # aggregation rule, so a recount that silently dropped the option would raise instead of matching.
    replicated = {"a": [[True, True], [True, False]], "b": [True, False], "c": [True, True]}
    rule = portfolio.report_frozen_bookings(frozen / "frozen.json", replicated, aggregation="all_pass")
    assert portfolio.recount_from_inputs(rule, frozen / "frozen.json", replicated, aggregation="all_pass")["matches"]
    with pytest.raises(ValueError, match="aggregation"):
        portfolio.recount_from_inputs(rule, frozen / "frozen.json", replicated)


# -- 4. the recount compares presence and exact types, not only values --------------------------------------------------

@pytest.fixture()
def saved_report(tmp_path):
    (tmp_path / "list.json").write_text(json.dumps(["a", "b"]))
    assert cli().main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                       "--output", str(tmp_path / "frozen.json")]) == 0
    report = portfolio.report_frozen_bookings(tmp_path / "frozen.json", ASSAYS)
    assert report["counts"]["joint_hits"] == 1 and report["aggregation"] is None
    return tmp_path / "frozen.json", report


def _recount(saved_report, tamper):
    path, report = saved_report
    stored = json.loads(json.dumps(report))
    tamper(stored)
    return portfolio.recount_from_inputs(stored, path, ASSAYS)


def test_an_unedited_report_recounts_clean(saved_report):
    assert _recount(saved_report, lambda r: None) == {"matches": True, "differs": []}


@pytest.mark.parametrize("name,tamper,section", [
    ("deleted_null_field", lambda r: r.pop("aggregation"), "aggregation"),
    ("added_null_field", lambda r: r.update(extra=None), "extra"),
    ("false_as_zero", lambda r: r["slots"][0].update(repeat=0), "slots"),
    ("one_as_true", lambda r: r["counts"].update(joint_hits=True), "counts"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_a_report_edited_only_in_presence_or_type_is_a_mismatch_in_exactly_that_section(name, tamper, section, saved_report):
    assert _recount(saved_report, tamper) == {"matches": False, "differs": [section]}, name


JOIN_ALIASES = {"a2": "a", "b2": "b"}
JOIN_FORWARD = {"a": [True, True], "a2": [True, False], "b": [True, True], "b2": [True, True]}
JOIN_REVERSE = dict(reversed(list(JOIN_FORWARD.items())))


@pytest.fixture()
def joined(tmp_path):
    (tmp_path / "list.json").write_text(json.dumps(["a", "b"]))
    assert cli().main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                       "--output", str(tmp_path / "frozen.json")]) == 0
    options = {"aliases": JOIN_ALIASES, "aggregation": "all_pass"}
    saved = portfolio.report_frozen_bookings(tmp_path / "frozen.json", JOIN_FORWARD, **options)
    assert len(saved["joins"]["merged_rows"]) == 2 and len(saved["joins"]["ambiguous"]) == 1   # two groups, one disagreeing
    return tmp_path / "frozen.json", saved, options


def test_the_same_inputs_in_another_insertion_order_recount_clean(joined):
    """Merged rows list their assay keys in input order; the order is not a difference between two reports."""
    frozen_path, saved, options = joined
    assert portfolio.recount_from_inputs(saved, frozen_path, JOIN_REVERSE, **options) == {"matches": True, "differs": []}


@pytest.mark.parametrize("name,tamper", [
    ("renamed_group", lambda joins: joins["merged_rows"][0].update(identity="zzz")),
    ("dropped_group", lambda joins: joins["merged_rows"].pop()),
    ("changed_membership", lambda joins: joins["merged_rows"][1]["assay_keys"].append("extra")),
    ("dropped_ambiguity", lambda joins: joins["ambiguous"].clear()),
])
def test_a_saved_join_diagnostic_that_was_edited_is_a_difference_in_joins_and_nothing_else(name, tamper, joined):
    """Only the SAVED diagnostic changes (the input digest and the counts do not), so a recount that ignored ``joins``
    entirely, or sorted it into agreement, would pass."""
    frozen_path, saved, options = joined
    edited = json.loads(json.dumps(saved))
    tamper(edited["joins"])
    assert portfolio.recount_from_inputs(edited, frozen_path, JOIN_FORWARD, **options) == {"matches": False, "differs": ["joins"]}, name


def test_a_malformed_join_diagnostic_is_a_difference_not_a_type_error_even_on_the_command_line(joined, tmp_path, capsys):
    frozen_path, saved, options = joined
    edited = json.loads(json.dumps(saved))
    edited["joins"]["merged_rows"][0]["assay_keys"] = ["a", None]                    # unsortable: a string and a null
    assert portfolio.recount_from_inputs(edited, frozen_path, JOIN_FORWARD, **options) == {"matches": False, "differs": ["joins"]}
    (tmp_path / "edited.json").write_text(json.dumps(edited))
    (tmp_path / "assays.json").write_text(json.dumps(JOIN_FORWARD))
    (tmp_path / "aliases.json").write_text(json.dumps(JOIN_ALIASES))
    capsys.readouterr()
    # the REAL route: table-only recount never reaches the comparison, so the inputs must be supplied
    assert cli().main(["recount", "--report", str(tmp_path / "edited.json"), "--bookings", str(frozen_path),
                       "--assays", str(tmp_path / "assays.json"), "--aliases", str(tmp_path / "aliases.json"),
                       "--aggregation", "all_pass"]) == 2
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and '"joins"' in captured.out


def test_the_writer_snapshots_the_alias_mapping_once_so_a_report_always_passes_its_own_table_recount(tmp_path):
    """A mapping whose ``__bool__`` is False is still a mapping: scoring used its aliases, so the report must say so."""
    from collections import UserDict

    class FalsyAliases(UserDict):
        def __bool__(self):
            return False

    (tmp_path / "list.json").write_text(json.dumps(["a", "a2"]))
    assert cli().main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                       "--output", str(tmp_path / "frozen.json")]) == 0
    report = portfolio.report_frozen_bookings(tmp_path / "frozen.json", {"a": [True, True], "a2": [True, True]},
                                              aliases=FalsyAliases({"a2": "a"}), aggregation="all_pass")
    assert report["slots"][1]["repeat"] is True                                       # the alias WAS applied to the scoring
    assert report["joins"]["aliases_applied"] == {"a2": "a"}                          # ... and the report says so
    assert portfolio.recount_report(report)["matches"]


def test_a_mapping_whose_keys_collide_once_written_as_json_is_refused_by_the_writer_and_the_recount(tmp_path):
    """``{1: 17, "1": 2}`` is two keys in Python and one JSON key: the round trip must not silently drop a value."""
    (tmp_path / "list.json").write_text(json.dumps(["a"]))
    assert cli().main(["freeze", "--request", "A", "--bookings", str(tmp_path / "list.json"),
                       "--output", str(tmp_path / "frozen.json")]) == 0
    table, honest = {"a": [True, True]}, {"a": {"1": 2}}
    with pytest.raises(ValueError, match="repeats the key"):
        portfolio.report_frozen_bookings(tmp_path / "frozen.json", table, raw_values={"a": {1: 17, "1": 2}},
                                         units={1: "nM", "1": "nM"})                    # a unit for BOTH keys: it is the JSON that collides
    saved = portfolio.report_frozen_bookings(tmp_path / "frozen.json", table, raw_values=honest, units={"1": "nM"})
    colliding = dict(saved)
    colliding["slots"] = [{**saved["slots"][0], "raw": {1: 17, "1": 2}}]
    with pytest.raises(ValueError, match="repeats the key"):
        portfolio.recount_from_inputs(colliding, tmp_path / "frozen.json", table, raw_values=honest, units={"1": "nM"})
    assert portfolio.recount_from_inputs(saved, tmp_path / "frozen.json", table, raw_values=honest, units={"1": "nM"})["matches"]


@pytest.mark.parametrize("aliases", [{"a": []}, {"a": 5}, {"": "a"}, {"a": "b", "b": "c"}, ["a"]],
                         ids=["list_value", "int_value", "empty_key", "chain", "not_a_mapping"])
def test_a_saved_report_with_a_malformed_alias_map_is_malformed_not_a_type_error(aliases, saved_report, tmp_path, capsys):
    _, report = saved_report
    broken = json.loads(json.dumps(report))
    broken["joins"]["aliases_applied"] = aliases
    with pytest.raises(ValueError, match="malformed portfolio report|Alias"):
        portfolio.recount_report(broken)
    (tmp_path / "broken.json").write_text(json.dumps(broken))
    capsys.readouterr()
    assert cli().main(["recount", "--report", str(tmp_path / "broken.json")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "Traceback" not in err
    assert portfolio.recount_report(report)["matches"]                                   # control: the unedited report


# -- 5. torch-free import -----------------------------------------------------------------------------------------------

def _child(body, *argv):
    code = textwrap.dedent(f"""
        import json, runpy, sys
        sys.modules["torch"] = None               # any ``import torch`` now raises ImportError
        sys.path.insert(0, {str(SRC)!r})
        {textwrap.indent(textwrap.dedent(body), "        ").strip()}
    """)
    return subprocess.run([sys.executable, "-I", "-c", code, *argv], capture_output=True, text=True, cwd=ROOT)


def test_the_portfolio_command_line_runs_in_an_interpreter_where_torch_cannot_be_imported(tmp_path):
    (tmp_path / "list.json").write_text(json.dumps(["a", "b"]))
    (tmp_path / "assays.json").write_text(json.dumps(ASSAYS))
    result = _child(f"""
        from smallAntibodyGen.evaluation import portfolio            # the CLI's own import spelling
        main = runpy.run_path({str(SCRIPT)!r}, run_name="cli")["main"]
        tmp = {str(tmp_path)!r}
        assert main(["freeze", "--request", "A", "--bookings", tmp + "/list.json", "--output", tmp + "/frozen.json"]) == 0
        assert main(["report", "--bookings", tmp + "/frozen.json", "--assays", tmp + "/assays.json", "--output", tmp + "/r.json"]) == 0
        assert main(["recount", "--report", tmp + "/r.json", "--bookings", tmp + "/frozen.json", "--assays", tmp + "/assays.json"]) == 0
        assert "torch" not in sys.modules or sys.modules["torch"] is None
        print("TORCH-FREE-OK")
    """)
    assert result.returncode == 0 and "TORCH-FREE-OK" in result.stdout, result.stderr[-1500:]


def test_without_torch_an_unknown_name_is_an_attribute_error_and_a_frozen_export_is_an_import_error():
    result = _child("""
        import smallAntibodyGen.evaluation as e
        try:
            e.no_such_name
        except AttributeError:
            print("unknown->AttributeError")
        try:
            e.FrozenCase
        except ImportError:
            print("export->ImportError")
        print("dir-has-exports", "FrozenCase" in dir(e))
    """)
    assert result.returncode == 0, result.stderr[-1500:]
    assert "unknown->AttributeError" in result.stdout and "export->ImportError" in result.stdout
    assert "dir-has-exports True" in result.stdout                                       # __dir__ lists them without importing


def test_the_package_level_exports_still_resolve_to_the_frozen_inputs_objects_with_torch_present():
    import smallAntibodyGen.evaluation as evaluation
    from smallAntibodyGen.evaluation import frozen_inputs
    assert evaluation.FrozenCase is frozen_inputs.FrozenCase                             # the very object: pickling identity
    assert evaluation.frozen_inputs is frozen_inputs                                     # submodule access keeps working
    for name in evaluation.__all__:
        assert getattr(evaluation, name) is getattr(frozen_inputs, name), name
    namespace: dict = {}
    exec("from smallAntibodyGen.evaluation import *", namespace)
    assert set(evaluation.__all__) <= set(namespace)
    with pytest.raises(AttributeError):
        evaluation.no_such_name
    assert set(evaluation.__all__) <= set(dir(evaluation))


def test_a_plain_package_import_still_exposes_the_frozen_inputs_submodule_by_attribute():
    """``import smallAntibodyGen.evaluation as e; e.frozen_inputs`` worked when the package imported it eagerly. A fresh
    interpreter, because in this process an earlier ``from ... import frozen_inputs`` would have set the attribute."""
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(SRC)!r})
        import smallAntibodyGen.evaluation as e
        assert "smallAntibodyGen.evaluation.frozen_inputs" not in sys.modules      # lazy: nothing imported yet
        assert e.frozen_inputs.FrozenCase is e.FrozenCase                          # resolves on first use
        print("SUBMODULE-OK")
    """)
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0 and "SUBMODULE-OK" in result.stdout, result.stderr[-1500:]


# -- Step B primitives: ONE join, shared by scoring and by the cross-column downstream check ----------------------------------

def test_joined_outcomes_applies_the_alias_map_and_the_frozen_replicate_rule_exactly_as_scoring_does():
    table = {"x": [True, True], "x2": [True, False], "y": [[True, True], [False, True]]}
    joined = portfolio.joined_outcomes(table, aliases={"x2": "x"}, aggregation="all_pass")
    assert joined == {"x": (True, False), "y": (False, True)}                          # x2 merged into x; all_pass: one False wins
    assert portfolio.joined_outcomes(table, aliases={"x2": "x"}, aggregation="any_pass") == {"x": (True, True), "y": (True, True)}
    with pytest.raises(ValueError, match="aggregation rule"):
        portfolio.joined_outcomes(table, aliases={"x2": "x"})                          # replicates with no frozen rule: refused, not guessed
    report = portfolio.portfolio_report("A", ["x", "y"], table, aliases={"x2": "x"}, aggregation="all_pass")
    assert [(row["requested"], row["downstream"]) for row in report["slots"]] == [joined["x"], joined["y"]]   # scoring used the same join


def _conflicts(*tables, **options):
    return portfolio.downstream_conflicts(list(tables), **options)


def test_two_tables_that_agree_on_every_shared_identity_have_no_downstream_conflict():
    first = {"a": [True, True], "b": [False, False]}
    second = {"a": [False, True], "b": [True, False], "c": [True, None]}                # requested outcomes differ: that is the point
    assert _conflicts(first, second) == []


@pytest.mark.parametrize("name,first,second", [
    ("known_vs_known", {"a": [True, True]}, {"a": [True, False]}),
    ("known_vs_none", {"a": [True, True]}, {"a": [True, None]}),
    ("none_vs_known", {"a": [True, None]}, {"a": [True, False]}),
], ids=lambda v: v if isinstance(v, str) else "")
def test_a_shared_endpoint_that_differs_between_two_tables_is_a_conflict_even_on_an_unbooked_identity(name, first, second):
    (conflict,) = _conflicts({**first, "unbooked": [True, True]}, {**second, "unbooked": [True, True]})
    assert conflict["identity"] == "a" and len(set(conflict["downstream"].values())) == 2, name


def test_none_agreeing_with_none_and_a_row_missing_from_one_table_are_not_conflicts():
    assert _conflicts({"a": [True, None]}, {"a": [False, None]}) == []                 # both unmeasured downstream: they agree
    assert _conflicts({"a": [True, True], "only_here": [True, False]}, {"a": [False, True]}) == []   # an absent row compares to nothing


def test_the_comparison_is_made_on_canonical_identities_after_aliases_and_replicate_aggregation():
    first = {"x": [[True, True], [True, False]]}                                       # replicates: all_pass -> downstream False
    second = {"x_alias": [True, False]}
    assert _conflicts(first, second, aliases={"x_alias": "x"}, aggregation="all_pass") == []
    (conflict,) = _conflicts(first, second, aliases={"x_alias": "x"}, aggregation="any_pass")   # any_pass -> True vs False
    assert conflict["identity"] == "x"
    with pytest.raises(ValueError, match="aggregation rule"):
        _conflicts(first, second, aliases={"x_alias": "x"})                            # a replicate with no frozen rule is refused


def test_a_table_that_is_not_a_mapping_is_refused_by_the_shared_join():
    with pytest.raises(ValueError, match="assay table"):
        portfolio.joined_outcomes([("a", True)])
    with pytest.raises(ValueError, match="assay table"):
        _conflicts({"a": [True, True]}, [])


# -- typed evaluation_column: recorded only when given, and a recount must be handed the TRUSTED value -------------------------

def test_evaluation_column_is_recorded_only_when_given_so_context_free_reports_are_unchanged(frozen):
    path = frozen / "frozen.json"
    plain = portfolio.report_frozen_bookings(path, ASSAYS)
    assert "evaluation_column" not in plain                                              # the shape of every existing report
    tagged = portfolio.report_frozen_bookings(path, ASSAYS, evaluation_column="kd_tA")
    assert tagged["evaluation_column"] == "kd_tA" and {k: v for k, v in tagged.items() if k != "evaluation_column"} == plain
    for bad in ("", "  ", 5, ["kd_tA"], True):
        with pytest.raises(ValueError, match="evaluation_column"):
            portfolio.report_frozen_bookings(path, ASSAYS, evaluation_column=bad)


def test_a_recount_takes_the_evaluation_column_from_its_caller_so_an_edited_label_cannot_verify_itself(frozen):
    path = frozen / "frozen.json"
    saved = portfolio.report_frozen_bookings(path, ASSAYS, evaluation_column="kd_tA")
    assert portfolio.recount_from_inputs(saved, path, ASSAYS, evaluation_column="kd_tA") == {"matches": True, "differs": []}
    assert portfolio.recount_from_inputs(saved, path, ASSAYS, evaluation_column="kd_tB") == {"matches": False, "differs": ["evaluation_column"]}
    assert portfolio.recount_from_inputs(saved, path, ASSAYS)["differs"] == ["evaluation_column"]       # a context-free recount sees the extra key
    forged = {**saved, "evaluation_column": "kd_tB"}                                     # the label is edited to the column it will be 'checked' against
    assert portfolio.recount_from_inputs(forged, path, ASSAYS, evaluation_column="kd_tA")["differs"] == ["evaluation_column"]


def test_the_command_line_carries_the_trusted_evaluation_column_for_report_and_recount(frozen, capsys):
    common = ["--bookings", str(frozen / "frozen.json"), "--assays", str(frozen / "assays.json")]
    assert cli().main(["report", *common, "--evaluation-column", "kd_tA", "--output", str(frozen / "r.json")]) == 0
    assert json.loads((frozen / "r.json").read_text())["evaluation_column"] == "kd_tA"
    capsys.readouterr()
    assert cli().main(["recount", "--report", str(frozen / "r.json"), *common, "--evaluation-column", "kd_tA"]) == 0
    assert cli().main(["recount", "--report", str(frozen / "r.json"), *common, "--evaluation-column", "kd_tB"]) == 2
    assert cli().main(["recount", "--report", str(frozen / "r.json"), *common]) == 2        # context-free: the extra key is a difference
    capsys.readouterr()
    assert cli().main(["recount", "--report", str(frozen / "r.json"), "--evaluation-column", "kd_tA"]) == 2   # table-only refuses it
    assert "only apply when re-deriving" in capsys.readouterr().err


def test_a_frozen_artifact_is_built_in_memory_without_writing_and_its_provenance_round_trip_is_strict(tmp_path):
    artifact = portfolio.build_frozen_bookings("A", ["a", None, "b"], provenance={"model": "m"})
    assert list(tmp_path.iterdir()) == [] and artifact["slots"] == 3 and artifact["bookings"] == ["a", None, "b"]
    path = tmp_path / "frozen.json"
    assert portfolio.freeze_bookings(path, "A", ["a", None, "b"], provenance={"model": "m"}) == artifact     # the writer writes THAT artifact
    assert portfolio.load_frozen_bookings(path) == artifact
    with pytest.raises(ValueError, match="repeats the key"):                                            # {1: .., "1": ..} are one JSON key
        portfolio.build_frozen_bookings("A", ["a"], provenance={1: "x", "1": "y"})
    for bad in ("", None, 5):
        with pytest.raises(ValueError, match="names its request"):
            portfolio.build_frozen_bookings(bad, ["a"])
