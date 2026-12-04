"""The unconditioned audit: a policy scored with NO request, frozen once, then reported against held-back assay columns.

``base_audit`` answers "does the model's decoded REQUEST change which antibodies it nominates?" and so needs a conditioned
policy and two requests. Most models this project must measure first are unconditioned (a pretrained antibody language model has no
condition tables), so this sibling path asks the two questions an unconditioned model CAN answer. They are told apart by ``mode``:

* ``single_request`` -- ONE target, ONE scoring pass, ONE booking list, reported on that target's assay column (a 1 x 1 matrix).
  A zero-shot ranking and portfolio booking. There is nothing to contrast it with, so ``diagonal_minus_off_diagonal`` is ``null``.
* ``request_blind_null_control`` -- TWO targets, TWO independent scoring passes, two booking lists, reported on both columns (a 2 x 2
  matrix). The model never sees the target, so the two lists must be the same list and every cell of a column must agree. Any
  difference is a harness or loader defect, not biology: the contrast ``(M00 - M10) + (M11 - M01)`` of each hit matrix must be
  exactly zero, and so must each within-column difference (two errors that cancel are not accepted).

Three facts are kept apart everywhere: which assay column a target names, whether the policy SUPPORTS conditions, and what
condition the scorer actually received. The last is always ``None``, in both modes and for both conditioned and unconditioned policies.

What a directory holds, in the order it is written (and the only order a reader trusts)::

    evaluation_protocol.json   the rules, self-digested; written and closed BEFORE the first score; model-independent
    frozen_<i>.json            one booking list per target, in protocol order, with the ordered scores it was selected from
    freeze_manifest.json       LAST: the ordered references and digests of the files above, the model, the checkpoint
    report_<i>_<j>.json        booking list i joined to evaluation column j (written by the report phase)
    audit.json                 LAST of the report phase: the summary, DERIVED from the verified chain

Design points that differ from ``base_audit`` and why:

* The ordered candidate scores of every pass are PERSISTED (``score_rows`` and ``scores_sha256``). ``ScoredSequences.document()`` holds
  only the metadata, so without the rows a second pass that was copied from the first, or a single score that moved without changing
  any rank or booking, would leave nothing a reader could compare.
* The assay loader returns ``(source_column, table, options)``. The column identity comes from the data source, and must equal the
  column asked for; a loader that merely echoed the argument could route one column's table to another and still produce a report
  that is internally consistent.
* Every record is an exact field set (missing, unknown and repeated keys fail) and every comparison is type-sensitive (``True`` is
  not ``1``, ``0.0`` is not ``0``), including indices, counts and flags.
* Readers build every path from an index. No path stored in a document is ever opened.

Known limits, stated so they are not mistaken for guarantees. A chain that is merely self-consistent proves nothing about WHICH
publication it is: pin ``protocol_sha256`` before scoring, ``manifest_sha256`` before opening any assay, ``audit_sha256`` after
reporting, outside the run directory. Offline verification establishes that the recorded evidence of the passes is equal, not that two
real invocations happened (that is established at the scoring boundary). A selector that is replayed on the observed inputs is checked
on those inputs only. A data source that labels its own measurements falsely needs independent source provenance to be caught.
A saved report shows ``(null, null)`` both for an identity its table does not carry and for one it carries with nothing measured, and
carries no list of the identities a table lacks. Offline, an identity is KNOWN to be present in a column's table only when that report's
``joins`` lists it (``merged_rows``/``ambiguous``) or it has a measured outcome; a bare ``(null, null)`` is accepted as absent. Only the
reporting process, which holds the tables, compares every identity (``downstream_conflicts``).

Nothing here knows what a good score is. The synthetic fixtures that exercise it are implementation checks, not evidence about a model.
"""
from __future__ import annotations

import collections.abc as cabc
import copy
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..code_revision import code_revision, is_code_revision
from ..evaluation import portfolio
from ..policies.base import AntibodyPolicy, AntibodySequence, ScoredSequences, ScoreDirection, ScoringMode, digest
from .base_audit import (
    EligibleFrame, Selector, _evaluation_spec_digest, _materialise_draws, _own, _publishing, _read_once, _require_distinct_names,
    _select_one, _selector_spec, _stream_sha256, freeze_file, report_file,
)

AUDIT_SCHEMA = "unconditioned-audit/1"
PROTOCOL_SCHEMA = "unconditioned-audit-protocol/1"
MANIFEST_SCHEMA = "unconditioned-audit-manifest/1"
PROTOCOL_FILE, MANIFEST_FILE, AUDIT_FILE = "evaluation_protocol.json", "freeze_manifest.json", "audit.json"
HIT_KEYS = ("requested_hits", "joint_hits", "distinct_joint_hits")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FROZEN_FILE = re.compile(r"frozen_[0-9]+\.json")
_REPORT_FILE = re.compile(r"report_[0-9]+_[0-9]+\.json")
_OPTIONS = ("raw_values", "units", "off_panel_predictions")
#: The exact field sets of a ``portfolio.report_frozen_bookings`` document called with an ``evaluation_column`` (ours always is), of its
#: slot rows (``raw`` is present on every row: ``None`` for an empty slot or an identity with no raw values), and of its two sub-sections.
_REPORT_KEYS = ("schema", "request", "aggregation", "counts", "denominators", "slots", "units", "evaluation_column", "joins",
                "off_panel_predictions", "inputs")
_SLOT_KEYS = ("slot", "booked", "identity", "status", "repeat", "requested", "downstream", "raw")
_OUTCOME_KEYS = ("booked", "identity", "status", "repeat", "requested", "downstream")        # what a TABLE decides about a slot
_JOINS_KEYS = ("aliases_applied", "merged_rows", "ambiguous")
_OFF_PANEL_KEYS = ("values", "note")
#: The six denominators and the literal off-panel note that ``portfolio.portfolio_report`` writes (``portfolio`` is not edited here, so they are
#: restated; a test pins both against the real writer). A report with another denominator, or a note that no longer says its predictions are
#: never experimental results, is not one that writer produced.
_DENOMINATOR_KEYS = ("slots", "requested_hits", "joint_hits", "distinct_booked", "distinct_joint_range", "slot_upper_bound")
_OFF_PANEL_NOTE = "model predictions for unmeasured candidates; never counted as experimental results"

_PROTOCOL_KEYS = ("schema", "mode", "condition", "targets", "eligible_frame_sha256", "candidate_ids_sha256", "candidates", "aggregation",
                  "aliases_sha256", "evaluation_spec_sha256", "slot_budget", "scorer_call_budget_per_pass", "draws", "selector", "sha256")
_MANIFEST_KEYS = ("schema", "mode", "protocol", "freezes", "policy", "policy_identity_sha256", "condition_vocabulary", "policy_conditioned",
                  "checkpoint_sha256", "scoring_mode", "benchmark_grade", "code_revision", "sha256")
_PROVENANCE_KEYS = ("audit_schema", "mode", "booking_index", "evaluation_column", "request_condition", "evaluation_protocol_sha256",
                    "eligible_frame_sha256", "eligible_candidates", "draws_sha256", "draws_shared", "selector", "slot_budget",
                    "scorer_call_budget", "scorer_calls", "scoring", "score_rows", "scores_sha256", "benchmark_grade", "model",
                    "policy_conditioned", "checkpoint_sha256", "booked_identities")

#: ``assay_loader(expected_column) -> (source_column, table, options)``, called once per column, lazily, in protocol order.
#: ``source_column`` is what the DATA SOURCE says it holds and must equal ``expected_column``; ``table`` maps an identity to
#: ``(requested passes, downstream passes)`` or a list of such pairs; ``options`` holds only ``raw_values``, ``units`` and
#: ``off_panel_predictions`` (``{}`` is valid).
AssayLoader = Callable[[str], "tuple[str, Mapping[str, Any], Mapping[str, Any]]"]


# -- mode and targets ----------------------------------------------------------------------------------------------------------------

class UnconditionedAuditMode(str, Enum):
    SINGLE_REQUEST = "single_request"
    REQUEST_BLIND_NULL_CONTROL = "request_blind_null_control"


_TARGET_COUNT = {UnconditionedAuditMode.SINGLE_REQUEST: 1, UnconditionedAuditMode.REQUEST_BLIND_NULL_CONTROL: 2}


def _mode(value) -> UnconditionedAuditMode:
    """The enum, or exactly one of its two wire strings. Anything else (a bool, a subclass of str, a near spelling) is refused."""
    if isinstance(value, UnconditionedAuditMode):
        return value
    if type(value) is str:
        for mode in UnconditionedAuditMode:
            if value == mode.value:
                return mode
    raise ValueError(f"mode is one of {[mode.value for mode in UnconditionedAuditMode]}, got {value!r}")


@dataclass(frozen=True)
class AuditTarget:
    """A named target and the assay column it is judged on. It carries NO condition: the scorer is never told a target."""

    name: str
    column: str

    def __post_init__(self):
        for label, value in (("name", self.name), ("column", self.column)):
            if not (type(value) is str and _NAME.fullmatch(value)):
                raise ValueError(f"a target {label} is a simple identifier (letters, digits, . _ -; starting with a letter or digit), "
                                 f"got {value!r}")


def _check_targets(targets, mode: UnconditionedAuditMode) -> tuple:
    # Any ordered, re-readable sequence of targets (a list, a tuple, a ``UserList``). A set has no order, a mapping is not a list of
    # targets, a generator is single-use, and a string or bytes would be read one character at a time.
    if isinstance(targets, (str, bytes, bytearray, Mapping)) or not isinstance(targets, cabc.Sequence):
        raise ValueError(f"targets are an ordered sequence of AuditTarget (a list or tuple, say), not {type(targets).__name__}")
    targets = tuple(targets)
    wanted = _TARGET_COUNT[mode]
    if len(targets) != wanted or not all(isinstance(target, AuditTarget) for target in targets):
        raise ValueError(f"{mode.value} takes exactly {wanted} AuditTarget(s), got {len(targets)}")
    # Compared case-insensitively: "X" and "x" are two names to Python and one to a case-insensitive file system or a reader.
    if len({t.name.casefold() for t in targets}) != wanted or len({t.column.casefold() for t in targets}) != wanted:
        raise ValueError("the targets need distinct names and distinct evaluation columns (compared case-insensitively)")
    return targets


def _check_budgets(frame: EligibleFrame, budget, slots) -> None:
    for label, value in (("scorer-call budget", budget), ("slot budget", slots)):
        if type(value) is not int or value < 1:
            raise ValueError(f"the {label} is a positive integer, got {value!r}")
    if budget < len(frame.ids):
        raise ValueError(f"the scorer-call budget {budget} cannot score the {len(frame.ids)} eligible candidates once each per pass; "
                         "nothing was scored")


# -- small exact-comparison helpers --------------------------------------------------------------------------------------------------

def _hex(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _exact(mapping, keys, what) -> None:
    if not isinstance(mapping, Mapping) or set(mapping) != set(keys):
        found = sorted(map(str, mapping)) if isinstance(mapping, Mapping) else type(mapping).__name__
        raise ValueError(f"{what} has fields {found}, expected {sorted(keys)}")


def _same(left, right) -> bool:
    """Equality of JSON values by their canonical text: ``True`` is not ``1``, ``1.0`` is not ``1``, and a missing key is not ``null``."""
    return digest(left) == digest(right)


def _snapshot(value, what):
    """An owned plain-JSON copy: finite, with no repeated key. What a freeze records is this, never a live view."""
    try:
        return portfolio.strict_json_loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{what} must be finite JSON with no repeated key: {error}") from None


def _is_identity(value) -> bool:
    """``VH|VL`` (``VH|`` when heavy-only) with both chains canonical residues: exactly what ``AntibodySequence.identity()`` writes."""
    if not isinstance(value, str):
        return False
    heavy, _, light = value.partition("|")
    try:
        return AntibodySequence(heavy, light or None).identity() == value
    except ValueError:
        return False


def _require_absent(paths: Sequence[Path]) -> None:
    """None of ``paths`` exists, under ANY spelling of its name. ``AUDIT.JSON`` and ``audit.json`` are one file on a case-insensitive
    volume (``exists`` already says so there) and two on a case-sensitive one, where the directory listing is what shows the clash."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists: an audit directory is written once, and a different one is a new directory")
        if path.parent.is_dir():
            clash = sorted(entry.name for entry in path.parent.iterdir() if entry.name.casefold() == path.name.casefold())
            if clash:
                raise FileExistsError(f"{path.parent / clash[0]} already exists under another spelling of {path.name}: an audit directory "
                                      "is written once, and a different one is a new directory")


def _stray_indexed(directory: Path, count: int, *, reports: bool) -> list:
    """Indexed freeze (and, when asked, report) files that do not belong to a ``count``-target audit. Only names that follow the
    indexed pattern are considered: every other file in the directory is somebody else's and is left alone.

    The pattern is matched CASE-INSENSITIVELY: ``REPORT_0_1.JSON`` is the same file as ``report_0_1.json`` on a case-insensitive volume,
    and a reader there cannot tell them apart. A name that differs in case even from one this audit DOES have (``FROZEN_0.JSON``) is
    refused too: only the exact canonical spelling is ours."""
    expected = {freeze_file(i) for i in range(count)}
    patterns = [_FROZEN_FILE]
    if reports:
        expected |= {report_file(i, j) for i in range(count) for j in range(count)}
        patterns.append(_REPORT_FILE)
    return sorted(entry.name for entry in directory.iterdir()
                  if entry.name not in expected and any(pattern.fullmatch(entry.name.casefold()) for pattern in patterns))


def _require_clean_destination(directory: Path, count: int, *, reports: bool) -> None:
    """Refuse a directory that already holds a file this audit would write (any spelling) or an indexed file it does not have.

    Pure inspection: it creates nothing, so it can run before the first model, scorer or file is touched. ``reports=True`` covers the whole
    run (protocol, freezes, manifest, every report cell and ``audit.json``); ``reports=False`` the freeze phase alone."""
    names = [PROTOCOL_FILE, MANIFEST_FILE, *(freeze_file(i) for i in range(count))]
    if reports:
        names += [*(report_file(i, j) for i in range(count) for j in range(count)), AUDIT_FILE]
    _require_absent([directory / name for name in names])
    if directory.is_dir():
        stray = _stray_indexed(directory, count, reports=reports)
        if stray:
            raise ValueError(f"{directory} holds indexed {'files' if reports else 'freeze files'} {stray} that a {count}-target audit does "
                             "not have; it was left untouched")


def _require_exact_name(directory: Path, name: str, what: str) -> Path:
    """``directory / name``, only if the directory LISTING holds a file spelled exactly ``name``.

    ``Path.is_file`` follows the platform's case rules: on Windows ``EVALUATION_PROTOCOL.JSON`` opens as ``evaluation_protocol.json`` and the
    audit verifies there, yet the file is missing under its expected name once the directory is relocated to a case-sensitive volume. Only
    the exact canonical spelling is this audit's own; another spelling of it is refused."""
    path = directory / name
    listing = {entry.name for entry in directory.iterdir()} if directory.is_dir() else set()
    if name in listing and path.is_file():
        return path
    other = sorted(entry for entry in listing if entry.casefold() == name.casefold() and entry != name)
    raise ValueError(f"{what} is missing: {name} was not found"
                     + (f" (the directory holds {other[0]!r}, another spelling of it)" if other else ""))


def _read_self_hashed(path: Path, schema: str, what: str) -> dict:
    if not path.is_file():
        raise ValueError(f"{what} is missing: {path.name} was not found")
    document, _ = _read_once(path, what)
    body = {key: value for key, value in document.items() if key != "sha256"}
    if document.get("schema") != schema or document.get("sha256") != digest(body):
        raise ValueError(f"{what} is not a {schema} document or does not match its own digest; it was edited after it was written")
    return document


# -- the protocol --------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class UnconditionedAuditProtocol:
    """The rules of one audit, fixed before any assay table is read and before the model scores anything.

    Pure data: no I/O, no model, no assay value. It names the assay COLUMNS (the scorer never sees them) and commits to everything
    that decides what a report says. It deliberately does NOT contain the model, so one protocol can be preregistered and then run
    against several policies. It OWNS its data (tuples and a canonical JSON text, never a caller's list or dict), and ``body()`` /
    ``document()`` build a fresh structure each call, so editing what they return, or the caller's original inputs, cannot move the pin."""

    mode: str
    targets: tuple                      # ((name, column), ...) in matrix order
    frame_sha256: str
    candidate_ids_sha256: str
    candidates: int
    aggregation: str | None
    aliases_sha256: str | None
    evaluation_spec_sha256: str | None
    slot_budget: int
    scorer_call_budget_per_pass: int
    draws: tuple
    selector_json: str

    def body(self) -> dict:
        draws = list(self.draws)
        return {"schema": PROTOCOL_SCHEMA, "mode": self.mode, "condition": None,
                "targets": [{"name": name, "column": column} for name, column in self.targets],
                "eligible_frame_sha256": self.frame_sha256, "candidate_ids_sha256": self.candidate_ids_sha256,
                "candidates": self.candidates, "aggregation": self.aggregation, "aliases_sha256": self.aliases_sha256,
                "evaluation_spec_sha256": self.evaluation_spec_sha256, "slot_budget": self.slot_budget,
                "scorer_call_budget_per_pass": self.scorer_call_budget_per_pass,
                "draws": {"shared": True, "values": draws, "sha256": digest(draws)},
                "selector": json.loads(self.selector_json)}

    @property
    def sha256(self) -> str:
        return digest(self.body())

    def document(self) -> dict:
        return {**self.body(), "sha256": self.sha256}


def _check_protocol_document(document: Mapping) -> Mapping:
    """The ONE statement of what a protocol file must be. The writer is held to it before writing; the reader, after reading.

    Targets, draws and the selector are judged by the SAME functions the writer used to build them, so a file the writer could not
    have produced (a boolean slot count, a ``-0.0`` draw, an integer draw, an unnormalised selector) is refused."""
    _exact(document, _PROTOCOL_KEYS, "the evaluation protocol")
    body = {key: value for key, value in document.items() if key != "sha256"}
    if document["schema"] != PROTOCOL_SCHEMA or document["sha256"] != digest(body):
        raise ValueError("the evaluation protocol is not an unconditioned-audit protocol or does not match its own digest")
    mode = _mode(document["mode"])
    if document["condition"] is not None:
        raise ValueError("an unconditioned protocol carries no condition: the field is present and null")
    entries = document["targets"]
    if not isinstance(entries, list):
        raise ValueError("the protocol's targets are a list")
    parsed = []
    for entry in entries:
        _exact(entry, ("name", "column"), "a protocol target")
        parsed.append(AuditTarget(entry["name"], entry["column"]))
    _check_targets(parsed, mode)
    for key in ("eligible_frame_sha256", "candidate_ids_sha256"):
        if not _hex(document[key]):
            raise ValueError(f"the protocol's {key} is not a sha256")
    candidates, slots, budget = document["candidates"], document["slot_budget"], document["scorer_call_budget_per_pass"]
    if not all(type(value) is int and value >= 1 for value in (candidates, slots, budget)) or budget < candidates:
        raise ValueError("the protocol's candidate count and budgets are positive integers, with a budget of at least one call per candidate")
    if document["aggregation"] is not None and document["aggregation"] not in portfolio.AGGREGATIONS:
        raise ValueError(f"the protocol's aggregation is one of {portfolio.AGGREGATIONS} or null")
    for key in ("aliases_sha256", "evaluation_spec_sha256"):
        if document[key] is not None and not _hex(document[key]):
            raise ValueError(f"the protocol's {key} is a sha256 or null")
    draws = document["draws"]
    _exact(draws, ("shared", "values", "sha256"), "the protocol's draws")
    if draws["shared"] is not True or not isinstance(draws["values"], list):
        raise ValueError("the protocol's draws are one shared list (shared is literally true, in every mode)")
    if not _same(list(_materialise_draws(draws["values"], slots)), draws["values"]):
        raise ValueError("the protocol's draws are not in the canonical form the writer produces (floats, -0.0 written as 0.0)")
    if draws["sha256"] != digest(draws["values"]):
        raise ValueError("the protocol's draws do not match their digest")
    selector = document["selector"]
    _exact(selector, ("name", "version", "params"), "the protocol's selector")
    if not _same(_selector_spec(selector), selector):
        raise ValueError("the protocol's selector is not a normalised selector spec")
    return document


def build_unconditioned_protocol(frame: EligibleFrame, targets: Sequence[AuditTarget], *, mode, scorer_call_budget: int,
                                 slot_budget: int, draws: Sequence[float | None], selector_spec: Mapping[str, Any],
                                 aggregation: str | None = None, aliases: Mapping[str, str] | None = None,
                                 evaluation_spec: Mapping[str, Any] | None = None) -> UnconditionedAuditProtocol:
    """Build (and check) the protocol without touching a model, an assay or the disk.

    Record ``protocol.sha256`` somewhere the experiment cannot edit to PRE-REGISTER the rules;
    ``freeze_unconditioned_requests(..., expected_protocol_sha256=...)`` then refuses to run under any other."""
    if not isinstance(frame, EligibleFrame):
        raise ValueError(f"the eligible frame is an EligibleFrame, got {type(frame).__name__}")
    mode = _mode(mode)
    targets = _check_targets(targets, mode)
    _check_budgets(frame, scorer_call_budget, slot_budget)
    row = _materialise_draws(draws, slot_budget)                  # ONE shared sequence, read exactly once; a per-target mapping is refused
    spec = _selector_spec(selector_spec)
    if aggregation is not None and aggregation not in portfolio.AGGREGATIONS:
        raise ValueError(f"aggregation is one of {portfolio.AGGREGATIONS} or None, got {aggregation!r}")
    normalised = portfolio.normalise_aliases(aliases)
    _require_distinct_names(frame.ids, normalised)
    protocol = UnconditionedAuditProtocol(
        mode=mode.value, targets=tuple((target.name, target.column) for target in targets), frame_sha256=frame.digest(),
        candidate_ids_sha256=digest(list(frame.ids)), candidates=len(frame.ids), aggregation=aggregation,
        aliases_sha256=digest(dict(sorted(normalised.items()))) if normalised else None,
        evaluation_spec_sha256=_evaluation_spec_digest(evaluation_spec), slot_budget=slot_budget,
        scorer_call_budget_per_pass=scorer_call_budget, draws=row, selector_json=json.dumps(spec, sort_keys=True, allow_nan=False))
    _check_protocol_document(protocol.document())              # the writer is held to the reader's rules
    return protocol


# -- the policy facts ----------------------------------------------------------------------------------------------------------------

def _policy_facts(identity, vocabulary) -> bool:
    """Whether the policy is conditioned, judged from its recorded identity and vocabulary, which must agree with each other.

    Both values are valid in either mode (the scorer receives ``None`` regardless); what is refused is a record that contradicts
    itself: a flag that is not a real boolean, capabilities that say otherwise, or a vocabulary that is not the one the identity hashed."""
    if not isinstance(identity, Mapping) or not isinstance(vocabulary, Mapping):
        raise ValueError("a policy identity and a condition vocabulary are mappings")
    conditioned = vocabulary.get("conditioned")
    if type(conditioned) is not bool:
        raise ValueError(f"the condition vocabulary's 'conditioned' flag is a real boolean, got {conditioned!r}")
    capabilities = identity.get("capabilities")
    if not isinstance(capabilities, Mapping) or capabilities.get("supports_conditions") is not conditioned:
        raise ValueError("the recorded capabilities of the policy disagree with its condition vocabulary about whether it is conditioned")
    if identity.get("condition_vocabulary_sha256") != digest(vocabulary):
        raise ValueError("the condition vocabulary is not the one the policy identity hashed")
    # The outer ``policy_identity_sha256`` binds whatever text is here, so it cannot vouch that the text is a digest at all.
    if not _hex(identity.get("state_sha256")):
        raise ValueError(f"the policy identity's state_sha256 is a 64-character lowercase hex digest, got {identity.get('state_sha256')!r}")
    return conditioned


def _require_same_model(policy, identity: Mapping, vocabulary: Mapping, when: str) -> None:
    if not _same(_snapshot(policy.identity(), "the policy identity"), identity):
        raise ValueError(f"the policy's identity changed {when} (a weight, buffer or table moved): the scores would not come from one model")
    if not _same(_snapshot(policy.condition_vocabulary(), "the condition vocabulary"), vocabulary):
        raise ValueError(f"the policy's condition vocabulary changed {when}")


# -- scoring and selection -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Pass:
    """Everything one scorer invocation said, snapshotted the moment it returned."""

    rows: list                # [[candidate_id, score], ...] in frame order
    scoring: dict             # {mode, direction, detail, calls}
    mode: ScoringMode


def _score_pass(policy, frame: EligibleFrame, budget: int, identity: Mapping, vocabulary: Mapping, number: int) -> _Pass:
    """ONE independent scorer invocation over the whole frame, in frame order, with ``condition is None`` on every sequence.

    The scorer is given no target name, column, index, draw or assay value. Its result is validated and copied before anything else
    can touch it, and the model is checked against the snapshot taken before any scoring."""
    batch = [frame.sequences[candidate] for candidate in frame.ids]                     # a fresh list per pass; every condition is None
    result = policy.score_sequences(batch)
    if not isinstance(result, ScoredSequences):                                        # a look-alike has not had the invariants checked
        raise ValueError(f"the policy returned {type(result).__name__}, not ScoredSequences, on scoring pass {number}")
    if result.direction is not ScoreDirection.HIGHER_IS_BETTER:
        raise ValueError(f"the selector books the highest scores; the policy scored {result.direction.value}")
    if len(result.values) != len(frame.ids):
        raise ValueError("the policy returned a different number of scores than candidates")
    if result.calls > budget:
        raise ValueError(f"the policy used {result.calls} scorer calls on scoring pass {number}, over the budget of {budget}")
    scored = _Pass(rows=[[candidate, value] for candidate, value in zip(frame.ids, result.values)],
                   scoring=_snapshot(result.document(), "the scoring record"), mode=result.mode)
    _require_same_model(policy, identity, vocabulary, f"during scoring pass {number}")
    return scored


def _pick(selector: Selector, frame: EligibleFrame, scored: _Pass, draws: tuple, slots: int) -> tuple:
    """One selector call on a pass's scores (an immutable, insertion-ordered mapping) and the shared immutable draws. A ``None`` draw
    must leave its slot empty."""
    booked = _select_one(selector, frame, dict(zip(frame.ids, (row[1] for row in scored.rows))), draws, slots)
    for position, (draw, slot) in enumerate(zip(draws, booked)):
        if draw is None and slot is not None:
            raise ValueError(f"slot {position} has no draw, so it must stay empty, but the selector booked {slot!r}")
    return booked


def _identities_of(frame: EligibleFrame, booked: tuple) -> dict:
    return {candidate: frame.sequences[candidate].identity() for candidate in sorted({b for b in booked if b is not None})}


# -- the frozen audit, as read back --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FrozenUnconditionedAudit:
    """A VERIFIED view of an audit directory, built only by :func:`load_frozen_unconditioned_audit` from what is on disk.

    ``protocol_sha256`` and ``manifest_sha256`` are plain immutable values taken at load time. They are not read back out of
    ``protocol`` or ``manifest``, so editing those mappings in memory cannot change what this object pins."""

    directory: Path
    mode: UnconditionedAuditMode
    targets: tuple                     # target names, in protocol order
    columns: tuple                     # assay columns, in protocol order
    protocol: Mapping[str, Any]
    manifest: Mapping[str, Any]
    freezes: tuple                     # one dict per target in order: index, target, column, path, sha256, artifact
    protocol_sha256: str
    manifest_sha256: str


def _scored_ids(loaded: FrozenUnconditionedAudit) -> list:
    """EVERY candidate id the audit scored, in frame order: not just the booked ones. The loader has already checked the score rows of each
    freeze against the protocol's candidate-id digest (and, in the null control, against each other), so these are the whole frame.
    An alias that merges an UNBOOKED candidate into a booked one would credit the booked one with the other's assay row."""
    return [row[0] for row in loaded.freezes[0]["artifact"]["provenance"]["score_rows"]]


def _check_freeze(artifact: Mapping, index: int, protocol: Mapping, manifest: Mapping) -> dict:
    """Everything about one frozen list that the protocol and manifest decide, compared type-sensitively. Returns its booked identities."""
    target = protocol["targets"][index]
    cell = f"the frozen list for target {target['name']!r}"
    provenance = artifact["provenance"]
    _exact(provenance, _PROVENANCE_KEYS, f"{cell}'s provenance")
    expected = {"audit_schema": AUDIT_SCHEMA, "mode": protocol["mode"], "booking_index": index, "evaluation_column": target["column"],
                "request_condition": None, "evaluation_protocol_sha256": protocol["sha256"],
                "eligible_frame_sha256": protocol["eligible_frame_sha256"], "eligible_candidates": protocol["candidates"],
                "draws_sha256": protocol["draws"]["sha256"], "draws_shared": True, "selector": protocol["selector"],
                "slot_budget": protocol["slot_budget"], "scorer_call_budget": protocol["scorer_call_budget_per_pass"],
                "model": manifest["policy"], "policy_conditioned": manifest["policy_conditioned"],
                "checkpoint_sha256": manifest["checkpoint_sha256"]}
    for key, value in expected.items():
        if not _same(provenance[key], value):             # exact: False is not 0, and null is a value, not an absent key
            raise ValueError(f"{cell} disagrees with the protocol or manifest on {key!r}")
    scoring = provenance["scoring"]
    _exact(scoring, ("mode", "direction", "detail", "calls"), f"{cell}'s scoring record")
    if type(scoring["mode"]) is not str:
        raise ValueError(f"{cell} records a scoring mode that is not text")
    try:
        mode = ScoringMode(scoring["mode"])
    except ValueError:
        raise ValueError(f"{cell} records the scoring mode {scoring['mode']!r}, which is not one") from None
    calls = provenance["scorer_calls"]
    if not (type(calls) is int and type(scoring["calls"]) is int):             # True == 1 and 5.0 == 5: equality alone is no guard
        raise ValueError(f"{cell} records scorer calls that are not whole numbers")
    if not (calls == scoring["calls"] == protocol["candidates"] <= protocol["scorer_call_budget_per_pass"]):
        raise ValueError(f"{cell} records {calls!r} scorer calls ({scoring['calls']!r} in its scoring record) for {protocol['candidates']} "
                         f"candidates under a budget of {protocol['scorer_call_budget_per_pass']} (one call per candidate)")
    if (scoring["direction"] != ScoreDirection.HIGHER_IS_BETTER.value or type(scoring["detail"]) is not str
            or provenance["benchmark_grade"] is not mode.is_benchmark):
        raise ValueError(f"{cell} records a score direction or benchmark grade that does not fit its scoring mode")
    if mode.value != manifest["scoring_mode"]:
        raise ValueError(f"{cell} was not scored in the one mode the manifest declares")
    rows = provenance["score_rows"]
    if not isinstance(rows, list) or len(rows) != protocol["candidates"]:
        raise ValueError(f"{cell} persists {len(rows) if isinstance(rows, list) else rows!r} score rows for {protocol['candidates']} candidates")
    for row in rows:
        if not (isinstance(row, list) and len(row) == 2 and type(row[0]) is str and row[0] and type(row[1]) is float and math.isfinite(row[1])):
            raise ValueError(f"{cell} has a score row that is not [candidate id, finite float score]: {row!r}")
    ids = [row[0] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{cell} repeats a candidate id in its score rows")
    if digest(ids) != protocol["candidate_ids_sha256"]:
        raise ValueError(f"{cell} does not score the protocol's candidate ids in their original order")
    if provenance["scores_sha256"] != digest(rows):
        raise ValueError(f"{cell}'s score rows do not match their recorded digest")
    for position, (draw, slot) in enumerate(zip(protocol["draws"]["values"], artifact["bookings"])):
        if draw is None and slot is not None:
            raise ValueError(f"{cell} books {slot!r} in slot {position}, whose protocol draw is null")
    booked = {b for b in artifact["bookings"] if b is not None}
    if not booked <= set(ids):
        raise ValueError(f"{cell} books an id that has no score row")
    identities = provenance["booked_identities"]
    if not isinstance(identities, dict) or set(identities) != booked:
        raise ValueError(f"{cell} records identities for {sorted(identities) if isinstance(identities, dict) else identities!r} "
                         f"but books {sorted(booked)}: they must be exactly the distinct booked ids")
    for booked_id, identity in identities.items():
        if not _is_identity(identity):
            raise ValueError(f"{cell} has no valid VH|VL identity for {booked_id!r}")
    return identities


def load_frozen_unconditioned_audit(directory: str | Path, *, expected_protocol_sha256: str | None = None,
                                    expected_manifest_sha256: str | None = None) -> FrozenUnconditionedAudit:
    """Verify an audit directory from disk alone: manifest -> protocol -> every freeze, every digest, every cross-binding.

    No assay table is involved. Paths are built from indices: nothing a document says is ever opened. ``expected_protocol_sha256``
    is the digest pre-registered outside the run; ``expected_manifest_sha256`` identifies the exact booking lists."""
    directory = Path(directory)
    manifest_path = _require_exact_name(directory, MANIFEST_FILE, f"{directory} is not a complete unconditioned audit: its freeze manifest "
                                        "(written last: a run that stopped part-way leaves none)")
    manifest = _read_self_hashed(manifest_path, MANIFEST_SCHEMA, "the freeze manifest")
    _exact(manifest, _MANIFEST_KEYS, "the freeze manifest")
    if not is_code_revision(manifest["code_revision"]):
        raise ValueError("the manifest's code revision is {git_commit: 40 hex digits or null, git_dirty: true, false or null}")
    if expected_manifest_sha256 is not None and manifest["sha256"] != expected_manifest_sha256:
        raise ValueError(f"the freeze manifest is not the expected one ({manifest['sha256']} != {expected_manifest_sha256})")
    if manifest["checkpoint_sha256"] is not None and not _hex(manifest["checkpoint_sha256"]):
        raise ValueError("the manifest's checkpoint digest is a sha256 or null")
    reference = manifest["protocol"]
    _exact(reference, ("path", "sha256"), "the manifest's protocol reference")
    if reference["path"] != PROTOCOL_FILE:                 # a path is only ever the one name this module wrote: nothing else is opened
        raise ValueError(f"the protocol is {PROTOCOL_FILE}, not {reference['path']!r}")
    protocol = _read_self_hashed(_require_exact_name(directory, PROTOCOL_FILE, "the evaluation protocol"), PROTOCOL_SCHEMA,
                                 "the evaluation protocol")
    if protocol["sha256"] != reference["sha256"]:
        raise ValueError("the evaluation protocol is not the one the freeze manifest was written against")
    _check_protocol_document(protocol)
    if expected_protocol_sha256 is not None and protocol["sha256"] != expected_protocol_sha256:
        raise ValueError(f"the evaluation protocol is not the pre-registered one ({protocol['sha256']} != {expected_protocol_sha256})")
    if not _same(manifest["mode"], protocol["mode"]):
        raise ValueError("the freeze manifest and the protocol disagree about the audit mode")
    policy, vocabulary = manifest["policy"], manifest["condition_vocabulary"]
    if not isinstance(policy, dict) or manifest["policy_identity_sha256"] != digest(policy):
        raise ValueError("the manifest's model identity does not match its digest")
    if _policy_facts(policy, vocabulary) is not manifest["policy_conditioned"]:
        raise ValueError("the manifest's policy_conditioned flag disagrees with the recorded vocabulary and capabilities")
    if type(manifest["scoring_mode"]) is not str:
        raise ValueError("the manifest's scoring mode is text")
    try:
        scoring_mode = ScoringMode(manifest["scoring_mode"])
    except ValueError:
        raise ValueError(f"the manifest records the scoring mode {manifest['scoring_mode']!r}, which is not one") from None
    if manifest["benchmark_grade"] is not scoring_mode.is_benchmark:
        raise ValueError("the manifest's benchmark grade does not fit the scoring mode it declares")
    entries, count = manifest["freezes"], len(protocol["targets"])
    if not isinstance(entries, list) or len(entries) != count:
        raise ValueError("the manifest lists one freeze per protocol target")
    stray = _stray_indexed(directory, count, reports=False)
    if stray:
        raise ValueError(f"{directory} holds indexed freeze files {stray} that this {protocol['mode']} audit does not have")
    freezes, known_identity = [], {}
    for index, (entry, target) in enumerate(zip(entries, protocol["targets"])):
        _exact(entry, ("index", "target", "column", "path", "sha256"), "a manifest freeze entry")
        if (type(entry["index"]) is not int or entry["index"] != index or entry["target"] != target["name"]
                or entry["column"] != target["column"] or entry["path"] != freeze_file(index) or not _hex(entry["sha256"])):
            raise ValueError(f"manifest freeze {index} is not target {target['name']!r} on {target['column']!r} in protocol order")
        artifact = portfolio.load_frozen_bookings(                                          # built from the index, never from the entry
            _require_exact_name(directory, freeze_file(index), f"the frozen list for target {target['name']!r}"))
        if artifact["sha256"] != entry["sha256"] or artifact["request"] != target["name"] or artifact["slots"] != protocol["slot_budget"]:
            raise ValueError(f"the frozen list for target {target['name']!r} is not the one the manifest recorded")
        for booked_id, identity in _check_freeze(artifact, index, protocol, manifest).items():
            if known_identity.setdefault(booked_id, identity) != identity:
                raise ValueError(f"the frozen lists give {booked_id!r} different VH|VL identities")
        freezes.append({"index": index, "target": target["name"], "column": target["column"], "path": freeze_file(index),
                        "sha256": entry["sha256"], "artifact": artifact})
    if len(set(known_identity.values())) != len(known_identity):
        first = next(identity for identity in known_identity.values() if list(known_identity.values()).count(identity) > 1)
        raise ValueError(f"ids {sorted(i for i, identity in known_identity.items() if identity == first)} name the same VH|VL sequence: "
                         "one antibody would be counted as several")
    if len(known_identity) > protocol["candidates"]:
        raise ValueError(f"the frozen lists book {len(known_identity)} distinct ids, more than the protocol's {protocol['candidates']} candidates")
    if count == 2:                                          # request-blind: two independent passes that must have produced one record
        first, second = (freeze["artifact"] for freeze in freezes)
        for key in ("score_rows", "scores_sha256", "scoring", "scorer_calls", "booked_identities"):
            if not _same(first["provenance"][key], second["provenance"][key]):
                raise ValueError(f"the two request-blind passes disagree on {key!r}: the model cannot see the target, so they must be one record")
        if not _same(first["bookings"], second["bookings"]):
            raise ValueError("the two request-blind booking vectors differ although the scores and the draws are the same")
    return FrozenUnconditionedAudit(
        directory=directory, mode=UnconditionedAuditMode(protocol["mode"]), targets=tuple(t["name"] for t in protocol["targets"]),
        columns=tuple(t["column"] for t in protocol["targets"]), protocol=protocol, manifest=manifest, freezes=tuple(freezes),
        protocol_sha256=protocol["sha256"], manifest_sha256=manifest["sha256"])


# -- freezing ------------------------------------------------------------------------------------------------------------------------

def freeze_unconditioned_requests(policy: AntibodyPolicy, frame: EligibleFrame, targets: Sequence[AuditTarget], *, mode,
                                  scorer_call_budget: int, slot_budget: int, draws: Sequence[float | None], selector: Selector,
                                  selector_spec: Mapping[str, Any], directory: str | Path, aggregation: str | None = None,
                                  aliases: Mapping[str, str] | None = None, evaluation_spec: Mapping[str, Any] | None = None,
                                  expected_frame_sha256: str | None = None, expected_protocol_sha256: str | None = None,
                                  checkpoint: str | Path | None = None) -> FrozenUnconditionedAudit:
    """Score with NO condition, select and FREEZE one booking list per target. No assay outcome is touched here.

    Everything that can be refused without a model is refused first (the protocol, its pre-registration, existing files). The
    checkpoint is opened ONCE: the digest recorded and the weights loaded come from that one handle. ``evaluation_protocol.json`` is
    written and closed BEFORE the first score; the freezes follow, and ``freeze_manifest.json`` LAST. The whole chain is then loaded
    back with both new pins inside the same transaction, and if anything fails the files this call created are removed."""
    protocol = build_unconditioned_protocol(frame, targets, mode=mode, scorer_call_budget=scorer_call_budget, slot_budget=slot_budget,
                                            draws=draws, selector_spec=selector_spec, aggregation=aggregation, aliases=aliases,
                                            evaluation_spec=evaluation_spec)
    if expected_frame_sha256 is not None and expected_frame_sha256 != protocol.frame_sha256:
        raise ValueError(f"the eligible frame is not the locked one: its digest differs from the expected {expected_frame_sha256} "
                         f"(found {protocol.frame_sha256})")
    if expected_protocol_sha256 is not None and expected_protocol_sha256 != protocol.sha256:
        raise ValueError(f"the evaluation protocol is not the pre-registered one: its digest differs from the expected "
                         f"{expected_protocol_sha256} (found {protocol.sha256})")
    directory, count = Path(directory), len(protocol.targets)
    _require_clean_destination(directory, count, reports=False)
    checkpoint_sha = None
    if checkpoint is not None:
        with Path(checkpoint).open("rb") as handle:          # ONE open: the digest and the weights come from the same bytes
            checkpoint_sha = _stream_sha256(handle)
            handle.seek(0)
            policy.load_checkpoint(handle)                   # a vocabulary or identity mismatch raises HERE
    identity = _snapshot(policy.identity(), "the policy identity")
    vocabulary = _snapshot(policy.condition_vocabulary(), "the condition vocabulary")
    conditioned = _policy_facts(identity, vocabulary)
    if policy.capabilities.supports_conditions is not conditioned:
        raise ValueError("the live policy's capabilities disagree with its condition vocabulary about whether it is conditioned")

    with _publishing() as publisher:
        publisher.ensure_directory(directory)
        publisher.write(directory / PROTOCOL_FILE, protocol.document())            # written and closed BEFORE the first score
        passes = [_score_pass(policy, frame, scorer_call_budget, identity, vocabulary, number) for number in range(count)]
        for number, later in enumerate(passes[1:], start=1):
            if later.mode is not passes[0].mode:
                raise ValueError("the request-blind passes were scored in different scoring modes "
                                 f"({passes[0].mode.value} and {later.mode.value}); the lists would not be comparable")
            if not (_same(later.rows, passes[0].rows) and _same(later.scoring, passes[0].scoring)):
                raise ValueError(f"scoring pass {number} differs from pass 0 although the model cannot see the target: a score or the "
                                 "scoring record changed between two identical invocations")
        shared = tuple(protocol.draws)
        first = [_pick(selector, frame, scored, shared, slot_budget) for scored in passes]
        for number in reversed(range(count)):                 # replay in the opposite order; no further scorer call is spent
            if _pick(selector, frame, passes[number], shared, slot_budget) != first[number]:
                raise ValueError("the selector is not a pure function of (scores, draws): the same inputs gave a different list on a "
                                 "repeated call")
        identities = [_identities_of(frame, booked) for booked in first]
        if count == 2 and (first[0] != first[1] or identities[0] != identities[1]):
            raise ValueError("the selector booked different lists for identical scores and identical draws: it is not a function of "
                             "(scores, draws), so a list could differ for a reason other than the target")
        body = protocol.body()
        artifacts = []
        for index, (name, column) in enumerate(protocol.targets):
            scored = passes[index]
            artifacts.append(portfolio.build_frozen_bookings(name, first[index], provenance={
                "audit_schema": AUDIT_SCHEMA, "mode": protocol.mode, "booking_index": index, "evaluation_column": column,
                "request_condition": None, "evaluation_protocol_sha256": protocol.sha256, "eligible_frame_sha256": protocol.frame_sha256,
                "eligible_candidates": len(frame.ids), "draws_sha256": body["draws"]["sha256"], "draws_shared": True,
                "selector": body["selector"], "slot_budget": slot_budget, "scorer_call_budget": scorer_call_budget,
                "scorer_calls": scored.scoring["calls"], "scoring": scored.scoring, "score_rows": scored.rows,
                "scores_sha256": digest(scored.rows), "benchmark_grade": scored.mode.is_benchmark, "model": identity,
                "policy_conditioned": conditioned, "checkpoint_sha256": checkpoint_sha, "booked_identities": identities[index]}))
        manifest_body = {
            "schema": MANIFEST_SCHEMA, "mode": protocol.mode, "protocol": {"path": PROTOCOL_FILE, "sha256": protocol.sha256},
            "freezes": [{"index": i, "target": name, "column": column, "path": freeze_file(i), "sha256": artifacts[i]["sha256"]}
                        for i, (name, column) in enumerate(protocol.targets)],
            "policy": identity, "policy_identity_sha256": digest(identity), "condition_vocabulary": vocabulary,
            "policy_conditioned": conditioned, "checkpoint_sha256": checkpoint_sha, "scoring_mode": passes[0].mode.value,
            "benchmark_grade": passes[0].mode.is_benchmark, "code_revision": code_revision()}
        manifest = {**manifest_body, "sha256": digest(manifest_body)}
        for index, artifact in enumerate(artifacts):
            publisher.write(directory / freeze_file(index), artifact)
        publisher.write(directory / MANIFEST_FILE, manifest)                      # LAST: its presence is what makes the freeze complete
        return load_frozen_unconditioned_audit(directory, expected_protocol_sha256=protocol.sha256,
                                               expected_manifest_sha256=manifest["sha256"])


# -- reporting -----------------------------------------------------------------------------------------------------------------------

def _split_loaded(result, column: str) -> tuple:
    """``(source_column, table, options)`` for ONE column. The source column is what the data source says it holds: it must be the
    column that was asked for, or a routing error would produce a report that is internally consistent and about the wrong assay."""
    if not (isinstance(result, tuple) and len(result) == 3):
        raise ValueError("an assay loader returns (source_column, table, options)")
    source, table, options = result
    if type(source) is not str or source != column:
        raise ValueError(f"the assay loader was asked for column {column!r} and its data source says it holds {source!r}")
    if not isinstance(table, Mapping):
        raise ValueError(f"the assay table for {column!r} must be a mapping of identity to outcomes, got {type(table).__name__}")
    if not isinstance(options, Mapping) or not set(options) <= set(_OPTIONS):
        raise ValueError(f"an assay loader's per-column options are a mapping with keys among {list(_OPTIONS)}, "
                         f"got {sorted(map(repr, options)) if isinstance(options, Mapping) else type(options).__name__}")
    return source, table, options


def _check_sections(report: Mapping, cell: str) -> None:
    """The sections of a report beside its slots and counts, each an exact field set of the right types: ``units``, ``off_panel_predictions``
    and ``joins`` (whose ``merged_rows`` and ``ambiguous`` are derivable from the alias map and each other), then every slot's ``raw``
    against the declared units. A section that is MISSING is a failure, not an empty section: a measured value whose units were dropped
    must not verify. (``portfolio`` writes no ``unmatched_booked`` list, so none is required or read.)"""
    units = report["units"]
    if not (isinstance(units, Mapping) and all(type(field) is str and (unit is None or type(unit) is str) for field, unit in units.items())):
        raise ValueError(f"{cell} units must map each field name to a unit (text, or null for a measured class)")
    predictions = report["off_panel_predictions"]
    _exact(predictions, _OFF_PANEL_KEYS, f"{cell}'s off-panel predictions")
    if predictions["note"] != _OFF_PANEL_NOTE:                 # the literal the writer emits: a reworded one could call predictions measurements
        raise ValueError(f"{cell}'s off-panel note is {predictions['note']!r}, not the writer's {_OFF_PANEL_NOTE!r}: predictions are "
                         "never experimental results")
    values = predictions["values"]
    if not (type(predictions["note"]) is str and isinstance(values, Mapping)
            and all(type(key) is str and type(value) in (int, float) and math.isfinite(value) for key, value in values.items())):
        raise ValueError(f"{cell} off-panel predictions must be a note and a mapping of candidate id to a finite number")
    joins = report["joins"]
    _exact(joins, _JOINS_KEYS, f"{cell}'s joins")
    applied, merged, ambiguous = joins["aliases_applied"], joins["merged_rows"], joins["ambiguous"]
    if not (isinstance(applied, Mapping) and isinstance(merged, list) and isinstance(ambiguous, list)):
        raise ValueError(f"{cell} joins are an alias mapping and two lists (merged_rows, ambiguous)")
    merged_keys = {}
    for row in merged:                      # several assay rows that normalise to ONE identity (replicates measured under more than one name)
        _exact(row, ("identity", "assay_keys"), f"{cell}'s merged row")
        identity, keys = row["identity"], row["assay_keys"]
        if not (type(identity) is str and identity and isinstance(keys, list) and len(keys) >= 2 and len(set(keys)) == len(keys)
                and all(type(key) is str and key and applied.get(key, key) == identity for key in keys) and identity not in merged_keys):
            raise ValueError(f"{cell} has a merged row for {identity!r} that is not two or more distinct assay keys that the committed "
                             f"alias map sends to it, listed once: {keys!r}")
        merged_keys[identity] = sorted(keys)
    if merged and report["aggregation"] is None:     # ``_check_cell`` has already tied this to the protocol's rule before it calls here
        raise ValueError(f"{cell} lists merged rows although the protocol commits no aggregation rule: portfolio refuses several "
                         "measurements of one identity without one, so a report that merged rows did not come from its writer")
    for row in ambiguous:                   # disagreeing rows are a subset of the merged ones, with the same keys (so none without a rule)
        _exact(row, ("identity", "assay_keys", "reason"), f"{cell}'s ambiguous join")
        keys = row["assay_keys"]
        if not (type(row["reason"]) is str and isinstance(keys, list) and all(type(key) is str for key in keys)
                and merged_keys.get(row["identity"]) == sorted(keys)):
            raise ValueError(f"{cell} lists an ambiguous join for {row['identity']!r} that is not one of its merged rows")
    raw_of = {}
    for position, row in enumerate(report["slots"]):
        raw = row["raw"]
        if raw is not None and not (isinstance(raw, Mapping) and all(type(field) is str for field in raw)):
            raise ValueError(f"{cell} slot {position} raw values must be an object of field to measured value, or null")
        if row["booked"] is None and raw is not None:
            raise ValueError(f"{cell} slot {position} is empty, so it has no raw values")
        undeclared = sorted(set(raw or ()) - set(units))
        if undeclared:
            raise ValueError(f"{cell} slot {position} carries raw fields {undeclared} with no declared unit")
        if row["identity"] is not None and not _same(raw_of.setdefault(row["identity"], raw), raw):
            raise ValueError(f"{cell} gives {row['identity']!r} different raw values in different slots: they are one candidate's record")


def _check_cell(report, i: int, j: int, loaded: FrozenUnconditionedAudit) -> None:
    """Everything about one saved report that the VERIFIED chain alone decides (no assay table is needed): its exact field set (every
    section the reporter writes, none missing and none extra), the target, column and replicate rule it states, the exact frozen list it
    was built from (digest AND booked vector, empty slots included), the alias map the protocol committed, JSON-integer slot indices and
    boolean repeat flags (``false == 0`` in Python), and its own rows."""
    names, columns, protocol, freeze = loaded.targets, loaded.columns, loaded.protocol, loaded.freezes[i]
    cell = f"report {i},{j} ({names[i]!r} on {columns[j]!r})"
    try:
        _exact(report, _REPORT_KEYS, cell)
        if report["schema"] != portfolio.REPORT_SCHEMA:
            raise ValueError(f"{cell} is not a {portfolio.REPORT_SCHEMA} document")
        for key, value in {"request": names[i], "evaluation_column": columns[j], "aggregation": protocol["aggregation"]}.items():
            if key not in report or not _same(report[key], value):
                raise ValueError(f"{cell} says {key} = {report.get(key, '<missing>')!r}; the protocol says {value!r}")
        inputs = report["inputs"]
        _exact(inputs, ("bookings_sha256", "bookings_slots", "assay_table_sha256"), f"{cell}'s inputs")
        if not (_hex(inputs["assay_table_sha256"]) and type(inputs["bookings_slots"]) is int
                and inputs["bookings_slots"] == protocol["slot_budget"]):
            raise ValueError(f"{cell} records impossible inputs: an assay table digest and a slot count of {protocol['slot_budget']} "
                             "are what the frozen list and the protocol fix")
        if inputs["bookings_sha256"] != freeze["sha256"]:
            raise ValueError(f"{cell} was built from {inputs['bookings_sha256']}, the manifest recorded {freeze['sha256']}: "
                             "the frozen list changed after it was verified")
        rows, booked = report["slots"], freeze["artifact"]["bookings"]
        if not isinstance(rows, list) or len(rows) != len(booked):
            raise ValueError(f"{cell} has a different number of slots than the frozen list")
        for position, (row, wanted) in enumerate(zip(rows, booked)):
            _exact(row, _SLOT_KEYS, f"{cell} slot {position}")                  # ``raw`` too: present on every row, null when there is none
            if (type(row["slot"]) is not int or row["slot"] != position
                    or type(row["repeat"]) is not bool or not _same(row["booked"], wanted)):
                raise ValueError(f"{cell} slot {position} is not the frozen list's slot: an integer index, a boolean repeat flag and the "
                                 "same booked id (empty slots included) are required")
        _check_sections(report, cell)
        applied = report["joins"]["aliases_applied"]
        if (digest(dict(sorted(applied.items()))) if applied else None) != protocol["aliases_sha256"]:
            raise ValueError(f"{cell} applied a different alias map than the protocol committed")
        counts = report["counts"]
        _exact(counts, portfolio.COUNT_KEYS, f"{cell}'s counts")                     # the writer's eleven, no extra (``measured_hits``) and none missing
        if any(type(counts[key]) is not int for key in portfolio.COUNT_KEYS):
            raise ValueError(f"{cell} counts must be JSON integers for every count key")
        denominators = report["denominators"]
        _exact(denominators, _DENOMINATOR_KEYS, f"{cell}'s denominators")
        for key in ("slots", "distinct_booked", "slot_upper_bound"):
            if type(denominators.get(key)) is not int:
                raise ValueError(f"{cell} denominator {key!r} must be a JSON integer")
        distinct_range = denominators.get("distinct_joint_range")
        if not (isinstance(distinct_range, list) and len(distinct_range) == 2 and all(type(v) is int for v in distinct_range)):
            raise ValueError(f"{cell} denominator 'distinct_joint_range' must be two JSON integers")
        if not portfolio.recount_report(report)["matches"]:
            raise ValueError(f"{cell} does not recount from its own rows")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{cell} is malformed ({error!r})") from None


def _cell_view(report: Mapping) -> str:
    """The report with ONLY its row-specific fields removed (``request`` and ``inputs.bookings_sha256``), as canonical text."""
    view = copy.deepcopy(dict(report))
    view.pop("request", None)
    if isinstance(view.get("inputs"), dict):
        view["inputs"].pop("bookings_sha256", None)
    return json.dumps(view, sort_keys=True, allow_nan=False)


def _check_columns(reports: Mapping, count: int, columns: Sequence[str]) -> None:
    """Cells that must agree. Every row of one column was built from ONE assay table. In the null control the two rows booked the same
    vector, so within a column the whole report must be equal once the two row-specific fields are removed: slots, counts, raw
    observations, denominators, units, predictions and the table digest."""
    for j, column in enumerate(columns):
        if len({reports[i, j]["inputs"]["assay_table_sha256"] for i in range(count)}) != 1:
            raise ValueError(f"the reports on column {column!r} were not all built from one assay table")
        if count == 2 and _cell_view(reports[0, j]) != _cell_view(reports[1, j]):
            raise ValueError(f"the two request-blind rows disagree on column {column!r}: apart from the row's own name and booking digest "
                             "their reports must be identical")


def _canonical_joins(report: Mapping) -> dict:
    """``merged_rows`` and ``ambiguous`` in canonical order, as ``portfolio._comparable`` puts them: each row's ``assay_keys`` sorted, then the
    rows sorted by their canonical text. Both lists follow the loader's iteration order, which says nothing about the table, so two honest
    readings of one table may list the same joins in another order; a join that one lists and the other lacks is a real difference."""
    return {name: sorted(({**row, "assay_keys": sorted(row["assay_keys"])} for row in report["joins"][name]),
                         key=lambda row: json.dumps(row, sort_keys=True, allow_nan=False))
            for name in ("merged_rows", "ambiguous")}


def _outcome_view(report: Mapping) -> str:
    """What ONE ASSAY TABLE decides about a booking list, as canonical text: each slot's outcome, the counts and the denominators, and which
    assay rows merged into one identity or were ambiguous (in canonical order). What a column's report adds on top of the table (``raw``
    values, ``units``, off-panel predictions, the request, the column, the booking digest) is not part of it."""
    return json.dumps({"slots": [{key: slot[key] for key in _OUTCOME_KEYS} for slot in report["slots"]],
                       "counts": report["counts"], "denominators": report["denominators"], "joins": _canonical_joins(report)},
                      sort_keys=True, allow_nan=False)


def _check_shared_tables(reports: Mapping) -> None:
    """Reports that claim ONE assay-table digest and book ONE list cannot report different outcomes, whichever columns they are filed under.

    ``_check_columns`` ties the reports of a column to each other; nothing there ties two COLUMNS that name the same table digest. A table
    decides one outcome per identity, so such reports must agree on every slot, count and denominator: two columns that claim the same
    digest but give 2 versus 1 requested hits are not two readings of one table. They must also agree on which assay rows merged and which
    joins were ambiguous (in canonical order: listing the same joins in another order is not a difference). (Distinct tables may differ:
    that is what separates the columns.)"""
    groups = {}
    for (i, j) in sorted(reports):
        report = reports[i, j]
        key = (report["inputs"]["assay_table_sha256"], digest([slot["booked"] for slot in report["slots"]]))
        view = _outcome_view(report)
        first_column, first_view = groups.setdefault(key, (j, view))
        if view != first_view:
            raise ValueError(f"the reports on columns {first_column} and {j} claim one assay table ({key[0][:12]}...) and one booking list "
                             "but report different outcomes, counts, denominators or joins: one table decides one outcome per identity")


def _check_observations(reports: Mapping) -> None:
    """Reports cannot contradict each other about what they observed. Two reports on one column were built from one table, so a candidate
    has one (requested, downstream) pair there; and a KNOWN downstream verdict is one measurement across columns.

    A booked identity is KNOWN to be in a column's table when its pair has a measured part, or when that report's ``joins`` list it (several
    assay rows normalised to it): then even ``(null, null)`` is a recorded downstream verdict of ``null``, and it must agree with a
    measured verdict in the other column exactly as the reporting process's whole-table check requires. A bare ``(null, null)`` that its
    report does not show to be present is the absence of a row (a documented limit, and a valid control): the saved report cannot tell it
    from a row of unknowns, so it is accepted, and only the reporting process, which has the tables, can check those."""
    seen, downstream = {}, {}
    for (i, j), report in reports.items():
        carried = {row["identity"] for section in ("merged_rows", "ambiguous") for row in report["joins"][section]}
        for slot in report["slots"]:
            identity, pair = slot["identity"], (slot["requested"], slot["downstream"])
            if identity is None:                                                              # an empty slot observed nothing
                continue
            if seen.setdefault((j, identity), pair) != pair:
                raise ValueError(f"the reports on column {j} contradict each other about {identity!r}: {seen[j, identity]} and {pair}")
            if (pair != (None, None) or identity in carried) and downstream.setdefault(identity, pair[1]) != pair[1]:
                raise ValueError(f"the reports contradict each other about the shared downstream verdict of {identity!r}")


def _matrices(counts: Mapping, names: Sequence[str], columns: Sequence[str]) -> dict:
    return {key: {names[i]: {columns[j]: counts[i, j][key] for j in range(len(columns))} for i in range(len(names))} for key in HIT_KEYS}


def _null_contrast(matrices: Mapping, names: Sequence[str], columns: Sequence[str]) -> dict:
    """``delta = (M[0,0] - M[1,0]) + (M[1,1] - M[0,1])`` of each hit matrix. Each within-column difference must be zero FIRST: checking only
    the sum would accept two errors that cancel."""
    deltas = {}
    for key in HIT_KEYS:
        cell = lambda i, j: matrices[key][names[i]][columns[j]]          # noqa: E731
        for j in range(2):
            if cell(0, j) != cell(1, j):
                raise ValueError(f"the two request-blind rows differ on {key} in column {columns[j]!r} ({cell(0, j)} and {cell(1, j)}): "
                                 "the model never saw the target, so they must be equal")
        delta = (cell(0, 0) - cell(1, 0)) + (cell(1, 1) - cell(0, 1))
        if delta != 0:
            raise ValueError(f"the request-blind contrast of {key} is {delta}, not zero")
        deltas[key] = delta
    return deltas


def _summary_body(loaded: FrozenUnconditionedAudit, reports: Mapping, file_shas: Mapping) -> dict:
    """The audit summary DERIVED from the verified chain and the reports. The writer publishes it; the verifier derives it again from
    what is on disk and compares it whole, so no claim in ``audit.json`` is one that nothing recomputes."""
    names, columns, protocol, manifest = loaded.targets, loaded.columns, loaded.protocol, loaded.manifest
    count = len(names)
    counts = {cell: {key: portfolio.recount_report(report)["recomputed"][key] for key in portfolio.COUNT_KEYS}
              for cell, report in reports.items()}
    matrices = _matrices(counts, names, columns)
    return {"schema": AUDIT_SCHEMA, "mode": protocol["mode"], "condition": None,
            "protocol_sha256": loaded.protocol_sha256, "manifest_sha256": loaded.manifest_sha256,
            "targets": [{"index": i, "name": names[i], "column": columns[i], "freeze_sha256": loaded.freezes[i]["sha256"]}
                        for i in range(count)],
            "aggregation": protocol["aggregation"], "aliases_sha256": protocol["aliases_sha256"],
            "evaluation_spec_sha256": protocol["evaluation_spec_sha256"], "code_revision": manifest["code_revision"],
            "policy_identity_sha256": manifest["policy_identity_sha256"], "policy_conditioned": manifest["policy_conditioned"],
            "checkpoint_sha256": manifest["checkpoint_sha256"], "scoring_mode": manifest["scoring_mode"],
            "benchmark_grade": manifest["benchmark_grade"], "assay_columns_read": list(columns),
            "assay_tables": {columns[j]: {"sha256": reports[0, j]["inputs"]["assay_table_sha256"]} for j in range(count)},
            "reports": [{"booking_index": i, "evaluation_index": j, "booking_target": names[i], "evaluation_column": columns[j],
                         "path": report_file(i, j), "file_sha256": file_shas[i, j], "freeze_sha256": loaded.freezes[i]["sha256"],
                         "assay_table_sha256": reports[i, j]["inputs"]["assay_table_sha256"], "counts": counts[i, j]}
                        for i in range(count) for j in range(count)],
            "requested_hits": matrices["requested_hits"], "joint_hits": matrices["joint_hits"],
            "distinct_joint_hits": matrices["distinct_joint_hits"],
            "diagonal_minus_off_diagonal": _null_contrast(matrices, names, columns) if count == 2 else None}


def report_unconditioned_requests(audit: "FrozenUnconditionedAudit | str | Path", assay_loader: AssayLoader, *,
                                  aliases: Mapping[str, str] | None = None, evaluation_spec: Mapping[str, Any] | None = None,
                                  expected_protocol_sha256: str | None = None, expected_manifest_sha256: str | None = None) -> dict:
    """Join every frozen list to every evaluation column, reading no assay until the whole audit has checked out.

    ``audit`` is a directory or a :class:`FrozenUnconditionedAudit`; either way the directory is re-read and re-verified from disk, and
    an object supplies BOTH pins (a different explicit pin is refused, not allowed to override it). The replicate rule comes FROM the
    protocol; ``aliases`` and ``evaluation_spec`` must hash to what it committed (``null`` forbids them). Each column is loaded once, in
    protocol order, and its snapshot is owned and checked before the next column is requested. Cells are built and recounted in memory,
    and only then written, with ``audit.json`` last; the whole chain is verified once more with the new files in place and the report
    phase is rolled back if that fails. Returns the verified ``audit.json`` document, ``sha256`` included."""
    if isinstance(audit, FrozenUnconditionedAudit):
        directory = audit.directory
        for label, given, own in (("manifest", expected_manifest_sha256, audit.manifest_sha256),
                                  ("protocol", expected_protocol_sha256, audit.protocol_sha256)):
            if given is not None and given != own:
                raise ValueError(f"the pinned {label} digest {given} is not the one this audit object was verified against ({own}): "
                                 "the object pins its own freeze, and a different pin must not override it")
        expected_manifest_sha256, expected_protocol_sha256 = audit.manifest_sha256, audit.protocol_sha256
    else:
        directory = Path(audit)
    loaded = load_frozen_unconditioned_audit(directory, expected_protocol_sha256=expected_protocol_sha256,
                                             expected_manifest_sha256=expected_manifest_sha256)
    protocol, columns, names, count = loaded.protocol, loaded.columns, loaded.targets, len(loaded.targets)
    cells = [(i, j) for i in range(count) for j in range(count)]
    report_paths = {(i, j): directory / report_file(i, j) for i, j in cells}
    _require_absent([*report_paths.values(), directory / AUDIT_FILE])
    stray = _stray_indexed(directory, count, reports=True)
    if stray:
        raise ValueError(f"{directory} holds indexed files {stray} that this {protocol['mode']} audit does not have")
    normalised = portfolio.normalise_aliases(aliases)
    committed = digest(dict(sorted(normalised.items()))) if normalised else None
    if committed != protocol["aliases_sha256"]:
        raise ValueError("the aliases are an evaluation rule fixed by the protocol: "
                         f"supplied {committed or 'none'}, committed {protocol['aliases_sha256'] or 'none'}")
    supplied_spec = _evaluation_spec_digest(evaluation_spec)
    if supplied_spec != protocol["evaluation_spec_sha256"]:
        raise ValueError("the evaluation spec (what makes a measurement a hit) is fixed by the protocol: "
                         f"supplied {supplied_spec or 'none'}, committed {protocol['evaluation_spec_sha256'] or 'none'}")
    aggregation = protocol["aggregation"]
    alias_map = dict(normalised) or None
    # EVERY scored candidate, not just the booked ones, and before any assay is requested: a re-sealed protocol cannot merge an unbooked
    # eligible candidate into a booked one (``z -> b`` would credit ``b`` with the assay row of ``z``).
    _require_distinct_names(_scored_ids(loaded), alias_map or {})

    tables, extras = [], []
    for column in columns:                                          # once per column, in protocol order
        _, table, options = _split_loaded(assay_loader(column), column)
        table, options = _own(table), _own(options)                  # plain data we own: a loader may reuse and mutate its objects
        portfolio.joined_outcomes(table, aliases=alias_map, aggregation=aggregation)       # a malformed row is refused BEFORE the next column
        tables.append(table)
        extras.append(options)
    if count == 2:
        conflicts = portfolio.downstream_conflicts(tables, aliases=alias_map, aggregation=aggregation)       # EVERY shared identity, booked or not
        if conflicts:
            raise ValueError(f"the shared downstream endpoint differs between the assay tables for {len(conflicts)} identities "
                             f"(first: {conflicts[0]['identity']!r} -> {conflicts[0]['downstream']}); it is measured once, so it must agree")

    reports: dict = {}
    for i, j in cells:
        freeze_path, column = directory / freeze_file(i), columns[j]
        inputs = dict(aliases=alias_map, aggregation=aggregation, evaluation_column=column, raw_values=extras[j].get("raw_values"),
                      units=extras[j].get("units"), off_panel_predictions=extras[j].get("off_panel_predictions"))
        report = portfolio.report_frozen_bookings(freeze_path, tables[j], **inputs)
        _check_cell(report, i, j, loaded)
        if not portfolio.recount_from_inputs(report, freeze_path, tables[j], **inputs)["matches"]:
            raise ValueError(f"the report of {names[i]!r} on {column!r} does not recount from its frozen inputs")
        reports[i, j] = report
    _check_columns(reports, count, columns)
    _summary_body(loaded, reports, dict.fromkeys(cells, "0" * 64))              # the contrast is refused BEFORE any file is written

    with _publishing() as publisher:
        file_shas = {cell: publisher.write(report_paths[cell], reports[cell]) for cell in cells}
        body = _summary_body(loaded, reports, file_shas)
        published = digest(body)
        publisher.write(directory / AUDIT_FILE, {**body, "sha256": published})            # LAST
        # The publication is pinned by its OWN digest (which binds the protocol and the manifest): a different but internally valid set
        # of reports for the same manifest, appearing now, derives another summary and is refused.
        verified = verify_unconditioned_audit(directory, expected_protocol_sha256=loaded.protocol_sha256,
                                              expected_manifest_sha256=loaded.manifest_sha256, expected_audit_sha256=published)
    return verified


def verify_unconditioned_audit(directory: str | Path, *, expected_protocol_sha256: str | None = None,
                               expected_manifest_sha256: str | None = None, expected_audit_sha256: str | None = None) -> dict:
    """Walk the whole chain on disk: audit -> manifest -> protocol -> freezes -> reports, each file read ONCE.

    Needs only the directory. Every cell is checked against the verified freezes and protocol, the cross-cell observable checks are
    repeated, and the whole summary is DERIVED again and compared with the saved document. No assay table is read (the assay-side recount
    needs the loader and is done by ``report_unconditioned_requests`` before it writes). Returns the verified ``audit.json`` document."""
    directory = Path(directory)
    loaded = load_frozen_unconditioned_audit(directory, expected_protocol_sha256=expected_protocol_sha256,
                                             expected_manifest_sha256=expected_manifest_sha256)
    summary = _read_self_hashed(
        _require_exact_name(directory, AUDIT_FILE, f"{directory}'s audit summary (the freezes are complete, but the audit was never reported)"),
        AUDIT_SCHEMA, "the audit summary")
    if expected_audit_sha256 is not None and summary["sha256"] != expected_audit_sha256:
        raise ValueError(f"the audit summary is not the expected one ({summary['sha256']} != {expected_audit_sha256})")
    names, columns, count = loaded.targets, loaded.columns, len(loaded.targets)
    stray = _stray_indexed(directory, count, reports=True)
    if stray:
        raise ValueError(f"{directory} holds indexed files {stray} that this {loaded.protocol['mode']} audit does not have")
    reports, file_shas = {}, {}
    for i in range(count):
        for j in range(count):
            path = _require_exact_name(directory, report_file(i, j), f"report {i},{j} ({names[i]!r} on {columns[j]!r})")
            report, file_shas[i, j] = _read_once(path, f"report {i},{j}")
            if report.get("schema") != portfolio.REPORT_SCHEMA:
                raise ValueError(f"report {i},{j} is not a {portfolio.REPORT_SCHEMA} document")
            _check_cell(report, i, j, loaded)
            reports[i, j] = report
    _check_columns(reports, count, columns)
    _check_shared_tables(reports)
    _check_observations(reports)
    # all cells share the committed map (each was checked against the protocol's alias digest); it must not merge ANY scored candidate
    _require_distinct_names(_scored_ids(loaded), reports[0, 0]["joins"]["aliases_applied"])
    expected = _summary_body(loaded, reports, file_shas)
    _exact(summary, (*expected, "sha256"), "the audit summary")
    if digest(expected) != summary["sha256"]:
        differs = sorted(key for key in expected if not _same(expected[key], summary[key]))
        raise ValueError(f"the audit summary is not what its chain derives: it differs in {differs}")
    return dict(summary)


def run_unconditioned_audit(policy: AntibodyPolicy, frame: EligibleFrame, targets: Sequence[AuditTarget], *, mode,
                            scorer_call_budget: int, slot_budget: int, draws: Sequence[float | None], selector: Selector,
                            selector_spec: Mapping[str, Any], assay_loader: AssayLoader, directory: str | Path,
                            aggregation: str | None = None, aliases: Mapping[str, str] | None = None,
                            evaluation_spec: Mapping[str, Any] | None = None, expected_frame_sha256: str | None = None,
                            expected_protocol_sha256: str | None = None, checkpoint: str | Path | None = None) -> dict:
    """``freeze_unconditioned_requests`` then ``report_unconditioned_requests``, through their public entry points. A reporting failure
    leaves the committed freeze in place for a separate report attempt. Returns the verified ``audit.json`` document.

    The WHOLE destination is checked first, before the checkpoint is opened, the model scores anything or a file is written: a directory
    that already holds a report cell, ``audit.json`` or any indexed file this audit does not have (in any spelling of its name) is
    refused with no scorer call and no protocol or manifest left behind, instead of being found out after the freeze is committed."""
    _require_clean_destination(Path(directory), _TARGET_COUNT[_mode(mode)], reports=True)
    frozen = freeze_unconditioned_requests(
        policy, frame, targets, mode=mode, scorer_call_budget=scorer_call_budget, slot_budget=slot_budget, draws=draws,
        selector=selector, selector_spec=selector_spec, directory=directory, aggregation=aggregation, aliases=aliases,
        evaluation_spec=evaluation_spec, expected_frame_sha256=expected_frame_sha256,
        expected_protocol_sha256=expected_protocol_sha256, checkpoint=checkpoint)
    return report_unconditioned_requests(frozen, assay_loader, aliases=aliases, evaluation_spec=evaluation_spec)
