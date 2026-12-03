"""The first public evaluation path: a policy, two named requests, frozen booking lists, a two-by-two report.

One function does what an experiment does, in the only order it may be done in::

    reload -> score every eligible candidate under each request -> select -> FREEZE each list
           -> (only then) read the held-back assay tables -> report every list against every column

* The eligible frame is locked by digest and is the same for both requests; so is the scorer-call budget. Scoring and
  selection are the same code for each request, with ONE shared draw sequence: a list can then differ between the requests
  only through the model's decoded condition.
* The selector receives immutable scores and the draws and nothing else: not the request name, not an assay value.
* The RULES of the evaluation (which request is judged on which assay column, how replicates combine, how assay names alias
  to candidates, the budgets, the draws, the selector) are written down BEFORE any assay table is read, as an
  :class:`AuditProtocol`. Its digest is bound into every booking freeze, so none of them can be changed afterwards without
  the audit refusing to report. A protocol can also be PRE-REGISTERED (``build_protocol``, record its digest elsewhere,
  pass it back as ``expected_protocol_sha256``), exactly as the eligible frame can.

What a directory holds, in the order it is written (and the only order a reader trusts)::

    evaluation_protocol.json   the rules, self-digested; written BEFORE the first score
    frozen_<i>.json            one booking list per request, in protocol order; provenance binds the protocol digest
    freeze_manifest.json       LAST: the ordered references and digests of the files above, the model, the checkpoint

``report_requests`` starts from that directory alone (``load_frozen_audit``), so it can run in a separate process from
``freeze_requests``. It validates the whole chain BEFORE the first ``assay_loader`` call, checks that the shared downstream
endpoint is the same in both tables, builds every report in memory, and only then writes ``report_<i>_<j>.json`` and
``audit.json`` (last), which is DERIVED from the verified chain. ``verify_audit`` derives it again from what is on disk and
compares it whole; the report phase runs that same verification once more with the new files in place and rolls back if it
fails. Every path stored is a plain file name relative to the directory; a file this module wrote is never trusted for a path.

Known limit: two different pairs of booking lists can satisfy one protocol, so a chain that is merely self-consistent proves
nothing about WHICH lists were frozen. Pin ``expected_manifest_sha256`` (a ``FrozenAudit`` carries it) and record it outside
the run directory right after freezing, before any assay is read.

Nothing here knows what a good score is. The synthetic fixture that exercises it is an implementation check; it is not
evidence about any model or panel.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import numbers
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..code_revision import code_revision, is_code_revision
from ..evaluation import portfolio
from ..experiments.her2_routes_conditions import Condition
from ..policies.base import AntibodyPolicy, AntibodySequence, ScoredSequences, ScoreDirection, ScoringMode, digest

AUDIT_SCHEMA = "base-audit/1"
PROTOCOL_SCHEMA = "base-audit-protocol/1"
MANIFEST_SCHEMA = "base-audit-manifest/1"
PROTOCOL_FILE, MANIFEST_FILE, AUDIT_FILE = "evaluation_protocol.json", "freeze_manifest.json", "audit.json"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REQUESTS = 2          # the schemas are N-request; the code requires exactly two until a wider audit is designed


def freeze_file(index: int) -> str:
    return f"frozen_{index}.json"


def report_file(booking_index: int, column_index: int) -> str:
    return f"report_{booking_index}_{column_index}.json"


#: ``selector(scores, draws) -> booked`` -- scores by candidate id, one draw per slot (``None`` leaves the
#: slot explicitly empty), the booked identity (or ``None``) for each slot, in slot order.
Selector = Callable[[Mapping[str, float], Sequence[float | None]], Sequence[str | None]]
#: ``assay_loader(column) -> table`` or ``(table, {"raw_values", "units", "off_panel_predictions"})``, called once per column,
#: lazily. A table maps an identity to ``(requested passes, downstream passes)`` or a list of such pairs.
AssayLoader = Callable[[str], Any]


@dataclass(frozen=True)
class EligibleFrame:
    """The locked list of candidates both requests may book, with the sequence each id names.

    The frame OWNS its data: ``sequences`` is a read-only copy, so neither the caller's dict nor the frame can be edited
    underneath a digest that has already been recorded. One physical antibody (``VH|VL``) is one candidate: the same sequence
    under two ids would be scored, booked and counted as two different antibodies, so it is refused here, not alias-collapsed."""

    ids: tuple
    sequences: Mapping[str, AntibodySequence]

    def __post_init__(self):
        ids = self.ids
        if isinstance(ids, (str, bytes)) or not isinstance(ids, (list, tuple)):
            raise ValueError(f"the eligible frame's ids are a list or tuple of candidate ids, not {type(ids).__name__}")
        ids = tuple(ids)
        if not ids or not all(type(i) is str and i for i in ids):
            raise ValueError("the eligible frame needs a nonempty list of nonempty string ids")
        if len(set(ids)) != len(ids):
            raise ValueError("the eligible frame repeats an id")
        if not isinstance(self.sequences, Mapping) or set(self.sequences) != set(ids):
            raise ValueError("every eligible id needs exactly one sequence, and no sequence may be outside the frame")
        sequences = {i: self.sequences[i] for i in ids}
        for i, seq in sequences.items():
            if not isinstance(seq, AntibodySequence):          # BEFORE anything reads ``.condition`` off it
                raise ValueError(f"candidate {i!r} is not an AntibodySequence (got {type(seq).__name__})")
            if seq.condition is not None:
                raise ValueError("a frame candidate carries no request: the request is attached when it is scored")
        first_seen: dict[str, str] = {}
        for i, seq in sequences.items():
            if seq.identity() in first_seen:
                raise ValueError(f"candidates {first_seen[seq.identity()]!r} and {i!r} are the same VH|VL sequence: a candidate pool "
                                 "must not score or book one antibody under two ids (this is a duplicate, not an alias)")
            first_seen[seq.identity()] = i
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "sequences", MappingProxyType(sequences))

    @classmethod
    def lock(cls, sequences: Mapping[str, AntibodySequence]) -> "EligibleFrame":
        if not isinstance(sequences, Mapping):
            raise ValueError("lock() takes a mapping of candidate id to AntibodySequence")
        return cls(tuple(sequences), sequences)

    def digest(self) -> str:
        return digest({"ids": list(self.ids), "sequences": {i: self.sequences[i].document() for i in self.ids}})


@dataclass(frozen=True)
class AuditRequest:
    """A named request: the condition the policy is asked under, and the column it is judged on."""

    name: str
    condition: Condition
    column: str

    def __post_init__(self):
        for label, value in (("name", self.name), ("column", self.column)):
            if not (isinstance(value, str) and _NAME.fullmatch(value)):
                raise ValueError(f"a request {label} is a simple identifier (letters, digits, . _ -; starting with a letter or "
                                 f"digit), got {value!r}")
        if not isinstance(self.condition, Condition):
            raise ValueError("a request's condition is a Condition")


def _check_requests(requests: Sequence[AuditRequest]) -> list[AuditRequest]:
    requests = list(requests)
    if len(requests) != _REQUESTS or not all(isinstance(r, AuditRequest) for r in requests):
        raise ValueError("the base audit takes exactly two named requests")
    # Compared case-insensitively: "A" and "a" are two names to Python and one to a case-insensitive file system or a reader.
    if len({r.name.casefold() for r in requests}) != 2 or len({r.column.casefold() for r in requests}) != 2:
        raise ValueError("the two requests need distinct names and distinct evaluation columns (compared case-insensitively)")
    if requests[0].condition == requests[1].condition:
        raise ValueError("the two requests ask for the same condition, so no list could depend on the request")
    return requests


def _check_budgets(frame: EligibleFrame, budget, slots) -> None:
    for label, value in (("scorer-call budget", budget), ("slot budget", slots)):
        if type(value) is not int or value < 1:
            raise ValueError(f"the {label} is a positive integer, got {value!r}")
    if budget < len(frame.ids):
        raise ValueError(f"the scorer-call budget {budget} cannot score the {len(frame.ids)} eligible candidates "
                         "once each; nothing was scored")


def _materialise_draws(draws, slots: int) -> tuple:
    """The ONE shared draw sequence as a tuple of built-in floats in ``[0, 1)`` or ``None``, read exactly once.

    Both requests are selected with these same draws: with different draws per request, a list could differ because of the
    DRAWS and not because of the request, and a specificity comparison between the two lists would measure the randomness.
    A generator is consumed here and nowhere else, so validation cannot exhaust what selection and the digest then read."""
    if isinstance(draws, Mapping):
        raise ValueError("draws are ONE shared sequence applied identically to both requests, not a mapping per request: "
                         "per-request draws would let a list differ for reasons other than the request")
    if isinstance(draws, (str, bytes, bytearray, set, frozenset)):
        raise ValueError(f"draws are an ordered sequence of numbers in [0, 1) or None, not {type(draws).__name__}")
    try:
        row = tuple(draws)
    except TypeError:
        raise ValueError(f"draws are an ordered sequence of numbers in [0, 1) or None, not {type(draws).__name__}") from None
    if len(row) != slots:
        raise ValueError(f"{len(row)} draws for a slot budget of {slots}")
    checked = []
    for draw in row:
        if draw is None:
            checked.append(None)
            continue
        if isinstance(draw, (bool, np.bool_, np.timedelta64)) or not isinstance(draw, numbers.Real):
            raise ValueError(f"a draw is None or a number in [0, 1), got {draw!r}")
        value = float(draw)                              # the range is judged on the number that will be USED and hashed
        if not (math.isfinite(value) and 0.0 <= value < 1.0):
            raise ValueError(f"a draw is None or a number in [0, 1), got {draw!r}")
        checked.append(0.0 if value == 0.0 else value)   # -0.0 and 0.0 are one draw, and one digest
    return tuple(checked)


def _selector_spec(spec) -> dict:
    """What the protocol says about the selector: a name, a version and its parameters. Code cannot be hashed portably, so
    the caller must NAME what ran; there is no default taken from the function, so a lambda cannot pass for a method."""
    if not isinstance(spec, Mapping) or not set(spec) <= {"name", "version", "params"}:
        raise ValueError("selector_spec is a mapping with a name, a version and optional params")
    name, version, params = spec.get("name"), spec.get("version"), spec.get("params", {})
    if not (isinstance(name, str) and name.strip() and isinstance(version, str) and version.strip()):
        raise ValueError("selector_spec needs a nonempty string name and a nonempty string version")
    if not isinstance(params, Mapping):
        raise ValueError("selector_spec params are a mapping of the selector's own settings")
    try:
        params = portfolio.strict_json_loads(json.dumps(dict(params), allow_nan=False))   # {1: 7, "1": 9} repeats a key: refused
    except (TypeError, ValueError) as error:
        raise ValueError(f"selector_spec params must be finite JSON with no repeated key: {error}") from None
    return {"name": name, "version": version, "params": params}


def _require_in_vocabulary(policy: AntibodyPolicy, requests: Sequence[AuditRequest]) -> None:
    """Every request must be a row the policy's own tables define, judged BEFORE anything is scored."""
    vocabulary = policy.condition_vocabulary()
    if vocabulary.get("conditioned") is not True:
        raise ValueError(f"{policy.name} is unconditioned and cannot answer a named request")
    for request in requests:
        condition = request.condition
        for field_name, key, value in (("family", "families", condition.family), ("bin", "bins", condition.bin),
                                       ("assay", "assays", condition.assay)):
            if value not in list(vocabulary.get(key, ())):
                raise ValueError(f"request {request.name!r} asks for {field_name} {value!r}, which is not in the "
                                 f"policy's condition vocabulary {list(vocabulary.get(key, ()))}")


# -- the evaluation protocol ---------------------------------------------------------------------------------------------------

def _hex(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _exact(mapping, keys, what) -> None:
    if not isinstance(mapping, Mapping) or set(mapping) != set(keys):
        found = sorted(mapping) if isinstance(mapping, Mapping) else type(mapping).__name__
        raise ValueError(f"{what} has fields {found}, expected {sorted(keys)}")


@dataclass(frozen=True)
class AuditProtocol:
    """The rules of one audit, fixed before any assay table is read. Pure data: no I/O, no model, no assay value.

    It names the assay COLUMNS (the scorer never sees them) and commits to everything that decides what a report says: which
    request is judged on which column, the replicate rule, the alias map (by digest), the budgets, the draws and the selector.
    It deliberately does NOT contain the model: the checkpoint loads inside ``freeze_requests``, and a protocol that named it
    could be neither pre-registered before training nor shared by a base model, its fine-tuned child and a control."""

    frame_sha256: str
    candidates: int
    requests: tuple                     # ({"name", "condition" (a document), "column"}, ...) in booking order
    aggregation: str | None
    aliases_sha256: str | None
    evaluation_spec_sha256: str | None
    slot_budget: int
    scorer_call_budget_per_request: int
    draws: tuple
    selector: Mapping[str, Any]

    def body(self) -> dict:
        return {"schema": PROTOCOL_SCHEMA, "eligible_frame_sha256": self.frame_sha256, "candidates": self.candidates,
                "requests": [dict(request) for request in self.requests], "aggregation": self.aggregation,
                "aliases_sha256": self.aliases_sha256, "evaluation_spec_sha256": self.evaluation_spec_sha256, "slot_budget": self.slot_budget,
                "scorer_call_budget_per_request": self.scorer_call_budget_per_request,
                "draws": {"shared": True, "values": list(self.draws), "sha256": digest(list(self.draws))},
                "selector": dict(self.selector)}

    @property
    def sha256(self) -> str:
        return digest(self.body())

    def document(self) -> dict:
        return {**self.body(), "sha256": self.sha256}


def _condition_from(document) -> Condition:
    _exact(document, ("family", "bin", "assay"), "a request condition")
    if not (isinstance(document["assay"], str) and document["assay"]):
        raise ValueError("a request condition's assay is a nonempty string")
    return Condition(document["family"], document["bin"], document["assay"])      # refuses an unknown family or bin


def _check_protocol_document(document: Mapping) -> Mapping:
    """The ONE statement of what a protocol file must be. The writer is held to it before writing; the reader, after reading.

    Requests, draws and the selector are judged by the SAME functions the writer used to build them, so a file the writer could
    not have produced (an empty condition, a ``-0.0`` draw, an integer draw) is refused."""
    keys = ("schema", "eligible_frame_sha256", "candidates", "requests", "aggregation", "aliases_sha256", "evaluation_spec_sha256", "slot_budget",
            "scorer_call_budget_per_request", "draws", "selector", "sha256")
    _exact(document, keys, "the evaluation protocol")
    body = {key: value for key, value in document.items() if key != "sha256"}
    if document["schema"] != PROTOCOL_SCHEMA or document["sha256"] != digest(body):
        raise ValueError("the evaluation protocol is not a base-audit protocol or does not match its own digest")
    if not _hex(document["eligible_frame_sha256"]):
        raise ValueError("the protocol's eligible frame digest is not a sha256")
    candidates, slots, budget = document["candidates"], document["slot_budget"], document["scorer_call_budget_per_request"]
    if not all(type(value) is int and value >= 1 for value in (candidates, slots, budget)) or budget < candidates:
        raise ValueError("the protocol's candidate count and budgets are positive integers, with a budget of at least one call per candidate")
    if not isinstance(document["requests"], list):
        raise ValueError("the protocol's requests are a list")
    parsed = []
    for request in document["requests"]:
        _exact(request, ("name", "condition", "column"), "a protocol request")
        parsed.append(AuditRequest(request["name"], _condition_from(request["condition"]), request["column"]))
    _check_requests(parsed)                                    # the count, distinct names and columns, distinct conditions
    if document["aggregation"] is not None and document["aggregation"] not in portfolio.AGGREGATIONS:
        raise ValueError(f"the protocol's aggregation is one of {portfolio.AGGREGATIONS} or null")
    if document["aliases_sha256"] is not None and not _hex(document["aliases_sha256"]):
        raise ValueError("the protocol's aliases digest is a sha256 or null")
    if document["evaluation_spec_sha256"] is not None and not _hex(document["evaluation_spec_sha256"]):
        raise ValueError("the protocol's evaluation-spec digest is a sha256 or null")
    draws = document["draws"]
    _exact(draws, ("shared", "values", "sha256"), "the protocol's draws")
    if draws["shared"] is not True or not isinstance(draws["values"], list):
        raise ValueError("the protocol's draws are one shared list")
    if digest(list(_materialise_draws(draws["values"], slots))) != digest(draws["values"]):
        raise ValueError("the protocol's draws are not in the canonical form the writer produces (floats, -0.0 written as 0.0)")
    if draws["sha256"] != digest(draws["values"]):
        raise ValueError("the protocol's draws do not match their digest")
    if _selector_spec(document["selector"]) != document["selector"]:
        raise ValueError("the protocol's selector is not a normalised selector spec")
    return document


def _require_distinct_names(ids, aliases: Mapping[str, str]) -> None:
    """What each candidate is CALLED once the aliases are applied must still be one name per candidate (chains are refused by
    ``normalise_aliases``). The writer checks the whole frame; the reader has only the booked ids, which is enough."""
    named: dict[str, str] = {}
    for candidate in ids:
        called = aliases.get(candidate, candidate)
        if named.setdefault(called, candidate) != candidate:
            raise ValueError(f"the aliases would merge candidates {named[called]!r} and {candidate!r} into one name, {called!r}: "
                             "they differ in VH|VL, so they are two antibodies (an external assay name for ONE candidate is fine)")


def _booked_ids(loaded) -> list:
    return sorted({i for freeze in loaded.freezes for i in freeze["artifact"]["provenance"]["booked_identities"]})


def _evaluation_spec_digest(evaluation_spec) -> str | None:
    """The digest of the document that says what makes a measurement a hit (thresholds, units, the downstream endpoint), or ``None``
    when none is committed. The audit never interprets it: the loader applies the definition, and this only fixes WHICH document
    was declared before any assay was read. An empty mapping says nothing and is refused, so it cannot pass for a commitment."""
    if evaluation_spec is None:
        return None
    materialised = dict(evaluation_spec) if isinstance(evaluation_spec, Mapping) else None      # judged on its CONTENTS, not its truthiness
    if not materialised:
        raise ValueError("an evaluation spec is a nonempty mapping (thresholds, units, the downstream endpoint), or None for none")
    try:
        return digest(portfolio.strict_json_loads(json.dumps(materialised, allow_nan=False)))
    except (TypeError, ValueError) as error:
        raise ValueError(f"the evaluation spec must be finite JSON with no repeated key: {error}") from None


def build_protocol(frame: EligibleFrame, requests: Sequence[AuditRequest], *, scorer_call_budget: int, slot_budget: int,
                   draws: Sequence[float | None], selector_spec: Mapping[str, Any], aggregation: str | None = None,
                   aliases: Mapping[str, str] | None = None, evaluation_spec: Mapping[str, Any] | None = None) -> AuditProtocol:
    """Build (and check) the protocol without touching a model, an assay or the disk.

    Call it first and record ``protocol.sha256`` somewhere the experiment cannot edit (a commit, a ticket) to PRE-REGISTER the
    rules; ``freeze_requests(..., expected_protocol_sha256=...)`` then refuses to run under any other."""
    requests = _check_requests(requests)
    _check_budgets(frame, scorer_call_budget, slot_budget)
    draws = _materialise_draws(draws, slot_budget)
    spec = _selector_spec(selector_spec)
    if aggregation is not None and aggregation not in portfolio.AGGREGATIONS:
        raise ValueError(f"aggregation is one of {portfolio.AGGREGATIONS} or None, got {aggregation!r}")
    normalised = portfolio.normalise_aliases(aliases)
    _require_distinct_names(frame.ids, normalised)
    protocol = AuditProtocol(
        frame_sha256=frame.digest(), candidates=len(frame.ids),
        requests=tuple({"name": r.name, "condition": r.condition.document(), "column": r.column} for r in requests),
        aggregation=aggregation, aliases_sha256=digest(dict(sorted(normalised.items()))) if normalised else None,
        evaluation_spec_sha256=_evaluation_spec_digest(evaluation_spec), slot_budget=slot_budget, scorer_call_budget_per_request=scorer_call_budget, draws=draws, selector=spec)
    _check_protocol_document(protocol.document())          # the writer is held to the reader's rules
    return protocol


# -- publishing: exclusive creation, and exactly the files THIS call made are removed on failure ---------------------------------

def _require_absent(paths: Sequence[Path]) -> None:
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists: an audit directory is written once, and a different one is a new directory")


class _Publisher:
    """Creates NEW files exclusively. A path is recorded as ours only AFTER the exclusive create succeeded, so a file that
    someone else made between a pre-check and our write is never recorded, and never deleted by our cleanup."""

    def __init__(self):
        self.files: list[Path] = []
        self.directories: list[Path] = []

    def ensure_directory(self, directory: Path) -> None:
        if directory.exists():
            if not directory.is_dir():
                raise NotADirectoryError(f"{directory} is not a directory")
            return
        missing = []                                         # nearest first: every ancestor that does not exist yet
        for candidate in (directory, *directory.parents):
            if candidate.exists():
                break
            missing.append(candidate)
        for candidate in reversed(missing):                   # outermost first; each is OURS only if its own mkdir succeeded
            try:
                candidate.mkdir()
            except FileExistsError:                           # another writer made it between the look and the mkdir: not ours
                continue
            self.directories.append(candidate)

    def write(self, path: Path, document: Mapping) -> str:
        data = (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        with path.open("xb") as handle:                     # raises FileExistsError for a file we did not make
            self.files.append(path)
            handle.write(data)
        return hashlib.sha256(data).hexdigest()

    def rollback(self) -> list[Path]:
        """Remove what this publisher created, trying every file; returns the files that could not be removed."""
        stuck = []
        for path in reversed(self.files):
            try:
                path.unlink(missing_ok=True)
            except OSError:                                  # e.g. another process holds it open (Windows): keep going
                stuck.append(path)
        for directory in reversed(self.directories):
            try:
                directory.rmdir()
            except OSError:
                pass
        return stuck


@contextmanager
def _publishing():
    publisher = _Publisher()
    try:
        yield publisher
    except BaseException as error:
        stuck = publisher.rollback()
        if stuck:                                           # the failure that started this is the one raised; the leftovers ride along
            error.__notes__ = [*getattr(error, "__notes__", []), "could not remove: " + ", ".join(str(path) for path in stuck)]
        raise


# -- reading an audit back --------------------------------------------------------------------------------------------------------

def _is_identity(value) -> bool:
    """``VH|VL`` (``VH|`` when heavy-only) with both chains canonical residues: exactly what ``AntibodySequence.identity()`` writes."""
    if not isinstance(value, str):
        return False
    heavy, _, light = value.partition("|")
    try:
        return AntibodySequence(heavy, light or None).identity() == value
    except ValueError:
        return False


def _read_once(path: Path, what: str) -> tuple[dict, str]:
    """ONE read of a file: its sha256 and the strict-JSON object parsed from those same bytes (so they cannot disagree)."""
    data = Path(path).read_bytes()
    try:
        document = portfolio.strict_json_loads(data.decode("utf-8"))
    except RecursionError:
        raise ValueError(f"{what} is nested too deeply to be an audit document") from None
    except ValueError as error:                                    # includes JSONDecodeError and UnicodeDecodeError
        raise ValueError(f"{what} is not strict JSON ({error})") from None
    if not isinstance(document, dict):
        raise ValueError(f"{what} must be a JSON object")
    return document, hashlib.sha256(data).hexdigest()


def _read_self_hashed(path: Path, schema: str, what: str) -> dict:
    document, _ = _read_once(path, what)
    body = {key: value for key, value in document.items() if key != "sha256"}
    if document.get("schema") != schema or document.get("sha256") != digest(body):
        raise ValueError(f"{what} is not a {schema} document or does not match its own digest; it was edited after it was written")
    return document


@dataclass(frozen=True)
class FrozenAudit:
    """A VERIFIED view of an audit directory, built only by :func:`load_frozen_audit` from what is on disk.

    Immediate reporting and reporting from another process use the same reader, so there is no second copy of the metadata
    in memory that could drift from the files."""

    directory: Path
    protocol: Mapping[str, Any]
    manifest: Mapping[str, Any]
    freezes: tuple                     # one dict per request in protocol order: index, request, column, path, sha256, artifact

    @property
    def protocol_sha256(self) -> str:
        return self.protocol["sha256"]

    @property
    def manifest_sha256(self) -> str:
        return self.manifest["sha256"]

    @property
    def columns(self) -> tuple:
        return tuple(request["column"] for request in self.protocol["requests"])

    @property
    def requests(self) -> tuple:
        return tuple(request["name"] for request in self.protocol["requests"])


def load_frozen_audit(directory: str | Path, *, expected_protocol_sha256: str | None = None,
                      expected_manifest_sha256: str | None = None) -> FrozenAudit:
    """Verify an audit directory from disk alone: manifest -> protocol -> every freeze, every digest, every cross-binding.

    No assay table is involved. ``expected_protocol_sha256`` is the digest pre-registered outside the run;
    ``expected_manifest_sha256`` identifies the exact booking lists (two different pairs of lists can satisfy one protocol)."""
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise ValueError(f"{directory} is not a complete audit: it has no {MANIFEST_FILE}, which is written last "
                         "(a run that stopped part-way leaves none)")
    manifest = _read_self_hashed(manifest_path, MANIFEST_SCHEMA, "the freeze manifest")
    _exact(manifest, ("schema", "protocol", "freezes", "policy", "policy_identity_sha256", "checkpoint_sha256", "scoring_mode",
                      "benchmark_grade", "code_revision", "sha256"), "the freeze manifest")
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
    protocol = _read_self_hashed(directory / PROTOCOL_FILE, PROTOCOL_SCHEMA, "the evaluation protocol")
    if protocol["sha256"] != reference["sha256"]:
        raise ValueError("the evaluation protocol is not the one the freeze manifest was written against")
    _check_protocol_document(protocol)
    if expected_protocol_sha256 is not None and protocol["sha256"] != expected_protocol_sha256:
        raise ValueError(f"the evaluation protocol is not the pre-registered one ({protocol['sha256']} != {expected_protocol_sha256})")
    if manifest["policy_identity_sha256"] != digest(manifest["policy"]):
        raise ValueError("the manifest's model identity does not match its digest")
    entries = manifest["freezes"]
    if not isinstance(entries, list) or len(entries) != len(protocol["requests"]):
        raise ValueError("the manifest lists one freeze per protocol request")
    freezes, modes, known_identity = [], set(), {}
    for index, (entry, request) in enumerate(zip(entries, protocol["requests"])):
        _exact(entry, ("index", "request", "path", "sha256"), "a manifest freeze entry")
        if entry["index"] != index or entry["request"] != request["name"] or entry["path"] != freeze_file(index):
            raise ValueError(f"manifest freeze {index} is not request {request['name']!r} in protocol order")
        artifact = portfolio.load_frozen_bookings(directory / freeze_file(index))
        if artifact["sha256"] != entry["sha256"] or artifact["request"] != request["name"] or artifact["slots"] != protocol["slot_budget"]:
            raise ValueError(f"the frozen list for request {request['name']!r} is not the one the manifest recorded")
        provenance = artifact["provenance"]
        expected = {"evaluation_protocol_sha256": protocol["sha256"], "eligible_frame_sha256": protocol["eligible_frame_sha256"],
                    "draws_sha256": protocol["draws"]["sha256"], "draws_shared": True, "selector": protocol["selector"],
                    "request_condition": request["condition"], "model": manifest["policy"],
                    "checkpoint_sha256": manifest["checkpoint_sha256"], "booking_index": index,
                    "slot_budget": protocol["slot_budget"], "eligible_candidates": protocol["candidates"],
                    "scorer_call_budget": protocol["scorer_call_budget_per_request"]}
        for key, value in expected.items():
            if key not in provenance or digest(provenance[key]) != digest(value):          # exact: False is not 0, a missing key is not null
                raise ValueError(f"the frozen list for request {request['name']!r} disagrees with the protocol or manifest on {key!r}")
        booked = {b for b in artifact["bookings"] if b is not None}
        identities = provenance.get("booked_identities")
        if not isinstance(identities, dict) or booked - set(identities):
            raise ValueError(f"the frozen list for request {request['name']!r} books an id that has no recorded VH|VL identity")
        if set(identities) != booked:
            raise ValueError(f"the frozen list for request {request['name']!r} records an identity for an id it never booked")
        for booked_id, identity in identities.items():
            if not _is_identity(identity):
                raise ValueError(f"the frozen list for request {request['name']!r} has no valid VH|VL identity for {booked_id!r}")
            if known_identity.setdefault(booked_id, identity) != identity:
                raise ValueError(f"the two frozen lists give {booked_id!r} different VH|VL identities")
        scoring = provenance.get("scoring")
        if not isinstance(scoring, dict):
            raise ValueError(f"the frozen list for request {request['name']!r} records no scoring mode")
        try:
            mode = ScoringMode(scoring.get("mode"))
        except ValueError:
            raise ValueError(f"the frozen list for request {request['name']!r} records the scoring mode {scoring.get('mode')!r}, "
                             "which is not one") from None
        calls = provenance.get("scorer_calls")
        if not (type(calls) is int and type(scoring.get("calls")) is int):         # True == 1 and 5.0 == 5: equality alone is no guard
            raise ValueError(f"the frozen list for request {request['name']!r} records scorer calls that are not whole numbers")
        if calls != protocol["candidates"] or scoring.get("calls") != calls:
            raise ValueError(f"the frozen list for request {request['name']!r} records {calls!r} scorer calls for "
                             f"{protocol['candidates']} candidates (one call per candidate)")
        if scoring.get("direction") != ScoreDirection.HIGHER_IS_BETTER.value or provenance.get("benchmark_grade") is not mode.is_benchmark:
            raise ValueError(f"the frozen list for request {request['name']!r} records a score direction or benchmark grade that "
                             "does not fit its scoring mode")
        modes.add(mode.value)
        freezes.append({"index": index, "request": request["name"], "column": request["column"], "path": entry["path"],
                        "sha256": entry["sha256"], "artifact": artifact})
    if modes != {manifest["scoring_mode"]} or manifest["benchmark_grade"] is not ScoringMode(manifest["scoring_mode"]).is_benchmark:
        raise ValueError("the two lists were not scored in the one mode the manifest declares")
    if len(set(known_identity.values())) != len(known_identity):
        first = next(identity for identity in known_identity.values() if list(known_identity.values()).count(identity) > 1)
        ids = sorted(i for i, identity in known_identity.items() if identity == first)
        raise ValueError(f"ids {ids} name the same VH|VL sequence: one antibody would be counted as several")
    if len(known_identity) > protocol["candidates"]:
        raise ValueError(f"the two frozen lists book {len(known_identity)} distinct ids, more distinct ids than the protocol's "
                         f"{protocol['candidates']} candidates")
    return FrozenAudit(directory=directory, protocol=protocol, manifest=manifest, freezes=tuple(freezes))


# -- freezing ---------------------------------------------------------------------------------------------------------------------

def _select_one(selector: Selector, frame: EligibleFrame, scores: Mapping[str, float], row: tuple, slots: int) -> tuple:
    """One selector call. It receives immutable scores and draws and nothing else, and must hand back an ordered list or tuple."""
    booked = selector(MappingProxyType(dict(scores)), row)
    if isinstance(booked, (str, bytes, bytearray, Mapping, set, frozenset)) or not isinstance(booked, (list, tuple)):
        raise ValueError(f"the selector returns an ordered list or tuple of slots, not {type(booked).__name__}: iterating a string, "
                         "a set or a mapping would book one slot per character or in an arbitrary order")
    booked = tuple(booked)
    if len(booked) != slots:
        raise ValueError(f"the selector returned {len(booked)} slots for a slot budget of {slots}")
    for item in booked:
        if item is not None and not (type(item) is str and item in frame.sequences):
            raise ValueError(f"the selector booked {item!r}, which is neither None (an empty slot) nor an eligible id")
    return booked


def _select_both(selector, frame, requests, scored, draws, slots) -> dict[str, tuple]:
    """Select one list per request, then call the selector AGAIN in the opposite order and require the same lists.

    The selector may not know which request it serves. Its inputs hide the name, but a selector with a counter, a closure
    or its own unseeded randomness could still tell its first call from its second; a pure function of ``(scores, draws)``
    cannot, and repeating the calls in reverse order is how that is checked (no further scorer call is spent)."""
    scores = {request.name: dict(zip(frame.ids, scored[request.name].values)) for request in requests}
    first = {request.name: _select_one(selector, frame, scores[request.name], draws, slots) for request in requests}
    by_scores: dict[tuple, tuple] = {}
    for request in requests:                                  # the shared draws are fixed, so equal scores MUST give equal lists
        if by_scores.setdefault(tuple(scores[request.name].values()), first[request.name]) != first[request.name]:
            raise ValueError("the selector booked different lists for identical scores and identical draws: it is not a function "
                             "of (scores, draws), so a list could differ for a reason other than the request")
    for request in reversed(requests):
        if _select_one(selector, frame, scores[request.name], draws, slots) != first[request.name]:
            raise ValueError("the selector is not a pure function of (scores, draws): the same inputs gave a different list on a "
                             "repeated call, so it could be telling the requests apart")
    return first


def _stream_sha256(handle, chunk: int = 1 << 22) -> str:
    hasher = hashlib.sha256()
    while block := handle.read(chunk):
        hasher.update(block)
    return hasher.hexdigest()


def _score_and_select(policy, frame, requests, protocol, scorer_call_budget, selector):
    """Score every candidate under each request, then select one list per request. Returns ``(identity, scored, mode, selected)``."""
    identity = policy.identity()                              # BEFORE scoring: the model must be the same one afterwards
    scored: dict[str, Any] = {}
    for request in requests:
        candidates = [replace(frame.sequences[i], condition=request.condition) for i in frame.ids]
        result = policy.score_sequences(candidates)
        if not isinstance(result, ScoredSequences):         # a look-alike has not had ScoredSequences' invariants checked
            raise ValueError(f"the policy returned {type(result).__name__}, not ScoredSequences, for request {request.name!r}")
        if result.direction is not ScoreDirection.HIGHER_IS_BETTER:
            raise ValueError(f"the selector books the highest scores; the policy scored {result.direction.value}")
        if len(result.values) != len(frame.ids):
            raise ValueError("the policy returned a different number of scores than candidates")
        # ``calls == len(values) == len(frame.ids)`` by construction (ScoredSequences enforces the first
        # equality, the check above the second), so both requests always spend the same number of calls.
        if result.calls > scorer_call_budget:
            raise ValueError(f"the policy used {result.calls} scorer calls for request {request.name!r}, "
                             f"over the budget of {scorer_call_budget}")
        scored[request.name] = result
    modes = {result.mode for result in scored.values()}
    if len(modes) != 1:
        raise ValueError("the two requests were scored in different scoring modes "
                         f"({sorted(mode.value for mode in modes)}); the lists would not be comparable")
    (mode,) = modes
    if policy.identity() != identity:
        raise ValueError("the policy's identity changed while it was scoring (a weight, buffer or condition table moved); "
                         "the two lists would not come from one model")
    return identity, scored, mode, _select_both(selector, frame, requests, scored, protocol.draws, protocol.slot_budget)


def freeze_requests(policy: AntibodyPolicy, frame: EligibleFrame, requests: Sequence[AuditRequest], *,
                    scorer_call_budget: int, slot_budget: int, draws: Sequence[float | None],
                    selector: Selector, selector_spec: Mapping[str, Any], directory: str | Path,
                    aggregation: str | None = None, aliases: Mapping[str, str] | None = None,
                    expected_frame_sha256: str | None = None, expected_protocol_sha256: str | None = None,
                    checkpoint: str | Path | None = None, evaluation_spec: Mapping[str, Any] | None = None) -> FrozenAudit:
    """Score, select and FREEZE one booking list per request. No assay outcome is touched here.

    Everything that can be refused without a model is refused first (the protocol, its pre-registration, existing files, the
    checkpoint, the condition vocabulary). Then ``evaluation_protocol.json`` is written BEFORE the first score, so the rules
    are on disk before the model has answered; the freezes follow, and ``freeze_manifest.json`` LAST. If anything fails after
    that, the files this call created are removed, and a directory with no manifest is not a complete audit.

    Checkpoint custody: the file is opened ONCE; the digest recorded and the weights loaded come from that one handle, so replacing the PATH
    meanwhile (``save_checkpoint`` writes by atomic rename) cannot split them. A file rewritten IN PLACE while it is being read is outside what
    this can promise."""
    requests = _check_requests(requests)
    protocol = build_protocol(frame, requests, scorer_call_budget=scorer_call_budget, slot_budget=slot_budget, draws=draws,
                              selector_spec=selector_spec, aggregation=aggregation, aliases=aliases, evaluation_spec=evaluation_spec)
    if expected_frame_sha256 is not None and expected_frame_sha256 != protocol.frame_sha256:
        raise ValueError("the eligible frame is not the locked one: its digest differs from the expected "
                         f"{expected_frame_sha256} (found {protocol.frame_sha256})")
    if expected_protocol_sha256 is not None and expected_protocol_sha256 != protocol.sha256:
        raise ValueError("the evaluation protocol is not the pre-registered one: its digest differs from the expected "
                         f"{expected_protocol_sha256} (found {protocol.sha256})")
    directory = Path(directory)
    _require_absent([directory / PROTOCOL_FILE, directory / MANIFEST_FILE, *(directory / freeze_file(i) for i in range(len(requests)))])
    checkpoint_sha = None
    if checkpoint is not None:
        with Path(checkpoint).open("rb") as handle:      # ONE open: the digest and the weights come from the same bytes
            checkpoint_sha = _stream_sha256(handle)
            handle.seek(0)
            policy.load_checkpoint(handle)               # a vocabulary or identity mismatch raises HERE
    _require_in_vocabulary(policy, requests)

    with _publishing() as publisher:
        publisher.ensure_directory(directory)
        publisher.write(directory / PROTOCOL_FILE, protocol.document())          # BEFORE the first score
        identity, scored, mode, selected = _score_and_select(policy, frame, requests, protocol, scorer_call_budget, selector)
        artifacts = []
        for index, request in enumerate(requests):
            result = scored[request.name]
            artifacts.append(portfolio.build_frozen_bookings(request.name, selected[request.name], provenance={
                "audit_schema": AUDIT_SCHEMA, "booking_index": index, "evaluation_protocol_sha256": protocol.sha256,
                "model": identity, "checkpoint_sha256": checkpoint_sha,
                "eligible_frame_sha256": protocol.frame_sha256, "eligible_candidates": len(frame.ids),
                "scorer_call_budget": scorer_call_budget, "scorer_calls": result.calls, "slot_budget": slot_budget,
                "scoring": result.document(), "benchmark_grade": result.mode.is_benchmark,
                "request_condition": request.condition.document(), "draws_sha256": protocol.body()["draws"]["sha256"],
                "draws_shared": True, "selector": dict(protocol.selector),
                "booked_identities": {i: frame.sequences[i].identity() for i in sorted({b for b in selected[request.name] if b is not None})}}))
        manifest_body = {"schema": MANIFEST_SCHEMA, "protocol": {"path": PROTOCOL_FILE, "sha256": protocol.sha256},
                         "freezes": [{"index": i, "request": r.name, "path": freeze_file(i), "sha256": artifacts[i]["sha256"]}
                                     for i, r in enumerate(requests)],
                         "policy": identity, "policy_identity_sha256": digest(identity), "checkpoint_sha256": checkpoint_sha,
                         "scoring_mode": mode.value, "benchmark_grade": mode.is_benchmark, "code_revision": code_revision()}
        manifest = {**manifest_body, "sha256": digest(manifest_body)}
        for index, artifact in enumerate(artifacts):
            publisher.write(directory / freeze_file(index), artifact)
        publisher.write(directory / MANIFEST_FILE, manifest)             # LAST: its presence is what makes the audit complete
        return load_frozen_audit(directory, expected_protocol_sha256=protocol.sha256, expected_manifest_sha256=manifest["sha256"])


# -- reporting ----------------------------------------------------------------------------------------------------------------------

def _own(value):
    """A plain copy: read-only mappings become dicts at any depth (``deepcopy`` cannot copy one), everything else is deep-copied."""
    if isinstance(value, Mapping):
        return {key: _own(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):                       # a table row is a tuple (a pair) or a list (replicates): keep the kind
        return [_own(item) for item in value] if isinstance(value, list) else tuple(_own(item) for item in value)
    return copy.deepcopy(value)


def _split_loaded(loaded) -> tuple[Mapping, dict]:
    """A loader returns a table, or ``(table, {raw_values, units, off_panel_predictions})`` for that ONE column."""
    if isinstance(loaded, Mapping):
        return loaded, {}
    if isinstance(loaded, tuple) and len(loaded) == 2 and isinstance(loaded[0], Mapping) and isinstance(loaded[1], Mapping):
        extra = dict(loaded[1])
        if not set(extra) <= {"raw_values", "units", "off_panel_predictions"}:
            raise ValueError(f"an assay loader's per-column inputs are raw_values, units and off_panel_predictions, got {sorted(map(repr, extra))}")
        return loaded[0], extra
    raise ValueError("an assay loader returns a table, or (table, per-column inputs)")


def _check_report(report, i: int, j: int, loaded: FrozenAudit) -> None:
    """Everything about one saved report that the VERIFIED chain alone decides (no assay table is needed): the request, column
    and replicate rule it states, the exact frozen list it was built from (digest AND booked vector, empty slots included),
    the alias map the protocol committed, and its own rows."""
    names, columns, protocol, freeze = loaded.requests, loaded.columns, loaded.protocol, loaded.freezes[i]
    cell = f"report {i},{j} ({names[i]!r} on {columns[j]!r})"
    try:
        for key, value in {"request": names[i], "evaluation_column": columns[j], "aggregation": protocol["aggregation"]}.items():
            if key not in report or digest(report[key]) != digest(value):
                raise ValueError(f"{cell} says {key} = {report.get(key, '<missing>')!r}; the protocol says {value!r}")
        inputs = report["inputs"]
        if not (isinstance(inputs, dict) and _hex(inputs.get("assay_table_sha256")) and type(inputs.get("bookings_slots")) is int
                and inputs["bookings_slots"] == protocol["slot_budget"]):
            raise ValueError(f"{cell} records impossible inputs: an assay table digest and a slot count of {protocol['slot_budget']} "
                             "are what the frozen list and the protocol fix")
        if report["inputs"]["bookings_sha256"] != freeze["sha256"]:
            raise ValueError(f"{cell} was built from {report['inputs']['bookings_sha256']}, the manifest recorded {freeze['sha256']}: "
                             "the frozen list changed after it was verified")
        if tuple(slot["booked"] for slot in report["slots"]) != tuple(freeze["artifact"]["bookings"]):
            raise ValueError(f"{cell} booked a different list than the frozen one (compared slot by slot, empty slots included)")
        applied = report["joins"]["aliases_applied"]
        if (digest(dict(sorted(applied.items()))) if applied else None) != protocol["aliases_sha256"]:
            raise ValueError(f"{cell} applied a different alias map than the protocol committed")
        if not portfolio.recount_report(report)["matches"]:
            raise ValueError(f"{cell} does not recount from its own rows")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{cell} is malformed ({error!r})") from None


def _check_observations(reports: Mapping) -> None:
    """Reports cannot contradict each other about what they observed. Two reports on one column were built from one table, so a
    candidate has one (requested, downstream) pair there; and a KNOWN downstream verdict is one measurement across columns. A
    candidate with no row in a column is not a contradiction (a documented limit); this needs no assay table. Every slot has
    already been shape-checked by ``_check_report`` (``recount_report`` refuses a slot that lacks a field)."""
    seen, downstream = {}, {}
    for (i, j), report in reports.items():
        for slot in report["slots"]:
            identity, pair = slot["identity"], (slot["requested"], slot["downstream"])      # an empty slot is (None, None): never a conflict
            if seen.setdefault((j, identity), pair) != pair:
                raise ValueError(f"the reports on column {j} contradict each other about {identity!r}: {seen[j, identity]} and {pair}")
            if pair != (None, None) and downstream.setdefault(identity, pair[1]) != pair[1]:      # the row EXISTS here (the documented limit covers only absent rows)
                raise ValueError(f"the reports contradict each other about the shared downstream verdict of {identity!r}")


def _summary_body(loaded: FrozenAudit, reports: Mapping, file_shas: Mapping) -> dict:
    """The audit summary DERIVED from the verified chain and the reports. The writer publishes it; the verifier derives it again
    from what is on disk and compares it whole, so no claim in ``audit.json`` is one that nothing recomputes."""
    names, columns, protocol, manifest = loaded.requests, loaded.columns, loaded.protocol, loaded.manifest

    def matrix(key):
        return {names[i]: {columns[j]: reports[i, j]["counts"][key] for j in range(len(columns))} for i in range(len(names))}

    return {"schema": AUDIT_SCHEMA, "protocol_sha256": loaded.protocol_sha256, "manifest_sha256": loaded.manifest_sha256,
            "requests": [{"index": i, "name": names[i], "column": columns[i], "freeze_sha256": loaded.freezes[i]["sha256"]}
                         for i in range(len(names))],
            "aggregation": protocol["aggregation"], "aliases_sha256": protocol["aliases_sha256"],
            "evaluation_spec_sha256": protocol["evaluation_spec_sha256"], "code_revision": manifest["code_revision"],
            "scoring_mode": manifest["scoring_mode"], "benchmark_grade": manifest["benchmark_grade"],
            "policy_identity_sha256": manifest["policy_identity_sha256"], "checkpoint_sha256": manifest["checkpoint_sha256"],
            "assay_tables": {columns[j]: {"sha256": reports[0, j]["inputs"]["assay_table_sha256"]} for j in range(len(columns))},
            "assay_columns_read": list(columns),
            "reports": [{"booking_index": i, "evaluation_index": j, "booking_request": names[i], "evaluation_column": columns[j],
                         "path": report_file(i, j), "file_sha256": file_shas[i, j], "freeze_sha256": loaded.freezes[i]["sha256"],
                         "assay_table_sha256": reports[i, j]["inputs"]["assay_table_sha256"], "counts": reports[i, j]["counts"]}
                        for i in range(len(names)) for j in range(len(columns))],
            "requested_hits": matrix("requested_hits"), "joint_hits": matrix("joint_hits"),
            "distinct_joint_hits": matrix("distinct_joint_hits")}


def report_requests(audit: "FrozenAudit | str | Path", assay_loader: AssayLoader, *, aliases: Mapping[str, str] | None = None,
                    expected_protocol_sha256: str | None = None, expected_manifest_sha256: str | None = None,
                    evaluation_spec: Mapping[str, Any] | None = None) -> dict:
    """Join every frozen list to every evaluation column, reading no assay until the whole audit has checked out.

    ``audit`` is a directory or a :class:`FrozenAudit`; either way the directory is re-read and re-verified from disk. A
    ``FrozenAudit`` pins the digests it was loaded with, and a different explicit pin is refused rather than allowed to override
    it. The replicate rule comes FROM the protocol; ``aliases`` must hash to the digest the protocol committed (null forbids
    them). Each column is loaded once and checked the moment it arrives; the shared downstream endpoint must agree between the
    tables; every report is built, checked against the verified chain and recounted IN MEMORY; and only then are the reports
    written, ``audit.json`` last. The whole chain is then verified AGAIN with the new files in place, and the publication is
    rolled back if it no longer holds (for instance, because something changed on disk while the loader ran)."""
    if isinstance(audit, FrozenAudit):
        directory = audit.directory
        for label, given, own in (("manifest", expected_manifest_sha256, audit.manifest_sha256),
                                  ("protocol", expected_protocol_sha256, audit.protocol_sha256)):
            if given is not None and given != own:
                raise ValueError(f"the pinned {label} digest {given} is not the one this audit object was verified against ({own}): "
                                 "the object pins its own freeze, and a different pin must not override it")
        expected_manifest_sha256 = audit.manifest_sha256                       # it names the protocol's digest too
    else:
        directory = Path(audit)
    loaded = load_frozen_audit(directory, expected_protocol_sha256=expected_protocol_sha256,
                               expected_manifest_sha256=expected_manifest_sha256)
    protocol, columns, names = loaded.protocol, loaded.columns, loaded.requests
    report_paths = {(i, j): directory / report_file(i, j) for i in range(len(names)) for j in range(len(columns))}
    _require_absent([*report_paths.values(), directory / AUDIT_FILE])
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
    _require_distinct_names(_booked_ids(loaded), alias_map or {})            # a re-sealed protocol cannot merge two booked antibodies

    tables, extras = [], []
    for column in columns:                                          # once per column, in protocol order
        table, extra = _split_loaded(assay_loader(column))
        table = _own(table)                                            # plain data we own: a loader may reuse its dict
        portfolio.joined_outcomes(table, aliases=alias_map, aggregation=aggregation)    # a malformed row is refused BEFORE the next column is read
        tables.append(table)
        extras.append(_own(extra))
    conflicts = portfolio.downstream_conflicts(tables, aliases=alias_map, aggregation=aggregation)
    if conflicts:
        raise ValueError(f"the shared downstream endpoint differs between the assay tables for {len(conflicts)} identities "
                         f"(first: {conflicts[0]['identity']!r} -> {conflicts[0]['downstream']}); it is measured once, so it must agree")

    reports: dict[tuple[int, int], dict] = {}
    for i, freeze in enumerate(loaded.freezes):
        freeze_path = directory / freeze["path"]
        for j, column in enumerate(columns):
            inputs = dict(aliases=alias_map, aggregation=aggregation, evaluation_column=column,
                          raw_values=extras[j].get("raw_values"), units=extras[j].get("units"),
                          off_panel_predictions=extras[j].get("off_panel_predictions"))
            report = portfolio.report_frozen_bookings(freeze_path, tables[j], **inputs)
            _check_report(report, i, j, loaded)
            if not portfolio.recount_from_inputs(report, freeze_path, tables[j], **inputs)["matches"]:
                raise ValueError(f"the report of {names[i]!r} on {column!r} does not recount from its frozen inputs")
            reports[i, j] = report

    with _publishing() as publisher:
        file_shas = {cell: publisher.write(report_paths[cell], report) for cell, report in reports.items()}
        body = _summary_body(loaded, reports, file_shas)
        published = digest(body)
        publisher.write(directory / AUDIT_FILE, {**body, "sha256": published})        # LAST
        # The publication is pinned by its OWN digest (which binds the protocol and the manifest): a different but internally
        # valid set of reports for the same manifest, appearing now, derives another summary and is refused, and what we
        # return below is exactly what was verified on disk.
        verify_audit(directory, expected_audit_sha256=published)
    return {"requested_hits": body["requested_hits"], "joint_hits": body["joint_hits"], "audit": str(directory / AUDIT_FILE),
            "reports": {names[i]: {columns[j]: reports[i, j] for j in range(len(columns))} for i in range(len(names))},
            "assay_columns_read": list(columns), "protocol_sha256": loaded.protocol_sha256, "manifest_sha256": loaded.manifest_sha256}


def verify_audit(directory: str | Path, *, expected_protocol_sha256: str | None = None, expected_manifest_sha256: str | None = None,
                 expected_audit_sha256: str | None = None) -> dict:
    """Walk the whole chain on disk: audit -> manifest -> protocol -> freezes -> reports, each file read ONCE.

    Every report is checked against the verified freezes and protocol (``_check_report``), and the audit summary is DERIVED again
    from them and compared whole. No assay table is read (the assay-side recount needs the loader and is done by
    ``report_requests`` before it writes)."""
    directory = Path(directory)
    loaded = load_frozen_audit(directory, expected_protocol_sha256=expected_protocol_sha256, expected_manifest_sha256=expected_manifest_sha256)
    if not (directory / AUDIT_FILE).is_file():
        raise ValueError(f"{directory} has no {AUDIT_FILE}: the freezes are complete but the audit was never reported")
    summary = _read_self_hashed(directory / AUDIT_FILE, AUDIT_SCHEMA, "the audit summary")
    if expected_audit_sha256 is not None and summary["sha256"] != expected_audit_sha256:
        raise ValueError(f"the audit summary is not the expected one ({summary['sha256']} != {expected_audit_sha256})")
    names, columns = loaded.requests, loaded.columns
    reports, file_shas = {}, {}
    for i in range(len(names)):
        for j in range(len(columns)):
            report, file_shas[i, j] = _read_once(directory / report_file(i, j), f"report {i},{j}")
            if report.get("schema") != portfolio.REPORT_SCHEMA:
                raise ValueError(f"report {i},{j} is not a {portfolio.REPORT_SCHEMA} document")
            _check_report(report, i, j, loaded)
            reports[i, j] = report
    for j, column in enumerate(columns):
        if len({reports[i, j]["inputs"]["assay_table_sha256"] for i in range(len(names))}) != 1:
            raise ValueError(f"the reports on column {column!r} were not all built from one assay table")
    _check_observations(reports)
    _require_distinct_names(_booked_ids(loaded), reports[0, 0]["joins"]["aliases_applied"])     # all reports share the committed map
    expected = _summary_body(loaded, reports, file_shas)
    if digest(expected) != summary["sha256"]:
        differs = sorted(key for key in {*expected, *summary} - {"sha256"} if digest(expected.get(key)) != digest(summary.get(key)))
        raise ValueError(f"the audit summary is not what its chain derives: it differs in {differs}")
    return {"ok": True, "protocol_sha256": loaded.protocol_sha256, "manifest_sha256": loaded.manifest_sha256,
            "audit_sha256": summary["sha256"], "requested_hits": expected["requested_hits"], "joint_hits": expected["joint_hits"]}


def run_base_audit(policy: AntibodyPolicy, frame: EligibleFrame, requests: Sequence[AuditRequest], *,
                   scorer_call_budget: int, slot_budget: int, draws: Sequence[float | None],
                   selector: Selector, selector_spec: Mapping[str, Any], assay_loader: AssayLoader, directory: str | Path,
                   aggregation: str | None = None, aliases: Mapping[str, str] | None = None,
                   expected_frame_sha256: str | None = None, expected_protocol_sha256: str | None = None,
                   checkpoint: str | Path | None = None, evaluation_spec: Mapping[str, Any] | None = None) -> dict:
    """``freeze_requests`` then ``report_requests``: the whole path, through one entry point."""
    frozen = freeze_requests(
        policy, frame, requests, scorer_call_budget=scorer_call_budget, slot_budget=slot_budget, draws=draws,
        selector=selector, selector_spec=selector_spec, directory=directory, aggregation=aggregation, aliases=aliases,
        expected_frame_sha256=expected_frame_sha256, expected_protocol_sha256=expected_protocol_sha256, checkpoint=checkpoint,
        evaluation_spec=evaluation_spec)
    return {"frozen": frozen, **report_requests(frozen, assay_loader, aliases=aliases, evaluation_spec=evaluation_spec)}
