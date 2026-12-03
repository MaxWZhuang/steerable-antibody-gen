"""Count a booked batch against two independently measured pass/fail thresholds.

Two different counts answer two different questions, and a report must carry both.

* **Slots** are what was spent. Every booked slot is kept: a repeat booking, a nominee nobody
  has measured yet, and an explicitly empty slot all consume budget, so none of them may
  disappear from a denominator. A known failure on either assay confirms a miss even when the
  other result is missing.
* **Distinct candidates** are what was learned. A candidate booked twice is one antibody, so
  ``distinct_joint_hits`` counts exact identities, after aliases are normalised.

Call only after the batch has been frozen. Assay outcomes stay on the evaluator's side until
the ordered booking list exists; nothing here is ever given a way to influence it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .contrasts import save_json

#: The explicit empty-slot value. A budgeted slot that was left unfilled is not a missing row.
EMPTY_SLOT = None
#: How replicate measurements of one identity are combined, per property. Chosen by the caller
#: BEFORE scoring and recorded in the report; there is deliberately no default.
AGGREGATIONS = ("all_pass", "any_pass")
REPORT_SCHEMA = "measured-portfolio-report/1"
BOOKINGS_SCHEMA = "frozen-bookings/1"
COUNT_KEYS = ("slots", "requested_hits", "joint_hits", "confirmed_misses", "unresolved", "unfilled",
              "repeat_bookings", "distinct_joint_hits", "unresolved_distinct",
              "possible_joint_hits", "possible_distinct_joint_hits")


def _is_outcome(value) -> bool:
    return value is None or isinstance(value, (bool, np.bool_))


def _as_pair(raw) -> tuple[bool | None, bool | None]:
    if not (isinstance(raw, (tuple, list)) and len(raw) == 2 and all(_is_outcome(v) for v in raw)):
        raise ValueError("Expected measured booleans or explicit missing values")
    return tuple(None if v is None else bool(v) for v in raw)  # type: ignore[return-value]


def _as_replicates(raw) -> list[tuple[bool | None, bool | None]]:
    """One ``(requested, downstream)`` pair, or a list of such pairs (replicate measurements)."""
    if isinstance(raw, (tuple, list)) and len(raw) == 2 and all(_is_outcome(v) for v in raw):
        return [_as_pair(raw)]
    if isinstance(raw, (tuple, list)) and raw and all(isinstance(r, (tuple, list)) for r in raw):
        return [_as_pair(r) for r in raw]
    raise ValueError("Expected measured booleans or explicit missing values")


def _aggregate(values: Sequence[bool | None], rule: str) -> bool | None:
    """Combine replicate outcomes of ONE property. A known failure is never averaged away."""
    if len(values) == 1:
        return values[0]
    if rule == "all_pass":
        if any(v is False for v in values):
            return False
        return True if all(v is True for v in values) else None
    if any(v is True for v in values):
        return True
    return False if all(v is False for v in values) else None


def _ordered_bookings(bookings) -> list:
    if isinstance(bookings, (str, bytes, bytearray)):
        raise ValueError("bookings must be an ordered sequence of candidate identities, not one "
                         "string: iterating it would book one slot per character")
    if not isinstance(bookings, (Sequence, np.ndarray)) or isinstance(bookings, Mapping):
        # A set has no order, a mapping is not a list of slots, and an iterator is single-use:
        # none of them is a frozen, re-readable booking list.
        raise ValueError("bookings must be an ordered sequence of candidate identities")
    return list(bookings)


def _optional_mapping(value, name: str) -> Mapping:
    """``None`` is an absent optional input and nothing else is: a falsy ``[]`` or ``0`` is not 'absent' (``value or {}``
    used to turn it into one), and a string or list is not a mapping."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping (or None), got {type(value).__name__}")
    return value


def _normalise_aliases(aliases) -> dict[str, str]:
    aliases = dict(_optional_mapping(aliases, "aliases"))
    for alias, canonical in aliases.items():
        if not (isinstance(alias, str) and alias and isinstance(canonical, str) and canonical):
            raise ValueError("Aliases map nonempty identity strings to nonempty identity strings")
    chained = sorted(a for a, c in aliases.items() if c in aliases and aliases[c] != c)
    if chained:
        raise ValueError(f"Alias chains are ambiguous and refused (resolve them first): {chained[:3]}")
    return aliases


#: The alias validator the reporter itself uses, public so a protocol can validate and hash an alias map the same way.
normalise_aliases = _normalise_aliases


def _join_table(assays, aliases, aggregation):
    """Group assay rows by normalised identity; report what was merged or left ambiguous."""
    if aggregation is not None and aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS} or None")
    grouped: dict[str, list[tuple[str, list]]] = {}
    for key, raw in assays.items():
        if not (isinstance(key, str) and key):
            raise ValueError("A booked candidate needs a nonempty identity")
        grouped.setdefault(aliases.get(key, key), []).append((key, _as_replicates(raw)))
    joined, merged, ambiguous = {}, [], []
    for canonical, rows in grouped.items():
        replicates = [pair for _, reps in rows for pair in reps]
        if len(replicates) > 1:
            if aggregation is None:
                raise ValueError(
                    f"{canonical!r} has {len(replicates)} measurements; freeze the aggregation rule "
                    f"({'/'.join(AGGREGATIONS)}) before scoring rather than letting row order decide")
        if len(rows) > 1:
            # Several assay rows normalise to one identity (the same antibody measured under more
            # than one name). They are replicates and the frozen rule combines them; the merge is
            # shown, and rows that DISAGREE are listed as an ambiguous join instead of being
            # resolved silently by whichever row came first.
            keys = [k for k, _ in rows]
            merged.append({"identity": canonical, "assay_keys": keys})
            if len({pair for _, reps in rows for pair in reps}) > 1:
                ambiguous.append({"identity": canonical, "assay_keys": keys,
                                  "reason": "assay rows normalised to one identity disagree; the frozen "
                                            f"aggregation rule {aggregation!r} decided the verdict"})
        joined[canonical] = (
            _aggregate([p[0] for p in replicates], aggregation or "all_pass"),
            _aggregate([p[1] for p in replicates], aggregation or "all_pass"),
            replicates)
    return joined, merged, ambiguous


def joined_outcomes(assays, *, aliases=None, aggregation=None) -> dict[str, tuple[bool | None, bool | None]]:
    """Canonical identity -> ``(requested, downstream)`` after the alias map and the frozen replicate rule.

    This is THE join: scoring uses the same one (``_join_table``), so anything that compares tables, such as the cross-column
    downstream check, cannot disagree with a report about which rows are one antibody or how replicates combine. Replicates with
    no frozen ``aggregation`` rule are refused, never guessed."""
    joined, _, _ = _join_table(_require_assay_table(assays), _normalise_aliases(aliases), aggregation)
    return {identity: (requested, downstream) for identity, (requested, downstream, _) in joined.items()}


def downstream_conflicts(tables, *, aliases=None, aggregation=None) -> list[dict[str, Any]]:
    """Identities whose DOWNSTREAM verdict differs between assay tables, after the shared join.

    The downstream endpoint is measured once and joined to every column, so two tables that both carry an identity must give
    it the same downstream verdict, ``None`` (unmeasured) included: ``True`` against ``None`` means one table failed to carry
    the shared measurement. The REQUESTED outcome is allowed to differ (that is what separates the columns). An identity that
    a table does not carry at all compares to nothing: tables for different targets legitimately cover different candidates.
    Every shared identity is compared, booked or not."""
    resolved = [joined_outcomes(table, aliases=aliases, aggregation=aggregation) for table in tables]
    conflicts = []
    for identity in sorted(set().union(*resolved)):
        verdicts = {index: outcomes[identity][1] for index, outcomes in enumerate(resolved) if identity in outcomes}
        if len(verdicts) > 1 and len(set(verdicts.values())) > 1:
            conflicts.append({"identity": identity, "downstream": verdicts})
    return conflicts


def _score(bookings, assays, aliases, aggregation):
    slots_in = _ordered_bookings(bookings)
    aliases = _normalise_aliases(aliases)
    joined, merged, ambiguous = _join_table(assays, aliases, aggregation)
    counts = dict.fromkeys(COUNT_KEYS, 0)
    counts["slots"] = len(slots_in)
    seen: set[str] = set()
    confirmed: set[str] = set()
    unresolved_ids: set[str] = set()
    slots: list[dict[str, Any]] = []
    for position, booked in enumerate(slots_in):
        if booked is EMPTY_SLOT:
            counts["unfilled"] += 1
            slots.append({"slot": position, "booked": None, "identity": None, "status": "empty",
                          "repeat": False, "requested": None, "downstream": None})
            continue
        if not isinstance(booked, str) or not booked:
            raise ValueError("A booked candidate needs a nonempty identity")
        identity = aliases.get(booked, booked)
        repeat = identity in seen
        counts["repeat_bookings"] += int(repeat)
        seen.add(identity)
        requested, downstream, _ = joined.get(identity, (None, None, []))
        counts["requested_hits"] += int(requested is True)
        if requested is False or downstream is False:
            counts["confirmed_misses"] += 1
            status = "confirmed_miss"
        elif requested is None or downstream is None:
            counts["unresolved"] += 1
            unresolved_ids.add(identity)
            status = "unresolved"
        else:
            counts["joint_hits"] += 1
            confirmed.add(identity)
            status = "joint_hit"
        slots.append({"slot": position, "booked": booked, "identity": identity, "status": status,
                      "repeat": repeat, "requested": requested, "downstream": downstream})
    counts["distinct_joint_hits"] = len(confirmed)
    counts["unresolved_distinct"] = len(unresolved_ids)
    # Slot upper bound: every slot that could still turn out to be a joint hit.
    counts["possible_joint_hits"] = counts["joint_hits"] + counts["unresolved"]
    # Distinct upper bound: confirmed identities plus identities still unresolved.
    counts["possible_distinct_joint_hits"] = len(confirmed | unresolved_ids)
    return counts, slots, merged, ambiguous


def measured_portfolio(
    bookings: Sequence[str | None],
    assays: Mapping[str, Any],
    *,
    aliases: Mapping[str, str] | None = None,
    aggregation: str | None = None,
) -> dict[str, int]:
    """Score one slot per entry. ``None`` (``EMPTY_SLOT``) is an unfilled slot.

    Each assay entry is ``(requested property passes, downstream property passes)`` with
    ``True``/``False``/``None`` (unmeasured); an identity with replicate measurements gives a
    list of such pairs and needs ``aggregation`` (``all_pass`` or ``any_pass``), chosen before
    scoring. An identity with no assay row has two unknown measurements.

    Slot counts (``joint_hits``, ``unresolved``, ``unfilled``, ``repeat_bookings``,
    ``possible_joint_hits = joint_hits + unresolved``) keep their meaning. The distinct counts are
    over exact identities after ``aliases`` (alias -> canonical) are applied:
    ``distinct_joint_hits``, ``unresolved_distinct`` and ``possible_distinct_joint_hits``, the
    size of the union of confirmed and unresolved identities.
    """
    return _score(bookings, assays, aliases, aggregation)[0]


def portfolio_report(
    request: str,
    bookings: Sequence[str | None],
    assays: Mapping[str, Any],
    *,
    aliases: Mapping[str, str] | None = None,
    aggregation: str | None = None,
    raw_values: Mapping[str, Mapping[str, Any]] | None = None,
    units: Mapping[str, str] | None = None,
    off_panel_predictions: Mapping[str, float] | None = None,
    evaluation_column: str | None = None,
) -> dict[str, Any]:
    """The experiment-facing report: counts, denominators, and the raw values they came from.

    ``raw_values`` maps identity to its recorded measurements (for example a dissociation
    constant per target, or a measured class) and ``units`` says what each field is in; both are
    carried beside the verdicts so a reader can see what a pass or fail was decided from.
    ``off_panel_predictions`` are model predictions for candidates that were never measured. They
    are kept in their own section and never enter a count.
    """
    if evaluation_column is not None and not (isinstance(evaluation_column, str) and evaluation_column.strip()):
        raise ValueError(f"evaluation_column is a nonempty string or None, got {evaluation_column!r}")
    aliases = _normalise_aliases(aliases)       # ONE validated snapshot: scoring and the report must see the same map
    counts, slots, merged, ambiguous = _score(bookings, assays, aliases, aggregation)
    units = _optional_mapping(units, "units")
    off_panel_predictions = _optional_mapping(off_panel_predictions, "off_panel_predictions")
    recorded = {}
    for identity, entry in _optional_mapping(raw_values, "raw_values").items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"raw_values for candidate {identity!r} must be an object mapping each field to its measured "
                             f"value, got {type(entry).__name__}")
        recorded[identity] = dict(entry)                  # a plain dict: a UserDict would not survive the JSON write
    raw_values = recorded
    # A raw value without a unit is a number nobody can read. ``None`` is a legitimate unit for a
    # measured CLASS; leaving the field out is not.
    fields = {field for entry in raw_values.values() for field in entry}
    missing_units = sorted(field for field in fields if field not in units)
    if missing_units:
        raise ValueError(f"raw measured values {missing_units} have no declared unit; give each a "
                         "unit (or None for a measured class) so the verdicts can be read against them")
    for row in slots:
        row["raw"] = raw_values.get(row["identity"]) if row["identity"] is not None else None
    return {
        "schema": REPORT_SCHEMA,
        "request": request,
        "aggregation": aggregation,
        "counts": counts,
        "denominators": {
            "slots": counts["slots"],
            "requested_hits": f"{counts['requested_hits']}/{counts['slots']}",
            "joint_hits": f"{counts['joint_hits']}/{counts['slots']}",
            "distinct_booked": len({row["identity"] for row in slots if row["identity"] is not None}),
            "distinct_joint_range": [counts["distinct_joint_hits"], counts["possible_distinct_joint_hits"]],
            "slot_upper_bound": counts["possible_joint_hits"],
        },
        "slots": slots,
        "units": dict(units),
        **({} if evaluation_column is None else {"evaluation_column": evaluation_column}),
        "joins": {"aliases_applied": dict(aliases), "merged_rows": merged,
                  "ambiguous": ambiguous},
        "off_panel_predictions": {
            "values": dict(off_panel_predictions),
            "note": "model predictions for unmeasured candidates; never counted as experimental results",
        },
    }


_ROW_KEYS = ("slot", "booked", "identity", "status", "repeat", "requested", "downstream")
_STATUSES = ("empty", "confirmed_miss", "unresolved", "joint_hit")


def _malformed(why: str) -> ValueError:
    return ValueError(f"malformed portfolio report: {why}")


def recount_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Derive every verdict, repeat flag, count and denominator from the saved slot rows alone.

    Nothing stored is trusted except the rows' IDENTITIES and measured outcomes, and the alias map
    that joined them. From those the recount derives, independently of :func:`measured_portfolio`,
    each row's normalised identity, repeat membership (over the prior non-empty normalised
    identities, in slot order) and status; then all eleven counts and all six denominators. A stored
    value that differs is listed in ``mismatches``. Because the status is derived from the outcomes,
    editing a status AND the count that would mask it is still caught, as is editing a repeat flag
    together with the repeat count, an alias, or an empty slot.

    A report that is not this schema (wrong version, missing parts, outcomes that are not
    ``True``/``False``/``None``) raises ``ValueError``: there is nothing to compare.

    This is a consistency check over the saved table. That the outcomes themselves are the assay
    table's is established against the frozen inputs, by :func:`recount_from_inputs`.
    """
    if not isinstance(report, Mapping) or report.get("schema") != REPORT_SCHEMA:
        raise _malformed(f"expected schema {REPORT_SCHEMA!r}, got "
                         f"{report.get('schema') if isinstance(report, Mapping) else type(report).__name__!r}")
    for key in ("slots", "counts", "denominators", "joins"):
        if key not in report:
            raise _malformed(f"{key!r} is missing")
    rows, counts, denominators = report["slots"], report["counts"], report["denominators"]
    aliases = (report["joins"] or {}).get("aliases_applied") if isinstance(report["joins"], Mapping) else None
    if not isinstance(rows, list) or not isinstance(counts, Mapping) or not isinstance(denominators, Mapping) \
            or not isinstance(aliases, Mapping):
        raise _malformed("slots must be a list, counts and denominators mappings, and joins.aliases_applied a mapping")
    try:
        aliases = _normalise_aliases(aliases)               # the writer's own validator: no list values, chains or empty names
    except ValueError as error:
        raise _malformed(f"joins.aliases_applied: {error}") from None
    missing = [key for key in COUNT_KEYS if not isinstance(counts.get(key), int) or isinstance(counts.get(key), bool)]
    if missing:
        raise _malformed(f"counts {missing} are missing or not integers")

    mismatches: list[dict[str, Any]] = []

    def note(where, field, stored, derived):
        mismatches.append({"where": where, "field": field, "stored": stored, "derived": derived})

    seen: set[str] = set()
    derived_rows: list[dict[str, Any]] = []
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping) or any(key not in row for key in _ROW_KEYS):
            raise _malformed(f"slot {position} lacks one of {_ROW_KEYS}")
        for outcome in ("requested", "downstream"):
            if not _is_outcome(row[outcome]):
                raise _malformed(f"slot {position} {outcome} is {row[outcome]!r}, not True, False or None")
        if row["slot"] != position:
            note(f"slot {position}", "slot", row["slot"], position)
        booked, identity = row["booked"], row["identity"]
        if booked is EMPTY_SLOT:
            expected = {"identity": None, "status": "empty", "repeat": False,
                        "requested": None, "downstream": None}
            for field, value in expected.items():
                if row[field] != value:
                    note(f"slot {position}", field, row[field], value)
            derived_rows.append({**expected, "booked": None})
            continue
        if not isinstance(booked, str) or not booked:
            raise _malformed(f"slot {position} books {booked!r}, which is not an identity or an empty slot")
        canonical = aliases.get(booked, booked)
        if identity != canonical:
            note(f"slot {position}", "identity", identity, canonical)
        repeat = canonical in seen
        seen.add(canonical)
        requested, downstream = row["requested"], row["downstream"]
        if requested is False or downstream is False:
            status = "confirmed_miss"
        elif requested is None or downstream is None:
            status = "unresolved"
        else:
            status = "joint_hit"
        if row["status"] != status:
            note(f"slot {position}", "status", row["status"], status)
        if row["repeat"] != repeat:
            note(f"slot {position}", "repeat", row["repeat"], repeat)
        derived_rows.append({"booked": booked, "identity": canonical, "status": status, "repeat": repeat,
                             "requested": requested, "downstream": downstream})

    nonempty = [row for row in derived_rows if row["status"] != "empty"]
    joint = {row["identity"] for row in nonempty if row["status"] == "joint_hit"}
    unresolved = {row["identity"] for row in nonempty if row["status"] == "unresolved"}
    count_of = lambda wanted: sum(1 for row in derived_rows if row["status"] == wanted)  # noqa: E731
    recomputed = {
        "slots": len(derived_rows),
        "requested_hits": sum(1 for row in nonempty if row["requested"] is True),
        "joint_hits": count_of("joint_hit"), "confirmed_misses": count_of("confirmed_miss"),
        "unresolved": count_of("unresolved"), "unfilled": count_of("empty"),
        "repeat_bookings": sum(1 for row in nonempty if row["repeat"]),
        "distinct_joint_hits": len(joint), "unresolved_distinct": len(unresolved),
    }
    recomputed["possible_joint_hits"] = recomputed["joint_hits"] + recomputed["unresolved"]
    recomputed["possible_distinct_joint_hits"] = len(joint | unresolved)
    for key in COUNT_KEYS:
        if counts[key] != recomputed[key]:
            note("counts", key, counts[key], recomputed[key])
    expected_denominators = {
        "slots": recomputed["slots"],
        "requested_hits": f"{recomputed['requested_hits']}/{recomputed['slots']}",
        "joint_hits": f"{recomputed['joint_hits']}/{recomputed['slots']}",
        "distinct_booked": len({row["identity"] for row in nonempty}),
        "distinct_joint_range": [recomputed["distinct_joint_hits"], recomputed["possible_distinct_joint_hits"]],
        "slot_upper_bound": recomputed["possible_joint_hits"],
    }
    for key, value in expected_denominators.items():
        stored = denominators.get(key)
        if stored != value:
            note("denominators", key, stored, value)
    return {"matches": not mismatches, "recomputed": recomputed,
            "recomputed_denominators": expected_denominators, "mismatches": mismatches}


# ---------------------------------------------------------------------------
# the integration boundary: frozen bookings in, report out
# ---------------------------------------------------------------------------

def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _frozen_slots(bookings) -> list:
    slots = _ordered_bookings(bookings)
    for entry in slots:
        if entry is not EMPTY_SLOT and not (isinstance(entry, str) and entry):
            raise ValueError("A booked candidate needs a nonempty identity")
    return slots


def build_frozen_bookings(request: str, bookings: Sequence[str | None], *,
                          provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The digest-bound booking artifact, built in memory and written nowhere.

    Split out of :func:`freeze_bookings` so a caller that must publish SEVERAL artifacts as one unit can build and check all of
    them before the first byte is written. Takes no assay outcome."""
    if not isinstance(request, str) or not request:
        raise ValueError("A booking artifact names its request")
    slots = _frozen_slots(bookings)
    body = {"schema": BOOKINGS_SCHEMA, "request": request, "slots": len(slots), "bookings": slots,
            "provenance": strict_json_loads(json.dumps(dict(provenance or {}), allow_nan=False))}
    return {**body, "sha256": _digest(body)}


def freeze_bookings(path: str | Path, request: str, bookings: Sequence[str | None], *,
                    provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write the ordered booking list as an immutable, digest-bound artifact and return it.

    This is the moment the list becomes frozen. It takes NO assay outcomes: they stay on the
    evaluation side until :func:`report_frozen_bookings` reads this file back. ``provenance`` is
    free-form JSON (the model digest, the scorer-call budget, the eligible-ID digest) and is covered
    by the digest. An existing file with different content is refused, never replaced.
    """
    artifact = build_frozen_bookings(request, bookings, provenance=provenance)
    save_json(path, artifact)
    return artifact


def _reject_constant(token: str):
    raise ValueError(f"the JSON constant {token} is not a finite number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"the JSON number {text} does not fit a finite float64")
    return value


def _no_repeated_keys(pairs):
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"the JSON object repeats the key {key!r}; the last value would silently win")
        seen[key] = value
    return seen


def strict_json_loads(text: str) -> Any:
    """Parse JSON that must be finite and unambiguous: no NaN or Infinity, no float64 overflow
    (``1e400``), and no object with a repeated key."""
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float,
                      object_pairs_hook=_no_repeated_keys)


_TOP_LEVEL = {"array": list, "object": dict}


def read_json_document(path: str | Path, *, expect: str, what: str) -> Any:
    """Read one JSON file whose top level must be an ``expect`` (``"array"`` or ``"object"``).

    Every refusal is a ``ValueError`` (a missing or unreadable file stays an ``OSError``) that names
    ``what`` was being read, so a caller can report it without a traceback."""
    try:
        document = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except RecursionError:
        raise ValueError(f"{what} is nested too deeply to be a booking or assay document") from None
    except ValueError as error:                                    # includes JSONDecodeError
        raise ValueError(f"{what} is not strict JSON ({error})") from None
    if not isinstance(document, _TOP_LEVEL[expect]):
        raise ValueError(f"{what} must be a JSON {expect}, not {_json_type(document)}")
    return document


def _json_type(value: Any) -> str:
    return ("null" if value is None else "boolean" if isinstance(value, bool)
            else "number" if isinstance(value, (int, float)) else "string" if isinstance(value, str)
            else "array" if isinstance(value, list) else "object")


def load_frozen_bookings(path: str | Path) -> dict[str, Any]:
    """Read a booking artifact, refusing anything whose digest or shape is not what was frozen.

    The shape is checked after the digest and does not trust it: a file whose hash is correct for
    ill-typed content (a boolean slot count, a request that is not text) is still refused."""
    artifact = read_json_document(path, expect="object", what="the booking artifact")
    if artifact.get("schema") != BOOKINGS_SCHEMA:
        raise ValueError(f"unexpected booking artifact schema {artifact.get('schema')!r}")
    body = {key: value for key, value in artifact.items() if key != "sha256"}
    if set(body) != {"schema", "request", "slots", "bookings", "provenance"}:
        raise ValueError(f"booking artifact fields are {sorted(body)}; it is not what freeze_bookings writes")
    if artifact.get("sha256") != _digest(body):
        raise ValueError("the booking artifact does not match its recorded digest; it was edited after "
                         "it was frozen")
    if not (isinstance(artifact["request"], str) and artifact["request"]):
        raise ValueError("the booking artifact must name its request as nonempty text")
    if not isinstance(artifact["bookings"], list):
        raise ValueError("the booking artifact's bookings must be an array of slots")
    if not isinstance(artifact["provenance"], dict):
        raise ValueError("the booking artifact's provenance must be an object")
    slots = artifact["slots"]
    if type(slots) is not int or slots < 0 or slots != len(artifact["bookings"]):
        raise ValueError(f"the booking artifact's slot count {slots!r} is not the nonnegative integer "
                         f"{len(artifact['bookings'])} that its bookings array holds")
    _frozen_slots(artifact["bookings"])
    return artifact


def _plain_assays(assays: Mapping[str, Any]) -> dict[str, list]:
    return {key: [[None if v is None else bool(v) for v in pair] for pair in _as_replicates(raw)]
            for key, raw in assays.items()}


#: The report inputs that a deferred loader may supply beside the assay table.
INPUT_OPTIONS = ("aliases", "aggregation", "raw_values", "units", "off_panel_predictions", "evaluation_column")
#: What a deferred loader returns: the assay mapping and a mapping of the options above.
InputLoader = Callable[[], "tuple[Mapping[str, Any], Mapping[str, Any]]"]


def _require_assay_table(table) -> Mapping:
    """The held-back table maps identity to outcomes. ``{}`` is a valid (empty) table; ``[]``, a string or a number is not."""
    if not isinstance(table, Mapping):
        raise ValueError(f"the assay table must be a mapping of identity to outcomes, got {type(table).__name__}")
    return table


def _resolve_inputs(assays, options: Mapping[str, Any], load_inputs: InputLoader | None):
    """Direct inputs, or the result of ONE call to the deferred loader (never both)."""
    if load_inputs is None:
        if assays is None:
            raise ValueError("report the bookings against an assay table, or give a deferred input loader")
        return _require_assay_table(assays), dict(options)
    given = sorted(name for name, value in options.items() if value is not None)
    if assays is not None or given:
        raise ValueError("give the assay table and report options directly, or a deferred loader "
                         f"for them, not both (also given: {['assays'] * (assays is not None) + given})")
    loaded = load_inputs()
    if not (isinstance(loaded, tuple) and len(loaded) == 2 and isinstance(loaded[1], Mapping)):
        raise ValueError("a deferred input loader returns (assay table, options mapping)")
    table, supplied = loaded
    unknown = sorted(set(supplied) - set(INPUT_OPTIONS), key=repr)       # keys of any type: ``sorted`` must not be what fails
    if unknown:
        raise ValueError(f"a deferred input loader supplied unknown report inputs {unknown}; "
                         f"they are {list(INPUT_OPTIONS)}")
    if table is None:
        raise ValueError("a deferred input loader must supply the assay table")
    return _require_assay_table(table), {name: supplied.get(name) for name in INPUT_OPTIONS}


def report_frozen_bookings(
    bookings_path: str | Path,
    assays: Mapping[str, Any] | None = None,
    *,
    aliases: Mapping[str, str] | None = None,
    aggregation: str | None = None,
    raw_values: Mapping[str, Mapping[str, Any]] | None = None,
    units: Mapping[str, str] | None = None,
    off_panel_predictions: Mapping[str, float] | None = None,
    evaluation_column: str | None = None,
    output: str | Path | None = None,
    load_inputs: InputLoader | None = None,
) -> dict[str, Any]:
    """The experiment's reporting entry point: a frozen booking artifact plus the held-back assays.

    The artifact is read and verified FIRST, and only then is the assay table touched, so no outcome
    is read before the list is frozen and nothing here can reorder it. The report records the
    digest of the booking artifact and of the assay table it was joined to, so the numbers are
    attributable to those two frozen inputs and can be re-derived from them
    (:func:`recount_from_inputs`). ``output`` writes the report (an existing different one is refused).

    The assay table and the report inputs come either directly (``assays`` and the options) or from
    ``load_inputs``, a zero-argument callable returning ``(assay table, options)`` that is called
    exactly once, and only after the booking artifact has been validated. A caller that has to OPEN
    files for those inputs passes the loader so that a bad freeze is refused before any is opened.
    """
    artifact = load_frozen_bookings(bookings_path)
    assays, options = _resolve_inputs(
        assays, {"aliases": aliases, "aggregation": aggregation, "raw_values": raw_values, "units": units,
                 "off_panel_predictions": off_panel_predictions, "evaluation_column": evaluation_column}, load_inputs)
    report = portfolio_report(artifact["request"], artifact["bookings"], assays, **options)
    report["inputs"] = {"bookings_sha256": artifact["sha256"], "bookings_slots": artifact["slots"],
                        "assay_table_sha256": _digest(_plain_assays(assays))}
    report = strict_json_loads(json.dumps(report, allow_nan=False))      # the exact form a reader will see
    if output is not None:
        save_portfolio_report(output, report)
    return report


def _comparable(report: Mapping[str, Any]) -> dict[str, str]:
    """One sorted-key JSON text per top-level section, so a recount compares what a reader would read.

    ``==`` on Python values equates ``False`` with ``0`` and ``True`` with ``1`` and cannot tell an absent key from a
    ``null`` one once ``.get`` is used; the text can (``"null"`` is a string, an absent key has none). The two join
    diagnostics that list assay rows follow the INPUT's iteration order, which is not information about the
    measurements, so they are put in canonical order on both sides (booking slot order is never touched)."""
    sections = {}
    for key, value in report.items():
        if key == "joins" and isinstance(value, Mapping):
            value = {**value}
            for name in ("merged_rows", "ambiguous"):
                if isinstance(value.get(name), list):
                    value[name] = sorted(
                        ({**row, "assay_keys": sorted(row["assay_keys"])}
                         if isinstance(row, Mapping) and isinstance(row.get("assay_keys"), list)
                         and all(isinstance(key, str) for key in row["assay_keys"]) else row
                         for row in value[name]),
                        key=lambda row: json.dumps(row, sort_keys=True, allow_nan=False))
        sections[key] = json.dumps(value, sort_keys=True, allow_nan=False)
    return sections


def recount_from_inputs(report: Mapping[str, Any], bookings_path: str | Path,
                        assays: Mapping[str, Any] | None = None, *,
                        load_inputs: InputLoader | None = None, **options: Any) -> dict[str, Any]:
    """Re-derive the report from its frozen inputs and say which parts of the saved one differ.

    Stronger than :func:`recount_report`, which can only check a table against itself: a report whose
    outcomes were edited consistently (a 0/1 turned into 1/1 with its counts and denominators) agrees
    with itself and not with the assay table it claims to come from. ``load_inputs`` defers opening
    the inputs until the booking artifact has been validated (see :func:`report_frozen_bookings`).
    """
    if not isinstance(report, Mapping):
        raise _malformed("a report is a JSON object")
    # ``report_frozen_bookings`` also takes ``output=``: forwarded blindly, a recount would WRITE a report. Only the
    # report inputs pass, and anything else is refused before the loader runs or a file is touched.
    stray = sorted(set(options) - set(INPUT_OPTIONS))
    if stray:
        raise ValueError(f"a recount forwards only the report inputs {list(INPUT_OPTIONS)}; refused {stray}")
    fresh = _comparable(report_frozen_bookings(bookings_path, assays, load_inputs=load_inputs, **options))
    stored = _comparable(strict_json_loads(json.dumps(dict(report), allow_nan=False)))
    differing = sorted(key for key in set(fresh) | set(stored) if stored.get(key) != fresh.get(key))
    return {"matches": not differing, "differs": differing}


def save_portfolio_report(path: str | Path, report: Mapping[str, Any]) -> None:
    """Write the report as stable JSON, refusing to replace a different file at the same path."""
    save_json(path, dict(report))


def load_portfolio_report(path: str | Path) -> dict[str, Any]:
    report = read_json_document(path, expect="object", what="the saved portfolio report")
    if report.get("schema") != REPORT_SCHEMA:
        raise ValueError(f"unexpected portfolio report schema {report.get('schema')!r}")
    return report
