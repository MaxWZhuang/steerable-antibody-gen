#!/usr/bin/env python
"""Attach order-averaged evidence and a weighted decision score to generated rows.

What this is for
----------------
``scripts/hcdr3_infill.py`` emits candidates carrying ``log_probability`` /
``mean_log_probability`` (single-path scores) and an optional
``compatibility_score``. Those two quantities answer different questions and are
not on a common scale, and the path scores are explicitly NOT poolable across the
``infill`` and ``guided_infill`` samplers.

This script adds the two things needed to rank candidates that came from
different samplers:

1. ``evidence`` (``E-hat``), the order-averaged path log-likelihood from
   ``smallAntibodyGen.infill.evidence`` — sampler-independent by construction,
   with its Monte-Carlo standard error, so a rank difference smaller than the
   error is visibly not a real difference.
2. ``decision_score``, an explicit weighted combination
   ``w_M * compatibility + w_E * (E-hat / L)``.

Two deliberate refusals
-----------------------
- **The weights are yours, not the script's.** There is no default that pretends
  to be calibrated. ``--w-match`` and ``--w-evidence`` must be passed, and both
  are recorded in every output row.
- **Omitted terms are MARKED, never silently dropped.** A row whose
  ``compatibility_score`` is null gets ``decision_score: null`` and
  ``decision_score_omitted: ["compatibility"]`` rather than a score computed from
  the remaining term — a partially-computed score that looks complete is worse
  than no score.

The tension worth watching
--------------------------
Evidence rewards TYPICALITY. The compatibility judge rewards predicted binding.
Ranking by evidence can therefore demote exactly the unusual candidates steering
exists to find. ``--report-demotion K`` quantifies how far the rankings disagree
(see ``demotion_report``): per record, the share of the top-K candidates by
``compatibility_score`` that are missing from the top-K by raw total evidence, by
per-residue evidence (E/L) and by ``decision_score``. It is a ranking-disagreement
diagnostic, NOT a measurement of affinity or of what steering would lose: neither
ranking is validated against experiment here. Every scored row carries
``evidence_length`` (L, the normalized candidate length) so E/L can be recomputed.

Output safety
-------------
``--output`` may not be ``--candidates``, ``--checkpoint`` or ``--data-path``
(refused before anything is loaded and again before the replace). Rows are staged
in a uniquely named sibling file and swapped in only after every row serialized,
so a failed run leaves the previous output and every input untouched.

Usage::

    python scripts/score_candidates.py \\
        --candidates outputs/candidates.jsonl \\
        --checkpoint checkpoints/mlm_antigen_hcdr3_infill/best.pt \\
        --data-path data/processed/antibody_antigen.jsonl.gz \\
        --split val --num-orders 8 --w-match 1.0 --w-evidence 0.5 \\
        --output outputs/candidates_scored.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for path in (SRC_ROOT, SCRIPTS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from smallAntibodyGen.data.MLMCollator import OASSequenceDataset  # noqa: E402
from smallAntibodyGen.infill import evidence as ev  # noqa: E402

from hcdr3_infill import (  # noqa: E402
    build_infiller,
    build_tokenizer,
    choose_device,
    load_dual_stream_model,
    refuse_output_alias,
)

# Rankings compared against the compatibility judge by ``demotion_report``, and the
# row fields a record needs before ANY of them can be formed (the judge's own first).
DEMOTION_RANKINGS = ("raw_total_evidence", "per_residue_evidence", "decision_score")
DEMOTION_FIELDS = ("compatibility_score", "evidence", "evidence_length", "decision_score")


def content_seed(record_id: str, candidate: str) -> int:
    """
    Deterministic order-sampling seed derived from CONTENT, not list position.

    Two identical candidates must receive identical orders and therefore tie
    exactly on evidence. Seeding by index would inject Monte-Carlo noise into
    precisely the rank comparisons this script exists to report.
    """
    digest = hashlib.sha1(f"{record_id}\x00{candidate}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % (2**31)


def decision_score(
    *,
    compatibility: float | None,
    evidence_value: float,
    length: int,
    w_match: float,
    w_evidence: float,
) -> tuple[float | None, list[str]]:
    """
    Weighted decision score, with omitted terms named rather than dropped.

    Evidence is divided by ``length`` so the term is per-position and therefore
    comparable across candidates of different HCDR3 lengths -- the same reason
    ``mean_log_probability`` exists alongside ``log_probability``.
    """
    omitted: list[str] = []
    if compatibility is None:
        omitted.append("compatibility")
    if length <= 0:
        omitted.append("evidence")
    if omitted:
        return None, omitted
    return (
        w_match * float(compatibility) + w_evidence * (evidence_value / length),
        [],
    )


def load_candidates(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_scored_rows(
    rows: Sequence[dict[str, Any]],
    output: Path,
    inputs: dict[str, str | Path | None],
) -> None:
    """
    Publish ``rows`` as JSONL at ``output`` through an exclusively owned stage file.

    ``tempfile.mkstemp`` creates the stage next to ``output`` under a name no other
    process or earlier run can hold, so cleanup can only ever delete this call's
    own file. The previous ``output`` is replaced only after every row serialized,
    the stage closed, and ``output`` was re-checked against ``inputs``. Any failure
    removes the stage and leaves the previous ``output`` and every input untouched.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, stage = tempfile.mkstemp(dir=output.parent, prefix=output.name + ".", suffix=".tmp")
    stage_path = Path(stage)
    try:
        try:
            handle = os.fdopen(fd, "wt", encoding="utf-8")
        except BaseException:
            os.close(fd)  # fdopen did not take ownership of the descriptor
            raise
        with handle:
            for row in rows:
                # allow_nan=False is the backstop: a NaN that escaped the sanitizer
                # would otherwise be written as the non-standard literal `NaN`.
                handle.write(json.dumps(ev.to_json_safe(row), allow_nan=False) + "\n")
        refuse_output_alias(output, inputs, output_label="--output")
        os.replace(stage_path, output)
    except BaseException:
        stage_path.unlink(missing_ok=True)
        raise


def _finite_number(value: Any) -> tuple[float | None, str | None]:
    """``(number, None)`` for a finite number, else ``(None, "missing"|"nonnumeric"|"nonfinite")``."""
    if value is None:
        return None, "missing"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "nonnumeric"
    if not math.isfinite(number):
        return None, "nonfinite"
    return number, None


def _record_columns(
    group: Sequence[dict[str, Any]],
) -> tuple[dict[str, list[float]] | None, str | None]:
    """
    One record's ``DEMOTION_FIELDS`` columns, one finite float per row, validated ONCE.

    Returns ``(columns, None)``, or ``(None, reason)`` naming the first field (in
    ``DEMOTION_FIELDS`` order) that is missing or not finite in some row, or a
    non-positive ``evidence_length``. One bad value makes the WHOLE record unavailable
    for EVERY ranking: dropping the row would change n and the top-k, and letting a
    ranking skip the record alone would make the rankings' means cover different
    records, so their differences would conflate record selection with scores.
    """
    columns: dict[str, list[float]] = {}
    for field in DEMOTION_FIELDS:
        column: list[float] = []
        for row in group:
            number, why = _finite_number(row.get(field))
            if why is not None:
                return None, f"{field}_{why}"
            column.append(number)
        columns[field] = column
    if min(columns["evidence_length"]) <= 0:
        return None, "evidence_length_not_positive"
    return columns, None


def demotion_report(scored_rows: Sequence[dict[str, Any]], k: int) -> list[str]:
    """
    Pure text of the ``--report-demotion`` diagnostic, built before anything is published.

    Per record (rows grouped by ``record_id`` in file order) and per comparator
    ranking -- raw total evidence ``E``, per-residue evidence ``E / evidence_length``
    and ``decision_score`` -- this reports ``ev.demotion_rate_for_record``: the share
    of the top-``k`` candidates by ``compatibility_score`` that are not in the
    top-``k`` by the comparator, over ALL the record's candidates and the same
    stable tie rule on both sides. Each line also gives n, the effective k, the
    candidate-length range and the cutoff tie-group sizes.

    All three rankings cover the SAME records: a record with any missing or non-finite
    required value (or a non-positive length) is unavailable for all of them, with one
    shared reason. The totals are equal-record means over those compared records:
    each counts once, INCLUDING records with n <= k, which cannot demote by
    construction (their number is printed). Disagreement between rankings is not
    measured affinity.
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        grouped[str(row.get("record_id"))].append(row)

    fractions: dict[str, list[float]] = {name: [] for name in DEMOTION_RANKINGS}
    unavailable: Counter[str] = Counter()
    at_most_k = 0
    lines: list[str] = []
    for record_id, group in grouped.items():
        n = len(group)
        lengths = [r["evidence_length"] for r in group if isinstance(r.get("evidence_length"), int)]
        length_range = f"{min(lengths)}-{max(lengths)}" if lengths else "unknown"
        parts = [f"n={n} effective_k={min(k, n)} hcdr3_length={length_range}"]
        columns, reason = _record_columns(group)
        if reason is not None:
            unavailable[reason] += 1
            parts.extend(f"{name}: unavailable ({reason})" for name in DEMOTION_RANKINGS)
        else:
            at_most_k += n <= k
            rankings = {
                "raw_total_evidence": columns["evidence"],
                "per_residue_evidence": [
                    e / length for e, length in zip(columns["evidence"], columns["evidence_length"])
                ],
                "decision_score": columns["decision_score"],
            }
            for name, other in rankings.items():
                fraction, judge_ties, other_ties = ev.demotion_rate_for_record(
                    columns["compatibility_score"], other, k
                )
                fractions[name].append(fraction)
                parts.append(
                    f"{name}: demotion={fraction:.2%} judge_cutoff_ties={judge_ties} "
                    f"cutoff_ties={other_ties}"
                )
        lines.append(f"[demotion] {record_id}: " + " | ".join(parts))

    compared = len(grouped) - sum(unavailable.values())
    reasons = ", ".join(f"{r}={c}" for r, c in sorted(unavailable.items())) or "none"
    for name in DEMOTION_RANKINGS:
        mean = f"{sum(fractions[name]) / compared:.2%}" if compared else "n/a"
        lines.append(
            f"[demotion] {name}: top-{k} equal-record mean demotion={mean} "
            f"(records total={len(grouped)} compared={compared} "
            f"unavailable={sum(unavailable.values())} [{reasons}]; "
            f"{at_most_k} compared with n<=k count as 0%)"
        )
    lines.extend(
        [
            "[demotion] note: raw total evidence sums over HCDR3 positions, so at similar "
            "per-residue likelihood it can favor shorter candidates and confounds length with "
            "typicality; per_residue_evidence divides by length.",
            "[demotion] note: tied scores rank by input order within a record, so tie-heavy "
            "results depend on file order. cutoff_ties is the size of the group sharing the top-k "
            "cutoff score; that group can lie wholly inside the top-k and is not necessarily split.",
            "[demotion] note: demotion is disagreement between two rankings, not measured "
            "affinity or binding.",
        ]
    )
    return lines


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--data-path", required=True, type=str)
    parser.add_argument("--split", default="val", type=str)
    parser.add_argument("--num-orders", type=int, default=8)
    parser.add_argument("--w-match", type=float, required=True)
    parser.add_argument("--w-evidence", type=float, required=True)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument(
        "--report-demotion",
        type=int,
        default=0,
        help="If > 0, also report, per record, how many of the top-k candidates by "
        "compatibility_score are missing from the top-k by raw evidence, per-residue "
        "evidence and decision_score (0 disables). A ranking-disagreement diagnostic, "
        "not a measure of affinity; see demotion_report.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.num_orders <= 0:
        parser.error("--num-orders must be > 0")
    if args.report_demotion < 0:
        parser.error("--report-demotion must be >= 0")

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        parser.error(f"--candidates does not exist: {candidates_path}")
    # Before anything is loaded: the output is replaced at the end, so it may not be a
    # file this run reads (write_scored_rows checks again right before the replace).
    inputs = {
        "--candidates": args.candidates,
        "--checkpoint": args.checkpoint,
        "--data-path": args.data_path,
    }
    refuse_output_alias(args.output, inputs, output_label="--output")

    device = choose_device(args.device)
    tokenizer = build_tokenizer()
    model, cfg = load_dual_stream_model(
        Path(args.checkpoint), data_path=args.data_path, device=device
    )
    infiller = build_infiller(model, tokenizer, cfg, device)

    dataset = OASSequenceDataset(args.data_path, split=args.split)
    by_id = {r.record_id: r for r in dataset.records}

    rows = load_candidates(candidates_path)
    scored: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        record = by_id.get(row.get("record_id"))
        candidate = row.get("generated_hcdr3") or ""
        if record is None or not candidate:
            skipped += 1
            print(
                f"[warn] skipping row with record_id={row.get('record_id')!r}: "
                "record not found in split or empty candidate",
                file=sys.stderr,
            )
            continue
        estimate = ev.estimate_evidence(
            infiller,
            record,
            candidate,
            num_orders=args.num_orders,
            seed=content_seed(str(row.get("record_id")), candidate),
        )
        score, omitted = decision_score(
            compatibility=row.get("compatibility_score"),
            evidence_value=estimate.evidence,
            length=estimate.length,
            w_match=args.w_match,
            w_evidence=args.w_evidence,
        )
        enriched = dict(row)
        enriched.update(
            {
                "evidence": estimate.evidence,
                "evidence_se": estimate.evidence_se,
                "evidence_orders": estimate.num_orders,
                "evidence_length": estimate.length,
                "evidence_half_delta": estimate.half_delta,
                "evidence_half_within_2se": estimate.half_within_2se,
                "decision_score": score,
                "decision_score_omitted": omitted,
                "w_match": args.w_match,
                "w_evidence": args.w_evidence,
            }
        )
        scored.append(enriched)

    if not scored:
        raise SystemExit(
            f"no candidate rows were scored ({skipped} skipped); check --candidates "
            "and --split"
        )

    out = Path(args.output)
    # Built before publishing, so a diagnostic failure cannot follow a written file.
    report = demotion_report(scored, args.report_demotion) if args.report_demotion > 0 else []
    write_scored_rows(scored, out, inputs)
    print(f"[score] wrote {len(scored)} rows to {out} ({skipped} skipped)")
    for line in report:
        print(line)


if __name__ == "__main__":
    main()
