#!/usr/bin/env python
"""Freeze a booked batch, report it against held-back assays, and recount a saved report.

Three subcommands, in the order the experiment uses them. The order is the point: the ordered booking
list is written and frozen BEFORE any assay outcome is read, and the report is joined to it afterwards.

    report_portfolio.py freeze --request A --bookings list.json --output frozen_A.json
    report_portfolio.py report --bookings frozen_A.json --assays assays.json --aggregation all_pass \\
                               --output report_A.json
    report_portfolio.py recount --report report_A.json [--bookings frozen_A.json --assays assays.json]

``list.json`` is a JSON array of candidate identities with ``null`` for an explicitly empty slot.
``assays.json`` maps an identity to ``[requested passes, downstream passes]`` (each ``true``, ``false`` or
``null`` for unmeasured), or to a list of such pairs for replicate measurements (which needs
``--aggregation``). ``--aliases`` maps an alias to its canonical identity; ``--raw`` and ``--units`` carry
the measured values and their units beside the verdicts.

``recount`` always checks the saved report against its own slot rows. With ``--bookings`` and
``--assays`` it also re-derives the report from the frozen inputs, which catches an outcome that was
edited consistently throughout. ``--aliases``, ``--aggregation``, ``--raw``, ``--units``, ``--off-panel`` and
``--evaluation-column`` only apply when rebuilding, so a table-only recount refuses them.

The frozen booking artifact is validated BEFORE any assay or report-input file is opened: those files
are read by a loader that ``report_frozen_bookings`` calls once, after the artifact has been checked.
Every input is strict JSON (no NaN, Infinity or ``1e400``, no repeated key) with the top level named
above. Exit status: 0 when everything holds, 2 when a check fails or an input is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smallAntibodyGen.evaluation import portfolio  # noqa: E402


def _read(path, expect, what):
    """The CLI's one file-read boundary: strict JSON whose top level is an ``expect`` array or object."""
    return portfolio.read_json_document(path, expect=expect, what=what)


def build_parser():
    parser = argparse.ArgumentParser(prog="report_portfolio.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    freeze = commands.add_parser("freeze", help="write the ordered booking list as a frozen artifact")
    freeze.add_argument("--request", required=True, help="the request this list was booked under")
    freeze.add_argument("--bookings", required=True, help="JSON array of identities (null = empty slot)")
    freeze.add_argument("--provenance", default=None, help="optional JSON object recorded with the list")
    freeze.add_argument("--output", required=True)

    def inputs(command):
        command.add_argument("--bookings", required=True, help="the frozen booking artifact")
        command.add_argument("--assays", required=True, help="the held-back assay table (JSON)")
        command.add_argument("--aliases", default=None)
        command.add_argument("--aggregation", default=None, choices=portfolio.AGGREGATIONS)
        command.add_argument("--raw", default=None, help="measured values per identity (JSON)")
        command.add_argument("--units", default=None, help="unit per raw field (JSON; null for a class)")
        command.add_argument("--off-panel", default=None, help="predictions for unmeasured candidates")
        command.add_argument("--evaluation-column", default=None,
                             help="the assay column this report is judged on, recorded in the report (a recount must be given the trusted one)")

    report = commands.add_parser("report", help="join a frozen booking list to the assay table")
    inputs(report)
    report.add_argument("--output", required=True)

    recount = commands.add_parser("recount", help="check a saved report against its rows and its inputs")
    recount.add_argument("--report", required=True)
    recount.add_argument("--bookings", default=None)
    recount.add_argument("--assays", default=None)
    recount.add_argument("--aliases", default=None)
    recount.add_argument("--aggregation", default=None, choices=portfolio.AGGREGATIONS)
    recount.add_argument("--raw", default=None)
    recount.add_argument("--units", default=None)
    recount.add_argument("--off-panel", default=None)
    recount.add_argument("--evaluation-column", default=None)
    return parser


#: The optional report inputs: attribute, flag, report-input name.
_OPTION_FILES = (("aliases", "--aliases", "aliases"), ("raw", "--raw", "raw_values"),
                 ("units", "--units", "units"), ("off_panel", "--off-panel", "off_panel_predictions"))


def _loader(args):
    """Open the assay table and every optional input, in that order, when -- and only when -- called.

    The shared reporting function calls this exactly once, after it has validated the frozen booking
    artifact, so a bad freeze is refused before any of these files is opened."""
    def load():
        assays = _read(args.assays, "object", "the assay table")
        options = {"aggregation": args.aggregation, "evaluation_column": args.evaluation_column}
        for attribute, flag, name in _OPTION_FILES:
            path = getattr(args, attribute)
            options[name] = None if path is None else _read(path, "object", f"the {flag} file")
        return assays, options
    return load


def _check_recount_arguments(args):
    """Refuse a half-specified or option-bearing table-only recount before reading anything."""
    if (args.bookings is None) != (args.assays is None):
        raise ValueError("re-deriving a report needs both --bookings and --assays")
    if args.bookings is None:
        stray = [flag for attribute, flag, _ in _OPTION_FILES if getattr(args, attribute) is not None]
        stray += ["--aggregation"] * (args.aggregation is not None) + ["--evaluation-column"] * (args.evaluation_column is not None)
        if stray:
            raise ValueError(f"{', '.join(stray)} only apply when re-deriving a report; "
                             "give --bookings and --assays too, or drop them for a table-only recount")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "freeze":
            provenance = None if args.provenance is None else _read(args.provenance, "object", "the provenance file")
            artifact = portfolio.freeze_bookings(
                args.output, args.request, _read(args.bookings, "array", "the booking list"),
                provenance=provenance)
            print(f"froze {artifact['slots']} slots for request {artifact['request']!r}: "
                  f"sha256 {artifact['sha256']}")
            return 0
        if args.command == "report":
            report = portfolio.report_frozen_bookings(args.bookings, output=args.output,
                                                      load_inputs=_loader(args))
            print(json.dumps({"counts": report["counts"], "denominators": report["denominators"]},
                             sort_keys=True, allow_nan=False))
            return 0
        _check_recount_arguments(args)
        report = portfolio.load_portfolio_report(args.report)
        verdict = {"table": portfolio.recount_report(report)}
        ok = verdict["table"]["matches"]
        if args.bookings is not None:
            verdict["inputs"] = portfolio.recount_from_inputs(report, args.bookings, load_inputs=_loader(args))
            ok = ok and verdict["inputs"]["matches"]
        print(json.dumps({"matches": ok, **verdict}, sort_keys=True, indent=2, allow_nan=False))
        return 0 if ok else 2
    except (ValueError, FileExistsError, OSError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
