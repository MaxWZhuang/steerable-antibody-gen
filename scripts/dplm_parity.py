#!/usr/bin/env python
"""DPLM forward-parity harness (FIX-09): prespecify a tolerance, or self-test the machinery on CPU.

    dplm_parity.py prespecify --output spec.json --checkpoint-revision R --tokenizer-revision R \\
        --implementation NAME --reference-name N --reference-implementation I --reference-revision R \\
        --backend torch-cpu --dtype fp32 --device cpu --token-layout single_eos --tol-hidden 1e-4 --tol-logits 1e-3 \\
        --rationale "why these tolerances, written before any result is seen"
    dplm_parity.py selftest

``selftest`` builds a tiny RANDOM encoder and an in-process surrogate reference. It proves the harness
detects a changed token-dropout numerator and passes a faithful copy. It says NOTHING about any
pretrained backbone: an authoritative record needs owner-authorised pinned weights and an independent
reference (docs/DPLM_650M_PARITY_RUNBOOK.md). Exit status: 0 on success, 2 on a refusal or a failed check.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smallAntibodyGen.experiments import her2_routes_serial as serial  # noqa: E402
from smallAntibodyGen.models import dplm_policy as dplm  # noqa: E402
from smallAntibodyGen.policies import parity  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(prog="dplm_parity.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    spec = commands.add_parser("prespecify", help="write the immutable tolerance and case prespecification")
    spec.add_argument("--output", required=True)
    for name in ("checkpoint-revision", "tokenizer-revision", "implementation", "reference-name",
                 "reference-implementation", "reference-revision", "backend", "dtype", "device", "rationale"):
        spec.add_argument(f"--{name}", required=True)
    spec.add_argument("--tol-hidden", type=float, required=True)
    spec.add_argument("--tol-logits", type=float, required=True)
    spec.add_argument("--token-layout", required=True, choices=parity.QUALIFIABLE_TOKEN_LAYOUTS,
                      help="the native token layout the parity inputs are built in (recorded in the prespecification)")
    spec.add_argument("--seed", type=int, default=0)
    commands.add_parser("selftest", help="CPU check of the harness itself on a tiny random fixture")
    return parser


def _constructs():
    H, L = serial.HEAVY, serial.LIGHT
    make = lambda h, l, sites, r: serial.Construct(h, l, tuple(sites), source="selftest", record_id=r)  # noqa: E731
    return [make("QVQLVESGGGLVQ", "DIQMTQSPSSLSA", [(H, i) for i in range(3, 9)] + [(L, 2)], "paired-long"),
            make("QVQLQESGPG", "EIVLTQSPG", [(H, 2), (H, 3), (L, 1)], "paired-short"),
            make("EVQLVESGGGLVQPG", "", [(H, 4), (H, 5), (H, 6)], "heavy-only")]


def selftest():
    config = dplm.DPLMConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                             max_position_embeddings=64, hidden_dropout_prob=0.0)
    model = dplm.NativeDPLM.random_init(config, seed=1, std=0.3).model.eval()
    identity = {"checkpoint_revision": "tiny-random@seed1", "tokenizer_revision": "vocab-33", "implementation": "DPLMEncoder"}
    reference = {"name": "in-process surrogate", "implementation": "deepcopy", "revision": "n/a"}
    results = {}
    with tempfile.TemporaryDirectory() as directory:
        for label, faithful in (("faithful_copy", True), ("changed_numerator", False)):
            spec_path = Path(directory) / f"{label}.spec.json"
            parity.prespecify(spec_path, native=identity, reference=reference, backend="torch-cpu", dtype="fp32",
                              device="cpu", token_layout="single_eos", tolerance={"hidden": 1e-5, "logits": 1e-5}, seed=3,
                              rationale="selftest: both sides share kernels so any gap is a logic difference")
            twin = parity.native_forward(copy.deepcopy(model))

            def surrogate(ids, twin=twin, faithful=faithful):
                if faithful:
                    return twin(ids)
                with mock.patch.object(dplm, "TOKEN_DROPOUT_MASK_RATIO_TRAIN", 0.15 * 0.9):
                    return twin(ids)

            report = parity.run_parity(spec_path, parity.native_forward(model), surrogate, _constructs(),
                                       output=Path(directory) / f"{label}.report.json", invocation="dplm_parity.py selftest")
            results[label] = {"status": report["status"], "summary": report["summary"]}
    ok = results["faithful_copy"]["status"] == "passed" and results["changed_numerator"]["status"] == "failed"
    print(json.dumps({"selftest_ok": ok, **results, "note": "tiny random fixture; not a parity record for any backbone"},
                     indent=2, sort_keys=True))
    return 0 if ok else 2


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "selftest":
            return selftest()
        document = parity.prespecify(
            args.output, native={"checkpoint_revision": args.checkpoint_revision, "tokenizer_revision": args.tokenizer_revision,
                                 "implementation": args.implementation},
            reference={"name": args.reference_name, "implementation": args.reference_implementation,
                       "revision": args.reference_revision},
            backend=args.backend, dtype=args.dtype, device=args.device, token_layout=args.token_layout,
            tolerance={"hidden": args.tol_hidden, "logits": args.tol_logits}, rationale=args.rationale, seed=args.seed)
        print(f"prespecification written: sha256 {document['sha256']}")
        return 0
    except (ValueError, FileExistsError, OSError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
