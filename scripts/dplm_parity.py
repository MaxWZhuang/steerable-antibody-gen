#!/usr/bin/env python
"""DPLM forward-parity harness (FIX-09): prespecify, self-test, or run against HF ESM.

    dplm_parity.py prespecify --output spec.json --checkpoint-revision R --tokenizer-revision R \\
        --implementation NAME --reference-name N --reference-implementation I --reference-revision R \\
        --backend torch-cpu --dtype fp32 --device cpu --token-layout single_eos --tol-hidden 1e-4 --tol-logits 1e-3 \\
        --rationale "why these tolerances, written before any result is seen"
    dplm_parity.py run --prespec spec.json --weights-dir /path/to/dplm_650m --variant dplm_650m \\
        --output report.json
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
import shlex
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smallAntibodyGen.evaluation import portfolio  # noqa: E402
from smallAntibodyGen.experiments import her2_routes_dplm_pins as pins_lib  # noqa: E402
from smallAntibodyGen.experiments import her2_routes_serial as serial  # noqa: E402
from smallAntibodyGen.models import dplm_policy as dplm  # noqa: E402
from smallAntibodyGen.policies import dplm_hf_reference as hf_ref  # noqa: E402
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
    run = commands.add_parser("run", help="run pinned DPLM forward parity against local transformers.EsmForMaskedLM")
    run.add_argument("--prespec", required=True, help="immutable prespecification JSON created by prespecify")
    run.add_argument("--weights-dir", required=True, help="local directory containing pinned DPLM files")
    run.add_argument("--variant", required=True, help="variant name in the pins JSON (e.g. dplm_650m)")
    run.add_argument("--output", required=True, help="output path for the parity report JSON")
    run.add_argument("--pins", default=str(ROOT / "configs" / "experiments" / "dplm_pins.json"),
                     help="path to the DPLM pins JSON")
    run.add_argument("--constructs-json", default=None,
                     help="optional JSON list of {record_id, heavy, light, sites} constructs")
    commands.add_parser("selftest", help="CPU check of the harness itself on a tiny random fixture")
    return parser


def _constructs():
    H, L = serial.HEAVY, serial.LIGHT
    make = lambda h, l, sites, r: serial.Construct(h, l, tuple(sites), source="selftest", record_id=r)  # noqa: E731
    return [make("QVQLVESGGGLVQ", "DIQMTQSPSSLSA", [(H, i) for i in range(3, 9)] + [(L, 2)], "paired-long"),
            make("QVQLQESGPG", "EIVLTQSPG", [(H, 2), (H, 3), (L, 1)], "paired-short"),
            make("EVQLVESGGGLVQPG", "", [(H, 4), (H, 5), (H, 6)], "heavy-only")]


def _default_antibody_constructs():
    """Realistic variable-length paired + heavy-only antibody panel (236, 231, and 127 single_eos tokens)."""
    H, L = serial.HEAVY, serial.LIGHT
    return [
        serial.Construct(
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
            "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
            tuple([(H, i) for i in range(98, 108)] + [(L, i) for i in range(88, 96)]),
            source="parity-antibody-panel",
            record_id="trastuzumab-fab",
        ),
        serial.Construct(
            "CVQLVESGGGVVQPGRSLRLSCAASGFSFSHYAMHWVRQAPGKGLEWVAVISYDGENTYYADSVKGRFSISRDNSKNTVSLQMNSLRPEDTALYYCARDRIVDDYYYYGMDVWGQGATVTVSS",
            "DIQMTQSPSSLSASVGDRVTITCQASQDIKKYLNWYHQKPGKVPELLMHDASNLETGVPSRFSGRGSGTDFTLTISSLQPEDIGTYYCQQYDNLPPLTFGGGTKVEIK",
            tuple([(H, i) for i in range(98, 113)] + [(L, i) for i in range(88, 97)]),
            source="parity-antibody-panel",
            record_id="her2-neg-ctrl-fab",
        ),
        serial.Construct(
            "QVQLQESGGGLVQAGGSLRLSCAASGRTFSEYAMGWFRQAPGKEREFVATISWSGGSTYYTDSVKGRFTISRDNAKNTVYLQMNSLKPDDTAVYYCAAAGLGTVVSEWDYDYDYWGQGTQVTVSS",
            "",
            tuple((H, i) for i in range(98, 114)),
            source="parity-antibody-panel",
            record_id="vhh72-nanobody",
        ),
    ]


_CONSTRUCT_KEYS = frozenset({"record_id", "heavy", "light", "sites", "source"})
_NATIVE_IMPLEMENTATIONS = frozenset({"DPLMEncoder", "smallAntibodyGen.models.dplm_policy.DPLMEncoder"})


def _require_text(value, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and (not value or value != value.strip())):
        raise ValueError(f"{label} must be a {'string' if allow_empty else 'nonempty trimmed string'}, got {value!r}")
    return value


def _load_constructs(path: str | None):
    if path is None:
        return _default_antibody_constructs()
    raw = portfolio.strict_json_loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("constructs JSON must be a nonempty list")
    constructs = []
    for pos, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"constructs[{pos}] must be an object, got {type(item).__name__}")
        extra = sorted(set(item) - _CONSTRUCT_KEYS)
        if extra:
            raise ValueError(f"constructs[{pos}] has unexpected key(s): {extra}")
        for req in ("record_id", "heavy", "sites"):
            if req not in item:
                raise ValueError(f"constructs[{pos}] is missing required key {req!r}")
        record_id = _require_text(item["record_id"], f"constructs[{pos}].record_id")
        heavy = _require_text(item["heavy"], f"constructs[{pos}].heavy")
        light = _require_text(item.get("light", ""), f"constructs[{pos}].light", allow_empty=True)
        source = _require_text(item.get("source", "constructs-json"), f"constructs[{pos}].source")
        raw_sites = item["sites"]
        if not isinstance(raw_sites, list) or not raw_sites:
            raise ValueError(f"constructs[{pos}].sites must be a nonempty list")
        sites = []
        for s_idx, pair in enumerate(raw_sites):
            if not (isinstance(pair, list) and len(pair) == 2):
                raise ValueError(f"constructs[{pos}].sites[{s_idx}] must be a [chain, index] pair")
            chain, index = pair
            if not isinstance(chain, str) or type(index) is not int:
                raise ValueError(
                    f"constructs[{pos}].sites[{s_idx}] must be [str, int] (not bool/float), got {pair!r}"
                )
            sites.append((chain, index))
        constructs.append(serial.Construct(heavy, light, tuple(sites), source=source, record_id=record_id))
    return constructs


def _verify_native_prespec_identity(spec_native: dict, entry: dict, variant: str) -> None:
    """Require exact match between prespecification native identity and the loaded pinned variant."""
    allowed_revs = {entry["revision"], f"{entry['repo']}@{entry['revision']}"}
    if spec_native["checkpoint_revision"] not in allowed_revs:
        raise ValueError(
            f"prespecification checkpoint_revision {spec_native['checkpoint_revision']!r} "
            f"does not match pinned {variant!r} ({sorted(allowed_revs)})"
        )
    if spec_native["implementation"] not in _NATIVE_IMPLEMENTATIONS:
        raise ValueError(
            f"prespecification implementation {spec_native['implementation']!r} "
            f"does not match DPLMEncoder ({sorted(_NATIVE_IMPLEMENTATIONS)})"
        )
    vocab_block = entry["files"]["vocab.txt"]
    allowed_toks = set()
    for key in ("git_blob_sha1", "sha256"):
        if key in vocab_block:
            digest = vocab_block[key]
            allowed_toks.add(digest)
            allowed_toks.add(f"vocab-{dplm.DPLM_VOCAB_SIZE}@{digest}")
    if spec_native["tokenizer_revision"] not in allowed_toks:
        raise ValueError(
            f"prespecification tokenizer_revision {spec_native['tokenizer_revision']!r} "
            f"does not match pinned vocab.txt digests for {variant!r}"
        )


def _run_invocation(args) -> str:
    """The recorded command: a real launcher plus the real ``run`` flags, shell-quoted with ``shlex.join``.

    ``tokens = shlex.split(invocation)`` yields ``[python, script_path, "run", ...]``. ``tokens[:2]`` is a real executable
    launcher (this process's interpreter and this script's absolute path, so it starts from any working directory and does
    not need ``dplm_parity.py`` on ``PATH``), and ``tokens[2:]`` round-trips through ``build_parser()``.

    ``--pins`` is always written (its default is an absolute path) so the command does not depend on the working directory;
    ``--constructs-json`` appears only when one was supplied.
    """
    argv = [sys.executable, str(Path(__file__).resolve()), "run",
            "--prespec", str(args.prespec),
            "--weights-dir", str(args.weights_dir),
            "--variant", args.variant,
            "--output", str(args.output),
            "--pins", str(args.pins)]
    if args.constructs_json is not None:
        argv += ["--constructs-json", str(args.constructs_json)]
    return shlex.join(argv)


def run_pinned_parity(args) -> int:
    # Read the prespecification ONCE. Everything below (identity checks, the harness, the reported digest) is bound to this exact
    # snapshot, so a file swapped on disk mid-run cannot make the checked prespecification differ from the reported one.
    spec_bytes = Path(args.prespec).read_bytes()
    with tempfile.TemporaryDirectory() as private_dir:
        pinned_spec = Path(private_dir) / "prespecification.json"
        pinned_spec.write_bytes(spec_bytes)
        spec = parity.load_prespecification(pinned_spec)
        pins_doc = pins_lib.load_pins(args.pins)
        entry = pins_lib.variant_entry(pins_doc, args.variant)
        _verify_native_prespec_identity(spec["native"], entry, args.variant)
        storage_dtype, autocast_dtype = hf_ref.resolve_dtype_mode(spec["dtype"])
        device = spec["device"]
        constructs = _load_constructs(args.constructs_json)
        native = dplm.load_pinned_dplm(
            args.weights_dir,
            pins=pins_doc,
            variant=args.variant,
            device=device,
            storage_dtype=storage_dtype,
        )
        reference = hf_ref.load_hf_esm_reference(
            args.weights_dir,
            pins=pins_doc,
            variant=args.variant,
            device=device,
            dtype=spec["dtype"],
        )
        if dict(spec["reference"]) != reference.identity:
            raise ValueError(
                f"prespecification reference {spec['reference']!r} does not match "
                f"loaded reference {reference.identity!r}"
            )
        invocation = _run_invocation(args)
        # Model loading is slow; refuse BEFORE the harness can write any report if the operator's file moved underneath us.
        if Path(args.prespec).read_bytes() != spec_bytes:
            raise ValueError("prespecification changed on disk during run")
        report = parity.run_parity(
            pinned_spec,
            parity.native_forward(native.model, autocast_dtype=autocast_dtype),
            reference,
            constructs,
            output=args.output,
            invocation=invocation,
        )
    if report["prespecification_sha256"] != spec["sha256"]:
        raise ValueError(
            f"the report is bound to prespecification {report['prespecification_sha256']}, "
            f"but the one validated for this run is {spec['sha256']}"
        )
    case_diffs = {}
    for c in report["cases"]:
        # A shape-mismatch case is a valid failure that carries no "metrics" (parity._compare_case); its "why" is the evidence.
        metrics = c.get("metrics") or {}
        case_diffs[c["case"]] = {
            "status": c["status"],
            "hidden_max_abs_diff": (metrics.get("hidden") or {}).get("max_abs_difference"),
            "logits_max_abs_diff": (metrics.get("logits") or {}).get("max_abs_difference"),
            "why": c.get("why"),
        }
    print(json.dumps({
        "status": report["status"],
        "summary": report["summary"],
        "token_layout": report["token_layout"],
        "harness": report["harness"],
        "native_structure": report["native_execution"]["structure"],
        "native_weights_sha256": report["native_execution"]["weights_sha256"],
        "prespecification_sha256": report["prespecification_sha256"],
        "report_sha256": report["sha256"],
        "output": str(Path(args.output).resolve()),
        "cases": case_diffs,
    }, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 2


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
        if args.command == "run":
            return run_pinned_parity(args)
        document = parity.prespecify(
            args.output, native={"checkpoint_revision": args.checkpoint_revision, "tokenizer_revision": args.tokenizer_revision,
                                 "implementation": args.implementation},
            reference={"name": args.reference_name, "implementation": args.reference_implementation,
                       "revision": args.reference_revision},
            backend=args.backend, dtype=args.dtype, device=args.device, token_layout=args.token_layout,
            tolerance={"hidden": args.tol_hidden, "logits": args.tol_logits}, rationale=args.rationale, seed=args.seed)
        print(f"prespecification written: sha256 {document['sha256']}")
        return 0
    except (ValueError, FileExistsError, OSError, parity.ReferenceUnavailable) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
