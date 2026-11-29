"""
J11 comparison: the promotion rule must be arithmetic, not prose.

`collect` already refuses an incomplete evidence set, but until now `compare`
stopped there and printed a sentence pointing at the spec. That is the failure
mode the whole harness exists to prevent, one level up: a predeclared rule that
nothing executes is a rule someone applies by hand, in a chat window, with the
numbers already visible. The verdict has to be a machine-emitted artifact bound
to the runs it was computed from.

Three properties carry the weight here:

- **Every criterion must pass for 1024 to win.** The rule is an AND across seven
  clauses with 680 as the explicit tie/inconclusive fallback, so any clause that
  is not a pass promotes 680.
- **`not_auditable` is never a pass, and it blocks promotion.** Absence of
  evidence would otherwise let an unmeasured clause pay for a measured one. The
  two clauses that are unauditable for the executed runs -- dual-stream memory
  (1) and AMP-skip instability (7) -- are unauditable because their measurements
  were never retained, not because the rule cannot express them. Both become
  auditable the moment the artifact exists, which is what keeps the comparator
  falsifiable rather than a function that always returns 680.
- **The report is bound to its evidence.** Run fingerprints, the training commit,
  and a hash of the exact final metrics record, so a later reader can tell
  whether the numbers in the report still describe the runs on disk.

Criterion 7 reads the trainer's own output, so the fixtures are shaped like it:
the final record is a ``train_eval`` row with BOTH ``train`` and ``val`` objects
(the six executed runs have both) and, when it supplies counters, the lifetime
``update_counter`` / ``update_history`` the trainer now writes beside them.
``append_metrics_jsonl`` serializes every NaN/Inf as ``null``, so "a diverged run"
reaches the reader as ``null`` and never as the literal ``NaN`` a hand-written
fixture would use; the producer round-trip tests at the end write through the
real serializer for exactly that reason. Records with no counters stay
historically unauditable -- that is the state of the six executed runs.

The fixtures are synthetic. `checkpoints/` is git-ignored, so a test that read
the real runs would pass only on the machine that produced them.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

WIDTHS = (680, 1024)
SEEDS = (42, 31415, 271828)
COMMIT = "561312b62f3af82013886ce9f1756c955128ef33"
FROZEN_UPDATES = 51_000
COMPLETE = {"complete": True, "restarted_at_epoch": None}


@pytest.fixture
def runner(project_root: Path):
    script = project_root.parents[1] / "scripts" / "run_j11_experiment.py"
    spec = importlib.util.spec_from_file_location("run_j11_experiment", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _train_metrics() -> dict:
    """
    The ``train`` object of a final ``train_eval`` record, as the trainer writes
    it for the base stage. Its loss, accuracy and HCDR3 values differ from the
    validation object's, so a test that edits one cannot silently hit both (only
    the ``pair_*`` fields are shared, and they are never what a test edits by
    value).

    ``pair_acc`` is ``None`` (the trainer's NaN, serialized): no pair labels, so
    the rate is undefined by design, not a failure. ``pair_loss`` is ``0.0``.
    """
    return {
        "hcdr3_span_exact_match": 0.021,
        "hcdr3_target_tokens": 9_876_543.0,
        "hcdr3_token_acc": 0.455,
        "hcdr3_valid_spans": 5_990.0,
        "loss": 0.71,
        "mlm_acc": 0.81,
        "mlm_loss": 0.71,
        "pair_acc": None,
        "pair_loss": 0.0,
    }


def _val_metrics(token_acc: float, mlm_loss: float, span_exact: float) -> dict:
    return {
        "hcdr3_span_exact_match": span_exact,
        "hcdr3_target_tokens": 772352.0,
        "hcdr3_token_acc": token_acc,
        "hcdr3_valid_spans": 496.0,
        "loss": mlm_loss,
        "mlm_acc": 0.82,
        "mlm_loss": mlm_loss,
        "pair_acc": None,
        "pair_loss": 0.0,
    }


def _final_record(
    token_acc: float,
    mlm_loss: float,
    span_exact: float,
    amp_skips: int | None,
    *,
    updates: int = FROZEN_UPDATES,
    history: dict | None = None,
) -> dict:
    """
    One run's final ``train_eval`` record, in the shape `metrics.jsonl` carries.

    The counters are written only when ``amp_skips`` is not None, and then as the
    pair the trainer writes together: the lifetime ``update_counter`` (by default
    at the frozen 51,000 updates) and a COMPLETE ``update_history``. The six
    executed runs predate the trainer recording either, and that absence is
    exactly what criterion 7 has to report honestly.
    """
    record = {
        "epoch": 1,
        "phase": "train_eval",
        "training_stage": "base",
        "train": _train_metrics(),
        "val": _val_metrics(token_acc, mlm_loss, span_exact),
    }
    if amp_skips is not None:
        record["update_counter"] = {"updates": updates, "amp_skips": amp_skips}
        record["update_history"] = dict(COMPLETE if history is None else history)
    return record


def _all_runs(amp_skips: int | None = 0, **kwargs) -> dict:
    """The six final records as `evaluate_stability` receives them."""
    return {
        (width, seed): _final_record(0.462, 0.68, 0.013, amp_skips, **kwargs)
        for width in WIDTHS
        for seed in SEEDS
    }


def _set(*path, value):
    """A mutation for `_edit_final_record` / a record: ``record[path...] = value``."""

    def mutate(record: dict) -> None:
        target = record
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _drop(*path):
    """A mutation that deletes ``record[path...]``."""

    def mutate(record: dict) -> None:
        target = record
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


def _edit_final_record(root: Path, run: str, mutate) -> None:
    """
    Rewrite ONE run's final ``train_eval`` record through ``mutate``.

    Every other line of the log is kept byte-for-byte. Targeted on purpose: a
    string replacement over the whole file hits the ``train`` object as well as
    the ``val`` one as soon as both carry the same number.
    """
    path = root / run / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    index = max(
        i for i, line in enumerate(lines) if json.loads(line).get("phase") == "train_eval"
    )
    record = json.loads(lines[index])
    mutate(record)
    lines[index] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def make_results():
    """
    Build a six-run results tree.

    ``token_acc`` maps (width, seed) -> HCDR3 token recovery; the remaining
    metrics default to values that satisfy criteria 5 and 6, so a test can move
    one axis at a time.
    """

    def _build(
        root: Path,
        token_acc: dict,
        mlm_loss: dict | None = None,
        span_exact: dict | None = None,
        amp_skips: dict | None = None,
        commit: str = COMMIT,
        updates: dict | None = None,
        history: dict | None = None,
    ) -> Path:
        # `amp_skips` is the switch: an arm named there also gets the frozen update
        # total and a complete history; an arm absent from it carries no counters,
        # as the six executed runs do. `updates` / `history` override per arm.
        for width in WIDTHS:
            for seed in SEEDS:
                run = root / f"j11_w{width}_s{seed}"
                run.mkdir(parents=True, exist_ok=True)
                record = _final_record(
                    token_acc[(width, seed)],
                    (mlm_loss or {}).get((width, seed), 0.68),
                    (span_exact or {}).get((width, seed), 0.013),
                    (amp_skips or {}).get((width, seed)),
                    updates=(updates or {}).get((width, seed), FROZEN_UPDATES),
                    history=(history or {}).get((width, seed)),
                )
                (run / "metrics.jsonl").write_text(
                    json.dumps({"epoch": 0, "phase": "pretrain_eval"}) + "\n"
                    + json.dumps(record) + "\n",
                    encoding="utf-8",
                )
                (run / "run_fingerprint.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "run_hash": f"run-{width}-{seed}",
                            "worktree_dirty": False,
                            "manifests": {
                                "source": {
                                    "commit": commit,
                                    "dirty": False,
                                    "content_hash": f"src-{width}-{seed}",
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                (run / "j11_provenance.json").write_text(
                    json.dumps(
                        {
                            "branch": "main",
                            "commit": commit,
                            "seed": seed,
                            "width": width,
                            "total_updates": 51_000,
                            "warmup_updates": 1_000,
                        }
                    ),
                    encoding="utf-8",
                )
        return root

    return _build


@pytest.fixture
def preflight(tmp_path: Path):
    """A pipeline preflight carrying both arms' median step times."""

    def _write(median_680: float = 0.15158, median_1024: float = 0.17993) -> Path:
        path = tmp_path / "preflight.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": "j11-pipeline-preflight/1",
                    "arms": [
                        {"swiglu_hidden_dim": 680, "median_step_seconds": median_680},
                        {"swiglu_hidden_dim": 1024, "median_step_seconds": median_1024},
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    return _write


@pytest.fixture
def memory_probe(tmp_path: Path):
    """
    A dual-stream memory probe at the canonical 288/1024 batch-16 shape.

    The shape fields are not decoration: a stage-1 probe would show far more
    headroom than the shape criterion 1 actually governs, and on this box the
    absence of an OOM is not evidence a config fits (driver spill to system RAM).
    """

    def _write(
        reserved_680: float = 2392.0,
        reserved_1024: float = 2808.0,
        overrides: dict | None = None,
    ) -> Path:
        overrides = overrides or {}
        path = tmp_path / "memory.json"
        rows = []
        for width, reserved, params in (
            (680, reserved_680, 9_120_000),
            (1024, reserved_1024, 12_290_000),
        ):
            row = {
                # descriptors: what model, at what shape, in what numeric regime
                "swiglu_hidden_dim": width,
                "model_kind": "dual",
                "ffn_type": "swiglu",
                "norm_type": "rmsnorm",
                "position_encoding": "rope",
                "use_amp": True,
                "max_length": 288,
                "antigen_max_length": 1024,
                "batch_size": 16,
                # measurements
                "device_total_mib": 4095.7,
                "peak_reserved_mib": reserved,
                "peak_allocated_mib": reserved - 290.0,
                "parameters": params,
                "fits_in_device_memory": True,
            }
            row.update(overrides.get(width, {}))
            rows.append(row)
        path.write_text(
            json.dumps({"schema_version": "j11-memory-probe/1", "results": rows}),
            encoding="utf-8",
        )
        return path

    return _write


def _sweep(delta: float, base: float = 0.462) -> dict:
    """1024 ahead of 680 by `delta` (absolute, not pp) at every seed."""
    return {
        **{(680, seed): base for seed in SEEDS},
        **{(1024, seed): base + delta for seed in SEEDS},
    }


def _clean_skips() -> dict:
    """No AMP skips in any arm -- the state criterion 7 wants to confirm."""
    return {(width, seed): 0 for width in WIDTHS for seed in SEEDS}


def _criteria(report: dict) -> dict:
    return {c["number"]: c for c in report["criteria"]}


# --------------------------------------------------------------------------- #
# The arithmetic
# --------------------------------------------------------------------------- #
def test_a_fully_audited_sweep_above_the_threshold_promotes_1024(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The rule is falsifiable. Given every artifact and a gain clearing +1.0 pp at
    all three paired seeds with no regression, 1024 is promoted -- otherwise a
    comparator that only ever returns 680 would be indistinguishable from one
    that works.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert report["selected_width"] == 1024
    assert report["width_1024_promoted"] is True
    assert report["criteria_audited"] == 7
    assert report["criteria_not_auditable"] == []


def test_a_sub_threshold_sweep_promotes_680(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The J11 outcome. A consistent but small gain fails criterion 3, and 680 is
    the predeclared fallback: the extra capacity must earn its place.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert report["selected_width"] == 680
    assert report["width_1024_promoted"] is False
    assert "0.306" in report["primary_reason"]
    assert "1.0" in report["primary_reason"]

    criteria = _criteria(report)
    assert criteria[3]["verdict"] == "fail"
    assert criteria[4]["verdict"] == "pass"  # all three seeds still favour 1024


def test_a_split_seed_sweep_promotes_680_even_when_the_mean_clears(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Criterion 4 is not redundant with criterion 3. One large seed can drag the
    mean over +1.0 pp while a second seed favours 680; that is a wider spread,
    not a reproducible gain.
    """
    token_acc = _sweep(0.02)
    token_acc[(1024, 271828)] = token_acc[(680, 271828)] - 0.001
    make_results(tmp_path, token_acc, amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    criteria = _criteria(report)
    assert criteria[3]["verdict"] == "pass"
    assert criteria[4]["verdict"] == "fail"
    assert report["selected_width"] == 680


def test_an_mlm_loss_regression_beyond_the_margin_promotes_680(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Criterion 5: a CDR3 gain may not be bought with a worse language model."""
    make_results(
        tmp_path,
        _sweep(0.015),
        mlm_loss={
            **{(680, seed): 0.68 for seed in SEEDS},
            **{(1024, seed): 0.70 for seed in SEEDS},
        },
        amp_skips=_clean_skips(),
    )
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert _criteria(report)[5]["verdict"] == "fail"
    assert report["selected_width"] == 680


def test_a_span_exact_regression_beyond_the_margin_promotes_680(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Criterion 6, in the direction that matters: 1024 worse than 680."""
    make_results(
        tmp_path,
        _sweep(0.015),
        span_exact={
            **{(680, seed): 0.02 for seed in SEEDS},
            **{(1024, seed): 0.01 for seed in SEEDS},
        },
        amp_skips=_clean_skips(),
    )
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert _criteria(report)[6]["verdict"] == "fail"
    assert report["selected_width"] == 680


def test_paired_deltas_are_reported_per_seed(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The experimental unit is the paired seed, of which there are three. The
    report carries all three deltas so a reader sees the spread rather than only
    a mean that hides it.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert report["paired_seeds"] == list(SEEDS)
    assert len(report["per_seed"]) == 3
    for row in report["per_seed"]:
        assert row["hcdr3_token_acc_delta_pp"] == pytest.approx(0.306, abs=1e-3)


# --------------------------------------------------------------------------- #
# `not_auditable` is never a pass, and it blocks promotion
# --------------------------------------------------------------------------- #
def test_an_unauditable_criterion_blocks_promotion(
    runner, tmp_path: Path, make_results, preflight
):
    """
    THE load-bearing test, and the actual state of the six executed runs. Every
    measurable criterion passes by a wide margin; criterion 1 has no retained
    dual-stream memory probe and criterion 7 no retained AMP-skip count. Absence
    of evidence is not a pass, so 680 is selected and the reason names the
    clauses that could not be checked rather than claiming a clean 680 win.
    """
    make_results(tmp_path, _sweep(0.015))  # no amp_skips, and no memory probe below
    report = runner.compare(tmp_path, preflight(), memory_probe_path=None)

    criteria = _criteria(report)
    assert criteria[1]["verdict"] == "not_auditable"
    assert criteria[7]["verdict"] == "not_auditable"
    for number in (2, 3, 4, 5, 6):
        assert criteria[number]["verdict"] == "pass"

    assert report["selected_width"] == 680
    assert report["width_1024_promoted"] is False
    assert "not auditable" in report["primary_reason"].lower()
    assert report["criteria_not_auditable"] == [1, 7]
    assert report["criteria_audited"] == 5


def test_a_not_auditable_verdict_is_never_rewritten_to_pass(
    runner, tmp_path: Path, make_results, preflight
):
    """The report cannot claim more verification than was performed."""
    make_results(tmp_path, _sweep(0.015))
    report = runner.compare(tmp_path, preflight(), memory_probe_path=None)

    verdicts = [c["verdict"] for c in report["criteria"]]
    assert verdicts.count("not_auditable") == 2
    assert len(report["criteria"]) == 7
    for criterion in report["criteria"]:
        if criterion["verdict"] == "not_auditable":
            assert criterion["reason"], "an unauditable clause must say why"


def test_criterion_7_reports_the_nan_half_it_can_actually_check(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Criterion 7 is two claims: no NaNs, and no unexplained AMP skips. The first
    is checkable from the retained records; only the second needs the counter.
    Saying so beats collapsing both into one opaque `not_auditable`.
    """
    make_results(tmp_path, _sweep(0.015))
    report = runner.compare(tmp_path, preflight(), memory_probe())

    criterion = _criteria(report)[7]
    assert criterion["verdict"] == "not_auditable"
    assert criterion["metrics_finite"] is True
    assert "amp_skips" in criterion["reason"]


def test_a_nonzero_amp_skip_count_fails_criterion_7(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """When the counter IS retained, it decides rather than being decoration."""
    skips = _clean_skips()
    skips[(1024, 31415)] = 37
    make_results(tmp_path, _sweep(0.015), amp_skips=skips)
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert _criteria(report)[7]["verdict"] == "fail"
    assert report["selected_width"] == 680


def test_a_nan_metric_fails_criterion_7(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    A literal NaN in a final record is instability, not a missing measurement.

    Only the VALIDATION ``mlm_acc`` is edited. (The trainer never writes a literal
    NaN -- see the producer round-trip tests -- so this is the hand-edited case.)
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    _edit_final_record(
        tmp_path, "j11_w1024_s42", _set("val", "mlm_acc", value=float("nan"))
    )
    report = runner.compare(tmp_path, preflight(), memory_probe())

    criterion = _criteria(report)[7]
    assert criterion["verdict"] == "fail"
    assert criterion["metrics_finite"] is False
    assert "val.mlm_acc" in criterion["reason"] and "w1024_s42" in criterion["reason"]
    # The train object of that very record still holds its own, different value.
    path = tmp_path / "j11_w1024_s42" / "metrics.jsonl"
    final = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert final["train"]["mlm_acc"] == 0.81


def test_a_missing_preflight_makes_the_step_time_criterion_unauditable(
    runner, tmp_path: Path, make_results, memory_probe
):
    """
    Criterion 2 is computed from the pipeline preflight. With no artifact the
    honest verdict is `not_auditable`, never a silent pass on the spec's prose.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, tmp_path / "absent.json", memory_probe())

    assert _criteria(report)[2]["verdict"] == "not_auditable"
    assert report["criteria_not_auditable"] == [2]
    assert report["selected_width"] == 680


def test_the_step_time_criterion_reads_the_preflight_artifact(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """18.7% measured from both arms' median step times, against a 35% ceiling."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    criterion = _criteria(report)[2]
    assert criterion["verdict"] == "pass"
    assert criterion["measured"] == pytest.approx(0.187, abs=1e-3)


def test_a_slowdown_beyond_the_ceiling_fails_criterion_2(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(median_1024=0.30), memory_probe())

    assert _criteria(report)[2]["verdict"] == "fail"
    assert report["selected_width"] == 680


def test_insufficient_memory_headroom_fails_criterion_1(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """25% reserved headroom at the dual-stream shape, for BOTH arms."""
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe(reserved_1024=3600.0))

    criterion = _criteria(report)[1]
    assert criterion["verdict"] == "fail"
    assert report["selected_width"] == 680


def test_a_memory_probe_at_the_wrong_shape_is_not_accepted(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    A stage-1 probe shows headroom the dual-stream shape does not have. Reading
    one as if it answered criterion 1 is how a memory claim silently becomes
    untrue -- so a shape mismatch is `not_auditable`, not a pass.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    path = memory_probe()
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload["results"]:
        row["antigen_max_length"] = 192
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = runner.compare(tmp_path, preflight(), path)
    criterion = _criteria(report)[1]
    assert criterion["verdict"] == "not_auditable"
    assert "288" in criterion["reason"] or "1024" in criterion["reason"]


# --------------------------------------------------------------------------- #
# The report is bound to its evidence
# --------------------------------------------------------------------------- #
def test_the_report_binds_every_run_to_its_fingerprint_and_final_record(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Six runs, each with the fingerprint hash, the training commit, and a hash of
    the exact final record the verdict was computed from. Without this the
    report is a set of numbers with no way to tell which runs produced them.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert len(report["runs"]) == 6
    for row in report["runs"]:
        assert row["commit"] == COMMIT
        assert len(row["run_fingerprint_sha256"]) == 64
        assert len(row["final_metrics_sha256"]) == 64
        assert row["width"] in WIDTHS
        assert row["seed"] in SEEDS


def test_a_changed_final_record_changes_its_hash(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """The binding is real: perturb one arm's metric and its recorded hash moves."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    before = runner.compare(tmp_path, preflight(), memory_probe())

    make_results(tmp_path, _sweep(0.00307), amp_skips=_clean_skips())
    after = runner.compare(tmp_path, preflight(), memory_probe())

    was = {(r["width"], r["seed"]): r["final_metrics_sha256"] for r in before["runs"]}
    now = {(r["width"], r["seed"]): r["final_metrics_sha256"] for r in after["runs"]}
    assert was[(680, 42)] == now[(680, 42)]      # untouched arm
    assert was[(1024, 42)] != now[(1024, 42)]    # perturbed arm


def test_runs_trained_from_different_commits_are_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Six runs from two commits are not one experiment. The launcher pins a single
    SHA precisely so this cannot happen silently; the comparator must not undo
    that by averaging across it.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    stray = tmp_path / "j11_w1024_s271828" / "j11_provenance.json"
    payload = json.loads(stray.read_text(encoding="utf-8"))
    payload["commit"] = "0" * 40
    stray.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(runner.LaunchRefused, match="commit"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_a_missing_provenance_file_is_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Weights whose commit is unknown are unattributable evidence."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    (tmp_path / "j11_w680_s42" / "j11_provenance.json").unlink()

    with pytest.raises(runner.LaunchRefused, match="provenance"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_the_report_carries_its_scope_and_claim_limit(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The J24 precedent: a selection report states what it does NOT license. J11
    ran a fraction of one training epoch, so it cannot speak to behaviour after
    full training -- and a later reader will meet the number without the context.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert "asymptotic" in report["claim_limit"].lower()
    assert report["schema_version"] == runner.SCHEMA_VERSION


def test_the_report_is_deterministic(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Same evidence in, byte-identical report out -- so a rerun that differs
    means the evidence moved, not the comparator."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    first = runner.compare(tmp_path, preflight(), memory_probe())
    second = runner.compare(tmp_path, preflight(), memory_probe())

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_compare_still_refuses_an_incomplete_evidence_set(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """The completeness gate survives the addition of the arithmetic."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    for stale in (tmp_path / "j11_w1024_s271828").iterdir():
        stale.unlink()
    (tmp_path / "j11_w1024_s271828").rmdir()

    with pytest.raises(runner.LaunchRefused, match="incomplete evidence set"):
        runner.compare(tmp_path, preflight(), memory_probe())


# --------------------------------------------------------------------------- #
# Provenance validation must fail CLOSED
#
# The first version of this comparator accepted a missing fingerprint as null,
# six empty commit strings as "one shared commit", and never checked the
# provenance's width/seed/schedule against the run it sat next to. Every one of
# those is a way for unattributable or mislabelled evidence to reach a verdict
# while the report still looks fully bound.
# --------------------------------------------------------------------------- #
def test_a_missing_run_fingerprint_is_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """A null hash in the report is not a binding; it is a hole shaped like one."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    (tmp_path / "j11_w680_s42" / "run_fingerprint.json").unlink()

    with pytest.raises(runner.LaunchRefused, match="run_fingerprint"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_an_empty_commit_is_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Six empty strings are all equal, so an equality check alone reads them as
    one shared commit. Unattributable evidence must stop the comparison.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips(), commit="")

    with pytest.raises(runner.LaunchRefused, match="commit"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_a_malformed_commit_is_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Not a 40-character hex SHA is not a commit."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips(), commit="HEAD")

    with pytest.raises(runner.LaunchRefused, match="commit"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_provenance_width_must_match_its_run_directory(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The directory name says which arm this is; so does the provenance. If they
    disagree, one of them is wrong and the comparator cannot know which -- so
    the 680 column may be reading a 1024 run.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    path = tmp_path / "j11_w680_s42" / "j11_provenance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["width"] = 1024
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(runner.LaunchRefused, match="width"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_provenance_seed_must_match_its_run_directory(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Same argument as width: a mislabelled seed breaks the pairing silently."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    path = tmp_path / "j11_w1024_s31415" / "j11_provenance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["seed"] = 42
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(runner.LaunchRefused, match="seed"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_provenance_schedule_must_match_the_frozen_design(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    A run that stopped at a different step is not part of this experiment. The
    launcher records the schedule beside the weights precisely so a shortened
    arm cannot be compared as if it were the frozen one.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    path = tmp_path / "j11_w1024_s42" / "j11_provenance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["total_updates"] = 40_000
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(runner.LaunchRefused, match="51,000|total_updates"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_the_fingerprint_commit_must_match_the_provenance_commit(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Two independent records of the same fact. The launcher writes
    j11_provenance.json; the trainer writes the fingerprint from its own git
    read. Agreement is cheap to check and is the only thing that catches a
    provenance file copied from another run.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    path = tmp_path / "j11_w680_s31415" / "run_fingerprint.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["manifests"]["source"]["commit"] = "1" * 40
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(runner.LaunchRefused, match="disagree|fingerprint"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_a_run_from_a_dirty_worktree_is_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The launcher refuses to START from a dirty tree. A fingerprint that records
    it ran dirty anyway means the recorded commit does not describe the code
    that produced the weights.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    path = tmp_path / "j11_w1024_s271828" / "run_fingerprint.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["worktree_dirty"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(runner.LaunchRefused, match="dirty"):
        runner.compare(tmp_path, preflight(), memory_probe())


# --------------------------------------------------------------------------- #
# Paired masks are ENFORCED, not just reported
# --------------------------------------------------------------------------- #
def test_unequal_validation_masks_are_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The whole pairing argument is that both widths saw the SAME validation mask
    at a seed. The report quoted the 680 arm's counts without ever comparing
    them to 1024, so an unpaired comparison would have produced a confident
    verdict with a paired-looking table.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    _edit_final_record(
        tmp_path, "j11_w1024_s42", _set("val", "hcdr3_target_tokens", value=700000.0)
    )

    with pytest.raises(runner.LaunchRefused, match="hcdr3_target_tokens"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_unequal_valid_span_counts_are_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Same argument for the span denominator criterion 6 divides by."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    _edit_final_record(
        tmp_path, "j11_w680_s271828", _set("val", "hcdr3_valid_spans", value=512.0)
    )

    with pytest.raises(runner.LaunchRefused, match="hcdr3_valid_spans"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_the_report_records_the_paired_mask_it_verified(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Having checked it, say so -- otherwise the next reader re-derives it."""
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert report["paired_masks_verified"] is True


# --------------------------------------------------------------------------- #
# Cross-machine determinism
# --------------------------------------------------------------------------- #
def test_evidence_paths_are_repo_relative_and_carry_no_username(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    An absolute path embeds the local username and the checkout location, so two
    machines comparing the same evidence produce different reports and a
    committed artifact leaks a home directory.
    """
    make_results(tmp_path, _sweep(0.00306), amp_skips=_clean_skips())
    report = runner.compare(tmp_path, preflight(), memory_probe())

    blob = json.dumps(report)
    assert "\\\\" not in blob, "no Windows path separators anywhere in the report"
    for criterion in report["criteria"]:
        source = criterion.get("source")
        if source is None:
            continue
        assert not Path(source).is_absolute()
        assert ":" not in source, f"drive letter leaked into {source!r}"


def test_repo_paths_are_serialized_relative_to_the_repository_root(runner):
    """An artifact inside the repo is named by its repo-relative POSIX path."""
    inside = runner.PROJECT_ROOT / "outputs" / "j11-pipeline-preflight.json"
    assert runner.portable_path(inside) == "outputs/j11-pipeline-preflight.json"


def test_paths_outside_the_repository_keep_only_their_name(runner, tmp_path: Path):
    """Nothing outside the checkout can be named without leaking where it lives."""
    outside = tmp_path / "somewhere" / "probe.json"
    assert runner.portable_path(outside) == "probe.json"


def test_the_default_report_path_is_tracked_not_ignored(runner):
    """
    `outputs/` is git-ignored (.gitignore), so a report written there vanishes in
    a fresh clone -- taking the six fingerprint and metrics hashes with it, which
    is the entire point of emitting them. The default must land somewhere the
    repository keeps.
    """
    parser = runner.build_arg_parser()
    default = parser.parse_args(["compare"]).output_json
    relative = default.resolve().relative_to(runner.PROJECT_ROOT).as_posix()

    ignored = (runner.PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert not relative.startswith("outputs/")
    assert relative.split("/")[0] + "/" not in ignored


# --------------------------------------------------------------------------- #
# Criterion 1's probe must prove WHAT it measured, not just the shape
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "field, wrong",
    [
        ("model_kind", "antibody"),      # single-stream: no antigen tower at all
        ("ffn_type", "mlp"),             # legacy block, not the promoted one
        ("norm_type", "layernorm"),
        ("position_encoding", "learned"),
        ("use_amp", False),              # fp32 activations are a different memory regime
    ],
)
def test_a_probe_of_the_wrong_model_is_not_accepted(
    runner, tmp_path: Path, make_results, preflight, memory_probe, field, wrong
):
    """
    Shape alone is insufficient. A 288/1024 batch-16 probe of the single-stream
    model, or of the legacy block, or without AMP, measures a different thing and
    would answer criterion 1 with a number that does not describe the arms.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    path = memory_probe(overrides={680: {field: wrong}, 1024: {field: wrong}})
    report = runner.compare(tmp_path, preflight(), path)

    criterion = _criteria(report)[1]
    assert criterion["verdict"] == "not_auditable"
    assert field in criterion["reason"]


def test_a_probe_missing_a_required_descriptor_is_not_accepted(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """An absent descriptor is not an implicit match."""
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    path = memory_probe()
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload["results"]:
        del row["model_kind"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = runner.compare(tmp_path, preflight(), path)
    assert _criteria(report)[1]["verdict"] == "not_auditable"


def test_a_probe_whose_arms_differ_off_axis_is_not_accepted(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Rule 3 applied to the probe itself: the two rows may differ in the width
    under test and in what was measured, nothing else. Otherwise the headroom
    gap is attributable to whatever else moved.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    path = memory_probe(overrides={1024: {"batch_size": 8}})
    report = runner.compare(tmp_path, preflight(), path)

    criterion = _criteria(report)[1]
    assert criterion["verdict"] == "not_auditable"


def test_a_probe_from_a_different_device_is_not_accepted(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Headroom is a fraction of a specific card. Two rows measured against
    different device totals are not one comparison.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    path = memory_probe(overrides={1024: {"device_total_mib": 8192.0}})
    report = runner.compare(tmp_path, preflight(), path)

    criterion = _criteria(report)[1]
    assert criterion["verdict"] == "not_auditable"
    assert "device" in criterion["reason"].lower()


def test_a_probe_whose_wider_arm_is_not_larger_is_not_accepted(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The 1024 arm has strictly more parameters by construction. A probe that says
    otherwise measured something other than the two arms.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    path = memory_probe(overrides={1024: {"parameters": 9_120_000}})
    report = runner.compare(tmp_path, preflight(), path)

    criterion = _criteria(report)[1]
    assert criterion["verdict"] == "not_auditable"
    assert "parameter" in criterion["reason"].lower()


def test_a_probe_reporting_driver_spill_fails_rather_than_downgrades(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    Spill is a measurement, not a missing one: on this box CUDA falls back to
    system RAM instead of raising, so a spilling config that "ran fine" is
    exactly the failure criterion 1 exists to catch.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    path = memory_probe(overrides={1024: {"fits_in_device_memory": False}})
    report = runner.compare(tmp_path, preflight(), path)

    criterion = _criteria(report)[1]
    assert criterion["verdict"] == "fail"
    assert report["selected_width"] == 680


# --------------------------------------------------------------------------- #
# Criterion 7: a `null` in a mandatory metric is a recorded NaN/Inf
#
# The trainer serializes every non-finite float as `null` (`_json_safe`), so the
# first version of this check -- which only looked for non-finite NUMBERS -- passed
# a run whose training loss had diverged: the null was "not a number to inspect".
# These tests drive `evaluate_stability` with the records as they sit on disk.
# --------------------------------------------------------------------------- #
def test_complete_zero_skip_counters_at_the_frozen_total_pass_criterion_7(runner):
    """
    The positive control the failure tests below are measured against. It also
    carries the legitimate nulls: ``pair_acc`` is ``None`` in both objects.
    """
    criterion = runner.evaluate_stability(_all_runs(0))

    assert criterion["verdict"] == "pass"
    assert criterion["reason"] == ""
    assert criterion["metrics_finite"] is True
    assert set(criterion["amp_skips"].values()) == {0}
    assert set(criterion["updates"].values()) == {runner.TOTAL_UPDATES} == {FROZEN_UPDATES}
    assert set(map(json.dumps, criterion["update_history"].values())) == {json.dumps(COMPLETE)}
    assert criterion["invalid_evidence"] == [] and criterion["evidence_gaps"] == []


def test_the_verdict_states_what_it_does_and_does_not_reconstruct(runner):
    """A pass is a claim about the FINAL retained metrics and the recorded counts."""
    note = runner.evaluate_stability(_all_runs(0))["evidence_note"]

    assert "final" in note.lower() and "recorded" in note
    assert "does not reconstruct" in note


MANDATORY_METRICS = [
    ("train", "loss"), ("train", "mlm_loss"), ("train", "mlm_acc"),
    ("val", "loss"), ("val", "mlm_loss"), ("val", "mlm_acc"),
]


@pytest.mark.parametrize("block, field", MANDATORY_METRICS)
@pytest.mark.parametrize(
    "bad",
    [None, float("nan"), float("inf"), float("-inf"), True, "0.5"],
    ids=["null", "nan", "+inf", "-inf", "bool", "string"],
)
def test_a_bad_mandatory_metric_fails_criterion_7_beside_perfect_counters(
    runner, block, field, bad
):
    """
    Null (the trainer's NaN/Inf marker), the literal non-finite values, a bool and
    a string are all observed failures. The counters here are flawless, so only the
    metric can be what fails -- and it is named, with its run.
    """
    runs = _all_runs(0)
    runs[(1024, 31415)][block][field] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert criterion["metrics_finite"] is False
    assert f"w1024_s31415: {block}.{field}" in criterion["reason"]


@pytest.mark.parametrize("bad", [-0.01, 1.01, 7], ids=["below", "above", "percent"])
@pytest.mark.parametrize("block", ["train", "val"])
def test_an_accuracy_outside_the_unit_interval_fails_criterion_7(runner, block, bad):
    runs = _all_runs(0)
    runs[(680, 42)][block]["mlm_acc"] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert f"{block}.mlm_acc" in criterion["reason"]


def test_a_training_hcdr3_rate_may_be_null_when_its_denominator_is_zero(runner):
    """
    A training epoch can legitimately see no HCDR3 target tokens or valid spans;
    the trainer then writes the rate as NaN, i.e. `null`. Nothing was measured, so
    nothing failed -- rejecting this globally would fail healthy runs.
    """
    runs = _all_runs(0)
    runs[(680, 42)]["train"].update(
        hcdr3_target_tokens=0.0, hcdr3_token_acc=None,
        hcdr3_valid_spans=0.0, hcdr3_span_exact_match=None,
    )

    assert runner.evaluate_stability(runs)["verdict"] == "pass"


@pytest.mark.parametrize(
    "rate", ["hcdr3_token_acc", "hcdr3_span_exact_match"]
)
def test_a_null_training_hcdr3_rate_beside_a_positive_denominator_fails(runner, rate):
    """Positive target tokens / valid spans with an undefined rate is an observed failure."""
    runs = _all_runs(0)
    runs[(680, 42)]["train"][rate] = None
    assert runs[(680, 42)]["train"]["hcdr3_target_tokens"] > 0
    assert runs[(680, 42)]["train"]["hcdr3_valid_spans"] > 0

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert f"w680_s42: train.{rate}=None" in criterion["reason"]


@pytest.mark.parametrize(
    "field, bad",
    [
        ("hcdr3_target_tokens", -1.0), ("hcdr3_target_tokens", 2.5),
        ("hcdr3_target_tokens", None), ("hcdr3_target_tokens", float("inf")),
        ("hcdr3_valid_spans", True),
    ],
)
def test_a_malformed_training_hcdr3_count_fails_criterion_7(runner, field, bad):
    runs = _all_runs(0)
    runs[(680, 42)]["train"][field] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert f"train.{field}" in criterion["reason"]


@pytest.mark.parametrize(
    "rate, count",
    [("hcdr3_token_acc", "hcdr3_target_tokens"), ("hcdr3_span_exact_match", "hcdr3_valid_spans")],
)
def test_a_validation_hcdr3_denominator_of_zero_fails_criterion_7(runner, rate, count):
    """
    The validation mask is fixed: zero target tokens or spans means nothing was
    measured, so unlike the training epoch an undefined rate here is not benign.
    """
    runs = _all_runs(0)
    runs[(680, 42)]["val"].update({count: 0.0, rate: None})

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert f"val.{count}" in criterion["reason"]


def test_pair_acc_is_the_only_pair_field_that_may_be_null(runner):
    """
    `pair_acc` is undefined without pair labels. `pair_loss` is not: the trainer
    writes 0.0 for an epoch with no labels, so a `null` there is a recorded NaN/Inf.
    """
    assert runner.evaluate_stability(_all_runs(0))["verdict"] == "pass"  # pair_acc=None, pair_loss=0.0

    runs = _all_runs(0)
    runs[(680, 42)]["train"]["pair_loss"] = None
    criterion = runner.evaluate_stability(runs)
    assert criterion["verdict"] == "fail"
    assert "train.pair_loss" in criterion["reason"]

    for bad in (1.5, True, float("nan")):
        runs = _all_runs(0)
        runs[(680, 42)]["val"]["pair_acc"] = bad
        criterion = runner.evaluate_stability(runs)
        assert criterion["verdict"] == "fail", bad
        assert "val.pair_acc" in criterion["reason"]


def test_optional_unused_metrics_may_be_null_but_not_literally_non_finite(runner):
    """
    Probes and the opt-in novelty partition are not mandatory, and an undefined one
    is `null`. A literal NaN/Inf is not something the trainer ever writes, so it
    is a record that did not come through the serializer.
    """
    runs = _all_runs(0)
    runs[(680, 42)]["val"]["hcdr3_novel_token_acc"] = None
    runs[(680, 42)]["known_target_probe"] = {"loss": None, "mlm_acc": None}
    assert runner.evaluate_stability(runs)["verdict"] == "pass"

    runs[(1024, 42)]["known_target_probe"] = {"loss": float("inf")}
    criterion = runner.evaluate_stability(runs)
    assert criterion["verdict"] == "fail"
    assert "w1024_s42: known_target_probe.loss" in criterion["reason"]


def test_missing_training_evidence_is_not_auditable_not_a_pass(runner):
    """A required observation that is absent is an evidence gap, never an implicit pass."""
    for damage in (_drop("train"), _set("train", value={})):
        runs = _all_runs(0)
        damage(runs[(680, 42)])

        criterion = runner.evaluate_stability(runs)

        assert criterion["verdict"] == "not_auditable"
        assert criterion["metrics_finite"] is None  # nothing wrong seen, nothing to vouch for
        assert "w680_s42: no train metrics" in criterion["reason"]


@pytest.mark.parametrize("damage", [
    _drop("train", "loss"), _drop("train", "mlm_acc"), _drop("train", "hcdr3_token_acc"),
    _drop("train", "hcdr3_valid_spans"), _drop("val", "loss"), _drop("val", "mlm_acc"),
])
def test_a_missing_mandatory_field_is_not_auditable(runner, damage):
    runs = _all_runs(0)
    damage(runs[(680, 42)])

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "not_auditable"
    assert criterion["metrics_finite"] is None


@pytest.mark.parametrize("bad", [None, [], "metrics"], ids=["null", "list", "string"])
def test_a_train_object_that_is_present_but_not_an_object_fails(runner, bad):
    runs = _all_runs(0)
    runs[(680, 42)]["train"] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert "w680_s42: train is" in criterion["reason"]


# -- the counters ---------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad", [False, True, 0.0, 1.5, "", "0", None, -1, [], {}],
    ids=["False", "True", "0.0", "1.5", "empty-string", "string-0", "null", "negative", "list", "dict"],
)
def test_a_present_but_malformed_amp_skips_fails_rather_than_reading_as_zero(runner, bad):
    """
    `False`, `0.0` and `""` all compare falsy, which is how the old check passed
    them as "no skips". A PRESENT malformed field is invalid evidence, not a
    silently missing one -- including `null`.
    """
    runs = _all_runs(0)
    runs[(680, 42)]["update_counter"]["amp_skips"] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert "w680_s42: update_counter" in criterion["reason"]
    assert criterion["amp_skips"]["w680_s42"] is None  # not coerced into a count


@pytest.mark.parametrize(
    "bad", [False, True, 51_000.0, "51000", None, -1, []],
    ids=["False", "True", "float", "string", "null", "negative", "list"],
)
def test_a_present_but_malformed_update_count_fails(runner, bad):
    runs = _all_runs(0)
    runs[(680, 42)]["update_counter"]["updates"] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert "w680_s42: update_counter" in criterion["reason"]


BAD_COUNTERS = [
    None, [], [51_000, 0], "counter", 7, {},
    {"updates": 51_000},
    {"amp_skips": 0},
    {"updates": 51_000, "amp_skips": 0, "extra": 1},
    {"updates": -1, "amp_skips": 0},
    {"updates": 1.0, "amp_skips": 0},
    {"updates": True, "amp_skips": 0},
    {"updates": 51_000, "amp_skips": None},
]
GOOD_COUNTERS = [
    {"updates": 0, "amp_skips": 0},
    {"amp_skips": 2, "updates": 7},
    {"updates": 51_000, "amp_skips": 0},
]
BAD_HISTORIES = [
    None, [], {}, True, "complete",
    {"complete": True},
    {"restarted_at_epoch": None},
    {"complete": True, "restarted_at_epoch": None, "note": 1},
    {"complete": 1, "restarted_at_epoch": None},          # an int is not a bool
    {"complete": "yes", "restarted_at_epoch": None},
    {"complete": None, "restarted_at_epoch": None},
    {"complete": True, "restarted_at_epoch": 3},          # complete AND restarted
    {"complete": True, "restarted_at_epoch": 0},
    {"complete": False, "restarted_at_epoch": None},      # incomplete with no origin
    {"complete": False, "restarted_at_epoch": -1},
    {"complete": False, "restarted_at_epoch": True},
    {"complete": False, "restarted_at_epoch": 1.0},
    {"complete": False, "restarted_at_epoch": "2"},
]
GOOD_HISTORIES = [
    COMPLETE,
    {"complete": False, "restarted_at_epoch": 0},
    {"complete": False, "restarted_at_epoch": 7},
]


@pytest.mark.parametrize("bad", BAD_COUNTERS, ids=lambda value: repr(value)[:40])
def test_a_malformed_counter_object_fails_criterion_7(runner, bad):
    runs = _all_runs(0)
    runs[(1024, 42)]["update_counter"] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert "w1024_s42: update_counter" in criterion["reason"]


@pytest.mark.parametrize("bad", BAD_HISTORIES, ids=lambda value: repr(value)[:40])
def test_a_malformed_history_fails_criterion_7(runner, bad):
    """
    Both fields are checked, not a truthy flag: ``complete=True`` with a restart
    epoch contradicts itself, and ``complete=False`` needs a real restart epoch.
    """
    runs = _all_runs(0)
    runs[(1024, 42)]["update_history"] = bad

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert "w1024_s42: update_history" in criterion["reason"]


def test_empty_counter_evidence_cannot_pass_by_vacuous_truth(runner):
    """``{}`` is falsy and ``all([])`` is True; neither may turn into a pass."""
    runs = _all_runs(0)
    for record in runs.values():
        record["update_counter"], record["update_history"] = {}, {}
    assert runner.evaluate_stability(runs)["verdict"] == "fail"

    assert runner.evaluate_stability({})["verdict"] == "not_auditable"
    criterion = runner.evaluate_stability({key: {} for key in _all_runs(0)})
    assert criterion["verdict"] == "not_auditable"
    assert len(criterion["evidence_gaps"]) == len(WIDTHS) * len(SEEDS)


def test_the_consumer_validates_exactly_what_the_trainers_parsers_validate(runner, mlm_train):
    """
    The two sides state one schema twice (this harness cannot import the trainer),
    so pin them together: a counter or history the trainer would refuse to write
    is invalid evidence here, and one it accepts is not reported as malformed.
    """
    for value in [*BAD_COUNTERS, *GOOD_COUNTERS]:
        try:
            mlm_train.parse_update_counter(value)
            trainer_accepts = True
        except ValueError:
            trainer_accepts = False
        runs = _all_runs(0)
        runs[(680, 42)]["update_counter"] = value
        rejected = any(
            "update_counter" in item for item in runner.evaluate_stability(runs)["invalid_evidence"]
        )
        assert rejected == (not trainer_accepts), value

    for value in [*BAD_HISTORIES, *GOOD_HISTORIES]:
        try:
            mlm_train.parse_update_history(value)
            trainer_accepts = True
        except ValueError:
            trainer_accepts = False
        runs = _all_runs(0)
        runs[(680, 42)]["update_history"] = value
        rejected = any(
            "update_history" in item for item in runner.evaluate_stability(runs)["invalid_evidence"]
        )
        assert rejected == (not trainer_accepts), value


def test_the_counter_field_names_are_the_trainers(runner, mlm_train):
    assert runner.UPDATE_COUNTER_FIELD == mlm_train.UPDATE_COUNTER_KEY
    assert runner.UPDATE_HISTORY_FIELD == mlm_train.UPDATE_HISTORY_KEY
    assert runner._COUNTER_KEYS == frozenset(mlm_train.UPDATE_COUNTER)
    assert runner._HISTORY_KEYS == frozenset(mlm_train.UPDATE_HISTORY)


# -- observed failure versus absent evidence ------------------------------- #
def test_recorded_amp_skips_fail_and_name_the_arm(runner):
    runs = _all_runs(0)
    runs[(1024, 31415)]["update_counter"]["amp_skips"] = 37

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert criterion["amp_skips"]["w1024_s31415"] == 37
    assert "w1024_s31415: 37 AMP-skipped" in criterion["reason"]


@pytest.mark.parametrize("updates", [FROZEN_UPDATES - 1, FROZEN_UPDATES + 1, 0])
def test_a_complete_history_must_show_exactly_the_frozen_update_total(runner, updates):
    """
    The provenance file DECLARES 51,000 and `bind_runs` checks the declaration. The
    counter is the observation: a shorter (or longer) run does not pass because its
    schedule said otherwise.
    """
    runs = _all_runs(0)
    runs[(680, 42)]["update_counter"]["updates"] = updates

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert f"{updates:,} applied updates, not the frozen 51,000" in criterion["reason"]


def test_a_substituted_tiny_budget_is_judged_on_the_same_rule(runner, monkeypatch):
    """The consumer reads the module's budget at call time; a test may declare a tiny one openly."""
    monkeypatch.setattr(runner, "TOTAL_UPDATES", 12)

    assert runner.evaluate_stability(_all_runs(0, updates=12))["verdict"] == "pass"
    shorter = runner.evaluate_stability(_all_runs(0, updates=11))
    assert shorter["verdict"] == "fail"
    assert shorter["expected_updates"] == 12


def test_counters_without_a_history_are_not_lifetime_totals(runner):
    runs = _all_runs(0)
    del runs[(680, 42)]["update_history"]

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "not_auditable"
    assert "w680_s42: update_history is missing" in criterion["reason"]


def test_a_history_without_counters_has_nothing_to_qualify(runner):
    runs = _all_runs(0)
    del runs[(680, 42)]["update_counter"]

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "not_auditable"
    assert "w680_s42: update_counter is missing" in criterion["reason"]


def test_an_incomplete_history_is_a_lower_bound_never_authoritative(runner):
    """
    A resume from a checkpoint with no counters restarts them at zero. Zero skips
    and a full update total read off such a record say nothing about the whole
    run -- even when the number happens to be exactly 51,000.
    """
    incomplete = {"complete": False, "restarted_at_epoch": 1}
    runs = _all_runs(0, history=incomplete)

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "not_auditable"
    assert "lower bound" in criterion["reason"]
    assert set(map(json.dumps, criterion["update_history"].values())) == {json.dumps(incomplete)}


def test_recorded_skips_still_fail_beside_an_incomplete_history(runner):
    """A positive count is a lower bound too, so the incompleteness cannot hide it."""
    runs = _all_runs(0, history={"complete": False, "restarted_at_epoch": 2})
    runs[(680, 42)]["update_counter"]["amp_skips"] = 3

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert "w680_s42: 3 AMP-skipped" in criterion["reason"]
    assert any("lower bound" in gap for gap in criterion["evidence_gaps"])


def test_observed_failure_outranks_an_arm_with_no_counters(runner):
    """One valid positive skip count and another arm that recorded nothing: still a
    fail, and the evidence gap is reported beside it rather than instead of it."""
    runs = _all_runs(0)
    runs[(1024, 31415)]["update_counter"]["amp_skips"] = 37
    for key in ("update_counter", "update_history"):
        del runs[(680, 42)][key]

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert "w1024_s31415: 37 AMP-skipped" in criterion["reason"]
    assert "additionally not auditable" in criterion["reason"]
    assert any(gap.startswith("w680_s42:") for gap in criterion["evidence_gaps"])


def test_a_mandatory_null_outranks_missing_counters(runner):
    runs = _all_runs(None)  # no arm recorded counters
    runs[(680, 42)]["train"]["loss"] = None

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert criterion["metrics_finite"] is False
    assert "w680_s42: train.loss=None" in criterion["reason"]
    assert len(criterion["evidence_gaps"]) == len(WIDTHS) * len(SEEDS)


def test_a_malformed_counter_outranks_missing_training_metrics(runner):
    runs = _all_runs(0)
    del runs[(680, 42)]["train"]
    runs[(1024, 42)]["update_history"] = {"complete": True, "restarted_at_epoch": 3}

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert any("no train metrics" in gap for gap in criterion["evidence_gaps"])


# -- the reader: the final train_eval record, and only that ---------------- #
def _write_log(run_dir: Path, records: list) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return run_dir


@pytest.mark.parametrize("val", [{}, None, [], "val"], ids=["empty", "null", "list", "string"])
def test_a_final_record_without_validation_is_refused_not_replaced_by_an_earlier_one(
    runner, tmp_path: Path, val
):
    """
    The old reader filtered on a truthy ``val``, so a final epoch whose ``val`` was
    empty silently fell back to epoch 1 -- an intermediate record presented as the
    step-51,000 result.
    """
    earlier = _final_record(0.46, 0.68, 0.013, 0)
    later = {**_final_record(0.47, 0.67, 0.014, 0), "epoch": 2, "val": val}
    run = _write_log(tmp_path / "j11_w680_s42", [earlier, later])

    with pytest.raises(runner.LaunchRefused, match="final train_eval record .*epoch 2"):
        runner.read_final_metrics(run)


def test_a_final_record_with_no_val_key_is_refused(runner, tmp_path: Path):
    later = {**_final_record(0.47, 0.67, 0.014, 0), "epoch": 2}
    del later["val"]
    run = _write_log(
        tmp_path / "j11_w680_s42", [_final_record(0.46, 0.68, 0.013, 0), later]
    )

    with pytest.raises(runner.LaunchRefused, match="final train_eval record"):
        runner.read_final_metrics(run)


def test_the_last_train_eval_record_is_the_final_one(runner, tmp_path: Path):
    first = {**_final_record(0.40, 0.70, 0.010, 0), "epoch": 1}
    last = {**_final_record(0.47, 0.67, 0.014, 0), "epoch": 2}
    run = _write_log(tmp_path / "j11_w680_s42", [first, last])

    assert runner.read_final_metrics(run) == last


def test_a_later_pretrain_eval_row_is_ignored_and_the_real_final_record_kept(
    runner, tmp_path: Path
):
    """
    A resume of an already-finished run appends a ``pretrain_eval`` row before the
    budget check ends it. That row is not an epoch result and must not displace the
    last ``train_eval`` record.
    """
    final = _final_record(0.46, 0.68, 0.013, 0)
    sentinel = {"epoch": 0, "phase": "pretrain_eval", "training_stage": "base",
                "pretrain_val": {"loss": 9.9}}
    run = _write_log(tmp_path / "j11_w680_s42", [sentinel, final, sentinel])

    assert runner.read_final_metrics(run) == final


def test_a_log_with_no_train_eval_row_is_refused(runner, tmp_path: Path):
    """A phaseless row is not a supported positive format, even with a ``val`` in it."""
    run = _write_log(
        tmp_path / "j11_w680_s42",
        [{"epoch": 1, "val": _val_metrics(0.46, 0.68, 0.013)},
         {"epoch": 0, "phase": "pretrain_eval", "pretrain_val": {}}],
    )

    with pytest.raises(runner.LaunchRefused, match="no validation record"):
        runner.read_final_metrics(run)


def test_a_torn_log_line_is_refused_not_a_crash(runner, tmp_path: Path):
    run = _write_log(tmp_path / "j11_w680_s42", [_final_record(0.46, 0.68, 0.013, 0)])
    with open(run / "metrics.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"epoch": 2, "phase": "train_eval", "tra')

    with pytest.raises(runner.LaunchRefused, match="line 2 is not valid JSON"):
        runner.read_final_metrics(run)


def test_the_reader_returns_the_record_untouched_and_the_hash_binds_it(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """`bind_runs` hashes the raw record, so nothing on the path may rewrite it."""
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    run = tmp_path / "j11_w680_s42"
    raw = json.loads((run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])

    assert runner.read_final_metrics(run) == raw
    report = runner.compare(tmp_path, preflight(), memory_probe())
    bound = {(r["width"], r["seed"]): r["final_metrics_sha256"] for r in report["runs"]}
    assert bound[(680, 42)] == runner.canonical_sha256(raw)


# -- the arithmetic's prerequisites: a clear refusal, never a TypeError ----- #
VALIDATION_FIELDS = [
    "mlm_loss",
    "hcdr3_token_acc",
    "hcdr3_span_exact_match",
    "hcdr3_target_tokens",
    "hcdr3_valid_spans",
]


@pytest.mark.parametrize("field", VALIDATION_FIELDS)
@pytest.mark.parametrize(
    "bad",
    [None, float("nan"), float("inf"), True, "0.5", "missing"],
    ids=["null", "nan", "inf", "bool", "string", "missing"],
)
def test_an_unusable_validation_field_is_refused_by_run_and_field(
    runner, tmp_path: Path, make_results, preflight, memory_probe, field, bad
):
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    mutate = _drop("val", field) if bad == "missing" else _set("val", field, value=bad)
    _edit_final_record(tmp_path, "j11_w680_s31415", mutate)

    with pytest.raises(runner.LaunchRefused, match=rf"j11_w680_s31415: val\.{field}"):
        runner.compare(tmp_path, preflight(), memory_probe())


@pytest.mark.parametrize(
    "field, bad",
    [
        ("hcdr3_token_acc", 1.5), ("hcdr3_token_acc", -0.1),
        ("hcdr3_span_exact_match", 2.0),
        ("hcdr3_target_tokens", 0.0), ("hcdr3_target_tokens", -5.0),
        ("hcdr3_target_tokens", 12.5), ("hcdr3_valid_spans", 0),
    ],
)
def test_an_out_of_range_validation_field_is_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe, field, bad
):
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    _edit_final_record(tmp_path, "j11_w1024_s42", _set("val", field, value=bad))

    with pytest.raises(runner.LaunchRefused, match=rf"j11_w1024_s42: val\.{field}"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_equal_zero_denominators_are_refused_even_though_the_masks_agree(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """Equal zeros pass the paired-mask equality check but supply no observations."""
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    for run in ("j11_w680_s42", "j11_w1024_s42"):
        _edit_final_record(tmp_path, run, _set("val", "hcdr3_target_tokens", value=0.0))
        _edit_final_record(tmp_path, run, _set("val", "hcdr3_valid_spans", value=0.0))

    with pytest.raises(runner.LaunchRefused) as refused:
        runner.compare(tmp_path, preflight(), memory_probe())

    message = str(refused.value)
    for run in ("j11_w680_s42", "j11_w1024_s42"):  # every problem at once, not the first
        assert f"{run}: val.hcdr3_target_tokens=0.0" in message
        assert f"{run}: val.hcdr3_valid_spans=0.0" in message


def test_integer_valued_validation_counts_are_accepted_as_ints_or_floats(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """The trainer's counts are integer-valued floats; the optimizer counters' strict-int rule is not theirs."""
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    for width in WIDTHS:
        for seed in SEEDS:
            run = f"j11_w{width}_s{seed}"
            _edit_final_record(tmp_path, run, _set("val", "hcdr3_target_tokens", value=772352))
            _edit_final_record(tmp_path, run, _set("val", "hcdr3_valid_spans", value=496))

    report = runner.compare(tmp_path, preflight(), memory_probe())

    assert report["paired_masks_verified"] is True
    assert _criteria(report)[7]["verdict"] == "pass"


# --------------------------------------------------------------------------- #
# Numbers a float cannot hold, and arithmetic that leaves the float range
#
# A JSON integer is always finite, but this comparison is float arithmetic:
# `10**400` raises OverflowError the moment it meets a float. Finite floats can
# also leave the range (`1e308 - -1e308`), or have a sum that overflows while
# their mean does not. These drive the real `paired_rows` -> `evaluate_quality`
# path (and `compare` where files matter); nothing in the arithmetic is mocked.
# --------------------------------------------------------------------------- #
HUGE = [10**400, -(10**400)]
HUGE_IDS = ["positive", "negative"]
FLOAT_MAX = sys.float_info.max


def _loss_criterion(runner, runs: dict) -> dict:
    """Criterion 5, computed by the real `paired_rows` -> `evaluate_quality` path."""
    quality = runner.evaluate_quality(runner.paired_rows(runs))
    return next(c for c in quality if c["number"] == 5)


def test_ordinary_paired_arithmetic_is_unchanged_bit_for_bit(runner):
    losses = (0.68, 0.7, 0.71)
    runs = _all_runs(0)
    for seed, loss in zip(SEEDS, losses):
        runs[(680, seed)]["val"]["mlm_loss"] = loss
        runs[(1024, seed)]["val"]["mlm_loss"] = loss + 0.004

    rows = runner.paired_rows(runs)
    criterion = _loss_criterion(runner, runs)

    deltas = [row["mlm_loss_delta_nats"] for row in rows]
    assert deltas == [(loss + 0.004) - loss for loss in losses]
    assert criterion["measured"] == sum(deltas) / len(deltas)  # equality, not approx
    assert criterion["verdict"] == "pass"


def test_integer_losses_stay_accepted(runner):
    runs = _all_runs(0)
    for (width, _), record in runs.items():
        record["val"]["mlm_loss"] = 3 if width == 680 else 2

    criterion = _loss_criterion(runner, runs)

    assert criterion["measured"] == -1.0
    assert criterion["verdict"] == "pass"


@pytest.mark.parametrize(
    "value, usable",
    [
        (0, True), (3, True), (-3, True), (0.5, True), (772352.0, True),
        (2**60 + 1, True), (10**308, True), (-(10**308), True),
        (10**400, False), (-(10**400), False), (2**1024, False), (2**1024 - 1, False),
        (True, False), (False, False), (None, False), ("1.0", False),
        (float("nan"), False), (float("inf"), False), (float("-inf"), False),
    ],
)
def test_a_metric_must_be_a_finite_number_a_float_can_hold(runner, value, usable):
    assert runner._finite_number(value) is usable


@pytest.mark.parametrize("field", VALIDATION_FIELDS)
@pytest.mark.parametrize("huge", HUGE, ids=HUGE_IDS)
def test_an_integer_too_large_for_a_float_is_refused_by_run_and_field(runner, field, huge):
    runs = _all_runs(0)
    runs[(1024, 271828)]["val"][field] = huge

    with pytest.raises(
        runner.LaunchRefused,
        match=rf"j11_w1024_s271828: val\.{field}=<(negative )?integer of \d+ bits>",
    ):
        runner.paired_rows(runs)


@pytest.mark.parametrize("huge", HUGE, ids=HUGE_IDS)
def test_an_oversized_loss_in_a_full_comparison_is_refused_not_an_overflow_error(
    runner, tmp_path: Path, make_results, preflight, memory_probe, huge
):
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    _edit_final_record(tmp_path, "j11_w1024_s42", _set("val", "mlm_loss", value=huge))

    with pytest.raises(runner.LaunchRefused, match=r"j11_w1024_s42: val\.mlm_loss"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_an_oversized_report_denominator_on_every_run_is_refused_before_the_report(runner):
    """Equal on both arms, so the mask check would pass; the report would then format it."""
    runs = _all_runs(0)
    for record in runs.values():
        record["val"]["hcdr3_valid_spans"] = 10**400

    with pytest.raises(runner.LaunchRefused) as refused:
        runner.paired_rows(runs)

    message = str(refused.value)
    for width in WIDTHS:
        for seed in SEEDS:  # every run, not just the first
            assert f"j11_w{width}_s{seed}: val.hcdr3_valid_spans=<integer of" in message


def test_an_oversized_report_denominator_in_a_full_comparison_is_refused(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    for width in WIDTHS:
        for seed in SEEDS:
            _edit_final_record(
                tmp_path, f"j11_w{width}_s{seed}",
                _set("val", "hcdr3_valid_spans", value=10**400),
            )

    with pytest.raises(runner.LaunchRefused, match=r"j11_w680_s42: val\.hcdr3_valid_spans"):
        runner.compare(tmp_path, preflight(), memory_probe())


def test_a_large_exact_count_a_float_can_hold_is_accepted_and_reported_exactly(runner):
    """`2**60 + 1` is not a float; the note must still say the count that was recorded."""
    spans = 2**60 + 1
    runs = _all_runs(0)
    for record in runs.values():
        record["val"]["hcdr3_target_tokens"] = spans
        record["val"]["hcdr3_valid_spans"] = spans

    rows = runner.paired_rows(runs)
    note = next(c for c in runner.evaluate_quality(rows) if c["number"] == 6)["note"]

    assert type(rows[0]["hcdr3_valid_spans"]) is int and rows[0]["hcdr3_valid_spans"] == spans
    assert f"{spans} valid spans" in note


def test_a_representable_mean_of_huge_deltas_stays_finite_and_correct(runner):
    """Each delta is -1e308 and so is their mean, but their SUM leaves the float range."""
    runs = _all_runs(0)
    for (width, _), record in runs.items():
        record["val"]["mlm_loss"] = 1e308 if width == 680 else 1.0

    criterion = _loss_criterion(runner, runs)

    assert criterion["measured"] == -1e308
    assert criterion["verdict"] == "pass"


def test_a_full_comparison_of_huge_representable_losses_reports_only_finite_numbers(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    losses = {**{(680, seed): 1e308 for seed in SEEDS}, **{(1024, seed): 1.0 for seed in SEEDS}}
    make_results(tmp_path, _sweep(0.015), mlm_loss=losses, amp_skips=_clean_skips())

    report = runner.compare(tmp_path, preflight(), memory_probe())

    json.dumps(report, allow_nan=False)  # raises on any NaN or Infinity anywhere in the report
    assert _criteria(report)[5]["measured"] == -1e308
    assert report["means"]["mlm_loss_680"] == 1e308
    assert report["means"]["mlm_loss_1024"] == 1.0


def test_the_mean_is_the_plain_mean_unless_the_sum_overflows(runner):
    ordinary = [0.1, 0.2, 0.3]
    assert runner._mean(ordinary) == sum(ordinary) / len(ordinary)  # same bits as before
    assert runner._mean([1, 2, 4]) == 7 / 3
    assert runner._mean([FLOAT_MAX] * 3) == FLOAT_MAX
    assert runner._mean([-FLOAT_MAX] * 3) == -FLOAT_MAX
    # The float sum is infinite whatever the order; the true mean is 1e308 / 2.
    assert runner._mean([1e308, 1e308, 1e308, -1e308]) == 1e308 / 2


# Exact integers and floats in one list. `sum` adds the integers exactly, so
# `10**308 + 10**308` is an integer no float can hold, and adding a float to it
# raises OverflowError instead of saturating to infinity the way float + float
# does. Every addend is a number a float can hold and the true mean is
# representable, so the answer is the exact mean rounded once. Each expected
# value is an int / int true division, which Python rounds correctly -- an oracle
# that shares nothing with the Fraction path under test.
MIXED_LOSSES = [10**308, 10**308, 1.0]


@pytest.mark.parametrize(
    "values, expected",
    [
        ([10**308, 10**308, 1.0], (2 * 10**308 + 1) / 3),  # the integer partial sum overflows
        ([1.0, 10**308, 10**308], (2 * 10**308 + 1) / 3),  # float first: inf, not an exception
        ([10**308, 1.0, 10**308], (2 * 10**308 + 1) / 3),
        ([-(10**308), -(10**308), -1.0], -(2 * 10**308 + 1) / 3),  # the sign is symmetric
        ([10**308, 10**308, 1.0, -(10**308)], (10**308 + 1) / 4),  # cancellation after the overflow
        ([10**308, 1e308, 1e308], (10**308 + 2 * int(1e308)) / 3),  # int + float sums to inf
        ([10**308, 10**308, -(10**308)], 10**308 / 3),  # all integers: exact, no fallback needed
        ([10**308] * 3, 1e308),  # homogeneous huge values keep their value
        ([-(10**308)] * 3, -1e308),
        ([1e308, 1e308, -1e308], 1e308 / 3),  # float sum overflows, then cancels
        ([5e-324] * 3, 5e-324),  # the smallest subnormal survives the division
    ],
)
def test_the_mean_of_finite_integers_and_floats_is_the_exact_mean_rounded_once(
    runner, values, expected
):
    mean = runner._mean(values)

    assert math.isfinite(mean)
    assert mean == expected


def test_a_finite_sum_keeps_the_plain_float_mean_even_where_exact_arithmetic_rounds_differently(
    runner,
):
    """
    The exact path is only for a sum that overflows. Where the plain sum is finite
    its mean is the answer, whichever interpreter's ``sum`` produced it; the
    margin test below pins the one list for which that matters at the threshold.
    """
    values = [0.01, 0.009999999999999998, 0.010000000000000005]

    assert runner._mean(values) == sum(values) / len(values)  # bit-for-bit, on any interpreter
    assert runner._mean([1, 0.5, 2**60 + 1]) == sum([1, 0.5, 2**60 + 1]) / 3


def _paired_losses(narrow: list, wide: list) -> dict:
    """Six final records whose validation MLM losses are ``narrow`` (680) and ``wide`` (1024), by seed."""
    runs = _all_runs(0)
    for seed, low, high in zip(SEEDS, narrow, wide):
        runs[(680, seed)]["val"]["mlm_loss"] = low
        runs[(1024, seed)]["val"]["mlm_loss"] = high
    return runs


@pytest.mark.skipif(
    sys.version_info >= (3, 12),
    reason="3.12 made sum() compensated, so the plain mean of this list is itself 1 ulp higher",
)
def test_the_ordinary_threshold_rounding_case_still_lands_exactly_on_the_margin(runner):
    values = [0.01, 0.009999999999999998, 0.010000000000000005]
    runs = _paired_losses([0.0, 0.0, 0.0], values)

    criterion = _loss_criterion(runner, runs)

    assert [row["mlm_loss_delta_nats"] for row in runner.paired_rows(runs)] == values
    assert criterion["measured"] == 0.01 and criterion["verdict"] == "pass"
    assert math.fsum(values) / 3 > 0.01  # the correctly rounded mean would have failed the margin


@pytest.mark.parametrize("sign", [1, -1], ids=["regression", "improvement"])
def test_integer_deltas_beside_a_float_delta_still_average_through_the_real_path(runner, sign):
    """
    The confirmed defect. The 680 losses are the integer 0, so ``paired_rows`` keeps
    the integer deltas (``10**308 - 0`` stays an int) and the mean sees a mixed
    list. A narrow FLOAT 0.0 would have turned every delta into a float and hidden it.
    """
    wide = [sign * value for value in MIXED_LOSSES]
    with pytest.raises(OverflowError):  # the premise: unguarded, this input is a crash, not a wrong number
        sum(wide)
    runs = _paired_losses([0, 0, 0], wide)

    rows = runner.paired_rows(runs)
    criterion = _loss_criterion(runner, runs)

    deltas = [row["mlm_loss_delta_nats"] for row in rows]
    assert deltas == wide and [type(delta) for delta in deltas] == [int, int, float]
    expected = sign * (2 * 10**308 + 1) / 3
    assert math.isfinite(criterion["measured"]) and criterion["measured"] == expected
    assert criterion["verdict"] == ("fail" if sign > 0 else "pass")
    # The raw evidence was read, never coerced in place.
    losses = [runs[(1024, seed)]["val"]["mlm_loss"] for seed in SEEDS]
    assert losses == wide and [type(loss) for loss in losses] == [int, int, float]


def test_a_full_comparison_with_integer_and_float_losses_reports_the_exact_mean(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    losses = {
        **{(680, seed): 0 for seed in SEEDS},
        **{(1024, seed): value for seed, value in zip(SEEDS, MIXED_LOSSES)},
    }
    make_results(tmp_path, _sweep(0.015), mlm_loss=losses, amp_skips=_clean_skips())

    report = runner.compare(tmp_path, preflight(), memory_probe())

    json.dumps(report, allow_nan=False)  # raises on any NaN or Infinity anywhere in the report
    expected = (2 * 10**308 + 1) / 3
    assert _criteria(report)[5]["measured"] == expected
    assert _criteria(report)[5]["verdict"] == "fail"
    assert report["means"]["mlm_loss_1024"] == expected
    assert report["means"]["mlm_loss_680"] == 0.0
    assert report["selected_width"] == 680 and report["width_1024_promoted"] is False
    assert [row["mlm_loss_delta_nats"] for row in report["per_seed"]] == MIXED_LOSSES


@pytest.mark.parametrize(
    "narrow, wide",
    [(-1e308, 1e308), (-(10**308), 10**308), (-1e308, 10**308)],
    ids=["floats", "ints", "mixed"],
)
def test_finite_losses_with_an_unrepresentable_difference_are_refused(runner, narrow, wide):
    runs = _all_runs(0)
    runs[(680, 31415)]["val"]["mlm_loss"] = narrow
    runs[(1024, 31415)]["val"]["mlm_loss"] = wide

    with pytest.raises(
        runner.LaunchRefused,
        match=r"j11_w1024_s31415: val\.mlm_loss=.*j11_w680_s31415: val\.mlm_loss=.*seed 31415",
    ):
        runner.paired_rows(runs)


def test_an_unrepresentable_loss_difference_in_a_full_comparison_is_refused_not_published(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    losses = {(680, 42): -1e308, (1024, 42): 1e308}
    make_results(tmp_path, _sweep(0.015), mlm_loss=losses, amp_skips=_clean_skips())

    with pytest.raises(runner.LaunchRefused, match=r"j11_w1024_s42: val\.mlm_loss"):
        runner.compare(tmp_path, preflight(), memory_probe())


@pytest.mark.parametrize("huge", HUGE, ids=HUGE_IDS)
@pytest.mark.parametrize("block, field", MANDATORY_METRICS)
def test_a_mandatory_metric_no_float_can_hold_fails_criterion_7_by_name(
    runner, block, field, huge
):
    """The stability audit shares the metric rule; it names the value without printing it."""
    runs = _all_runs(0)
    runs[(1024, 31415)][block][field] = huge

    criterion = runner.evaluate_stability(runs)

    assert criterion["verdict"] == "fail"
    assert f"w1024_s31415: {block}.{field}=<" in criterion["reason"]


def test_exact_integer_optimizer_counters_are_not_held_to_the_float_range(runner):
    """The float rule is for metrics. A counter is an exact integer, judged as one."""
    huge = 10**400

    wrong_total = runner.evaluate_stability(_all_runs(0, updates=huge))
    skipped = runner.evaluate_stability(_all_runs(huge))

    assert wrong_total["verdict"] == "fail" and wrong_total["invalid_evidence"] == []
    assert wrong_total["updates"]["w680_s42"] == huge
    assert skipped["verdict"] == "fail" and skipped["invalid_evidence"] == []
    assert skipped["amp_skips"]["w680_s42"] == huge


def test_a_null_train_loss_in_a_full_comparison_fails_criterion_7_and_selects_680(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())
    _edit_final_record(tmp_path, "j11_w1024_s271828", _set("train", "loss", value=None))

    report = runner.compare(tmp_path, preflight(), memory_probe())

    criterion = _criteria(report)[7]
    assert criterion["verdict"] == "fail"
    assert report["selected_width"] == 680
    assert report["width_1024_promoted"] is False
    assert "w1024_s271828: train.loss=None" in criterion["reason"]


def test_missing_counters_do_not_demote_a_clean_report_to_an_error(
    runner, tmp_path: Path, make_results, preflight, memory_probe
):
    """The state of the six executed runs: a usable report whose criterion 7 is an honest gap."""
    make_results(tmp_path, _sweep(0.015))

    report = runner.compare(tmp_path, preflight(), memory_probe())

    criterion = _criteria(report)[7]
    assert criterion["verdict"] == "not_auditable"
    assert criterion["metrics_finite"] is True
    assert set(criterion["amp_skips"].values()) == {None}
    assert report["criteria_not_auditable"] == [7]


# --------------------------------------------------------------------------- #
# Producer round trip: the REAL serializer, the REAL reader, the REAL criterion
# --------------------------------------------------------------------------- #
@pytest.fixture
def mlm_train(project_root: Path):
    from smallAntibodyGen.tests.test_train_infra import load_mlm_train_module

    return load_mlm_train_module(project_root)


def _through_trainer(mlm_train, root: Path, edit=None) -> None:
    """
    Re-write every run's log through ``mlm_train.append_metrics_jsonl``.

    ``pair_acc`` is set to NaN in both objects, which is what the trainer computes
    for an epoch with no pair labels; the serializer turns it into ``null``. The
    ``edit(run_name, record)`` hook can then plant a failure the same way a real
    one would arrive -- as a float the serializer has to deal with.
    """
    for run in sorted(root.glob("j11_w*_s*")):
        path = run / "metrics.jsonl"
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        path.unlink()
        for record in records:
            if record.get("phase") == "train_eval":
                for block in ("train", "val"):
                    record[block]["pair_acc"] = float("nan")
                if edit is not None:
                    edit(run.name, record)
            mlm_train.append_metrics_jsonl(run, record)


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "+inf", "-inf"]
)
def test_a_diverged_training_loss_survives_the_trainers_serializer_and_fails_criterion_7(
    runner, mlm_train, tmp_path: Path, make_results, preflight, memory_probe, bad
):
    """
    The confirmed defect, end to end. ``train.loss`` goes in as NaN / +Inf / -Inf;
    ``append_metrics_jsonl`` writes strict JSON, so it comes out as ``null``;
    ``read_final_metrics`` returns that null; ``evaluate_stability`` must not count
    it as finite.
    """
    make_results(tmp_path, _sweep(0.015), amp_skips=_clean_skips())

    def diverge(name: str, record: dict) -> None:
        if name == "j11_w1024_s42":
            record["train"]["loss"] = bad

    _through_trainer(mlm_train, tmp_path, edit=diverge)

    raw = (tmp_path / "j11_w1024_s42" / "metrics.jsonl").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw  # strict JSON from the producer
    final = runner.read_final_metrics(tmp_path / "j11_w1024_s42")
    assert final["train"]["loss"] is None              # the failure arrives as a null...
    assert final["train"]["pair_acc"] is None          # ...beside a legitimate one

    report = runner.compare(tmp_path, preflight(), memory_probe())
    criterion = _criteria(report)[7]
    assert criterion["verdict"] == "fail"
    assert criterion["metrics_finite"] is False
    assert "w1024_s42: train.loss=None" in criterion["reason"]
    assert not any("pair_acc" in item for item in criterion["invalid_evidence"])
    assert report["selected_width"] == 680


def test_records_the_trainer_wrote_with_its_own_counters_pass_criterion_7(
    runner, mlm_train, tmp_path: Path, make_results, preflight, memory_probe
):
    """
    The positive control for the round trip: same serializer, same reader, no
    failure planted, counters taken from the trainer's own ``update_evidence()``.
    """
    make_results(tmp_path, _sweep(0.015))  # fixture carries NO counters...
    mlm_train.reset_update_counter()
    mlm_train.restore_update_counter({"updates": FROZEN_UPDATES, "amp_skips": 0}, COMPLETE)

    def stamp(name: str, record: dict) -> None:
        record.update(mlm_train.update_evidence())  # ...the trainer supplies them

    _through_trainer(mlm_train, tmp_path, edit=stamp)

    final = runner.read_final_metrics(tmp_path / "j11_w680_s42")
    assert final["update_counter"] == {"updates": FROZEN_UPDATES, "amp_skips": 0}
    assert final["update_history"] == COMPLETE
    criterion = _criteria(runner.compare(tmp_path, preflight(), memory_probe()))[7]
    assert criterion["verdict"] == "pass", criterion["reason"]
    assert criterion["metrics_finite"] is True


def test_trainer_written_counters_with_skips_or_an_incomplete_history_do_not_pass(
    runner, mlm_train, tmp_path: Path, make_results, preflight, memory_probe
):
    make_results(tmp_path, _sweep(0.015))
    mlm_train.reset_update_counter()
    mlm_train.restore_update_counter({"updates": FROZEN_UPDATES, "amp_skips": 0}, COMPLETE)
    complete = mlm_train.update_evidence()
    mlm_train.restore_update_counter(
        {"updates": FROZEN_UPDATES, "amp_skips": 0},
        {"complete": False, "restarted_at_epoch": 1},
    )
    partial = mlm_train.update_evidence()
    mlm_train.restore_update_counter({"updates": FROZEN_UPDATES, "amp_skips": 4}, COMPLETE)
    skipped = mlm_train.update_evidence()

    def stamp(name: str, record: dict) -> None:
        record.update({"j11_w680_s42": partial, "j11_w1024_s42": skipped}.get(name, complete))

    _through_trainer(mlm_train, tmp_path, edit=stamp)

    criterion = _criteria(runner.compare(tmp_path, preflight(), memory_probe()))[7]
    assert criterion["verdict"] == "fail"  # the recorded skips win...
    assert "w1024_s42: 4 AMP-skipped" in criterion["reason"]
    assert any("w680_s42" in gap and "lower bound" in gap for gap in criterion["evidence_gaps"])
    assert criterion["amp_skips"]["w680_s42"] == 0  # ...and the partial count stays a lower bound


def test_trainer_zero_denominator_hcdr3_rates_are_null_and_accepted_in_training(
    runner, mlm_train, tmp_path: Path, make_results, preflight, memory_probe
):
    """The producer's own "nothing to measure": NaN rates over zero counts, written as null."""
    empty = mlm_train.finalize_hcdr3_metrics(
        {"hcdr3_correct_tokens": 0, "hcdr3_target_tokens": 0,
         "hcdr3_exact_matches": 0, "hcdr3_valid_spans": 0}
    )
    assert math.isnan(empty["hcdr3_token_acc"]) and math.isnan(empty["hcdr3_span_exact_match"])
    make_results(tmp_path, _sweep(0.015))
    mlm_train.reset_update_counter()
    mlm_train.restore_update_counter({"updates": FROZEN_UPDATES, "amp_skips": 0}, COMPLETE)

    def stamp(name: str, record: dict) -> None:
        record["train"].update(empty)
        record.update(mlm_train.update_evidence())

    _through_trainer(mlm_train, tmp_path, edit=stamp)

    final = runner.read_final_metrics(tmp_path / "j11_w680_s42")
    assert final["train"]["hcdr3_token_acc"] is None
    assert final["train"]["hcdr3_target_tokens"] == 0.0
    criterion = _criteria(runner.compare(tmp_path, preflight(), memory_probe()))[7]
    assert criterion["verdict"] == "pass", criterion["reason"]
