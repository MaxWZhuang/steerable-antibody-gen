"""Regression tests for the fixed-update budget (B01) and its last batch (B02).

B01: `max_updates` is a budget of optimizer updates actually APPLIED, held in the
process-global `UPDATE_COUNTER`. It was not in the checkpoint, so a restarted
process counted from zero and could spend the whole budget again. The contract
pinned here:

- every checkpoint carries `update_counter = {"updates", "amp_skips"}`;
- ONLY a training resume restores it. `main` zeroes it on entry, and a weights-only
  `init_checkpoint` warm start gets its own full budget;
- a saved counter is validated before any model/optimizer state is loaded;
- a legacy checkpoint (no counter) is refused when a cap is set -- the spent budget
  is unrecoverable from the epoch index (partial epochs) or the scheduler (it does
  not step on AMP skips) -- and resumes with an explicit warning when it is not;
- a spent budget takes no optimizer step, on entry to `main`'s epoch loop or to
  `train_one_epoch`;
- the count is only a budget if it starts at the run's first update, so every
  checkpoint also carries `update_history = {"complete", "restarted_at_epoch"}`. An
  uncapped resume from a legacy checkpoint restarts the count at zero and marks it
  INCOMPLETE; that mark survives every later save and resume, and a capped resume
  refuses it (accounting and provenance -- the run fingerprint already stops a
  normal resume from adding a cap);
- a resume validates and APPLIES one captured payload. The refusal tests spy on the
  real `load_state_dict` of the model, optimizer, scheduler and scaler, not on a
  wrapper `main` might stop calling;
- a resume does not rewind the LR scheduler: its restored position follows the
  successful updates the restored weights have taken;
- a training resume that schedules the learning rate needs the SAVED position. A
  missing, malformed or counter-contradicting one is refused before any state is
  applied (a position beside an incomplete history is kept as saved); the generic
  loaders keep skipping a missing scheduler state;
- the same validated counter and history are copied into every ``train_eval`` record
  of ``metrics.jsonl`` (``update_counter`` / ``update_history``, the checkpoint's own
  keys), so J11 can audit AMP skips and the applied-update total from the retained
  log. They are LIFETIME state as of the epoch's end; the ``train`` object beside
  them describes only that epoch's (after a partial-epoch resume, the resumed
  segment's) batches. An incomplete legacy history stays incomplete in the record,
  and the J11 comparator reads it as a lower bound, never as zero skips.

B02: reaching the cap broke out of the epoch BEFORE the last batch was accumulated,
so a one-update epoch reported NaN loss and zero valid HCDR3 spans. These tests run
the real trainer on a tiny model; none of them tests a helper formula.
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch

from smallAntibodyGen.data.MLMCollator import OASSequenceDataset
from smallAntibodyGen.tests.test_train_infra import load_mlm_train_module

STEPS_PER_EPOCH = 3  # 12 training rows / batch_size 4
_REAL_GRAD_SCALER = torch.amp.GradScaler


class _Interrupt(Exception):
    """Stands in for the crash that makes a resume necessary."""


# --------------------------------------------------------------------------- #
# Fixtures and drivers
# --------------------------------------------------------------------------- #
@pytest.fixture
def mlm_train(project_root: Path):
    return load_mlm_train_module(project_root)


@pytest.fixture
def steps(mlm_train, monkeypatch):
    """Counts REAL `optimizer.step()` calls, the ground truth for 'updates applied'."""

    class CountingAdamW(torch.optim.AdamW):
        taken = 0

        def step(self, *args, **kwargs):
            type(self).taken += 1
            return super().step(*args, **kwargs)

    monkeypatch.setattr(mlm_train, "AdamW", CountingAdamW)
    return CountingAdamW


@pytest.fixture
def corpus(tmp_path: Path, write_processed_jsonl_gz) -> Path:
    rng = random.Random(0)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    records = []
    for i in range(16):
        records.append({
            "sequence": "".join(rng.choice(aa) for _ in range(30)),
            "locus": "IGH", "chain_group": "heavy",
            "split": "train" if i < 12 else "val", "length": 30,
        })
    return write_processed_jsonl_gz(tmp_path / "tiny.jsonl.gz", records)


ANNOTATED_CDR3 = "AAAAAA"


@pytest.fixture
def annotated_corpus(tmp_path: Path, write_processed_jsonl_gz) -> Path:
    """Heavy rows whose CDR3 annotation really slices the sequence (`[10:16]`)."""
    rng = random.Random(1)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    records = []
    for i in range(16):
        sequence = (
            "".join(rng.choice(aa) for _ in range(10))
            + ANNOTATED_CDR3
            + "".join(rng.choice(aa) for _ in range(14))
        )
        records.append({
            "sequence": sequence, "locus": "IGH", "chain_group": "heavy",
            "split": "train" if i < 12 else "val", "length": len(sequence),
            "cdr3_aa": ANNOTATED_CDR3, "cdr3_start_aa": 10, "cdr3_end_aa": 16,
        })
    return write_processed_jsonl_gz(tmp_path / "annotated.jsonl.gz", records)


def _cfg(mlm_train, data_path: Path, out_dir: Path, **overrides):
    params = dict(
        data_path=str(data_path), training_stage="base", output_dir=str(out_dir),
        epochs=4, batch_size=4, eval_batch_size=4, max_length=64,
        d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0,
        hcdr3_span_probability=0.0, shuffle_pair_probability=0.0,
        pair_loss_weight=0.0, learning_rate=1e-3, device="cpu",
        show_progress=False, resume_from_last=False,
    )
    params.update(overrides)
    return mlm_train.TrainConfig(**params)


def _run_main(mlm_train, cfg, *, interrupt_after_save=None):
    """
    Run `main()` with `cfg` in place of CLI parsing.

    `interrupt_after_save(name, epoch, counters)` is consulted right AFTER each
    checkpoint lands; returning True raises, which is what an interrupted run
    looks like from the outside (the file is on disk, the process is gone).
    """
    original_parse, original_save = mlm_train.parse_args, mlm_train.save_checkpoint
    mlm_train.parse_args = lambda *a, **k: cfg
    if interrupt_after_save is not None:
        def save_then_maybe_die(*args, **kwargs):
            original_save(*args, **kwargs)
            if interrupt_after_save(
                Path(kwargs["path"]).name, kwargs["epoch"], dict(mlm_train.UPDATE_COUNTER)
            ):
                raise _Interrupt

        mlm_train.save_checkpoint = save_then_maybe_die
    try:
        mlm_train.main()
    except _Interrupt:
        assert interrupt_after_save is not None
    finally:
        mlm_train.parse_args, mlm_train.save_checkpoint = original_parse, original_save


def _fresh_process(mlm_train) -> None:
    """A new process starts with zeroed counters; `main` must not rely on that."""
    mlm_train.reset_update_counter()


COMPLETE = {"complete": True, "restarted_at_epoch": None}


def _incomplete(epoch: int) -> dict:
    return {"complete": False, "restarted_at_epoch": epoch}


def _counter_in(path: Path) -> dict:
    return torch.load(path, map_location="cpu")["update_counter"]


def _history_in(path: Path) -> dict:
    return torch.load(path, map_location="cpu")["update_history"]


def _drop_counter(path: Path) -> None:
    """The shape every pre-fix checkpoint has: neither the counter nor its history."""
    payload = torch.load(path, map_location="cpu")
    payload.pop("update_counter")
    payload.pop("update_history")
    torch.save(payload, path)


def _set_counter(path: Path, value) -> None:
    payload = torch.load(path, map_location="cpu")
    payload["update_counter"] = value
    torch.save(payload, path)


def _set_history(path: Path, value) -> None:
    payload = torch.load(path, map_location="cpu")
    payload["update_history"] = value
    torch.save(payload, path)


def _drop_key(path: Path, key: str) -> None:
    payload = torch.load(path, map_location="cpu")
    payload.pop(key)
    torch.save(payload, path)


def _first_step(optimizer_state_dict: dict) -> float:
    """The `step` count of the first parameter that has optimizer state."""
    return float(next(iter(optimizer_state_dict["state"].values()))["step"])


class _StateSpy:
    """
    Records every REAL state application of a resume.

    The spies sit on the `load_state_dict` of the model, optimizer, LR scheduler
    and GradScaler classes and on `restore_rng_state`, i.e. on the calls that
    actually mutate training state. A spy on a wrapper (`load_checkpoint`) would go
    quiet the moment `main` stopped calling that wrapper and every "refused before
    any state is applied" test would pass vacuously.
    """

    def __init__(self) -> None:
        self.labels: list[str] = []
        self.payloads: dict[str, object] = {}

    def record(self, label: str, payload=None) -> None:
        self.labels.append(label)
        self.payloads[label] = payload


@pytest.fixture
def state_spy(mlm_train, monkeypatch) -> _StateSpy:
    return install_state_spy(mlm_train, monkeypatch)


def install_state_spy(mlm_train, monkeypatch) -> _StateSpy:
    """Also imported by the other resume suites, so their refusal tests spy on real application."""
    spy = _StateSpy()

    def wrap(owner, label):
        real = owner.load_state_dict

        def spied(self, state, *args, **kwargs):
            spy.record(label, state)
            return real(self, state, *args, **kwargs)

        monkeypatch.setattr(owner, "load_state_dict", spied)

    wrap(torch.nn.Module, "model")
    wrap(torch.optim.Optimizer, "optimizer")
    wrap(torch.optim.lr_scheduler.LambdaLR, "scheduler")
    wrap(_REAL_GRAD_SCALER, "scaler")  # the class, even if a test stubs `torch.amp.GradScaler`

    real_rng = mlm_train.restore_rng_state

    def spied_rng(rng_state):
        spy.record("rng", rng_state)
        return real_rng(rng_state)

    monkeypatch.setattr(mlm_train, "restore_rng_state", spied_rng)
    return spy


def _train_records(out_dir: Path) -> list[dict]:
    lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r.get("phase") == "train_eval"]


class _Probe:
    """
    Records, per batch actually trained on, the MLM loss and its token count.

    `boost_token_id` adds a large constant to that token's logit, so the model
    "predicts" that residue everywhere: it makes the number of correct tokens a
    known quantity (every target that IS that residue) instead of chance.
    """

    def __init__(self, model, boost_token_id: int | None = None):
        self.forwards = 0
        self.batches: list[tuple[float, int]] = []
        real_forward, real_losses = model.forward_with_pairing, model.compute_losses

        def forward(*args, **kwargs):
            self.forwards += 1
            logits, pair_logits = real_forward(*args, **kwargs)
            if boost_token_id is not None:
                logits = logits.clone()
                logits[..., boost_token_id] = logits[..., boost_token_id] + 100.0
            return logits, pair_logits

        def losses(**kwargs):
            out = real_losses(**kwargs)
            self.batches.append(
                (float(out["mlm_loss"]), int((kwargs["labels"] != -100).sum()))
            )
            return out

        model.forward_with_pairing, model.compute_losses = forward, losses

    def token_weighted_loss(self) -> float:
        tokens = sum(t for _, t in self.batches)
        return sum(loss * t for loss, t in self.batches) / tokens


class _SkippingScaler:
    """GradScaler stand-in that skips the optimizer step on chosen calls (inf/NaN grads)."""

    def __init__(self, skip_calls=()):
        self.skip_calls, self.calls, self.scale_value, self._skipped = set(skip_calls), 0, 1024.0, False

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def get_scale(self):
        return self.scale_value

    def step(self, optimizer):
        self.calls += 1
        self._skipped = self.calls in self.skip_calls
        if not self._skipped:
            optimizer.step()

    def update(self):
        if self._skipped:
            self.scale_value /= 2.0

    def state_dict(self):
        return {"scale": self.scale_value}

    def load_state_dict(self, state):
        self.scale_value = state["scale"]


@pytest.fixture
def amp_skips_at(monkeypatch):
    """
    Make `main()`'s GradScaler overflow on chosen optimizer-step calls.

    `plan["calls"]` holds 1-based call numbers PER PROCESS: the scaler is built
    fresh by every `main()`, as in a restarted process, so a resumed run counts
    its calls from 1 again. Change the plan between phases to skip in each.
    """
    plan = {"calls": set()}
    monkeypatch.setattr(
        torch.amp, "GradScaler", lambda *a, **k: _SkippingScaler(skip_calls=plan["calls"])
    )
    return plan


@pytest.fixture
def lr_trace(mlm_train, monkeypatch):
    """
    One `(scheduler position, learning rate)` per REAL `optimizer.step()`, read
    immediately before the step: the position and LR the update is taken at.
    """
    seen: list[tuple[int, float]] = []
    holder: dict[str, object] = {}

    class TracingAdamW(torch.optim.AdamW):
        def step(self, *args, **kwargs):
            seen.append((holder["scheduler"].last_epoch, self.param_groups[0]["lr"]))
            return super().step(*args, **kwargs)

    real_build = mlm_train.build_lr_scheduler

    def capture(*args, **kwargs):
        holder["scheduler"] = real_build(*args, **kwargs)
        return holder["scheduler"]

    monkeypatch.setattr(mlm_train, "AdamW", TracingAdamW)
    monkeypatch.setattr(mlm_train, "build_lr_scheduler", capture)
    return seen


def _expected_lr(position: int, *, base: float, warmup: int, total: int, floor: float) -> float:
    """The documented schedule, restated: linear warmup, then half-cosine to `floor`."""
    if position < warmup:
        return base * (position + 1) / warmup
    progress = min(1.0, max(0.0, (position - warmup) / max(1, total - warmup)))
    return base * (floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * progress)))


def _epoch_parts(mlm_train, tokenizer, corpus: Path, tmp_path: Path, **overrides):
    cfg = _cfg(mlm_train, corpus, tmp_path / "run", epochs=1, **overrides)
    device = torch.device("cpu")
    torch.manual_seed(0)
    model = mlm_train.build_model(tokenizer, cfg, device)
    return dict(
        model=model,
        train_dataset=OASSequenceDataset(str(corpus), split="train"),
        tokenizer=tokenizer,
        optimizer=mlm_train.build_optimizer(model, cfg),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        scheduler=None,
        cfg=cfg,
        device=device,
    ), model


def test_fixture_geometry_matches_the_step_arithmetic(mlm_train, tokenizer, corpus):
    cfg = _cfg(mlm_train, corpus, corpus.parent / "run")
    loader = mlm_train.build_train_loader(
        OASSequenceDataset(str(corpus), split="train"), tokenizer, cfg,
        epoch=0, device=torch.device("cpu"),
    )
    assert len(loader) == STEPS_PER_EPOCH


# --------------------------------------------------------------------------- #
# B01: the counter is part of the checkpoint
# --------------------------------------------------------------------------- #
def test_save_checkpoint_persists_updates_and_amp_skips(mlm_train, tmp_path):
    cfg = mlm_train.TrainConfig(data_path="x")
    model = torch.nn.Linear(2, 2)
    optimizer = mlm_train.build_optimizer(model, cfg)
    mlm_train.UPDATE_COUNTER.update(updates=7, amp_skips=2)

    mlm_train.save_checkpoint(tmp_path / "a.pt", model, optimizer, cfg, epoch=1, val_loss=0.5)
    assert _counter_in(tmp_path / "a.pt") == {"updates": 7, "amp_skips": 2}
    assert _history_in(tmp_path / "a.pt") == COMPLETE  # a new run's count is whole

    # An explicit count wins over the global, for callers that track their own.
    mlm_train.save_checkpoint(
        tmp_path / "b.pt", model, optimizer, cfg, epoch=1, val_loss=0.5,
        update_counter={"updates": 1, "amp_skips": 0},
        update_history=_incomplete(3),
    )
    assert _counter_in(tmp_path / "b.pt") == {"updates": 1, "amp_skips": 0}
    assert _history_in(tmp_path / "b.pt") == _incomplete(3)


def test_the_global_history_is_what_a_default_save_writes(mlm_train, tmp_path):
    cfg = mlm_train.TrainConfig(data_path="x")
    model = torch.nn.Linear(2, 2)
    optimizer = mlm_train.build_optimizer(model, cfg)
    mlm_train.restore_update_counter({"updates": 2, "amp_skips": 0}, _incomplete(4))
    mlm_train.save_checkpoint(tmp_path / "a.pt", model, optimizer, cfg, epoch=5, val_loss=0.5)
    assert _history_in(tmp_path / "a.pt") == _incomplete(4)

    mlm_train.reset_update_counter()  # a new run: whole again
    assert mlm_train.UPDATE_HISTORY == COMPLETE
    mlm_train.save_checkpoint(tmp_path / "b.pt", model, optimizer, cfg, epoch=5, val_loss=0.5)
    assert _history_in(tmp_path / "b.pt") == COMPLETE


def test_a_malformed_counter_is_never_written_to_a_checkpoint(mlm_train, tmp_path):
    cfg = mlm_train.TrainConfig(data_path="x")
    model = torch.nn.Linear(2, 2)
    optimizer = mlm_train.build_optimizer(model, cfg)
    with pytest.raises(ValueError, match="update_counter"):
        mlm_train.save_checkpoint(
            tmp_path / "bad.pt", model, optimizer, cfg, epoch=1, val_loss=0.5,
            update_counter={"updates": -1, "amp_skips": 0},
        )
    with pytest.raises(ValueError, match="update_history"):
        mlm_train.save_checkpoint(
            tmp_path / "bad.pt", model, optimizer, cfg, epoch=1, val_loss=0.5,
            update_history={"complete": 1, "restarted_at_epoch": None},
        )
    assert not (tmp_path / "bad.pt").exists()
    assert not (tmp_path / "bad.pt.tmp").exists()


@pytest.mark.parametrize(
    "bad",
    [
        None, [7, 2], "7", 7, {},
        {"updates": 1},
        {"updates": 1, "amp_skips": 0, "extra": 3},
        {"updates": -1, "amp_skips": 0},
        {"updates": 1, "amp_skips": -1},
        {"updates": 1.0, "amp_skips": 0},
        {"updates": "1", "amp_skips": 0},
        {"updates": True, "amp_skips": 0},
        {"updates": 1, "amp_skips": None},
    ],
)
def test_malformed_counter_payloads_are_rejected(mlm_train, bad):
    with pytest.raises(ValueError):
        mlm_train.parse_update_counter(bad)


def test_a_valid_counter_payload_is_returned_as_plain_ints(mlm_train):
    assert mlm_train.parse_update_counter({"amp_skips": 2, "updates": 7}) == {"updates": 7, "amp_skips": 2}
    assert mlm_train.parse_update_counter({"updates": 0, "amp_skips": 0}) == {"updates": 0, "amp_skips": 0}


def test_resolve_resume_state_policy(mlm_train, tmp_path, capsys):
    path = tmp_path / "last.pt"
    capped = mlm_train.TrainConfig(data_path="x", max_updates=5)
    uncapped = mlm_train.TrainConfig(data_path="x")
    good = {"update_counter": {"updates": 4, "amp_skips": 1}, "update_history": COMPLETE}

    for cfg in (capped, uncapped):
        assert mlm_train.resolve_resume_update_state(good, cfg, path) == (
            {"updates": 4, "amp_skips": 1}, COMPLETE,
        )
        # Present-but-damaged is corruption, not a legacy file: refused either way.
        with pytest.raises(ValueError, match="malformed saved update counter"):
            mlm_train.resolve_resume_update_state(
                {**good, "update_counter": {"updates": -4, "amp_skips": 0}}, cfg, path
            )
        with pytest.raises(ValueError, match="malformed saved update counter"):
            mlm_train.resolve_resume_update_state(
                {**good, "update_history": {"complete": 1, "restarted_at_epoch": None}}, cfg, path
            )
    capsys.readouterr()

    # Legacy + cap: no silent reset.
    with pytest.raises(ValueError, match="predates update-counter persistence"):
        mlm_train.resolve_resume_update_state({}, capped, path)
    assert capsys.readouterr().out == ""

    # Legacy + no cap: zeros, said out loud, and the count is recorded as a LOWER
    # BOUND from the checkpoint's epoch so the next save cannot present it as whole.
    assert mlm_train.resolve_resume_update_state({"epoch": 2}, uncapped, path) == (
        {"updates": 0, "amp_skips": 0}, _incomplete(2),
    )
    assert "history is unavailable" in capsys.readouterr().out


def test_resolve_resume_state_keeps_an_incomplete_history_incomplete(mlm_train, tmp_path, capsys):
    path = tmp_path / "last.pt"
    capped = mlm_train.TrainConfig(data_path="x", max_updates=5)
    uncapped = mlm_train.TrainConfig(data_path="x")
    partial = {"update_counter": {"updates": 4, "amp_skips": 1}, "update_history": _incomplete(2)}

    # Uncapped: carried forward unchanged -- NOT re-based on this checkpoint's epoch.
    assert mlm_train.resolve_resume_update_state({**partial, "epoch": 9}, uncapped, path) == (
        {"updates": 4, "amp_skips": 1}, _incomplete(2),
    )
    assert "lower bound" in capsys.readouterr().out
    # Capped: the spent budget cannot be established from a partial count.
    with pytest.raises(ValueError, match="lower bound"):
        mlm_train.resolve_resume_update_state(partial, capped, path)


@pytest.mark.parametrize(
    "present",
    ["update_counter", "update_history"],
)
def test_a_counter_and_its_history_are_only_valid_together(mlm_train, tmp_path, present):
    """A counter with no history cannot say whether it is a lifetime total; a history
    with no counter has nothing to qualify. Refused with or without a cap."""
    payload = {
        "update_counter": {"updates": 4, "amp_skips": 0},
        "update_history": COMPLETE,
    }
    only = {present: payload[present]}
    for cfg in (
        mlm_train.TrainConfig(data_path="x"),
        mlm_train.TrainConfig(data_path="x", max_updates=5),
    ):
        with pytest.raises(ValueError, match="malformed saved update counter"):
            mlm_train.resolve_resume_update_state(only, cfg, tmp_path / "last.pt")


@pytest.mark.parametrize(
    "bad",
    [
        None, True, "complete", 1, [], {},
        {"complete": True},
        {"restarted_at_epoch": None},
        {"complete": True, "restarted_at_epoch": None, "extra": 1},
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
    ],
)
def test_malformed_history_payloads_are_rejected(mlm_train, bad):
    with pytest.raises(ValueError):
        mlm_train.parse_update_history(bad)


def test_valid_history_payloads_round_trip_as_plain_values(mlm_train):
    assert mlm_train.parse_update_history(COMPLETE) == COMPLETE
    assert mlm_train.parse_update_history(_incomplete(0)) == _incomplete(0)
    assert mlm_train.parse_update_history(_incomplete(7)) == _incomplete(7)


# --------------------------------------------------------------------------- #
# The metrics record carries the same validated state
# --------------------------------------------------------------------------- #
def test_update_evidence_is_a_validated_copy_keyed_like_the_checkpoint(mlm_train):
    mlm_train.restore_update_counter({"updates": 7, "amp_skips": 2}, _incomplete(3))

    evidence = mlm_train.update_evidence()

    assert set(evidence) == {mlm_train.UPDATE_COUNTER_KEY, mlm_train.UPDATE_HISTORY_KEY}
    assert evidence == {
        "update_counter": {"updates": 7, "amp_skips": 2},
        "update_history": _incomplete(3),
    }
    # A COPY: later updates must not rewrite a record already built from it.
    mlm_train.UPDATE_COUNTER["updates"] += 5
    mlm_train.UPDATE_HISTORY.update(complete=True, restarted_at_epoch=None)
    assert evidence["update_counter"] == {"updates": 7, "amp_skips": 2}
    assert evidence["update_history"] == _incomplete(3)


def test_update_evidence_refuses_to_describe_a_corrupt_counter(mlm_train):
    """The gate is the one `save_checkpoint` uses, so a record never says what a checkpoint would not."""
    mlm_train.UPDATE_COUNTER["amp_skips"] = -1
    with pytest.raises(ValueError, match="update_counter"):
        mlm_train.update_evidence()

    mlm_train.reset_update_counter()
    mlm_train.UPDATE_HISTORY.update(complete=False, restarted_at_epoch=None)
    with pytest.raises(ValueError, match="update_history"):
        mlm_train.update_evidence()


@pytest.fixture
def j11(project_root: Path):
    """The J11 comparator (a script), loaded the way `test_j11_comparison` loads it."""
    script = project_root.parents[1] / "scripts" / "run_j11_experiment.py"
    spec = importlib.util.spec_from_file_location("run_j11_experiment", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _as_all_six_runs(j11, record: dict) -> dict:
    """One real final record standing in for each of J11's six arms."""
    return {(w, s): record for w in j11.WIDTHS for s in j11.SEEDS}


# --------------------------------------------------------------------------- #
# B02: the last permitted batch is in the epoch's numbers
# --------------------------------------------------------------------------- #
def test_the_only_permitted_update_is_in_the_epoch_metrics(mlm_train, tokenizer, corpus, tmp_path):
    kwargs, model = _epoch_parts(mlm_train, tokenizer, corpus, tmp_path, max_updates=1)
    probe = _Probe(model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    mlm_train.reset_update_counter()

    metrics = mlm_train.train_one_epoch(epoch=0, **kwargs)

    assert probe.forwards == 1
    assert mlm_train.UPDATE_COUNTER == {"updates": 1, "amp_skips": 0}
    assert any(not torch.equal(v, model.state_dict()[k]) for k, v in before.items()), (
        "the update was not applied to the weights"
    )
    (loss, tokens), = probe.batches
    assert tokens > 0
    assert math.isfinite(metrics["loss"]) and math.isfinite(metrics["mlm_loss"])
    assert math.isfinite(metrics["mlm_acc"])
    # The reported numbers ARE that one batch (pair_loss_weight is 0).
    assert metrics["mlm_loss"] == pytest.approx(loss)
    assert metrics["loss"] == pytest.approx(loss)


def test_the_only_permitted_update_reports_the_hcdr3_counts_of_annotated_rows(
    mlm_train, tokenizer, annotated_corpus, tmp_path
):
    """
    The rows above carry no CDR3, so their HCDR3 counts are zero before AND after
    the fix and cannot show it. Here every row is annotated and full-span masked,
    and the model is made to predict `A`, so the one permitted batch has a known,
    NONZERO answer: 4 valid spans, 4 x 6 target tokens, every one of them correct.
    Before the fix the cap broke out before this batch was accumulated and the
    epoch reported no valid spans and a NaN token accuracy.
    """
    kwargs, model = _epoch_parts(
        mlm_train, tokenizer, annotated_corpus, tmp_path, max_updates=1,
        hcdr3_mask_mode="full_span",
    )
    probe = _Probe(model, boost_token_id=tokenizer.token_to_id["A"])
    mlm_train.reset_update_counter()

    metrics = mlm_train.train_one_epoch(epoch=0, **kwargs)

    assert probe.forwards == 1
    assert mlm_train.UPDATE_COUNTER == {"updates": 1, "amp_skips": 0}
    batch_rows, cdr3_width = 4, len(ANNOTATED_CDR3)
    assert metrics["hcdr3_valid_spans"] == batch_rows
    assert metrics["hcdr3_target_tokens"] == batch_rows * cdr3_width
    assert metrics["hcdr3_token_acc"] == 1.0
    assert metrics["hcdr3_span_exact_match"] == 1.0
    # Full-span masking: the HCDR3 residues ARE the MLM targets of this batch.
    (_, mlm_tokens), = probe.batches
    assert mlm_tokens == batch_rows * cdr3_width


def test_a_mid_epoch_cap_aggregates_exactly_the_permitted_batches(
    mlm_train, tokenizer, corpus, tmp_path
):
    kwargs, model = _epoch_parts(mlm_train, tokenizer, corpus, tmp_path, max_updates=2)
    probe = _Probe(model)
    mlm_train.reset_update_counter()

    metrics = mlm_train.train_one_epoch(epoch=0, **kwargs)

    assert probe.forwards == 2 < STEPS_PER_EPOCH  # stopped EXACTLY at the cap
    assert mlm_train.UPDATE_COUNTER == {"updates": 2, "amp_skips": 0}
    assert len(probe.batches) == 2
    assert metrics["mlm_loss"] == pytest.approx(probe.token_weighted_loss())


def test_a_spent_budget_takes_no_step_and_builds_no_loader(
    mlm_train, tokenizer, corpus, tmp_path, monkeypatch
):
    kwargs, model = _epoch_parts(
        mlm_train, tokenizer, corpus, tmp_path, max_updates=2, checkpoint_every_steps=1
    )
    probe = _Probe(model)
    mlm_train.UPDATE_COUNTER.update(updates=2, amp_skips=1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    monkeypatch.setattr(
        mlm_train, "build_train_loader",
        lambda *a, **k: pytest.fail("a spent budget must not even build a loader"),
    )
    out_dir = tmp_path / "ckpt"
    out_dir.mkdir()

    metrics = mlm_train.train_one_epoch(epoch=3, output_dir=out_dir, **kwargs)

    assert probe.forwards == 0
    assert mlm_train.UPDATE_COUNTER == {"updates": 2, "amp_skips": 1}
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert not list(out_dir.iterdir()), "a spent budget must not write a checkpoint"
    assert math.isnan(metrics["loss"])  # the empty-epoch report, not an exception


def test_the_cap_step_writes_no_intra_epoch_checkpoint_but_earlier_steps_carry_the_counter(
    mlm_train, tokenizer, corpus, tmp_path
):
    """`main` writes the authoritative end-of-epoch last.pt right after the cap step."""
    # Cap 2, cadence 2: step 2 is BOTH a cadence step and the cap step.
    on_cap_step, _ = _epoch_parts(
        mlm_train, tokenizer, corpus, tmp_path / "a", max_updates=2, checkpoint_every_steps=2
    )
    dir_a = tmp_path / "a-out"
    dir_a.mkdir()
    mlm_train.reset_update_counter()
    mlm_train.train_one_epoch(epoch=0, output_dir=dir_a, **on_cap_step)
    assert not (dir_a / "last.pt").exists()

    # Cap 3, cadence 2: step 2 is an ordinary cadence step and is saved.
    before_cap, _ = _epoch_parts(
        mlm_train, tokenizer, corpus, tmp_path / "b", max_updates=3, checkpoint_every_steps=2
    )
    dir_b = tmp_path / "b-out"
    dir_b.mkdir()
    mlm_train.reset_update_counter()
    mlm_train.train_one_epoch(epoch=0, output_dir=dir_b, **before_cap)
    saved = torch.load(dir_b / "last.pt", map_location="cpu")
    assert saved["epoch"] == 0  # in progress
    assert saved["update_counter"] == {"updates": 2, "amp_skips": 0}  # the weights' history
    assert mlm_train.UPDATE_COUNTER["updates"] == 3  # and the epoch still ran to the cap


# --------------------------------------------------------------------------- #
# B01: skipped AMP updates are counted apart and never spend the budget
# --------------------------------------------------------------------------- #
def test_amp_skips_are_counted_apart_persisted_and_do_not_spend_the_budget(
    mlm_train, tokenizer, corpus, tmp_path
):
    kwargs, model = _epoch_parts(mlm_train, tokenizer, corpus, tmp_path, max_updates=3)
    probe = _Probe(model)
    scaler = _SkippingScaler(skip_calls={2})  # the 2nd batch overflows
    kwargs["scaler"] = scaler
    mlm_train.reset_update_counter()

    mlm_train.train_one_epoch(epoch=0, **kwargs)
    # 3 batches, one skipped: 2 updates, so the budget of 3 is NOT yet spent.
    assert mlm_train.UPDATE_COUNTER == {"updates": 2, "amp_skips": 1}
    assert probe.forwards == 3

    mlm_train.train_one_epoch(epoch=1, **kwargs)
    # One more applied update reaches the cap; the epoch stops after that batch.
    assert mlm_train.UPDATE_COUNTER == {"updates": 3, "amp_skips": 1}
    assert probe.forwards == 4

    path = tmp_path / "last.pt"
    mlm_train.save_checkpoint(
        path, model, kwargs["optimizer"], kwargs["cfg"], epoch=2, val_loss=1.0
    )
    saved = torch.load(path, map_location="cpu")
    assert mlm_train.resolve_resume_update_state(saved, kwargs["cfg"], path) == (
        {"updates": 3, "amp_skips": 1}, COMPLETE,
    )


# --------------------------------------------------------------------------- #
# B01 through main(): a restarted process does not get the budget again
# --------------------------------------------------------------------------- #
def test_main_writes_the_counter_and_a_capped_epoch_reports_its_last_batch(
    mlm_train, steps, corpus, tmp_path
):
    out = tmp_path / "run"
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, epochs=2, max_updates=4))

    assert steps.taken == 4
    assert _counter_in(out / "last.pt") == {"updates": 4, "amp_skips": 0}
    assert _history_in(out / "last.pt") == COMPLETE
    train = _train_records(out)
    assert [r["epoch"] for r in train] == [1, 2]
    # Epoch 2 trained on exactly one batch (3 + 1 = the cap). Before the fix the
    # cap broke out before accumulating it and this epoch reported NaN, which
    # `metrics.jsonl` writes as null -- hence the isinstance check.
    for key in ("loss", "mlm_loss", "mlm_acc"):
        value = train[1]["train"][key]
        assert isinstance(value, float) and math.isfinite(value), key

    # Each record carries the LIFETIME counter as of its epoch's end: 3 after epoch 1,
    # and 4 after the capped epoch 2 -- not the single update epoch 2 itself took.
    assert [(r["update_counter"], r["update_history"]) for r in train] == [
        ({"updates": 3, "amp_skips": 0}, COMPLETE),
        ({"updates": 4, "amp_skips": 0}, COMPLETE),
    ]
    # They are record-level state, kept apart from the epoch's own `train` metrics.
    assert all("update_counter" not in r["train"] for r in train)
    # The final record equals the snapshot the final checkpoint holds.
    assert train[-1]["update_counter"] == _counter_in(out / "last.pt")
    assert train[-1]["update_history"] == _history_in(out / "last.pt")


def test_each_epoch_record_equals_the_checkpoint_saved_right_after_it(
    mlm_train, corpus, tmp_path, amp_skips_at, j11
):
    """
    Three epochs with AMP skips on the process's 2nd and 5th optimizer calls and no
    intra-epoch saves, so every `last.pt` is an epoch-end one. The metrics append
    precedes the checkpoint save, but no counter moves between them: the record and
    the checkpoint written next must agree at EVERY epoch, not only the last. (The
    two writes are separate files and are not claimed to be atomic together.)
    """
    out = tmp_path / "run"
    amp_skips_at["calls"] = {2, 5}
    snapshots: dict[int, tuple[dict, dict]] = {}

    def remember(name, epoch, counters):
        if name == "last.pt":
            payload = torch.load(out / "last.pt", map_location="cpu")
            snapshots[epoch] = (payload["update_counter"], payload["update_history"])
        return False

    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, epochs=3), interrupt_after_save=remember
    )

    records = _train_records(out)
    assert [r["epoch"] for r in records] == [1, 2, 3]
    assert [r["update_counter"] for r in records] == [
        {"updates": 2, "amp_skips": 1}, {"updates": 4, "amp_skips": 2},
        {"updates": 7, "amp_skips": 2},
    ]
    assert {e: (r["update_counter"], r["update_history"]) for e, r in zip((1, 2, 3), records)} == snapshots

    # What J11 makes of the real final record: recorded skips are a failure, and the
    # count it names is the trainer's own.
    criterion = j11.evaluate_stability(_as_all_six_runs(j11, records[-1]))
    assert criterion["verdict"] == "fail"
    assert criterion["amp_skips"]["w680_s42"] == 2
    assert "AMP-skipped" in criterion["reason"]


def test_j11_accepts_the_record_the_trainer_wrote_and_checks_the_observed_total(
    mlm_train, annotated_corpus, tmp_path, j11, monkeypatch
):
    """
    Producer to consumer with nothing hand-built: a real tiny `main()` run, whose
    final `train_eval` record goes straight into J11's criterion. The run takes 4
    updates, so against the frozen 51,000 it FAILS -- a shorter observed run does not
    pass because it was configured with a cap. Against an openly substituted tiny
    budget (4) the same record passes, so the failure above is the budget and not a
    schema mismatch.

    Needs a validation set with HCDR3 spans, hence the annotated corpus in full-span
    mode: J11 requires positive validation denominators (a fixed mask with zero spans
    measured nothing).
    """
    out = tmp_path / "run"
    _run_main(
        mlm_train,
        _cfg(
            mlm_train, annotated_corpus, out, epochs=2, max_updates=4,
            hcdr3_mask_mode="full_span",
        ),
    )
    final = j11.read_final_metrics(out)
    assert final == _train_records(out)[-1]
    assert final["update_counter"] == {"updates": 4, "amp_skips": 0}
    runs = _as_all_six_runs(j11, final)

    frozen = j11.evaluate_stability(runs)
    assert frozen["verdict"] == "fail"
    assert "4 applied updates, not the frozen 51,000" in frozen["reason"]
    assert not any(
        "update_counter" in item or "update_history" in item
        for item in frozen["invalid_evidence"]
    ), "the consumer rejected the producer's schema"

    monkeypatch.setattr(j11, "TOTAL_UPDATES", 4)
    tiny = j11.evaluate_stability(runs)
    assert tiny["verdict"] == "pass", tiny["reason"]
    assert set(tiny["updates"].values()) == {4}
    assert set(tiny["amp_skips"].values()) == {0}

    monkeypatch.setattr(j11, "TOTAL_UPDATES", 5)
    assert j11.evaluate_stability(runs)["verdict"] == "fail"


def test_resume_at_an_epoch_boundary_takes_exactly_the_remaining_updates(
    mlm_train, steps, corpus, tmp_path
):
    cap = 7  # 3 + 3 + 1

    steps.taken = 0
    whole = tmp_path / "whole"
    _run_main(mlm_train, _cfg(mlm_train, corpus, whole, max_updates=cap))
    uninterrupted = steps.taken
    assert uninterrupted == cap
    assert _counter_in(whole / "last.pt") == {"updates": cap, "amp_skips": 0}

    split = tmp_path / "split"
    steps.taken = 0
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, split, max_updates=cap),
        interrupt_after_save=lambda name, epoch, counters: name == "last.pt" and epoch == 2,
    )
    first_segment = steps.taken
    assert first_segment == 2 * STEPS_PER_EPOCH
    assert _counter_in(split / "last.pt") == {"updates": 6, "amp_skips": 0}

    _fresh_process(mlm_train)
    steps.taken = 0
    _run_main(mlm_train, _cfg(mlm_train, corpus, split, max_updates=cap, resume_from_last=True))
    second_segment = steps.taken

    assert second_segment == 1  # not 7: the restarted process knows 6 are spent
    assert first_segment + second_segment == uninterrupted
    assert _counter_in(split / "last.pt") == {"updates": cap, "amp_skips": 0}


def test_resume_inside_a_partial_epoch_respects_the_cap(mlm_train, steps, corpus, tmp_path):
    cap = 6

    steps.taken = 0
    whole = tmp_path / "whole"
    _run_main(mlm_train, _cfg(mlm_train, corpus, whole, max_updates=cap, checkpoint_every_steps=1))
    uninterrupted = steps.taken
    assert uninterrupted == cap

    split = tmp_path / "split"
    steps.taken = 0
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, split, max_updates=cap, checkpoint_every_steps=1),
        # The intra-epoch last.pt after the FIRST update of the second epoch.
        interrupt_after_save=lambda name, epoch, counters: (
            name == "last.pt" and counters["updates"] == 4
        ),
    )
    first_segment = steps.taken
    saved = torch.load(split / "last.pt", map_location="cpu")
    assert (first_segment, saved["epoch"], saved["update_counter"]) == (
        4, 1, {"updates": 4, "amp_skips": 0},
    )

    _fresh_process(mlm_train)
    steps.taken = 0
    _run_main(
        mlm_train,
        _cfg(mlm_train, corpus, split, max_updates=cap, checkpoint_every_steps=1, resume_from_last=True),
    )
    second_segment = steps.taken

    assert second_segment == 2  # re-enters the epoch, stops mid-epoch at the cap
    assert first_segment + second_segment == uninterrupted
    final = torch.load(split / "last.pt", map_location="cpu")
    assert (final["epoch"], final["update_counter"]) == (2, {"updates": cap, "amp_skips": 0})


def test_a_spent_budget_on_resume_takes_no_optimizer_step(
    mlm_train, steps, corpus, tmp_path, capsys, j11
):
    out = tmp_path / "run"
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, max_updates=6))
    capsys.readouterr()
    finished = (out / "last.pt").read_bytes()
    before = _train_records(out)
    assert [r["epoch"] for r in before] == [1, 2]
    assert before[-1]["update_counter"] == {"updates": 6, "amp_skips": 0}

    _fresh_process(mlm_train)
    steps.taken = 0
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, max_updates=6, resume_from_last=True))

    assert steps.taken == 0
    assert "[max-updates] reached 6 optimizer updates" in capsys.readouterr().out
    assert (out / "last.pt").read_bytes() == finished

    # The resume still appended its pre-training evaluation before the budget check
    # ended it -- but no new epoch result. The log's LAST row is that evaluation...
    assert _train_records(out) == before
    last_row = json.loads((out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last_row["phase"] == "pretrain_eval"
    # ...and J11 neither mistakes it for the final step nor loses the real one.
    assert j11.read_final_metrics(out) == before[-1]


def test_repeated_main_invocations_each_get_the_full_budget(mlm_train, steps, corpus, tmp_path):
    """The counter is process-global; a second `main()` is a new run, not a continuation."""
    for name in ("one", "two"):
        steps.taken = 0
        out = tmp_path / name
        _run_main(mlm_train, _cfg(mlm_train, corpus, out, max_updates=4))
        assert steps.taken == 4, f"run {name!r} did not get its full budget"
        assert _counter_in(out / "last.pt") == {"updates": 4, "amp_skips": 0}


def test_a_weights_only_warm_start_does_not_inherit_the_parents_budget(
    mlm_train, steps, corpus, tmp_path
):
    parent = tmp_path / "parent"
    _run_main(mlm_train, _cfg(mlm_train, corpus, parent, max_updates=4))
    assert _counter_in(parent / "last.pt") == {"updates": 4, "amp_skips": 0}
    # Even a parent whose own count is only a lower bound hands nothing on: the
    # child's counter is its own, from its first update, so it is whole.
    _set_history(parent / "last.pt", _incomplete(1))

    _fresh_process(mlm_train)
    steps.taken = 0
    child = tmp_path / "child"
    _run_main(
        mlm_train,
        _cfg(mlm_train, corpus, child, max_updates=4, init_checkpoint=str(parent / "last.pt")),
    )
    assert steps.taken == 4  # a fresh budget, not the parent's spent one
    assert _counter_in(child / "last.pt") == {"updates": 4, "amp_skips": 0}
    assert _history_in(child / "last.pt") == COMPLETE
    # The child's records say the same: its own whole count, nothing from the parent.
    records = _train_records(child)
    assert records[-1]["update_counter"] == {"updates": 4, "amp_skips": 0}
    assert all(r["update_history"] == COMPLETE for r in records)


def test_amp_skips_survive_a_resume(mlm_train, steps, corpus, tmp_path):
    out = tmp_path / "run"
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, epochs=2),
        interrupt_after_save=lambda name, epoch, counters: name == "last.pt" and epoch == 1,
    )
    _set_counter(out / "last.pt", {"updates": 3, "amp_skips": 5})

    _fresh_process(mlm_train)
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, epochs=2, resume_from_last=True))
    assert _counter_in(out / "last.pt") == {"updates": 6, "amp_skips": 5}


# --------------------------------------------------------------------------- #
# Legacy and damaged checkpoints
# --------------------------------------------------------------------------- #
def _snapshot(out: Path) -> dict[str, bytes]:
    return {n: (out / n).read_bytes() for n in ("last.pt", "train_config.json", "run_fingerprint.json")}


def test_a_legacy_checkpoint_under_a_cap_is_refused_before_any_state_is_loaded(
    mlm_train, steps, corpus, tmp_path, state_spy
):
    out = tmp_path / "run"
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, max_updates=4))
    _drop_counter(out / "last.pt")  # the shape every pre-fix checkpoint has
    before = _snapshot(out)
    state_spy.labels.clear()  # the first run's own state handling is not under test

    _fresh_process(mlm_train)
    steps.taken = 0
    with pytest.raises(ValueError, match="predates update-counter persistence"):
        _run_main(mlm_train, _cfg(mlm_train, corpus, out, max_updates=4, resume_from_last=True))

    assert state_spy.labels == [], "a refused resume applied state"
    assert steps.taken == 0
    assert _snapshot(out) == before  # last.pt and both sidecars untouched


def test_the_state_spy_sees_a_real_resume(mlm_train, steps, corpus, tmp_path, state_spy):
    """Positive control: without it every 'no state applied' assertion could be vacuous."""
    out = tmp_path / "run"
    cfg_kwargs = dict(epochs=2, warmup_steps=2)  # warmup -> a scheduler exists
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, **cfg_kwargs),
        interrupt_after_save=lambda name, epoch, counters: name == "last.pt" and epoch == 1,
    )
    state_spy.labels.clear()

    _fresh_process(mlm_train)
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert {"model", "optimizer", "scheduler", "rng"} <= set(state_spy.labels)


def test_a_legacy_checkpoint_without_a_cap_resumes_with_an_explicit_warning(
    mlm_train, steps, corpus, tmp_path, capsys
):
    out = tmp_path / "run"
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, epochs=2),
        interrupt_after_save=lambda name, epoch, counters: name == "last.pt" and epoch == 1,
    )
    _drop_counter(out / "last.pt")
    capsys.readouterr()

    _fresh_process(mlm_train)
    steps.taken = 0
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, epochs=2, resume_from_last=True))

    assert "history is unavailable" in capsys.readouterr().out
    assert steps.taken == STEPS_PER_EPOCH  # the remaining epoch still trains
    # History restarted at zero: only the resumed segment is counted. Not guessed.
    assert _counter_in(out / "last.pt") == {"updates": STEPS_PER_EPOCH, "amp_skips": 0}
    # ...and the checkpoint SAYS so, instead of presenting the segment as a lifetime.
    assert _history_in(out / "last.pt") == _incomplete(1)


def test_an_incomplete_history_survives_two_later_resumes_and_blocks_a_capped_one(
    mlm_train, steps, corpus, tmp_path, capsys, j11
):
    """
    legacy uncapped resume -> save -> resume -> save -> resume: the qualification
    is written by the first resume and must still be there, unchanged, after each
    later save. Without it the first save would turn a lower bound into a number
    that reads as a lifetime total.
    """
    out = tmp_path / "run"
    cfg_kwargs = dict(epochs=5)
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, **cfg_kwargs),
        interrupt_after_save=lambda name, epoch, counters: name == "last.pt" and epoch == 1,
    )
    _drop_counter(out / "last.pt")  # generation 0: a checkpoint from before the counters
    capsys.readouterr()

    expected = []
    for stop_after_epoch in (2, 3, None):  # three resumes; the last runs to the end
        _fresh_process(mlm_train)
        _run_main(
            mlm_train,
            _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs),
            interrupt_after_save=(
                None if stop_after_epoch is None
                else lambda name, epoch, counters, n=stop_after_epoch: name == "last.pt" and epoch == n
            ),
        )
        saved = torch.load(out / "last.pt", map_location="cpu")
        expected.append((saved["epoch"], saved["update_counter"], saved["update_history"]))

        # The epoch result logged just before that save says what the checkpoint says:
        # the same counts and the same qualification.
        latest = _train_records(out)[-1]
        assert (
            latest["epoch"], latest["update_counter"], latest["update_history"]
        ) == expected[-1]

        # At every generation: still a lower bound from the ORIGINAL restart epoch (1),
        # never re-based, and a capped resume of this very file is refused.
        assert saved["update_history"] == _incomplete(1)
        with pytest.raises(ValueError, match="lower bound"):
            mlm_train.resolve_resume_update_state(
                saved, mlm_train.TrainConfig(data_path="x", max_updates=50), out / "last.pt"
            )

    # The count itself accumulated across the resumes, from the first legacy resume
    # only: one epoch, then one more, then the last two (STEPS_PER_EPOCH updates each).
    assert [(e, c["updates"]) for e, c, _ in expected] == [
        (2, STEPS_PER_EPOCH), (3, 2 * STEPS_PER_EPOCH), (5, 4 * STEPS_PER_EPOCH),
    ]
    output = capsys.readouterr().out
    assert output.count("lower bound") >= 2  # the later resumes say it too

    # The whole log: epoch 1 was written BEFORE the counters were dropped, so it is
    # a complete count; every epoch after the legacy resume is a lower bound from
    # epoch 1 and stays marked, 3 -> 6 -> 9 -> 12, never re-based.
    chain = _train_records(out)
    assert [r["epoch"] for r in chain] == [1, 2, 3, 4, 5]
    assert chain[0]["update_counter"] == {"updates": STEPS_PER_EPOCH, "amp_skips": 0}
    assert chain[0]["update_history"] == COMPLETE
    assert [r["update_counter"]["updates"] for r in chain[1:]] == [3, 6, 9, 12]
    assert all(r["update_history"] == _incomplete(1) for r in chain[1:])

    # J11 keeps that qualification: zero recorded skips over a lower bound is not
    # "no skips", whatever the update total says.
    criterion = j11.evaluate_stability(_as_all_six_runs(j11, chain[-1]))
    assert criterion["verdict"] != "pass"
    assert criterion["update_history"]["w680_s42"] == _incomplete(1)
    assert any("lower bound" in gap for gap in criterion["evidence_gaps"])
    assert criterion["amp_skips"]["w680_s42"] == 0  # reported as recorded, not vouched for


def _interrupted_run(mlm_train, corpus: Path, out: Path, **cfg_kwargs) -> None:
    """A run killed right after its epoch-1 `last.pt`: a resume point with a real counter."""
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, **cfg_kwargs),
        interrupt_after_save=lambda name, epoch, counters: name == "last.pt" and epoch == 1,
    )


@pytest.mark.parametrize("max_updates", [0, 4], ids=["uncapped", "capped"])
def test_a_malformed_saved_counter_is_refused_before_any_state_is_applied(
    mlm_train, steps, corpus, tmp_path, state_spy, max_updates
):
    out = tmp_path / "run"
    cfg_kwargs = dict(max_updates=max_updates, epochs=4 if max_updates else 2)
    _interrupted_run(mlm_train, corpus, out, **cfg_kwargs)
    # One representative per route: every other malformed shape and type is rejected by
    # `parse_update_counter` (test_malformed_counter_payloads_are_rejected), which
    # `resolve_resume_update_state` calls.
    bad = {"updates": -1, "amp_skips": 0}
    _set_counter(out / "last.pt", bad)
    before = _snapshot(out)
    _fresh_process(mlm_train)
    state_spy.labels.clear()
    with pytest.raises(ValueError, match="malformed saved update counter"):
        _run_main(
            mlm_train,
            _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs),
        )
    assert state_spy.labels == [], f"state was applied from a rejected payload: {bad!r}"
    assert _snapshot(out) == before


@pytest.mark.parametrize("max_updates", [0, 4], ids=["uncapped", "capped"])
def test_a_malformed_or_orphaned_history_flag_is_refused_before_any_state_is_applied(
    mlm_train, steps, corpus, tmp_path, state_spy, max_updates
):
    out = tmp_path / "run"
    cfg_kwargs = dict(max_updates=max_updates, epochs=4 if max_updates else 2)
    _interrupted_run(mlm_train, corpus, out, **cfg_kwargs)
    pristine = (out / "last.pt").read_bytes()
    # The full malformed-flag matrix belongs to `parse_update_history` and the orphan pairs to
    # `resolve_resume_update_state`; both are tested directly above. `main` keeps one of each kind.
    cases = {
        "an int for the bool": lambda p: _set_history(p, {"complete": 1, "restarted_at_epoch": None}),
        "a counter with no history": lambda p: _drop_key(p, "update_history"),
        "a history with no counter": lambda p: _drop_key(p, "update_counter"),
    }
    for label, damage in cases.items():
        (out / "last.pt").write_bytes(pristine)
        damage(out / "last.pt")
        before = _snapshot(out)
        _fresh_process(mlm_train)
        state_spy.labels.clear()
        with pytest.raises(ValueError, match="malformed saved update counter"):
            _run_main(
                mlm_train,
                _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs),
            )
        assert state_spy.labels == [], f"state was applied from a rejected payload: {label}"
        assert _snapshot(out) == before, label


def test_an_incomplete_history_is_refused_under_a_cap_before_any_state_is_applied(
    mlm_train, steps, corpus, tmp_path, state_spy
):
    out = tmp_path / "run"
    cfg_kwargs = dict(max_updates=4, epochs=4)
    _interrupted_run(mlm_train, corpus, out, **cfg_kwargs)
    _set_history(out / "last.pt", _incomplete(0))  # the count is only a lower bound
    before = _snapshot(out)
    _fresh_process(mlm_train)
    state_spy.labels.clear()
    steps.taken = 0

    with pytest.raises(ValueError, match="lower bound"):
        _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert state_spy.labels == []
    assert steps.taken == 0
    assert _snapshot(out) == before


def test_an_incomplete_history_resumes_uncapped_and_stays_incomplete(
    mlm_train, steps, corpus, tmp_path, state_spy
):
    out = tmp_path / "run"
    cfg_kwargs = dict(epochs=2)
    _interrupted_run(mlm_train, corpus, out, **cfg_kwargs)
    _set_history(out / "last.pt", _incomplete(0))
    _fresh_process(mlm_train)
    state_spy.labels.clear()

    _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert "model" in state_spy.labels  # it really resumed
    assert _counter_in(out / "last.pt") == {"updates": 2 * STEPS_PER_EPOCH, "amp_skips": 0}
    assert _history_in(out / "last.pt") == _incomplete(0)  # carried, not re-based on epoch 1


# --------------------------------------------------------------------------- #
# CX01: a resume validates and applies ONE captured payload
# --------------------------------------------------------------------------- #
def test_apply_checkpoint_state_reads_nothing_from_disk(mlm_train, tmp_path, tokenizer):
    cfg = _cfg(mlm_train, tmp_path / "unused.jsonl.gz", tmp_path / "run")
    source = mlm_train.build_model(tokenizer, cfg, torch.device("cpu"))
    torch.manual_seed(123)
    target = mlm_train.build_model(tokenizer, cfg, torch.device("cpu"))
    assert any(not torch.equal(a, b) for a, b in zip(source.state_dict().values(), target.state_dict().values()))

    payload = {"model_state_dict": source.state_dict(), "epoch": 7}
    returned = mlm_train.apply_checkpoint_state(payload, tmp_path / "does-not-exist.pt", target)

    assert returned is payload
    assert all(torch.equal(a, b) for a, b in zip(source.state_dict().values(), target.state_dict().values()))


def test_load_checkpoint_is_still_a_read_plus_apply_that_leaves_the_budget_alone(
    mlm_train, tmp_path, tokenizer
):
    """Warm-start semantics: weights come in, the counters do not."""
    cfg = _cfg(mlm_train, tmp_path / "unused.jsonl.gz", tmp_path / "run")
    model = mlm_train.build_model(tokenizer, cfg, torch.device("cpu"))
    optimizer = mlm_train.build_optimizer(model, cfg)
    mlm_train.restore_update_counter({"updates": 9, "amp_skips": 3}, COMPLETE)
    mlm_train.save_checkpoint(tmp_path / "parent.pt", model, optimizer, cfg, epoch=4, val_loss=1.0)
    mlm_train.reset_update_counter()

    fresh = mlm_train.build_model(tokenizer, cfg, torch.device("cpu"))
    loaded = mlm_train.load_checkpoint(tmp_path / "parent.pt", fresh, strict=False)

    assert loaded["epoch"] == 4
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), fresh.state_dict().values()))
    assert mlm_train.UPDATE_COUNTER == {"updates": 0, "amp_skips": 0}
    assert mlm_train.UPDATE_HISTORY == COMPLETE


def test_a_resume_applies_the_one_payload_it_validated_even_if_last_pt_is_replaced(
    mlm_train, corpus, tmp_path, monkeypatch, state_spy, capsys
):
    """
    `main` used to read `last.pt` to validate the fingerprint and the budget, drop
    that, then call `load_checkpoint`, which read the PATHNAME again. A replacement
    in between paired one checkpoint's authorization and counter with another's
    weights and optimizer. Here `last.pt` is swapped for a different checkpoint
    (more updates, other weights) the instant after the first read.
    """
    out = tmp_path / "run"
    cfg_kwargs = dict(epochs=3)
    kept: dict[int, bytes] = {}

    def keep(name, epoch, counters):
        if name == "last.pt":
            kept[epoch] = (out / "last.pt").read_bytes()
        return name == "last.pt" and epoch == 2

    _run_main(mlm_train, _cfg(mlm_train, corpus, out, **cfg_kwargs), interrupt_after_save=keep)
    older, newer = kept[1], kept[2]
    a = torch.load(io.BytesIO(older), map_location="cpu")
    b = torch.load(io.BytesIO(newer), map_location="cpu")
    assert (a["epoch"], a["update_counter"]["updates"]) == (1, STEPS_PER_EPOCH)
    assert (b["epoch"], b["update_counter"]["updates"]) == (2, 2 * STEPS_PER_EPOCH)
    assert any(
        not torch.equal(a["model_state_dict"][k], b["model_state_dict"][k])
        for k in a["model_state_dict"]
    ), "the two checkpoints must differ in weights or this test proves nothing"
    assert _first_step(a["optimizer_state_dict"]) == STEPS_PER_EPOCH
    assert _first_step(b["optimizer_state_dict"]) == 2 * STEPS_PER_EPOCH

    (out / "last.pt").write_bytes(older)
    real_load = torch.load
    reads: list[dict] = []

    def racing_load(path, *args, **kwargs):
        payload = real_load(path, *args, **kwargs)
        if Path(path) == out / "last.pt":
            reads.append(payload)
            (out / "last.pt").write_bytes(newer)  # replaced right after the read
        return payload

    seen: dict[str, object] = {}

    def stop_once_resumed(**kwargs):
        seen["weights"] = {k: v.clone() for k, v in kwargs["model"].state_dict().items()}
        seen["counter"] = dict(mlm_train.UPDATE_COUNTER)
        raise _Interrupt

    _fresh_process(mlm_train)
    state_spy.labels.clear()
    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", racing_load)
        patch.setattr(mlm_train, "evaluate", stop_once_resumed)
        _run_main(
            mlm_train,
            _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs),
            interrupt_after_save=lambda *args: False,
        )

    assert (out / "last.pt").read_bytes() == newer, "the replacement did not happen"
    assert len(reads) == 1, "a resume must read the live pathname exactly once"
    assert reads[0]["epoch"] == 1  # ...and what it read was the OLDER checkpoint
    # Everything applied came from that one payload: weights, optimizer, budget.
    assert all(torch.equal(seen["weights"][k], v) for k, v in a["model_state_dict"].items())
    assert state_spy.payloads["model"] is reads[0]["model_state_dict"]
    assert state_spy.payloads["optimizer"] is reads[0]["optimizer_state_dict"]
    assert _first_step(state_spy.payloads["optimizer"]) == STEPS_PER_EPOCH
    assert seen["counter"] == {"updates": STEPS_PER_EPOCH, "amp_skips": 0}
    assert "Resuming from epoch 1" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# CX02: no scheduler rewind -- the LR position follows the APPLIED updates
# --------------------------------------------------------------------------- #
def _schedule_cfg(**overrides) -> dict:
    cfg_kwargs = dict(
        epochs=4, learning_rate=1e-3, warmup_steps=2, lr_schedule="cosine",
        min_lr_ratio=0.1, checkpoint_every_steps=1,
    )
    cfg_kwargs.update(overrides)
    return cfg_kwargs


SCHEDULE = dict(base=1e-3, warmup=2, total=4 * STEPS_PER_EPOCH, floor=0.1)


def test_a_partial_epoch_resume_continues_the_schedule_at_the_next_applied_update(
    mlm_train, corpus, tmp_path, lr_trace, amp_skips_at
):
    """
    Interrupted INSIDE epoch 2 with the 2nd batch of the process having overflowed
    (an AMP skip), then resumed with another overflow in the resumed process. The
    scheduler steps only on an applied update, so the learning rate at every real
    optimizer step must be the schedule's value at that step's position -- with no
    position repeated or jumped across the checkpoint boundary. The old code
    rewound the scheduler to the epoch boundary (position 3) while keeping the
    weights, optimizer state and counter that had already taken 4 updates.
    """
    out = tmp_path / "run"
    cfg_kwargs = _schedule_cfg()

    amp_skips_at["calls"] = {2}
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, **cfg_kwargs),
        interrupt_after_save=lambda name, epoch, counters: (
            name == "last.pt" and counters["updates"] == 4
        ),
    )
    saved = torch.load(out / "last.pt", map_location="cpu")
    saved_lr = saved["optimizer_state_dict"]["param_groups"][0]["lr"]
    assert (saved["epoch"], saved["update_counter"]) == (1, {"updates": 4, "amp_skips": 1})
    assert saved["scheduler_state_dict"]["last_epoch"] == 4  # 5 batches, 4 applied
    assert saved_lr == pytest.approx(_expected_lr(4, **SCHEDULE))
    assert [position for position, _ in lr_trace] == [0, 1, 2, 3]  # the skip took no position

    _fresh_process(mlm_train)
    amp_skips_at["calls"] = {2}  # the resumed process overflows on its own 2nd batch
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    # The first update after the resume is taken at EXACTLY the saved position and LR.
    assert lr_trace[4] == (4, pytest.approx(saved_lr))
    # 4 + 8 applied updates (14 batches, 2 skipped): every position exactly once.
    assert [position for position, _ in lr_trace] == list(range(12))
    for position, lr in lr_trace:
        assert lr == pytest.approx(_expected_lr(position, **SCHEDULE)), position

    final = torch.load(out / "last.pt", map_location="cpu")
    assert final["update_counter"] == {"updates": 12, "amp_skips": 2}
    # The scheduler's position IS the applied-update count, not the batch count.
    assert final["scheduler_state_dict"]["last_epoch"] == final["update_counter"]["updates"]

    # The metrics log agrees with that checkpoint. The interrupted process logged
    # epoch 1 (2 updates, its 1 skip); the resumed one replays epoch 2 from batch 0
    # and logs the LIFETIME counts, so they only ever grow across the resume -- the
    # epoch-2 record says 6 although the replayed epoch itself applied just 2.
    records = _train_records(out)
    assert [r["epoch"] for r in records] == [1, 2, 3, 4]
    assert [r["update_counter"] for r in records] == [
        {"updates": 2, "amp_skips": 1}, {"updates": 6, "amp_skips": 2},
        {"updates": 9, "amp_skips": 2}, {"updates": 12, "amp_skips": 2},
    ]
    assert all(r["update_history"] == COMPLETE for r in records)
    assert records[-1]["update_counter"] == final["update_counter"]
    assert records[-1]["update_history"] == final["update_history"]


def test_a_capped_partial_epoch_resume_takes_exactly_the_remaining_scheduled_updates(
    mlm_train, corpus, tmp_path, lr_trace, amp_skips_at
):
    """
    3 updates spent, cap 5: the next two updates must be taken at schedule
    positions 3 and 4 -- the budget counter and the LR position agree -- even
    though the resumed process replays the epoch from batch 0 and its first batch
    overflows.
    """
    out = tmp_path / "run"
    cfg_kwargs = _schedule_cfg(max_updates=5)

    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, **cfg_kwargs),
        interrupt_after_save=lambda name, epoch, counters: (
            name == "last.pt" and counters["updates"] == 3
        ),
    )
    saved = torch.load(out / "last.pt", map_location="cpu")
    saved_lr = saved["optimizer_state_dict"]["param_groups"][0]["lr"]
    # The intra-epoch save after the 3rd batch: epoch 1 is still "in progress".
    assert (saved["epoch"], saved["update_counter"]) == (0, {"updates": 3, "amp_skips": 0})
    assert saved["scheduler_state_dict"]["last_epoch"] == 3
    assert [position for position, _ in lr_trace] == [0, 1, 2]

    _fresh_process(mlm_train)
    amp_skips_at["calls"] = {1}  # the replayed epoch's first batch overflows
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert lr_trace[3] == (3, pytest.approx(saved_lr))
    assert [position for position, _ in lr_trace] == [0, 1, 2, 3, 4]  # 5 = the cap
    for position, lr in lr_trace:
        assert lr == pytest.approx(_expected_lr(position, **SCHEDULE)), position
    final = torch.load(out / "last.pt", map_location="cpu")
    assert final["update_counter"] == {"updates": 5, "amp_skips": 1}
    assert final["scheduler_state_dict"]["last_epoch"] == 5

    # The interrupted process never finished an epoch, so the log holds exactly one
    # result: the capped epoch of the resumed process, at the checkpoint's counts.
    records = _train_records(out)
    assert [(r["epoch"], r["update_counter"], r["update_history"]) for r in records] == [
        (1, {"updates": 5, "amp_skips": 1}, COMPLETE),
    ]
    assert records[-1]["update_counter"] == final["update_counter"]


# --------------------------------------------------------------------------- #
# CX06: a training resume needs the saved scheduler position
#
# `apply_checkpoint_state` skips a missing/None `scheduler_state_dict`: a weights-only
# warm start passes no scheduler and a direct caller may omit it. From a TRAINING
# RESUME that restores the optimizer at its advanced learning rate under a scheduler
# still at position 0, so the next applied update re-enters the initial warmup.
# `check_resume_scheduler_state` refuses that in `main`, before anything is applied.
# --------------------------------------------------------------------------- #
def _set_scheduler_state(path: Path, value) -> None:
    payload = torch.load(path, map_location="cpu")
    payload["scheduler_state_dict"] = value
    torch.save(payload, path)


def _set_scheduler_position(path: Path, value) -> None:
    payload = torch.load(path, map_location="cpu")
    payload["scheduler_state_dict"]["last_epoch"] = value
    torch.save(payload, path)


def _make_partial_count(path: Path) -> None:
    """An incomplete history beside a counter that is NOT the scheduler's position."""
    _set_counter(path, {"updates": 1, "amp_skips": 0})
    _set_history(path, _incomplete(0))


def _interrupted_scheduled_run(mlm_train, corpus: Path, out: Path, **cfg_kwargs) -> dict:
    """
    A run killed right after the intra-epoch `last.pt` of its 2nd applied update:
    a PARTIAL-epoch checkpoint (3 batches per epoch) with a live scheduler.
    """
    _run_main(
        mlm_train, _cfg(mlm_train, corpus, out, **cfg_kwargs),
        interrupt_after_save=lambda name, epoch, counters: (
            name == "last.pt" and counters["updates"] == 2
        ),
    )
    saved = torch.load(out / "last.pt", map_location="cpu")
    assert (saved["epoch"], saved["update_counter"]) == (0, {"updates": 2, "amp_skips": 0})
    assert saved["update_history"] == COMPLETE
    assert saved["scheduler_state_dict"]["last_epoch"] == 2
    return saved


@pytest.fixture
def group_lr_trace(mlm_train, monkeypatch):
    """
    One `(scheduler position, [learning rate of EVERY param group])` per real
    `optimizer.step()`, read immediately before the step. (`lr_trace` reads group 0
    only.) Clear the list between processes to separate the segments.
    """
    seen: list[tuple[int, list[float]]] = []
    holder: dict[str, object] = {}

    class TracingAdamW(torch.optim.AdamW):
        def step(self, *args, **kwargs):
            seen.append((holder["scheduler"].last_epoch, [g["lr"] for g in self.param_groups]))
            return super().step(*args, **kwargs)

    real_build = mlm_train.build_lr_scheduler

    def capture(*args, **kwargs):
        holder["scheduler"] = real_build(*args, **kwargs)
        return holder["scheduler"]

    monkeypatch.setattr(mlm_train, "AdamW", TracingAdamW)
    monkeypatch.setattr(mlm_train, "build_lr_scheduler", capture)
    return seen


MISSING_SCHEDULER_STATE = {
    "key absent": (lambda p: _drop_key(p, "scheduler_state_dict"), "has no 'scheduler_state_dict'"),
    "saved as None": (lambda p: _set_scheduler_state(p, None), "carries a None 'scheduler_state_dict'"),
}


@pytest.mark.parametrize(
    "damage, message", MISSING_SCHEDULER_STATE.values(), ids=MISSING_SCHEDULER_STATE.keys()
)
def test_a_scheduled_resume_without_scheduler_state_is_refused_before_any_state_is_applied(
    mlm_train, steps, corpus, tmp_path, state_spy, damage, message
):
    """
    The spies sit on the real `load_state_dict` of the model, optimizer, scheduler and
    scaler and on the RNG restore, so a refusal that fired after the optimizer was
    applied (the bug: its advanced LR under a scheduler at position 0) cannot pass.
    """
    out = tmp_path / "run"
    cfg_kwargs = _schedule_cfg()
    _interrupted_scheduled_run(mlm_train, corpus, out, **cfg_kwargs)
    damage(out / "last.pt")
    before = _snapshot(out)
    _fresh_process(mlm_train)
    state_spy.labels.clear()
    steps.taken = 0

    with pytest.raises(ValueError, match=message):
        _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert state_spy.labels == [], "a refused resume applied state"
    assert steps.taken == 0
    assert _snapshot(out) == before  # last.pt and both sidecars untouched


@pytest.mark.parametrize("position", [0, 1, 3], ids=["fresh", "behind", "ahead"])
def test_a_scheduler_position_that_contradicts_the_update_counter_is_refused(
    mlm_train, steps, corpus, tmp_path, state_spy, position
):
    out = tmp_path / "run"
    cfg_kwargs = _schedule_cfg()
    _interrupted_scheduled_run(mlm_train, corpus, out, **cfg_kwargs)  # counter 2, position 2
    _set_scheduler_position(out / "last.pt", position)
    before = _snapshot(out)
    _fresh_process(mlm_train)
    state_spy.labels.clear()
    steps.taken = 0

    with pytest.raises(ValueError, match="disagrees with its update counter") as refused:
        _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    # The diagnostic names the file and BOTH numbers, so the damage can be located.
    message = str(refused.value)
    assert str(out / "last.pt") in message
    assert f"last_epoch={position}" in message
    assert "updates=2" in message and "amp_skips=0" in message
    assert state_spy.labels == [], "a refused resume applied state"
    assert steps.taken == 0
    assert _snapshot(out) == before


def test_a_malformed_scheduler_state_is_refused_before_any_state_is_applied(
    mlm_train, steps, corpus, tmp_path, state_spy
):
    out = tmp_path / "run"
    cfg_kwargs = _schedule_cfg()
    saved = _interrupted_scheduled_run(mlm_train, corpus, out, **cfg_kwargs)
    # The rest of the shape/type matrix runs against the real guard in
    # test_the_guard_refuses_a_malformed_position_whatever_the_history; `main` keeps the
    # case a coercing check would let through (2.0 == 2, the counter's value).
    state = {**saved["scheduler_state_dict"], "last_epoch": 2.0}
    _set_scheduler_state(out / "last.pt", state)
    before = _snapshot(out)
    _fresh_process(mlm_train)
    state_spy.labels.clear()
    steps.taken = 0

    with pytest.raises(ValueError, match="non-negative integer"):
        _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert state_spy.labels == [], "state was applied from a rejected payload"
    assert steps.taken == 0
    assert _snapshot(out) == before


def test_a_valid_scheduled_resume_continues_every_groups_learning_rate(
    mlm_train, corpus, tmp_path, group_lr_trace, state_spy
):
    """
    The guard must not refuse a good checkpoint, and the resumed schedule must pick
    up at the saved position with EACH param group at its saved LR. (The same check
    with a multiplied group is `test_a_resume_restores_every_groups_learning_rate_
    under_a_new_module_multiplier`; that needs an antigen-stage model.)
    """
    out = tmp_path / "run"
    cfg_kwargs = _schedule_cfg(max_updates=6)
    saved = _interrupted_scheduled_run(mlm_train, corpus, out, **cfg_kwargs)
    saved_lrs = [g["lr"] for g in saved["optimizer_state_dict"]["param_groups"]]
    assert len(saved_lrs) == 2  # decay / no-decay
    assert saved_lrs == pytest.approx([_expected_lr(2, **SCHEDULE)] * 2)
    assert [position for position, _ in group_lr_trace] == [0, 1]

    group_lr_trace.clear()
    _fresh_process(mlm_train)
    state_spy.labels.clear()
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert {"optimizer", "scheduler"} <= set(state_spy.labels)  # it really resumed
    # The first update after the resume is taken at the saved position, every group at
    # its saved LR: not back at position 0's warmup.
    assert group_lr_trace[0] == (2, pytest.approx(saved_lrs))
    assert [position for position, _ in group_lr_trace] == [2, 3, 4, 5]  # 6 = the cap
    for position, lrs in group_lr_trace:
        assert lrs == pytest.approx([_expected_lr(position, **SCHEDULE)] * 2), position
    final = torch.load(out / "last.pt", map_location="cpu")
    assert final["update_counter"] == {"updates": 6, "amp_skips": 0}
    assert final["scheduler_state_dict"]["last_epoch"] == 6


@pytest.mark.parametrize(
    "make_incomplete, final_updates",
    [(_drop_counter, 12), (_make_partial_count, 13)],
    ids=["legacy counters dropped", "partial counter"],
)
def test_an_incomplete_history_keeps_the_saved_scheduler_position_without_guessing(
    mlm_train, corpus, tmp_path, group_lr_trace, state_spy, make_incomplete, final_updates
):
    """
    Beside an incomplete history the counters are a lower bound ("updates since epoch
    N"), not the lifetime total the scheduler position follows, so the two are not
    compared and the saved position is kept: the schedule continues, the counters
    restart (or carry on from their partial value).
    """
    out = tmp_path / "run"
    cfg_kwargs = _schedule_cfg()
    saved = _interrupted_scheduled_run(mlm_train, corpus, out, **cfg_kwargs)
    saved_lrs = [g["lr"] for g in saved["optimizer_state_dict"]["param_groups"]]
    make_incomplete(out / "last.pt")

    group_lr_trace.clear()
    _fresh_process(mlm_train)
    state_spy.labels.clear()
    _run_main(mlm_train, _cfg(mlm_train, corpus, out, resume_from_last=True, **cfg_kwargs))

    assert {"optimizer", "scheduler"} <= set(state_spy.labels)
    assert group_lr_trace[0] == (2, pytest.approx(saved_lrs))
    assert [position for position, _ in group_lr_trace] == list(range(2, 14))
    final = torch.load(out / "last.pt", map_location="cpu")
    assert final["update_history"] == _incomplete(0)  # still qualified
    assert final["update_counter"]["updates"] == final_updates
    assert final["scheduler_state_dict"]["last_epoch"] == 14  # not the counter's value


def test_a_scheduled_weights_only_warm_start_needs_no_scheduler_state(
    mlm_train, corpus, tmp_path
):
    """The guard is for a training RESUME: a warm start from a checkpoint that never
    had a scheduler (state None) still works and schedules from position 0."""
    parent = tmp_path / "parent"
    _run_main(mlm_train, _cfg(mlm_train, corpus, parent, max_updates=4))
    assert torch.load(parent / "last.pt", map_location="cpu")["scheduler_state_dict"] is None

    _fresh_process(mlm_train)
    child = tmp_path / "child"
    _run_main(
        mlm_train,
        _cfg(
            mlm_train, corpus, child, max_updates=4, warmup_steps=2,
            init_checkpoint=str(parent / "last.pt"),
        ),
    )

    final = torch.load(child / "last.pt", map_location="cpu")
    assert final["update_counter"] == {"updates": 4, "amp_skips": 0}
    assert final["scheduler_state_dict"]["last_epoch"] == 4  # its own schedule from 0


def _guard_scheduler(mlm_train):
    cfg = mlm_train.TrainConfig(data_path="x", learning_rate=1e-3, warmup_steps=2)
    scheduler = mlm_train.build_lr_scheduler(
        mlm_train.build_optimizer(torch.nn.Linear(3, 3), cfg), cfg
    )
    assert scheduler is not None
    return scheduler


def _payload_at(scheduler, position) -> dict:
    """A checkpoint payload carrying the scheduler's real state with `last_epoch` set."""
    state = scheduler.state_dict()
    state["last_epoch"] = position
    return {"scheduler_state_dict": state}


def test_the_guard_checks_nothing_for_a_run_without_a_scheduler(mlm_train, tmp_path):
    counters = {"updates": 4, "amp_skips": 0}
    for payload in ({}, {"scheduler_state_dict": None}, {"scheduler_state_dict": [1]}):
        assert mlm_train.check_resume_scheduler_state(
            payload, None, counters, COMPLETE, tmp_path / "last.pt"
        ) is None


def test_the_guard_compares_the_position_to_applied_updates_not_to_batches(mlm_train, tmp_path):
    """Seven batches, four applied (three AMP skips): the scheduler stood still on the
    skips, so its position is the applied count and must not be `updates + amp_skips`."""
    scheduler = _guard_scheduler(mlm_train)
    counters = {"updates": 4, "amp_skips": 3}
    path = tmp_path / "last.pt"

    mlm_train.check_resume_scheduler_state(
        _payload_at(scheduler, 4), scheduler, counters, COMPLETE, path
    )
    with pytest.raises(ValueError, match="disagrees with its update counter"):
        mlm_train.check_resume_scheduler_state(
            _payload_at(scheduler, 7), scheduler, counters, COMPLETE, path
        )


@pytest.mark.parametrize(
    "state, message",
    [
        ([2], "must be a mapping"),
        ("last_epoch=4", "must be a mapping"),
        ({"base_lrs": [1e-3]}, "non-negative integer"),
        ({"last_epoch": True}, "non-negative integer"),
        ({"last_epoch": 4.0}, "non-negative integer"),
        ({"last_epoch": "4"}, "non-negative integer"),
        ({"last_epoch": -1}, "non-negative integer"),
        ({"last_epoch": None}, "non-negative integer"),
    ],
)
@pytest.mark.parametrize("history", [COMPLETE, _incomplete(0)], ids=["complete", "incomplete"])
def test_the_guard_refuses_a_malformed_position_whatever_the_history(
    mlm_train, tmp_path, state, message, history
):
    scheduler = _guard_scheduler(mlm_train)
    with pytest.raises(ValueError, match=message):
        mlm_train.check_resume_scheduler_state(
            {"scheduler_state_dict": state}, scheduler,
            {"updates": 4, "amp_skips": 0}, history, tmp_path / "last.pt",
        )


@pytest.mark.parametrize("position", [0, 4, 99])
def test_the_guard_accepts_any_well_formed_position_beside_an_incomplete_history(
    mlm_train, tmp_path, position
):
    scheduler = _guard_scheduler(mlm_train)
    mlm_train.check_resume_scheduler_state(
        _payload_at(scheduler, position), scheduler,
        {"updates": 4, "amp_skips": 0}, _incomplete(2), tmp_path / "last.pt",
    )


def test_the_generic_loader_still_applies_a_checkpoint_with_no_scheduler_state(
    mlm_train, tmp_path, tokenizer
):
    """
    Pins both halves of the contract. `load_checkpoint` / `apply_checkpoint_state` keep
    their established semantics (no refusal, the optimizer still loads, the scheduler is
    left alone): a weights-only or direct call may deliberately omit the scheduler. And
    it shows the divergence `main`'s guard exists for: the advanced LR under a scheduler
    at position 0.
    """
    cfg = _cfg(
        mlm_train, tmp_path / "unused.jsonl.gz", tmp_path / "run",
        learning_rate=1e-3, warmup_steps=2, lr_schedule="cosine", min_lr_ratio=0.1,
    )
    device = torch.device("cpu")
    model = mlm_train.build_model(tokenizer, cfg, device)
    optimizer = mlm_train.build_optimizer(model, cfg)
    scheduler = mlm_train.build_lr_scheduler(optimizer, cfg, total_steps=12)
    for _ in range(4):
        optimizer.step()
        scheduler.step()
    advanced = [g["lr"] for g in optimizer.param_groups]
    assert advanced == pytest.approx([_expected_lr(4, **SCHEDULE)] * 2)

    path = tmp_path / "last.pt"
    mlm_train.save_checkpoint(
        path, model, optimizer, cfg, epoch=0, val_loss=1.0, scheduler=scheduler,
        update_counter={"updates": 4, "amp_skips": 0}, update_history=COMPLETE,
    )
    _set_scheduler_state(path, None)

    fresh = mlm_train.build_model(tokenizer, cfg, device)
    fresh_optimizer = mlm_train.build_optimizer(fresh, cfg)
    fresh_scheduler = mlm_train.build_lr_scheduler(fresh_optimizer, cfg, total_steps=12)
    loaded = mlm_train.load_checkpoint(
        path, fresh, optimizer=fresh_optimizer, scheduler=fresh_scheduler
    )

    assert loaded["epoch"] == 0
    assert [g["lr"] for g in fresh_optimizer.param_groups] == pytest.approx(advanced)
    assert fresh_scheduler.last_epoch == 0  # the position was never restored


def test_a_resume_restores_every_groups_learning_rate_under_a_new_module_multiplier(
    mlm_train, tokenizer, tmp_path
):
    """
    `new_module_lr_multiplier != 1` splits the optimizer into four groups, two at 4x the
    base LR. Run the very calls `main` makes on a resume (resolve the counters, guard the
    scheduler, apply the payload) on real objects and require EVERY group's LR, and the
    schedule after it, to match an uninterrupted run. (Antigen stages only, so this
    drives the functions rather than `main`, which would need an antigen corpus.)
    """
    cfg = mlm_train.TrainConfig(
        data_path="x", training_stage="antigen_real_label_refine", max_length=192,
        d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0, learning_rate=1e-3,
        warmup_steps=2, lr_schedule="cosine", min_lr_ratio=0.1, new_module_lr_multiplier=4.0,
    )
    horizon = 12
    bases = [cfg.learning_rate] * 2 + [cfg.learning_rate * 4.0] * 2

    def objects(seed: int):
        torch.manual_seed(seed)
        model = mlm_train.build_model(tokenizer, cfg, torch.device("cpu"))
        optimizer = mlm_train.build_optimizer(model, cfg)
        return model, optimizer, mlm_train.build_lr_scheduler(optimizer, cfg, total_steps=horizon)

    def update(model, optimizer, scheduler) -> None:
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.full_like(parameter, 1e-3)
        optimizer.step()
        scheduler.step()

    def group_lrs(optimizer) -> list[float]:
        return [g["lr"] for g in optimizer.param_groups]

    def expected(position: int) -> list[float]:
        return [
            _expected_lr(position, base=base, warmup=2, total=horizon, floor=0.1)
            for base in bases
        ]

    model, optimizer, scheduler = objects(0)
    assert len(optimizer.param_groups) == 4
    for _ in range(3):
        update(model, optimizer, scheduler)
    saved_lrs = group_lrs(optimizer)
    assert saved_lrs == pytest.approx(expected(3))
    assert saved_lrs[2] == pytest.approx(4.0 * saved_lrs[0])  # the multiplier is live

    path = tmp_path / "last.pt"
    mlm_train.save_checkpoint(
        path, model, optimizer, cfg, epoch=0, val_loss=1.0, scheduler=scheduler,
        update_counter={"updates": 3, "amp_skips": 1}, update_history=COMPLETE,
    )
    payload = torch.load(path, map_location="cpu")
    resumed, resumed_optimizer, resumed_scheduler = objects(1)  # weights must come from the file

    counters, history = mlm_train.resolve_resume_update_state(payload, cfg, path)
    mlm_train.check_resume_scheduler_state(payload, resumed_scheduler, counters, history, path)
    mlm_train.apply_checkpoint_state(
        payload, path, resumed, optimizer=resumed_optimizer, scheduler=resumed_scheduler
    )

    assert resumed_scheduler.last_epoch == 3
    assert group_lrs(resumed_optimizer) == pytest.approx(saved_lrs)  # the pre-next-step LRs
    for position in range(4, 9):
        update(model, optimizer, scheduler)
        update(resumed, resumed_optimizer, resumed_scheduler)
        assert group_lrs(resumed_optimizer) == pytest.approx(group_lrs(optimizer)), position
        assert group_lrs(resumed_optimizer) == pytest.approx(expected(position)), position
