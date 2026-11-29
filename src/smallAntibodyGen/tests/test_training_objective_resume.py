"""Exercise objective reporting and epoch-boundary continuation through the trainer."""
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F


@pytest.fixture
def trainer(project_root, tmp_path, monkeypatch, cpu_only_cuda):
    spec = importlib.util.spec_from_file_location(
        "mlm_train_review", project_root.parents[1] / "scripts" / "mlm_train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Hash a small, stable source fixture. Do not stub fingerprint comparison or
    # state restoration; both are exercised by main().
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text("# resume fixture\n", encoding="utf8")
    monkeypatch.setattr(module, "PROJECT_ROOT", source)
    return module


@pytest.fixture
def world(trainer, tmp_path, tokenizer, write_processed_jsonl_gz):
    rows = []
    sequence = "EVQLVESGGGLVACDEFGWYQQKPGKAPKL"
    for index in range(12):
        length = 2 + index % 3
        rows.append({
            "record_id": f"r{index}", "sequence": sequence,
            "sequence_heavy": sequence, "heavy_locus": "IGH",
            "locus": "PAIRED_ANTIGEN", "chain_group": "paired_antigen",
            "sequence_antigen": "ACDEFGHIKLMNPQRSTVWY", "antigen_length": 20,
            "length": len(sequence), "split": "train" if index < 8 else "val",
            "target_key": f"fixture:{index % 3}", "dataset": "fixture",
            "binder_label": index % 2, "affinity_type": "bool",
            "affinity_strength_quantile": (index % 5) / 4,
            "cdr3_start_aa_heavy": 12, "cdr3_end_aa_heavy": 12 + length,
            "cdr3_aa_heavy": sequence[12:12 + length],
        })
    data = write_processed_jsonl_gz(tmp_path / "antigen.jsonl.gz", rows)
    cfg = trainer.TrainConfig(
        data_path=str(data), training_stage="antigen_real_label_refine",
        init_checkpoint=str(tmp_path / "parent.pt"), output_dir=str(tmp_path / "run"),
        epochs=3, batch_size=4, eval_batch_size=4, max_length=64,
        d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0,
        mask_probability=0.4, shuffle_antigen_probability=0.0,
        mlm_loss_weight=0.7, compatibility_loss_weight=0.4,
        strength_loss_weight=0.3, length_loss_weight=0.2, length_head_max=8,
        learning_rate=1e-3, device="cpu", show_progress=False,
        resume_from_last=False, train_num_workers=0, eval_num_workers=0)
    cfg.validate()
    trainer.set_seed(23)
    model = trainer.build_model(tokenizer, cfg, torch.device("cpu"))
    train, val = trainer.build_datasets(cfg)
    batch = trainer.build_eval_loader(val, tokenizer, cfg).collate_fn(val.records)
    return cfg, model, train, val, batch


def _slice_batch(batch, indices):
    size = batch["antibody_input_ids"].shape[0]
    return {key: (value[indices] if torch.is_tensor(value) and value.ndim and value.shape[0] == size
                  else [value[i] for i in indices] if isinstance(value, list) and len(value) == size
                  else value) for key, value in batch.items()}


def _expected_terms(model, batch):
    """Compute each sample/token's contribution without model.compute_losses."""
    model.eval()
    with torch.no_grad():
        mlm, compatibility, strength = model(
            **{key: batch[key] for key in ("antibody_input_ids", "antibody_attention_mask",
                                           "antigen_input_ids", "antigen_attention_mask")},
            return_strength=True)
        length = model.forward_length_query(
            antibody_input_ids=batch["length_query_input_ids"],
            antibody_attention_mask=batch["length_query_attention_mask"],
            antigen_input_ids=batch["antigen_input_ids"],
            antigen_attention_mask=batch["antigen_attention_mask"])
        target = batch["antibody_labels"]
        cm, sm, lm = (batch[key].bool() for key in
                      ("compatibility_mask", "strength_mask", "length_label_mask"))
        return {
            "mlm": F.cross_entropy(mlm[target != -100], target[target != -100]).item(),
            "compatibility": F.cross_entropy(compatibility[cm], batch["compatibility_labels"][cm]).item(),
            "strength": ((strength[sm] - batch["strength_targets"][sm]) ** 2).mean().item(),
            "length": F.cross_entropy(length[lm], batch["length_labels"][lm]).item(),
        }


def _weighted(cfg, terms):
    return sum(getattr(cfg, name + "_loss_weight") * value for name, value in terms.items())


# (right, wrong) supervised MLM tokens per row of the fixed four-row batch: unequal
# denominators and mixed accuracy, so the token-pooled accuracy (4/9) differs from
# the mean of per-batch accuracies under every multi-batch partition below.
MLM_PLAN = ((1, 0), (1, 2), (0, 2), (2, 1))
SAFE_LOGIT_MARGIN = 1e-3


def _mlm_logits(model, batch):
    model.eval()
    with torch.no_grad():
        return model(
            **{key: batch[key] for key in ("antibody_input_ids", "antibody_attention_mask",
                                           "antigen_input_ids", "antigen_attention_mask")},
            return_strength=True)[0]


def _supervise_mlm_deliberately(model, batch, plan):
    """Relabel the MLM targets from the fixed model's own predictions.

    ``right`` positions get the argmax token and ``wrong`` positions a different one,
    so each row's correct/total count is chosen rather than whatever a random model
    happens to score. Only positions whose top logit leads the runner-up by
    ``SAFE_LOGIT_MARGIN`` are used: a near-tie could flip its argmax between batch
    partitions and move the expected count.
    """
    logits = _mlm_logits(model, batch)
    top = logits.topk(2, dim=-1).values
    margin = top[..., 0] - top[..., 1]
    predicted = logits.argmax(dim=-1)
    labels = torch.full_like(batch["antibody_labels"], -100)
    for row, (right, wrong) in enumerate(plan):
        usable = margin[row].masked_fill(~batch["antibody_attention_mask"][row].bool(), -1.0)
        chosen = usable.topk(right + wrong).indices
        assert usable[chosen].min() > SAFE_LOGIT_MARGIN, f"row {row}: too few clear-margin positions"
        labels[row, chosen[:right]] = predicted[row, chosen[:right]]
        labels[row, chosen[right:]] = (predicted[row, chosen[right:]] + 1) % logits.shape[-1]
    batch["antibody_labels"] = labels


@pytest.mark.parametrize("phase", ["train", "evaluate"])
def test_each_objective_is_pooled_over_its_own_items_in_unequal_batches(
    trainer, world, tokenizer, monkeypatch, phase,
):
    cfg, model, training, validation, batch = world
    # Different supervision denominators; hold corruption fixed while changing
    # batch partition, otherwise this would compare different MLM tasks.
    batch["strength_mask"] = torch.tensor([True, False, True, True])
    batch["length_label_mask"] = torch.tensor([False, True, True, False])
    batch["compatibility_mask"] = torch.tensor([True, False, True, True])
    _supervise_mlm_deliberately(model, batch, MLM_PLAN)
    # The loss reference is computed AFTER relabelling, from the labels themselves.
    reference = _expected_terms(model, batch)
    expected = _weighted(cfg, reference)
    pooled_accuracy = (sum(right for right, _ in MLM_PLAN)
                       / sum(right + wrong for right, wrong in MLM_PLAN))
    for partitions in ([[0, 1, 2, 3]], [[0], [1, 2, 3]], [[0, 1], [2], [3]]):
        batches = [_slice_batch(batch, indices) for indices in partitions]
        planned = [(sum(MLM_PLAN[i][0] for i in indices),
                    sum(sum(MLM_PLAN[i]) for i in indices)) for indices in partitions]
        # Preconditions: the fixed model really scores each partition as planned,
        # and a mean of per-batch accuracies would be a different number.
        for part, counts in zip(batches, planned):
            assert trainer.masked_accuracy_counts(
                _mlm_logits(model, part), part["antibody_labels"]) == counts
        if len(partitions) > 1:
            mean_of_batches = sum(correct / total for correct, total in planned) / len(planned)
            assert mean_of_batches != pytest.approx(pooled_accuracy, abs=0.01)
        if phase == "evaluate":
            monkeypatch.setattr(trainer, "build_eval_loader", lambda *a, **k: batches)
            metrics = trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
        else:
            monkeypatch.setattr(trainer, "build_train_loader", lambda *a, **k: batches)
            # Real gradients, no parameter changes: pooling is compared at one
            # fixed model, rather than conflating it with SGD batch-size effects.
            optimizer = trainer.build_optimizer(model, cfg)
            for group in optimizer.param_groups:
                group["lr"] = 0.0
            trainer.reset_update_counter()
            metrics = trainer.train_one_epoch(
                model, training, tokenizer, optimizer,
                torch.amp.GradScaler("cuda", enabled=False), None, cfg, torch.device("cpu"), epoch=0)
        assert metrics["loss"] == pytest.approx(expected, rel=2e-6, abs=1e-7)
        for term, value in reference.items():
            assert metrics[term + "_loss"] == pytest.approx(value, rel=2e-6, abs=1e-7)
        assert metrics["mlm_acc"] == pytest.approx(pooled_accuracy, abs=1e-9)
        assert metrics["strength_eligible_rows"] == 3
        assert metrics["length_eligible_rows"] == 2


@pytest.mark.parametrize("head", ["strength", "length"])
def test_corrupting_each_auxiliary_head_changes_default_checkpoint_selection(
    trainer, world, tokenizer, monkeypatch, head,
):
    cfg, model, _, validation, batch = world
    monkeypatch.setattr(trainer, "build_eval_loader", lambda *a, **k: [batch])
    before = trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
    reference_before = _expected_terms(model, batch)
    with torch.no_grad():
        module = getattr(model, head + "_head")
        module.weight.zero_()
        module.bias.zero_()
        module.bias[0] = 8  # Impossible length 1, or badly biased strength.
    after = trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
    reference_after = _expected_terms(model, batch)
    difference = trainer.select_checkpoint_metric_value(cfg, after) - trainer.select_checkpoint_metric_value(cfg, before)
    expected = getattr(cfg, head + "_loss_weight") * (reference_after[head] - reference_before[head])
    assert expected > 0.1
    assert difference == pytest.approx(expected, rel=2e-6)
    assert after["core_loss_without_aux_heads"] == before["core_loss_without_aux_heads"]
    compat_cfg = replace(cfg, best_checkpoint_metric="val_compat_loss")
    assert trainer.select_checkpoint_metric_value(compat_cfg, after) == before["compatibility_loss"]


@pytest.mark.parametrize("missing", ["strength", "length", "compatibility"])
def test_unmeasured_enabled_terms_are_unavailable_and_disabled_terms_do_not_poison_selection(
    trainer, world, tokenizer, monkeypatch, missing,
):
    cfg, model, _, validation, batch = world
    key = {"strength": "strength_mask", "length": "length_label_mask",
           "compatibility": "compatibility_mask"}[missing]
    batch[key].zero_()
    monkeypatch.setattr(trainer, "build_eval_loader", lambda *a, **k: [batch])
    metrics = trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
    assert math.isnan(metrics["loss"]) and math.isnan(metrics[missing + "_loss"])
    with pytest.raises(ValueError, match=missing):
        trainer.require_measurable_selection(cfg, metrics)
    disabled = replace(cfg, **{missing + "_loss_weight": 0.0})
    enabled_metrics = trainer.evaluate(model, validation, tokenizer, disabled, torch.device("cpu"))
    assert math.isfinite(enabled_metrics["loss"])
    trainer.require_measurable_selection(disabled, enabled_metrics)
    if missing == "compatibility":
        explicit = replace(disabled, best_checkpoint_metric="val_compat_loss")
        with pytest.raises(ValueError, match="compatibility"):
            trainer.require_measurable_selection(explicit, enabled_metrics)


def test_heads_off_preserves_observed_core_loss_and_skips_disabled_unmeasured_mlm(
    trainer, world, tokenizer, monkeypatch,
):
    cfg, model, _, validation, batch = world
    cfg = replace(cfg, strength_loss_weight=0.0, length_loss_weight=0.0)
    monkeypatch.setattr(trainer, "build_eval_loader", lambda *a, **k: [batch])
    metrics = trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
    assert metrics["loss"] == cfg.mlm_loss_weight * metrics["mlm_loss"] + cfg.compatibility_loss_weight * metrics["compatibility_loss"]
    assert "core_loss_without_aux_heads" not in metrics
    assert "strength_loss" not in metrics and "length_loss" not in metrics
    batch["antibody_labels"].fill_(-100)
    cfg = replace(cfg, mlm_loss_weight=0)
    metrics = trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
    assert math.isnan(metrics["mlm_loss"])
    assert metrics["loss"] == cfg.compatibility_loss_weight * metrics["compatibility_loss"]


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def _assert_equal(left, right):
    if torch.is_tensor(left):
        assert left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_equal(a, b)
    else:
        assert left == right


def test_real_evaluation_preserves_every_cpu_training_rng(trainer, world, tokenizer):
    cfg, model, _, validation, _ = world
    trainer.set_seed(999)
    before = _rng_state()
    trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
    _assert_equal(_rng_state(), before)


def test_empty_validation_reports_zero_auxiliary_coverage(trainer, world, tokenizer, monkeypatch):
    cfg, model, _, validation, _ = world
    monkeypatch.setattr(trainer, "build_eval_loader", lambda *a, **k: [])
    metrics = trainer.evaluate(model, validation, tokenizer, cfg, torch.device("cpu"))
    assert math.isnan(metrics["loss"])
    assert metrics["strength_eligible_rows"] == metrics["length_eligible_rows"] == 0
    with pytest.raises(ValueError, match="eligible"):
        trainer.require_measurable_selection(cfg, metrics)


class Interrupted(Exception):
    pass


def _main(trainer, cfg, monkeypatch, interrupt_epoch=None):
    cfg.validate()
    original_save = trainer.save_checkpoint
    interrupted = False

    def save(*args, **kwargs):
        original_save(*args, **kwargs)
        if Path(kwargs["path"]).name == "last.pt" and kwargs["epoch"] == interrupt_epoch:
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "parse_args", lambda: cfg)
        patch.setattr(trainer, "save_checkpoint", save)
        try:
            trainer.main()
        except Interrupted:
            assert interrupt_epoch is not None
            interrupted = True
    assert interrupted == (interrupt_epoch is not None)


def _parent(trainer, cfg, tokenizer):
    # A fresh, matching random parent for engineering tests. Historical models
    # are never coerced or rewritten; main still runs its real warm-start gate.
    model = trainer.build_model(tokenizer, cfg, torch.device("cpu"))
    trainer.save_checkpoint(Path(cfg.init_checkpoint), model, trainer.build_optimizer(model, cfg),
                            cfg, epoch=0, val_loss=1.0)


@pytest.mark.parametrize("stopping", [False, True])
def test_real_main_same_horizon_dropout_resume_matches_all_training_state(
    trainer, world, tokenizer, tmp_path, monkeypatch, stopping,
):
    cfg, _, _, _, _ = world
    cfg = replace(cfg, dropout=0.25, epochs=6 if stopping else 3,
                  warmup_steps=1, lr_schedule="cosine", min_lr_ratio=0.1,
                  early_stopping_patience=3 if stopping else 0,
                  early_stopping_min_delta=1e6 if stopping else 0)
    _parent(trainer, cfg, tokenizer)
    whole = replace(cfg, output_dir=str(tmp_path / "whole"))
    split = replace(cfg, output_dir=str(tmp_path / "split"))
    _main(trainer, whole, monkeypatch)
    _main(trainer, split, monkeypatch, interrupt_epoch=2)
    interrupted = torch.load(Path(split.output_dir) / "last.pt", map_location="cpu")
    assert interrupted["epoch"] == 2
    assert interrupted["early_stopping_state"] == {
        "epochs_without_improvement": 1 if stopping else 0, "stopped": False}
    _main(trainer, replace(split, resume_from_last=True), monkeypatch)
    keys = ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict",
            "rng_state", "update_counter", "update_history", "early_stopping_state",
            "selection_definition", "epoch", "val_loss", "best_val_loss")
    for filename in ("last.pt", "best.pt"):
        reference = torch.load(Path(whole.output_dir) / filename, map_location="cpu")
        resumed = torch.load(Path(split.output_dir) / filename, map_location="cpu")
        for key in keys:
            _assert_equal(resumed[key], reference[key])
    final = torch.load(Path(split.output_dir) / "last.pt", map_location="cpu")
    assert final["epoch"] == (4 if stopping else 3)
    assert final["update_counter"]["updates"] > 0
    assert final["update_counter"]["amp_skips"] == 0
    parent = torch.load(cfg.init_checkpoint, map_location="cpu")["model_state_dict"]
    for head in ("strength_head.weight", "length_head.weight"):
        assert not torch.equal(parent[head], final["model_state_dict"][head])
    if stopping:
        paths = [Path(split.output_dir) / name for name in ("last.pt", "best.pt", "metrics.jsonl")]
        original = {path: path.read_bytes() for path in paths}
        with monkeypatch.context() as patch:
            patch.setattr(trainer, "train_one_epoch", lambda *a, **k: pytest.fail("stopped run trained"))
            patch.setattr(trainer, "evaluate", lambda *a, **k: pytest.fail("stopped run evaluated"))
            _main(trainer, replace(split, resume_from_last=True), patch)
        assert {path: path.read_bytes() for path in paths} == original


# A value of None means the field is DELETED from the checkpoint, not stored as None.
RESUME_METADATA_REFUSALS = [
    ("selection_definition", None, "selection"),
    ("selection_definition", {"version": 2.0, "metric": "val_loss"}, "selection"),
    ("selection_definition", {"version": True, "metric": "val_loss"}, "selection"),
    ("selection_definition", {"version": 2}, "malformed"),
    ("selection_definition", {"version": 2, "metric": "val_compat_loss"}, "tracked"),
    ("early_stopping_state", None, "early-stopping"),
    ("early_stopping_state", {"epochs_without_improvement": True, "stopped": False}, "integer"),
    ("early_stopping_state", {"epochs_without_improvement": 1, "stopped": True}, "patience"),
    ("early_stopping_state", {"epochs_without_improvement": 1.0, "stopped": False}, "integer"),
    ("early_stopping_state", {"epochs_without_improvement": 0, "stopped": "false"}, "bool"),
    ("early_stopping_state", {"epochs_without_improvement": 0, "stopped": False, "extra": 1}, "keys"),
]


@pytest.mark.parametrize("field,value,match", RESUME_METADATA_REFUSALS)
def test_resume_validators_refuse_each_malformed_selection_and_patience_record(
    trainer, tmp_path, field, value, match,
):
    cfg = trainer.TrainConfig(
        data_path="unused", training_stage="antigen_real_label_refine",
        strength_loss_weight=0.3, length_loss_weight=0.2, early_stopping_patience=3)
    validators = {
        "selection_definition": trainer.resolve_resume_selection_definition,
        "early_stopping_state": trainer.resolve_resume_early_stopping_state,
    }
    path = tmp_path / "last.pt"
    checkpoint = {
        "selection_definition": trainer.selection_definition(cfg),
        "early_stopping_state": {"epochs_without_improvement": 1, "stopped": False},
    }
    for validate in validators.values():
        validate(checkpoint, cfg, path)  # the undamaged record is accepted
    if value is None:
        checkpoint.pop(field)
    else:
        checkpoint[field] = value
    with pytest.raises(ValueError, match=match):
        validators[field](checkpoint, cfg, path)


# The validator test above exhausts the malformed shapes and types. `main` keeps one case
# per refusal path: missing selection with active heads, a changed selection metric (only
# the checkpoint's record changes; editing cfg would trip the fingerprint guard first), a
# missing enabled-patience state, and a present state that contradicts the patience.
@pytest.mark.parametrize("field,value,match", [
    ("selection_definition", None, "selection"),
    ("selection_definition", {"version": 2, "metric": "val_compat_loss"}, "tracked"),
    ("early_stopping_state", None, "early-stopping"),
    ("early_stopping_state", {"epochs_without_improvement": 1, "stopped": True}, "patience"),
])
def test_resume_contract_refusals_happen_before_any_checkpoint_state_is_applied(
    trainer, world, tokenizer, tmp_path, monkeypatch, field, value, match,
):
    cfg, _, _, _, _ = world
    cfg = replace(cfg, epochs=3, early_stopping_patience=3)
    _parent(trainer, cfg, tokenizer)
    _main(trainer, cfg, monkeypatch, interrupt_epoch=1)
    path = Path(cfg.output_dir) / "last.pt"
    payload = torch.load(path, map_location="cpu")
    if value is None:
        payload.pop(field)
    else:
        payload[field] = value
    torch.save(payload, path)
    paths = [Path(cfg.output_dir) / name for name in ("last.pt", "best.pt", "metrics.jsonl", "run_fingerprint.json")]
    original = {path: path.read_bytes() for path in paths}
    monkeypatch.setattr(trainer, "apply_checkpoint_state", lambda *a, **k: pytest.fail("state applied before refusal"))
    with pytest.raises(ValueError, match=match):
        _main(trainer, replace(cfg, resume_from_last=True), monkeypatch)
    assert {path: path.read_bytes() for path in paths} == original


@pytest.mark.parametrize("metric,heads", [("val_loss", False), ("val_compat_loss", True)])
def test_compatible_legacy_selection_and_disabled_patience_can_still_resume(
    trainer, world, tokenizer, monkeypatch, metric, heads,
):
    cfg, _, _, _, _ = world
    cfg = replace(cfg, epochs=2, best_checkpoint_metric=metric,
                  strength_loss_weight=0.3 if heads else 0.0,
                  length_loss_weight=0.2 if heads else 0.0)
    _parent(trainer, cfg, tokenizer)
    _main(trainer, cfg, monkeypatch, interrupt_epoch=1)
    path = Path(cfg.output_dir) / "last.pt"
    payload = torch.load(path, map_location="cpu")
    payload.pop("selection_definition")
    payload.pop("early_stopping_state")
    torch.save(payload, path)
    _main(trainer, replace(cfg, resume_from_last=True), monkeypatch)
    assert torch.load(path, map_location="cpu")["epoch"] == 2


def test_legacy_auxiliary_checkpoint_remains_available_for_weights_only_initialization(
    trainer, world, tokenizer, tmp_path, monkeypatch,
):
    cfg, _, _, _, _ = world
    _parent(trainer, cfg, tokenizer)
    _main(trainer, cfg, monkeypatch, interrupt_epoch=1)
    legacy = Path(cfg.output_dir) / "last.pt"
    payload = torch.load(legacy, map_location="cpu")
    payload.pop("selection_definition")
    payload.pop("early_stopping_state")
    torch.save(payload, legacy)
    warm = replace(cfg, epochs=1, init_checkpoint=str(legacy),
                   output_dir=str(tmp_path / "new-warm-run"), early_stopping_patience=2)
    _main(trainer, warm, monkeypatch)
    saved = torch.load(Path(warm.output_dir) / "last.pt", map_location="cpu")
    assert saved["epoch"] == 1
    assert saved["early_stopping_state"] == {"epochs_without_improvement": 0, "stopped": False}


def test_intra_epoch_checkpoints_retain_previous_completed_epoch_patience(
    trainer, world, tokenizer, monkeypatch,
):
    cfg, _, _, _, _ = world
    cfg = replace(cfg, epochs=5, checkpoint_every_steps=1,
                  early_stopping_patience=3, early_stopping_min_delta=1e6)
    _parent(trainer, cfg, tokenizer)
    observed = []
    original = trainer.save_checkpoint

    def record(*args, **kwargs):
        original(*args, **kwargs)
        if Path(kwargs["path"]).name == "last.pt":
            state = torch.load(kwargs["path"], map_location="cpu")
            observed.append((state["epoch"], state["early_stopping_state"], state["val_loss"]))

    monkeypatch.setattr(trainer, "save_checkpoint", record)
    _main(trainer, cfg, monkeypatch)
    # With two train batches per epoch, epoch=2 appears first as the end of
    # completed epoch 2, then twice as epoch 3's in-progress checkpoints.
    epoch_two = [state for epoch, state, _ in observed if epoch == 2]
    assert len(epoch_two) >= 2
    assert all(state == {"epochs_without_improvement": 1, "stopped": False} for state in epoch_two)
    assert observed[-1][1] == {"epochs_without_improvement": 3, "stopped": True}


def test_unmeasurable_validation_refuses_before_training_and_preserves_checkpoints(
    trainer, world, tokenizer, monkeypatch,
):
    cfg, _, _, _, _ = world
    _parent(trainer, cfg, tokenizer)
    output = Path(cfg.output_dir)
    output.mkdir()
    for name in ("last.pt", "best.pt"):
        (output / name).write_bytes(b"existing untouched artifact")
    original_evaluate = trainer.evaluate

    def no_strength(**kwargs):
        result = original_evaluate(**kwargs)
        result.update(strength_eligible_rows=0.0, strength_loss=float("nan"), loss=float("nan"))
        return result

    monkeypatch.setattr(trainer, "evaluate", no_strength)
    monkeypatch.setattr(trainer, "train_one_epoch", lambda *a, **k: pytest.fail("unmeasured objective trained"))
    with pytest.raises(ValueError, match="strength"):
        _main(trainer, cfg, monkeypatch)
    assert all((output / name).read_bytes() == b"existing untouched artifact" for name in ("last.pt", "best.pt"))
    assert not (output / "metrics.jsonl").exists()


def test_early_stopping_retains_absolute_best_delta_and_nonfinite_semantics(trainer):
    count, best = 0, float("inf")
    observed = []
    for value in (1.0, 0.96, 0.92, float("nan"), 0.7):
        count, stopped = trainer.early_stopping_decision(
            value, best, count, patience=5, min_delta=0.05)
        observed.append((count, stopped))
        if math.isfinite(value):
            best = min(best, value)
    # Two sub-delta gains do not accumulate against an older patience reference.
    assert observed == [(0, False), (1, False), (2, False), (3, False), (0, False)]


def test_main_saves_patience_reset_and_nonfinite_decisions_in_both_checkpoint_kinds(
    trainer, world, tokenizer, monkeypatch,
):
    cfg, _, _, _, _ = world
    cfg = replace(cfg, epochs=4, early_stopping_patience=3, early_stopping_min_delta=0.2)
    _parent(trainer, cfg, tokenizer)
    evaluate, save = trainer.evaluate, trainer.save_checkpoint
    values = iter([99.0, 1.0, 0.9, float("nan"), 0.6])
    observed = []

    def score(**kwargs):
        metrics = evaluate(**kwargs)
        if kwargs["val_dataset"].split == "val":
            metrics["loss"] = next(values)
        return metrics

    def record(*args, **kwargs):
        save(*args, **kwargs)
        payload = torch.load(kwargs["path"], map_location="cpu")
        observed.append((Path(kwargs["path"]).name, payload["epoch"], payload["early_stopping_state"]))

    monkeypatch.setattr(trainer, "evaluate", score)
    monkeypatch.setattr(trainer, "save_checkpoint", record)
    _main(trainer, cfg, monkeypatch)
    assert [state["epochs_without_improvement"] for name, _, state in observed if name == "last.pt"] == [0, 1, 2, 0]
    assert [(epoch, state["epochs_without_improvement"]) for name, epoch, state in observed if name == "best.pt"] == [(1, 0), (2, 1), (4, 0)]
    assert all(not state["stopped"] for _, _, state in observed)
