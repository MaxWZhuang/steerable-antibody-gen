"""Numerical and population contracts for the original HER2 comparators.

The fits are deliberately tiny CPU problems with known answers. They do not
establish calibration, generalization, or biological usefulness on HER2.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from smallAntibodyGen.experiments import her2_baselines as baselines


@pytest.fixture(autouse=True)
def isolated_cpu_rng(cpu_only_cuda):
    with torch.random.fork_rng(devices=[]):
        yield


def test_identical_inputs_recover_unequal_class_priors():
    """With no varying features, multinomial MLE is the empirical class fraction."""
    classes = ["low"] * 2 + ["mid"] * 3 + ["high"] * 5
    labels = baselines.class_targets(classes)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 1, 2, 2, 2, 2, 2])
    index = np.zeros((10, 10), dtype=np.int64)
    fitted, _ = baselines.fit_additive_linear(index, labels)

    expected = np.tile([0.2, 0.3, 0.5], (10, 1))
    np.testing.assert_allclose(fitted.probabilities(index), expected, atol=2e-6, rtol=0)
    np.testing.assert_allclose(fitted.positive_scores(index), 0.5, atol=2e-6, rtol=0)
    assert baselines.positive_prior(classes) == 0.5
    np.testing.assert_array_equal(baselines.prior_scores(4, 0.5), [0.5] * 4)


def test_additive_fit_recovers_distinct_position_specific_class_frequencies():
    """Two site states have different known conditional frequencies, not one prior.

    With ridge disabled and all classes present in each group, the unpenalized
    maximum likelihood probabilities are exactly the within-group counts. A
    residue-count encoding cannot distinguish these two permuted cores.
    """
    first = np.array([0, 1] + [0] * 8)
    second = np.array([1, 0] + [0] * 8)
    index = np.vstack([np.tile(first, (6, 1)), np.tile(second, (8, 1))])
    labels = np.array([0] * 4 + [1, 2] + [0] + [1] * 2 + [2] * 5)
    fitted, _ = baselines.fit_additive_linear(index, labels, ridge=0.0)

    expected = np.array([[4 / 6, 1 / 6, 1 / 6], [1 / 8, 2 / 8, 5 / 8]])
    actual = fitted.probabilities(np.stack([first, second]))
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(fitted.positive_scores(np.stack([first, second])),
                               [1 / 6, 5 / 8], atol=2e-6, rtol=0)


def test_cnn_validation_selects_saved_state_without_training_on_validation_labels(
        monkeypatch, tmp_path):
    """Opposite validation labels may select another epoch, never alter its updates.

    The actual CNN, Adam steps and CE computation run. Only model width is reduced;
    observing the validation boundary records the real post-update parameters.
    Identical inputs labelled high in training and low in validation force the
    best validation state to precede the final state.
    """
    real_cnn = baselines.MasonCNN
    monkeypatch.setattr(baselines, "MasonCNN", lambda: real_cnn(
        channels=4, kernel=3, dense=8, dropout=0.0))
    real_evaluate = baselines.cross_entropy_of
    snapshots = []

    def observe_validation(model, index, targets, **kwargs):
        snapshots.append({key: value.detach().clone()
                          for key, value in model.state_dict().items()})
        return real_evaluate(model, index, targets, **kwargs)

    monkeypatch.setattr(baselines, "cross_entropy_of", observe_validation)
    index = np.zeros((6, 10), dtype=np.int64)
    train_labels = np.full(6, 2, dtype=np.int64)
    settings = {"learning_rate": 0.05, "epochs": 4, "batch_size": 4}
    low_model, low_record = baselines.train_cnn(
        index, train_labels, index[:3], np.zeros(3, dtype=np.int64), settings,
        seed=21, device="cpu", directory=tmp_path / "low")
    low_states = snapshots[:]
    snapshots.clear()
    high_model, high_record = baselines.train_cnn(
        index, train_labels, index[:3], np.full(3, 2, dtype=np.int64), settings,
        seed=21, device="cpu", directory=tmp_path / "high")

    assert len(low_states) == len(snapshots) == 4
    for low_state, high_state in zip(low_states, snapshots):
        for key in low_state:
            torch.testing.assert_close(low_state[key], high_state[key], rtol=0, atol=0)
    assert low_record["selected_epoch"] == 1
    assert high_record["selected_epoch"] == 4
    assert any(not torch.equal(low_states[0][key], low_states[-1][key])
               for key in low_states[0])
    for model, states, record in [(low_model, low_states, low_record),
                                   (high_model, snapshots, high_record)]:
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, states[record["selected_epoch"] - 1][key],
                                       rtol=0, atol=0)
    # CE is independently anchored in returned normalized probabilities, not the
    # production cross_entropy_of helper or the reported selection value alone.
    probabilities = baselines.cnn_probabilities(low_model, index[:3], batch_size=2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0,
                               atol=3 * np.finfo(np.float32).eps, rtol=0)
    assert low_record["selected_val_cross_entropy"] == pytest.approx(
        -np.log(probabilities[:, 0]).mean(), abs=2e-6)
    high_probability = baselines.cnn_probabilities(high_model, index[:1])[0, 2]
    assert high_probability > probabilities[0, 2] > 1 / 3


# ---------------------------------------------------------------------------
# FIX-12: the fixed-ridge comparator is described accurately; a calibration-selected ridge is a new protocol.
# ---------------------------------------------------------------------------

import inspect as _inspect
import json
from pathlib import Path as _Path

import numpy as _np

_REPO = _Path(__file__).resolve().parents[3]

from smallAntibodyGen.experiments import her2_baselines as _baselines

_HISTORICAL_RECORD_KEYS = {"parameters", "ridge", "max_iterations", "objective_evaluations", "train_cross_entropy",
                           "first_objective", "final_objective"}


def _synthetic(rows, *, seed, signal=1.5):
    """Cores whose position-0 residue drives the class (0 low, 1 mid, 2 high), with label noise."""
    rng = _np.random.default_rng(seed)
    index = rng.integers(0, 20, size=(rows, 10)).astype(_np.int8)
    drive = index[:, 0] / 19.0 + 0.0 * index[:, 1]
    targets = _np.digitize(drive + rng.normal(0, 1 / signal, rows) * 0.3, [0.34, 0.67])
    return index, targets.astype(_np.int64)


def test_the_classic_fixed_ridge_fit_keeps_its_exact_record_and_says_it_selected_nothing():
    index, targets = _synthetic(120, seed=1)
    model, record = _baselines.fit_additive_linear(index, targets, ridge=1e-4)
    assert set(record) == _HISTORICAL_RECORD_KEYS and record["ridge"] == 1e-4        # the existing identity, unchanged
    again, again_record = _baselines.fit_additive_linear(index, targets, ridge=1e-4)
    assert _np.array_equal(model.weight.numpy(), again.weight.numpy()) and record == again_record   # deterministic
    protocol = _baselines.additive_fixed_protocol(record["ridge"])
    assert protocol["protocol"] == "additive-linear/fixed-ridge/1" == _baselines.ADDITIVE_FIXED_PROTOCOL
    assert protocol["ridge"] == 1e-4 and protocol["ridge_selected"] is False
    assert "never was" in protocol["note"] and protocol["ridge_selection"].startswith("none")
    config = json.loads((_REPO / "configs/experiments/her2_next_flight.json").read_text(encoding="utf-8"))
    assert config["comparators"]["additive_ridge"] == 1e-4                           # the historical comparator's coefficient


def test_a_calibration_selected_ridge_is_a_separate_protocol_that_freezes_what_decides_it():
    fit_index, fit_targets = _synthetic(60, seed=2)
    cal_index, cal_targets = _synthetic(200, seed=3)
    grid = (1e-4, 1e-2, 1.0, 100.0)
    model, record = _baselines.fit_additive_calibrated(
        fit_index, fit_targets, calibration_index=cal_index, calibration_targets=cal_targets, grid=grid,
        scoring_budget=len(grid))
    scores = [item["calibration_average_precision"] for item in record["candidates"]]
    assert record["protocol"] == "additive-linear/calibration-selected-ridge/1" != _baselines.ADDITIVE_FIXED_PROTOCOL
    assert len(set(scores)) > 1, "the synthetic calibration set must make the candidates differ"
    # The selected coefficient is the best candidate on the calibration rows, and every candidate is persisted.
    best = max(scores)
    assert record["selected_ridge"] == max(item["ridge"] for item in record["candidates"]
                                           if item["calibration_average_precision"] == best)
    assert [item["ridge"] for item in record["candidates"]] == list(grid) and record["grid"] == list(grid)
    assert record["selection_metric"].startswith("average_precision of the high class")
    assert record["scorings_performed"] == 4 <= record["scoring_budget"]
    assert record["fit_rows"] == 60 and record["calibration_rows"] == 200
    assert record["fit_rows_sha256"] != record["calibration_rows_sha256"] and len(record["fit_rows_sha256"]) == 64
    assert record["evaluation_outcomes_opened"] == 0 and record["ridge_selected"] is True
    json.dumps(record, allow_nan=False)                                               # persistable as it stands
    # The model returned IS the classic fit at the selected coefficient.
    classic, _ = _baselines.fit_additive_linear(fit_index, fit_targets, ridge=record["selected_ridge"])
    assert _np.array_equal(model.weight.numpy(), classic.weight.numpy())
    # A one-point grid at the historical coefficient reproduces the classic result, under the NEW protocol identity.
    single, single_record = _baselines.fit_additive_calibrated(
        fit_index, fit_targets, calibration_index=cal_index, calibration_targets=cal_targets, grid=(1e-4,), scoring_budget=1)
    legacy, _ = _baselines.fit_additive_linear(fit_index, fit_targets, ridge=1e-4)
    assert _np.array_equal(single.weight.numpy(), legacy.weight.numpy()) and single_record["protocol"] != "additive-linear/fixed-ridge/1"


def test_the_tie_rule_budget_overlap_and_grid_are_enforced_and_no_evaluation_data_can_be_passed():
    fit_index, fit_targets = _synthetic(50, seed=4)
    cal_index, _ = _synthetic(40, seed=5)
    no_high = _np.zeros(40, dtype=_np.int64)              # no positives: every candidate scores exactly the same
    grid = (1e-3, 1e-1, 10.0)
    _, tied = _baselines.fit_additive_calibrated(fit_index, fit_targets, calibration_index=cal_index,
                                                 calibration_targets=no_high, grid=grid, scoring_budget=3)
    assert len({item["calibration_average_precision"] for item in tied["candidates"]}) == 1
    assert tied["selected_ridge"] == 10.0 and "larger ridge" in tied["tie_rule"]       # exact tie -> more regularized
    kwargs = dict(calibration_index=cal_index, calibration_targets=no_high)
    for bad in [(), (0.1, 0.1), (0.1, 0.01), (-1.0, 1.0), (0.0, 1.0), (float("nan"), 1.0)]:
        with pytest.raises(ValueError, match="grid"):
            _baselines.fit_additive_calibrated(fit_index, fit_targets, grid=bad, scoring_budget=5, **kwargs)
    for budget in (2, True, 3.0, None):
        with pytest.raises(ValueError, match="scoring budget"):
            _baselines.fit_additive_calibrated(fit_index, fit_targets, grid=grid, scoring_budget=budget, **kwargs)
    with pytest.raises(ValueError, match="also fit rows"):
        _baselines.fit_additive_calibrated(fit_index, fit_targets, calibration_index=fit_index[:10],
                                           calibration_targets=fit_targets[:10], grid=grid, scoring_budget=3)
    with pytest.raises(ValueError, match="One calibration target"):
        _baselines.fit_additive_calibrated(fit_index, fit_targets, calibration_index=cal_index,
                                           calibration_targets=no_high[:5], grid=grid, scoring_budget=3)
    # The selection can only read what it is handed: there is no parameter through which an evaluation
    # outcome could arrive, and nothing here reads one.
    parameters = set(_inspect.signature(_baselines.fit_additive_calibrated).parameters)
    assert parameters == {"index", "targets", "calibration_index", "calibration_targets", "grid", "scoring_budget",
                          "max_iterations"}
    assert not [name for name in parameters if "evaluation" in name or "reserved" in name or "test" in name]
