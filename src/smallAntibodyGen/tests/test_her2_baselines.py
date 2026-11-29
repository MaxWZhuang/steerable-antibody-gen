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
