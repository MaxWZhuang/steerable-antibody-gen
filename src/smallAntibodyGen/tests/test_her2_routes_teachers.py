"""Small independent oracles for teacher fitting, controls and distillation.

These establish learning/update mechanics on synthetic data, not evidence that a
teacher predicts binding or that student agreement is biological validation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_teachers as teachers


@pytest.fixture(autouse=True)
def isolated_cpu_rng(monkeypatch):
    # The CPU comparator must leave even an available GPU's generator untouched.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a: pytest.fail("CPU teacher opened a CUDA generator"))
    with torch.random.fork_rng(devices=[]):
        yield


def test_fitted_teacher_learns_a_planted_background_dependent_ordering():
    """XOR reverses a substitution's effect by background; no additive fit can do so."""
    windows = ["AA", "AC", "CA", "CC"]
    rng_before = torch.random.get_rng_state().clone()
    fit = teachers.fit_functional_teacher(
        windows * 6, [0.0, 1.0, 1.0, 0.0] * 6, seed=17, updates=120,
        learning_rate=0.03, holdout_fraction=0.25, rank=4)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    scores = np.asarray(fit.score(windows))
    np.testing.assert_allclose(scores, [0.0, 1.0, 1.0, 0.0], atol=0.08, rtol=0)
    assert scores[1] > scores[0] and scores[3] < scores[2]
    np.testing.assert_array_equal(fit.score(windows), scores)
    with pytest.raises(ValueError, match="2-residue"):
        fit.score(["AAA"])


def test_holdout_labels_cannot_change_updates_and_best_teacher_state_is_restored(monkeypatch):
    """Observe actual fit membership and change only excluded outcomes.

    A bad holdout should change selection, not optimization. Its target opposes
    the training target, making the earliest checkpoint better than the final
    one and distinguishing a cloned best state from a live state reference.
    """
    windows = [residue + "A" for residue in "ACDEFGHI"]
    real_forward = teachers.FunctionalTeacher.forward
    train_designs, validation_states = [], []

    def observe_forward(model, design):
        if torch.is_grad_enabled():
            train_designs.append(design.detach().clone())
        else:
            validation_states.append({key: value.detach().clone()
                                      for key, value in model.state_dict().items()})
        return real_forward(model, design)

    monkeypatch.setattr(teachers.FunctionalTeacher, "forward", observe_forward)
    kwargs = dict(seed=31, updates=5, learning_rate=0.01, holdout_fraction=0.25, rank=2)
    first = teachers.fit_functional_teacher(windows, [10.0] * 8, **kwargs)
    first_states = validation_states[:]
    # Decode the observed training design independently. Distinct first residues
    # identify rows; no copy of the production random split is used as an oracle.
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    observed = {alphabet[int(row[:20].argmax())] + "A" for row in train_designs[0]}
    assert len(observed) == 6 and observed < set(windows)
    for design in train_designs:
        assert {alphabet[int(row[:20].argmax())] + "A" for row in design} == observed
    changed = [10.0 if window in observed else -10.0 for window in windows]
    train_designs.clear()
    validation_states.clear()
    second = teachers.fit_functional_teacher(windows, changed, **kwargs)

    assert [row["loss"] for row in first.history] == [row["loss"] for row in second.history]
    for a, b in zip(first_states, validation_states):
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert second.holdout["best_step"] == 1
    assert second.history[-1]["holdout_mse"] > second.history[0]["holdout_mse"]
    assert any(not torch.equal(validation_states[0][key], validation_states[-1][key])
               for key in validation_states[0])
    for key, value in second.model.state_dict().items():
        torch.testing.assert_close(value, validation_states[0][key], rtol=0, atol=0)
    excluded = [window for window in windows if window not in observed]
    actual_mse = np.mean((np.asarray(second.score(excluded)) + 10.0) ** 2)
    assert actual_mse == pytest.approx(second.holdout["best_mse"], rel=2e-6)


def test_position_control_averages_residue_effects_but_keeps_mutation_positions():
    """Nineteen substitutions average to +2 at site 0 and +5 at site 1.

    The teacher includes a large joint interaction and unequal C/other effects;
    neither actual residue effects nor interactions belong in this control.
    """
    class PlantedTeacher:
        def score(self, windows):
            result = []
            for a, b in windows:
                first = 0 if a == "A" else (20 if a == "C" else 1)
                second = 0 if b == "A" else (41 if b == "C" else 3)
                result.append(7 + first + second + (100 if a != "A" and b != "A" else 0))
            return result

    actual = teachers.position_only_scores(
        ["AA", "CA", "DA", "AC", "AD", "CD", "DC"],
        wild_type="AA", teacher=PlantedTeacher())
    assert actual == pytest.approx([7, 9, 9, 12, 12, 14, 14])


@pytest.mark.parametrize("real,shuffled,position,expected", [
    (0.75, 0.25, 0.5, True),  # Exactly the declared 0.25 margin.
    (0.75, 0.25, 0.625, False),
    (0.75, 0.625, 0.25, False),  # Either strong control must block qualification.
    (0.625, 0.25, 0.5, False),
    (None, 0.25, 0.5, False),
    (0.75, None, 0.5, False),
    (0.75, 0.25, None, False),
    (float("nan"), 0.25, 0.5, False),
    (0.75, float("nan"), 0.5, False),
    (0.75, 0.25, float("nan"), False),
    (float("inf"), 0.25, 0.5, False),
    (0.75, float("-inf"), 0.5, False),
])
def test_qualification_requires_both_defined_finite_controls_and_the_full_margin(
        real, shuffled, position, expected):
    """Isolate the decision from the separately tested correlation implementation."""
    record = teachers.qualify(
        name="planted", real=[real],
        shuffled=None if shuffled is None else [shuffled],
        position_only=None if position is None else [position], outcomes=[0],
        margin=0.25, spearman=lambda scores, outcomes: scores[0])
    assert record["qualified"] is expected


def test_distillation_applies_the_analytic_gradient_toward_teacher_preference():
    """Student (3/4,1/4), teacher (1/4,3/4): weighted gradient is (0.2,-0.2).

    The norm is below clipping, so one SGD step of 0.2 moves logits by (-.04,+.04).
    This exercises real autograd and optimizer updates, not movement flags alone.
    """
    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([math.log(3.0), 0.0]))

    class Services:
        def window_scores(self, route, model, windows, *, condition):
            indices = torch.tensor([{"A": 0, "C": 1}[window] for window in windows])
            return torch.log_softmax(model.logits, dim=0)[indices]

    class Teacher:
        def score(self, windows):
            return [{"A": 0.0, "C": 2 * math.log(3.0)}[window] for window in windows]

    class DrawBoth:
        def integers(self, low, high, size):
            assert (low, high, size) == (0, 2, 2)
            return np.array([1, 0])  # Bank order differs from model/candidate order.

    model = Student()
    before = model.logits.detach().clone()
    result = teachers.distil(
        Services(), "toy", model=model, heads=None, teacher=Teacher(), bank=["C", "A"],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.2), updates=1, batch_size=2,
        temperature=2.0, rng=DrawBoth(), condition="fixed", weight=0.4)

    torch.testing.assert_close(model.logits.grad, torch.tensor([0.2, -0.2]), atol=1e-7, rtol=0)
    torch.testing.assert_close(model.logits.detach() - before, torch.tensor([-0.04, 0.04]),
                               atol=1e-7, rtol=0)
    assert result["history"][0]["gradient_norm"] == pytest.approx(math.sqrt(0.08), abs=1e-7)
    assert torch.softmax(model.logits.detach(), dim=0)[1] > 0.25
    assert result["distilled"] is True
