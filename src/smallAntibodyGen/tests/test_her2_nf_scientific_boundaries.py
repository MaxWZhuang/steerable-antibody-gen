"""Small counterexamples to failures which change an evaluation's scientific interpretation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from smallAntibodyGen.experiments import her2_data as data
from smallAntibodyGen.experiments import her2_nf_banks as banks
from smallAntibodyGen.experiments import her2_nf_campaign as campaign
from smallAntibodyGen.experiments import her2_nf_metrics as metrics
from smallAntibodyGen.experiments import her2_nf_services as services
from smallAntibodyGen.experiments import her2_nf_trajectory as trajectory
from smallAntibodyGen.experiments import her2_objectives as objectives
from smallAntibodyGen.experiments import her2_runtime as runtime_lib
from smallAntibodyGen.experiments import her2_support_paths as paths


@pytest.mark.parametrize("provisional", [True, None, 0, "false"])
def test_provisional_or_malformed_freeze_refuses_even_a_cached_bank_or_missing_path(tmp_path, provisional):
    runtime = services.FlightServices.__new__(services.FlightServices)
    runtime.context = SimpleNamespace(run_root=tmp_path, path=tmp_path.joinpath)
    freeze = {"named_checkpoints": [{"name": "p"}], "provisional": provisional}
    runtime._cache = {f"final:p:{paths.sha256_text(paths.canonical_json(freeze))}": object()}
    paths.write_json(tmp_path / "finalist_freeze.json", freeze)
    for operation in (runtime.evaluate_challenge, runtime.run_audits, runtime.run_coupling,
                      runtime.report_evidence, runtime.fit_comparators,
                      lambda: runtime._final_bank(None, "p", freeze=freeze),
                      lambda: banks.load_bank(tmp_path / "absent.npz", role="final_preservation",
                                              parent_id="p", parent_state_sha256="x", freeze_record=freeze),
                      lambda: banks.draw_bank(None, role="q_generation_finalist", parent_id="p",
                                              parent_state_sha256="x", seed_lineage_record={},
                                              freeze_record=freeze)):
        with pytest.raises(ValueError, match="non-provisional"):
            operation()
    assert {file.name for file in tmp_path.iterdir()} == {"finalist_freeze.json"}


def test_final_freeze_cannot_read_a_new_production_outcome(tmp_path):
    runtime = services.FlightServices.__new__(services.FlightServices)
    runtime.context = SimpleNamespace(run_root=tmp_path, path=tmp_path.joinpath)
    campaign.write_stage_record(tmp_path, "production", {"status": "completed", "completed": 2})
    freeze = {"named_checkpoints": [{"name": "p"}], "provisional": False,
              "production_outcome_sha256": campaign.production_outcome_digest(tmp_path)}
    paths.write_json(tmp_path / "finalist_freeze.json", freeze)
    assert runtime._finalist_freeze() == freeze
    campaign.write_stage_record(tmp_path, "production", {"status": "completed", "completed": 3})
    with pytest.raises(ValueError, match="current, completed production"):
        runtime.evaluate_challenge()


def test_empty_gradient_and_disjoint_parameter_support_do_not_disappear_or_advance_rng():
    model = torch.nn.Linear(1, 1)
    rng_before = torch.get_rng_state().clone()

    def task():
        torch.rand(3)
        return model.weight.sum() * 3

    result = trajectory.gradient_term_diagnostics(model, task, lambda: model.bias.sum() * 4)
    assert result["task_gradient_norm"] == 3 and result["preservation_gradient_norm"] == 4
    assert result["cosine"] == 0 and result["ratio"] == pytest.approx(4 / 3)
    assert torch.equal(torch.get_rng_state(), rng_before)
    result = trajectory.gradient_term_diagnostics(model, lambda: torch.tensor(0.), lambda: model.bias.sum() * 4)
    assert result["task_gradient_norm"] == 0 and result["cosine"] is None


@pytest.mark.parametrize("bad", [float("-inf"), float("nan")])
def test_invalid_policy_score_cannot_become_zero_preference_loss(bad):
    with pytest.raises(ValueError, match="Nonfinite policy"):
        objectives.preference_terms(torch.tensor([0.]), torch.tensor([bad]),
                                    torch.tensor([0.]), torch.tensor([0.]))


def test_student_interval_supports_ten_seeds_and_nondefault_confidence():
    interval = metrics.paired_t(range(10), confidence=.90)
    assert interval["degrees_of_freedom"] == 9 and interval["mean"] == 4.5
    assert interval["t_critical"] == pytest.approx(1.8331129327)
    assert interval["lower"] == pytest.approx(4.5 - 1.8331129327 * np.sqrt(11 / 12))


def test_gpu_budget_events_record_on_the_requested_device_stream_and_preserve_body_errors(monkeypatch):
    streams = []
    selected = []
    class Event:
        def record(self, stream):
            streams.append(stream)
        def synchronize(self):
            raise RuntimeError("event failed")
    def current(device):
        selected.append(device)
        return "stream-3"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", current)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: Event())
    budget = runtime_lib.GpuBudgetClock(device="cuda:3")
    with pytest.raises(ValueError, match="original"):
        with budget.segment():
            raise ValueError("original forward error")
    assert streams == ["stream-3", "stream-3"] and selected == ["cuda:3"]
    with pytest.raises(RuntimeError, match="event failed"):
        with budget.segment():
            pass


def test_missing_observations_do_not_win_a_minimum_violation_fallback():
    block = {"tenfold_rate": .20, "macro_average_precision": .70, "yield_10k": 0, "yield_1m": 0}
    families = {"ipo_tail": {1: block, 2: block}, "dpo_tail": {1: dict(block, tenfold_rate=None)}}
    result = services._choose_tail_family(families, criteria={"tenfold": .10}, declared_seeds=[1, 2])
    assert result["family"] == "ipo_tail"
    assert result["summary"]["dpo_tail"]["missing_seeds"] == [2]
    assert result["summary"]["dpo_tail"]["invalid_seeds"] == [1]


@pytest.mark.parametrize("bad", [-1, 20, 32, 1.5])
def test_packed_core_does_not_truncate_or_spill_invalid_site_into_its_neighbor(bad):
    values = np.zeros((1, 10), dtype=np.float64 if bad == 1.5 else np.int64)
    values[0, 0] = bad
    with pytest.raises(ValueError, match="canonical"):
        data.pack_codes(values)
