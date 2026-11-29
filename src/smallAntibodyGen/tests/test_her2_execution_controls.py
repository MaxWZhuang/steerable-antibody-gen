"""Normal-entry execution controls using synthetic measurements/files without a training run."""
import json
from dataclasses import replace

import pytest
import torch

from smallAntibodyGen.experiments import her2_nf_campaign as campaign
from smallAntibodyGen.experiments import her2_nf_services as services
from smallAntibodyGen.experiments import her2_nf_spec as spec
from test_her2_nf_campaign import flight
from test_her2_nf_spec import context
from test_her2_watchdog import watchdog


def test_next_flight_watchdog_uses_native_evidence_and_writes_outside_the_run(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "campaign_status.json").write_text('{"status":"failed"}')
    calls = ["--next-flight", str(root), "--once", "--quiet", "--dry-run"]
    assert watchdog.main(calls) == 0
    entries = (tmp_path / "run.watchdog" / "watchdog.jsonl").read_text().splitlines()
    assert any(json.loads(line)["key"] == "flight_failed" for line in entries)
    assert sorted(p.name for p in root.iterdir()) == ["campaign_status.json"]


def test_final_document_alone_cannot_trigger_verified_watchdog_completion():
    snapshot = {"state": "finished", "production": {"jobs": []},
                "terminal": {"campaign_status": "completed"}, "complete": False}
    flags = watchdog.conditions(snapshot, seen_running=True)
    assert "flight_finished_unverified" in flags and "flight_completed" not in flags
    snapshot["complete"] = True
    assert "flight_completed" in watchdog.conditions(snapshot, seen_running=True)


def test_optional_forecast_exposes_unmeasured_simpo_and_prefers_a_direct_timing(flight):
    queue = campaign.build_queue(flight.config, include_simpo=True, require_frozen=False)
    row = next(r for r in queue if r.task == "simpo")
    for measured, expected, proxies in ((False, 7., {"simpo_fkl": 7.}), (True, 3., {})):
        costs = {"ipo_fkl": 7.}
        if measured:
            costs["simpo_fkl"] = 3.
        profile = campaign.Profile()
        for category in campaign.COST_CATEGORIES:
            detail = {"seconds_per_update_by_family": costs} if category == "optimizer_update" else {}
            profile.record(category, seconds=1, units=1, detail=detail)
        forecast = campaign.runtime_forecast(profile, queue=[row], banks_plan=campaign.banks_plan(flight.config))
        assert forecast["seconds"]["optimizer_update"] == expected * max(row.endpoints)
        assert forecast["unmeasured_family_proxy_seconds_per_update"] == proxies


def test_resumed_profile_refuses_failed_geometry_before_service_call(flight):
    stages = flight.run_root / "stages"
    stages.mkdir(exist_ok=True)
    (stages / "geometry.json").write_text('{"status":"blocked_feasibility"}')
    with pytest.raises(campaign.FeasibilityGate, match="geometry"):
        campaign.stage_profile(flight, object())


@pytest.mark.parametrize("external", [False, True])
def test_alternate_configuration_is_frozen_and_verified_on_reopen(context, tmp_path_factory, external):
    variant = (tmp_path_factory.mktemp("external-config") / "flight.json" if external else
               context.config_path.with_name("variant.json"))
    variant.write_bytes(context.config_path.read_bytes())
    selected = replace(context, config_path=variant)
    record = spec.source_snapshot(selected)
    logical = spec.EXTERNAL_CONFIG if external else variant.relative_to(context.repository_root).as_posix()
    assert record["files"][logical]["sha256"] == spec.paths.sha256_file(variant)
    assert spec.source_snapshot(selected)["reused"] is True
    spec.verify_source_snapshot(selected, check_runtime_closure=False)
    variant.write_bytes(variant.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="configuration"):
        spec.source_snapshot(selected)


@pytest.mark.parametrize("nested", [False, True])
def test_comparator_publication_keeps_prior_weights_after_corrupt_staging(tmp_path, monkeypatch, nested):
    destination = tmp_path / ("cnn.pt" if nested else "additive.pt")
    state = {"weight": torch.tensor([[7., 9.]]), "bias": torch.tensor([2.])}
    services._publish_comparator(destination, state, {"seed": 1}, nested=nested)
    original = destination.read_bytes()
    native_save = torch.save

    def corrupt(payload, path):
        payload = dict(payload)
        if nested:
            payload["state"] = {**payload["state"], "bias": torch.zeros(1)}
        else:
            payload["bias"] = torch.zeros(1)
        native_save(payload, path)

    monkeypatch.setattr(torch, "save", corrupt)
    with pytest.raises(ValueError, match="state changed"):
        services._publish_comparator(destination, state, {"seed": 2}, nested=nested)
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]
