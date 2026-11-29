"""Capture and restore RNG state for the device participating in a run."""
from __future__ import annotations

import pytest
import torch

from smallAntibodyGen.experiments import her2_nf_trajectory as nf


@pytest.fixture(autouse=True)
def restore_cpu_randomness():
    import random
    import numpy as np
    cpu, python, legacy = torch.get_rng_state(), random.getstate(), np.random.get_state()
    yield
    torch.set_rng_state(cpu)
    random.setstate(python)
    np.random.set_state(legacy)


def mock_cuda(monkeypatch, *, initialized, states=(), devices=0):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "is_available",
                        lambda: calls.append("available") or True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all",
                        lambda: calls.append("rng") or list(states))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: calls.append("count") or devices)
    return calls


def test_nf_capture_skips_cuda_when_uninitialized(monkeypatch):
    calls = mock_cuda(monkeypatch, initialized=False)
    record = nf.capture_rng_state()
    assert record["torch_cuda"] == [] and record["cuda_devices"] == 0 and calls == []
    assert isinstance(record["torch_cpu"], torch.Tensor)


def test_nf_cpu_run_never_reads_an_already_initialized_gpu_or_seeds_it(monkeypatch):
    from smallAntibodyGen.experiments.her2_runtime import seed_torch_rng
    calls = mock_cuda(monkeypatch, initialized=True, devices=2)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *args: pytest.fail("read GPU state"))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: pytest.fail("seeded GPUs"))
    seed_torch_rng(17, "cpu")
    state = nf.capture_rng_state("cpu")
    expected = torch.rand(3)
    nf.restore_rng_state(state, "cpu")
    assert torch.equal(torch.rand(3), expected) and calls == []


def test_nf_capture_and_restore_follow_the_active_cuda_lane_only(monkeypatch):
    states = [torch.zeros(4, dtype=torch.uint8), torch.ones(4, dtype=torch.uint8)]
    calls = mock_cuda(monkeypatch, initialized=True, states=states, devices=2)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: calls.append(str(device)) or states[1])
    restored = []
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda value, device: restored.append((value, str(device))))
    record = nf.capture_rng_state("cuda:1")
    assert record["torch_cuda"] == [states[1]] and record["cuda_devices"] == 1
    nf.restore_rng_state(record, "cuda:0")
    assert calls == ["cuda:1"] and len(restored) == 1
    assert restored[0][1] == "cuda:0" and torch.equal(restored[0][0], states[1])


def test_nf_legacy_gpu_checkpoint_refuses_cpu_and_an_incompatible_topology_before_mutating_rng(monkeypatch):
    states = [torch.zeros(4, dtype=torch.uint8), torch.ones(4, dtype=torch.uint8)]
    record = nf.capture_rng_state("cpu")
    record.pop("active_device_type")
    record.update(torch_cuda=states, cuda_devices=2)
    torch.rand(1)
    before = torch.get_rng_state().clone()
    calls = mock_cuda(monkeypatch, initialized=True, states=states, devices=1)
    with pytest.raises(ValueError, match="Cannot resume cuda RNG state on cpu"):
        nf.restore_rng_state(record, "cpu")
    assert calls == [] and torch.equal(torch.get_rng_state(), before)
    with pytest.raises(ValueError, match="same CUDA device count"):
        nf.restore_rng_state(record, "cuda:0")
    assert calls == ["count"] and torch.equal(torch.get_rng_state(), before)
