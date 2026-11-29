"""Complete saved evidence is required before a numerical parity comparison."""
import copy

import numpy as np
import pytest

from her2_nf_parity_support import make_parity_runtime, write_journal
from smallAntibodyGen.experiments import her2_nf_services as services
from smallAntibodyGen.experiments import her2_support_paths as paths


@pytest.fixture
def parity(tmp_path):
    return make_parity_runtime(tmp_path)


def test_complete_two_arm_parity_accepts_a_valid_longer_journal_prefix(parity):
    for item in parity.files:
        write_journal(item.journal, [{"record_kind": "metadata"}] + parity.records +
                      [{"record_kind": "update", "update": 4, "task_loss": 4.}])
    result = parity.runtime.verify_update_kernel_parity()
    assert result["passed"] and len(parity.calls) == 2
    for block in result["arms"].values():
        assert block["updates"] == len(block["rows"]) == 3
        assert [row["update"] for row in block["rows"]] == [1, 2, 3]
        assert block["monitor_vector"]["rows"] == 4
        assert block["monitor_vector"]["passed"]


@pytest.mark.parametrize("ids", [[], [1], [1, 2], [1, 1, 3], [1, 3, 4], [2, 3, 4],
                                  [2, 1, 3], [True, 2, 3], [1.0, 2, 3], [None, 2, 3]])
def test_short_or_invalid_update_journal_is_rejected_before_continuation(parity, ids):
    write_journal(parity.files[0].journal,
                  [{"record_kind": "update", "update": i, "task_loss": 1.} for i in ids])
    with pytest.raises(ValueError, match="parity journal"):
        parity.runtime.verify_update_kernel_parity()
    assert parity.calls == []


@pytest.mark.parametrize("bad", [None, True, "1", [1], float("nan"), float("inf")])
def test_invalid_journal_loss_is_rejected_before_continuation(parity, bad):
    records = copy.deepcopy(parity.records)
    records[0]["task_loss"] = bad
    write_journal(parity.files[0].journal, records)
    with pytest.raises(ValueError, match="finite numeric scalar"):
        parity.runtime.verify_update_kernel_parity()
    assert parity.calls == []


@pytest.mark.parametrize("losses", [[], [1., 2.], [1., 2., 3., 4.], [[1.], [2.], [3.]],
                                     [1., 2., np.nan], [1., np.inf, 3.], ["1", "2", "3"]])
def test_invalid_recomputed_losses_cannot_pass_on_a_matching_prefix(parity, losses, monkeypatch):
    parity.losses[:] = losses

    def unexpected_monitor(*args, **kwargs):
        pytest.fail("task losses must be validated before monitor scoring")

    monkeypatch.setattr(parity.runtime, "_monitor_vector_parity", unexpected_monitor)
    with pytest.raises(ValueError, match="recomputed task losses"):
        parity.runtime.verify_update_kernel_parity()


@pytest.mark.parametrize("bad", [np.array([]), np.ones(1), np.ones(5), np.array(1.),
                                  np.ones((4, 1)), np.array([0., 0., 0., np.nan]),
                                  np.array([0., 0., 0., np.inf]), np.array(["1"] * 4),
                                  np.ones(4, dtype=bool)])
def test_invalid_saved_monitor_is_rejected_before_scoring(parity, bad, monkeypatch):
    paths.write_arrays(parity.files[0].monitor, {"chosen": bad})

    def unexpected_score(*args, **kwargs):
        pytest.fail("saved monitor must be validated before model scoring")

    monkeypatch.setattr(services.preferences, "score_sequences", unexpected_score)
    with pytest.raises(ValueError, match="saved monitor vector"):
        parity.runtime._monitor_vector_parity(parity.files[0].trajectory, parity.policy,
                                              update=3, atol=1e-5, rtol=1e-6)


@pytest.mark.parametrize("bad", [np.ones(3), np.ones((4, 1)), [0, 0, 0, np.nan]])
def test_invalid_recomputed_monitor_is_rejected(parity, bad, monkeypatch):
    monkeypatch.setattr(services.preferences, "score_sequences", lambda *args, **kwargs: bad)
    with pytest.raises(ValueError, match="recomputed monitor vector"):
        parity.runtime.verify_update_kernel_parity()


@pytest.mark.parametrize("where", ["loss", "monitor"])
def test_last_element_mismatch_fails_parity(parity, where):
    if where == "loss":
        records = copy.deepcopy(parity.records)
        records[-1]["task_loss"] += 1
        write_journal(parity.files[0].journal, records)
    else:
        vector = parity.expected.copy()
        vector[-1] += 1
        paths.write_arrays(parity.files[0].monitor, {"chosen": vector})
    result = parity.runtime.verify_update_kernel_parity()
    assert not result["passed"]
    assert not result["arms"]["ipo_lambda0"]["passed"]
    assert result["arms"]["ipo_lambda10"]["passed"]


@pytest.mark.parametrize("kwargs", [{"updates": 0}, {"updates": 2.5}, {"updates": True},
                                     {"atol": -1}, {"rtol": -1}, {"atol": np.nan},
                                     {"rtol": np.inf}])
def test_invalid_count_or_tolerances_are_rejected_before_continuation(parity, kwargs):
    with pytest.raises(ValueError, match="parity"):
        parity.runtime.verify_update_kernel_parity(**kwargs)
    assert parity.calls == []
