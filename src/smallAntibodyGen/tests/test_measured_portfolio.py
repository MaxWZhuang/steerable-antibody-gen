import numpy as np
import pytest

from smallAntibodyGen.evaluation.portfolio import measured_portfolio


def test_oracle_and_progressively_corrupted_bookings_at_fixed_primary_yield():
    assays = {"a": (True, True), "b": (True, True), "c": (True, False), "d": (True, False)}
    batches = [("a", "b"), ("a", "c"), ("c", "d")]
    runs = [measured_portfolio(batch, assays) for batch in batches]
    assert [run["requested_hits"] for run in runs] == [2, 2, 2]
    assert [run["distinct_joint_hits"] for run in runs] == [2, 1, 0]
    repeated = measured_portfolio(["a", "a"], assays)
    assert repeated["distinct_joint_hits"] == 1 and repeated["joint_hits"] == 2


def test_missing_measurements_known_failures_and_empty_slots():
    assays = {"a": (np.bool_(True), True), "b": (True, None), "c": (False, None), "d": (None, False)}
    assert measured_portfolio(["a", "a", "b", "c", "d", "unseen", None], assays) == {
        "slots": 7, "requested_hits": 3, "joint_hits": 2, "confirmed_misses": 2,
        "unresolved": 2, "unfilled": 1, "repeat_bookings": 1, "distinct_joint_hits": 1,
        "possible_joint_hits": 4,
    }
    with pytest.raises(ValueError):
        measured_portfolio(["x"], {"x": ("negative", True)})
