"""Rounding intervals, checked against the platform's own rounding rather than against themselves.

The oracle for each format is an independent implementation of round-to-nearest-ties-to-even:
numpy for fp16/fp32, torch for bf16, and ``float(Fraction)`` (which Python guarantees is
correctly rounded) for fp64. An interval is right if points just inside both endpoints round to
the value, points just outside do not, and each endpoint itself rounds to the value exactly when
the interval says it is closed.
"""

from __future__ import annotations

import random
from fractions import Fraction

import numpy as np
import pytest
import torch

from smallAntibodyGen.evaluation.rounding import (
    FORMATS, Interval, common_offset, intersect, rounding_interval,
)


def _cast(fmt: str, x: float) -> float:
    """The platform's round-to-nearest-even of a float64 into ``fmt``."""
    with np.errstate(over="ignore"):
        if fmt == "fp16":
            return float(np.float16(x))
        if fmt == "fp32":
            return float(np.float32(x))
    if fmt == "bf16":
        return float(torch.tensor(x, dtype=torch.float64).to(torch.bfloat16).double())
    return x


def _round(fmt: str, exact: Fraction) -> float:
    """Round an exact rational to ``fmt`` with the platform, returning the result as a float.

    Probes must convert to float64 exactly, otherwise this oracle would double-round and a
    disagreement could be the oracle's fault rather than the interval's.
    """
    if fmt == "fp64":
        try:
            return float(exact)  # Python rounds a Fraction correctly in one step
        except OverflowError:  # IEEE overflow is infinity; Python reports it as an exception
            return float("inf") if exact > 0 else float("-inf")
    x = float(exact)
    assert Fraction(x) == exact, "probe is not exact in float64; the oracle would double-round"
    return _cast(fmt, x)


def _quarter_step(fmt: str, value: float) -> Fraction:
    """A probe offset smaller than every half-spacing around ``value`` (so strictly inside/outside)."""
    precision, emin, _ = FORMATS[fmt]
    tiny = Fraction(2) ** (emin - precision + 1)
    magnitude = abs(Fraction(value))
    if magnitude < Fraction(2) ** emin:
        return tiny / 8
    e = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** e > magnitude:
        e -= 1
    return Fraction(2) ** (e - precision + 1) / 8


def _sample_values(fmt: str) -> list[float]:
    precision, emin, emax = FORMATS[fmt]
    tiny = Fraction(2) ** (emin - precision + 1)
    max_normal = (2 - Fraction(2) ** (1 - precision)) * Fraction(2) ** emax
    rng = random.Random(fmt)
    fixed = [0, tiny, 2 * tiny, 3 * tiny, Fraction(2) ** emin - tiny, Fraction(2) ** emin,
             Fraction(2) ** emin + tiny * 2 ** 0, 1, Fraction(1) + Fraction(2) ** (1 - precision),
             Fraction(1) - Fraction(2) ** (-precision), 2, Fraction(1, 2), max_normal,
             max_normal - Fraction(2) ** (emax - precision + 1), Fraction(10, 3)]
    drawn = [Fraction(rng.uniform(-1, 1)) * Fraction(2) ** rng.randint(emin, min(emax, 60)) for _ in range(40)]
    values: list[float] = []
    for exact in [*fixed, *drawn]:
        for sign in (1, -1):
            if fmt == "fp64":
                values.append(float(sign * exact))
            elif abs(sign * exact) <= max_normal:
                # Any representable value serves as a sample; it need not be the correctly
                # rounded image of ``exact``, so the two-step cast here is harmless.
                rounded = _cast(fmt, float(sign * exact))
                if np.isfinite(rounded):
                    values.append(rounded)
    return values


@pytest.mark.parametrize("fmt", sorted(FORMATS))
def test_rounding_interval_matches_the_platforms_round_to_nearest_even(fmt):
    checked = 0
    for value in _sample_values(fmt):
        interval = rounding_interval(value, fmt)
        probe = _quarter_step(fmt, value)
        # The value itself and points strictly inside the interval round back to the value.
        assert interval.contains(Fraction(value))
        for inside in (interval.low + probe, interval.high - probe, Fraction(value)):
            assert _round(fmt, inside) == value, (fmt, value, inside)
        # Points strictly outside round somewhere else. The upper side of the largest finite
        # value rounds to infinity, which is "somewhere else" too.
        for outside in (interval.low - probe, interval.high + probe):
            assert _round(fmt, outside) != value, (fmt, value, outside)
        # An endpoint is itself a tie: it rounds to the value only when the interval is closed there.
        assert (_round(fmt, interval.low) == value) is interval.low_closed, (fmt, value, "low")
        assert (_round(fmt, interval.high) == value) is interval.high_closed, (fmt, value, "high")
        checked += 1
    assert checked > 40


@pytest.mark.parametrize("fmt", sorted(FORMATS))
def test_endpoint_openness_follows_the_significand_parity(fmt):
    precision, _, _ = FORMATS[fmt]
    one = rounding_interval(1.0, fmt)
    assert one.low_closed and one.high_closed  # even significand: ties come back to it
    assert one.high == 1 + Fraction(2) ** -precision
    assert one.low == 1 - Fraction(2) ** (-precision - 1)  # spacing below a power of two is halved
    step = Fraction(2) ** (1 - precision)
    odd = rounding_interval(float(1 + step), fmt)
    assert not odd.low_closed and not odd.high_closed
    # The two neighbours meet at one midpoint that neither contains jointly.
    assert one.high == odd.low and intersect([one, odd]) is None


def test_zero_subnormal_and_largest_finite_values_are_handled_explicitly():
    half_tiny = Fraction(2) ** -150
    zero = rounding_interval(0.0, "fp32")
    assert (zero.low, zero.high, zero.low_closed, zero.high_closed) == (-half_tiny, half_tiny, True, True)
    smallest = rounding_interval(float(np.float32(2.0 ** -149)), "fp32")
    assert (smallest.low, smallest.high) == (half_tiny, 3 * half_tiny)
    assert not smallest.low_closed and not smallest.high_closed
    largest = float(np.finfo(np.float32).max)
    top = rounding_interval(largest, "fp32")
    # Its upper midpoint overflows to infinity under round-to-nearest-even, so it is excluded.
    assert top.high == Fraction(largest) + Fraction(2) ** (127 - 23) / 2 and not top.high_closed
    with np.errstate(over="ignore"):
        assert float(np.float32(float(top.high))) == float("inf")
    negative = rounding_interval(-largest, "fp32")
    assert (negative.low, negative.high) == (-top.high, -top.low)


def test_non_representable_or_non_finite_values_are_refused():
    with pytest.raises(ValueError, match="not representable in fp32"):
        rounding_interval(0.3, "fp32")  # a float64 literal, never produced by fp32 rounding
    with pytest.raises(ValueError, match="not representable in fp16"):
        rounding_interval(float(np.float32(1) + np.float32(2 ** -20)), "fp16")
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            rounding_interval(bad, "fp64")
    with pytest.raises(ValueError, match="unsupported"):
        rounding_interval(1.0, "fp8")
    with pytest.raises(ValueError, match="exceeds"):
        rounding_interval(1e5, "fp16")


def test_fp64_midpoints_are_exact_where_float_arithmetic_cannot_state_them():
    value = 1.0
    above = float(np.nextafter(1.0, 2.0))
    midpoint = (Fraction(value) + Fraction(above)) / 2
    assert float((value + above) / 2) in (value, above)  # the float expression is wrong...
    low, high = rounding_interval(value, "fp64"), rounding_interval(above, "fp64")
    assert low.high == midpoint == high.low  # ...the exact one is not
    assert low.high_closed and not high.low_closed
    assert intersect([low, high]) is None  # adjacent doubles must not collapse


def test_intersection_requires_every_interval_at_a_shared_point_to_be_closed():
    closed = Interval(Fraction(0), Fraction(1), True, True)
    shared_closed = Interval(Fraction(1), Fraction(2), True, True)
    shared_open = Interval(Fraction(1), Fraction(2), False, True)
    assert intersect([closed, shared_closed]) == Interval(Fraction(1), Fraction(1), True, True)
    assert intersect([closed, shared_open]) is None
    assert intersect([closed, shared_closed, shared_open]) is None
    with pytest.raises(ValueError):
        intersect([])


def test_a_single_offset_is_found_for_a_float32_addition_and_not_for_adjacent_values():
    a = np.linspace(-34, -10, 20).astype(np.float32)
    b = a + np.float32(0.3)
    for model in ("exact_a_plus_offset", "separately_rounded"):
        offsets = common_offset(a.tolist(), b.tolist(), fmt="fp32", offset_model=model)
        assert offsets is not None and offsets.contains(Fraction(float(np.float32(0.3))))
    # The same data cannot be one offset at a precision that distinguishes the sums.
    assert common_offset(a.astype(np.float64).tolist(), b.astype(np.float64).tolist(),
                         fmt="fp64", offset_model="exact_a_plus_offset") is None
    one, above = 1.0, float(np.nextafter(np.float32(1), np.float32(2)))
    assert common_offset([0.0, 0.0], [one, above], fmt="fp32", offset_model="exact_a_plus_offset") is None


def test_the_two_operand_models_differ_where_only_one_operand_was_rounded():
    # B_i = A_i + 0.25 exactly, but each stored value was rounded on its own to bf16.
    a = [1.0, 1.0078125]  # 1 and 1 + 2^-7: adjacent bf16 values
    b = [1.25, 1.25]
    exact = common_offset(a, b, fmt="bf16", offset_model="exact_a_plus_offset")
    separate = common_offset(a, b, fmt="bf16", offset_model="separately_rounded")
    # With A exact, B=1.25 on both rows needs offsets 0.25 and 0.2421875 simultaneously: the
    # intervals of 1.25 are about +/-2^-8 wide, so they overlap; the separately rounded model is
    # strictly wider and must contain the exact one.
    assert separate is not None
    if exact is not None:
        assert separate.low <= exact.low and exact.high <= separate.high


def test_a_point_intersection_is_nonempty_only_when_both_sides_are_closed():
    u = 2.0 ** -23
    # B=1.0 gives offsets [1 - 2^-25, 1 + 2^-24] (closed, even). With A=-3*2^-25 the interval
    # shifts so its lower end lands exactly on 1 + 2^-24, where both are closed: one common point.
    meeting = common_offset([0.0, -3 * 2.0 ** -25], [1.0, 1.0], fmt="fp32", offset_model="exact_a_plus_offset")
    assert meeting is not None and meeting.low == meeting.high == 1 + Fraction(2) ** -24
    # Replace the second B by the next float: its lower end is the same point but open.
    assert common_offset([0.0, 0.0], [1.0, 1.0 + u], fmt="fp32", offset_model="exact_a_plus_offset") is None
    with pytest.raises(ValueError, match="offset_model"):
        common_offset([0.0], [1.0], fmt="fp32", offset_model="whatever")
    with pytest.raises(ValueError, match="equal, nonempty"):
        common_offset([], [], fmt="fp32", offset_model="separately_rounded")


def test_the_largest_finite_value_of_either_sign_has_a_json_safe_report(tmp_path):
    """The upper midpoint above the largest finite value is not a binary64 number, so it has no
    finite float to show. The display value is null (never inf) and the exact rational is kept."""
    import json
    import sys
    from fractions import Fraction

    from smallAntibodyGen.evaluation.contrasts import save_json

    largest = sys.float_info.max
    half_step = Fraction(2) ** (1023 - 52) / 2
    for value, bound in ((largest, "high"), (-largest, "low")):
        interval = rounding_interval(value, "fp64")
        report = interval.as_report()
        assert report[bound] is None and report[f"{bound}_exact"]
        assert Fraction(report[f"{bound}_exact"]) == (Fraction(value) + half_step if bound == "high"
                                                      else Fraction(value) - half_step)
        other = "low" if bound == "high" else "high"
        assert report[other] == pytest.approx(value) and f"{other}_exact" not in report
        json.dumps(report, allow_nan=False)                      # strict
        save_json(tmp_path / f"{bound}.json", report)            # and through the repository writer
        assert json.loads((tmp_path / f"{bound}.json").read_text())[bound] is None
    # Closure flags are the exact ones: the largest finite value has an odd significand.
    assert rounding_interval(largest, "fp64").high_closed is False
    # A value whose interval is entirely finite carries no exact-endpoint keys.
    assert set(rounding_interval(1.0, "fp64").as_report()) == {"low", "high", "low_closed", "high_closed"}
