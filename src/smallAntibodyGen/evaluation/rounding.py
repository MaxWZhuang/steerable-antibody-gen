"""Rounding intervals of IEEE-754 binary formats, computed in exact rational arithmetic.

Why this exists. A score that was stored at reduced precision cannot be told apart from a
neighbouring value by arithmetic done afterwards: widening a float32 tensor to float64, or
reading a JSON number into a Python float, keeps the rounded value and forgets that it was
rounded. Whether a spread between two stored differentials is *information* or *rounding* is
therefore a question about the format the values were last rounded to, and it has to be asked
in that format's own terms.

For a stored value ``v`` the real numbers that round to it under round-to-nearest-ties-to-even
form an interval whose endpoints are the midpoints to the adjacent representable values. A
midpoint is itself a tie, and a tie goes to the neighbour whose significand LSB is even. So the
endpoints are CLOSED when ``v``'s significand is even and OPEN when it is odd. This matters at
exactly one place: two intervals that meet at a single midpoint share a point only if both are
closed there. Ignoring it makes adjacent floats such as ``1.0`` and ``nextafter(1.0, inf)``
look like the same value.

Everything here uses ``fractions.Fraction``. For ``fp64`` in particular the midpoint
``(v + nextafter(v, inf)) / 2`` is not representable and rounds straight back onto ``v`` or its
neighbour in float64, so no float expression can state it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

# (significand bits including the implicit one, smallest normal exponent, largest exponent)
FORMATS: dict[str, tuple[int, int, int]] = {
    "fp16": (11, -14, 15),
    "bf16": (8, -126, 127),
    "fp32": (24, -126, 127),
    "fp64": (53, -1022, 1023),
}
OFFSET_MODELS = ("exact_a_plus_offset", "separately_rounded")


@dataclass(frozen=True)
class Interval:
    """A real interval with explicit endpoint openness."""

    low: Fraction
    high: Fraction
    low_closed: bool
    high_closed: bool

    def contains(self, value: Fraction) -> bool:
        above = value > self.low or (value == self.low and self.low_closed)
        below = value < self.high or (value == self.high and self.high_closed)
        return above and below

    def as_report(self) -> dict[str, object]:
        """Display form. The floats are nearest-rounded views of the exact endpoints.

        An endpoint beyond binary64 (the upper midpoint above the largest finite value, and its
        mirror) has no finite float to show. Its display value is ``None`` -- never ``inf``, which
        a strict JSON writer refuses -- and the exact rational is added as ``low_exact`` /
        ``high_exact`` (``"numerator/denominator"``). The closure flags are always the exact ones.
        """
        report: dict[str, object] = {}
        for side, value in (("low", self.low), ("high", self.high)):
            try:
                report[side] = float(value)
            except OverflowError:
                report[side] = None
                report[f"{side}_exact"] = f"{value.numerator}/{value.denominator}"
        report["low_closed"], report["high_closed"] = self.low_closed, self.high_closed
        return report


def _floor_log2(value: Fraction) -> int:
    """Largest integer ``e`` with ``2**e <= value`` for a positive Fraction."""
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if Fraction(2) ** exponent > value:
        exponent -= 1
    return exponent


def rounding_interval(value: float, fmt: str) -> Interval:
    """Every real number that rounds to ``value`` in ``fmt`` (round-to-nearest-ties-to-even).

    ``value`` must be exactly representable in ``fmt``; a value that is not could not have been
    the output of rounding to that format, so the declaration is wrong and this raises rather
    than guessing. Zero, subnormals, the binade boundaries (where the spacing below is half the
    spacing above), and the largest finite value (whose upper midpoint overflows to infinity,
    so is excluded) are handled explicitly.
    """
    if fmt not in FORMATS:
        raise ValueError(f"unsupported floating-point format {fmt!r}; expected one of {sorted(FORMATS)}")
    if not math.isfinite(value):
        raise ValueError("rounding intervals exist only for finite values")
    exact = Fraction(float(value))
    precision, emin, emax = FORMATS[fmt]
    smallest_step = Fraction(2) ** (emin - precision + 1)  # subnormal spacing
    if exact == 0:
        # Zero has an even (zero) significand, so the tie to +/- smallest_step stays at zero.
        half = smallest_step / 2
        return Interval(-half, half, True, True)

    magnitude = abs(exact)
    exponent = _floor_log2(magnitude)
    if exponent > emax:
        raise ValueError(f"{value!r} exceeds the largest finite {fmt} value")
    step = smallest_step if exponent < emin else Fraction(2) ** (exponent - precision + 1)
    integer_significand = magnitude / step
    if integer_significand.denominator != 1:
        raise ValueError(f"{value!r} is not representable in {fmt}; the declared precision does not "
                         "describe this stored value")
    significand = int(integer_significand)
    # The spacing below halves at a power of two, except at the smallest normal, where the
    # neighbour below is subnormal and the spacing is unchanged.
    below_step = step / 2 if (significand == 1 << (precision - 1) and exponent > emin) else step
    closed = significand % 2 == 0
    low, high = magnitude - below_step / 2, magnitude + step / 2
    if exact < 0:
        return Interval(-high, -low, closed, closed)
    return Interval(low, high, closed, closed)


def intersect(intervals: Sequence[Interval]) -> Interval | None:
    """Intersection of intervals, or ``None`` when it is empty.

    Two intervals that meet at one point intersect only if every interval touching that point
    is closed there.
    """
    if not intervals:
        raise ValueError("intersect needs at least one interval")
    low = max(i.low for i in intervals)
    high = min(i.high for i in intervals)
    low_closed = all(i.low_closed for i in intervals if i.low == low)
    high_closed = all(i.high_closed for i in intervals if i.high == high)
    if low < high or (low == high and low_closed and high_closed):
        return Interval(low, high, low_closed, high_closed)
    return None


def common_offset(a: Sequence[float], b: Sequence[float], *, fmt: str, offset_model: str) -> Interval | None:
    """Offsets ``c`` compatible with ``B_i = A_i + c`` at the rounding step of ``fmt``, over the cohort.

    ``exact_a_plus_offset``: ``A_i`` is the exact stored input to the addition and only the sum
    was rounded, so ``c`` lies in the rounding interval of ``B_i`` minus ``A_i``.

    ``separately_rounded``: both observations were rounded on their own, so the true
    difference may be anywhere from the lowest possible ``B_i`` minus the highest possible
    ``A_i`` to the highest possible ``B_i`` minus the lowest possible ``A_i``. The extreme is
    attained only where both of its endpoints are closed.

    Returns the intersection over every pair, or ``None`` if no single offset explains the
    whole cohort. This models the stated rounding step only; further error from reducing a
    model's output to a scalar needs its own justification.
    """
    if offset_model not in OFFSET_MODELS:
        raise ValueError(f"offset_model must be one of {OFFSET_MODELS}")
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("common_offset needs equal, nonempty operand lists")
    pairs: list[Interval] = []
    for left, right in zip(a, b):
        interval_b = rounding_interval(right, fmt)
        if offset_model == "exact_a_plus_offset":
            rounding_interval(left, fmt)  # the stored operand must itself be representable
            exact_a = Fraction(float(left))
            pairs.append(Interval(interval_b.low - exact_a, interval_b.high - exact_a,
                                  interval_b.low_closed, interval_b.high_closed))
        else:
            interval_a = rounding_interval(left, fmt)
            pairs.append(Interval(interval_b.low - interval_a.high, interval_b.high - interval_a.low,
                                  interval_b.low_closed and interval_a.high_closed,
                                  interval_b.high_closed and interval_a.low_closed))
    return intersect(pairs)
