"""Count a booked batch against two independently measured pass/fail thresholds."""

from collections.abc import Mapping, Sequence

import numpy as np


def measured_portfolio(
    bookings: Sequence[str | None],
    assays: Mapping[str, tuple[bool | None, bool | None]],
) -> dict[str, int]:
    """Score one slot per entry. None is an unfilled slot or an unmeasured assay.

    Each assay pair is (requested property passes, downstream property passes).
    Call only after the batch has been frozen. An absent assay row has two
    unknown measurements. Distinct hits count exact candidate identities.
    """
    hit_ids = set()
    seen = set()
    count = dict(slots=len(bookings), requested_hits=0, joint_hits=0, confirmed_misses=0,
                 unresolved=0, unfilled=0, repeat_bookings=0)
    for candidate in bookings:
        if candidate is None:
            count["unfilled"] += 1
            continue
        if not isinstance(candidate, str) or not candidate:
            raise ValueError("A booked candidate needs a nonempty identity")
        count["repeat_bookings"] += int(candidate in seen)
        seen.add(candidate)
        requested, downstream = assays.get(candidate, (None, None))
        if any(value is not None and not isinstance(value, (bool, np.bool_))
               for value in (requested, downstream)):
            raise ValueError("Expected measured booleans or explicit missing values")
        requested = None if requested is None else bool(requested)
        downstream = None if downstream is None else bool(downstream)
        count["requested_hits"] += int(requested is True)
        if requested is False or downstream is False:
            count["confirmed_misses"] += 1
        elif requested is None or downstream is None:
            count["unresolved"] += 1
        else:
            count["joint_hits"] += 1
            hit_ids.add(candidate)
    return {**count, "distinct_joint_hits": len(hit_ids),
            "possible_joint_hits": count["joint_hits"] + count["unresolved"]}
