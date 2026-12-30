"""The fixed look rules around a first answer (Stage 7b): where find_boundaries looks, and what its replies change.

1. Look at the answer with tools.boundaries.pad_s added on each side.
2. If that is longer than one look allows, look twice: at its first max_span_s for the start, at its last for the end.
3. If the action is cut off by the range, look once more on that side, max_looks in all.
4. An edge that no look sees keeps its first value; if the new times are not in order, both do.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from anveshan.tools.boundaries import BoundariesResult

LookFn = Callable[[float, float], Awaitable[BoundariesResult | None]]  # None: no valid reply


@dataclass
class Refined:
    start: float
    end: float
    looks: list[dict] = field(default_factory=list)  # role (both | start | end | earlier | later), range, result


def ranges(start: float, end: float, duration: float, b) -> list[tuple[float, float]]:
    a, z = max(0.0, start - b.pad_s), min(duration, end + b.pad_s)
    if z - a <= b.max_span_s + 1e-6:
        return [(a, z)]
    return [(a, a + b.max_span_s), (z - b.max_span_s, z)]


async def refine(look: LookFn, start: float, end: float, duration: float, b) -> Refined:
    out = Refined(start, end)

    async def at(role: str, x: float, y: float) -> BoundariesResult | None:
        r = await look(x, y)
        out.looks.append({"role": role, "from_s": x, "to_s": y, "result": r})
        return r if r is not None and r.visible == "yes" else None

    where = ranges(start, end, duration, b)
    if len(where) == 1:
        first = last = await at("both", *where[0])
    else:
        first, last = await at("start", *where[0]), await at("end", *where[1])
    new_start, new_end = first and first.seen_from_s, last and last.seen_to_s

    # The extra look overlaps the first one by pad_s, so an action that really goes on is seen at the shared end. If
    # what it sees doesn't reach that far, it is something else and doesn't count.
    more = b.max_span_s - b.pad_s
    if first and first.starts_before and len(out.looks) < b.max_looks:
        edge = where[0][0]
        r = await at("earlier", max(0.0, edge - more), min(duration, edge + b.pad_s))
        if r and r.seen_to_s >= edge:
            new_start = r.seen_from_s
    if last and last.ends_after and len(out.looks) < b.max_looks:
        edge = where[-1][1]
        r = await at("later", max(0.0, edge - b.pad_s), min(duration, edge + more))
        if r and r.seen_from_s <= edge:
            new_end = r.seen_to_s

    a, z = start if new_start is None else new_start, end if new_end is None else new_end
    if a < z:
        out.start, out.end = a, z
    return out
