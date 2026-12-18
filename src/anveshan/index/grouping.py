"""Link repeats of one event across overlapping windows (decision 0013).

The 8 s windows start every 6 s, so neighbouring windows share 2 s and the same action is often
captioned twice. Every raw event stays in the index; repeats only share a `group_id`, and search
shows each group once.

Rule: two events are linked when they are from the same video (and caption set), in windows whose
indices differ by exactly 1, with cosine similarity >= the model's group_min_similarity. The most
similar pairs are linked first, and an event links to at most one event in the previous window and
one in the next, so two different people doing the same thing in a crowded window can't both be
merged into one chain. Linked chains share a group_id: the key of the chain's first event.

Run once per window set. In the gated set a skipped window leaves a gap of 2 in window_idx, so the
events on either side never link, exactly as production (which never captions the gap) would see it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroupEvent:
    event_key: str
    video_id: str
    window_idx: int
    event_idx: int


@dataclass(frozen=True)
class Link:
    prev_key: str  # event in window i
    next_key: str  # event in window i + 1
    similarity: float


def find_links(events: list[GroupEvent], vectors: np.ndarray, min_similarity: float) -> list[Link]:
    """Links over `events` (one window set, one caption set, one model). vectors[i] is events[i]'s
    unit-length embedding. Deterministic: ties are broken by event key."""
    by_win: dict[tuple[str, int], list[int]] = {}
    for i, e in enumerate(events):
        by_win.setdefault((e.video_id, e.window_idx), []).append(i)
    cands = []
    for (vid, w), idx in by_win.items():
        nxt = by_win.get((vid, w + 1))
        if not nxt:
            continue
        sims = vectors[idx] @ vectors[nxt].T
        for a, ia in enumerate(idx):
            for b, ib in enumerate(nxt):
                if sims[a, b] >= min_similarity:
                    cands.append((-float(sims[a, b]), events[ia].event_key, events[ib].event_key))
    cands.sort()
    has_next, has_prev, links = set(), set(), []
    for neg, ka, kb in cands:
        if ka in has_next or kb in has_prev:
            continue
        has_next.add(ka)
        has_prev.add(kb)
        links.append(Link(ka, kb, -neg))
    return links


def group_ids(events: list[GroupEvent], links: list[Link]) -> dict[str, str]:
    """{event_key: group_id}. Each event has at most one link per side, so groups are simple chains;
    the group_id is the key of the chain's earliest event. Unlinked events are their own group."""
    nxt = {lk.prev_key: lk.next_key for lk in links}
    has_prev = {lk.next_key for lk in links}
    order = sorted(events, key=lambda e: (e.video_id, e.window_idx, e.event_idx))
    out: dict[str, str] = {}
    for e in order:
        if e.event_key in has_prev:
            continue  # reached from its chain's head
        k = e.event_key
        while k is not None:
            out[k] = e.event_key
            k = nxt.get(k)
    missing = {e.event_key for e in events} - set(out)
    if missing:  # only possible with a cycle, which adjacent-window links can't form
        raise ValueError(f"{len(missing)} events not reached from a chain head")
    return out
