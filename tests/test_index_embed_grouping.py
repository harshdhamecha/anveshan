"""Stage 4: embeddings (instruction applied once, unit length, size check) and grouping (pure functions)."""

import numpy as np
import pytest

from anveshan.config import EmbeddingModelSettings
from anveshan.index.embed import Embedder, normalise
from anveshan.index.grouping import GroupEvent, find_links, group_ids

CFG = EmbeddingModelSettings(name="fake", provider="fastembed", dim=4, query_instruction="Q: ")


class SpyEmbedder(Embedder):
    """Records the exact texts the 'model' receives."""

    def __init__(self, cfg=CFG):
        super().__init__("fake", cfg)
        self.seen: list[str] = []

    def _encode(self, texts):
        self.seen += texts
        return np.array([[len(t), 1.0, 2.0, 3.0] for t in texts])


def test_query_instruction_applied_exactly_once_and_documents_get_none():
    e = SpyEmbedder()
    e.embed_queries(["a man runs"])
    e.query_vector("a car stops")
    e.embed_documents(["a man runs"])
    assert e.seen == ["Q: a man runs", "Q: a car stops", "a man runs"]


def test_vectors_are_unit_length_and_size_checked():
    v = SpyEmbedder().embed_documents(["a", "bbbb"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    with pytest.raises(ValueError, match="size 4"):
        normalise(np.ones((2, 3)), 4, "fake")


def test_fastembed_query_embed_adds_no_prefix():
    """Our code adds the instruction because fastembed's query_embed doesn't (checked on the installed version)."""
    import inspect

    from fastembed.text.text_embedding_base import TextEmbeddingBase

    src = inspect.getsource(TextEmbeddingBase.query_embed)
    assert "self.embed(" in src and "Represent" not in src


# ---------------------------------------------------------------- grouping


def ev(key, w, i=0, vid="v"):
    return GroupEvent(key, vid, w, i)


def unit(*xs):
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


def test_links_only_neighbouring_windows():
    evs = [ev("a", 0), ev("b", 1), ev("c", 3)]  # same text everywhere, but window 2 is missing
    vec = np.stack([unit(1, 0), unit(1, 0), unit(1, 0)])
    links = find_links(evs, vec, 0.9)
    assert [(lk.prev_key, lk.next_key) for lk in links] == [("a", "b")]
    assert group_ids(evs, links) == {"a": "a", "b": "a", "c": "c"}


def test_gated_out_window_breaks_the_chain():
    all_evs = [ev("a", 0), ev("b", 1), ev("c", 2)]
    vec = np.stack([unit(1, 0)] * 3)
    assert set(group_ids(all_evs, find_links(all_evs, vec, 0.9)).values()) == {"a"}
    gated = [all_evs[0], all_evs[2]]  # window 1 skipped by the gate
    g = group_ids(gated, find_links(gated, vec[[0, 2]], 0.9))
    assert g == {"a": "a", "c": "c"}


def test_two_people_same_action_stay_separate_groups():
    # window 0: two people; window 1: the same two people. Each links to its best match only.
    evs = [ev("p1_w0", 0, 0), ev("p2_w0", 0, 1), ev("p1_w1", 1, 0), ev("p2_w1", 1, 1)]
    vec = np.stack([unit(1, 0.10), unit(1, -0.10), unit(1, 0.12), unit(1, -0.12)])
    links = find_links(evs, vec, 0.9)
    assert {(lk.prev_key, lk.next_key) for lk in links} == {("p1_w0", "p1_w1"), ("p2_w0", "p2_w1")}
    g = group_ids(evs, links)
    assert g["p1_w1"] == "p1_w0" and g["p2_w1"] == "p2_w0" and g["p1_w0"] != g["p2_w0"]


def test_one_link_per_side_most_similar_first():
    # both window-1 events resemble the one window-0 event; only the closer one links
    evs = [ev("x", 0), ev("near", 1, 0), ev("far", 1, 1)]
    vec = np.stack([unit(1, 0), unit(1, 0.05), unit(1, 0.3)])
    links = find_links(evs, vec, 0.9)
    assert [(lk.prev_key, lk.next_key) for lk in links] == [("x", "near")]


def test_below_threshold_and_other_video_never_link():
    evs = [ev("a", 0), ev("b", 1), ev("c", 1, vid="other")]
    vec = np.stack([unit(1, 0), unit(0, 1), unit(1, 0)])
    assert find_links(evs, vec, 0.9) == []
