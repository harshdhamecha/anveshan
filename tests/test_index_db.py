"""Stage 4 database tests: build, filters, collapse, model separation. They use index.database.test_name
and a fake bag-of-words embedder (no model weights), and skip when Postgres isn't reachable."""

import hashlib
import re

import numpy as np
import pytest

from anveshan.config import EmbeddingModelSettings, load_settings
from anveshan.index import db
from anveshan.index import search as S
from anveshan.index.build import (
    CaptionSet,
    caption_grid,
    compute_groups,
    embedded_text,
    event_key,
    write,
)
from anveshan.index.embed import Embedder, QueryVector

DIM = 16


class BagOfWords(Embedder):
    """Deterministic: each word adds a fixed pseudo-random vector; `salt` makes another 'model'."""

    def __init__(self, model_id, cfg, salt=""):
        super().__init__(model_id, cfg)
        self.salt = salt

    def _encode(self, texts):
        out = []
        for t in texts:
            v = np.full(DIM, 0.01)
            for w in re.findall(r"[a-z]+", t.lower()):
                seed = int(hashlib.sha256((self.salt + w).encode()).hexdigest()[:8], 16)
                v += np.random.default_rng(seed).normal(size=DIM)
            out.append(v)
        return np.array(out)


def _settings():
    s = load_settings()
    cfg = {"provider": "fastembed", "dim": DIM, "query_instruction": "", "group_min_similarity": 0.9}
    idx = s.index.model_copy(update={
        "models": {"fake-a": EmbeddingModelSettings(name="fake/a", **cfg),
                   "fake-b": EmbeddingModelSettings(name="fake/b", **cfg)},
        "default_model": "fake-a",
        "search": s.index.search.model_copy(update={
            "ivf": s.index.search.ivf.model_copy(update={"lists": 2, "probes": 1})})})
    return s.model_copy(update={"index": idx})


S_ = _settings()
EMB = {"fake-a": BagOfWords("fake-a", S_.index.models["fake-a"]),
       "fake-b": BagOfWords("fake-b", S_.index.models["fake-b"], salt="b")}


@pytest.fixture
def conn():
    try:
        c = db.connect(S_, test=True)
    except db.DatabaseUnavailable as e:
        pytest.skip(f"Postgres not running ({e}); start it with `docker compose up -d`")
    c.execute("TRUNCATE videos, embedding_models, embedding_cache, event_groups, event_embeddings CASCADE")
    yield c
    c.close()


# window texts: (video, window_idx, kept, [(who, action, where), ...])
WINDOWS = [
    ("vidA", 0, True, [("a man in a red shirt", "opens the shop door", "at the entrance")]),
    ("vidA", 1, True, [("a man in a red shirt", "opens the shop door", "at the entrance"),
                       ("a woman", "pays at the counter", "by the till")]),
    ("vidA", 2, False, [("a man in a red shirt", "opens the shop door", "at the entrance")]),
    ("vidA", 3, True, [("a man in a red shirt", "opens the shop door", "at the entrance"),
                       # two people doing the same thing in one window
                       ("a person", "runs across the road", "on the street"),
                       ("a person", "runs across the road", "on the street")]),
    ("vidA", 4, True, [("a dog", "sleeps", "under a bench")]),
    ("vidB", 0, True, [("a man in a red shirt", "opens the shop door", "at the entrance")]),
    ("vidB", 1, True, [("a cyclist", "rides past", "in the bike lane")]),
]


def caption_set(tag="t1") -> CaptionSet:
    grid = caption_grid(S_)
    videos = [{"video_id": v, "split": "dev", "category": "Test", "duration_s": 60.0} for v in ("vidA", "vidB")]
    wins, evs = [], []
    for vid, w, kept, events in WINDOWS:
        st, en = 6.0 * w, 6.0 * w + 8
        wins.append({"caption_tag": tag, "grid": grid, "video_id": vid, "window_idx": w, "start_s": st, "end_s": en,
                     "status": "ok", "scene": "a shop", "gate_kept": kept, "gate_name": "test"})
        for i, (who, action, where) in enumerate(events):
            evs.append({"event_key": event_key(tag, grid, vid, w, i), "caption_tag": tag, "grid": grid,
                        "video_id": vid, "window_idx": w, "event_idx": i, "start_s": st, "end_s": en,
                        "phase": "middle", "who": who, "action": action, "objects": [], "place": where,
                        "anomaly": False, "is_duplicate": i > 0 and events[i - 1] == events[i], "gate_kept": kept,
                        "text": embedded_text(S_.index.text_template, who, action, where)})
    return CaptionSet(tag, grid, "dev", videos, [], wins, evs, "test")


def load(conn, models=("fake-a", "fake-b")):
    cs = caption_set()
    texts = [e["text"] for e in cs.events]
    vecs = {m: EMB[m].embed_documents(texts) for m in models}
    groups = {m: compute_groups(cs, m, vecs[m], 0.9) for m in models}
    write(conn, S_, cs, vecs, groups)
    return cs


def snapshot(conn):
    return {t: conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2, 3").fetchall()
            for t in ("windows", "events", "event_groups")} | {
        "event_embeddings": [(k, m, list(v.to_numpy())) for k, m, v in conn.execute(
            "SELECT event_key, model_id, embedding FROM event_embeddings ORDER BY 1, 2")]}


def test_build_twice_gives_identical_rows_and_one_vector_per_model(conn):
    load(conn)
    first = snapshot(conn)
    load(conn)
    assert snapshot(conn) == first
    n_events = conn.execute("SELECT count(*) FROM events").fetchone()[0]
    per = conn.execute("SELECT model_id, count(*), count(DISTINCT event_key) FROM event_embeddings GROUP BY 1 "
                       "ORDER BY 1").fetchall()
    assert per == [("fake-a", n_events, n_events), ("fake-b", n_events, n_events)]


def test_two_people_doing_the_same_action_both_stay(conn):
    cs = load(conn)
    rows = conn.execute("SELECT event_key FROM events WHERE window_idx = 3 AND text LIKE 'a person runs%'").fetchall()
    assert len(rows) == 2
    g = dict(conn.execute("SELECT event_key, group_id FROM event_groups WHERE model_id = 'fake-a' "
                          "AND window_set = 'all' AND event_key = ANY(%s)", ([r[0] for r in rows],)).fetchall())
    assert len(set(g.values())) == 2  # not merged with each other
    assert len(cs.events) == conn.execute("SELECT count(*) FROM events").fetchone()[0]


@pytest.mark.parametrize("method", ["flat", "ivf", "hnsw"])
def test_filters_never_leak(conn, method):
    load(conn)
    qv = EMB["fake-a"].query_vector("a man in a red shirt opens the shop door")
    kw = {"caption_tag": "t1", "method": method, "collapse": False, "k": 50}
    for h in S.search(conn, S_, qv, video_id="vidB", **kw):
        assert h.video_id == "vidB"
    for h in S.search(conn, S_, qv, t_range=(13.0, 19.0), window_set="all", **kw):
        assert h.end_s > 13.0 and h.start_s < 19.0
    gated = S.search(conn, S_, qv, window_set="gated", **kw)
    kept = {r[0] for r in conn.execute("SELECT event_key FROM events WHERE gate_kept")}
    assert gated and {h.event_key for h in gated} <= kept
    assert {h.event_key for h in S.search(conn, S_, qv, window_set="all", **kw)} - kept  # gated-out ones exist


@pytest.mark.parametrize("method", ["flat", "ivf", "hnsw"])
def test_plans_use_the_promised_index(conn, method):
    load(conn)
    qv = EMB["fake-a"].query_vector("a dog sleeps")
    for filters in ({}, {"video_id": "vidA"}):
        S.check_plan(S.explain(conn, S_, qv, caption_tag="t1", method=method, **filters), method, "fake-a")


def test_collapse_returns_k_different_groups(conn):
    load(conn)
    qv = EMB["fake-a"].query_vector("a man in a red shirt opens the shop door")
    raw = S.search(conn, S_, qv, caption_tag="t1", window_set="all", collapse=False, k=4, video_id="vidA")
    assert len({h.group_id for h in raw}) < 4  # the repeats crowd the uncollapsed list
    hits = S.search(conn, S_, qv, caption_tag="t1", window_set="all", collapse=True, k=4, video_id="vidA")
    assert len(hits) == 4 and len({h.group_id for h in hits}) == 4
    assert sum(h.n_collapsed for h in hits) >= 1


def test_gated_out_window_breaks_the_stored_chain(conn):
    load(conn)
    g = dict(conn.execute("SELECT e.window_idx, g.group_id FROM event_groups g JOIN events e USING (event_key) "
                          "WHERE g.model_id = 'fake-a' AND g.window_set = %s AND e.video_id = 'vidA' "
                          "AND e.event_idx = 0 AND e.window_idx IN (0, 1, 3)", ("gated",)).fetchall())
    assert g[0] == g[1] != g[3]  # window 2 is gated out: 1 and 3 are not neighbours
    a = dict(conn.execute("SELECT e.window_idx, g.group_id FROM event_groups g JOIN events e USING (event_key) "
                          "WHERE g.model_id = 'fake-a' AND g.window_set = 'all' AND e.video_id = 'vidA' "
                          "AND e.event_idx = 0 AND e.window_idx IN (0, 3)").fetchall())
    assert a[0] == a[3]  # ungated: one chain through window 2


def test_search_never_mixes_embedding_models(conn):
    load(conn)
    q = "a man in a red shirt opens the shop door"
    qa = EMB["fake-a"].query_vector(q)
    with pytest.raises(ValueError, match="different models"):
        S.search(conn, S_, qa, caption_tag="t1", model_id="fake-b")
    with pytest.raises(ValueError, match="unknown embedding model"):
        S.search(conn, S_, QueryVector("other", qa.values), caption_tag="t1")
    vec_a = {k: v.to_numpy() for k, v in conn.execute(
        "SELECT event_key, embedding FROM event_embeddings WHERE model_id = 'fake-a'")}
    for method in ("flat", "ivf", "hnsw"):
        for h in S.search(conn, S_, qa, caption_tag="t1", window_set="all", collapse=False, k=20, method=method):
            assert h.score == pytest.approx(float(vec_a[h.event_key] @ qa.values), abs=1e-5)


def test_rrf_and_collapse_helpers():
    h = lambda k, g: S.Hit(k, "v", 0, 0.0, 8.0, k, 0.0, g)
    fused = S.rrf([[h("a", "g1"), h("b", "g2")], [h("b", "g2"), h("c", "g3")]], 60)
    assert [x.event_key for x in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert [x.event_key for x in S.collapse_hits([h("a", "g1"), h("b", "g1"), h("c", "g2")], 2)] == ["a", "c"]
    with pytest.raises(ValueError, match="needs groups"):
        S.collapse_hits([h("a", None)], 1)


class FakeReranker:
    """Scores captions mentioning 'dog' highest, so reranking visibly changes the order."""

    model_id = "fake-rerank"

    def score(self, query, docs):
        return [1.0 if "dog" in d else 0.0 for d in docs]


def test_search_reranks_before_collapse(conn):
    load(conn)
    s_r = S_.model_copy(update={"index": S_.index.model_copy(update={"rerank": S_.index.rerank.model_copy(
        update={"top_n": 20})})})
    qv = EMB["fake-a"].query_vector("a man in a red shirt opens the shop door")
    plain = S.search(conn, s_r, qv, caption_tag="t1", window_set="all", k=3)
    rr = S.search(conn, s_r, qv, caption_tag="t1", window_set="all", k=3, reranker=FakeReranker(),
                  query_text="a man in a red shirt opens the shop door")
    assert "dog" not in plain[0].text and "dog" in rr[0].text
    assert rr[0].rerank_score == 1.0 and len({h.group_id for h in rr}) == 3
    with pytest.raises(ValueError, match="needs query_text"):
        S.search(conn, s_r, qv, caption_tag="t1", reranker=FakeReranker())


def test_rerank_scores_are_cached_in_postgres(conn, monkeypatch):
    from anveshan.index.rerank import Reranker

    conn.execute("TRUNCATE rerank_cache")
    cfg = S_.index.rerank.models["bge-reranker-v2-m3"]
    calls = []
    rk = Reranker("bge-reranker-v2-m3", cfg, conn)
    monkeypatch.setattr(rk, "_post", lambda t1, t2: calls.append(len(t2)) or [0.5] * len(t2))
    assert rk.score("q", ["a", "b"]) == [0.5, 0.5]
    rk2 = Reranker("bge-reranker-v2-m3", cfg, conn)
    monkeypatch.setattr(rk2, "_post", lambda t1, t2: pytest.fail("cache miss"))
    assert rk2.score("q", ["b", "a"]) == [0.5, 0.5] and calls == [2] and rk2.cached == 2
