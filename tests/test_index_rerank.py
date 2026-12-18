"""Stage 4 reranking (anveshan.index.rerank): prompt format applied once, ordering, cache, search integration."""

import pytest

from anveshan.config import RerankModelSettings
from anveshan.index import rerank as RR
from anveshan.index.search import Hit, collapse_hits

QWEN = RerankModelSettings(name="q", base_url="http://127.0.0.1:9/v1", format="qwen3", instruction="INSTR")
PLAIN = RerankModelSettings(name="b", base_url="http://127.0.0.1:9/v1", format="plain")


def test_qwen3_format_wraps_each_side_exactly_once():
    t1, t2 = RR.format_pair(QWEN, "a man runs", ["doc one", "doc two"])
    assert t1.count("<|im_start|>system") == 1 and t1.count("<Instruct>: INSTR") == 1
    assert t1.endswith("<Query>: a man runs\n")
    assert t2 == [f"<Document>: doc one{RR.QWEN3_SUFFIX}", f"<Document>: doc two{RR.QWEN3_SUFFIX}"]
    assert "<Document>" not in t1 and all("<Query>" not in d for d in t2)
    # an instruction override replaces the configured one, still once
    t1b, _ = RR.format_pair(QWEN, "q", ["d"], instruction="OTHER")
    assert "OTHER" in t1b and "INSTR" not in t1b


def test_plain_format_is_untouched():
    assert RR.format_pair(PLAIN, "q", ["d1", "d2"]) == ("q", ["d1", "d2"])


def test_qwen3_needs_an_instruction():
    with pytest.raises(ValueError, match="needs an instruction"):
        RerankModelSettings(name="q", base_url="u", format="qwen3")


def hit(key, score, group):
    return Hit(key, "v", 0, 0.0, 8.0, key, score, group)


def test_rerank_hits_reorders_only_the_top_n():
    hits = [hit("a", 0.9, "A"), hit("b", 0.8, "B"), hit("c", 0.7, "C"), hit("d", 0.6, "D")]
    out = RR.rerank_hits(hits, [0.1, 0.9, 0.5], 3)
    assert [h.event_key for h in out] == ["b", "c", "a", "d"]
    assert [h.rerank_score for h in out] == [0.9, 0.5, 0.1, None]
    assert out[0].score == 0.8  # the vector score is kept


def test_rerank_then_collapse_returns_k_groups():
    # b and c are repeats (group B); after reranking they lead, but collapse shows group B once
    hits = [hit("a", 0.9, "A"), hit("b", 0.8, "B"), hit("c", 0.7, "B"), hit("d", 0.6, "D")]
    out = collapse_hits(RR.rerank_hits(hits, [0.1, 0.9, 0.8, 0.2], 4), 3)
    assert [h.event_key for h in out] == ["b", "d", "a"]


def test_score_sends_each_distinct_text_once(monkeypatch):
    rk = RR.Reranker("m", PLAIN)
    sent = []

    def fake_post(t1, t2):
        sent.append(list(t2))
        return [float(len(d)) for d in t2]

    monkeypatch.setattr(rk, "_post", fake_post)
    assert rk.score("q", ["aa", "b", "aa"]) == [2.0, 1.0, 2.0]
    assert sent == [["aa", "b"]] and rk.calls == 2


def test_unreachable_server_fails_clearly():
    with pytest.raises(RR.RerankerUnavailable, match="no server at .*--no-rerank"):
        RR.Reranker("m", PLAIN).score("q", ["d"])


def test_default_reranker_follows_config_and_flags():
    from anveshan.config import load_settings

    s = load_settings()
    on = s.model_copy(update={"index": s.index.model_copy(update={"rerank": s.index.rerank.model_copy(
        update={"enabled": True})})})
    off = s.model_copy(update={"index": s.index.model_copy(update={"rerank": s.index.rerank.model_copy(
        update={"enabled": False})})})
    assert RR.default_reranker(on, None, None) is not None
    assert RR.default_reranker(on, None, False) is None
    assert RR.default_reranker(off, None, None) is None
    assert RR.default_reranker(off, None, True) is not None
