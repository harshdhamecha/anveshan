"""One fixed question and its captions, for the check that RAG still sends exactly what it sent in Stage 7a."""

from anveshan.tools.search import SearchHitOut

QUESTION = "when guy knocks shelvs"
DURATION = 48.07
HITS = [SearchHitOut(handle="E1", event_key="a", video_id="Vandalism036_x264", start_s=18, end_s=26, phase="early",
                     text="a man pushes over a rack", objects=["rack", "shelf"], anomaly=True, n_repeats=2,
                     similarity=0.8, rerank_score=0.9),
        SearchHitOut(handle="E2", event_key="b", video_id="Vandalism036_x264", start_s=6, end_s=14, phase="late",
                     text="a man walks in", objects=[], anomaly=False, n_repeats=0, similarity=0.7, rerank_score=0.2)]


def what_rag_sends(rag) -> dict:
    from anveshan.agent.answer import answer_schema

    return {"answer_schema": answer_schema(), "prompt_sha256": rag.prompt.sha256,
            "messages": [[m.type, m.content] for m in rag.messages(QUESTION, HITS, DURATION)]}
