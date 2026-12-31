"""Stage 7a Parts B and C: the answer format, RAG with a fake model, and the harness. No live models."""

import asyncio
import datetime
import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from anveshan.agent import rag as R
from anveshan.agent.answer import InvalidAnswer, answer_schema, parse_answer
from anveshan.config import load_settings
from anveshan.eval import harness as H
from anveshan.eval import langsmith_traces as L
from anveshan.eval import metrics as M
from anveshan.tools.context import ToolContext, VideoInfo
from anveshan.tools.errors import InfraError
from anveshan.tools.search import SearchHitOut, SearchResult

S = load_settings()
VIDEO = "Vandalism036_x264"


def reply(**kw):
    return {"reason": "r", "evidence": ["E1"], "kind": "time", "start_s": 18.0, "end_s": 26.0, "value": None} | kw


NOT_FOUND = reply(kind="not_found", start_s=None, end_s=None, evidence=[])

# ---------------------------------------------------------------- answer format


def parse(**kw):
    return parse_answer(reply(**kw), duration_s=48.07, handles={"E1", "E2"})


def test_good_answers():
    assert parse().start_s == 18
    assert parse(kind="yes_no", start_s=None, end_s=None, value="no").value == "no"
    assert parse(end_s=48.1).end_s == 48.1  # the model was told "48.1 s long"


@pytest.mark.parametrize(("kw", "message"), [
    ({"end_s": 60}, "after the end of the video"),
    ({"start_s": -1}, "0 or more"),
    ({"start_s": 30}, "before end_s"),
    ({"start_s": 26}, "before end_s"),
    ({"evidence": ["E9"]}, "unknown captions"),
    ({"end_s": None}, "needs both"),
    ({"value": "yes"}, "must not have value"),
    ({"kind": "not_found"}, "must not have start_s"),
    ({"kind": "yes_no", "start_s": None, "end_s": None}, "needs value"),
    ({"kind": "maybe"}, "kind"),
])
def test_bad_answers_say_what_is_wrong(kw, message):
    with pytest.raises(InvalidAnswer, match=message):
        parse(**kw)


def test_no_json_is_invalid():
    with pytest.raises(InvalidAnswer, match="JSON"):
        parse_answer(None, duration_s=10, handles=set())


def test_schema_asks_for_the_reason_before_the_answer():
    names = list(answer_schema()["properties"])
    assert names.index("reason") < names.index("kind") < names.index("start_s")


# ---------------------------------------------------------------- RAG


class FakeModel:
    """Stands in for a chat model: gives the replies in turn and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def with_structured_output(self, schema, **kw):
        def call(msgs):
            self.sent.append(msgs)
            r = self.replies.pop(0)
            if isinstance(r, Exception):
                raise r
            raw = AIMessage(json.dumps(r) if r else "", response_metadata={"finish_reason": "STOP"},
                            usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100})
            return {"raw": raw, "parsed": r, "parsing_error": None}

        return RunnableLambda(call)


@pytest.fixture
def ctx(monkeypatch):
    async def fake_search(ctx, a):
        hit = SearchHitOut(handle="E1", event_key="k", video_id=VIDEO, start_s=18, end_s=26, phase="early",
                           text="a man pushes over a rack", objects=[], anomaly=False, n_repeats=0, similarity=0.8,
                           rerank_score=0.9)
        return SearchResult(query=a.query, video_id=VIDEO, after=None, before=None, k=5, notes=[], show_score=False,
                            hits=[hit])

    monkeypatch.setattr(R, "search_events", fake_search)
    c = ToolContext(S, None, "dev", "gemini", VIDEO)
    c._videos[VIDEO] = VideoInfo(VIDEO, "dev", "Vandalism", 48.07)
    return c


def ask(model, ctx, question="when guy knocks shelvs"):
    return asyncio.run(R.Rag(S, "gemini", model)(question, ctx))


def test_a_good_answer(ctx):
    out = ask(FakeModel(reply()), ctx)
    assert (out.answer.start_s, out.trace["retries"], out.trace["tokens_in"]) == (18, 0, 1000)
    g = S.captioning.gemini
    assert out.trace["cost_usd"] == pytest.approx((1000 * g.price_input_per_mtok + 100 * g.price_output_per_mtok) / 1e6)


def test_one_retry_says_what_was_wrong(ctx):
    model = FakeModel(reply(end_s=99), reply())
    out = ask(model, ctx)
    assert out.answer.end_s == 26 and out.trace["retries"] == 1 and out.trace["tokens_out"] == 200
    assert "after the end of the video" in model.sent[1][-1].content


def test_two_bad_replies_give_no_answer(ctx):
    out = ask(FakeModel(reply(end_s=99), None), ctx)
    assert out.answer is None and [bool(c["error"]) for c in out.trace["calls"]] == [True, True]


def test_the_model_sees_the_question_and_captions_but_not_the_video_id(ctx):
    model = FakeModel(reply())
    ask(model, ctx)
    text = "\n".join(m.content for m in model.sent[0])
    assert "when guy knocks shelvs" in text and "18.0–26.0 s (early)" in text and "48.1 s long" in text
    assert "vandalism" not in text.lower()  # the id and the category name the crime


def test_a_server_error_is_an_infra_error(ctx):
    with pytest.raises(InfraError):
        ask(FakeModel(ConnectionError("down")), ctx)


# ---------------------------------------------------------------- harness


def q(i, type_="find", wording="easy", video=VIDEO, answer=None):
    level = {"find": 1, "never": 3}[type_]
    answer = answer or ({"kind": "time", "spans": [[18.2, 25.2]]} if type_ == "find" else {"kind": "not_found"})
    return {"id": f"q{i}", "event_id": f"e{i}", "video": video, "level": level, "type": type_, "wording": wording,
            "question": f"question {i}", "answer": answer}


def test_the_test_split_is_refused():
    with pytest.raises(SystemExit, match="Stage 8"):
        H.load_questions(S, "test")


def test_limit_covers_every_type_and_wording():
    _, qs = H.load_questions(S, "dev")
    got = H.select(qs, limit=20)
    assert len(got) == len({x["id"] for x in got}) == 20
    assert {(x["type"], x.get("wording")) for x in got} == {(x["type"], x.get("wording")) for x in qs}
    assert got == H.select(qs, limit=20)


def test_a_reranker_that_is_down_stops_the_run(monkeypatch):
    from anveshan.index.rerank import Reranker, RerankerUnavailable

    def down(*a):
        raise RerankerUnavailable("no server")

    monkeypatch.setattr(Reranker, "_post", down)
    with pytest.raises(SystemExit, match="serve.sh reranker"):
        H.check_reranker(S)


class FakeWorkers:
    def __init__(self):
        self.free = asyncio.Queue()
        self.free.put_nowait("res")

    def context(self, res, video):
        return video


def test_infra_failures_are_not_scored_and_everything_is_on_disk(tmp_path):
    seen = []

    async def system(question, ctx):
        seen.append((question, ctx))
        if question == "question 2":
            raise InfraError("server down")
        a = parse_answer(reply() if question == "question 1" else NOT_FOUND, duration_s=50, handles={"E1"})
        return R.Outcome(a, {"question": question, "hits": [], "tokens_in": 1, "tokens_out": 1, "tokens_thinking": 0, "cost_usd": 0.001,
                             "latency_s": 0.1, "retries": 0})

    qs = [q(1), q(2), q(3, "never")]
    traces = L.LangSmithTraces(S, None, {"system": "rag"}, set())

    async def go():
        return await H.run_questions(qs, system, FakeWorkers(), traces, tmp_path, 0.5)

    scores, failures = asyncio.run(go())
    assert [(x.id, x.correct) for x in scores] == [("q1", True), ("q3", True)]
    assert [f["id"] for f in failures] == ["q2"]
    assert seen[0] == ("question 1", VIDEO)  # a system gets the text and its context, nothing else
    rows = [json.loads(x) for x in (tmp_path / "traces.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["q1", "q3"] and rows[0]["langsmith_run_id"] is None
    answers = [json.loads(x) for x in (tmp_path / "answers.jsonl").read_text().splitlines()]
    md = H.summary_md("t", M.summarise(scores, [0.5]), 3, failures, answers, [0.5], traces.finish())
    assert "INCOMPLETE: 1 of 3" in md


def test_a_bug_stops_the_run(tmp_path):
    async def system(question, ctx):
        raise KeyError("bug")

    async def go():
        await H.run_questions([q(1)], system, FakeWorkers(), L.LangSmithTraces(S, None, {"system": "rag"}, set()),
                              tmp_path, 0.5)

    with pytest.raises(ExceptionGroup):
        asyncio.run(go())


# ---------------------------------------------------------------- LangSmith limits


def test_only_this_months_sent_traces_count(tmp_path):
    now = datetime.datetime.now(datetime.UTC).isoformat()
    rows = [{"at": now, "langsmith_run_id": "a"}, {"at": now, "langsmith_run_id": None},
            {"at": "2020-01-01T00:00:00+00:00", "langsmith_run_id": "b"}]
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "answers.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert L.sent_this_month(tmp_path) == 1


def test_when_not_all_fit_the_same_questions_are_traced():
    ids = [f"q{i}" for i in range(50)]
    small, big = L.pick_traced(ids, 5), L.pick_traced(ids[::-1], 20)
    assert len(small) == 5 and small < big
    assert L.pick_traced(ids, -3) == set() and L.pick_traced(ids, 99) == set(ids)


def test_a_missing_key_is_reported():
    s = S.model_copy(update={"langsmith_api_key": None})
    with pytest.raises(L.LangSmithUnavailable, match="LANGSMITH_API_KEY"):
        L.LangSmithTraces.connect(s, {"system": "rag"}, set())


# ---------------------------------------------------------------- tuning: groups, failure checks, comparison


def test_tuning_and_check_videos_are_separate_and_cover_dev():
    _, qs = H.load_questions(S, "dev")
    tune, check = H.group_videos(S, "tuning"), H.group_videos(S, "check")
    assert not set(tune) & set(check) and set(tune) | set(check) == {x["video"] for x in qs}


HITS = [{"handle": "E1", "start_s": 18.0, "end_s": 26.0}, {"handle": "E2", "start_s": 0.0, "end_s": 8.0}]


@pytest.mark.parametrize(("answer", "hits", "correct", "why"), [
    (reply(), HITS, True, "correct"),
    (NOT_FOUND, HITS, False, "shown, refused"),
    (reply(start_s=0, end_s=3), HITS, False, "shown, wrong time"),
    (None, HITS, False, "shown, other"),
    (NOT_FOUND, HITS[1:], False, "not shown"),
])
def test_why_a_time_question_failed(answer, hits, correct, why):
    assert M.failure(q(1), answer, hits, correct) == why


def test_iou_of_the_cited_windows():
    assert M.cited_windows_iou(q(1), reply(start_s=18, end_s=20), HITS) == pytest.approx(0.875)
    assert M.cited_windows_iou(q(1), reply(evidence=[]), HITS) is None
    assert M.cited_windows_iou(q(1), NOT_FOUND, HITS) is None


def test_checks_in_the_summary():
    a = {"id": "q1", "answer": reply(start_s=18, end_s=20), "hits": HITS, "correct": False, "iou": 1.8 / 7.2}
    text = "\n".join(H.checks_md([q(1)], [a], 0.5))
    assert "| find | 0 | 0 | 0 | 1 | 0 |" in text and "Whole windows are better" in text


def test_compare_runs_pairs_questions():
    from anveshan.eval.compare_runs import compare

    qs = [q(i, video=f"v{i % 4}") for i in range(12)]
    a = {x["id"]: M.score(x, NOT_FOUND, 0.5) for x in qs}
    b = {x["id"]: M.score(x, reply(), 0.5) for x in qs}
    rows = {r["measure"]: r for r in compare(a, b, main_iou=0.5, n_boot=200, seed=1)}
    r = rows["find, IoU >= 0.5"]
    assert (r["a"], r["b"], r["diff"], r["low"], r["up"], r["down"]) == (0, 1, 1, 1, 12, 0)
    assert rows["levels 1-2, wrongful refusals"]["diff"] == -1


# ---------------------------------------------------------------- caption order


def with_order(order, version):
    return S.model_copy(update={"rag": S.rag.model_copy(update={"caption_order": order, "prompt_version": version})})


def test_time_order_sorts_the_captions_and_keeps_handle_and_rank():
    from anveshan.tools.search import SearchHitOut

    def hit(n, start, phase):
        return SearchHitOut.model_construct(handle=f"E{n}", start_s=start, end_s=start + 8, phase=phase, text=f"text{n}",
                                            objects=[], anomaly=False, n_repeats=1)

    hits = [hit(1, 18.0, "early"), hit(2, 6.0, "late"), hit(3, 6.0, "early")]

    def lines(order, version):
        rag = R.Rag(with_order(order, version), "gemini", FakeModel())
        text = rag.messages("q", hits, 60.0)[1].content
        return [x for x in text.splitlines() if "text" in x]

    timed, ranked = lines("time", 4), lines("match", 2)
    assert [x[x.index("text"):][:5] for x in timed] == ["text3", "text2", "text1"]
    assert [x[-9:] for x in timed] == ["(match 3)", "(match 2)", "(match 1)"]
    assert all(f"E{n}" in x for n, x in zip((3, 2, 1), timed, strict=True))
    assert sorted(x[:-10] for x in timed) == sorted(ranked)


@pytest.mark.parametrize(("order", "version"), [("time", 2), ("match", 4)])
def test_a_prompt_for_the_other_order_is_refused(order, version):
    with pytest.raises(ValueError, match="caption order"):
        R.Rag(with_order(order, version), "gemini", FakeModel())


def test_a_thinking_level_replaces_the_budget(monkeypatch):
    from anveshan.agent import models

    s = H.with_thinking(S, "gemini", "medium")
    monkeypatch.setattr(models, "_gemini_key", lambda s: "x")
    llm = models.make_planner(s, "gemini", max_tokens=100)
    assert (llm.thinking_level, llm.thinking_budget) == ("medium", None)
    assert S.models.planner["gemini"].thinking_budget == 0  # the settings themselves are untouched
    with pytest.raises(ValueError, match="only one"):
        type(S.models.planner["gemini"])(provider="gemini", model="m", thinking_budget=0, thinking_level="low")


def test_a_thinking_level_sets_the_reasoning_effort_of_llama_cpp():
    from anveshan.agent.models import _extras

    s = H.with_thinking(S, "gpt_oss", "medium")
    assert _extras(s.models.planner["gpt_oss"])["reasoning_effort"] == "medium"
    assert _extras(S.models.planner["gpt_oss"])["reasoning_effort"] == "low"
    with pytest.raises(SystemExit, match="not sonnet"):
        H.with_thinking(S, "sonnet", "high")


def test_the_main_planner_must_exist():
    with pytest.raises(ValueError, match="main_planner"):
        type(S.models)(planner=S.models.planner, main_planner="nobody")


def test_the_local_planner_is_free_and_survives_a_cut_off_reply(ctx):
    from anveshan.agent.models import make_planner, planner_cost_usd, structured

    llm = make_planner(S, "qwen", max_tokens=16384)
    assert llm.max_tokens == S.models.planner["qwen"].max_tokens and planner_cost_usd(S, "qwen", 1000, 100) == 0

    class Local:
        def bind(self, extra_body):
            assert len(extra_body["structured_outputs"]["json"]["anyOf"]) == 3
            replies = iter(['{"reason": "cut   ', json.dumps(reply())])
            return RunnableLambda(lambda msgs: AIMessage(next(replies)))

    assert structured(S, "qwen", Local()).invoke("q")["parsed"] is None
    out = asyncio.run(R.Rag(S, "qwen", Local())("q", ctx))
    assert out.answer.start_s == 18 and out.trace["retries"] == 1 and out.trace["cost_usd"] == 0


@pytest.mark.parametrize("name", ["qwen35", "gemma4"])
def test_local_planners_send_their_sampling_and_no_thinking(name):
    from anveshan.agent.models import structured

    sent = {}

    class Local:
        def bind(self, extra_body):
            sent.update(extra_body)
            return RunnableLambda(lambda msgs: AIMessage(json.dumps(reply())))

    assert structured(S, name, Local()).invoke("q")["parsed"] == reply()
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert {k: sent.get(k) for k in S.models.planner[name].sampling} == S.models.planner[name].sampling


def test_saved_captions_replace_the_search(ctx, monkeypatch, tmp_path):
    first = ask(FakeModel(reply()), ctx).trace
    (tmp_path / "manifest.json").write_text(json.dumps({"captions": "t", "config": {"rag": {"k": 10}}}))
    (tmp_path / "traces.jsonl").write_text(json.dumps({"id": "q1", "hits": first["hits"]}) + "\n")
    question = {"id": "q1", "video": VIDEO, "question": "when guy knocks shelvs"}
    hits = H.saved_hits(tmp_path, [question], tag="t", k=10)

    async def no_search(ctx, a):
        raise AssertionError("searched")

    monkeypatch.setattr(R, "search_events", no_search)
    out = asyncio.run(R.Rag(S, "gemini", FakeModel(reply()), saved_hits=hits)(question["question"], ctx))
    assert out.trace["messages"] == first["messages"]
    with pytest.raises(SystemExit, match="top 10"):
        H.saved_hits(tmp_path, [question], tag="t", k=5)
    with pytest.raises(SystemExit, match="no captions for 1"):
        H.saved_hits(tmp_path, [question, {**question, "id": "q2"}], tag="t", k=10)


def test_the_strict_format_has_only_the_fields_of_each_kind():
    from anveshan.agent.answer import strict_answer_schema

    fields = {v["properties"]["kind"]["const"]: v["required"][3:] for v in strict_answer_schema()["anyOf"]}
    assert fields == {"time": ["start_s", "end_s"], "yes_no": ["value"], "not_found": []}


# ---------------------------------------------------------------- Claude Code as the planner


def test_claude_code_starts_clean_and_never_uses_an_api_key(ctx, monkeypatch):
    from anveshan.agent import claude_code as C
    from anveshan.agent.models import make_planner

    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("CLAUDECODE", "1")
    assert not [k for k in C.clean_env() if k.startswith(("ANTHROPIC", "CLAUDE"))]
    calls = []

    async def run(*args, stdin="", timeout_s):
        calls.append((args, stdin))
        good = len(calls) == 2
        return 0, json.dumps({"structured_output": reply(**({} if good else {"end_s": 99})), "stop_reason": "tool_use",
                              "modelUsage": {S.models.planner["sonnet"].model: {}},
                              "usage": {"input_tokens": 2, "cache_creation_input_tokens": 1000, "output_tokens": 50}}), ""

    monkeypatch.setattr(C, "_run", run)
    out = asyncio.run(R.Rag(S, "sonnet", make_planner(S, "sonnet", max_tokens=1))("when guy knocks shelvs", ctx))
    assert out.answer.end_s == 26 and out.trace["tokens_in"] == 2004 and out.trace["cost_usd"] == 0
    args, retry = calls[1]
    assert args[args.index("--tools") + 1] == "" and "--safe-mode" in args
    assert "when guy knocks shelvs" in retry and "Your earlier answer:" in retry and "not valid" in retry


def test_claude_code_failures_are_infra_errors():
    from anveshan.agent.models import make_planner
    from anveshan.caption.clients import ModelUnavailable

    llm = make_planner(S, "sonnet", max_tokens=1)
    with pytest.raises(ModelUnavailable, match="usage limit"):
        llm.read(1, json.dumps({"is_error": True, "result": "usage limit reached"}), "")
    with pytest.raises(ModelUnavailable, match="expected only"):
        llm.read(0, json.dumps({"modelUsage": {"claude-other": {}}, "structured_output": {}}), "")


def test_only_gemmas_yes_no_questions_must_get_yes_or_no(ctx):
    from anveshan.agent.answer import asks_yes_no, strict_answer_schema
    from anveshan.agent.models import only_yes_no

    assert strict_answer_schema(yes_no_only=True)["properties"]["value"] == {"enum": ["yes", "no"]}
    assert all(map(asks_yes_no, ("Did he run?", "was there a fire", "anything bad happen here", "  is it a robbery")))
    assert not any(map(asks_yes_no, ("When did he run?", "wehn was it", "What is next", "Island in view when?")))
    assert only_yes_no(S, "gemma4", "Did he run?") and not only_yes_no(S, "gemma4", "When did he run?")
    assert not any(only_yes_no(S, p, "Did he run?") for p in ("gemini", "sonnet", "qwen"))
    sent = []

    class Local:
        def bind(self, extra_body):
            def answer(msgs):
                sent.append(extra_body["structured_outputs"]["json"])
                return AIMessage(json.dumps(reply()))
            return RunnableLambda(answer)

    rag = R.Rag(S, "gemma4", Local())
    asyncio.run(rag("When did he run?", ctx))
    asyncio.run(rag("Did he run?", ctx))
    assert "anyOf" in sent[0] and sent[1]["properties"]["kind"] == {"const": "yes_no"}


def test_every_dev_question_is_sorted_by_its_first_word():
    from anveshan.agent.answer import asks_yes_no

    questions = json.loads(S.eval.harness.questions["dev"].read_text())["questions"]
    assert [q["id"] for q in questions if asks_yes_no(q["question"]) != (q["answer"]["kind"] == "yes_no")] == []


def test_a_planner_with_its_own_prices_is_not_charged_as_the_caption_model():
    from anveshan.agent.models import planner_cost_usd

    p, g = S.models.planner["flash_lite"], S.captioning.gemini
    assert planner_cost_usd(S, "flash_lite", 1_000_000, 0) == p.price_input_per_mtok
    assert planner_cost_usd(S, "flash_lite", 0, 1_000_000) == p.price_output_per_mtok
    assert planner_cost_usd(S, "gemini", 1_000_000, 0) == g.price_input_per_mtok
    with pytest.raises(ValueError, match="both prices"):
        type(p)(provider="gemini", model="m", price_input_per_mtok=1.0)
    unpriced = S.model_copy(deep=True)
    unpriced.models.planner["flash_lite"] = type(p)(provider="gemini", model=p.model)
    with pytest.raises(ValueError, match="no prices"):
        planner_cost_usd(unpriced, "flash_lite", 1, 1)
