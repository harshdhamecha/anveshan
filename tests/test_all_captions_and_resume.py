"""Stage 7b Parts A and B: RAG is unchanged, the all-captions baseline, --resume and the spending stop."""

import asyncio
import json
from pathlib import Path

import pytest

from anveshan.agent import models
from anveshan.agent.all_captions import AllCaptions
from anveshan.agent.rag import Rag
from anveshan.eval import harness as H
from anveshan.eval import langsmith_traces as L
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError
from tests.rag_fixture import what_rag_sends
from tests.test_index_db import EMB, S_
from tests.test_rag import NOT_FOUND, FakeModel, S, q, reply
from tests.test_tools_db import conn  # noqa: F401 - fixture


def test_rag_sends_exactly_what_it_sent_in_stage_7a():
    want = json.loads((Path(__file__).with_name("snapshots") / "rag_v2_request.json").read_text())
    assert S.rag.prompt_version == 2
    assert what_rag_sends(Rag(S, "gemini", FakeModel())) == want


# ---------------------------------------------------------------- all captions


def test_all_captions_sends_every_event_once_in_time_order(conn):  # noqa: F811
    model = FakeModel(reply(evidence=["E1"], start_s=0, end_s=8))
    ctx = ToolContext(S_, conn, "dev", "gemini", "vidA", embedder=EMB["fake-a"])
    out = asyncio.run(AllCaptions(S_, "gemini", model)("who opens the door", ctx))
    text = model.sent[0][1].content
    lines = [x for x in text.splitlines() if x.startswith("E")]
    # 5 of the 7 events: window 1's repeat is folded in, the gated-out dog is left out
    assert [x.split()[0] for x in lines] == ["E1", "E2", "E3", "E4", "E5"] == [h["handle"] for h in out.trace["hits"]]
    starts = [h["start_s"] for h in out.trace["hits"]]
    assert starts == sorted(starts) and "(+1 repeat)" in text and "dog" not in text
    assert "not captioned" not in text and "vidA" not in text  # no gaps shown, no id
    assert out.answer.end_s == 8 and out.trace["cost_usd"] > 0


def test_a_video_with_too_many_captions_stops_the_run(conn):  # noqa: F811
    s = S_.model_copy(update={"all_captions": S_.all_captions.model_copy(update={"max_caption_tokens": 20})})
    ctx = ToolContext(s, conn, "dev", "gemini", "vidA", embedder=EMB["fake-a"])
    with pytest.raises(ValueError, match="max_caption_tokens"):
        asyncio.run(AllCaptions(s, "gemini", FakeModel())("q", ctx))


# ---------------------------------------------------------------- the harness


class Workers:
    def __init__(self, s, vision, split, n):
        self.free = asyncio.Queue()
        self.free.put_nowait("res")

    def context(self, res, video):
        return video

    def close(self):
        pass


class System:
    """Answers in turn; `fail` questions hit a dead server. Each answer costs $0.5."""

    prompt = AllCaptions(S, "gemini", FakeModel()).prompt

    def __init__(self):
        self.asked, self.fail = [], set()

    async def __call__(self, question, ctx):
        self.asked.append(question)
        if question in self.fail:
            raise InfraError("server down")
        from anveshan.agent.answer import parse_answer

        return H.Outcome(parse_answer(NOT_FOUND, duration_s=50, handles=set()),
                         {"question": question, "hits": [], "tokens_in": 1, "tokens_out": 1, "tokens_thinking": 0,
                          "cost_usd": 0.5, "latency_s": 0.1, "retries": 0})


@pytest.fixture
def run(monkeypatch, tmp_path):
    system, questions, settings = System(), tmp_path / "questions.json", {}
    questions.write_text("v1")
    qs = [q(i, "never") for i in range(1, 6)]

    async def ok(s, name):
        return {"model": "fake"}

    def load():
        harness = S.eval.harness.model_copy(update={"max_run_usd": 100.0, **settings})
        return S.model_copy(update={"eval": S.eval.model_copy(update={"harness": harness}),
                                    "paths": S.paths.model_copy(update={"runs": tmp_path / "runs"})})

    monkeypatch.setattr(H, "load_settings", load)
    monkeypatch.setattr(H, "load_questions", lambda s, split: (questions, qs))
    monkeypatch.setattr(H, "make_system", lambda *a: system)
    monkeypatch.setattr(H, "Workers", Workers)
    monkeypatch.setattr(models, "check_planner", ok)

    def go(*args):
        system.asked.clear()
        code = H.main([*args, "--no-langsmith"])
        return code, next((tmp_path / "runs").glob("**/manifest.json")).parent

    go.system, go.settings, go.questions = system, settings, questions
    return go


START = ("--system", "all_captions", "--vision", "gemini")


def test_resume_runs_only_what_is_missing(run):
    run.system.fail = {"question 2", "question 4"}
    code, folder = run(*START)
    assert code == 1 and "INCOMPLETE: 2 of 5" in (folder / "summary.md").read_text()
    with (folder / "answers.jsonl").open("a") as f:
        f.write('{"id": "q2", "ans')  # the computer went down while writing
    run.system.fail = set()
    code, same = run("--resume", str(folder))
    assert (code, same) == (0, folder) and sorted(run.system.asked) == ["question 2", "question 4"]
    text = (folder / "summary.md").read_text()
    assert "INCOMPLETE" not in text and "| 3 | never | all | 5 |" in text  # scores cover both parts
    assert len(H.read_jsonl(folder / "answers.jsonl")) == 5
    assert json.loads((folder / "manifest.json").read_text())["resumed"][0]["questions_left"] == 2


def test_the_spending_stop_and_going_on_after_it(run):
    run.settings["max_run_usd"] = 1.0
    code, folder = run(*START)
    assert code == 1 and len(run.system.asked) == 2  # $0.5 each
    assert "3 were not started: the run stopped at eval.harness.max_run_usd" in (folder / "summary.md").read_text()
    run.settings["max_run_usd"] = 5.0  # a limit, not something an answer depends on
    assert run("--resume", str(folder))[0] == 0 and len(run.system.asked) == 3


def test_resume_refuses_a_changed_config_or_question_file(run):
    run.settings["max_run_usd"] = 1.0
    _, folder = run(*START)
    run.settings["main_iou"] = 0.7
    with pytest.raises(SystemExit, match="changed since it started: config.harness"):
        run("--resume", str(folder))
    del run.settings["main_iou"]
    run.questions.write_text("v2")
    with pytest.raises(SystemExit, match="changed since it started: questions"):
        run("--resume", str(folder))
    with pytest.raises(SystemExit):
        run("--resume", str(folder), "--limit", "3")  # the run's own options count


def test_a_changed_prompt_is_seen():
    now = H.depends_on(S, "rag", "gemini", Rag(S, "gemini", FakeModel()), Path(__file__))
    other = {**now, "prompt": {**now["prompt"], "sha256": "x"}}
    assert H.changed_since(now, now) == [] and H.changed_since(other, now) == ["prompt"]


def test_money_spent_before_a_failure_counts(tmp_path):
    async def system(question, ctx):
        e = InfraError("down")
        e.cost_usd = 2.0
        raise e

    async def go():
        return await H.run_questions([q(1), q(2)], system, Workers(None, None, None, 1),
                                     L.LangSmithTraces(S, None, {"system": "rag"}, set()), tmp_path, 0.5, max_usd=1.0)

    assert [f["id"] for f in asyncio.run(go())[1]] == ["q1"]
