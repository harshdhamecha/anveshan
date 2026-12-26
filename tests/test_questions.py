"""Question set (anveshan.eval.questions): pairs, sampling, drop rules, balance. No test calls the real API."""

import json
import random
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from anveshan.config import load_settings
from anveshan.eval import questions as q
from anveshan.eval.judge import JudgeCache

S = load_settings()
CFG = S.eval.questions


def ev(idx, start, end, sentence=None, video="V1", category="Shop"):
    return q.Event(video, category, idx, start, end, sentence or f"in {video} the man in the red coat does thing number {idx} near the door")


def fake_events(n_videos=6, n_events=8):
    return {f"V{v}": [ev(i, i * 10, i * 10 + 5, video=f"V{v}", category=f"C{v % 2}") for i in range(n_events)]
            for v in range(n_videos)}


class FakeClient:
    """Writer: quotes 'thing number N' of each event, in the form asked for. Checker: finds those events."""

    def __init__(self, check=None, write=None):
        self.messages, self.calls, self.check, self.write = self, [], check, write

    def create(self, **kw):
        user, system = kw["messages"][0]["content"], kw["system"][0]["text"]
        self.calls.append(user)
        if user.startswith("TYPE:"):
            out = (self.check or self.matching)(user)
        else:
            out = {"question": (self.write or self.writing)(user, system)}
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(out))], stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                                  cache_creation_input_tokens=0))

    @staticmethod
    def writing(user, system):
        kind, n = user.split(" | ")[0], re.findall(r"thing number (\d+)", user.split("\n")[0])
        q = {"find": "When is thing {0}", "next": "What happens after thing {0}",
             "order": "Was thing {0} before thing {1}"}[kind].format(*n)
        return q + "?" if "hurr" in system else q + " with many more words" * (1 if "casual" in system else 3) + "?"

    @staticmethod
    def matching(user):
        asked = re.findall(r"thing (\d+)", re.search(r"^REWRITE: (.*)$", user, re.MULTILINE).group(1))
        listed = {n: int(i) for i, n in re.findall(r"^(\d+)\. .*thing number (\d+)", user, re.MULTILINE)}
        never = "TYPE: never" in user
        hits = [[listed[n]] if n in listed and not never else [] for n in asked] + [[]]
        return {"same_meaning": True, "matches_a": hits[0], "matches_b": hits[1], "reason": "x"}


def askers(client, cache=None):
    def make(name, output):
        return q.Asker(name, 1, output, S.judge.model(CFG.rewrite_model), S, client, cache)

    return q.Askers({w: make(w, q.Rewrite) for w in q.STYLE}, make("check", q.Check))


def check(same=True, a=(), b=()):
    return lambda user: {"same_meaning": same, "matches_a": list(a), "matches_b": list(b), "reason": "x"}


def test_pairs_skip_overlaps_and_keep_ties():
    a, b, c, d = ev(0, 0, 5), ev(1, 4, 8), ev(2, 8, 9), ev(3, 8, 12)
    pairs = q.next_pairs([a, b, c, d])
    assert pairs == [(b, (c, d))]  # a-b overlap; touching is fine; c and d start together


def test_events_are_sorted_and_bad_entries_left_out():
    uca = {"V": {"duration": 20, "timestamps": [[5, 9], [1, 2], [3, 3]], "sentences": ['Says "hi" .', " x ", "y"]}}
    assert [(e.idx, e.sentence) for e in q.events_by_video(uca, {"V": "Shop"})["V"]] == [(1, "x"), (0, "Says 'hi'")]


def test_in_turn_takes_every_video_before_repeating():
    out = q.in_turn({"a": list("aaaa"), "b": list("bb"), "c": ["c"]}, random.Random(0))
    assert set(out[:3]) == {"a", "b", "c"} and set(out[3:5]) == {"a", "b"} and out[5:] == ["a", "a"]


@pytest.mark.parametrize("kind", ["never_same", "never_other"])
def test_never_borrows_from_the_right_place_and_once(kind):
    evs = fake_events()
    cands = list(q.never_candidates(kind, evs, random.Random(0)))
    assert cands and len({(c.a.video, c.a.idx) for c in cands}) == len(cands)
    for c in cands:
        assert c.a.video != c.video
        assert (c.a.category == evs[c.video][0].category) == (kind == "never_same")


def gappy_events(n_videos=6, n_events=9):
    """Gaps alternate between 1 s (used by next) and 5 s (used by order)."""
    out = {}
    for v in range(n_videos):
        t, evs = 0, []
        for i in range(n_events):
            evs.append(ev(i, t, t + 4, video=f"V{v}", category=f"C{v % 2}"))
            t += 5 if i % 2 == 0 else 9
        out[f"V{v}"] = evs
    return out


def test_generate_sizes_balance_unique_pairs_and_repeatable():
    sizes = {"find": 10, "next": 8, "order_yes": 4, "order_no": 4, "never_same": 3, "never_other": 3}
    evs = gappy_events()
    runs = [q.generate(evs, sizes, CFG, askers(FakeClient()), 4) for _ in range(2)]
    items = [[i for r in kept for i in q.to_items(r, "dev", evs[r.cand.video])] for kept, _, _ in runs]
    assert items[0] == items[1]
    kept, dropped, short = runs[0]
    assert Counter(r.cand.kind for r in kept) == sizes and not dropped and not short
    assert len({i["id"] for i in items[0]}) == len(items[0]) == 3 * sum(sizes.values())
    assert all(n == 3 for n in Counter(i["event_id"] for i in items[0]).values())
    hard = [i for i in items[0] if i["wording"] == "hard"]
    assert sum(i["has_typo"] for i in hard) == 5 + 4 + 2 + 2 + 1 + 1
    easy = [i for i in items[0] if i["wording"] == "easy"]
    pairs = [(i["video"], frozenset(i["source"]["sentence_ids"])) for i in easy if i["level"] == 2]
    assert len(set(pairs)) == len(pairs)
    for i in easy:
        if i["type"] == "order":
            first, second = i["source"]["spans"]
            assert i["answer"]["value"] == ("yes" if first[1] <= second[0] else "no")
            assert i["source"]["gap_s"] == 5
        if i["type"] == "next":
            assert i["source"]["gap_s"] == 1
            a = evs[i["video"]][i["source"]["sentence_ids"][0]]
            assert i["answer"]["spans"] == [[a.end + 1, a.end + 5]]


def test_shortfall_is_reported():
    kept, _, short = q.generate(fake_events(2, 3), {"find": 50}, CFG, askers(FakeClient()), 2)
    assert len(kept) == 6 and short == {"find": 44}


def run_one(cand, events, chk=None, write=None):
    client = FakeClient(chk, write)
    return q.make_questions(cand, events, askers(client), CFG), client


def by_style(**answers):
    """A checker with one answer per STYLE."""
    return lambda user: answers[re.search(r"^STYLE: (.*)$", user, re.MULTILINE).group(1)](user)


EVS = [ev(i, i * 10, i * 10 + 5) for i in range(5)]
FIND = q.Candidate("find", "V1", EVS[1])


def items_of(r):
    q.add_typos([r], CFG, set())
    return q.to_items(r, "dev", EVS)


def test_find_accepts_other_matches_and_vaguer_wordings_keep_them():
    r, _ = run_one(FIND, EVS, by_style(detailed=check(a=[2, 4]), casual=check(a=[2]), terse=check(a=[2, 5])))
    assert [i["answer"]["spans"] for i in items_of(r)] == [
        [[10, 15], [30, 35]], [[10, 15], [30, 35]], [[10, 15], [30, 35], [40, 45]]]


def test_event_that_happens_too_often_is_dropped_at_once():
    r, client = run_one(FIND, EVS, check(a=[1, 2, 3, 4]))
    assert "too often" in r.dropped and len(client.calls) == 2


def test_vague_hard_wording_is_retried_then_the_event_is_dropped():
    r, client = run_one(FIND, EVS, by_style(detailed=check(a=[2]), casual=check(a=[2]), terse=check(a=[1, 2, 3, 4])))
    assert r.dropped == "find, hard wording: too vague" and len(client.calls) == 4 + 2 * q.WORDING_TRIES
    assert "put back one detail" in client.calls[6]


def test_repeated_event_drops_next_and_order():
    nxt = q.Candidate("next", "V1", EVS[0], next_events=(EVS[1],))
    assert run_one(nxt, EVS, check(a=[1, 3]))[0].dropped
    assert run_one(nxt, EVS, check(a=[1], b=[2, 3]))[0].dropped is None  # matches_b is ignored here
    order = q.Candidate("order_yes", "V1", EVS[0], EVS[1])
    assert run_one(order, EVS, check(a=[1], b=[2]))[0].dropped is None
    assert run_one(order, EVS, check(a=[1], b=[2, 5]))[0].dropped


def test_never_is_dropped_on_any_match_and_the_writer_is_not_told():
    c = q.Candidate("never_same", "V1", ev(0, 0, 5, video="V9"))
    r, client = run_one(c, EVS, check())
    assert r.dropped is None and all(x.startswith(("find | ", "TYPE: never")) for x in client.calls)
    assert [i["answer"] for i in items_of(r)] == [{"kind": "not_found"}] * 3
    assert run_one(c, EVS, check(a=[3]))[0].dropped


def test_changed_meaning_is_retried_without_quoting_the_checker():
    r, client = run_one(FIND, EVS, check(same=False, a=[2]))
    assert "meaning changed" in r.dropped and len(client.calls) == 2 * q.WORDING_TRIES
    retry = client.calls[2]
    assert "Rejected: When is thing 1" in retry and "meaning changed" in retry and "Reason: x" not in retry


def test_writer_never_sees_the_answer_or_times():
    c = q.Candidate("next", "V1", ev(0, 12.3, 15), next_events=(ev(1, 45.6, 50, "SECRET"),))
    _, client = run_one(c, [c.a, c.next_events[0]], check(a=[1]))
    assert not any("SECRET" in x for x in client.calls if not x.startswith("TYPE:"))
    assert "12.3" not in "".join(client.calls)


def test_form_rules():
    easy = "When does the man in the red coat put the big box on the table?"  # 15 words
    nxt = q.Candidate("next", "V1", EVS[0], next_events=(EVS[1],))
    order = q.Candidate("order_no", "V1", EVS[1], EVS[0])

    def bad(c, wording, text, describe=False):
        return q.form_problem(c, wording, text, easy, CFG, describe)

    assert bad(FIND, "hard", "when guy puts box on table") is None
    assert "at most 8 words" in bad(FIND, "hard", "when does a guy put the box on table")
    assert "at most 12 words" in bad(FIND, "medium", easy)
    assert "red" in bad(FIND, "hard", "when red coat guy puts box")
    assert bad(FIND, "hard", "when guy puts red box on table", describe=True) is None
    assert bad(nxt, "hard", "what does guy do after box") and not bad(nxt, "hard", "what happens after box")
    assert "two questions" in bad(FIND, "easy", "When does a man enter, and when does another man enter?")
    assert bad(FIND, "hard", "when woman pulls out clothes") is None  # an object, not someone's look
    assert bad(order, "easy", "Was the box put down after the fall?")
    assert q.terse("When's the guy, um, leaving?") == "whens the guy um leaving"


def test_writer_is_told_the_word_limit_that_code_enforces():
    _, client = run_one(FIND, EVS)
    told = [int(m[1]) for x in client.calls if (m := re.search(r"At most (\d+) words", x))]
    easy = next(re.search(r"^REWRITE: (.*)$", x, re.MULTILINE)[1] for x in client.calls if x.startswith("TYPE:"))
    assert told == [q.word_limit(FIND, w, easy, CFG) for w in ("medium", "hard")]


@pytest.mark.parametrize("argv", [["build"], ["preview", "dev"]])
def test_build_needs_a_split(argv):
    with pytest.raises(SystemExit):
        q.main(argv)


def test_typos_change_one_word_and_avoid_real_words():
    rng = random.Random(0)
    for _ in range(200):
        out = q.add_typo("when guy puts box on table", rng, {"pus", "able"})
        diff = [(a, b) for a, b in zip(["when", "guy", "puts", "box", "on", "table"], out.split()) if a != b]
        assert len(diff) == 1 and len(diff[0][0]) >= 4 and diff[0][0][0] == diff[0][1][0]
        assert diff[0][1] not in {"pus", "able"}
    assert q.add_typo("a b c", rng, set()) == "a b c"


@pytest.mark.parametrize("split", ["dev", "test"])
def test_level0_is_balanced_and_never_asks_no_about_a_similar_type(split):
    videos = {v: e[0].category for v, e in q.load_events(S, split).items()} if CFG.annotations[split].exists() else None
    if videos is None:
        pytest.skip("annotations not on this machine")
    items = q.level0_items(split, videos, CFG)
    assert items == q.level0_items(split, videos, CFG) and len({i["id"] for i in items}) == len(items)
    anything = [i for i in items if i["type"] == "anything"]
    assert {i["video"]: i["answer"]["value"] == "yes" for i in anything} == {v: c != "Normal" for v, c in videos.items()}
    by_answer = {a: [i for i in items if i["type"] == "was_there" and i["answer"]["value"] == a] for a in ("yes", "no")}
    asked = {a: Counter(i["source"]["asked_category"] for i in v) for a, v in by_answer.items()}
    assert asked["yes"] == asked["no"]
    assert {v for v, c in videos.items() if c == "Normal"} <= {i["video"] for i in by_answer["no"]}
    for i in by_answer["no"]:
        t, c = i["source"]["asked_category"], i["category"]
        assert t != c and not any(t in g and c in g for g in CFG.confusable_categories)


def test_answers_are_cached_and_invalid_ones_raise(tmp_path):
    client, u = FakeClient(), q.Usage()
    writer = askers(client, JudgeCache(tmp_path)).writers["easy"]
    user = "find | thing number 1"
    assert writer.ask(user, u) == writer.ask(user, u)
    assert (len(client.calls), u.calls, u.cached) == (1, 1, 1) and u.usd > 0
    with pytest.raises(q.LLMError):
        run_one(FIND, EVS, check(a=[99]))
