"""Stage 6: build the question set from UCA (docs/prompts/stage6-questions-prompt.md).

    uv run python -m anveshan.eval.questions preview        # Stop 1: 20 dev events + review_dev.md
    uv run python -m anveshan.eval.questions build dev [--yes]  # -> eval/questions_dev_v1.json; same for test

Level 0 ("did anything happen?") comes from the UCF-Crime category of each video, without any LLM.

Levels 1-3, per event: a template made from UCA sentences (code), then three wordings of it (LLM): "easy" keeps
the details, "medium" is casual, "hard" is a few hurried words without looks or clothing. Code checks length and
form; an LLM checks that the meaning is kept and which of the video's UCA sentences the wording matches. An event
is used only if all three pass, so the wordings can be compared on the same events. Then code puts a spelling
mistake in about half of the hard ones. Candidates come in a seeded order that takes videos in turn; a dropped one
is replaced by the next. LLM answers are cached on disk, so the same config gives the same set.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import itertools
import json
import logging
import random
import re
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from anveshan.config import (
    JudgeModelSettings,
    QuestionsSettings,
    Settings,
    load_settings,
)
from anveshan.eval.judge import (
    PROMPT_DIR,
    JudgeCache,
    _section,
    cache_key,
    cost_usd,
    make_client,
)
from anveshan.eval.uca import load_uca
from anveshan.ingest.runlog import git_info, new_run_dir, run_folder

log = logging.getLogger(__name__)
SCHEMA_VERSION = 1  # bump when Rewrite, Check or their validation changes; part of the cache key
MAX_ATTEMPTS = 2  # one try + one retry on invalid output (API errors are retried by the SDK)
KINDS = ("find", "order_yes", "order_no", "next", "never_same", "never_other")
TYPE = {"find": "find", "next": "next", "order_yes": "order", "order_no": "order",
        "never_same": "never", "never_other": "never"}
STYLE = {"easy": "detailed", "medium": "casual", "hard": "terse"}  # wording -> what the checker is told
WORDING_TRIES = 3
TOO_VAGUE = "too vague: it also fits something else; put back one detail"
LEVEL = {"find": 1, "next": 2, "order": 2, "never": 3}


# ---------------------------------------------------------------- UCA events and candidates


@dataclass(frozen=True)
class Event:
    video: str
    category: str
    idx: int  # position in the UCA list of the video
    start: float
    end: float
    sentence: str


@dataclass(frozen=True)
class Candidate:
    kind: str
    video: str  # the video the question is asked about
    a: Event  # the event asked about (for never_*: borrowed from another video)
    b: Event | None = None  # order: the event named second
    next_events: tuple[Event, ...] = ()  # next: the accepted answers

    @property
    def type(self) -> str:
        return TYPE[self.kind]

    @property
    def id(self) -> str:
        src = [self.kind, self.video, self.a.video, self.a.idx, self.b.idx if self.b else None]
        return hashlib.sha256(json.dumps(src).encode()).hexdigest()[:10]


def clean_sentence(s: str) -> str:
    return " ".join(s.split()).rstrip(" .,;").replace('"', "'")


def events_by_video(uca: dict, categories: dict[str, str]) -> dict[str, list[Event]]:
    """Events per video in time order. Entries without a positive length or without text are left out."""
    out = {}
    for vid, entry in uca.items():
        evs = [Event(vid, categories[vid], i, float(s), float(e), clean_sentence(sent))
               for i, ((s, e), sent) in enumerate(zip(entry["timestamps"], entry["sentences"]))
               if e > s and clean_sentence(sent)]
        out[vid] = sorted(evs, key=lambda e: (e.start, e.end, e.idx))
    return out


def next_pairs(events: list[Event]) -> list[tuple[Event, tuple[Event, ...]]]:
    """(A, events that come next) for neighbours in start order that don't overlap. Events that start
    together with the next one are all accepted."""
    out = []
    for a, b in itertools.pairwise(events):
        if b.start >= a.end:
            out.append((a, tuple(e for e in events if e.start == b.start and e != a)))
    return out


def in_turn(groups: dict[str, list], rng: random.Random) -> list:
    """One item from each video, then a second from each, ...: long videos don't dominate."""
    vids = sorted(groups)
    rng.shuffle(vids)
    queues = {v: rng.sample(groups[v], len(groups[v])) for v in vids}
    out = []
    while any(queues.values()):
        out += [queues[v].pop() for v in vids if queues[v]]
    return out


def never_candidates(kind: str, events: dict[str, list[Event]], rng: random.Random) -> Iterator[Candidate]:
    """Videos in turn, each with a sentence borrowed from another video. A sentence is borrowed once."""
    vids = sorted(events)
    rng.shuffle(vids)
    category = {v: evs[0].category for v, evs in events.items() if evs}
    pool = [e for v in sorted(events) for e in events[v]]
    rng.shuffle(pool)
    found = True
    while found:
        found = False
        for v in vids:
            if v not in category:
                continue
            for i, e in enumerate(pool):
                if e.video != v and (e.category == category[v]) == (kind == "never_same"):
                    found = True
                    yield Candidate(kind, v, pool.pop(i))
                    break


def template(c: Candidate) -> str:
    if c.type == "next":
        return f'What happens next after this: "{c.a.sentence}"?'
    if c.type == "order":
        return (f'Did the first event happen before the second? First: "{c.a.sentence}". '
                f'Second: "{c.b.sentence}".')
    return f'When does this happen: "{c.a.sentence}"?'  # find and never look the same on purpose


# ---------------------------------------------------------------- LLM calls


class Rewrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str


class Check(BaseModel):
    model_config = ConfigDict(extra="forbid")
    same_meaning: bool
    matches_a: list[int]
    matches_b: list[int]
    reason: str


class LLMError(RuntimeError):
    """The model gave no valid answer. The build stops: a silent skip would bias the set."""


@dataclass
class Usage:
    calls: int = 0  # billed calls (cache hits are not counted)
    cached: int = 0
    usd: float = 0.0


class Asker:
    """One prompt on one model with a JSON answer, cached on disk."""

    def __init__(self, name: str, version: int, output: type[BaseModel], model: JudgeModelSettings,
                 settings: Settings, client, cache: JudgeCache | None):
        self.text = (PROMPT_DIR / f"question_{name}_v{version}.md").read_text()
        self.system = _section(self.text, "system")
        self.sha = hashlib.sha256(self.text.encode()).hexdigest()
        self.output, self.model, self.client, self.cache = output, model, client, cache
        self.max_tokens, self.effort = settings.eval.questions.max_tokens, settings.judge.effort

    def section(self, name: str, **values) -> str:
        return _section(self.text, name).format(**values)

    def ask(self, user: str, usage: Usage, validate=None) -> BaseModel:
        key = cache_key({"model": self.model.id, "prompt": self.sha, "user": user, "schema": SCHEMA_VERSION,
                         "max_tokens": self.max_tokens, "effort": self.effort, "thinking": self.model.thinking})
        if self.cache is not None and (rec := self.cache.get(self.model.id, key)):
            usage.cached += 1
            return self.output.model_validate(rec["output"])
        from anthropic import transform_schema

        error = ""
        for _ in range(MAX_ATTEMPTS):
            t0 = time.perf_counter()
            msg = self.client.messages.create(
                model=self.model.id, max_tokens=self.max_tokens,
                system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                thinking={"type": self.model.thinking},
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema",
                                          "schema": copy.deepcopy(transform_schema(self.output))}})
            u = msg.usage
            tokens = {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0,
                      "cache_read_tokens": u.cache_read_input_tokens or 0,
                      "cache_write_tokens": u.cache_creation_input_tokens or 0}
            usd = cost_usd(tokens, self.model)
            usage.calls += 1
            usage.usd += usd
            text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
            try:
                if msg.stop_reason != "end_turn":
                    raise ValueError(f"stop_reason={msg.stop_reason}")
                out = self.output.model_validate_json(text)
                if validate:
                    validate(out)
            except (ValidationError, ValueError) as e:
                error = f"{str(e)[:300]}; raw: {text[:200]!r}"
                continue
            if self.cache is not None:
                self.cache.put(self.model.id, key, {
                    "key": key, "user": user, "output": out.model_dump(), "tokens": tokens, "usd": usd,
                    "latency_s": round(time.perf_counter() - t0, 3)})
            return out
        raise LLMError(f"{self.model.id}: no valid answer after {MAX_ATTEMPTS} tries: {error}")


# ---------------------------------------------------------------- one event, two wordings


@dataclass
class Askers:
    writers: dict[str, Asker]  # easy, medium, hard (in this order)
    checker: Asker


@dataclass
class Result:
    cand: Candidate
    template: str
    wordings: dict[str, dict] = field(default_factory=dict)  # wording -> the accepted try
    dropped: str | None = None  # the reason, or None when kept
    tries: list[dict] = field(default_factory=list)  # every wording tried, with its check
    usage: Usage = field(default_factory=Usage)


def terse(q: str) -> str:
    return " ".join(re.sub(r"[^\w\s-]", "", q.replace("'", "")).lower().split())


def word_limit(c: Candidate, wording: str, easy: str | None, cfg: QuestionsSettings) -> int | None:
    if wording == "easy":
        return None
    limit = int(cfg.max_length_ratio[wording] * len(easy.split()))
    return min(limit, cfg.hard_max_words[c.type]) if wording == "hard" else limit


def form_problem(c: Candidate, wording: str, q: str, easy: str | None, cfg: QuestionsSettings,
                 may_describe: bool) -> str | None:
    """Rules that code can check, before paying for the LLM check."""
    words = q.lower().split()
    if c.type == "next" and not re.search(r"\bwhat happen(s|ed)\b", q.lower()):
        return "it must ask 'what happens after ...', not what a certain person does"
    if c.type == "order" and "before" not in words:
        return "it must use the word 'before'"
    if re.search(r"\band when\b", q.lower()):
        return "it asks two questions; ask only one"
    limit = word_limit(c, wording, easy, cfg)
    if limit is None:
        return None
    if wording == "hard":
        looks = [w for w in re.findall(r"[a-z]+", q.lower()) if w in cfg.appearance_words]
        if len(looks) > int(may_describe):
            return f"leave out looks and clothing ({', '.join(looks)})"
    return f"too long: use at most {limit} words" if len(words) > limit else None


def judge_wording(c: Candidate, wording: str, same_meaning: bool, ids_a: set[int], ids_b: set[int],
                  max_matches: int) -> tuple[str, str]:
    """("ok" | "retry" | "drop", why). Retry: other words might work. Drop: the event itself is no good.

    `why` may be shown to the rewriter, so it never quotes the checker (which may name the answer)."""
    if not same_meaning:
        return "retry", "the meaning changed: something was added, lost or replaced"
    if c.type == "never":
        if not ids_a:
            return "ok", ""
        return ("drop", "the event may happen in this video") if wording == "easy" else ("retry", TOO_VAGUE)
    if c.a.idx not in ids_a or (c.type == "order" and c.b.idx not in ids_b):
        return "retry", "it no longer describes the original event"
    if c.type == "find":
        too_many = len(ids_a) > max_matches
    else:
        too_many = len(ids_a) > 1 or len(ids_b) > 1
    if not too_many:
        return "ok", ""
    # the detailed wording says all there is to say; the others can still get a detail back
    return ("drop", "the event happens too often in this video") if wording == "easy" else ("retry", TOO_VAGUE)


def check_wording(c: Candidate, wording: str, question: str, tmpl: str, events: list[Event], checker: Asker,
                  usage: Usage, max_matches: int, also: set[int] = frozenset()) -> dict:
    """`also`: moments a more detailed wording of the same find question already matched; they fit this one too."""
    def in_range(chk: Check) -> None:
        if any(not 1 <= n <= len(events) for n in chk.matches_a + chk.matches_b):
            raise ValueError(f"matches must be in 1..{len(events)}")

    listing = "\n".join(f"{n}. {e.sentence}" for n, e in enumerate(events, 1))
    chk = checker.ask(checker.section("user", type=c.type, style=STYLE[wording], template=tmpl,
                                      question=question, events=listing), usage, in_range)
    ids_a = {events[n - 1].idx for n in chk.matches_a}
    if c.type == "find" and ids_a:
        ids_a |= also
    # only order questions have a second event; for "next" the model sometimes lists the answer here
    ids_b = {events[n - 1].idx for n in chk.matches_b} if c.type == "order" else set()
    verdict, why = judge_wording(c, wording, chk.same_meaning, ids_a, ids_b, max_matches)
    return {"same_meaning": chk.same_meaning, "matches_a": sorted(ids_a), "matches_b": sorted(ids_b),
            "reason": chk.reason, "verdict": verdict, "why": why}


def make_questions(c: Candidate, events: list[Event], askers: Askers, cfg: QuestionsSettings) -> Result:
    r = Result(c, template(c))
    for wording, writer in askers.writers.items():
        easy = r.wordings["easy"]["question"] if wording != "easy" else None
        # "never" is written as "find": the writer must not know that the event is missing.
        user = writer.section("user", type="find" if c.type == "never" else c.type, template=r.template,
                              limit=word_limit(c, wording, easy, cfg))
        prompt = user
        may_describe = False
        also = {i for t in r.wordings.values() for i in t["matches_a"]}
        for _ in range(WORDING_TRIES):
            q = " ".join(writer.ask(prompt, r.usage).question.split())
            if wording == "hard":
                q = terse(q)
            problem = form_problem(c, wording, q, easy, cfg, may_describe)
            if problem:
                t = {"matches_a": [], "matches_b": [], "reason": "not checked", "verdict": "retry", "why": problem}
            else:
                t = check_wording(c, wording, q, r.template, events, askers.checker, r.usage, cfg.max_matches, also)
            t = {"wording": wording, "question": q, **t}
            r.tries.append(t)
            if t["verdict"] != "retry":
                break
            may_describe = may_describe or t["why"] == TOO_VAGUE
            prompt = user + "\n\n" + writer.section("retry", rejected=q, reason=t["why"])
        if t["verdict"] != "ok":
            r.dropped = f"{c.type}, {wording} wording: {t['why'].split(':')[0].split(' (')[0]}"
            return r
        r.wordings[wording] = t
    return r


# ---------------------------------------------------------------- spelling mistakes

KEYS = {"a": "s", "b": "v", "c": "x", "d": "f", "e": "r", "f": "g", "g": "h", "h": "j", "i": "o", "j": "k", "k": "l",
        "l": "k", "m": "n", "n": "m", "o": "p", "p": "o", "q": "w", "r": "t", "s": "d", "t": "y", "u": "i", "v": "b",
        "w": "e", "x": "c", "y": "u", "z": "x"}  # the key next to it


def add_typo(q: str, rng: random.Random, real_words: set[str]) -> str:
    """One mistake in one word of 4+ letters, never in its first letter and never giving another real word."""
    words = q.split()
    spots = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    rng.shuffle(spots)
    for i in spots:
        w = words[i]
        k = rng.randrange(1, len(w) - 1)
        options = [w[:k] + w[k + 1:], w[:k] + w[k + 1] + w[k] + w[k + 2:], w[:k] + w[k] + w[k:],
                   w[:k] + KEYS.get(w[k], w[k]) + w[k + 1:]]
        options = [o for o in options if o != w and o not in real_words]
        if options:
            words[i] = rng.choice(options)
            return " ".join(words)
    return q


def add_typos(kept: list[Result], cfg: QuestionsSettings, real_words: set[str]) -> None:
    """Spread evenly over each kind of question."""
    by_kind: dict[str, list[Result]] = {}
    for r in kept:
        by_kind.setdefault(r.cand.kind, []).append(r)
    for rs in by_kind.values():
        for n, r in enumerate(rs):
            t = r.wordings["hard"]
            t["clean"] = t["question"]
            if int((n + 1) * cfg.hard_typo_share) > int(n * cfg.hard_typo_share):
                t["question"] = add_typo(t["clean"], random.Random(f"{cfg.seed}-typo-{r.cand.id}"), real_words)


# ---------------------------------------------------------------- level 0: did anything happen?

ANYTHING = ["did anything unusual happen here", "anything bad happen in this video", "is there any incident in this footage",
            "did something go wrong here"]
WAS_THERE = {
    "Abuse": "was anyone abused here", "Arrest": "did police arrest anyone", "Arson": "did someone set something on fire",
    "Assault": "was someone attacked", "Burglary": "was there a break in", "Explosion": "was there an explosion",
    "Fighting": "was there a fight", "RoadAccidents": "was there a road accident", "Robbery": "was there a robbery",
    "Shooting": "was there a shooting", "Shoplifting": "did anyone shoplift", "Stealing": "did anyone steal something",
    "Vandalism": "did anyone vandalize anything"}
NORMAL = "Normal"


def assign_absent(types: list[str], videos: dict[str, str], groups: list[list[str]], rng: random.Random) -> dict[str, str]:
    """{video: a type that is not in it}. Each type is asked as often with answer no as with yes, so the type
    alone gives nothing away. Normal videos are all used first; a video is used once."""
    def fits(t: str, v: str) -> bool:
        return videos[v] == NORMAL or not (t == videos[v] or any(t in g and videos[v] in g for g in groups))

    order = sorted(videos)
    rng.shuffle(order)
    normal = [v for v in order if videos[v] == NORMAL]
    other = [v for v in order if videos[v] != NORMAL]
    # normal videos take the types that fit the fewest other videos
    slots = rng.sample(types, len(types))
    slots.sort(key=lambda t: sum(fits(t, v) for v in other))
    out = dict(zip(normal, slots))
    rest = slots[len(normal):]
    owner: dict[str, int] = {}

    def place(i: int, seen: set[str]) -> bool:  # bipartite matching by augmenting paths
        for v in other:
            if v not in seen and fits(rest[i], v):
                seen.add(v)
                if v not in owner or place(owner[v], seen):
                    owner[v] = i
                    return True
        return False

    for i, t in enumerate(rest):
        if not place(i, set()):
            log.warning("level 0: no video left for a 'no' question about %s", t)
    return out | {v: rest[i] for v, i in owner.items()}


def level0_items(split: str, videos: dict[str, str], cfg: QuestionsSettings) -> list[dict]:
    def item(kind: str, video: str, question: str, yes: bool, asked: str | None) -> dict:
        return {"id": f"{kind}-{split}-{video}-{'yes' if yes else 'no'}", "split": split, "video": video,
                "category": videos[video], "level": 0, "type": kind, "question": question,
                "answer": {"kind": "yes_no", "value": "yes" if yes else "no"}, "source": {"asked_category": asked}}

    rng = random.Random(f"{cfg.seed}-level0-{split}")
    out = [item("anything", v, ANYTHING[n % len(ANYTHING)], videos[v] != NORMAL, None)
           for n, v in enumerate(rng.sample(sorted(videos), len(videos)))]
    present = {v: c for v, c in sorted(videos.items()) if c != NORMAL}
    out += [item("was_there", v, WAS_THERE[c], True, c) for v, c in present.items()]
    absent = assign_absent(list(present.values()), videos, cfg.confusable_categories, rng)
    return out + [item("was_there", v, WAS_THERE[t], False, t) for v, t in sorted(absent.items())]


# ---------------------------------------------------------------- a whole split


def generate(events: dict[str, list[Event]], sizes: dict[str, int], cfg: QuestionsSettings, askers: Askers,
             concurrency: int) -> tuple[list[Result], list[Result], dict[str, int]]:
    """(kept, dropped, shortfall per kind)."""
    rng = {k: random.Random(f"{cfg.seed}-{k}") for k in ("find", "next", "order", "never_same", "never_other")}
    finds = iter(in_turn({v: [Candidate("find", v, e) for e in evs] for v, evs in events.items()}, rng["find"]))
    # Close pairs go to "next" (captions could report something in a longer gap that UCA left out), the
    # others to "order", where a gap does no harm. So no pair is used twice.
    pairs = {v: next_pairs(evs) for v, evs in events.items()}

    def close(p) -> bool:
        return p[1][0].start - p[0].end <= cfg.next_max_gap_s + 1e-6  # UCA has one decimal

    queue = {"next": iter(in_turn({v: [p for p in ps if close(p)] for v, ps in pairs.items()}, rng["next"])),
             "order": iter(in_turn({v: [p for p in ps if not close(p)] for v, ps in pairs.items()}, rng["order"]))}

    def from_pairs(kind: str) -> Iterator[Candidate]:
        for a, following in queue[TYPE[kind]]:
            if kind == "next":
                yield Candidate(kind, a.video, a, next_events=following)
            elif kind == "order_yes":
                yield Candidate(kind, a.video, a, following[0])
            else:
                yield Candidate(kind, a.video, following[0], a)

    def long_enough(c: Candidate) -> bool:
        return all(len(e.sentence.split()) >= cfg.min_sentence_words for e in (c.a, c.b) if e)

    kept, dropped, short = [], [], {}
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for kind in KINDS:
            want = sizes.get(kind, 0)
            source: Iterable[Candidate] = (finds if kind == "find" else from_pairs(kind)
                                           if TYPE[kind] in ("next", "order")
                                           else never_candidates(kind, events, rng[kind]))
            source = filter(long_enough, source)
            got: list[Result] = []
            while len(got) < want:
                # exactly as many as are missing, so which candidates are used never depends on timing
                batch = [c for _, c in zip(range(want - len(got)), source)]
                if not batch:
                    short[kind] = want - len(got)
                    log.warning("%s: %d short, no candidates left", kind, short[kind])
                    break
                for r in ex.map(lambda c: make_questions(c, events[c.video], askers, cfg), batch):
                    (dropped if r.dropped else got).append(r)
            kept += got
            log.info("%s: %d kept", kind, len(got))
    add_typos(kept, cfg, {w for evs in events.values() for e in evs for w in re.findall(r"[a-z]+", e.sentence.lower())})
    return kept, dropped, short


def to_items(r: Result, split: str, events: list[Event]) -> list[dict]:
    """The three questions of one event. They share event_id; only a find answer can differ
    (a looser wording may fit more moments)."""
    c = r.cand
    by_idx = {e.idx: e for e in events}
    out = []
    for wording, t in r.wordings.items():
        source: dict = {"video": c.a.video, "sentence_ids": [c.a.idx], "sentences": [c.a.sentence]}
        if c.type == "find":
            others = sorted((by_idx[i] for i in t["matches_a"] if i != c.a.idx), key=lambda e: e.start)
            answer = {"kind": "time", "spans": [[e.start, e.end] for e in [c.a, *others]]}
            source["match_ids"] = t["matches_a"]
        elif c.type == "next":
            answer = {"kind": "time", "spans": [[e.start, e.end] for e in c.next_events]}
            source["sentence_ids"] += [e.idx for e in c.next_events]
            source["sentences"] += [e.sentence for e in c.next_events]
            source["gap_s"] = round(c.next_events[0].start - c.a.end, 2)
        elif c.type == "order":
            answer = {"kind": "yes_no", "value": "yes" if c.kind == "order_yes" else "no"}
            source["sentence_ids"].append(c.b.idx)
            source["sentences"].append(c.b.sentence)
            source["spans"] = [[c.a.start, c.a.end], [c.b.start, c.b.end]]
            first, second = (c.a, c.b) if c.kind == "order_yes" else (c.b, c.a)
            source["gap_s"] = round(second.start - first.end, 2)
        else:
            answer = {"kind": "not_found"}
            source["same_category"] = c.kind == "never_same"
        out.append({"id": f"{c.type}-{c.id}-{wording}", "event_id": f"{c.type}-{c.id}", "split": split,
                    "video": c.video, "category": events[0].category, "level": LEVEL[c.type], "type": c.type,
                    "wording": wording, "question": t["question"], "template": r.template, "answer": answer,
                    "source": source})
        if wording == "hard":
            out[-1] |= {"clean_question": t["clean"], "has_typo": t["clean"] != t["question"]}
    return out


def review_md(kept: list[Result], dropped: list[Result], events: dict[str, list[Event]],
              level0: list[dict]) -> str:
    def at(e: Event) -> str:
        return f"{e.start:g}-{e.end:g} s: {e.sentence}"

    def answer(c: Candidate) -> list[str]:
        if c.type == "next":
            return [f"- **Correct answer (what comes next):** {at(e)}" for e in c.next_events]
        if c.type == "order":
            return [f"- **Correct answer:** {'yes' if c.kind == 'order_yes' else 'no'}"]
        return [] if c.type == "find" else ["- **Correct answer:** not found"]

    def found(c: Candidate, t: dict) -> str:
        by_idx = {e.idx: e for e in events[c.video]}
        label = "Correct answer" if c.type == "find" else "Located event A"
        text = f"{label}: " + ("; ".join(at(by_idx[i]) for i in t["matches_a"]) or "nothing in this video")
        if c.type == "order":
            text += ". Event B: " + ("; ".join(at(by_idx[i]) for i in t["matches_b"]) or "nothing")
        return text

    lines = ["# Question review", ""]
    for title, results in (("Kept", kept), ("Dropped", dropped)):
        lines += [f"## {title} ({len(results)} events)", ""]
        for n, r in enumerate(results, 1):
            c = r.cand
            lines += [f"### {title[0]}{n}. {c.kind}, `{c.video}`", "", f"- UCA, event A: {at(c.a)}"]
            if c.b:
                lines.append(f"- UCA, event B: {at(c.b)}")
            lines += answer(c)
            if r.dropped:
                lines.append(f"- **Dropped:** {r.dropped}")
            for t in r.tries:
                status = "" if t["verdict"] == "ok" else f" [rejected: {t['why']}]"
                lines += [f"- **{t['wording'].capitalize()}:** {t['question']}{status}", f"  - {found(c, t)}",
                          f"  - Checker: {t['reason']}"]
            lines.append("")
    lines += [f"## Level 0 ({len(level0)} questions)", "", "| Video | Question | Answer |", "|---|---|---|"]
    lines += [f"| {i['video']} | {i['question']} | {i['answer']['value']} |" for i in level0]
    return "\n".join(lines)


# ---------------------------------------------------------------- command line


def load_events(settings: Settings, split: str) -> dict[str, list[Event]]:
    videos = json.loads((settings.paths.eval / "videos_v1.json").read_text())["videos"]
    categories = {Path(v["video"]).stem: v["category"] for v in videos if v["split"] == split}
    uca = load_uca(settings.eval.questions.annotations[split])
    if set(uca) - set(categories):
        raise SystemExit(f"annotations hold videos that are not in split {split}: {set(uca) - set(categories)}")
    return events_by_video(uca, categories)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preview", "build"])
    ap.add_argument("split", nargs="?", choices=["dev", "test"], help="build only: the split to build")
    ap.add_argument("--yes", action="store_true", help="run even if the estimate is above cost_confirm_usd")
    args = ap.parse_args(argv)
    if (args.command == "build") != bool(args.split):
        ap.error("build needs a split (dev or test); preview takes none")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)  # not the HTTP client's line per request
    settings = load_settings()
    cfg = settings.eval.questions
    jobs = {"dev": cfg.sizes["preview"]} if args.command == "preview" else {args.split: cfg.sizes[args.split]}
    out_file = settings.paths.eval / f"questions_{args.split}_v1.json"
    if args.command == "build" and out_file.exists():
        raise SystemExit(f"{out_file} exists; eval files are never changed, make a new version")

    n = sum(sum(s.values()) for s in jobs.values())
    price = {m: settings.judge.model(m).price_input_per_mtok for m in (cfg.rewrite_model, cfg.check_model)}
    n_wordings = len(STYLE)
    estimate = n_wordings * n * cfg.call_usd_estimate * (1 + price[cfg.check_model] / price[cfg.rewrite_model])
    log.info("%d events, %d wordings each, every one checked: about $%.2f, more if wordings are rejected",
             n, n_wordings, estimate)
    if estimate > cfg.cost_confirm_usd and not args.yes:
        raise SystemExit(f"above eval.questions.cost_confirm_usd (${cfg.cost_confirm_usd:g}); rerun with --yes")

    client = make_client(settings, "anthropic")
    cache = JudgeCache(settings.paths.judge / "questions")

    def asker(name: str, output: type[BaseModel], model: str) -> Asker:
        return Asker(name, cfg.prompt_versions[name], output, settings.judge.model(model), settings, client, cache)

    askers = Askers({w: asker(w, Rewrite, cfg.rewrite_model) for w in STYLE}, asker("check", Check, cfg.check_model))
    run_dir = new_run_dir(settings.paths.runs, run_folder("questions", args.command))
    items, report = [], {}
    for split, sizes in jobs.items():
        events = load_events(settings, split)
        kept, dropped, short = generate(events, sizes, cfg, askers, settings.judge.concurrency)
        level0 = level0_items(split, {v: evs[0].category for v, evs in events.items()}, cfg)
        items += level0 + [it for r in kept for it in to_items(r, split, events[r.cand.video])]
        every = kept + dropped
        calls = sum(r.usage.calls for r in every)
        usd = sum(r.usage.usd for r in every)
        report[split] = {
            "level0": len(level0), "kept": dict(Counter(r.cand.kind for r in kept)), "shortfall": short,
            "dropped": dict(Counter(r.dropped for r in dropped)),
            "wordings_tried": sum(len(r.tries) for r in every),
            "wordings_rejected": sum(t["verdict"] != "ok" for r in every for t in r.tries),
            "calls": calls, "cached_calls": sum(r.usage.cached for r in every),
            "usd": round(usd, 5), "usd_per_call": round(usd / calls, 6) if calls else None}
        (run_dir / f"review_{split}.md").write_text(review_md(kept, dropped, events, level0))
    header = {"version": 1, "script": "anveshan.eval.questions", "git": git_info(), "seed": cfg.seed,
              "prompts": {name: {"model": a.model.id, "version": cfg.prompt_versions[name], "sha256": a.sha}
                          for name, a in [*askers.writers.items(), ("check", askers.checker)]},
              "next_max_gap_s": cfg.next_max_gap_s,
              "max_matches": cfg.max_matches, "report": report}
    text = json.dumps({**header, "questions": items}, indent=1, ensure_ascii=False) + "\n"
    (run_dir / "questions.json").write_text(text)
    if args.command == "build":
        out_file.write_text(text)
        log.info("wrote %s", out_file)
    log.info("%s\nrun folder: %s", json.dumps(report, indent=1), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
