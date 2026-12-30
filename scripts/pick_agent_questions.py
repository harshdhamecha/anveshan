"""Stage 7b Part G: the fixed 40 questions the agent is developed on (eval/agent_dev40_v1.json).

    uv run python scripts/pick_agent_questions.py [--out eval/agent_dev40_v1.json]

From the 12 tuning videos, drawn by the seed and not by what RAG got right. One wording per event, wordings as even as
possible, spread over the videos. In the file's order every type comes round early, so the first 20 are a fair small run.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from anveshan.config import ROOT, load_settings

SEED = 42
COUNTS = {"find": 16, "next": 8, "never": 6, "order": 4, "was_there": 3, "anything": 3}


def pick(questions: list[dict], seed: int = SEED, counts: dict[str, int] = COUNTS) -> list[str]:
    pool = sorted(questions, key=lambda q: q["id"])
    random.Random(seed).shuffle(pool)
    events, videos, words, chosen = set(), Counter(), Counter(), {t: [] for t in counts}
    for type_ in sorted(counts, key=lambda t: len({q["video"] for q in pool if q["type"] == t})):  # the scarce ones first
        values = Counter()
        for _ in range(counts[type_]):
            free = [q for q in pool if q["type"] == type_ and (q.get("event_id") or q["id"]) not in events]
            # yes and no answers in turn, then the least used video, then the least used wording of this type
            q = min(free, key=lambda q: (values[q["answer"].get("value")], videos[type_, q["video"]], videos[q["video"]],
                                         words[type_, q.get("wording")]))
            events.add(q.get("event_id") or q["id"])
            values[q["answer"].get("value")] += 1
            videos.update([q["video"], (type_, q["video"])])
            words[type_, q.get("wording")] += 1
            chosen[type_].append(q["id"])
    # the i-th of n questions of a type sits at (i + 0.5) / n of the file
    place = [((i + 0.5) / len(ids), t, x) for t, ids in chosen.items() for i, x in enumerate(ids)]
    return [x for *_, x in sorted(place)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "eval/agent_dev40_v1.json")
    out = p.parse_args().out
    if out.exists():
        raise SystemExit(f"{out} exists; eval files are never changed, write a new version")
    h = load_settings().eval.harness
    tuning = {v["video_id"] for v in json.loads(h.groups.read_text())["tuning"]}
    qs = [q for q in json.loads(h.questions["dev"].read_text())["questions"] if q["video"] in tuning]
    ids = pick(qs)
    out.write_text(json.dumps({"seed": SEED, "questions_file": h.questions["dev"].name, "counts": COUNTS, "ids": ids}, indent=1) + "\n")
    by_id = {q["id"]: q for q in qs}
    for name, part in (("all", ids), ("first 20", ids[:20])):
        rows = [by_id[i] for i in part]
        print(name, len(rows), dict(Counter(q["type"] for q in rows)), dict(Counter(q.get("wording") for q in rows)),
              dict(Counter(q["answer"].get("value") for q in rows)), len({q["video"] for q in rows}), "videos")


if __name__ == "__main__":
    main()
