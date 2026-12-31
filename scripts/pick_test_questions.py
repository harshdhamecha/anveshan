"""Stage 8: the 1000 test questions the final runs use, and the test videos kept out of them (eval/agent_test1000_v1.json).

    uv run python scripts/pick_test_questions.py [--n 1000] [--questions F] [--out F]

Whole videos are picked: a video is in with every question it has, or it is held out and no run sees it. The picked videos
have exactly N questions, with types, wordings, yes/no answers and video categories in the shares of the full set. Only the
seed and those counts decide, never an answer or a score. No model, database or network is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from anveshan.config import ROOT

SEED = 42
STARTS = 20  # searches from different random picks; the best result is kept
STEPS = 20000  # swaps tried per search
Key = tuple


def features(q: dict) -> list[Key]:
    """What the picked questions must have in the same shares as the full set."""
    return [("type", q["type"], q.get("wording"), q["answer"].get("value")), ("category", q["category"])]


def pick_videos(questions: list[dict], n: int, seed: int = SEED, starts: int = STARTS, steps: int = STEPS) -> set[str]:
    """Videos with exactly n questions together, as close to the full set's shares as the search finds."""
    per_video: dict[str, Counter] = defaultdict(Counter)
    size, category = Counter(), {}
    for q in questions:
        per_video[q["video"]].update(features(q))
        size[q["video"]] += 1
        category[q["video"]] = q["category"]
    if not 0 < n < len(questions):
        raise SystemExit(f"--n must be between 1 and {len(questions) - 1}")
    share = n / len(questions)
    for v, c in category.items():
        per_video[v]["videos", c] = 1  # as many videos of each category as its share, not only questions
    target = Counter()
    for c in per_video.values():
        target.update(c)
    target = {k: x * share for k, x in target.items()}

    def cost(have: Counter, total: int) -> float:
        return sum((have[k] - t) ** 2 / t for k, t in target.items()) + 10 * abs(total - n)

    rng, videos, best = random.Random(seed), sorted(per_video), None
    for _ in range(starts):
        chosen = set(rng.sample(videos, round(share * len(videos))))
        have, total = Counter(), sum(size[v] for v in chosen)
        for v in chosen:
            have.update(per_video[v])
        now = cost(have, total)
        for _ in range(steps):
            # put one video in, take one out, or both
            move = rng.choice(("swap", "swap", "in", "out"))
            out = rng.choice(sorted(chosen)) if move != "in" and chosen else None
            rest = [v for v in videos if v not in chosen]
            into = rng.choice(rest) if move != "out" and rest else None
            new, new_total = have.copy(), total
            if into:
                new.update(per_video[into])
                new_total += size[into]
            if out:
                new.subtract(per_video[out])
                new_total -= size[out]
            if (c := cost(new, new_total)) < now:
                chosen = (chosen | ({into} if into else set())) - {out}
                have, total, now = new, new_total, c
        if total == n and (best is None or now < best[0]):
            best = (now, chosen)
    if best is None:
        raise SystemExit(f"found no videos with exactly {n} questions; try another --n")
    return best[1]


def fair_order(questions: list[dict], seed: int = SEED) -> list[dict]:
    """Every type and wording evenly spread through the file, so its first questions are a fair smaller set."""
    groups = defaultdict(list)
    for q in sorted(questions, key=lambda q: hashlib.sha256(f"{seed}{q['id']}".encode()).hexdigest()):
        groups[q["type"], q.get("wording") or ""].append(q)
    place = [((i + 0.5) / len(g), k, q["id"], q) for k, g in groups.items() for i, q in enumerate(g)]
    return [q for *_, q in sorted(place, key=lambda x: x[:3])]


def shares(full: list[dict], part: list[dict]) -> str:
    out = []
    for name, of in (("type", lambda q: q["type"]), ("wording", lambda q: q.get("wording") or "none"),
                     ("yes/no answer", lambda q: q["answer"].get("value") or "none"), ("category", lambda q: q["category"])):
        a, b = Counter(map(of, full)), Counter(map(of, part))
        out.append(f"\n{name:15}{'full':>6}{'share':>8}{'picked':>8}{'share':>8}")
        out += [f"{k:15}{a[k]:6}{a[k] / len(full):8.1%}{b[k]:8}{b[k] / len(part):8.1%}" for k in sorted(a, key=lambda k: -a[k])]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--questions", type=Path, default=ROOT / "eval/questions_test_v3.json")
    p.add_argument("--out", type=Path, default=ROOT / "eval/agent_test1000_v1.json")
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; eval files are never changed, write a new version")
    questions = json.loads(args.questions.read_text())["questions"]
    chosen = pick_videos(questions, args.n)
    picked = fair_order([q for q in questions if q["video"] in chosen])
    held_out = sorted({q["video"] for q in questions} - chosen)
    args.out.write_text(json.dumps({
        "seed": SEED, "questions_file": args.questions.name,
        "note": "whole videos, in the full set's shares of type, wording, answer and category; held_out_videos: never in these runs",
        "videos": sorted(chosen), "held_out_videos": held_out, "ids": [q["id"] for q in picked]}, indent=1) + "\n")
    print(f"{len(picked)} questions about {len(chosen)} videos; held out: {len(held_out)} videos, "
          f"{len(questions) - len(picked)} questions\n{shares(questions, picked)}\n\n{args.out}")


if __name__ == "__main__":
    main()
