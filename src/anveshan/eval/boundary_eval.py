"""Stage 7b Part C3: test find_boundaries alone, on answers a RAG run already gave.

    uv run python -m anveshan.eval.boundary_eval --first            # 10 items, both frame styles, and a page to read
    uv run python -m anveshan.eval.boundary_eval [--yes]            # all of them, with tools.boundaries.frame_style

Groups, from eval.boundary_eval.answers_from (tuning videos): near-misses (0 < IoU < 0.5) should become correct, correct
times should stay correct, wrong moments whose range doesn't touch the event and "never" questions should give "no".
The number that counts is fixed minus broken. Writes runs/boundaries/<step>/<style>/: items.jsonl, summary.md, page.html.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import html
import json
import logging
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from anveshan.agent.action import Action, action_text
from anveshan.agent.timing import ranges, refine
from anveshan.config import Settings, load_settings
from anveshan.eval import metrics as M
from anveshan.eval.caption_stats import paired_bootstrap
from anveshan.ingest.runlog import git_info, run_folder, start_run, write_json_atomic
from anveshan.tools.context import ToolContext
from anveshan.tools.registry import call_tool

TIME_GROUPS = ("near", "correct", "wrong_touching", "wrong_far")
STYLES = ("strip", "labelled")


@dataclass
class Item:
    id: str
    group: str  # near | correct | wrong_touching | wrong_far | never
    video: str
    question: str
    duration: float
    spans: list[list[float]]  # correct moments; empty for never
    start: float  # the first answer; for never, the range to look at
    end: float
    reason: str = ""
    captions: list[str] = field(default_factory=list)


def group_of(iou: float, touches: bool, main_iou: float) -> str:
    if M.reaches(iou, main_iou):
        return "correct"
    return "near" if iou > 0 else "wrong_touching" if touches else "wrong_far"


def load_items(s: Settings, durations: dict[str, float]) -> list[Item]:
    c, b, main = s.eval.boundary_eval, s.tools.boundaries, s.eval.harness.main_iou
    questions = {q["id"]: q for q in json.loads(s.eval.harness.questions["dev"].read_text())["questions"]}
    out = []
    for tr in map(json.loads, (c.answers_from / "traces.jsonl").read_text().splitlines()):
        q, a = questions[tr["id"]], tr["answer"]
        dur, spans = durations[q["video"]], q["answer"].get("spans", [])
        if q["type"] == "never":
            rng = random.Random(f"{c.seed}|{q['id']}")
            start = rng.uniform(0, max(0.0, dur - c.never_span_s))
            out.append(Item(q["id"], "never", q["video"], q["question"], dur, [], start, min(dur, start + c.never_span_s)))
        elif q["answer"]["kind"] == "time" and a and a["kind"] == "time":
            cited = {h["handle"]: h["text"] for h in tr["hits"]}
            touch = any(min(z, y) > max(x, w) for x, z in ranges(a["start_s"], a["end_s"], dur, b) for w, y in spans)
            out.append(Item(q["id"], group_of(M.best_iou((a["start_s"], a["end_s"]), spans), touch, main), q["video"],
                            q["question"], dur, spans, a["start_s"], a["end_s"], a["reason"],
                            [cited[h] for h in a["evidence"]]))
    return out


def first_items(items: list[Item], sizes: dict[str, int], seed: int) -> list[Item]:
    """A seeded few of each group, from as many different videos as possible."""
    pool = sorted(items, key=lambda i: i.id)
    random.Random(seed).shuffle(pool)
    used, out = defaultdict(int), []
    for group, n in sizes.items():
        have = [i for i in pool if i.group.startswith(group)]
        for _ in range(min(n, len(have))):
            i = min(have, key=lambda x: used[x.video])  # min keeps the shuffled order on ties
            have.remove(i)
            used[i.video] += 1
            out.append(i)
    return out


async def run_item(s: Settings, conn, client, it: Item, act: Action, main_iou: float) -> dict:
    ctx = ToolContext(s, conn, "dev", "gemini", it.video, vision_client=client, surface="trial")
    row = {"id": it.id, "group": it.group, "video": it.video, "question": it.question, "action": act.text,
           "spans": it.spans, "before": [it.start, it.end], "action_cost_usd": act.cost_usd}
    if act.text is None:
        return row | {"after": row["before"], "looks": [], **_scores(it, it.start, it.end, main_iou)}

    async def look(a: float, z: float):
        return (await call_tool(ctx, "find_boundaries", {"from_s": a, "to_s": z, "action": act.text})).result

    if it.group == "never":
        looks, after = [{"role": "both", "from_s": it.start, "to_s": it.end, "result": await look(it.start, it.end)}], None
    else:
        r = await refine(look, it.start, it.end, it.duration, s.tools.boundaries)
        looks, after = r.looks, [r.start, r.end]
    for x, rec in zip(looks, ctx.trace, strict=True):
        x |= {"result": x["result"] and x["result"].model_dump(mode="json"), "error": rec["error"], "text": rec["rendered"],
              **{k: rec[k] for k in ("tokens_in", "tokens_out", "cost_usd", "cached")},
              "latency_s": ((rec["result"] or {}).get("usage") or {}).get("latency_s")}
    return row | {"after": after, "looks": looks, **_scores(it, *(after or (None, None)), main_iou)}


def _scores(it: Item, start: float | None, end: float | None, main_iou: float) -> dict:
    if not it.spans:
        return {}
    a, b = M.best_iou((it.start, it.end), it.spans), M.best_iou((start, end), it.spans)
    return {"iou_before": a, "iou_after": b, "ok_before": M.reaches(a, main_iou), "ok_after": M.reaches(b, main_iou)}


def saw(row: dict) -> bool:
    return any(x["result"] and x["result"]["visible"] == "yes" for x in row["looks"])


# ---------------------------------------------------------------- report


def summary_md(rows: list[dict], style: str, n_boot: int, seed: int) -> str:
    timed = [r for r in rows if r["group"] in TIME_GROUPS]
    out = [f"# find_boundaries alone, {style}, {len(rows)} items", "",
           "| Group | Items | Saw the action | Mean IoU before | after | Correct before | after | Fixed | Broken |",
           "|" + "---|" * 9]
    kinds = {f"of these, {k} questions": [r for r in timed if r["id"].startswith(f"{k}-")] for k in M.TIME_TYPES}
    for g in (*TIME_GROUPS, "all with a time", *kinds, "never"):
        rs = timed if g == "all with a time" else kinds[g] if g in kinds else [r for r in rows if r["group"] == g]
        if not rs:
            continue
        line = f"| {g} | {len(rs)} | {sum(map(saw, rs))} |"
        if g != "never":
            line += (f" {sum(r['iou_before'] for r in rs) / len(rs):.2f} | {sum(r['iou_after'] for r in rs) / len(rs):.2f} | "
                     f"{sum(r['ok_before'] for r in rs)} | {sum(r['ok_after'] for r in rs)} | "
                     f"{sum(r['ok_after'] and not r['ok_before'] for r in rs)} | {sum(r['ok_before'] and not r['ok_after'] for r in rs)} |")
        else:
            line += " | | | | | |"
        out.append(line)
    per_video = defaultdict(list)
    for r in timed:
        per_video[r["video"]].append(r)

    def stat(which: str, videos: list[str]) -> float:
        xs = [r[f"ok_{which}"] for v in videos for r in per_video[v]]
        return sum(xs) / len(xs)

    if len(per_video) > 1:
        b = paired_bootstrap(sorted(per_video), stat, n_boot, seed, models=("after", "before"))
        net = sum(r["ok_after"] - r["ok_before"] for r in timed)
        out += ["", (f"**Fixed minus broken: {net:+d}** of {len(timed)}, {100 * b['diff']:+.1f} points "
                     f"[{100 * b['ci_low']:+.1f}, {100 * b['ci_high']:+.1f}], resampled by video ({len(per_video)} videos).")]
    looks = [x for r in rows for x in r["looks"]]
    paid = [x for x in looks if x["cost_usd"] is not None and not x["cached"]]
    out += ["", f"- Looks: {len(looks)}, {len(looks) / len(rows):.1f} per item; {sum(bool(x['error']) for x in looks)} without a valid reply"]
    for role, edge in (("earlier", "starts_before"), ("later", "ends_after")):
        cut = [x for x in looks if x["role"] in ("both", {"earlier": "start", "later": "end"}[role]) and x["result"] and x["result"][edge]]
        extra = [x for x in looks if x["role"] == role]
        out.append(f"- Cut off, so look {role}: {len(cut)} looks; {len(extra)} second looks, "
                   f"{sum(bool(x['result']) and x['result']['visible'] == 'yes' for x in extra)} saw the action")
    if paid:
        n = len(paid)
        lat = sorted(x["latency_s"] or 0 for x in paid)
        out.append(f"- Per paid look: {sum(x['tokens_in'] for x in paid) / n:.0f} tokens in, {sum(x['tokens_out'] for x in paid) / n:.0f} out, "
                   f"${sum(x['cost_usd'] for x in paid) / n:.5f}, median {lat[n // 2]:.1f} s")
    out.append(f"- Cost of this run: ${sum(x['cost_usd'] or 0 for x in looks) + sum(r['action_cost_usd'] for r in rows):.4f}")
    return "\n".join(out) + "\n"


def page(s: Settings, runs: dict[str, list[dict]], paths: dict[str, Path], width: int = 150) -> str:
    """The replies next to the frames. Green: inside a correct moment. Blue border: what the tool answered."""
    import cv2

    from anveshan.caption.clips import resize_frames
    from anveshan.tools.zoom import sample_span

    e, frames, out = html.escape, {}, []
    for i, first in enumerate(next(iter(runs.values()))):
        spans = ", ".join(f"{a:.1f}–{b:.1f} s" for a, b in first["spans"]) or "never happens"
        out.append(f"<h2>{i + 1}. {e(first['question'])}</h2><p>{e(first['group'])} · {e(first['id'])}<br>"
                   f"<b>correct:</b> {spans} · <b>{'range' if not first['spans'] else 'first answer'}:</b> "
                   f"{first['before'][0]:.1f}–{first['before'][1]:.1f} s<br><b>looked for:</b> {e(str(first['action']))}</p>")
        for style, rows in runs.items():
            r = rows[i]
            if r["spans"]:
                out.append(f"<h3>{style}: IoU {r['iou_before']:.2f} → {r['iou_after']:.2f} ({r['after'][0]:.1f}–{r['after'][1]:.1f} s)</h3>")
            else:
                out.append(f"<h3>{style}: {'SAW IT (false)' if saw(r) else 'not seen'}</h3>")
            for x in r["looks"]:
                res = x["result"]
                out.append(f"<pre>{e(x['role'])}: {e(x['text'] or '')}</pre>")
                if not res:
                    continue
                a, b, n = res["start_s"], res["end_s"], res["n_frames"]
                key = (r["video"], round(a, 3), round(b, 3), n)
                if key not in frames:
                    imgs = sample_span(paths[r["video"]], a, b, n)[0]
                    small = resize_frames(imgs, width / imgs[0].shape[1], "linear")
                    frames[key] = [base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()
                                   for im in small]
                cells = []
                for k, im in enumerate(frames[key], 1):
                    mid = a + (k - 0.5) * (b - a) / n
                    good = any(p <= mid <= q for p, q in r["spans"])
                    told = res["visible"] == "yes" and res["first_frame"] <= k <= res["last_frame"]
                    cells.append(f"<figure class='{'good ' if good else ''}{'told' if told else ''}'><img src='data:image/jpeg;base64,{im}'>"
                                 f"<figcaption>{k} · {mid:.1f} s</figcaption></figure>")
                out.append("<div>" + "".join(cells) + "</div>")
    css = ("body{font:14px sans-serif;margin:24px;background:#fff;color:#111}div{display:flex;flex-wrap:wrap;gap:4px}"
           "figure{margin:0;border:4px solid #ddd}figcaption{padding:2px 4px;background:#eee}.good figcaption{background:#7fd694}"
           ".told{border-color:#2563eb}img{display:block}pre{white-space:pre-wrap;background:#f6f6f6;padding:8px}h2{margin-top:40px}")
    return (f"<!DOCTYPE html><meta charset='utf-8'><title>find_boundaries</title><style>{css}</style><p>Green label: inside a correct "
            "moment. Blue border: the frames the tool answered.</p>" + "".join(out))


def examples(rows: list[dict], n: int = 5) -> list[dict]:
    """The n largest fixes and the n largest breaks."""
    timed = sorted((r for r in rows if r["spans"]), key=lambda r: r["iou_before"] - r["iou_after"])
    return [r for r in timed if r["ok_after"] and not r["ok_before"]][:n] + \
           [r for r in reversed(timed) if r["ok_before"] and not r["ok_after"]][:n]


async def main_async(args) -> int:
    from anveshan.caption.clients import make_client
    from anveshan.index import db
    from anveshan.ingest.videos import load_videos

    s = load_settings()
    c, h = s.eval.boundary_eval, s.eval.harness
    conn = db.connect(s)
    items = load_items(s, {r[0]: float(r[1]) for r in conn.execute("SELECT video_id, duration_s FROM videos").fetchall()})
    if args.first:
        items = first_items(items, c.first_n, c.seed)
    styles = STYLES if args.first else (s.tools.boundaries.frame_style,)
    est = sum(len(items) * c.usd_per_item[x] for x in styles)
    print(f"{len(items)} items, {' and '.join(styles)}, estimated ${est:.2f}")
    if est > h.cost_confirm_usd and not args.yes:
        print(f"above ${h.cost_confirm_usd:g}: run again with --yes to go ahead")
        return 2
    client = make_client("gemini", s)
    await client.check()
    run_dir = start_run(s.paths.runs, run_folder("boundaries", "first" if args.first else "all", "-".join(styles)), "boundary_eval")
    write_json_atomic({"command": sys.argv, "git": git_info(), "config": {"boundaries": s.tools.boundaries.model_dump(),
                       "boundary_eval": c.model_dump(mode="json"), "action": s.action.model_dump(), "zoom": s.tools.zoom.model_dump()},
                       "items": [i.id for i in items]}, run_dir / "manifest.json")
    limit, text = asyncio.Semaphore(c.concurrency), []
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    async def write_action(it: Item) -> Action:
        async with limit:
            return await action_text(s, client, "gemini", it.question, it.reason, it.captions)

    async def one(cfg: Settings, it: Item, act: Action) -> dict:
        async with limit:
            return await run_item(cfg, conn, client, it, act, h.main_iou)

    async def one_style(style: str) -> list[dict]:
        b = s.tools.boundaries.model_copy(update={"frame_style": style})
        cfg = s.model_copy(update={"tools": s.tools.model_copy(update={"boundaries": b})})
        paid = 1.0 if style == styles[0] else 0.0  # the actions are paid for once
        return await asyncio.gather(*(one(cfg, i, replace(a, cost_usd=a.cost_usd * paid)) for i, a in zip(items, actions, strict=True)))

    actions = await asyncio.gather(*(write_action(i) for i in items))  # once, so both styles look for the same thing
    runs = dict(zip(styles, await asyncio.gather(*map(one_style, styles)), strict=True))
    for style in styles:
        (run_dir / f"items_{style}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in runs[style]))
        text.append(summary_md(runs[style], style, c.n_boot, c.seed))
    conn.close()
    (run_dir / "summary.md").write_text("\n".join(text))
    shown = runs if args.first else {styles[0]: examples(runs[styles[0]])}
    (run_dir / "page.html").write_text(page(s, shown, {v.video_id: v.path for v in load_videos(s, "dev")}))
    print("\n".join(text) + f"\n{run_dir}/page.html")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m anveshan.eval.boundary_eval")
    p.add_argument("--first", action="store_true", help="a few items with both frame styles")
    p.add_argument("--yes", action="store_true", help="run even above the cost limit")
    return asyncio.run(main_async(p.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
