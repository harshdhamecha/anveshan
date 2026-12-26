"""Stage 6, Stop 2: a static HTML page to check a sample of test questions against the videos.

    uv run python -m anveshan.eval.question_review_page eval/questions_test_v2.json

One card per event: its three wordings, the saved answer, the video with buttons that jump to the
right moment, and every UCA sentence of the video. Verdicts (keep / fix / drop, with a note) stay in
the browser and are exported as question_verdicts.json. It shows no system's answers.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from collections import Counter
from pathlib import Path

from anveshan.config import load_settings
from anveshan.eval.questions import Event, load_events
from anveshan.ingest.runlog import new_run_dir, run_folder

WORDINGS = ("easy", "medium", "hard")
BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}


def group_events(questions: list[dict]) -> list[dict[str, dict]]:
    """Level 1-3 questions as one {wording: question} per event, in file order."""
    out: dict[str, dict[str, dict]] = {}
    for q in questions:
        if q["level"]:
            out.setdefault(q["event_id"], {})[q["wording"]] = q
    return list(out.values())


def subtype(q: dict) -> str:
    """Halves that are sampled equally: yes/no for order, same/other category for never."""
    if q["type"] == "order":
        return q["answer"]["value"]
    return str(q["source"]["same_category"]) if q["type"] == "never" else ""


def sample_events(events: list[dict[str, dict]], sizes: dict[str, int], seed: int) -> list[dict[str, dict]]:
    """A seeded sample per type, split evenly over its subtypes, that prefers videos not used yet."""
    rng = random.Random(f"{seed}-review")
    used: Counter[str] = Counter()
    out = []
    for kind, size in sizes.items():
        pools: dict[str, list] = {}
        for e in events:
            if e["easy"]["type"] == kind:
                pools.setdefault(subtype(e["easy"]), []).append(e)
        for n, (_, pool) in enumerate(sorted(pools.items())):
            want = size // len(pools) + (n < size % len(pools))
            if len(pool) < want:
                raise ValueError(f"{kind}: {want} events wanted, {len(pool)} available")
            rng.shuffle(pool)
            for _ in range(want):
                e = min(pool, key=lambda e: used[e["easy"]["video"]])  # first one among equals
                pool.remove(e)
                used[e["easy"]["video"]] += 1
                out.append(e)
    return out


def card(event: dict[str, dict], uca: list[Event], video_url: str) -> dict:
    """What the page needs for one event."""
    q = event["easy"]
    kind, by_idx = q["type"], {e.idx: e for e in uca}

    def moment(label: str, e: Event) -> dict:
        return {"label": label, "start": e.start, "end": e.end, "text": e.sentence}

    ids = q["source"]["sentence_ids"]
    if kind == "find":
        answer = "the time(s) listed under the video"
        moments = [moment("Answer", by_idx[ids[0]])]
        extra = {i for w in WORDINGS for i in event[w]["source"]["match_ids"]} - {ids[0]}
        for i in sorted(extra, key=lambda i: by_idx[i].start):
            where = [w for w in WORDINGS if i in event[w]["source"]["match_ids"]]
            moments.append(moment(f"Also accepted ({', '.join(where)})", by_idx[i]))
    elif kind == "next":
        answer = "the event listed under the video as the answer"
        moments = [moment("The event asked about", by_idx[ids[0]])]
        moments += [moment("Answer: what comes next", by_idx[i]) for i in ids[1:]]
    elif kind == "order":
        answer = q["answer"]["value"]
        moments = [moment("Named first", by_idx[ids[0]]), moment("Named second", by_idx[ids[1]])]
    else:
        answer = "not found: this must never happen in the video"
        moments = []
    return {"id": q["event_id"], "type": kind, "video": q["video"], "url": video_url, "answer": answer,
            "wordings": {w: event[w]["question"] for w in WORDINGS}, "moments": moments,
            "borrowed": q["source"]["sentences"][0] if kind == "never" else None,
            "uca": [[e.start, e.end, e.sentence] for e in uca]}


def playable(video: Path, out_dir: Path) -> Path:
    """The video itself, or an H.264 copy in out_dir if browsers can't play its codec."""
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout.strip()
    if codec in BROWSER_CODECS:
        return video
    out = out_dir / f"{video.stem}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    return out


def render(cards: list[dict], source: str, lead_s: float) -> str:
    data = json.dumps({"items": cards, "source": source, "lead": lead_s}, ensure_ascii=False)
    return PAGE.replace("/*DATA*/null", data.replace("</", "<\\/"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", type=Path)
    args = ap.parse_args(argv)
    settings = load_settings()
    cfg = settings.eval.questions
    questions = json.loads(args.questions.read_text())["questions"]
    split = questions[0]["split"]
    uca = load_events(settings, split)
    videos = {p.stem: p for p in (settings.paths.eval_videos / split).rglob("*.mp4")}
    sample = sample_events(group_events(questions), cfg.review_sizes, cfg.seed)
    run_dir = new_run_dir(settings.paths.runs, run_folder("questions", "review"))
    urls = {v: os.path.relpath(playable(videos[v], run_dir), run_dir) for v in sorted({e["easy"]["video"] for e in sample})}
    cards = [card(e, uca[e["easy"]["video"]], urls[e["easy"]["video"]]) for e in sample]
    page = run_dir / "review.html"
    page.write_text(render(cards, args.questions.name, cfg.review_lead_s))
    print(f"{len(cards)} events from {len(urls)} videos: {page}")
    return 0


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Question check</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1f2328;--muted:#5f6670;--line:#dcdcd6;--acc:#1d5fbf;--soft:#eef3fb;--keep:#1e7a3c;--fix:#8a6d00;--drop:#b3261e}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
h1{font-size:16px;margin:0}h2{font-size:13px;color:var(--muted);margin:16px 0 4px}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:5px;cursor:pointer}
button:hover{border-color:var(--acc)}button:focus-visible,textarea:focus-visible,summary:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
#export{margin-left:auto;background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
#dots{display:flex;flex-wrap:wrap;gap:4px;padding:10px 16px 0;max-width:1400px;margin:0 auto}
#dots button{width:32px;padding:2px 0;font-size:12px}#dots .cur{outline:2px solid var(--ink);outline-offset:1px}
.keep.on{background:var(--keep);border-color:var(--keep);color:#fff}.fix.on{background:var(--fix);border-color:var(--fix);color:#fff}.drop.on{background:var(--drop);border-color:var(--drop);color:#fff}
main{display:grid;grid-template-columns:minmax(320px,1fr) minmax(320px,1fr);gap:16px;padding:12px 16px 32px;max-width:1400px;margin:0 auto}
@media(max-width:820px){main{grid-template-columns:1fr}}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;min-width:0}
video{width:100%;max-height:60vh;background:#000;border-radius:4px}
.sel{border-color:var(--acc);background:var(--soft);font-weight:600}
.meta{color:var(--muted);font-size:13px}.guide{background:var(--soft);border-left:3px solid var(--acc);padding:8px 10px;margin:0 0 8px}
dl{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:0}dt{color:var(--muted)}dd{margin:0;font-weight:600;overflow-wrap:anywhere}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}.big button{padding:9px 20px;font-weight:600}
.mom{display:grid;grid-template-columns:auto 1fr;gap:10px;align-items:start;margin:6px 0}.mom b{display:block;font-size:13px}
textarea{width:100%;min-height:60px;margin-top:8px;font:inherit;padding:6px;border:1px solid var(--line);border-radius:5px;background:var(--card);color:var(--ink)}
details{margin-top:12px}summary{cursor:pointer}.uca button{padding:1px 7px;font-size:12px;font-variant-numeric:tabular-nums}
</style></head><body>
<header><h1>Question check</h1><span id="prog"></span><span class="meta" id="warn" role="status"></span><button id="export">Export verdicts</button></header>
<nav id="dots" aria-label="Questions"></nav>
<main><section><video id="v" controls muted preload="metadata"></video>
<div class="row" id="speed"></div><p class="meta" id="vid"></p><div id="moments"></div>
<details id="ucabox"><summary>All annotated events in this video</summary><div class="uca" id="uca"></div></details></section>
<section><p class="guide" id="guide"></p><h2>Questions</h2><dl id="words"></dl><h2>Saved answer</h2><div id="answer"></div>
<h2>Your verdict</h2><div class="row big"><button class="keep" data-v="keep">Keep (1)</button><button class="fix" data-v="fix">Fix (2)</button><button class="drop" data-v="drop">Drop (3)</button></div>
<textarea id="note" aria-label="Note" placeholder="For fix or drop: what is wrong? Say which wording, or the right time."></textarea>
<div class="row"><button id="stamp">Add the current video time to the note</button></div>
<div class="row"><button id="prev">Previous</button><button id="next">Next</button></div></section></main>
<script>
const DATA = /*DATA*/null, N = DATA.items.length, KEY = "question_review_" + DATA.source + "_" + DATA.items.map(i => i.id).join(",");
const $ = id => document.getElementById(id), v = $("v");
const NAMES = {find: "When did it happen?", next: "What happened next?", order: "Did A happen before B?", never: "Never happens."};
const GUIDE = {
  find: "Play the answer. Do all three questions describe it, and is the time right? If the same thing clearly happens at another time too, choose Fix and add that time.",
  next: "Play the event asked about and keep watching. Is the saved answer really the next thing that happens? If something else clearly happens first, choose Fix or Drop.",
  order: "Play both moments. Is the yes/no answer right, and do all three questions describe these two moments?",
  never: "Skim the whole video (use 4x). Does anything in it fit one of the questions? If yes, choose Drop and add the time. If not, Keep."};
let st = {}, cur = 0, stop = null, rate = 1;
try { st = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { $("warn").textContent = "This browser can't save your progress. Export before closing."; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) { $("warn").textContent = "Progress was not saved. Export before closing."; } };
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const clock = t => Math.floor(t / 60) + ":" + (t % 60).toFixed(1).padStart(4, "0");
const get = () => st[DATA.items[cur].id] || {};
function play(start, end) { stop = end; v.currentTime = Math.max(0, start - DATA.lead); v.playbackRate = rate; v.play().catch(() => {}); }
v.ontimeupdate = () => { if (stop !== null && v.currentTime >= stop) { stop = null; v.pause(); } };
v.onerror = () => { $("warn").textContent = "The video could not be loaded. Keep this page in its folder."; };
v.onloadedmetadata = () => { v.playbackRate = rate; v.onratechange(); $("vid").textContent = DATA.items[cur].video + ", " + clock(v.duration) + " long"; };
[1, 2, 4].forEach(r => { const b = el("button", r + "x"); b.dataset.r = r; b.onclick = () => { rate = r; v.playbackRate = r; }; $("speed").append(b); });
v.onratechange = () => document.querySelectorAll("[data-r]").forEach(b => { const on = +b.dataset.r === v.playbackRate; b.classList.toggle("sel", on); b.setAttribute("aria-pressed", on); });
const whole = el("button", "Play whole video"); whole.onclick = () => play(0, null); $("speed").append(whole);
DATA.items.forEach((it, k) => { const b = el("button", k + 1); b.onclick = () => show(k); $("dots").append(b); });
function marks() {
  [...$("dots").children].forEach((b, k) => { const x = (st[DATA.items[k].id] || {}).verdict;
    b.className = (x ? x + " on" : "") + (k === cur ? " cur" : ""); b.title = NAMES[DATA.items[k].type] + (x ? ": " + x : ""); });
  document.querySelectorAll("[data-v]").forEach(b => { const on = get().verdict === b.dataset.v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
  $("prog").textContent = DATA.items.filter(i => (st[i.id] || {}).verdict).length + " of " + N + " checked";
}
function show(k) {
  cur = k; const it = DATA.items[k]; stop = null; rate = 1;
  if (v.getAttribute("src") !== it.url) { v.src = it.url; $("vid").textContent = it.video; } else { v.pause(); v.playbackRate = 1; }
  $("guide").textContent = (k + 1) + ". " + NAMES[it.type] + " " + GUIDE[it.type];
  $("words").replaceChildren(...Object.entries(it.wordings).flatMap(([w, q]) => [el("dt", w), el("dd", q)]));
  $("answer").replaceChildren(el("div", it.answer));
  if (it.borrowed) $("answer").append(el("div", "Taken from another video: " + it.borrowed, "meta"));
  $("moments").replaceChildren(...it.moments.map(m => { const d = el("div", null, "mom"), b = el("button", "Play " + clock(m.start) + " to " + clock(m.end)), t = el("div");
    b.onclick = () => play(m.start, m.end); t.append(el("b", m.label), el("span", m.text)); d.append(b, t); return d; }));
  $("uca").replaceChildren(...it.uca.map(([s, e, text]) => { const d = el("div", null, "mom"), b = el("button", clock(s) + " to " + clock(e));
    b.onclick = () => play(s, e); d.append(b, el("span", text)); return d; }));
  $("ucabox").open = it.type === "never"; $("note").value = get().note || ""; marks();
}
function set(x) { st[DATA.items[cur].id] = {...get(), ...x}; save(); marks(); }
document.querySelectorAll("[data-v]").forEach(b => b.onclick = () => set({verdict: b.dataset.v}));
$("note").oninput = () => set({note: $("note").value});
$("stamp").onclick = () => { $("note").value = ($("note").value + " " + clock(v.currentTime) + " (" + v.currentTime.toFixed(1) + " s)").trim(); set({note: $("note").value}); };
$("prev").onclick = () => show((cur + N - 1) % N); $("next").onclick = () => show((cur + 1) % N);
document.onkeydown = e => { if (e.target.tagName === "TEXTAREA" || e.ctrlKey || e.metaKey || e.altKey) return;
  const x = {1: "keep", 2: "fix", 3: "drop"}[e.key]; if (x) set({verdict: x}); };
$("export").onclick = () => {
  const left = DATA.items.filter(i => !(st[i.id] || {}).verdict).length;
  $("warn").textContent = left ? "Exported, with " + left + " not checked yet." : "Exported.";
  const out = {source: DATA.source, items: DATA.items.map(i => ({event_id: i.id, type: i.type, verdict: null, note: "", ...st[i.id]}))};
  const a = el("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "question_verdicts.json"; document.body.append(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
};
const first = DATA.items.findIndex(i => !(st[i.id] || {}).verdict); show(first < 0 ? 0 : first);
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
