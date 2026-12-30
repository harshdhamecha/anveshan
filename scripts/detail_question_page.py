"""Stage 7b: a static page to check drafted yes/no detail questions against the footage, answer first.

    uv run python scripts/detail_question_page.py <draft.json>

The page is written next to the draft. The person answers from the video before the drafted answer and the captions of
that moment are shown, so the draft can't steer them. Answers stay in the browser; Export saves detail_verdicts.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import polars as pl

from anveshan.config import load_settings
from anveshan.eval.question_review_page import playable


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("draft", type=Path)
    draft = p.parse_args().draft.resolve()
    s = load_settings()
    doc = json.loads(draft.read_text())
    tuning = {v["video_id"] for v in json.loads(s.eval.harness.groups.read_text())["tuning"]}
    if other := {q["video"] for q in doc["questions"]} - tuning:
        raise SystemExit(f"not tuning videos: {sorted(other)}")
    if len({q["id"] for q in doc["questions"]}) != len(doc["questions"]):
        raise SystemExit("two questions share an id")
    videos = {f.stem: f for f in (s.paths.eval_videos / "dev").rglob("*.mp4")}
    caps = pl.read_parquet(s.paths.captions / doc["captions"] / "dev/events.parquet").filter(~pl.col("is_duplicate"))
    urls = {v: os.path.relpath(playable(videos[v], draft.parent), draft.parent) for v in {q["video"] for q in doc["questions"]}}
    items = []
    for q in doc["questions"]:
        a, b = q["look"]
        near = caps.filter((pl.col("video_id") == q["video"]) & (pl.col("event_start") < b) & (pl.col("event_end") > a)).sort("event_start")
        items.append({**{k: q[k] for k in ("id", "video", "question", "look", "why")}, "answer": q["answer"]["value"],
                      "url": urls[q["video"]], "captions": [f"{r['event_start']:.0f}–{r['event_end']:.0f} s: {r['who']} {r['action']}"
                                                            for r in near.iter_rows(named=True)]})
    out = draft.parent / "check.html"
    out.write_text(PAGE.replace("/*DATA*/null", json.dumps({"source": draft.parent.name, "items": items}, ensure_ascii=False).replace("</", "<\\/")))
    print(len(items), "questions:", out)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Detail question check</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1f2328;--muted:#5f6670;--line:#dcdcd6;--acc:#1d5fbf;--soft:#eef3fb;--ok:#1e7a3c;--bad:#b3261e}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:16px;margin:0}h2{font-size:21px;line-height:1.35;margin:4px 0 14px}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:5px;cursor:pointer}
button:hover{border-color:var(--acc)}button:focus-visible,textarea:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
#export{margin-left:auto;background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
#dots{display:flex;flex-wrap:wrap;gap:4px;padding:10px 16px 0;max-width:1400px;margin:0 auto}#dots button{width:34px;padding:2px 0;font-size:12px}
#dots .done{background:var(--soft);border-color:var(--acc)}#dots .differs{background:var(--bad);border-color:var(--bad);color:#fff}#dots .cur{outline:2px solid var(--ink);outline-offset:1px}
main{display:grid;grid-template-columns:minmax(320px,3fr) minmax(300px,2fr);gap:16px;padding:12px 16px 32px;max-width:1400px;margin:0 auto}
@media(max-width:820px){main{grid-template-columns:1fr}}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;min-width:0}
#frame{overflow:hidden;background:#000;border-radius:4px;cursor:zoom-in}video{display:block;width:100%;max-height:68vh}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px;align-items:center}.meta{color:var(--muted);font-size:13px}
.big button{padding:10px 24px;font-weight:600}.on{background:var(--acc)!important;border-color:var(--acc)!important;color:#fff!important}
#mine{margin-top:16px;padding:10px 12px;border-left:3px solid var(--ok);background:var(--soft)}#mine.differs{border-color:var(--bad)}#mine p{margin:0 0 8px}#mine ul{margin:4px 0 0;padding-left:18px}
textarea{width:100%;min-height:56px;margin-top:12px;font:inherit;padding:6px;border:1px solid var(--line);border-radius:5px;background:var(--card);color:var(--ink)}
</style></head><body>
<header><h1>Detail question check</h1><span id="prog"></span><span class="meta" id="warn" role="status"></span><button id="export">Export answers</button></header>
<nav id="dots" aria-label="Questions"></nav>
<main><section><div id="frame"><video id="v" controls muted preload="auto"></video></div>
<div class="row"><button id="play"></button><button id="whole">Play whole video</button><span id="speed" class="row" style="margin:0"></span></div>
<div class="row"><button id="back">−1 frame</button><button id="fwd">+1 frame</button><button id="zoom">Enlarge: off</button><span class="meta">When enlarged, click the picture to move there.</span></div>
<p class="meta" id="vid"></p></section>
<section><div class="meta" id="num"></div><h2 id="q"></h2>
<div class="row big"><button data-a="yes">Yes (1)</button><button data-a="no">No (2)</button><button data-a="unclear">Can't tell (3)</button></div>
<div id="mine" hidden></div>
<textarea id="note" aria-label="Note" placeholder="Optional: unclear wording, or something that would make the answer unfair"></textarea>
<div class="row"><button id="prev">Previous</button><button id="next">Next</button></div></section></main>
<script>
const DATA = /*DATA*/null, N = DATA.items.length, KEY = "detail_check_" + DATA.source, $ = id => document.getElementById(id), v = $("v");
let st = {}, cur = 0, stop = null, big = 1;
try { st = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { $("warn").textContent = "This browser can't save progress. Export before closing."; }
const get = k => st[DATA.items[k ?? cur].id] || {};
const el = (t, x, c) => { const e = document.createElement(t); if (x != null) e.textContent = x; if (c) e.className = c; return e; };
function set(x) { st[DATA.items[cur].id] = {...get(), ...x}; try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) { $("warn").textContent = "Progress was not saved. Export before closing."; } marks(); }
function look() { const [a, b] = DATA.items[cur].look; stop = b; v.currentTime = a; v.play().catch(() => {}); }
v.ontimeupdate = () => { if (stop !== null && v.currentTime >= stop) { stop = null; v.pause(); } $("vid").textContent = DATA.items[cur].video + ", " + v.currentTime.toFixed(1) + " of " + (v.duration || 0).toFixed(1) + " s"; };
v.onerror = () => { $("warn").textContent = "The video could not be loaded. Keep this page in its folder."; };
[0.25, 0.5, 1, 2].forEach(r => { const b = el("button", r + "x"); b.dataset.r = r; b.onclick = () => { v.defaultPlaybackRate = v.playbackRate = r; }; $("speed").append(b); });
v.onratechange = () => document.querySelectorAll("[data-r]").forEach(b => b.classList.toggle("on", +b.dataset.r === v.playbackRate));
const step = d => { v.pause(); stop = null; v.currentTime = Math.max(0, v.currentTime + d / 30); };
$("back").onclick = () => step(-1); $("fwd").onclick = () => step(1); $("play").onclick = look; $("whole").onclick = () => { stop = null; v.currentTime = 0; v.play().catch(() => {}); };
function enlarge(x) { big = x; v.style.transform = big > 1 ? "scale(" + big + ")" : ""; v.controls = big === 1; $("zoom").textContent = "Enlarge: " + (big > 1 ? big + "x" : "off"); }
$("zoom").onclick = () => enlarge({1: 2, 2: 3, 3: 1}[big]);
$("frame").onclick = e => { if (big === 1) return; const r = $("frame").getBoundingClientRect(), o = (v.style.transformOrigin || "50% 50%").split(" ").map(parseFloat);
  const at = (p, c) => Math.min(100, Math.max(0, c + (p - c) / big)); v.style.transformOrigin = at((e.clientX - r.left) / r.width * 100, o[0]) + "% " + at((e.clientY - r.top) / r.height * 100, o[1]) + "%"; };
DATA.items.forEach((_, k) => { const b = el("button", k + 1); b.onclick = () => show(k); $("dots").append(b); });
function marks() {
  const it = DATA.items[cur], a = get().first ? get().answer : null;
  [...$("dots").children].forEach((b, k) => { const x = get(k).answer; b.className = (x ? (x === DATA.items[k].answer ? "done" : "differs") : "") + (k === cur ? " cur" : ""); });
  document.querySelectorAll("[data-a]").forEach(b => b.classList.toggle("on", b.dataset.a === a));
  $("prog").textContent = DATA.items.filter((_, k) => get(k).answer).length + " of " + N + " answered";
  $("mine").hidden = !a; $("mine").className = a === it.answer ? "" : "differs";
  const list = el("ul"); it.captions.forEach(c => list.append(el("li", c)));
  $("mine").replaceChildren(el("p", "My draft answer: " + it.answer + ". " + it.why), el("div", it.captions.length ? "What the captions say about these seconds:" : "The captions say nothing about these seconds.", "meta"), list);
}
function show(k) { cur = k; const it = DATA.items[k]; stop = null; enlarge(1); v.style.transformOrigin = "50% 50%";
  if (v.getAttribute("src") !== it.url) { v.src = it.url; v.onloadedmetadata = () => { v.currentTime = DATA.items[cur].look[0]; v.onratechange(); }; } else { v.pause(); v.currentTime = it.look[0]; }
  $("num").textContent = "Question " + (k + 1) + " of " + N; $("q").textContent = it.question; $("play").textContent = "Play " + it.look[0] + "–" + it.look[1] + " s"; $("note").value = get().note || ""; marks(); }
function answer(a) { set({answer: a, first: get().first || a}); }
document.querySelectorAll("[data-a]").forEach(b => b.onclick = () => answer(b.dataset.a));
$("note").oninput = () => set({note: $("note").value});
$("prev").onclick = () => show((cur + N - 1) % N); $("next").onclick = () => show((cur + 1) % N);
document.onkeydown = e => { if (e.target.tagName === "TEXTAREA" || e.ctrlKey || e.metaKey || e.altKey) return; const a = {1: "yes", 2: "no", 3: "unclear"}[e.key]; if (a) answer(a); };
$("export").onclick = () => { const left = DATA.items.filter((_, k) => !get(k).answer).length; $("warn").textContent = left ? "Exported, with " + left + " not answered yet." : "Exported.";
  const out = {source: DATA.source, items: DATA.items.map((i, k) => ({id: i.id, draft: i.answer, first: get(k).first || null, answer: get(k).answer || null, note: get(k).note || ""}))};
  const a = el("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"})); a.download = "detail_verdicts.json"; document.body.append(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000); };
const f = DATA.items.findIndex((_, k) => !get(k).answer); show(f < 0 ? 0 : f);
</script></body></html>
"""


if __name__ == "__main__":
    main()
