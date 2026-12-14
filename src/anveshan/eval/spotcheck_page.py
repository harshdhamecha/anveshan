"""Static HTML page for the Stage 3b hallucination spot-check (Part C).

Each item is a flagged window (quiet by Stage 1, but its caption claims a person acting). The page
shows the window's source-fps preview clip and that window's caption events, never the model name,
with items from both models shuffled together. Answers: Detector missed a person / Invented person /
Unsure. Export: JSON {item_id: answer}, saved by the user as spotcheck_answers.json in the run folder.
"""

import html
import json

GUIDE = ("Stage 1 found no person (conf >= 0.4) in any frame of this window and almost no motion, yet the "
         "caption says a person does something. Watch the clip. Detector missed a person = a person really is "
         "visible doing roughly that. Invented person = no person is visible (or nobody does anything like it). "
         "Unsure = can't tell (too dark, too small).")
ANSWERS = ("detector_missed", "invented", "unsure")


def render_spotcheck_page(items: list[dict]) -> str:
    """items: {id, clip (relative URL), span, caption (text lines)}."""
    blob = json.dumps({"items": items}, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("/*DATA*/null", blob).replace("{{GUIDE}}", html.escape(GUIDE))


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hallucination spot-check</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1f2328;--muted:#5f6670;--line:#dcdcd6;--acc:#1d5fbf;--a:#8a4b00;--b:#b3261e;--c:#6b6b6b}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;position:sticky;top:0;z-index:2}
h1{font-size:16px;margin:0 12px 0 0;display:inline}.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.guide{margin:8px 0 0;padding:8px 10px;background:#eef3fb;border-left:3px solid var(--acc);font-size:13px;max-width:1100px}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:#fff;border-radius:5px;cursor:pointer;font-weight:600}
button:hover{border-color:var(--acc)}#export{background:var(--acc);color:#fff;border-color:var(--acc)}
.a.on{background:var(--a);border-color:var(--a);color:#fff}.b.on{background:var(--b);border-color:var(--b);color:#fff}.c.on{background:var(--c);border-color:var(--c);color:#fff}
main{max-width:1200px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:12px;display:grid;grid-template-columns:420px 1fr;gap:14px}
.card.done{border-left:4px solid var(--acc)}video{width:100%;background:#000;border-radius:4px}
.meta{color:var(--muted);font-size:12px}pre{white-space:pre-wrap;font:13px/1.5 ui-monospace,Menlo,monospace;margin:6px 0}
.ans{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
</style></head><body>
<header><div class="bar"><h1>Hallucination spot-check</h1><span id="prog"></span>
<button id="export">Export answers (JSON)</button><span class="meta" id="warn"></span></div>
<div class="guide">{{GUIDE}} Save the export as <code>spotcheck_answers.json</code> in this page's folder.</div></header>
<main id="list"></main>
<script>
const DATA = /*DATA*/null, KEY = "spotcheck_" + DATA.items.map(i => i.id).join(",");
const $ = id => document.getElementById(id);
let ans = {};
try { ans = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { $("warn").textContent = "Browser storage unavailable: export before closing."; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(ans)); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
$("list").innerHTML = DATA.items.map((it, k) => `<div class="card" id="c${k}">
 <div><video src="${esc(it.clip)}" controls loop muted preload="metadata"></video><div class="meta">${k + 1}/${DATA.items.length} · window ${esc(it.span)}</div></div>
 <div><div class="meta">Caption events for this window</div><pre>${esc(it.caption)}</pre>
 <div class="ans"><button class="a" data-k="${k}" data-v="detector_missed">Detector missed a person</button>
 <button class="b" data-k="${k}" data-v="invented">Invented person</button><button class="c" data-k="${k}" data-v="unsure">Unsure</button></div></div></div>`).join("");
function update(){
  DATA.items.forEach((it, k) => { const c = $("c" + k); c.classList.toggle("done", !!ans[it.id]);
    c.querySelectorAll("button").forEach(b => b.classList.toggle("on", ans[it.id] === b.dataset.v)); });
  $("prog").textContent = `${DATA.items.filter(it => ans[it.id]).length} / ${DATA.items.length} answered`;
}
$("list").onclick = e => { const b = e.target.closest("button[data-v]"); if (!b) return;
  ans[DATA.items[+b.dataset.k].id] = b.dataset.v; save(); update(); };
$("export").onclick = () => {
  const out = {}; DATA.items.forEach(it => { if (ans[it.id]) out[it.id] = ans[it.id]; });
  const missing = DATA.items.length - Object.keys(out).length;
  $("warn").textContent = missing ? `Exported with ${missing} unanswered item(s).` : "";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "spotcheck_answers.json"; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0);
};
update();
</script></body></html>
"""
