"""Static HTML page for hand-labelling judge items (plain HTML/CSS/vanilla JS, no external assets).

The page shows what the judge sees (the sentence, its time and the formatted captions) plus the
event clip. It never shows a captioning model's name or any judge output. Answers live in memory;
they are mirrored to localStorage when the browser allows it (guarded, never required), and can be
saved to / loaded from a JSON file and exported as labels_v<N>.csv.
"""

import html
import json


def render_page(items: list[dict], version: int, guide: str) -> str:
    data = json.dumps({"items": items, "version": version}, ensure_ascii=False, separators=(",", ":"))
    return (TEMPLATE.replace("/*DATA*/null", data.replace("</", "<\\/"))
            .replace("{{GUIDE}}", html.escape(guide)).replace("{{VERSION}}", str(version)))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Judge labels v{{VERSION}}</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1f2328;--muted:#5f6670;--line:#dcdcd6;--acc:#1d5fbf;--yes:#1e7a3c;--no:#b3261e;--uns:#8a6d00}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;position:sticky;top:0;z-index:2}
h1{font-size:16px;margin:0 12px 0 0;display:inline}.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.guide{margin:8px 0 0;padding:8px 10px;background:#eef3fb;border-left:3px solid var(--acc);font-size:13px;max-width:1100px}
button{font:inherit;padding:5px 10px;border:1px solid var(--line);background:#fff;border-radius:5px;cursor:pointer}
button:hover{border-color:var(--acc)}button.on{color:#fff}
#yes.on{background:var(--yes);border-color:var(--yes)}#no.on{background:var(--no);border-color:var(--no)}#uns.on{background:var(--uns);border-color:var(--uns)}
.prog{font-weight:600;min-width:70px}.done{color:var(--muted)}
main{display:grid;grid-template-columns:minmax(300px,480px) 1fr;gap:16px;padding:16px;max-width:1400px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}
.sent{font-size:17px;font-weight:600;margin:4px 0 6px}.meta{color:var(--muted);font-size:12px}
video{width:100%;background:#000;border-radius:4px;margin-top:8px}
pre{white-space:pre-wrap;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;max-height:70vh;overflow:auto}
.answer{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}.answer button{padding:8px 14px;font-weight:600}
textarea{width:100%;margin-top:8px;font:inherit;min-height:56px;padding:6px;border:1px solid var(--line);border-radius:5px}
.keys{color:var(--muted);font-size:12px;margin-top:6px}.warn{color:var(--no);font-size:12px}
@media (max-width:800px){main{grid-template-columns:1fr}}
</style></head><body>
<header>
 <div class="bar">
  <h1>Judge labels v{{VERSION}}</h1>
  <button id="prev">← Prev</button><span class="prog" id="prog"></span><button id="next">Next →</button>
  <button id="nextOpen">Next unlabelled</button><span class="done" id="done"></span>
  <span style="flex:1"></span>
  <button id="save">Save progress (.json)</button>
  <label><button id="loadBtn">Load progress</button><input type="file" id="load" accept=".json,application/json" hidden></label>
  <button id="csv">Download labels_v{{VERSION}}.csv</button>
 </div>
 <div class="guide"><b>Labelling guide</b> (the same definition the judge gets): {{GUIDE}}<br>
  <span class="meta">Judge only the numbered caption events (scene lines alone never count). Use the clip to understand the
  reference sentence; the question is whether the <i>captions</i> describe it, not whether it is visible.</span></div>
 <div class="warn" id="storeWarn"></div>
</header>
<main>
 <div class="card">
  <div class="meta" id="vid"></div>
  <div class="sent" id="sent"></div>
  <div class="meta" id="time"></div>
  <video id="video" controls preload="metadata"></video>
  <div class="bar" style="margin-top:6px"><button id="jump">Jump to event</button><span class="meta" id="clipinfo"></span></div>
  <div class="answer">
   <button id="yes">1 · Described</button><button id="no">2 · Not described</button><button id="uns">3 · Unsure</button>
  </div>
  <textarea id="note" placeholder="Optional note (why, which caption event, doubts)"></textarea>
  <div class="keys">Keys: 1 / 2 / 3 answer · ← / → move · J jump to event · Space play/pause (outside the note)</div>
 </div>
 <div class="card"><div class="meta">Captions, exactly as the judge sees them</div><pre id="caps"></pre></div>
</main>
<script>
const DATA = /*DATA*/null;
const ITEMS = DATA.items, KEY = "judge_labels_v" + DATA.version;
const $ = id => document.getElementById(id);
let ans = {}, i = 0;
// Browser storage is only a convenience mirror: blocked storage must never break the page.
function storeLoad(){ try { const s = window.localStorage.getItem(KEY); if (s) ans = JSON.parse(s) || {}; }
  catch (e) { $("storeWarn").textContent = "Browser storage unavailable: use Save progress to keep your work."; } }
function storeSave(){ try { window.localStorage.setItem(KEY, JSON.stringify(ans)); } catch (e) {} }
const LABELS = {yes: "described", no: "not_described", uns: "unsure"};
function count(){ return ITEMS.filter(it => ans[it.id] && ans[it.id].label).length; }
function show(){
  const it = ITEMS[i], a = ans[it.id] || {};
  $("prog").textContent = `${i + 1} / ${ITEMS.length}`;
  $("done").textContent = `${count()} labelled`;
  $("vid").textContent = `item ${it.id} · ${it.video}`;
  $("sent").textContent = it.sentence;
  $("time").textContent = `UCA time ${it.time} (${it.evdur}s)`;
  const v = $("video");
  if (it.clip) { if (v.getAttribute("src") !== it.clip) { v.src = it.clip; } v.style.display = ""; }
  else { v.removeAttribute("src"); v.style.display = "none"; }
  $("clipinfo").textContent = it.clip ? `clip covers ${it.clip_span}; the event starts ${it.offset}s into the clip` : "no clip";
  $("caps").textContent = it.captions;
  for (const [b, l] of Object.entries(LABELS)) $(b).classList.toggle("on", a.label === l);
  $("note").value = a.note || "";
}
function setLabel(l){ const id = ITEMS[i].id; ans[id] = {...(ans[id] || {}), label: l}; storeSave(); show(); }
function move(d){ i = Math.max(0, Math.min(ITEMS.length - 1, i + d)); show(); }
function jump(){ const v = $("video"), it = ITEMS[i]; if (!it.clip) return; v.currentTime = it.offset; v.play().catch(() => {}); }
$("yes").onclick = () => setLabel("described"); $("no").onclick = () => setLabel("not_described"); $("uns").onclick = () => setLabel("unsure");
$("prev").onclick = () => move(-1); $("next").onclick = () => move(1); $("jump").onclick = jump;
$("nextOpen").onclick = () => { for (let k = 1; k <= ITEMS.length; k++) { const j = (i + k) % ITEMS.length;
  if (!(ans[ITEMS[j].id] && ans[ITEMS[j].id].label)) { i = j; show(); return; } } };
$("note").oninput = e => { const id = ITEMS[i].id; ans[id] = {...(ans[id] || {}), note: e.target.value}; storeSave(); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") setLabel("described"); else if (e.key === "2") setLabel("not_described");
  else if (e.key === "3") setLabel("unsure"); else if (e.key === "ArrowLeft") move(-1);
  else if (e.key === "ArrowRight") move(1); else if (e.key === "j" || e.key === "J") jump();
  else if (e.key === " ") { e.preventDefault(); const v = $("video"); v.paused ? v.play().catch(() => {}) : v.pause(); }
});
function download(name, text, type){ const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0); }
$("save").onclick = () => download(`judge_labels_v${DATA.version}_progress.json`, JSON.stringify(ans, null, 1), "application/json");
$("loadBtn").onclick = e => { e.preventDefault(); $("load").click(); };
$("load").onchange = e => { const f = e.target.files[0]; if (!f) return; const r = new FileReader();
  r.onload = () => { try { const o = JSON.parse(r.result); ans = {...ans, ...o}; storeSave(); show(); } catch (err) { alert("not a progress file"); } };
  r.readAsText(f); };
const q = s => '"' + String(s ?? "").replace(/"/g, '""') + '"';
$("csv").onclick = () => {
  const missing = ITEMS.length - count();
  if (missing && !confirm(`${missing} item(s) are not labelled yet; the report needs all ${ITEMS.length}. Download anyway?`)) return;
  const rows = ["item_id,label,note"].concat(ITEMS.map(it => { const a = ans[it.id] || {}; return [it.id, a.label || "", q(a.note)].join(","); }));
  download(`labels_v${DATA.version}.csv`, rows.join("\n") + "\n", "text/csv");
};
storeLoad(); show();
</script></body></html>
"""
