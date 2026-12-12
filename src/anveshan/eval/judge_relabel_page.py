"""Static HTML page for blind re-labelling of judge items, with the judges' answers revealed afterwards.

Why two passes: re-labelling while looking at the judge's reasoning anchors the labeller on it, so
agreement rises for the wrong reason. Each item is first answered blind (no v1 label, no judge
output); only after that answer is locked does the page show the v1 label and every judge's answer,
and the labeller may then give a final answer. Both are exported; `report` scores the blind one and
the blind -> final changes measure how much the judges' reasoning moved the labeller.

Disputed items (any judge disagreed with v1) are mixed with control items (all judges agreed with
v1) and the page doesn't say which is which, so the blind pass can't tell them apart.

The export is the full labels_v<N>.csv: items not shown keep their v1 label (group "kept").
"""

import html
import json

# The written rule for this pass ("caption text only"; chosen by the user after the v1 report).
RULE = (
    "Described = someone searching for this sentence would accept these caption lines as a match. "
    "Judge the caption text, not the video: use the clip only to understand what the sentence means. "
    "If the clip shows the event but the captions leave out the key action (e.g. 'points a gun' for "
    "'shoots'), it is Not described. Wording and clothing details may differ; a vaguer caption "
    "('two people near the door') does not count. Scene lines alone never count. If the sentence has "
    "several actions, the main one decides."
)


def render_relabel_page(items: list[dict], kept: list[dict], version: int) -> str:
    data = json.dumps({"items": items, "kept": kept, "version": version}, ensure_ascii=False,
                      separators=(",", ":"))
    return (TEMPLATE.replace("/*DATA*/null", data.replace("</", "<\\/"))
            .replace("{{RULE}}", html.escape(RULE)).replace("{{VERSION}}", str(version)))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind re-label v{{VERSION}}</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1f2328;--muted:#5f6670;--line:#dcdcd6;--acc:#1d5fbf;--yes:#1e7a3c;--no:#b3261e;--uns:#8a6d00;--rev:#fbf6e8}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;position:sticky;top:0;z-index:2}
h1{font-size:16px;margin:0 12px 0 0;display:inline}.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.guide{margin:8px 0 0;padding:8px 10px;background:#eef3fb;border-left:3px solid var(--acc);font-size:13px;max-width:1100px}
button{font:inherit;padding:5px 10px;border:1px solid var(--line);background:#fff;border-radius:5px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc)}button:disabled{opacity:.55;cursor:default}
button.on{color:#fff}.yes.on{background:var(--yes);border-color:var(--yes)}.no.on{background:var(--no);border-color:var(--no)}.uns.on{background:var(--uns);border-color:var(--uns)}
#lock{background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600}
.prog{font-weight:600;min-width:70px}.done{color:var(--muted)}
main{display:grid;grid-template-columns:minmax(300px,480px) 1fr;gap:16px;padding:16px;max-width:1400px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}
.sent{font-size:17px;font-weight:600;margin:4px 0 6px}.meta{color:var(--muted);font-size:12px}
video{width:100%;background:#000;border-radius:4px;margin-top:8px}
pre{white-space:pre-wrap;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;max-height:70vh;overflow:auto}
.answer{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;align-items:center}.answer button{padding:8px 14px;font-weight:600}
h3{font-size:13px;margin:14px 0 2px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.reveal{background:var(--rev);border:1px solid #e8dcb5;border-radius:6px;padding:8px 10px;margin-top:12px}
.j{margin:6px 0}.tag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:12px;font-weight:600;color:#fff}
.t-described{background:var(--yes)}.t-not_described{background:var(--no)}.t-unsure{background:var(--uns)}.t-none{background:#888}
textarea{width:100%;margin-top:8px;font:inherit;min-height:56px;padding:6px;border:1px solid var(--line);border-radius:5px}
.keys{color:var(--muted);font-size:12px;margin-top:6px}.warn{color:var(--no);font-size:12px}
@media (max-width:800px){main{grid-template-columns:1fr}}
</style></head><body>
<header>
 <div class="bar">
  <h1>Blind re-label → labels_v{{VERSION}}</h1>
  <button id="prev">← Prev</button><span class="prog" id="prog"></span><button id="next">Next →</button>
  <button id="nextOpen">Next unfinished</button><span class="done" id="done"></span>
  <span style="flex:1"></span>
  <button id="save">Save progress (.json)</button>
  <label><button id="loadBtn">Load progress</button><input type="file" id="load" accept=".json,application/json" hidden></label>
  <button id="csv">Download labels_v{{VERSION}}.csv</button>
 </div>
 <div class="guide"><b>Rule for this pass:</b> {{RULE}}<br>
  <span class="meta">Step 1: answer blind, then lock (Enter). Step 2: the page shows your v1 label and the judges'
  answers; keep or change your final answer. Your blind answer can't be changed after locking, and it is the one scored.</span></div>
 <div class="warn" id="storeWarn"></div>
</header>
<main>
 <div class="card">
  <div class="meta" id="vid"></div>
  <div class="sent" id="sent"></div>
  <div class="meta" id="time"></div>
  <video id="video" controls preload="metadata"></video>
  <div class="bar" style="margin-top:6px"><button id="jump">Jump to event</button><span class="meta" id="clipinfo"></span></div>
  <h3>1 · Blind answer</h3>
  <div class="answer" id="blindBox">
   <button class="yes" data-l="described">1 · Described</button><button class="no" data-l="not_described">2 · Not described</button>
   <button class="uns" data-l="unsure">3 · Unsure</button><button id="lock">Lock &amp; reveal ↵</button>
  </div>
  <div class="reveal" id="reveal" hidden>
   <div id="revealBody"></div>
   <h3>2 · Final answer</h3>
   <div class="answer" id="finalBox">
    <button class="yes" data-l="described">1 · Described</button><button class="no" data-l="not_described">2 · Not described</button>
    <button class="uns" data-l="unsure">3 · Unsure</button>
   </div>
  </div>
  <textarea id="note" placeholder="Optional note (why; did a judge's reason change your mind?)"></textarea>
  <div class="keys">Keys: 1 / 2 / 3 answer (blind, then final) · Enter lock &amp; reveal · ← / → move · J jump · Space play/pause</div>
 </div>
 <div class="card"><div class="meta">Captions, exactly as the judges see them</div><pre id="caps"></pre></div>
</main>
<script>
const DATA = /*DATA*/null;
const ITEMS = DATA.items, KEY = "judge_relabel_v" + DATA.version;
const $ = id => document.getElementById(id);
const NAMES = {described: "Described", not_described: "Not described", unsure: "Unsure"};
let ans = {}, i = 0;
// Browser storage is only a convenience mirror: blocked storage must never break the page.
function storeLoad(){ try { const s = window.localStorage.getItem(KEY); if (s) ans = JSON.parse(s) || {}; }
  catch (e) { $("storeWarn").textContent = "Browser storage unavailable: use Save progress to keep your work."; } }
function storeSave(){ try { window.localStorage.setItem(KEY, JSON.stringify(ans)); } catch (e) {} }
const cur = () => ans[ITEMS[i].id] || {};
const put = o => { const id = ITEMS[i].id; ans[id] = {...(ans[id] || {}), ...o}; storeSave(); };
const finished = it => { const a = ans[it.id]; return !!(a && a.locked && a.final); };
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const tag = l => `<span class="tag t-${l || "none"}">${esc(NAMES[l] || "none")}</span>`;
function show(){
  const it = ITEMS[i], a = cur();
  $("prog").textContent = `${i + 1} / ${ITEMS.length}`;
  $("done").textContent = `${ITEMS.filter(finished).length} done`;
  $("vid").textContent = `item ${it.id} · ${it.video}`;
  $("sent").textContent = it.sentence;
  $("time").textContent = `UCA time ${it.time} (${it.evdur}s)`;
  const v = $("video");
  if (it.clip) { if (v.getAttribute("src") !== it.clip) v.src = it.clip; v.style.display = ""; }
  else { v.removeAttribute("src"); v.style.display = "none"; }
  $("clipinfo").textContent = it.clip ? `clip covers ${it.clip_span}; the event starts ${it.offset}s into the clip` : "no clip";
  $("caps").textContent = it.captions;
  for (const b of $("blindBox").querySelectorAll("[data-l]")) { b.classList.toggle("on", a.blind === b.dataset.l); b.disabled = !!a.locked; }
  $("lock").disabled = !!a.locked || !a.blind;
  $("reveal").hidden = !a.locked;
  if (a.locked) {
    // Shown only after the blind answer is locked.
    let h = `<div class="j"><b>Your v1 label:</b> ${tag(it.v1_label)}${it.v1_note ? " — " + esc(it.v1_note) : ""}</div>`;
    for (const j of it.judges) {
      h += `<div class="j"><b>${esc(j.label)}:</b> ${j.described === null ? tag(null) + " (no answer)" : tag(j.described ? "described" : "not_described")}`
        + (j.matched_event ? ` · event ${j.matched_event}` : "") + ` — ${esc(j.reason)}</div>`;
    }
    $("revealBody").innerHTML = h;
    for (const b of $("finalBox").querySelectorAll("[data-l]")) b.classList.toggle("on", a.final === b.dataset.l);
  }
  $("note").value = a.note || "";
}
function answer(l){ const a = cur(); if (a.locked) put({final: l}); else put({blind: l}); show(); }
function lock(){ const a = cur(); if (a.locked || !a.blind) return; put({locked: true, final: a.final || a.blind}); show(); }
function move(d){ i = Math.max(0, Math.min(ITEMS.length - 1, i + d)); show(); }
function jump(){ const v = $("video"), it = ITEMS[i]; if (!it.clip) return; v.currentTime = it.offset; v.play().catch(() => {}); }
for (const b of document.querySelectorAll("[data-l]")) b.onclick = () => answer(b.dataset.l);
$("lock").onclick = lock;
$("prev").onclick = () => move(-1); $("next").onclick = () => move(1); $("jump").onclick = jump;
$("nextOpen").onclick = () => { for (let k = 1; k <= ITEMS.length; k++) { const j = (i + k) % ITEMS.length;
  if (!finished(ITEMS[j])) { i = j; show(); return; } } };
$("note").oninput = e => put({note: e.target.value});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") answer("described"); else if (e.key === "2") answer("not_described");
  else if (e.key === "3") answer("unsure"); else if (e.key === "Enter") lock();
  else if (e.key === "ArrowLeft") move(-1); else if (e.key === "ArrowRight") move(1);
  else if (e.key === "j" || e.key === "J") jump();
  else if (e.key === " ") { e.preventDefault(); const v = $("video"); v.paused ? v.play().catch(() => {}) : v.pause(); }
});
function download(name, text, type){ const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0); }
$("save").onclick = () => download(`judge_relabel_v${DATA.version}_progress.json`, JSON.stringify(ans, null, 1), "application/json");
$("loadBtn").onclick = e => { e.preventDefault(); $("load").click(); };
$("load").onchange = e => { const f = e.target.files[0]; if (!f) return; const r = new FileReader();
  r.onload = () => { try { const o = JSON.parse(r.result); ans = {...ans, ...o}; storeSave(); show(); }
    catch (err) { $("storeWarn").textContent = "That file is not a progress file."; } };
  r.readAsText(f); };
const q = s => '"' + String(s ?? "").replace(/"/g, '""') + '"';
$("csv").onclick = () => {
  const open = ITEMS.filter(it => !finished(it)).length;
  if (open) { $("storeWarn").textContent = `${open} item(s) are not finished (blind answer locked + final answer); the CSV needs all ${ITEMS.length}.`; return; }
  $("storeWarn").textContent = "";
  // label = the blind answer (what `report` scores); kept items keep their v1 label.
  const rows = ["item_id,label,note,blind_label,final_label,v1_label,group"];
  for (const it of ITEMS) { const a = ans[it.id];
    rows.push([it.id, a.blind, q(a.note), a.blind, a.final, it.v1_label, it.group].join(",")); }
  for (const k of DATA.kept) rows.push([k.id, k.v1_label, q(k.v1_note), "", "", k.v1_label, "kept"].join(","));
  download(`labels_v${DATA.version}.csv`, rows.join("\n") + "\n", "text/csv");
};
storeLoad(); show();
</script></body></html>
"""
