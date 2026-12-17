"""Build the static HTML caption viewer from cached captions (never calls a model).

    uv run python -m anveshan.caption.viewer --split dev [--videos ID ...] [--grids 8/6 4/3]

Writes runs/captions/viewer/<split>/index.html: plain HTML + CSS + vanilla JS in one file, caption data
embedded as JSON, clips referenced by relative path (preview clips at the source frame rate and a
thumbnail strip of the exact frames the models saw). Preview clips and strips are generated on
first use under paths.clips.
"""

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path

import av
import numpy as np
import polars as pl

from anveshan.caption.cache import cache_path
from anveshan.caption.clips import (
    Window,
    build_preview_clips,
    model_clip_paths,
    preview_clip_path,
)
from anveshan.caption.consolidate import duplicate_flags
from anveshan.config import load_settings
from anveshan.eval.uca import load_uca
from anveshan.ingest.runlog import grid_tag, run_folder, start_run, video_dir
from anveshan.ingest.videos import load_videos
from anveshan.ingest.windows import windows_filename

log = logging.getLogger("anveshan.caption.viewer")
THUMB_W = 64  # px width of each frame in the "frames the models saw" strip


def strip_path(clip_path: Path) -> Path:
    return clip_path.with_name(clip_path.stem + "_strip.jpg")


def build_strip(clip_path: Path, force: bool = False) -> Path | None:
    """One JPEG with every frame of the model-input clip side by side (small thumbnails)."""
    out = strip_path(clip_path)
    if out.exists() and not force:
        return out
    if not clip_path.exists():
        return None
    import cv2

    with av.open(str(clip_path)) as c:
        frames = [f.to_ndarray(format="bgr24") for f in c.decode(video=0)]
    if not frames:
        return None
    h = round(frames[0].shape[0] * THUMB_W / frames[0].shape[1])
    thumbs = [cv2.resize(f, (THUMB_W, h), interpolation=cv2.INTER_AREA) for f in frames]
    tmp = out.with_name(f".{out.stem}.tmp-{os.getpid()}.jpg")
    cv2.imwrite(str(tmp), np.hstack(thumbs), [cv2.IMWRITE_JPEG_QUALITY, 80])
    tmp.replace(out)
    return out


def latest_ops(runs_dir: Path, tag: str, grid: str, split: str) -> dict | None:
    """ops_summary.csv of the most recent captioning run for this model, grid and split."""
    from anveshan.caption.__main__ import latest_caption_run

    run = latest_caption_run(runs_dir, tag, grid, split)
    runs = [run / "ops_summary.csv"] if run and (run / "ops_summary.csv").exists() else []
    if not runs:
        return None
    with open(runs[-1]) as f:
        row = next(csv.DictReader(f), None)
    return {"run": runs[-1].parent.name, **row} if row else None


def slim(rec: dict | None) -> dict | None:
    """The fields the page needs from one cache record."""
    if rec is None:
        return None
    res = rec.get("result") or {}
    events = res.get("events", [])
    dups = duplicate_flags([e["action"] for e in events])
    keep_raw = rec["status"] != "ok" or rec["retries"] > 0
    return {
        "status": rec["status"], "scene": res.get("scene"),
        "events": [{**e, "dup": d} for e, d in zip(events, dups, strict=True)],
        "retries": rec["retries"], "error": rec["error"],
        "raw": [a.get("raw_text") for a in rec.get("attempts", [])] if keep_raw else None,
        "pt": rec["prompt_tokens"], "ot": rec["output_tokens"], "tt": rec["thinking_tokens"],
        "lat": rec["latency_s"], "nf": rec["frames_sent"],
    }


def collect(s, split: str, entries, grids, models, out_dir: Path, force: bool) -> dict:
    cfg = s.captioning
    uca_path = s.eval.gate_eval.annotations.dev if s.eval.gate_eval else None
    uca = load_uca(uca_path) if uca_path and uca_path.exists() else {}
    rel = lambda p: os.path.relpath(p, out_dir) if p else None
    videos = []
    for e in entries:
        vdir = video_dir(s, e.video_id, cfg.windows_from)
        meta = json.loads((vdir / "meta.json").read_text())
        u = uca.get(e.video_id, {})
        v = {"id": e.video_id, "category": e.category, "duration": meta["duration"],
             "uca": [{"i": i, "start": float(a), "end": float(b), "text": t}
                     for i, ((a, b), t) in enumerate(zip(u.get("timestamps", []), u.get("sentences", [])))],
             "grids": {}}
        for g in grids:
            W, S = (float(x) for x in g.split("/"))
            gt = grid_tag(W, S)
            p = vdir / windows_filename(W, S)
            if not p.exists():
                continue
            wdf = pl.read_parquet(p)
            last = wdf["window_idx"].max()
            wins = []
            ws = [Window(e.video_id, r["window_idx"], r["start"], r["end"], r["window_idx"] == last)
                  for r in wdf.iter_rows(named=True)]
            captions = {}
            for tag in models:
                for w in ws:
                    cp = cache_path(s.paths.captions, tag, gt, split, e.video_id, w.window_idx)
                    if cp.exists():
                        captions[(tag, w.window_idx)] = json.loads(cp.read_text())
            if not captions:
                continue
            captioned = [w for w in ws if any((t, w.window_idx) in captions for t in models)]
            build_preview_clips(e.path, captioned, s.paths.clips, gt, force=force)
            for w in captioned:  # windows no model captioned yet (e.g. --limit runs) are left out
                mc = model_clip_paths(s.paths.clips, gt, cfg.fps, w)[0]
                strip = build_strip(mc, force)
                pv = preview_clip_path(s.paths.clips, gt, w)
                wins.append({"idx": w.window_idx, "start": w.start, "end": w.end,
                             "preview": rel(pv) if pv.exists() else None, "strip": rel(strip),
                             "m": {t: slim(captions.get((t, w.window_idx))) for t in models}})
            v["grids"][g] = wins
        if v["grids"]:
            videos.append(v)
    ops = {t: {g: latest_ops(s.paths.runs, t, grid_tag(*(float(x) for x in g.split("/"))), split) for g in grids}
           for t in models}
    return {"models": models, "grids": grids, "videos": videos, "ops": ops}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the static caption viewer (no model calls).")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--grids", nargs="*", default=["8/6", "4/3"], help="W/S grids to include if captioned")
    ap.add_argument("--force", action="store_true", help="rebuild preview clips and strips")
    args = ap.parse_args(argv)
    s = load_settings()
    out_dir = s.paths.runs / run_folder("captions", "viewer", args.split)  # index.html; run logs beside it
    start_run(s.paths.runs, run_folder("captions", "viewer", args.split), "caption_viewer")
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [s.captioning.qwen.tag, s.captioning.gemini.tag]
    data = collect(s, args.split, load_videos(s, args.split, args.videos), args.grids, models, out_dir, args.force)
    if not data["videos"]:
        log.error("no cached captions found for %s", args.grids)
        return 1
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out = out_dir / "index.html"
    out.write_text(html)
    n = sum(len(w) for v in data["videos"] for w in v["grids"].values())
    log.info("viewer: %d videos, %d window rows -> %s", len(data["videos"]), n, out)
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Anveshan caption viewer</title>
<style>
:root{--anom:#c62828;--ev:#1565c0;--none:#cfd8dc;--fail:#6d4c41;--uca:#2e7d32;--bg:#fafafa;--line:#e0e0e0}
*{box-sizing:border-box}body{font:13px/1.4 system-ui,sans-serif;margin:0;background:var(--bg);color:#212121}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:8px 16px}
h1{font-size:16px;margin:0 8px 0 0;display:inline}select,label{margin-right:10px}
.ops{display:flex;gap:16px;flex-wrap:wrap;margin-top:6px;font-size:12px;color:#424242}
.ops div{background:#f5f5f5;border-radius:4px;padding:4px 8px}.ops b{color:#000}
.filters{margin-top:6px;font-size:12px}
#timeline{padding:8px 16px;background:#fff;border-bottom:1px solid var(--line)}
.trow{display:flex;align-items:center;margin:2px 0}.tlabel{width:150px;font-size:11px;color:#616161;flex:none}
.track{position:relative;flex:1;height:16px;background:#f5f5f5;border-radius:2px}
.seg{position:absolute;top:2px;height:12px;border-radius:2px;cursor:pointer;opacity:.85}
.seg:hover{opacity:1;outline:1px solid #000}.legend{font-size:11px;color:#616161;margin-top:4px}
.legend span{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 3px 0 10px;vertical-align:middle}
main{padding:8px 16px}
.win{display:grid;grid-template-columns:110px 330px 1fr 1fr 230px;gap:10px;background:#fff;border:1px solid var(--line);border-radius:6px;padding:8px;margin-bottom:8px}
.win.hl{outline:2px solid #ff9800}
.time{font-weight:600}.idx{color:#757575;font-size:11px}
video{width:320px;height:240px;background:#000;display:block}
.strip{margin-top:4px;max-width:320px;overflow-x:auto}.strip img{height:36px;display:block}
.strip small{color:#757575}
.col h4{margin:0 0 4px;font-size:12px;color:#616161}.scene{font-style:italic;color:#424242;margin-bottom:4px}
.ev{border-left:3px solid var(--ev);padding:2px 6px;margin:3px 0;background:#f5f9ff}
.ev.anom{border-color:var(--anom);background:#fff3f3}.ev.dup{opacity:.6;border-style:dashed}
.ph{font-family:monospace;color:#757575}.badge{display:inline-block;font-size:10px;padding:1px 5px;border-radius:8px;margin-right:4px;color:#fff}
.b-retry{background:#ef6c00}.b-fail{background:var(--fail)}.b-dup{background:#757575}.b-none{background:#90a4ae}.b-anom{background:var(--anom)}
.foot{color:#9e9e9e;font-size:11px;margin-top:4px}pre{white-space:pre-wrap;font-size:11px;max-height:200px;overflow:auto;background:#f5f5f5;padding:4px}
.uca{font-size:12px}.uca div{border-left:3px solid var(--uca);padding:2px 6px;margin:3px 0;background:#f4faf4}
.uca small{color:#757575}.ref{font-size:10px;color:#9e9e9e;text-transform:uppercase}
.empty{color:#9e9e9e}
</style></head><body>
<header>
 <h1>Anveshan captions</h1>
 <label>Video <select id="video"></select></label>
 <label>Grid <select id="grid"></select></label>
 <span id="count"></span>
 <div class="filters">Show only windows:
  <label><input type="checkbox" data-f="anom"> any model flagged anomaly</label>
  <label><input type="checkbox" data-f="disagree"> models disagree on anomaly</label>
  <label><input type="checkbox" data-f="fail"> failed or retried</label>
  <label><input type="checkbox" data-f="uca"> overlapping a UCA event</label>
  <label><input type="checkbox" data-f="dup"> with duplicate events</label>
 </div>
 <div class="ops" id="ops"></div>
</header>
<div id="timeline"></div>
<main id="rows"></main>
<script>
const DATA = /*DATA*/null;
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt = t => { const m = Math.floor(t / 60), s = Math.floor(t % 60); return `${String(m).padStart(2,"0")}:${String(s).padStart(2,"0")}`; };
const COLORS = {anom:"var(--anom)", ev:"var(--ev)", none:"var(--none)", fail:"var(--fail)", missing:"transparent"};
function state(c){ if(!c) return "missing"; if(c.status!=="ok") return "fail"; if(c.events.some(e=>e.anomaly)) return "anom"; return c.events.length ? "ev" : "none"; }
const anyAnom = w => DATA.models.some(t => w.m[t] && w.m[t].status==="ok" && w.m[t].events.some(e=>e.anomaly));
const disagree = w => { const s = DATA.models.map(t => w.m[t] && w.m[t].status==="ok" ? w.m[t].events.some(e=>e.anomaly) : null).filter(x=>x!==null); return s.length>1 && new Set(s).size>1; };
const failed = w => DATA.models.some(t => w.m[t] && (w.m[t].status!=="ok" || w.m[t].retries>0));
const hasDup = w => DATA.models.some(t => w.m[t] && w.m[t].events.some(e=>e.dup));
const ucaIn = (v,w) => v.uca.filter(u => u.start < w.end && u.end > w.start);

function init(){
  const sel = $("#video"), byCat = {};
  DATA.videos.forEach((v,i) => (byCat[v.category] ??= []).push([v,i]));
  for (const [cat, vs] of Object.entries(byCat).sort()) {
    const g = document.createElement("optgroup"); g.label = cat;
    vs.forEach(([v,i]) => { const o = document.createElement("option"); o.value = i; o.textContent = v.id; g.appendChild(o); });
    sel.appendChild(g);
  }
  sel.onchange = () => { fillGrids(); render(); };
  $("#grid").onchange = render;
  document.querySelectorAll("[data-f]").forEach(c => c.onchange = render);
  fillGrids(); render();
}
function fillGrids(){
  const v = DATA.videos[$("#video").value], g = $("#grid"), cur = g.value;
  g.innerHTML = Object.keys(v.grids).map(k => `<option>${k}</option>`).join("");
  if (v.grids[cur]) g.value = cur;
}
function renderOps(grid){
  $("#ops").innerHTML = DATA.models.map(t => {
    const o = (DATA.ops[t]||{})[grid];
    if (!o) return `<div><b>${esc(t)}</b>: no run summary</div>`;
    const cost = o.cost_usd_per_footage_hour ? ` · $${o.cost_usd_per_footage_hour}/h footage` : "";
    const think = o.thinking_tokens_mean ? ` · think ${o.thinking_tokens_mean}` : "";
    return `<div><b>${esc(t)}</b> (${esc(o.run)}): ${o.windows} windows · valid 1st ${o.valid_first_try} · retry-ok ${o.valid_after_retry} · failed ${o.failed} · ev/win ${o.events_per_window_mean} · zero-ev ${o.share_zero_events} · anomaly ${o.share_any_anomaly} · dup ${o.duplicate_rate} · tokens in ${o.prompt_tokens_mean} / out ${o.output_tokens_mean}${think} · lat p50 ${o.latency_p50_s}s · ${o.wall_s_per_footage_hour}s per footage hour${cost}</div>`;
  }).join("");
}
function renderTimeline(v, wins){
  const D = v.duration, pct = x => (100 * x / D).toFixed(3) + "%";
  let h = "";
  for (const t of DATA.models) {
    h += `<div class="trow"><div class="tlabel">${esc(t)}</div><div class="track">`;
    // windows overlap: draw each window over its stride-only span so segments don't hide each other
    wins.forEach((w,i) => { const e = i+1<wins.length ? wins[i+1].start : w.end;
      h += `<div class="seg" style="left:${pct(w.start)};width:${pct(e-w.start)};background:${COLORS[state(w.m[t])]}" title="w${w.idx} ${fmt(w.start)}–${fmt(w.end)}: ${state(w.m[t])}" data-w="${w.idx}"></div>`; });
    h += `</div></div>`;
  }
  h += `<div class="trow"><div class="tlabel">UCA <span class="ref">reference, not scored</span></div><div class="track">`;
  v.uca.forEach(u => { const w = wins.find(w => w.start <= u.start && u.start < w.end) || wins[0];
    h += `<div class="seg" style="left:${pct(u.start)};width:${pct(Math.max(u.end-u.start, D/400))};background:var(--uca);opacity:.6" title="#${u.i} ${fmt(u.start)}–${fmt(u.end)}: ${esc(u.text)}" data-w="${w ? w.idx : 0}"></div>`; });
  h += `</div></div><div class="legend"><span style="background:var(--anom)"></span>anomaly flagged<span style="background:var(--ev)"></span>events, no anomaly<span style="background:var(--none)"></span>no events<span style="background:var(--fail)"></span>failed<span style="background:var(--uca)"></span>UCA event</div>`;
  $("#timeline").innerHTML = h;
  document.querySelectorAll(".seg").forEach(s => s.onclick = () => { const r = document.getElementById("w" + s.dataset.w);
    if (r) { r.style.display = ""; r.scrollIntoView({behavior:"smooth", block:"center"}); r.classList.add("hl"); setTimeout(() => r.classList.remove("hl"), 1500); } });
}
function modelCol(t, c){
  if (!c) return `<div class="col"><h4>${esc(t)}</h4><span class="empty">not captioned</span></div>`;
  let h = `<div class="col"><h4>${esc(t)}</h4>`;
  if (c.status !== "ok") h += `<span class="badge b-fail">failed</span>`;
  if (c.retries) h += `<span class="badge b-retry">retried ${c.retries}</span>`;
  if (c.events.some(e => e.dup)) h += `<span class="badge b-dup">duplicates</span>`;
  if (c.status === "ok" && !c.events.length) h += `<span class="badge b-none">no events</span>`;
  if (c.scene) h += `<div class="scene">${esc(c.scene)}</div>`;
  for (const e of c.events)
    h += `<div class="ev${e.anomaly ? " anom" : ""}${e.dup ? " dup" : ""}"><span class="ph">[${e.phase}]</span> <b>${esc(e.who)}</b> — ${esc(e.action)}${e.objects.length ? " — " + esc(e.objects.join(", ")) : ""} — <i>${esc(e.where)}</i>${e.anomaly ? ' <span class="badge b-anom">anomaly</span>' : ""}${e.dup ? ' <span class="badge b-dup">dup</span>' : ""}</div>`;
  if (c.error) h += `<div class="foot">${esc(c.error)}</div>`;
  if (c.raw) h += `<details><summary>raw output (${c.raw.length} attempt${c.raw.length > 1 ? "s" : ""})</summary>${c.raw.map(r => `<pre>${esc(r)}</pre>`).join("")}</details>`;
  h += `<div class="foot">${c.nf} frames · in ${c.pt ?? "–"} · out ${c.ot ?? "–"}${c.tt != null ? " · think " + c.tt : ""} tok · ${c.lat}s</div></div>`;
  return h;
}
function render(){
  const v = DATA.videos[$("#video").value], grid = $("#grid").value, wins = v.grids[grid] || [];
  const f = {}; document.querySelectorAll("[data-f]").forEach(c => f[c.dataset.f] = c.checked);
  renderOps(grid); renderTimeline(v, wins);
  const shown = wins.filter(w => (!f.anom || anyAnom(w)) && (!f.disagree || disagree(w)) && (!f.fail || failed(w))
                               && (!f.uca || ucaIn(v,w).length) && (!f.dup || hasDup(w)));
  $("#count").textContent = `${shown.length} / ${wins.length} windows · ${fmt(v.duration)} · ${v.category}`;
  $("#rows").innerHTML = shown.map(w => {
    const u = ucaIn(v, w);
    return `<div class="win" id="w${w.idx}">
      <div><div class="time">${fmt(w.start)}–${fmt(w.end)}</div><div class="idx">window ${w.idx}</div></div>
      <div>${w.preview ? `<video controls preload="none" src="${esc(w.preview)}"></video>` : '<span class="empty">no preview</span>'}
        ${w.strip ? `<div class="strip"><small>frames the models saw</small><img loading="lazy" src="${esc(w.strip)}"></div>` : ""}</div>
      ${DATA.models.map(t => modelCol(t, w.m[t])).join("")}
      <div class="uca"><div class="ref">UCA (reference, not scored)</div>${u.length ? u.map(x => `<div><small>#${x.i} ${fmt(x.start)}–${fmt(x.end)}</small><br>${esc(x.text)}</div>`).join("") : '<span class="empty">none</span>'}</div>
    </div>`; }).join("");
}
init();
</script></body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
