"""Load one caption set (tag + grid + split) into the event index.

All database writes happen in one transaction: this tag/grid/split's windows (and, by cascade, its
events, vectors and groups) are deleted and written again, so a rebuild replaces exactly that caption
set and gives the same rows every time. Embedding happens before the transaction, through the
embedding cache, so a rebuild with unchanged captions calls no model.

Inputs: Stage 2 tables (paths.captions/<tag>/<grid>/<split>/{events,windows}.parquet), Stage 1
tracks and windows tables of captioning.windows_from, and the `gate:` block, applied with the same
gate_input + select_windows the captioning CLI uses. On dev every window is stored with `gate_kept`;
on test/production the gate runs before captioning, so every stored window is kept.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from anveshan.caption.cache import tables_dir
from anveshan.config import GateSettings, Settings
from anveshan.index import db
from anveshan.index.embed import CachedEmbedder, Embedder
from anveshan.index.grouping import GroupEvent, Link, find_links, group_ids
from anveshan.ingest.gate import gate_input, select_windows
from anveshan.ingest.runlog import grid_tag, video_dir
from anveshan.ingest.videos import load_videos
from anveshan.ingest.windows import windows_filename

log = logging.getLogger("anveshan.index.build")
WINDOW_SETS = ("all", "gated")


def caption_grid(s: Settings) -> str:
    return grid_tag(s.captioning.grid.length_s, s.captioning.grid.stride_s)


def event_key(tag: str, grid: str, video_id: str, window_idx: int, event_idx: int) -> str:
    return f"{tag}|{grid}|{video_id}|{int(window_idx)}|{int(event_idx)}"


def embedded_text(template: str, who: str, action: str, where: str) -> str:
    return template.format(who=who.strip(), action=action.strip(), where=where.strip())


def gate_name(s: Settings, gate: GateSettings) -> str:
    """The shortlist id of the configured gate (matched by Stage 1b's parameter hash), else mode-hash."""
    from anveshan.eval.gate_impact import to_gate
    from anveshan.eval.gate_sweep import param_hash

    h = param_hash(gate)
    for sec in (s.eval.gate_impact_track, s.eval.gate_impact):
        for e in (sec.shortlist if sec else []):
            if e.mode == gate.mode and param_hash(to_gate(e, gate)) == h:
                return e.id
    return f"{gate.mode}-{h}"


def kept_windows(s: Settings, video_ids: list[str], grid: str) -> set[tuple[str, int]]:
    """(video_id, window_idx) kept by the configured gate, from the stored Stage 1 windows tables."""
    wm = s.captioning.windows_from
    length, stride = s.captioning.grid.length_s, s.captioning.grid.stride_s
    tables = [pl.read_parquet(video_dir(s, v, wm) / windows_filename(length, stride)) for v in video_ids]
    ready = gate_input(pl.concat(tables), s.gate, lambda v: video_dir(s, v, wm))
    sel = select_windows(ready, s.gate).filter("keep")
    return set(sel.select("video_id", "window_idx").iter_rows())


@dataclass
class CaptionSet:
    tag: str
    grid: str
    split: str
    videos: list[dict]
    tracks: list[dict]
    windows: list[dict]
    events: list[dict]
    gate_name: str
    input_sha256: dict[str, str] = field(default_factory=dict)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_caption_set(s: Settings, tag: str, split: str) -> CaptionSet:
    grid = caption_grid(s)
    d = tables_dir(s.paths.captions, tag, grid, split)
    if not (d / "events.parquet").exists():
        raise SystemExit(f"no captions at {d}: run anveshan.caption for tag {tag}, split {split}")
    ev = pl.read_parquet(d / "events.parquet").sort("video_id", "window_idx", "event_idx")
    wins = pl.read_parquet(d / "windows.parquet").sort("video_id", "window_idx")
    entries = load_videos(s, split)
    wm = s.captioning.windows_from
    videos, tracks = [], []
    for e in entries:
        vd = video_dir(s, e.video_id, wm)
        meta = json.loads((vd / "meta.json").read_text())
        videos.append({"video_id": e.video_id, "split": split, "category": e.category,
                       "duration_s": float(meta["duration"])})
        for t in pl.read_parquet(vd / "tracks.parquet").sort("track_id").iter_rows(named=True):
            tracks.append({"video_id": e.video_id, **t})
    vids = [v["video_id"] for v in videos]
    unknown = set(wins["video_id"]) - set(vids)
    if unknown:
        raise SystemExit(f"captions for videos not in the {split} list: {sorted(unknown)}")

    kept = kept_windows(s, sorted(set(wins["video_id"])), grid)
    have = set(wins.select("video_id", "window_idx").iter_rows())
    if not kept <= have:
        raise SystemExit(f"{len(kept - have)} gate-kept windows have no caption record in {d}")
    gname = gate_name(s, s.gate)
    windows = [{"caption_tag": tag, "grid": grid, "video_id": w["video_id"], "window_idx": w["window_idx"],
                "start_s": w["start"], "end_s": w["end"], "status": w["status"], "scene": w["scene"],
                "gate_kept": (w["video_id"], w["window_idx"]) in kept, "gate_name": gname}
               for w in wins.iter_rows(named=True)]
    win_by = {(w["video_id"], w["window_idx"]): w for w in windows}
    tpl = s.index.text_template
    events = []
    for e in ev.iter_rows(named=True):
        w = win_by[(e["video_id"], e["window_idx"])]
        if (e["window_start"], e["window_end"]) != (w["start_s"], w["end_s"]):
            raise SystemExit(f"event {e['video_id']}#{e['window_idx']}.{e['event_idx']}: window times differ "
                             "between events.parquet and windows.parquet")
        events.append({"event_key": event_key(tag, grid, e["video_id"], e["window_idx"], e["event_idx"]),
                       "caption_tag": tag, "grid": grid, "video_id": e["video_id"], "window_idx": e["window_idx"],
                       "event_idx": e["event_idx"], "start_s": w["start_s"], "end_s": w["end_s"],
                       "phase": e["phase"], "who": e["who"], "action": e["action"], "objects": list(e["objects"]),
                       "place": e["where"], "anomaly": e["anomaly"], "is_duplicate": e["is_duplicate"],
                       "gate_kept": w["gate_kept"], "text": embedded_text(tpl, e["who"], e["action"], e["where"])})
    return CaptionSet(tag, grid, split, videos, tracks, windows, events, gname,
                      {"events.parquet": sha256(d / "events.parquet"), "windows.parquet": sha256(d / "windows.parquet")})


@dataclass
class ModelGroups:
    model_id: str
    links: dict[str, list[Link]]  # window set -> links
    groups: dict[str, dict[str, str]]  # window set -> {event_key: group_id}


def compute_groups(cs: CaptionSet, model_id: str, vectors: np.ndarray, min_similarity: float) -> ModelGroups:
    """Groups for both window sets. vectors[i] belongs to cs.events[i]."""
    links, groups = {}, {}
    for ws in WINDOW_SETS:
        idx = [i for i, e in enumerate(cs.events) if ws == "all" or e["gate_kept"]]
        ge = [GroupEvent(cs.events[i]["event_key"], cs.events[i]["video_id"], cs.events[i]["window_idx"],
                         cs.events[i]["event_idx"]) for i in idx]
        links[ws] = find_links(ge, vectors[idx], min_similarity)
        groups[ws] = group_ids(ge, links[ws])
    return ModelGroups(model_id, links, groups)


def write(conn, s: Settings, cs: CaptionSet, vectors: dict[str, np.ndarray], groups: dict[str, ModelGroups]) -> None:
    """Replace this caption set in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO videos (video_id, split, category, duration_s) VALUES (%(video_id)s, %(split)s, "
            "%(category)s, %(duration_s)s) ON CONFLICT (video_id) DO UPDATE SET split = EXCLUDED.split, "
            "category = EXCLUDED.category, duration_s = EXCLUDED.duration_s", cs.videos)
        vids = [v["video_id"] for v in cs.videos]
        cur.execute("DELETE FROM tracks WHERE video_id = ANY(%s)", (vids,))
        cur.executemany(
            "INSERT INTO tracks (video_id, track_id, class_name, first_t, last_t, n_frames, mean_conf) VALUES "
            "(%(video_id)s, %(track_id)s, %(class_name)s, %(first_t)s, %(last_t)s, %(n_frames)s, %(mean_conf)s)",
            cs.tracks)
        cur.execute("DELETE FROM windows WHERE caption_tag = %s AND grid = %s AND video_id IN "
                    "(SELECT video_id FROM videos WHERE split = %s)", (cs.tag, cs.grid, cs.split))
        cur.executemany(
            "INSERT INTO windows (caption_tag, grid, video_id, window_idx, start_s, end_s, status, scene, gate_kept, "
            "gate_name) VALUES (%(caption_tag)s, %(grid)s, %(video_id)s, %(window_idx)s, %(start_s)s, %(end_s)s, "
            "%(status)s, %(scene)s, %(gate_kept)s, %(gate_name)s)", cs.windows)
        cur.executemany(
            "INSERT INTO events (event_key, caption_tag, grid, video_id, window_idx, event_idx, start_s, end_s, phase, "
            "who, action, objects, place, anomaly, is_duplicate, gate_kept, text) VALUES (%(event_key)s, "
            "%(caption_tag)s, %(grid)s, %(video_id)s, %(window_idx)s, %(event_idx)s, %(start_s)s, %(end_s)s, "
            "%(phase)s, %(who)s, %(action)s, %(objects)s, %(place)s, %(anomaly)s, %(is_duplicate)s, %(gate_kept)s, "
            "%(text)s)", cs.events)
        for model_id, vec in vectors.items():
            db.register_model(conn, model_id, s.index.models[model_id])
            dim = s.index.models[model_id].dim
            cur.executemany("INSERT INTO event_embeddings (event_key, model_id, dim, embedding) VALUES (%s, %s, %s, %s)",
                            [(e["event_key"], model_id, dim, v) for e, v in zip(cs.events, vec, strict=True)])
            mg = groups.get(model_id)
            if mg is not None:
                cur.executemany("INSERT INTO event_groups (event_key, model_id, window_set, group_id) "
                                "VALUES (%s, %s, %s, %s)",
                                [(k, model_id, ws, g) for ws in WINDOW_SETS for k, g in sorted(mg.groups[ws].items())])
            db.create_ann_indexes(conn, s, model_id)


def build(conn, s: Settings, tag: str, split: str, embedders: list[Embedder]) -> tuple[CaptionSet, dict, dict]:
    """Load, embed (cached), group and write one caption set. Returns the set, the per-model vectors
    and the per-model groups (models with group_min_similarity unset get none)."""
    cs = load_caption_set(s, tag, split)
    texts = [e["text"] for e in cs.events]
    vectors, groups = {}, {}
    for emb in embedders:
        cached = CachedEmbedder(emb, conn)
        vectors[emb.model_id] = cached.embed_documents(texts)
        log.info("%s: %d texts embedded (%d from cache, %d new)", emb.model_id, len(texts), cached.hits, cached.misses)
        thr = s.index.models[emb.model_id].group_min_similarity
        if thr is None:
            log.warning("%s: group_min_similarity is unset; no groups (search with collapse will refuse)", emb.model_id)
        else:
            groups[emb.model_id] = compute_groups(cs, emb.model_id, vectors[emb.model_id], thr)
    write(conn, s, cs, vectors, groups)
    return cs, vectors, groups


# ---------------------------------------------------------------- reports


def counts(conn, tag: str, grid: str, split: str) -> dict:
    q = ("SELECT count(*) FILTER (WHERE TRUE), count(*) FILTER (WHERE w.gate_kept) FROM windows w JOIN videos v "
         "USING (video_id) WHERE w.caption_tag = %s AND w.grid = %s AND v.split = %s")
    nw, nwk = conn.execute(q, (tag, grid, split)).fetchone()
    q = ("SELECT count(*), count(*) FILTER (WHERE e.gate_kept) FROM events e JOIN videos v USING (video_id) "
         "WHERE e.caption_tag = %s AND e.grid = %s AND v.split = %s")
    ne, nek = conn.execute(q, (tag, grid, split)).fetchone()
    emb = dict(conn.execute(
        "SELECT x.model_id, count(*) FROM event_embeddings x JOIN events e USING (event_key) JOIN videos v USING "
        "(video_id) WHERE e.caption_tag = %s AND e.grid = %s AND v.split = %s GROUP BY 1", (tag, grid, split)).fetchall())
    grp = {f"{m}/{ws}": {"rows": n, "groups": g} for m, ws, n, g in conn.execute(
        "SELECT g.model_id, g.window_set, count(*), count(DISTINCT g.group_id) FROM event_groups g JOIN events e "
        "USING (event_key) JOIN videos v USING (video_id) WHERE e.caption_tag = %s AND e.grid = %s AND v.split = %s "
        "GROUP BY 1, 2 ORDER BY 1, 2", (tag, grid, split)).fetchall()}
    return {"windows": nw, "windows_gate_kept": nwk, "events": ne, "events_gate_kept": nek,
            "videos": conn.execute("SELECT count(*) FROM videos WHERE split = %s", (split,)).fetchone()[0],
            "tracks": conn.execute("SELECT count(*) FROM tracks t JOIN videos v USING (video_id) WHERE v.split = %s",
                                   (split,)).fetchone()[0],
            "event_embeddings": emb, "event_groups": grp}


def _short(e: dict) -> str:
    return f"`{e['video_id']}` w{e['window_idx']}.{e['event_idx']} ({e['start_s']:g}–{e['end_s']:g} s): {e['text']}"


def links_report(cs: CaptionSet, mg: ModelGroups, n_links: int, n_groups: int, seed: int) -> str:
    """Markdown: n random links and the n longest groups, per window set."""
    by_key = {e["event_key"]: e for e in cs.events}
    out = [f"# Grouping: {cs.tag} / {cs.grid} / {cs.split} / {mg.model_id}", ""]
    for ws in WINDOW_SETS:
        links = mg.links[ws]
        sizes: dict[str, int] = {}
        for g in mg.groups[ws].values():
            sizes[g] = sizes.get(g, 0) + 1
        hist: dict[int, int] = {}
        for n in sizes.values():
            hist[n] = hist.get(n, 0) + 1
        out += [f"## Window set `{ws}`", "",
                (f"{len(mg.groups[ws])} events, {len(links)} links, {len(sizes)} groups. "
                 f"Group sizes: {', '.join(f'{k}: {v}' for k, v in sorted(hist.items()))}."), "",
                f"### {n_links} random links (seed {seed})", ""]
        for lk in random.Random(seed).sample(links, min(n_links, len(links))):
            out += [f"- **{lk.similarity:.3f}**", f"  - {_short(by_key[lk.prev_key])}",
                    f"  - {_short(by_key[lk.next_key])}"]
        out += ["", f"### {n_groups} longest groups", ""]
        longest = sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:n_groups]
        sims = {(lk.prev_key, lk.next_key): lk.similarity for lk in links}
        for g, n in longest:
            members = sorted((k for k, gg in mg.groups[ws].items() if gg == g),
                             key=lambda k: (by_key[k]["window_idx"], by_key[k]["event_idx"]))
            out.append(f"- **{n} events**, {by_key[members[0]]['start_s']:g}–{by_key[members[-1]]['end_s']:g} s")
            for a, k in enumerate(members):
                link = f" (← {sims[(members[a - 1], k)]:.3f})" if a else ""
                out.append(f"  - {_short(by_key[k])}{link}")
        out.append("")
    return "\n".join(out)
