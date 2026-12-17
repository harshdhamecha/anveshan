"""One-off: move runs/ and data/perception/ to the layout in docs/layout-migration.md.

    uv run python scripts/migrate_layout_v1.py            # dry run: print every move and check it
    uv run python scripts/migrate_layout_v1.py --apply    # move

The runs/ moves are read from the reviewed table in docs/layout-migration.md (section 1), so the doc
is the only list. Rows marked S go under runs/_superseded/<new path>. data/perception/<model>/<video>/
moves to <model>/<split>/<video>/ for exactly the videos of eval/videos_v1.json.

Refuses to start if a source is missing, a target exists, or an unlisted entry would be left behind.
Never deletes a file: after moving it only removes folders that are empty. Checks file counts and
byte totals per entry after each move, and that every relative link in the two moved HTML pages
resolves to an existing file.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

from anveshan.config import ROOT, load_settings
from anveshan.ingest.videos import video_split

DOC = ROOT / "docs" / "layout-migration.md"
ROW = re.compile(r"^\| (\d+) \| `([^`]+)`[^|]*\| `([^`]+)` \| ?(S?) ?\|")
OLD_TOP = ("anomaly_labels", "captioning", "caption_metrics", "gate", "gate_eval", "gate_impact",
           "gate_impact_track", "judge_select", "perceive", "track_gate", "tuning", "windows")
# HTML pages whose relative links depend on their folder depth: (new path under runs/, old prefix, new prefix)
HTML_LINKS = [("captions/viewer/dev/index.html", "../../../data/", "../../../../data/"),
              ("judge/selection/labeling/label.html", "../../data/", "../../../../data/")]


def runs_moves(runs: Path) -> list[tuple[Path, Path]]:
    moves = []
    for line in DOC.read_text().splitlines():
        m = ROW.match(line)
        if m:
            _, old, new, sup = m.groups()
            moves.append((runs / old, runs / ("_superseded/" + new if sup else new)))
    if len(moves) != 44:
        raise SystemExit(f"expected 44 rows in {DOC.name}, parsed {len(moves)}")
    return moves


def perception_moves(perception: Path) -> list[tuple[Path, Path]]:
    moves = []
    for model in sorted(p for p in perception.iterdir() if p.is_dir()):
        for v in sorted(model.iterdir()):
            if v.name in ("dev", "test"):
                raise SystemExit(f"{v} exists: already migrated?")
            if not v.is_dir():
                raise SystemExit(f"unexpected file {v}")
            moves.append((v, model / video_split(v.name) / v.name))  # raises if v is not in the video list
    return moves


def tally(p: Path) -> tuple[int, int]:
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return len(files), sum(f.stat().st_size for f in files)


def check_plan(moves: list[tuple[Path, Path]], runs: Path) -> None:
    errors = [f"missing source {a}" for a, _ in moves if not a.exists()]
    errors += [f"target exists {b}" for _, b in moves if b.exists()]
    targets = [b for _, b in moves]
    errors += [f"two sources -> {b}" for b in set(targets) if targets.count(b) > 1]
    sources = {a for a, _ in moves}
    for top in OLD_TOP:  # nothing under the old folders may be left unlisted
        for p in (runs / top).rglob("*"):
            if p.is_file() and not any(p == s or s in p.parents for s in sources):
                errors.append(f"unlisted file {p}")
    if errors:
        raise SystemExit("plan refused:\n  " + "\n  ".join(errors))


def fix_links(runs: Path) -> None:
    for rel, old, new in HTML_LINKS:
        page = runs / rel
        text = page.read_text()
        n = text.count(old)
        if n == 0 or text.count(new) != 0:
            raise SystemExit(f"{page}: {n} links with {old!r}, {text.count(new)} already with {new!r}")
        text = text.replace(old, new)
        page.write_text(text)
        links = set(re.findall(r'\.\./[^"\'\s)]+', text))
        broken = [x for x in links if not (page.parent / x).resolve().exists()]
        if broken:
            raise SystemExit(f"{page}: {len(broken)} broken links after rewrite, e.g. {broken[:3]}")
        print(f"links: {rel}: {n} rewritten, {len(links)} distinct, all resolve")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    s = load_settings()
    runs, perception = s.paths.runs, s.paths.perception
    moves = runs_moves(runs) + perception_moves(perception)
    check_plan(moves, runs)
    before = {a: tally(a) for a, _ in moves}
    for a, b in moves:
        print(f"{a.relative_to(ROOT)}  ->  {b.relative_to(ROOT)}  ({before[a][0]} files)")
    n_files = sum(c for c, _ in before.values())
    print(f"\n{len(moves)} moves, {n_files} files, plan OK")
    if not args.apply:
        print("dry run: nothing moved (pass --apply)")
        return 0
    for a, b in moves:
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(a, b)
        if tally(b) != before[a]:
            raise SystemExit(f"count/bytes changed for {a} -> {b}: {before[a]} vs {tally(b)}")
    for top in OLD_TOP:  # only empty folders are removed (runs/gate is also a new top-level folder)
        dirs = sorted((d for d in (runs / top).rglob("*") if d.is_dir()), key=lambda p: len(p.parts), reverse=True)
        for d in [*dirs, runs / top]:
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    fix_links(runs)
    left = sorted(p.name for p in runs.iterdir() if p.name in OLD_TOP and p.name != "gate")
    gate_left = sorted(p.name for p in (runs / "gate").iterdir() if p.name not in ("apply", "sweep", "impact"))
    if left or gate_left:
        raise SystemExit(f"old entries still present: {left} {gate_left}")
    print(f"moved {len(moves)} entries, {n_files} files; counts and bytes match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
