"""Run folder layout and Stage 1 output paths (anveshan.ingest.runlog)."""

import re

import pytest

from anveshan.config import load_settings
from anveshan.ingest.runlog import (
    grid_tag,
    new_run_dir,
    newest_run,
    run_folder,
    video_dir,
)
from anveshan.ingest.videos import load_videos


def test_every_qualifier_is_a_folder_and_the_run_is_only_ts_git(tmp_path):
    d = new_run_dir(tmp_path, run_folder("perception", "windows", "yolo11m", grid_tag(8.0, 6.0), "dev"))
    assert d.parent == tmp_path / "perception" / "windows" / "yolo11m" / "W8_S6" / "dev"
    assert re.fullmatch(r"\d{8}-\d{6}_([0-9a-f]{7}|nogit)", d.name)


def test_same_second_runs_get_distinct_folders(tmp_path):
    names = {new_run_dir(tmp_path, run_folder("gate", "apply")).name for _ in range(3)}
    assert len(names) == 3  # e.g. <base>, <base>-2, <base>-3 (or new seconds)


@pytest.mark.parametrize("bad", ["", "a/b", ".", ".."])
def test_run_folder_refuses_bad_levels(bad):
    with pytest.raises(ValueError):
        run_folder("gate", bad)


def test_newest_run_ignores_files_and_non_run_folders(tmp_path):
    assert newest_run(tmp_path / "missing") is None
    for name in ("20261210-175810", "20261215-124208_55d751a", "20261215-124208_55d751a-2"):
        (tmp_path / name).mkdir()
    (tmp_path / "labeling").mkdir()        # not a run
    (tmp_path / "index.html").write_text("")  # not a run
    assert newest_run(tmp_path).name == "20261215-124208_55d751a-2"


def test_video_dir_puts_each_video_under_its_own_split():
    s = load_settings()
    dev, test = load_videos(s, "dev")[0], load_videos(s, "test")[0]
    root = s.paths.perception / "yolo11l"
    assert video_dir(s, dev.video_id, "yolo11l.pt") == root / "dev" / dev.video_id
    assert video_dir(s, test.video_id, "yolo11l.pt") == root / "test" / test.video_id
    with pytest.raises(ValueError):
        video_dir(s, "not_a_video", "yolo11l.pt")


def test_grid_tag_formats_fractions():
    assert grid_tag(4.0, 3.0) == "W4_S3"
    assert grid_tag(2.5, 1.5) == "W2.5_S1.5"


def test_stage_folders_match_the_layout():
    from anveshan.caption.__main__ import caption_runs_folder
    from anveshan.eval.gate_eval import sweep_runs_folder
    from anveshan.eval.gate_impact import impact_runs_folder

    assert caption_runs_folder("qwen3vl8b-fp8", "W8_S6", "test") == "captions/models/qwen3vl8b-fp8/W8_S6/test"
    assert sweep_runs_folder("configs/sweeps/gate_track_v1.yaml", "dev") == "gate/sweep/gate_track_v1/dev"
    assert impact_runs_folder("gate_impact", "metrics") == "gate/impact/motion/metrics"
    assert impact_runs_folder("gate_impact_track", "judge") == "gate/impact/track/judge"
    with pytest.raises(SystemExit):
        impact_runs_folder("gate_other", "judge")
