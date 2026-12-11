"""Run folder naming (anveshan.ingest.runlog)."""

import re

from anveshan.ingest.runlog import grid_tag, new_run_dir


def test_run_dir_layout_and_tags(tmp_path):
    d = new_run_dir(tmp_path, "windows", "yolo11m", grid_tag(8.0, 6.0))
    assert d.parent == tmp_path / "windows"
    assert re.fullmatch(r"\d{8}-\d{6}_[0-9a-f]{7}_yolo11m_W8_S6|\d{8}-\d{6}_nogit_yolo11m_W8_S6", d.name)


def test_same_second_runs_get_distinct_folders(tmp_path):
    names = {new_run_dir(tmp_path, "gate", "m").name for _ in range(3)}
    assert len(names) == 3  # e.g. <base>, <base>-2, <base>-3 (or new seconds)


def test_grid_tag_formats_fractions():
    assert grid_tag(4.0, 3.0) == "W4_S3"
    assert grid_tag(2.5, 1.5) == "W2.5_S1.5"
