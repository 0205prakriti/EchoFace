"""Contact sheet script, on synthetic videos only."""
import importlib.util
import pathlib
import subprocess
import sys

import cv2
import numpy as np
import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "make_gallery.py"
spec = importlib.util.spec_from_file_location("make_gallery", SCRIPT)
gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)

GAP, LABEL = gallery.GAP, gallery.LABEL


def _video(path, frames, height=48, width=64):
    """Grey video whose brightness rises by 10 per frame, so frames can be told apart."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (width, height))
    for t in range(frames):
        writer.write(np.full((height, width, 3), 10 * t + 20, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("total, count, expected", [
    (20, 5, [2, 6, 10, 14, 18]),
    (10, 1, [5]),
    (3, 5, [0, 1, 2]),
])
def test_frame_indices_are_evenly_spread(total, count, expected):
    assert gallery.frame_indices(total, count) == expected


@pytest.mark.parametrize("total, count", [(0, 5), (10, 0)])
def test_frame_indices_rejects_empty_requests(total, count):
    with pytest.raises(ValueError):
        gallery.frame_indices(total, count)


def test_sample_frames_picks_the_right_frames_and_resizes(tmp_path):
    frames = gallery.sample_frames(_video(tmp_path / "a.avi", 20), 5, 32)
    assert [f.shape for f in frames] == [(24, 32, 3)] * 5
    assert [f.mean() for f in frames] == pytest.approx([40, 80, 120, 160, 200], abs=3)


def test_sheet_has_one_row_per_video_and_leaves_short_rows_white(tmp_path):
    long = _video(tmp_path / "long.avi", 20)
    short = _video(tmp_path / "short.avi", 2, height=96)
    out = tmp_path / "new folder" / "sheet.png"
    height, width = gallery.make_gallery([long, short], out, count=3, width=32)
    assert width == GAP + 3 * (32 + GAP)
    assert height == GAP + (LABEL + 24 + GAP) + (LABEL + 48 + GAP)
    sheet = cv2.imread(str(out))
    assert sheet.shape == (height, width, 3)
    row2 = GAP + (LABEL + 24 + GAP) + LABEL
    assert sheet[row2 + 5, GAP + 5].mean() == pytest.approx(20, abs=3)   # first frame of the short clip
    third = GAP + 2 * (32 + GAP)
    assert (sheet[row2:row2 + 48, third:third + 32] == 255).all()        # no third frame
    assert (sheet[GAP:GAP + LABEL] < 128).any()                          # the file name was drawn


def test_long_and_non_ascii_names_are_made_to_fit():
    label = gallery.fit_label("x" * 100 + "é.mp4", 120)
    assert label.startswith("...") and label.endswith("?.mp4")
    assert cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] <= 120
    assert gallery.fit_label("a.mp4", 120) == "a.mp4"


def test_one_bad_video_means_nothing_is_written(tmp_path):
    good = _video(tmp_path / "good.avi", 5)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    out = tmp_path / "sheet.png"
    for other in (bad, tmp_path / "missing.mp4"):
        with pytest.raises(gallery.GalleryError, match=other.name):
            gallery.make_gallery([good, other], out)
    assert not out.exists()


@pytest.mark.parametrize("kwargs", [{"count": 0}, {"width": 8}])
def test_bad_sizes_are_rejected(tmp_path, kwargs):
    with pytest.raises(gallery.GalleryError):
        gallery.make_gallery([_video(tmp_path / "a.avi", 5)], tmp_path / "s.png", **kwargs)


def test_output_must_be_a_png_so_an_input_is_never_overwritten(tmp_path):
    video = _video(tmp_path / "a.avi", 5)
    before = video.read_bytes()
    with pytest.raises(gallery.GalleryError, match="png"):
        gallery.make_gallery([video], video)
    assert video.read_bytes() == before


def test_command_line_writes_the_sheet_and_reports_errors(tmp_path):
    video = _video(tmp_path / "my result (1).avi", 8)

    def run(*args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True)

    ok = run(video.name, "--frames", "2", "--width", "32")
    assert ok.returncode == 0, ok.stderr
    assert cv2.imread(str(tmp_path / "gallery.png")).shape[1] == GAP + 2 * (32 + GAP)
    failed = run("missing.mp4", "--out", "other.png")
    assert failed.returncode == 1 and "error:" in failed.stderr
    assert not (tmp_path / "other.png").exists()
