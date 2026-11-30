import csv
import math

import cv2
import numpy as np
import pytest

from src.eval import harness


def _video(path, frames=12, size=(100, 120), noise=0.0, seed=0):
    """Write a small mp4 whose mouth region (lower centre) has a moving bar plus optional noise."""
    rng = np.random.default_rng(seed)
    h, w = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    assert vw.isOpened()
    y1, y2, x1, x2 = harness.default_region(h, w)
    for i in range(frames):
        f = np.full((h, w, 3), 100, np.uint8)
        f[y1:y2, x1:x1 + 3 + 2 * (i % 5)] = 220
        if noise:
            f = np.clip(f + rng.normal(0, noise, f.shape), 0, 255).astype(np.uint8)
        vw.write(f)
    vw.release()
    return path


def test_static_frames_have_zero_jitter():
    frames = np.full((6, 8, 8, 3), 50, np.float32)
    m = harness.region_metrics(frames)
    assert m["jitter"] == 0 and m["accel"] == 0 and m["motion"] == 0
    assert math.isnan(m["jitter_per_motion"])


def test_known_alternating_signal():
    frames = np.zeros((4, 2, 2, 3), np.float32)
    frames[1::2] = 10
    m = harness.region_metrics(frames)
    assert m["jitter"] == pytest.approx(10)
    assert m["accel"] == pytest.approx(20)
    assert m["frames"] == 4


def test_noisy_video_has_more_jitter(tmp_path):
    clean = harness.video_metrics(_video(tmp_path / "a.mp4"))
    noisy = harness.video_metrics(_video(tmp_path / "b.mp4", noise=15))
    assert noisy["jitter"] > clean["jitter"]


def test_explicit_region(tmp_path):
    v = _video(tmp_path / "a.mp4")
    assert harness.video_metrics(v, (0, 10, 0, 10))["jitter"] < harness.video_metrics(v)["jitter"]


def test_too_few_frames_and_missing_file(tmp_path):
    with pytest.raises(ValueError):
        harness.load_region(_video(tmp_path / "s.mp4", frames=2))
    with pytest.raises(ValueError):
        harness.load_region(tmp_path / "missing.mp4")


def test_csv_and_summary(tmp_path):
    rows = [{"name": "a", "frames": 5, "jitter": 1.0, "accel": 2.0, "motion": 4.0, "jitter_per_motion": 0.25},
            {"name": "b", "frames": 5, "jitter": 3.0, "accel": 4.0, "motion": 4.0, "jitter_per_motion": float("nan")}]
    harness.write_csv(rows, tmp_path / "r.csv")
    got = list(csv.DictReader(open(tmp_path / "r.csv")))
    assert [r["name"] for r in got] == ["a", "b"]
    s = harness.summarise(rows)
    assert s["jitter"]["mean"] == 2.0 and s["jitter"]["max"] == 3.0
    assert s["jitter_per_motion"]["mean"] == 0.25  # NaN ignored
    assert "2 result(s)" in harness.format_summary(rows)
    assert harness.summarise([]) == {}


def test_find_pairs(tmp_path):
    for n in ["a.jpg", "a.wav", "b.PNG", "b.mp3", "c.jpg", "d.wav", "notes.txt"]:
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    pairs, unmatched = harness.find_pairs(tmp_path)
    assert [p[0] for p in pairs] == ["a", "b"]
    assert sorted(pathname.rsplit("/", 1)[-1] for pathname in unmatched) == ["c.jpg", "d.wav"]


def _fake_runner(fail=()):
    def run_main(argv):
        out = argv[argv.index("--out") + 1]
        if any(f in out for f in fail):
            return 1
        _video(out)
        return 0
    return run_main


def _pairs_folder(tmp_path, stems):
    d = tmp_path / "in"
    d.mkdir()
    for s in stems:
        (d / f"{s}.jpg").write_bytes(b"x")
        (d / f"{s}.wav").write_bytes(b"x")
    return d


def test_main_writes_csv(tmp_path, capsys):
    d = _pairs_folder(tmp_path, ["one", "two words"])
    code = harness.main([str(d), "--out-dir", str(tmp_path / "out")], run_main=_fake_runner())
    assert code == 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "results.csv")))
    assert [r["name"] for r in rows] == ["one", "two words"]
    assert "2 result(s)" in capsys.readouterr().out


def test_main_one_failure_keeps_the_rest(tmp_path, capsys):
    d = _pairs_folder(tmp_path, ["good", "bad"])
    code = harness.main([str(d), "--out-dir", str(tmp_path / "out")], run_main=_fake_runner(fail=["bad"]))
    assert code == 1
    rows = list(csv.DictReader(open(tmp_path / "out" / "results.csv")))
    assert [r["name"] for r in rows] == ["good"]
    assert "failed: bad" in capsys.readouterr().err


def test_main_passes_options_to_runner(tmp_path):
    d = _pairs_folder(tmp_path, ["x"])
    seen = []

    def run_main(argv):
        seen.append(argv)
        return 1
    harness.main([str(d), "--out-dir", str(tmp_path / "o"), "--smooth", "0.5", "--wav2lip-dir", "W"], run_main=run_main)
    argv = seen[0]
    assert argv[argv.index("--smooth") + 1] == "0.5"
    assert argv[argv.index("--wav2lip-dir") + 1] == "W"


def test_measure_only(tmp_path, capsys):
    d = tmp_path / "vids"
    d.mkdir()
    _video(d / "r1.mp4")
    _video(d / "r2.mp4", noise=10)
    assert harness.main([str(d), "--measure-only", "--out-dir", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "results.csv").exists()


def test_bad_folder_and_empty_folder(tmp_path, capsys):
    assert harness.main([str(tmp_path / "nope")]) == 1
    e = tmp_path / "empty"
    e.mkdir()
    assert harness.main([str(e), "--out-dir", str(tmp_path / "o")]) == 1
    assert harness.main([str(e), "--measure-only", "--out-dir", str(tmp_path / "o")]) == 1
