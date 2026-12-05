"""One-euro post-processing, on synthetic videos only."""
import shutil
import subprocess
import wave

import cv2
import numpy as np
import pytest

from src.eval import harness
from src.inference import run, smooth_video

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

H, W, FRAMES = 120, 160, 30


def _flicker_video(path, audio=False):
    """Grey video whose brightness flips every frame."""
    silent = path.with_name("silent.avi")
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (W, H))
    for t in range(FRAMES):
        writer.write(np.full((H, W, 3), 100 + 40 * (t % 2), np.uint8))
    writer.release()
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent)]
    if audio:
        tone = path.with_name("tone.wav")
        with wave.open(str(tone), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00\x10" * int(16000 * FRAMES / 25))
        cmd += ["-i", str(tone), "-c:a", "aac"]
    subprocess.run(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _has_audio(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    return "Audio:" in r.stderr


def test_default_region_is_inside_frame_and_covers_measured_mouth():
    y1, y2, x1, x2 = smooth_video.lower_face_region(432, 768)
    my1, my2, mx1, mx2 = harness.default_region(432, 768)
    assert 0 <= y1 <= my1 < my2 <= y2 <= 432
    assert 0 <= x1 <= mx1 < mx2 <= x2 <= 768


@pytest.mark.parametrize("region", [(5, 5, 0, 10), (0, 10, 8, 2), (-1, 10, 0, 10), (0, 200, 0, 10)])
def test_bad_regions_are_rejected(region):
    with pytest.raises(ValueError):
        smooth_video.check_region(region, H, W)


def test_transform_changes_only_the_region_and_fades_at_its_edge():
    transform = smooth_video.one_euro_transform((20, 80, 30, 110), edge=8)(H, W, 25.0)
    dark = np.full((H, W, 3), 50, np.uint8)
    bright = np.full((H, W, 3), 200, np.uint8)
    transform(dark)
    out = transform(bright)
    assert out.dtype == np.uint8 and out.shape == bright.shape
    assert out[50, 70, 0] < 200          # centre is smoothed towards the previous frame
    assert out[20, 70, 0] == 200         # outer border of the box is untouched
    assert out[50, 70, 0] < out[24, 70, 0] < 200
    outside = out.copy()
    outside[20:80, 30:110] = 200
    assert np.array_equal(outside, bright)


@needs_ffmpeg
def test_synthetic_video_gets_less_jitter_in_region_and_keeps_audio(tmp_path):
    src = _flicker_video(tmp_path / "in (1).mp4", audio=True)
    out = tmp_path / "out.mp4"
    assert smooth_video.smooth_file(src, out) == FRAMES
    before, after = harness.video_metrics(src), harness.video_metrics(out)
    assert after["frames"] == FRAMES
    assert after["jitter"] < 0.5 * before["jitter"]
    corner = (0, 30, 0, 30)
    assert harness.video_metrics(out, corner)["jitter"] > 0.9 * before["jitter"]
    assert _has_audio(out)


@needs_ffmpeg
def test_in_place_works_without_audio_and_leaves_no_scratch_files(tmp_path):
    folder = tmp_path / "v"
    folder.mkdir()
    src = _flicker_video(tmp_path / "in.mp4")
    target = folder / "result [1].mp4"
    shutil.copyfile(src, target)
    smooth_video.smooth_file(target)
    assert harness.video_metrics(target)["jitter"] < harness.video_metrics(src)["jitter"]
    assert [p.name for p in folder.iterdir()] == [target.name]


@needs_ffmpeg
def test_failure_leaves_the_video_unchanged(tmp_path):
    src = _flicker_video(tmp_path / "in.mp4")
    original = src.read_bytes()
    with pytest.raises(RuntimeError, match="left unfiltered"):
        run.filter_video(src, (0, H + 1, 0, W))
    assert src.read_bytes() == original


def test_unreadable_video_is_reported(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(smooth_video.SmoothVideoError):
        smooth_video.smooth_file(bad)


ARGS = ["--photo", "a.jpg", "--audio", "a.wav", "--out", "o.mp4", "--dry-run"]


def test_dry_run_lists_the_filter_only_when_asked(capsys):
    assert run.main(ARGS) == 0
    assert "one-euro" not in capsys.readouterr().out
    assert run.main(ARGS + ["--filter", "one-euro"]) == 0
    assert "one-euro filter" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [
    ["--filter-region", "0", "10", "0", "10"],
    ["--filter", "one-euro", "--filter-region", "10", "0", "0", "10"],
])
def test_bad_filter_flags_are_rejected(extra, capsys):
    assert run.main(ARGS + extra) == 2
    assert "--filter-region" in capsys.readouterr().err


@pytest.mark.parametrize("flags, expected", [([], None), (["--filter", "one-euro"], [1, 9, 2, 8])])
def test_runner_filters_after_inference(tmp_path, monkeypatch, flags, expected):
    w2l = tmp_path / "Wav2Lip"
    w2l.mkdir()
    ckpt = tmp_path / "c.pth"
    ckpt.write_bytes(b"x")
    out = tmp_path / "o.mp4"
    calls = []

    def fake_run(cmd, **kw):
        out.write_bytes(b"video")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(run.patch_wav2lip, "apply_all", lambda root: [])
    monkeypatch.setattr(run, "prepare_inputs", lambda *a, **k: ("f.jpg", "a.wav"))
    monkeypatch.setattr(run.subprocess, "run", fake_run)
    monkeypatch.setattr(run, "filter_video", lambda path, region: calls.append((path, region)))
    argv = ["--photo", "a.jpg", "--audio", "a.wav", "--out", str(out),
            "--wav2lip-dir", str(w2l), "--checkpoint", str(ckpt)] + flags
    if expected:
        argv += ["--filter-region", *map(str, expected)]
    assert run.main(argv) == 0
    assert calls == ([(out.resolve(), expected)] if flags else [])
