"""Feathered seam post-process, on synthetic videos only."""
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from src.inference import blend, feather_video, run, smooth_video

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

H, W, FRAMES = 120, 160, 12
BOX = (40, 90, 50, 110)


def _photo():
    rng = np.random.default_rng(0)
    return np.clip(120 + rng.normal(0, 2, (H, W, 3)), 0, 255).astype(np.uint8)


def _hard_paste(photo, t):
    patch = np.full((BOX[1] - BOX[0], BOX[3] - BOX[2], 3), 200 - 5 * t, np.uint8)
    return blend.feather_paste(photo, patch, BOX, 0)


def _video(path, photo):
    silent = path.with_name("silent.avi")
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (W, H))
    for t in range(FRAMES):
        writer.write(_hard_paste(photo, t))
    writer.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-c:v", "libx264",
                    "-crf", "10", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_transform_feathers_the_border_and_keeps_the_rest():
    photo = _photo()
    frame = _hard_paste(photo, 0)
    out = feather_video.feather_transform(photo, BOX, 6)(H, W, 25.0)(frame)
    y1, y2, x1, x2 = BOX
    assert np.array_equal(out[y1, x1:x2], photo[y1, x1:x2])        # border row = photo
    assert np.array_equal(out[y1 + 25, x1 + 30], frame[y1 + 25, x1 + 30])  # core untouched
    assert photo[y1 + 2, x1 + 30, 0] < out[y1 + 2, x1 + 30, 0] < 200       # ramp between
    mask = np.ones((H, W), bool)
    mask[y1:y2, x1:x2] = False
    assert np.array_equal(out[mask], frame[mask])                   # outside is exact
    assert blend.seam_metric(out, BOX)["ratio"] < 0.2 * blend.seam_metric(frame, BOX)["ratio"]


def test_feather_zero_changes_nothing():
    photo = _photo()
    frame = _hard_paste(photo, 3)
    out = feather_video.feather_transform(photo, BOX, 0)(H, W, 25.0)(frame)
    assert np.array_equal(out, frame)


def test_photo_of_another_size_is_resized():
    photo = cv2.resize(_photo(), (W * 2, H * 2))
    frame = _hard_paste(_photo(), 0)
    out = feather_video.feather_transform(photo, BOX, 4)(H, W, 25.0)(frame)
    assert out.shape == frame.shape


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        feather_video.feather_transform(_photo(), BOX, -1)
    with pytest.raises(ValueError):
        feather_video.feather_transform(_photo(), (0, H + 5, 0, W), 4)(H, W, 25.0)
    with pytest.raises(ValueError):
        feather_video.feather_transform(np.zeros((H, W), np.uint8), BOX, 4)(H, W, 25.0)


@needs_ffmpeg
def test_video_seam_drops_after_feathering(tmp_path):
    photo = _photo()
    cv2.imwrite(str(tmp_path / "face.png"), photo)
    src = _video(tmp_path / "in.mp4", photo)
    out = tmp_path / "out.mp4"
    assert feather_video.feather_file(src, tmp_path / "face.png", out, BOX, 6) == FRAMES
    before, after = feather_video.video_seam(src, BOX), feather_video.video_seam(out, BOX)
    assert after < 0.3 * before


@needs_ffmpeg
def test_missing_photo_and_failure_leave_video_unchanged(tmp_path):
    photo = _photo()
    cv2.imwrite(str(tmp_path / "face.png"), photo)
    src = _video(tmp_path / "in.mp4", photo)
    original = src.read_bytes()
    with pytest.raises(smooth_video.SmoothVideoError):
        feather_video.feather_file(src, tmp_path / "nope.png", region=BOX)
    with pytest.raises(RuntimeError, match="left as Wav2Lip wrote it"):
        run.feather_video(src, tmp_path / "face.png", (0, H + 1, 0, W), 4)
    assert src.read_bytes() == original


ARGS = ["--photo", "a.jpg", "--audio", "a.wav", "--out", "o.mp4", "--dry-run"]


def test_dry_run_lists_feathering_only_when_asked(capsys):
    assert run.main(ARGS) == 0
    assert "feather" not in capsys.readouterr().out
    assert run.main(ARGS + ["--feather", "8"]) == 0
    assert "feather the mouth seam" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [
    ["--feather", "-1"],
    ["--feather-region", "0", "10", "0", "10"],
    ["--feather", "4", "--feather-region", "10", "0", "0", "10"],
])
def test_bad_feather_flags_are_rejected(extra, capsys):
    assert run.main(ARGS + extra) == 2
    assert "--feather" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--feather", "8", "--feather-region", "1", "9", "2", "8"]])
def test_runner_feathers_after_inference(tmp_path, monkeypatch, flags):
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
    monkeypatch.setattr(run, "feather_video", lambda *a: calls.append(a))
    argv = ["--photo", "a.jpg", "--audio", "a.wav", "--out", str(out),
            "--wav2lip-dir", str(w2l), "--checkpoint", str(ckpt)] + flags
    assert run.main(argv) == 0
    assert calls == ([(out.resolve(), "f.jpg", [1, 9, 2, 8], 8)] if flags else [])
