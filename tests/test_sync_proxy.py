import math
import wave

import cv2
import numpy as np
import pytest

from src.eval import harness, sync_proxy

RATE = 16000
FPS = 25


def _envelope(n=60, seed=1):
    """A syllable-like on/off pattern per frame (0 = silence)."""
    rng = np.random.default_rng(seed)
    return np.repeat(rng.integers(0, 2, n // 5 + 1), 5)[:n].astype(float)


def _audio_from(env, rate=RATE, fps=FPS):
    """Noise whose loudness follows env, one value per video frame."""
    rng = np.random.default_rng(0)
    per = rate // fps
    return np.concatenate([rng.normal(0, 0.02 + 0.4 * e, per) for e in env]).clip(-1, 1)


def _write_wav(path, x, rate=RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def _write_video(path, opening, size=(100, 120), noise=0.0):
    """Mouth region gets darker as opening grows. Same layout as the harness tests."""
    rng = np.random.default_rng(3)
    h, w = size
    y1, y2, x1, x2 = harness.default_region(h, w)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    assert vw.isOpened()
    for o in opening:
        f = np.full((h, w, 3), 150, np.uint8)
        f[y1:y2, x1:x2] = 150 - int(100 * o)
        if noise:
            f = np.clip(f + rng.normal(0, noise, f.shape), 0, 255).astype(np.uint8)
        vw.write(f)
    vw.release()


def test_audio_energy_known_values():
    x = np.concatenate([np.zeros(640), np.full(640, 0.5)])
    e = sync_proxy.audio_energy(x, RATE, FPS, 2)
    assert e == pytest.approx([0.0, 0.5])


def test_audio_energy_pads_short_audio_and_rejects_bad_args():
    e = sync_proxy.audio_energy(np.full(640, 0.5), RATE, FPS, 3)
    assert e == pytest.approx([0.5, 0.0, 0.0])
    with pytest.raises(ValueError):
        sync_proxy.audio_energy([0.1], RATE, 0, 3)


def test_mouth_opening_rises_when_region_darkens():
    frames = np.full((5, 4, 4, 3), 200.0)
    frames[2] = 100.0
    frames[0] = 200.0
    o = sync_proxy.mouth_opening(frames)
    assert o[2] > 0 and o[0] == 0 and o[1] == 0
    assert o[2] == pytest.approx(100.0)


def test_mouth_opening_accepts_gray_and_rejects_bad_shape():
    assert sync_proxy.mouth_opening(np.zeros((3, 2, 2))).shape == (3,)
    with pytest.raises(ValueError):
        sync_proxy.mouth_opening(np.zeros((3, 2)))


def test_correlate_identical_curves():
    env = _envelope()
    best, lag, zero = sync_proxy.correlate(env, env)
    assert best == pytest.approx(1.0) and lag == 0 and zero == pytest.approx(1.0)


def test_correlate_finds_the_shift():
    env = _envelope()
    mouth = np.roll(env, 3)  # mouth trails audio by 3 frames
    best, lag, zero = sync_proxy.correlate(env, mouth)
    assert lag == 3 and best > 0.9 and zero < best
    best, lag, _ = sync_proxy.correlate(env, np.roll(env, -2))
    assert lag == -2 and best > 0.9


def test_correlate_unrelated_curves_score_low():
    rng = np.random.default_rng(5)
    best, _, _ = sync_proxy.correlate(rng.random(400), rng.random(400))
    assert abs(best) < 0.3


def test_correlate_flat_or_short_is_nan():
    best, lag, zero = sync_proxy.correlate(np.ones(20), _envelope(20))
    assert math.isnan(best) and math.isnan(zero) and lag == 0
    assert math.isnan(sync_proxy.correlate([1, 2], [1, 2])[0])
    with pytest.raises(ValueError):
        sync_proxy.correlate([1, 2, 3], [1, 2])


def test_score_video_matching_vs_mismatched_audio(tmp_path):
    env = _envelope()
    _write_video(tmp_path / "v.mp4", env)
    _write_wav(tmp_path / "match.wav", _audio_from(env))
    _write_wav(tmp_path / "other.wav", _audio_from(_envelope(seed=99)))
    good = sync_proxy.score_video(tmp_path / "v.mp4", tmp_path / "match.wav")
    bad = sync_proxy.score_video(tmp_path / "v.mp4", tmp_path / "other.wav")
    assert good["sync_corr"] > 0.8
    assert good["sync_corr"] > bad["sync_corr"] + 0.3


def test_score_video_silent_audio_is_nan(tmp_path):
    _write_video(tmp_path / "v.mp4", _envelope())
    _write_wav(tmp_path / "s.wav", np.zeros(RATE * 3))
    assert math.isnan(sync_proxy.score_video(tmp_path / "v.mp4", tmp_path / "s.wav")["sync_corr"])


def test_load_audio_bad_file_raises_value_error(tmp_path):
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    with pytest.raises(ValueError):
        sync_proxy.load_audio(tmp_path / "bad.wav")


def test_cli(tmp_path, capsys):
    env = _envelope()
    _write_video(tmp_path / "v.mp4", env)
    _write_wav(tmp_path / "a.wav", _audio_from(env))
    assert sync_proxy.main([str(tmp_path / "v.mp4"), str(tmp_path / "a.wav")]) == 0
    out = capsys.readouterr().out
    assert "proxy only, not SyncNet" in out
    assert sync_proxy.main([str(tmp_path / "v.mp4"), str(tmp_path / "missing.wav")]) == 1


def test_harness_adds_sync_columns(tmp_path):
    env = _envelope()
    _write_video(tmp_path / "v.mp4", env)
    _write_wav(tmp_path / "v.wav", _audio_from(env))
    notes = {}
    rows, errors = harness.evaluate_videos({"v": tmp_path / "v.mp4"}, audios={"v": tmp_path / "v.wav"},
                                           sync_notes=notes)
    assert not errors and not notes
    assert rows[0]["sync_corr"] > 0.8 and rows[0]["sync_lag"] == 0
    assert "sync_corr" in harness.summarise(rows)


def test_harness_keeps_jitter_row_when_audio_unreadable(tmp_path):
    _write_video(tmp_path / "v.mp4", _envelope())
    (tmp_path / "v.wav").write_bytes(b"x")
    notes = {}
    rows, errors = harness.evaluate_videos({"v": tmp_path / "v.mp4"}, audios={"v": tmp_path / "v.wav"},
                                           sync_notes=notes)
    assert len(rows) == 1 and not errors and "v" in notes
    assert math.isnan(rows[0]["sync_corr"])


def test_measure_only_main_writes_sync_columns(tmp_path):
    import csv
    d = tmp_path / "res"
    d.mkdir()
    env = _envelope()
    _write_video(d / "clip.mp4", env)
    _write_wav(d / "clip.wav", _audio_from(env))
    assert harness.main([str(d), "--measure-only", "--out-dir", str(tmp_path / "out")]) == 0
    row = list(csv.DictReader(open(tmp_path / "out" / "results.csv")))[0]
    assert float(row["sync_corr"]) > 0.8
