import shutil
import subprocess
import wave

import numpy as np
import pytest

from src.inference import run
from src.preprocess import audio_prepare as ap
from src.preprocess.audio_check import load_wav

RATE = 16000


def _tone(seconds, amp=0.1):
    t = np.arange(int(RATE * seconds)) / RATE
    return amp * np.sin(2 * np.pi * 220 * t)


def _padded(lead, body, tail, amp=0.1):
    return np.concatenate([np.zeros(int(RATE * lead)), _tone(body, amp),
                           np.zeros(int(RATE * tail))])


def _dbfs(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)))


def test_trim_removes_silence_at_both_ends():
    out = ap.trim_silence(_padded(1.0, 2.0, 1.5), RATE)
    assert len(out) / RATE == pytest.approx(2.2, abs=0.05)  # body plus padding


def test_trim_keeps_inner_pause():
    x = np.concatenate([_tone(0.5), np.zeros(RATE), _tone(0.5)])
    assert len(ap.trim_silence(x, RATE)) == len(x)


def test_trim_treats_faint_hiss_as_silence():
    hiss = np.random.default_rng(0).normal(0, 1e-4, RATE)
    out = ap.trim_silence(np.concatenate([hiss, _tone(1.0), hiss]), RATE)
    assert len(out) / RATE == pytest.approx(1.2, abs=0.05)


@pytest.mark.parametrize("x", [np.zeros(0), np.zeros(RATE)])
def test_silent_audio_is_rejected(x):
    with pytest.raises(ap.AudioPrepareError):
        ap.trim_silence(x, RATE)
    with pytest.raises(ap.AudioPrepareError):
        ap.normalize_loudness(x)


@pytest.mark.parametrize("amp", [0.005, 0.8])
def test_normalize_reaches_target(amp):
    assert _dbfs(ap.normalize_loudness(_tone(1.0, amp))) == pytest.approx(ap.TARGET_DBFS)


def test_normalize_does_not_clip_peaky_audio():
    x = _tone(1.0, 0.01)
    x[100] = 0.9
    out = ap.normalize_loudness(x)
    assert np.abs(out).max() == pytest.approx(ap.PEAK_LIMIT)
    assert _dbfs(out) < ap.TARGET_DBFS


def test_prepare_file_limits_length_after_trimming(tmp_path):
    path = tmp_path / "a.wav"
    ap.save_wav(path, _padded(2.0, 3.0, 0.5, amp=0.01), RATE)
    before, after = ap.prepare_file(path, max_seconds=1.0)
    x, rate = load_wav(path)
    assert before == pytest.approx(5.5)
    assert after == pytest.approx(1.0) and len(x) == rate
    assert _dbfs(x) == pytest.approx(ap.TARGET_DBFS, abs=0.1)  # not silence


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_runner_normalizes_copy_with_real_ffmpeg(tmp_path):
    photo = tmp_path / "p.jpg"
    photo.write_bytes(b"x")
    audio = tmp_path / "quiet [clip].wav"
    ap.save_wav(audio, _padded(1.5, 2.0, 1.0, amp=0.01), RATE)
    original = audio.read_bytes()
    _, out = run.prepare_inputs(photo, audio, tmp_path / "w", max_seconds=1,
                                normalizer=run.normalize_audio)
    with wave.open(str(out)) as w:
        assert w.getnframes() == RATE
    assert _dbfs(load_wav(out)[0]) == pytest.approx(ap.TARGET_DBFS, abs=0.1)
    assert audio.read_bytes() == original


def test_runner_converts_whole_file_only_when_normalizing(tmp_path):
    photo, audio = tmp_path / "p.jpg", tmp_path / "a.wav"
    photo.write_bytes(b"x")
    audio.write_bytes(b"x")
    calls, seen = [], []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    run.prepare_inputs(photo, audio, tmp_path / "w", run=fake_run)
    run.prepare_inputs(photo, audio, tmp_path / "w", run=fake_run,
                       normalizer=lambda p, s: seen.append((p.name, s)))
    assert "-t" in calls[0] and "-t" not in calls[1]
    assert seen == [("audio.wav", run.MAX_SECONDS)]


@pytest.mark.parametrize("flag", [[], ["--normalize"]])
def test_dry_run_lists_the_step_only_with_flag(capsys, flag):
    code = run.main(["--photo", "a.jpg", "--audio", "a.wav", "--out", "o.mp4",
                     "--dry-run", *flag])
    text = capsys.readouterr().out
    assert code == 0
    assert ("normalise the loudness" in text) == bool(flag)
    assert (" -t 30 " in text) == (not flag)
