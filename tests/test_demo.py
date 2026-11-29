import pytest

from src.app import demo


def _fake_runner(code=0, write=True, text="log line"):
    seen = {}

    def runner(argv):
        seen["argv"] = argv
        if write:
            out = argv[argv.index("--out") + 1]
            open(out, "wb").write(b"video")
        print(text)
        return code

    runner.seen = seen
    return runner


@pytest.mark.parametrize("label,value", [("Off (1.0)", 1.0), ("Default (0.7)", 0.7), ("Very steady (0.5)", 0.5), (0.6, 0.6), ("0.9", 0.9)])
def test_resolve_smooth_accepts_labels_and_numbers(label, value):
    assert demo.resolve_smooth(label) == value


@pytest.mark.parametrize("bad", [0, -1, 1.5, "fast", None])
def test_resolve_smooth_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        demo.resolve_smooth(bad)


def test_make_video_passes_arguments_and_returns_path(tmp_path):
    r = _fake_runner()
    path, log = demo.make_video("Me (1) [x].jpg", "it's.wav", "Very steady (0.5)", tmp_path, runner=r)
    argv = r.seen["argv"]
    assert argv[argv.index("--photo") + 1] == "Me (1) [x].jpg"
    assert argv[argv.index("--audio") + 1] == "it's.wav"
    assert argv[argv.index("--smooth") + 1] == "0.5"
    assert path == str(tmp_path / "result.mp4")
    assert log == "log line"


def test_make_video_needs_both_inputs(tmp_path):
    r = _fake_runner()
    assert demo.make_video(None, "a.wav", out_dir=tmp_path, runner=r)[0] is None
    assert "photo" in demo.make_video(None, "a.wav", out_dir=tmp_path, runner=r)[1]
    assert "audio" in demo.make_video("a.jpg", None, out_dir=tmp_path, runner=r)[1]
    assert "argv" not in r.seen


def test_make_video_reports_runner_failure(tmp_path):
    path, log = demo.make_video("a.jpg", "a.wav", out_dir=tmp_path, runner=_fake_runner(code=1, write=False, text="error: no checkpoint"))
    assert path is None
    assert "no checkpoint" in log


def test_make_video_fails_if_no_file_was_written(tmp_path):
    path, _ = demo.make_video("a.jpg", "a.wav", out_dir=tmp_path, runner=_fake_runner(code=0, write=False))
    assert path is None


def test_make_video_ignores_stale_result(tmp_path):
    (tmp_path / "result.mp4").write_bytes(b"old")
    path, _ = demo.make_video("a.jpg", "a.wav", out_dir=tmp_path, runner=_fake_runner(code=1, write=False))
    assert path is None


def test_make_video_turns_argparse_exit_into_error(tmp_path):
    def runner(argv):
        raise SystemExit(2)

    path, log = demo.make_video("a.jpg", "a.wav", out_dir=tmp_path, runner=runner)
    assert path is None and "2" in log


def test_real_runner_reports_missing_photo(tmp_path):
    path, log = demo.make_video(str(tmp_path / "nope.jpg"), str(tmp_path / "nope.wav"), out_dir=tmp_path / "o",
                                runner=lambda argv: __import__("src.inference.run", fromlist=["main"]).main(argv + ["--wav2lip-dir", str(tmp_path)]))
    assert path is None
    assert log


def test_build_ui_without_gradio_gives_clear_error(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "gradio":
            raise ImportError("no gradio")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match="requirements-demo"):
        demo.build_ui()


def test_build_ui_builds_when_gradio_present():
    pytest.importorskip("gradio")
    assert demo.build_ui() is not None
