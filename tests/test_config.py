import pytest

from src import config, doctor
from src.inference import run


def _write(tmp_path, text, name="echoface.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_no_file_gives_empty_config(tmp_path):
    assert config.load_config(search_dir=tmp_path) == {}


def test_file_in_search_dir_is_found(tmp_path):
    _write(tmp_path, "smooth = 0.5\n")
    assert config.load_config(search_dir=tmp_path) == {"smooth": 0.5}


def test_explicit_missing_file_is_an_error(tmp_path):
    with pytest.raises(config.ConfigError, match="not found"):
        config.load_config(tmp_path / "nope.toml")


def test_integer_smooth_is_accepted_as_float(tmp_path):
    p = _write(tmp_path, "smooth = 1\n")
    assert config.load_config(p) == {"smooth": 1.0}


@pytest.mark.parametrize("text, message", [
    ("smooth = [", "not valid TOML"),
    ("smooth = 'high'", "must be a number"),
    ("smooth = true", "must be a number"),
    ("smooth = 0", "above 0"),
    ("smooth = 1.5", "above 0"),
    ("checkpoint = 3", "non-empty text"),
    ("wav2lip_dir = ''", "non-empty text"),
    ("smoothing = 0.5", "unknown key"),
])
def test_bad_files_raise_clear_errors(tmp_path, text, message):
    p = _write(tmp_path, text)
    with pytest.raises(config.ConfigError, match=message):
        config.load_config(p)


def test_error_names_the_file(tmp_path):
    p = _write(tmp_path, "smooth = 9")
    with pytest.raises(config.ConfigError, match="echoface.toml"):
        config.load_config(p)


def test_precedence_cli_over_file_over_default():
    file_values = {"smooth": 0.5, "checkpoint": "a.pth"}
    cli = {"smooth": 0.9, "checkpoint": None, "wav2lip_dir": None}
    merged = config.resolve(cli, file_values)
    assert merged["smooth"] == 0.9                         # flag wins
    assert merged["checkpoint"] == "a.pth"                 # file beats default
    assert merged["wav2lip_dir"] == config.DEFAULTS["wav2lip_dir"]  # default


def test_example_file_is_valid_and_matches_defaults():
    from pathlib import Path
    example = Path(__file__).resolve().parent.parent / "echoface.example.toml"
    assert config.load_config(example) == config.DEFAULTS


def _dry(argv, capsys):
    code = run.main(["--photo", "p.jpg", "--audio", "a.wav", "--out", "o.mp4", "--dry-run", *argv])
    return code, capsys.readouterr()


def test_runner_uses_file_values(tmp_path, capsys):
    p = _write(tmp_path, 'smooth = 0.55\ncheckpoint = "mine.pth"\nwav2lip_dir = "W2L"\n')
    code, out = _dry(["--config", str(p)], capsys)
    assert code == 0
    assert "--smooth_alpha 0.55" in out.out
    assert "mine.pth" in out.out
    assert "W2L" in out.out


def test_runner_flag_overrides_file(tmp_path, capsys):
    p = _write(tmp_path, "smooth = 0.55\n")
    code, out = _dry(["--config", str(p), "--smooth", "0.9"], capsys)
    assert code == 0
    assert "--smooth_alpha 0.9" in out.out and "0.55" not in out.out


def test_runner_default_without_file(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out = _dry([], capsys)
    assert code == 0 and "--smooth_alpha 0.7" in out.out


def test_runner_picks_up_echoface_toml_in_cwd(tmp_path, capsys, monkeypatch):
    _write(tmp_path, "smooth = 0.6\n")
    monkeypatch.chdir(tmp_path)
    code, out = _dry([], capsys)
    assert code == 0 and "--smooth_alpha 0.6" in out.out


def test_runner_bad_file_exits_2_and_runs_nothing(tmp_path, capsys):
    p = _write(tmp_path, "smooth = 'x'")
    code, out = _dry(["--config", str(p)], capsys)
    assert code == 2
    assert "must be a number" in out.err
    assert out.out == ""


def test_doctor_uses_file_values(tmp_path, capsys):
    p = _write(tmp_path, f'wav2lip_dir = "{tmp_path / "missing_w2l"}"\n')
    code = doctor.main(["--config", str(p)], which=lambda n: "/x/ffmpeg", find_spec=lambda n: object())
    out = capsys.readouterr().out
    assert code == 1
    assert "missing_w2l" in out


def test_doctor_bad_file_exits_2(tmp_path, capsys):
    p = _write(tmp_path, "nonsense = 1")
    assert doctor.main(["--config", str(p)]) == 2
    assert "unknown key" in capsys.readouterr().err
