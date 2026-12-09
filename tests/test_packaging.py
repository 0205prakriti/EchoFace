"""Packaging: pyproject.toml is valid and the `echoface` entry point resolves."""
import importlib
import pathlib
import sys

import pytest

from src import cli

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def project():
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]


def _resolve(target):
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


def test_console_command_is_declared_and_resolves(project):
    target = project["scripts"]["echoface"]
    assert callable(_resolve(target))
    assert _resolve(target) is cli.main


def test_extras_exist(project):
    extras = project["optional-dependencies"]
    assert any(d.startswith("gradio") for d in extras["demo"])
    assert any(d.startswith("pytest") for d in extras["dev"])


def test_dependencies_match_requirements_file(project):
    def names(lines):
        out = set()
        for line in lines:
            line = line.split(";")[0].strip()
            if line and not line.startswith("#"):
                out.add(line.split(">")[0].split("=")[0].strip().lower())
        return out

    reqs = names((ROOT / "requirements.txt").read_text().splitlines()) - {"gradio"}
    assert names(project["dependencies"]) == reqs


def test_demo_requirements_file_matches_extra(project):
    assert (ROOT / "requirements-demo.txt").read_text().strip() == project["optional-dependencies"]["demo"][0]


def test_every_subcommand_module_has_main():
    for name in cli.COMMANDS:
        # the demo imports gradio lazily inside main, so this import is safe
        assert callable(cli.resolve(name))


def test_default_command_is_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "resolve", lambda name: lambda argv: seen.update(name=name, argv=argv) or 0)
    assert cli.main(["--photo", "a.jpg", "--dry-run"]) == 0
    assert seen == {"name": "run", "argv": ["--photo", "a.jpg", "--dry-run"]}
    assert cli.main([]) == 0
    assert seen["name"] == "run"


def test_subcommand_gets_the_rest_of_the_arguments(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "resolve", lambda name: lambda argv: seen.update(name=name, argv=argv) or 7)
    assert cli.main(["doctor", "--config", "x.toml"]) == 7
    assert seen == {"name": "doctor", "argv": ["--config", "x.toml"]}


def test_unknown_command_exits_2(capsys):
    assert cli.main(["bogus"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_help_exits_0(capsys):
    assert cli.main(["--help"]) == 0
    assert "echoface" in capsys.readouterr().out


def test_dry_run_through_the_command(tmp_path, capsys):
    photo = tmp_path / "my face.jpg"
    audio = tmp_path / "talk.wav"
    photo.write_bytes(b"x")
    audio.write_bytes(b"x")
    code = cli.main(["run", "--photo", str(photo), "--audio", str(audio),
                     "--out", str(tmp_path / "o.mp4"), "--dry-run"])
    assert code == 0
    assert "inference.py" in capsys.readouterr().out
