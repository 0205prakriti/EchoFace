"""The README commands and the changelog must match the code."""
import importlib
import pathlib
import re
import shlex

import pytest

from src import cli

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def _commands():
    """Command lines from the README's bash blocks, without comments."""
    out = []
    for block in re.findall(r"```bash\n(.*?)```", README, flags=re.S):
        for line in block.splitlines():
            words = shlex.split(line, comments=True)
            if words:
                out.append(words)
    return out


def _target(words):
    """(source file, arguments) for a command that runs our own code, else None."""
    if words[:2] == ["python", "-m"] and words[2].startswith("src."):
        return ROOT / (words[2].replace(".", "/") + ".py"), words[3:]
    if words[0] == "python" and words[1].startswith("scripts/"):
        return ROOT / words[1], words[2:]
    if words[0] == "echoface":
        name, args = "run", words[1:]
        if args and not args[0].startswith("-"):
            name, args = args[0], args[1:]
        module = cli.resolve(name).__module__
        return pathlib.Path(importlib.import_module(module).__file__), args
    return None


OWN = [w for w in _commands() if _target(w)]


def test_readme_has_commands_to_check():
    assert len(OWN) >= 10


@pytest.mark.parametrize("words", OWN, ids=" ".join)
def test_readme_command_matches_the_code(words):
    source, args = _target(words)
    assert source.is_file(), f"{source} does not exist"
    code = source.read_text()
    for arg in args:
        if arg.startswith("--"):
            assert f'"{arg}"' in code, f"{source.name} has no {arg} flag"


def test_changelog_covers_the_packaged_version():
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert f"## {version}" in (ROOT / "CHANGELOG.md").read_text()
