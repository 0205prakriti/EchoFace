"""Public-readiness check, on throwaway git repositories.

The fake secrets and paths are assembled from pieces so that this file passes the check.
"""
import importlib.util
import pathlib
import subprocess
import sys

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "check_public_ready.py"
spec = importlib.util.spec_from_file_location("check_public_ready", SCRIPT)
ready = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ready)

TOKEN = "ghp_" + "a1B2" * 9
HOME = "/home/" + "alice"


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def _commit(repo, files, message="add files"):
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
    _git(repo, "add", "-A", "-f")
    _git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _commit(path, {"README.md": "hello\n", ".gitignore": "ignored/\n"})
    return path


@pytest.mark.parametrize("line", [
    "key " + TOKEN,
    "AKIA" + "ABCDEFGH12345678",
    "-----BEGIN RSA " + "PRIVATE KEY-----",
    "password" + ' = "hunter2hunter2"',
    '{"source": ["api_key' + ' = \\"q8Zr5tLm2Nx7\\""]}',
])
def test_secrets_are_found_and_not_printed_in_full(line):
    findings = ready.check_text("a.py", "first\n" + line)
    assert [(f.kind, f.where) for f in findings] == [("secret", "a.py:2")]
    assert findings[0].detail.endswith("...") and line not in findings[0].detail


@pytest.mark.parametrize("line", [
    "token" + ' = "your-token-here"',
    "password" + ' = os.environ["PASSWORD"]',
    "max_tokens = 4096",
    "/home/" + "runner/work and /content/Wav2Lip/checkpoints",
])
def test_ordinary_lines_pass(line):
    assert ready.check_text("a.py", line) == []


@pytest.mark.parametrize("path", [HOME + "/photos/me.jpg", "/Users/" + "alice/clip.wav",
                                  "C:\\\\Users\\\\" + "alice\\\\clip.wav"])
def test_home_folders_are_private_paths(path):
    assert [f.kind for f in ready.check_text("n.ipynb", path)] == ["private path"]


@pytest.mark.parametrize("path, kind", [
    (".env", "secret"), ("certs/server.pem", "secret"), ("checkpoints/wav2lip_gan.pth", "large file"),
    ("notes/draft.md~", "scratch file"), ("Untitled3.ipynb", "scratch file"),
    ("src/__pycache__/a.cpython-312.pyc", "scratch file"), ("scratch/try.py", "scratch file"),
])
def test_file_names_that_should_not_be_published(path, kind):
    assert [f.kind for f in ready.check_name(path)] == [kind]


@pytest.mark.parametrize("path", [".env.example", "tests/test_run.py", "samples/result.mp4"])
def test_ordinary_file_names_pass(path):
    assert ready.check_name(path) == []


def test_binary_files_are_size_checked_but_not_read_as_text():
    data = b"\0" + TOKEN.encode()
    assert ready.check_content("a.bin", data, 1000) == []
    assert [f.kind for f in ready.check_content("a.bin", data, 10)] == ["large file"]


def test_clean_repository_has_no_findings(repo):
    assert ready.check_repository(repo) == ([], [])


def test_tree_includes_untracked_files_but_not_ignored_ones(repo):
    (repo / "debug.log").write_text("x")
    (repo / "ignored").mkdir()
    (repo / "ignored" / "secret.txt").write_text(TOKEN)
    tree, history = ready.check_repository(repo)
    assert [(f.kind, f.where) for f in tree] == [("scratch file", "debug.log")]
    assert history == []


def test_removed_files_are_still_found_in_history(repo):
    _commit(repo, {"config.py": f"KEY = '{TOKEN}'\n", "old.bak": "x", "big.bin": b"\0" * 2_000_000})
    for name in ("config.py", "old.bak", "big.bin"):
        (repo / name).unlink()
    _commit(repo, {}, "remove them")
    tree, history = ready.check_repository(repo, max_mb=1)
    assert tree == []
    assert sorted((f.kind, f.where.split(" @")[0]) for f in history) == [
        ("large file", "big.bin"), ("scratch file", "old.bak"), ("secret", "config.py")]


def test_other_branches_and_commit_messages_are_checked(repo):
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, {"run.sh": f"cd {HOME}/work\n"}, f"copied from {HOME}/old")
    _git(repo, "checkout", "-q", "main")
    tree, history = ready.check_repository(repo)
    assert tree == []
    assert len(history) == 2 and all(f.kind == "private path" for f in history)
    assert any(f.where.startswith("commit ") for f in history)


def test_a_problem_still_in_the_tree_is_reported_once(repo):
    _commit(repo, {"a.py": f"# {TOKEN}\n"})
    tree, history = ready.check_repository(repo / ".")
    assert len(tree) == 1 and history == []


def test_shallow_clone_is_not_reported_as_ready(repo, tmp_path):
    _commit(repo, {"b.txt": "more\n"})
    clone = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), str(clone))
    tree, history = ready.check_repository(clone)
    assert tree == [] and [f.kind for f in history] == ["history"]


def test_exit_codes(repo, tmp_path):
    def run(root):
        return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)], capture_output=True, text=True)

    clean = run(repo)
    assert clean.returncode == 0 and clean.stdout.startswith("OK")
    (repo / "a.txt").write_text(TOKEN)
    found = run(repo)
    assert found.returncode == 1 and "NOT READY: 1" in found.stdout and TOKEN not in found.stdout
    plain = tmp_path / "not a repo"
    plain.mkdir()
    failed = run(plain)
    assert failed.returncode == 2 and "error:" in failed.stderr
