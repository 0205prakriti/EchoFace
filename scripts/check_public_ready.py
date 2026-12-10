"""Check that the repository is safe to make public.

Looks at the working tree and the whole git history for likely secrets, large files,
stray scratch files and private paths. Exit code 0 means nothing was found, 1 means
problems were found and 2 means the check could not run.

It matches known patterns only, so a clean result is not proof that nothing is private.

Usage:
  python scripts/check_public_ready.py
  python scripts/check_public_ready.py --max-mb 2
"""
import argparse
import fnmatch
import os
import pathlib
import re
import subprocess
import sys
from collections import namedtuple

MAX_MB = 5.0

Finding = namedtuple("Finding", "kind where detail")

SECRET_PATTERNS = [
    ("GitHub token", r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})"),
    ("AWS access key", r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
    ("Google API key", r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_\-]{35}"),
    ("Slack token", r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9\-]{10,}"),
    ("Hugging Face token", r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{30,}"),
    ("API secret key", r"(?<![A-Za-z0-9\-])sk-[A-Za-z0-9_\-]{32,}"),
    ("private key", r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"),
]
# name = "value", also inside JSON and notebooks where the quotes are escaped
ASSIGNMENT = re.compile(
    r"""(?i)(?:password|passwd|secret|token|api[_-]?key)\\?["']?\s*[:=]\s*\\?["']([^"'\s\\]{8,})\\?["']""")
PLACEHOLDER = re.compile(r"(?i)^[<{$]|your|example|change[_-]?me|dummy|placeholder|x{6,}|\*{4,}")

HOME_PATH = re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\{1,2}Users\\{1,2})([A-Za-z0-9._\-]+)")
GENERIC_USERS = {"user", "you", "username", "name", "runner", "shared", "public"}

SCRATCH_NAMES = [
    "*.tmp", "*.temp", "*.bak", "*.orig", "*.rej", "*.swp", "*.swo", "*~", "*.log", "*.pyc",
    "scratch*", "tmp_*", "untitled*", ".ds_store", "thumbs.db",
]
SCRATCH_DIRS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", "scratch", "tmp"}
SECRET_NAMES = [".env", ".env.*", "*.pem", "*.key", "id_rsa", "id_ed25519", "credentials.json"]
WEIGHT_NAMES = ["*.pth", "*.pt", "*.ckpt", "*.pkl", "*.onnx", "*.safetensors"]


def redact(value):
    """Enough of a secret to find it again, without printing it."""
    return value[:4] + "..."


def check_text(where, text):
    """Findings for likely secrets and private home paths in ``text``, one per line and kind."""
    findings = []
    for number, line in enumerate(text.splitlines(), 1):
        at = f"{where}:{number}"
        for label, pattern in SECRET_PATTERNS:
            match = re.search(pattern, line)
            if match:
                findings.append(Finding("secret", at, f"{label} {redact(match.group())}"))
                break
        else:
            for match in ASSIGNMENT.finditer(line):
                if not PLACEHOLDER.search(match.group(1)):
                    findings.append(Finding("secret", at, f"hard-coded value {redact(match.group(1))}"))
                    break
        for match in HOME_PATH.finditer(line):
            if match.group(1).lower() not in GENERIC_USERS:
                findings.append(Finding("private path", at, match.group()))
                break
    return findings


def _matches(name, patterns):
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def check_name(path):
    """Findings that follow from the file name alone."""
    *folders, name = path.lower().split("/")
    if name == ".env.example":
        return []
    if _matches(name, SECRET_NAMES):
        return [Finding("secret", path, "file that usually holds secrets")]
    if _matches(name, WEIGHT_NAMES):
        return [Finding("large file", path, "model weights do not belong in the repository")]
    if _matches(name, SCRATCH_NAMES) or SCRATCH_DIRS.intersection(folders):
        return [Finding("scratch file", path, "looks like a temporary or editor file")]
    return []


def check_content(where, data, max_bytes):
    """Size and text findings for the bytes of one file. Binary files are only size-checked."""
    findings = []
    if len(data) > max_bytes:
        findings.append(Finding("large file", where, f"{len(data) / 1e6:.1f} MB"))
    if b"\0" not in data[:8192]:
        findings += check_text(where, data.decode("utf-8", "replace"))
    return findings


class CheckError(RuntimeError):
    """The repository could not be checked."""


def git(root, *args, stdin=None):
    """Output of a git command run in ``root``, as bytes."""
    try:
        result = subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True)
    except OSError as e:
        raise CheckError(f"could not run git ({e.strerror})") from e
    if result.returncode != 0:
        raise CheckError(result.stderr.decode("utf-8", "replace").strip() or f"git {args[0]} failed")
    return result.stdout


def _names(output):
    return [n.decode("utf-8", "replace") for n in output.split(b"\0") if n]


def scan_tree(root, max_bytes):
    """Check tracked files, and untracked ones that .gitignore would not keep out."""
    findings = []
    listed = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for path in sorted(set(_names(listed))):
        file = pathlib.Path(root) / path
        try:
            if file.is_symlink():
                data = os.readlink(file).encode()     # never follow a link out of the repository
            elif file.is_file():
                data = file.read_bytes()
            else:
                continue                              # deleted but still in the index
        except OSError as e:
            raise CheckError(f"{path}: cannot read ({e.strerror})") from e
        findings += check_name(path) + check_content(path, data, max_bytes)
    return findings


def history_blobs(root):
    """Yield (short id, path, bytes) for every file version reachable from any ref."""
    paths = {}
    for line in git(root, "rev-list", "--all", "--objects").splitlines():
        oid, _, path = line.partition(b" ")
        if path:
            paths[oid] = path.decode("utf-8", "replace")
    if not paths:
        return
    output = git(root, "cat-file", "--batch", stdin=b"".join(oid + b"\n" for oid in paths))
    position = 0
    while position < len(output):
        end = output.index(b"\n", position)
        oid, kind, size = output[position:end].split()
        start = end + 1
        if kind == b"blob":                           # folders are listed too
            yield oid.decode()[:8], paths[oid], output[start:start + int(size)]
        position = start + int(size) + 1


def scan_history(root, max_bytes):
    """Check every file name, file version and commit message on all branches and tags."""
    findings = []
    if git(root, "rev-parse", "--is-shallow-repository").strip() == b"true":
        findings.append(Finding("history", "repository",
                                "shallow clone, older commits were not checked; run git fetch --unshallow"))
    names = git(root, "log", "--all", "-m", "--no-renames", "--name-only", "--format=", "-z")
    for path in sorted({n.strip("\n") for n in _names(names)} - {""}):
        findings += check_name(path)
    for oid, path, data in history_blobs(root):
        findings += check_content(f"{path} @ {oid}", data, max_bytes)
    log = git(root, "log", "--all", "--format=%h%x00%B%x00").split(b"\0")
    for oid, message in zip(log[::2], log[1::2]):
        findings += check_text(f"commit {oid.decode().strip()} message", message.decode("utf-8", "replace"))
    return findings


def _without_location(finding):
    """The same problem in the tree and in history compares equal."""
    where = re.sub(r"( @ [0-9a-f]{8})?(:\d+)?$", "", finding.where)
    return finding.kind, where, finding.detail


def check_repository(root, max_mb=MAX_MB):
    """Return (tree findings, history-only findings) for the repository at ``root``."""
    top = git(root, "rev-parse", "--show-toplevel").decode("utf-8", "replace").rstrip("\n")
    max_bytes = int(max_mb * 1e6)
    tree = scan_tree(top, max_bytes)
    seen = {_without_location(f) for f in tree}
    history = [f for f in scan_history(top, max_bytes) if _without_location(f) not in seen]
    return tree, history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".", help="repository to check (default: current folder)")
    parser.add_argument("--max-mb", type=float, default=MAX_MB,
                        help="largest file allowed, in MB (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        tree, history = check_repository(args.root, args.max_mb)
    except CheckError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for title, findings in (("Working tree", tree), ("History only", history)):
        if findings:
            print(f"{title}:")
            for f in findings:
                print(f"  [{f.kind}] {f.where}: {f.detail}")
    total = len(tree) + len(history)
    if total:
        print(f"NOT READY: {total} problem(s) found")
        return 1
    print("OK: no problems found by these checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
