"""Checks for things that should not be in a public repository: secrets, private paths,
large files and scratch files.
"""
import fnmatch
import re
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
