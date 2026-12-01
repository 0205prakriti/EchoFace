"""Environment check for EchoFace.

    python -m src.doctor

Prints one line per check: PASS, WARN or FAIL, what was found, and a fix hint
when something is missing. Every check takes the thing it looks at as an
argument (``which``, ``find_spec``, a path) so tests can replace it.
"""
import importlib.util
import shutil
from dataclasses import dataclass

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"

# (import name, pip name, needed for what). Required ones fail, optional ones warn.
REQUIRED_PACKAGES = [
    ("numpy", "numpy", "everything"),
    ("cv2", "opencv-python", "reading and writing video"),
    ("scipy", "scipy", "audio checks"),
    ("librosa", "librosa", "audio features"),
    ("torch", "torch", "running the model"),
    ("torchvision", "torchvision", "running the model"),
]
OPTIONAL_PACKAGES = [
    ("gradio", "gradio", "the local demo app"),
]


@dataclass
class Check:
    name: str
    status: str
    detail: str
    hint: str = ""

    @property
    def ok(self):
        return self.status != FAIL

    def line(self):
        text = f"{self.status:4}  {self.name}: {self.detail}"
        if self.status != PASS and self.hint:
            text += f"\n      fix: {self.hint}"
        return text


def check_ffmpeg(which=shutil.which):
    path = which("ffmpeg")
    if path:
        return Check("ffmpeg", PASS, path)
    return Check("ffmpeg", FAIL, "not found on PATH",
                 "install it (Ubuntu: sudo apt install ffmpeg, macOS: brew install ffmpeg)")


def check_package(import_name, pip_name, purpose, required=True, find_spec=importlib.util.find_spec):
    try:
        found = find_spec(import_name) is not None
    except (ImportError, ValueError):
        found = False
    if found:
        return Check(f"package {pip_name}", PASS, "installed")
    status = FAIL if required else WARN
    return Check(f"package {pip_name}", status, f"not installed (needed for {purpose})",
                 f"pip install {pip_name}")


def check_packages(find_spec=importlib.util.find_spec):
    checks = [check_package(i, p, why, True, find_spec) for i, p, why in REQUIRED_PACKAGES]
    checks += [check_package(i, p, why, False, find_spec) for i, p, why in OPTIONAL_PACKAGES]
    return checks
