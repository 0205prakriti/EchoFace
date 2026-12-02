"""Environment check for EchoFace.

    python -m src.doctor

Prints one line per check: PASS, WARN or FAIL, what was found, and a fix hint
when something is missing. Every check takes the thing it looks at as an
argument (``which``, ``find_spec``, a path) so tests can replace it.
"""
import argparse
import importlib.util
import pathlib
import shutil
import sys
from dataclasses import dataclass

from src import config

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
DEFAULT_CHECKPOINT = "checkpoints/wav2lip_gan.pth"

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


def check_wav2lip_dir(wav2lip_dir):
    d = pathlib.Path(wav2lip_dir)
    if not d.is_dir():
        return Check("Wav2Lip folder", FAIL, f"{d} does not exist",
                     "run python -m src.inference.run once (it clones Wav2Lip), "
                     "or pass --wav2lip-dir")
    if not (d / "inference.py").is_file():
        return Check("Wav2Lip folder", FAIL, f"{d} has no inference.py",
                     f"delete {d} and let the runner clone it again")
    return Check("Wav2Lip folder", PASS, str(d))


def check_checkpoint(wav2lip_dir, checkpoint=DEFAULT_CHECKPOINT):
    ckpt = pathlib.Path(checkpoint)
    if not ckpt.is_absolute():
        ckpt = pathlib.Path(wav2lip_dir) / ckpt
    if not ckpt.is_file():
        return Check("checkpoint", FAIL, f"{ckpt} not found",
                     "download wav2lip_gan.pth (steps in notebooks/02_wav2lip_own_photo.ipynb)")
    size = ckpt.stat().st_size
    if size == 0:
        return Check("checkpoint", FAIL, f"{ckpt} is empty",
                     "the download failed; delete the file and download it again")
    return Check("checkpoint", PASS, f"{ckpt} ({size / 1e6:.0f} MB)")


def run_checks(wav2lip_dir="Wav2Lip", checkpoint=DEFAULT_CHECKPOINT, which=shutil.which,
               find_spec=importlib.util.find_spec):
    """All checks in the order they are printed."""
    return [check_ffmpeg(which), *check_packages(find_spec),
            check_wav2lip_dir(wav2lip_dir), check_checkpoint(wav2lip_dir, checkpoint)]


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m src.doctor",
        description="Check that this machine is ready to run EchoFace.",
    )
    p.add_argument("--wav2lip-dir", default=None, help="Where Wav2Lip lives (default: ./Wav2Lip)")
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint path, relative to the Wav2Lip folder or absolute")
    p.add_argument("--config", default=None,
                   help="Settings file (default: echoface.toml in the current folder, if present)")
    return p


def main(argv=None, **check_kwargs):
    args = build_parser().parse_args(argv)
    try:
        settings = config.resolve(
            {"wav2lip_dir": args.wav2lip_dir, "checkpoint": args.checkpoint},
            config.load_config(args.config),
        )
    except config.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    checks = run_checks(settings["wav2lip_dir"], settings["checkpoint"], **check_kwargs)
    for c in checks:
        print(c.line())
    failed = [c for c in checks if not c.ok]
    if failed:
        print(f"\n{len(failed)} of {len(checks)} checks failed.")
        return 1
    print(f"\nAll {len(checks)} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
