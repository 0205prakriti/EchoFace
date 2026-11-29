"""Local demo app for EchoFace.

    python -m src.app.demo

Upload a photo and an audio file, pick the smoothing, get a video back. The app
is a thin layer: it calls the one-command runner (src/inference/run.py), so the
result is the same as running that command yourself.
"""
import contextlib
import io
import pathlib
import tempfile

from src.inference import run

SMOOTH_CHOICES = {
    "Off (1.0)": 1.0,
    "Default (0.7)": 0.7,
    "Very steady (0.5)": 0.5,
}
DEFAULT_CHOICE = "Default (0.7)"


def resolve_smooth(choice):
    """Turn a menu label or a number into a blend weight in (0, 1]."""
    if choice in SMOOTH_CHOICES:
        return SMOOTH_CHOICES[choice]
    try:
        value = float(choice)
    except (TypeError, ValueError):
        raise ValueError(f"Unknown smoothing setting: {choice!r}")
    if not 0.0 < value <= 1.0:
        raise ValueError("Smoothing must be above 0 and at most 1.0")
    return value


def make_video(photo, audio, smooth=DEFAULT_CHOICE, out_dir=None, runner=run.main):
    """Run the one-command runner and return ``(video_path, log_text)``.

    ``video_path`` is None when something went wrong; ``log_text`` then says what.
    The runner never goes through a shell, so any file name is fine.
    """
    if not photo:
        return None, "Please upload a photo first."
    if not audio:
        return None, "Please upload an audio file first."
    try:
        alpha = resolve_smooth(smooth)
    except ValueError as e:
        return None, str(e)

    out_dir = pathlib.Path(out_dir) if out_dir else pathlib.Path(tempfile.mkdtemp(prefix="echoface_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "result.mp4"
    if out.exists():
        out.unlink()

    argv = ["--photo", str(photo), "--audio", str(audio), "--out", str(out), "--smooth", str(alpha)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            code = runner(argv)
        except SystemExit as e:  # argparse exits instead of returning
            code = e.code if isinstance(e.code, int) else 2
    log = buf.getvalue().strip()
    if code != 0 or not out.is_file():
        return None, log or f"The runner stopped with exit code {code}."
    return str(out), log or "Done."
