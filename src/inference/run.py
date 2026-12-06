"""One-command runner for EchoFace.

    python -m src.inference.run --photo face.jpg --audio talk.m4a --out result.mp4

What it does, in order:
  1. Gets Wav2Lip at a pinned commit (clones it if the folder is missing).
  2. Applies the EchoFace patches (see patch_wav2lip.py).
  3. Copies the photo and audio to plain file names, converts the audio to
     16 kHz mono and keeps only the first 30 seconds. With --auto-crop the
     photo copy is also cropped to a square around the face and resized.
     With --normalize the silence at both ends of the audio copy is trimmed
     first, the 30 s limit applies to what is left, and the loudness is evened.
  4. Runs Wav2Lip's inference.py. No shell is used anywhere, so file names with
     spaces, brackets or quotes are safe.
  5. With --feather N, softens the mouth seam of the finished video: the box
     border is mixed back towards the photo over N pixels.
  6. With --filter one-euro, smooths the lower face of the finished video.

Use --dry-run to print every command without running or changing anything.
"""
import argparse
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile

from src import config
from src.inference import patch_wav2lip

WAV2LIP_URL = "https://github.com/Rudrabha/Wav2Lip.git"
WAV2LIP_COMMIT = "bac9a81e63ecc153202353372e5724b83d9e6322"
MAX_SECONDS = 30
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
DEFAULT_CHECKPOINT = "checkpoints/wav2lip_gan.pth"


def clone_commands(wav2lip_dir):
    """Commands that fetch Wav2Lip at the pinned commit."""
    d = str(wav2lip_dir)
    return [
        ["git", "clone", "-q", WAV2LIP_URL, d],
        ["git", "-C", d, "checkout", "-q", WAV2LIP_COMMIT],
    ]


def ffmpeg_command(audio_in, audio_out, max_seconds=MAX_SECONDS):
    """Convert any audio file to 16 kHz mono wav, first ``max_seconds`` only.

    ``max_seconds=None`` converts the whole file.

    Paths are made absolute so a name that starts with '-' is not read as an option.
    """
    limit = [] if max_seconds is None else ["-t", str(max_seconds)]
    return [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(pathlib.Path(audio_in).resolve()),
        *limit,
        "-ac", "1", "-ar", "16000",
        str(audio_out),
    ]


def inference_command(wav2lip_dir, face, audio, out, smooth, checkpoint=DEFAULT_CHECKPOINT):
    """The Wav2Lip command. Runs with cwd=wav2lip_dir, so ``out`` must be absolute."""
    return [
        sys.executable, "inference.py",
        "--checkpoint_path", str(checkpoint),
        "--face", str(face),
        "--audio", str(audio),
        "--outfile", str(pathlib.Path(out).resolve()),
        "--pads", "0", "10", "0", "0",
        "--face_det_batch_size", "4",
        "--smooth_alpha", str(smooth),
    ]


def plain_names(workdir, photo):
    """Plain target names inside ``workdir``. Keeps the photo's extension only."""
    suffix = pathlib.Path(photo).suffix.lower()
    if suffix not in PHOTO_SUFFIXES:
        raise ValueError(
            f"Unsupported photo type '{suffix}'. Use .jpg or .png "
            "(iPhone HEIC photos need converting first)."
        )
    workdir = pathlib.Path(workdir)
    return workdir / f"face{suffix}", workdir / "audio.wav"


def crop_photo(path):
    """Crop the working copy of the photo around the face, in place."""
    # Imported here so the runner only loads OpenCV when cropping is asked for.
    from src.preprocess import photo_prepare

    faces = photo_prepare.prepare_file(path)
    if faces > 1:
        print(f"warning: {faces} faces found; cropped around the largest one.", file=sys.stderr)


def normalize_audio(path, max_seconds=MAX_SECONDS):
    """Trim silence, cap the length and even the loudness of the audio copy, in place."""
    from src.preprocess import audio_prepare

    before, after = audio_prepare.prepare_file(path, max_seconds)
    print(f"audio: {before:.1f} s -> {after:.1f} s after silence trim, length limit "
          "and loudness normalisation")


def prepare_inputs(photo, audio, workdir, max_seconds=MAX_SECONDS, run=subprocess.run,
                   cropper=None, normalizer=None):
    """Copy the photo and convert the audio into ``workdir`` under plain names.

    ``cropper(path)``, if given, edits the photo copy in place.
    ``normalizer(path, max_seconds)``, if given, edits the converted audio in
    place; the whole file is then converted so it can trim before limiting.
    """
    photo, audio = pathlib.Path(photo), pathlib.Path(audio)
    for p, label in ((photo, "photo"), (audio, "audio")):
        if not p.is_file():
            raise FileNotFoundError(f"The {label} file was not found: {p}")
    face_out, audio_out = plain_names(workdir, photo)
    pathlib.Path(workdir).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(photo, face_out)
    if cropper is not None:
        cropper(face_out)
    limit = None if normalizer is not None else max_seconds
    r = run(ffmpeg_command(audio, audio_out, limit), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("Could not read the audio file:\n" + (r.stderr or ""))
    if normalizer is not None:
        normalizer(audio_out, max_seconds)
    return face_out, audio_out


def filter_video(path, region=None):
    """One-euro filter the lower face of the finished video, in place."""
    # Imported here so the runner only loads OpenCV when filtering is asked for.
    from src.inference import smooth_video

    try:
        frames = smooth_video.smooth_file(path, region=region)
    except (RuntimeError, ValueError, OSError) as e:
        raise RuntimeError(f"Filtering failed, so {path} is left unfiltered: {e}") from e
    print(f"filter: one-euro applied to {frames} frames")


def feather_video(path, photo, region, feather):
    """Soften the mouth seam of the finished video, in place."""
    # Imported here so the runner only loads OpenCV when feathering is asked for.
    from src.inference import feather_video as fv

    try:
        frames = fv.feather_file(path, photo, region=region, feather=feather)
    except (RuntimeError, ValueError, OSError) as e:
        raise RuntimeError(f"Feathering failed, so {path} is left as Wav2Lip wrote it: {e}") from e
    print(f"feather: {feather} px applied to {frames} frames")


def _bad_region(region):
    y1, y2, x1, x2 = region
    return y1 < 0 or x1 < 0 or y2 <= y1 or x2 <= x1


def _show(cmd):
    return shlex.join(cmd)


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m src.inference.run",
        description="Make a lip-synced video from one photo and one audio file.",
    )
    p.add_argument("--photo", required=True, help="Face photo (.jpg or .png)")
    p.add_argument("--audio", required=True, help="Speech audio (any format ffmpeg reads)")
    p.add_argument("--out", required=True, help="Output .mp4 path")
    p.add_argument("--smooth", type=float, default=None,
                   help="Mouth smoothing: 1.0 = off, 0.7 = default, 0.5 = very steady")
    p.add_argument("--auto-crop", action="store_true",
                   help="Crop the photo to a square around the face and resize it first")
    p.add_argument("--normalize", action="store_true",
                   help="Trim silence from both ends of the audio and even out its loudness")
    p.add_argument("--filter", choices=["one-euro"], default=None,
                   help="Extra smoothing of the lower face in the finished video. It adds to "
                        "--smooth; use --smooth 1.0 to apply the filter alone")
    p.add_argument("--filter-region", nargs=4, type=int, metavar=("Y1", "Y2", "X1", "X2"),
                   help="Pixels to filter (default: lower face of a face that fills the frame)")
    p.add_argument("--feather", type=int, default=None, metavar="N",
                   help="Soften the mouth seam of the finished video over N pixels (try 8). "
                        "Uses the photo as the background, so it suits a still photo")
    p.add_argument("--feather-region", nargs=4, type=int, metavar=("Y1", "Y2", "X1", "X2"),
                   help="Box whose border is feathered (default: lower face of a face that "
                        "fills the frame)")
    p.add_argument("--wav2lip-dir", default=None, help="Where Wav2Lip lives (default: ./Wav2Lip)")
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint path, relative to the Wav2Lip folder or absolute")
    p.add_argument("--config", default=None,
                   help="Settings file (default: echoface.toml in the current folder, if present). "
                        "Command-line flags override it.")
    p.add_argument("--dry-run", action="store_true", help="Print the commands and change nothing")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        settings = config.resolve(
            {"smooth": args.smooth, "wav2lip_dir": args.wav2lip_dir, "checkpoint": args.checkpoint},
            config.load_config(args.config),
        )
    except config.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args.smooth = settings["smooth"]
    args.wav2lip_dir = settings["wav2lip_dir"]
    args.checkpoint = settings["checkpoint"]
    if not 0.0 < args.smooth <= 1.0:
        print("error: --smooth must be above 0 and at most 1.0", file=sys.stderr)
        return 2
    if args.filter_region is not None:
        # Checked now so a typo does not surface only after the slow Wav2Lip run.
        if args.filter is None:
            print("error: --filter-region needs --filter", file=sys.stderr)
            return 2
        if _bad_region(args.filter_region):
            print("error: --filter-region needs 0 <= Y1 < Y2 and 0 <= X1 < X2", file=sys.stderr)
            return 2

    if args.feather is not None and args.feather < 0:
        print("error: --feather must not be negative", file=sys.stderr)
        return 2
    if args.feather_region is not None:
        if args.feather is None:
            print("error: --feather-region needs --feather", file=sys.stderr)
            return 2
        if _bad_region(args.feather_region):
            print("error: --feather-region needs 0 <= Y1 < Y2 and 0 <= X1 < X2", file=sys.stderr)
            return 2

    w2l = pathlib.Path(args.wav2lip_dir)
    try:
        if args.dry_run:
            workdir = pathlib.Path(tempfile.gettempdir()) / "echoface_inputs"
            face, audio = plain_names(workdir, args.photo)
            if not w2l.is_dir():
                for c in clone_commands(w2l):
                    print(_show(c))
            print(f"# apply patches: python -m src.inference.patch_wav2lip {shlex.quote(str(w2l))}")
            print(f"# copy {shlex.quote(args.photo)} -> {shlex.quote(str(face))}")
            if args.auto_crop:
                print(f"# crop {shlex.quote(str(face))} to a square around the face and resize")
            print(_show(ffmpeg_command(args.audio, audio,
                                       None if args.normalize else MAX_SECONDS)))
            if args.normalize:
                print(f"# trim silence in {shlex.quote(str(audio))}, keep the first "
                      f"{MAX_SECONDS} s and normalise the loudness")
            print(_show(inference_command(w2l, face, audio, args.out, args.smooth, args.checkpoint)))
            if args.feather:
                print(f"# feather the mouth seam of {shlex.quote(args.out)} over "
                      f"{args.feather} px, using {shlex.quote(str(face))} as background")
            if args.filter:
                print(f"# {args.filter} filter on the lower face of {shlex.quote(args.out)}")
            return 0

        if not w2l.is_dir():
            for c in clone_commands(w2l):
                subprocess.run(c, check=True)
        for name, status in patch_wav2lip.apply_all(w2l):
            print(f"{status:8} {name}")

        ckpt = pathlib.Path(args.checkpoint)
        if not ckpt.is_absolute():
            ckpt = w2l / ckpt
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt}. Download wav2lip_gan.pth first "
                "(see notebooks/02_wav2lip_own_photo.ipynb)."
            )

        with tempfile.TemporaryDirectory(prefix="echoface_") as tmp:
            extra = {"normalizer": normalize_audio} if args.normalize else {}
            face, audio = prepare_inputs(args.photo, args.audio, tmp,
                                         cropper=crop_photo if args.auto_crop else None,
                                         **extra)
            out = pathlib.Path(args.out).resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = inference_command(w2l, face, audio, out, args.smooth, ckpt.resolve())
            r = subprocess.run(cmd, cwd=w2l, capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                print(r.stderr[-3000:], file=sys.stderr)
                raise RuntimeError("Wav2Lip failed. The error is printed above.")
            if args.feather:
                feather_video(out, face, args.feather_region, args.feather)
        if args.filter:
            filter_video(out, args.filter_region)
        print(f"Done: {out}")
        return 0
    except (RuntimeError, ValueError, FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
