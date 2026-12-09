"""The `echoface` command.

    echoface run --photo face.jpg --audio talk.m4a --out result.mp4
    echoface doctor
    echoface demo --port 7860

`run` is the default, so `echoface --photo face.jpg ...` works too. Each
subcommand hands the rest of the arguments to the same `main` that
`python -m src.<module>` uses, so the flags are identical.
"""
import importlib
import sys

# subcommand -> module that has a main(argv) returning an exit code
COMMANDS = {
    "run": "src.inference.run",
    "doctor": "src.doctor",
    "demo": "src.app.demo",
}

USAGE = """usage: echoface [run|doctor|demo] [options]

  run      make a talking video from a photo and an audio file (default)
  doctor   check that ffmpeg, packages, Wav2Lip and the checkpoint are ready
  demo     start the local demo page

Add -h after a command to see its options, for example: echoface run -h
"""


def resolve(name):
    """Return the main function for a subcommand name."""
    if name not in COMMANDS:
        raise KeyError(name)
    return importlib.import_module(COMMANDS[name]).main


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0
    if not argv or argv[0].startswith("-"):
        command, rest = "run", argv
    else:
        command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"error: unknown command '{command}'\n", file=sys.stderr)
        print(USAGE, end="", file=sys.stderr)
        return 2
    return resolve(command)(rest)


if __name__ == "__main__":
    sys.exit(main())
