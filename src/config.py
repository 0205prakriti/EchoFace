"""Optional settings file for EchoFace.

Put an ``echoface.toml`` in the folder you run the commands from:

    smooth = 0.6
    checkpoint = "checkpoints/wav2lip_gan.pth"
    wav2lip_dir = "Wav2Lip"

Every key is optional. Command-line flags always win over the file, and the file
wins over the built-in defaults. A file that cannot be read, has an unknown key
or has a value of the wrong kind stops the command with a clear message instead
of being half applied.
"""
import pathlib

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

CONFIG_NAME = "echoface.toml"

DEFAULTS = {
    "smooth": 0.7,
    "checkpoint": "checkpoints/wav2lip_gan.pth",
    "wav2lip_dir": "Wav2Lip",
}


class ConfigError(ValueError):
    """The settings file is missing, unreadable or has a bad value."""


def _check_smooth(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError("'smooth' must be a number")
    if not 0.0 < value <= 1.0:
        raise ConfigError("'smooth' must be above 0 and at most 1.0")
    return float(value)


def _check_text(key):
    def check(value):
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"'{key}' must be a non-empty text value")
        return value
    return check


_VALIDATORS = {
    "smooth": _check_smooth,
    "checkpoint": _check_text("checkpoint"),
    "wav2lip_dir": _check_text("wav2lip_dir"),
}


def load_config(path=None, search_dir="."):
    """Read the settings file and return the keys it sets (a possibly empty dict).

    With ``path`` the file must exist. Without it, ``echoface.toml`` in
    ``search_dir`` is used if present, and no file is not an error.
    """
    if path is None:
        path = pathlib.Path(search_dir) / CONFIG_NAME
        if not path.is_file():
            return {}
    else:
        path = pathlib.Path(path)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from e
    except OSError as e:
        raise ConfigError(f"Could not read {path}: {e}") from e

    unknown = sorted(set(data) - set(_VALIDATORS))
    if unknown:
        raise ConfigError(
            f"{path}: unknown key(s) {', '.join(unknown)}. "
            f"Allowed keys: {', '.join(sorted(_VALIDATORS))}"
        )
    try:
        return {k: _VALIDATORS[k](v) for k, v in data.items()}
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None


def resolve(cli_values, config):
    """Merge settings. A CLI value of None means the flag was not given."""
    merged = dict(DEFAULTS)
    merged.update(config)
    merged.update({k: v for k, v in cli_values.items() if v is not None})
    return merged
