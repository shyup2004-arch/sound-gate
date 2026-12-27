"""Command-line entry point for Sound Gate."""

import argparse
from importlib.metadata import version
import json
import math
import sys
import wave
from pathlib import Path

from .analysis import Thresholds, measure


def finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def _escape_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _annotate(path: Path, message: str) -> None:
    # Workflow command properties also reserve colons and commas.
    filename = _escape_data(path.as_posix()).replace(":", "%3A").replace(",", "%2C")
    print(f"::error file={filename}::{_escape_data(message)}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sound-gate",
        description="Check 16-, 24-, and 32-bit integer PCM or 32-bit float WAV files for common audio defects.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('sound-gate')}")
    parser.add_argument("files", metavar="WAV", type=Path, nargs="+", help="input files")
    parser.add_argument("--json", action="store_true", help="emit one JSON object per input")
    parser.add_argument("--github-annotations", action="store_true", help=argparse.SUPPRESS)
    defaults = Thresholds()
    threshold_help = {
        "clip_crest": "clipping crest-factor cutoff",
        "clip_hf_db": "minimum high-frequency share for clipping (dB)",
        "hiss_floor_db": "4-7.5 kHz hiss floor cutoff (dBFS)",
        "hiss_spread_db": "maximum median-to-floor gap for hiss (dB)",
        "hf8_floor_db": "8-15 kHz hiss floor cutoff (dBFS)",
        "click_db": "minimum click level above its neighborhood (dB)",
        "click_abs_db": "minimum absolute click level (dBFS)",
        "drop_db": "minimum level drop for a dropout (dB)",
        "lufs_low": "lower integrated loudness limit (LUFS)",
        "lufs_high": "upper integrated loudness limit (LUFS)",
        "seam_ac": "minimum loop-seam autocorrelation",
    }
    for name, description in threshold_help.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=finite_number,
            default=getattr(defaults, name), help=description,
        )
    args = parser.parse_args(argv)
    thresholds = Thresholds(**{name: getattr(args, name) for name in threshold_help})
    if thresholds.lufs_low > thresholds.lufs_high:
        parser.error("--lufs-low must be at most --lufs-high")

    exit_code = 0
    for path in args.files:
        try:
            result = measure(path, thresholds)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            message = error.strerror if isinstance(error, OSError) else str(error)
            message = message or "incomplete or invalid WAV file"
            if args.json:
                print(json.dumps({"file": str(path), "status": "error", "error": message}))
            else:
                print(f"ERROR | {path} | {message}", file=sys.stderr)
            if args.github_annotations:
                _annotate(path, message)
            exit_code = 2
            continue

        if args.json:
            print(json.dumps(result, allow_nan=False))
        else:
            summary = ", ".join(result["defects"]) or "no defects"
            loudness = f'{result["lufs"]} LUFS' if result["lufs"] is not None else "LUFS unavailable"
            line = f'{result["status"].upper()} | {path} | {summary} | {loudness}'
            encoding = sys.stdout.encoding or "utf-8"
            print(line.encode(encoding, "backslashreplace").decode(encoding))
        if result["defects"]:
            if args.github_annotations:
                _annotate(path, ", ".join(result["defects"]))
            exit_code = max(exit_code, 1)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
