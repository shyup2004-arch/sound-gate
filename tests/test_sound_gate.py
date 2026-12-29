import json
import struct
import subprocess
import sys
import wave
from importlib.metadata import version
from urllib.parse import unquote

import numpy as np
import pytest
from scipy.io import wavfile

from sound_gate.analysis import Thresholds, load_wav, measure


RATE = 16_000


def tone(amplitude=0.08, frequency=440, duration=3, rate=RATE):
    times = np.arange(round(duration * rate)) / rate
    return amplitude * np.sin(2 * np.pi * frequency * times)


def write_wav(path, samples, rate=RATE):
    pcm = (np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm.tobytes())
    return path


def write_pcm24(path, samples):
    pcm = (samples * 2**23).astype("<i4")
    packed = pcm.view(np.uint8).reshape(-1, 4)[:, :3]
    with wave.open(str(path), "wb") as output:
        output.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        output.setsampwidth(3)
        output.setframerate(RATE)
        output.writeframes(packed.tobytes())
    return path


def write_extensible_wav(path, samples, subformat=1):
    channels = samples.shape[1]
    block_size = samples.dtype.itemsize * channels
    bits = samples.dtype.itemsize * 8
    guid = struct.pack("<I", subformat) + bytes.fromhex("00001000800000aa00389b71")
    fmt = struct.pack(
        "<HHIIHHHHI", 0xFFFE, channels, RATE, RATE * block_size, block_size, bits, 22, bits, 3,
    ) + guid
    payload = samples.tobytes()
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(payload)) + payload
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthetic-wav")
    clean = tone()
    clipped = clean.copy()
    clipped[RATE:RATE + 8000] = 0.12 * np.clip(tone(amplitude=2.5, frequency=880, duration=0.5), -1, 1)
    clicked = clean.copy()
    clicked[RATE] += 0.55
    dropped = clean.copy()
    dropped[round(1.2 * RATE):round(1.5 * RATE)] = 0

    duration = 14
    times = np.arange(duration * RATE) / RATE
    periodic_dips = (times % 1.2 < 0.2) & (times >= 1.2)
    high_band = tone(0.002, 5437, duration)
    loop = tone(duration=duration) + high_band * np.where(periodic_dips, 0.1, 1.0)

    noise = np.random.default_rng(4242).normal(0, 0.002, len(clean))
    signals = {
        "clean": clean,
        "clipping": clipped,
        "click": clicked,
        "dropout": dropped,
        "low_loudness": tone(amplitude=0.008),
        "loop_seam": loop,
        "hiss": clean + noise,
        "high_loudness": tone(amplitude=0.45),
        "no_audio": np.zeros_like(clean),
    }
    return {name: write_wav(folder / f"{name}.wav", samples) for name, samples in signals.items()}


@pytest.mark.parametrize("name", [
    "clean", "clipping", "click", "dropout", "low_loudness", "loop_seam",
    "hiss", "high_loudness", "no_audio",
])
def test_detects_synthetic_defects(clips, name):
    result = measure(clips[name], Thresholds())
    assert result["status"] == ("pass" if name == "clean" else "fail")
    assert result["defects"] == ([] if name == "clean" else [name])


def test_reports_defect_locations(clips):
    click = measure(clips["click"], Thresholds())
    assert click["click_sec"] == pytest.approx([1.0], abs=0.002)
    dropout = measure(clips["dropout"], Thresholds())
    assert len(dropout["dropout_sec"]) == 1
    assert dropout["dropout_sec"][0] == pytest.approx([1.2, 1.5], abs=0.02)
    loop = measure(clips["loop_seam"], Thresholds())
    assert loop["seam_sec"] == pytest.approx(1.2, abs=0.05)


def test_native_high_band_and_stereo_downmix(tmp_path):
    rate = 44_100
    clean = tone(rate=rate)
    high = tone(0.0007, 10000, rate=rate)
    path = write_wav(tmp_path / "stereo.wav", np.column_stack((clean + high, clean + high)), rate)
    result = measure(path, Thresholds())
    assert result["sample_rate_hz"] == rate
    assert result["floor_8k_dbfs"] > -80
    assert result["defects"] == ["hiss"]


def test_loudness_of_a_steady_1_khz_tone(tmp_path):
    path = write_wav(tmp_path / "reference.wav", tone(0.1, 1000))
    result = measure(path, Thresholds())
    assert result["lufs"] == pytest.approx(-23.0, abs=0.15)


def test_short_clip_can_be_measured(tmp_path):
    path = write_wav(tmp_path / "short.wav", tone(duration=0.035))
    result = measure(path, Thresholds())
    assert result["duration_sec"] == 0.035
    assert result["status"] == "pass"
    assert result["clip_crest"] is None
    assert result["seam_ac"] is None


def run_cli(*args, encoding=None):
    return subprocess.run(
        [sys.executable, "-m", "sound_gate", *map(str, args)],
        capture_output=True, text=True, encoding=encoding, check=False,
    )


def test_wav_formats_match_16_bit_loudness(tmp_path):
    samples = tone(amplitude=0.3, duration=1)
    pcm16 = write_wav(tmp_path / "i16.wav", samples)
    pcm24 = write_pcm24(tmp_path / "i24.wav", samples)
    pcm32 = tmp_path / "i32.wav"
    float32 = tmp_path / "f32.wav"
    wavfile.write(pcm32, RATE, (samples * 2**31).astype("<i4"))
    wavfile.write(float32, RATE, samples.astype("<f4"))

    paths = [pcm16, pcm24, pcm32, float32]
    result = run_cli("--json", *paths)
    assert result.returncode == 0, result.stdout
    assert not result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [row["file"] for row in rows] == list(map(str, paths))
    for row in rows:
        assert row["status"] == "pass"
        assert row["lufs"] == pytest.approx(rows[0]["lufs"], abs=0.1)


def test_packed_pcm24_sign_and_stereo_downmix(tmp_path):
    stereo = np.array([[-1, -0.5], [0, -2**-23], [1 - 2**-23, 0.5]])
    path = write_pcm24(tmp_path / "stereo24.wav", stereo)
    samples, rate = load_wav(path)
    assert rate == RATE
    np.testing.assert_array_equal(samples, stereo.mean(axis=1))


def test_extensible_float32_preserves_levels(tmp_path):
    stereo = np.array([[-1.25, -1], [0, 0.5], [1, 1.25]], dtype="<f4")
    path = write_extensible_wav(tmp_path / "float.wav", stereo, subformat=3)
    samples, rate = load_wav(path)
    assert rate == RATE
    np.testing.assert_array_equal(samples, stereo.mean(axis=1))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_float_samples_are_input_errors(tmp_path, value):
    path = tmp_path / "nonfinite.wav"
    wavfile.write(path, RATE, np.array([0, value], dtype="<f4"))
    with pytest.raises(ValueError, match="non-finite"):
        load_wav(path)


def test_bad_wav_headers_do_not_stop_a_batch(tmp_path, clips):
    path = tmp_path / "float.wav"
    wavfile.write(path, RATE, tone().astype("<f4"))
    data = path.read_bytes()
    no_channels = tmp_path / "no_channels.wav"
    no_channels.write_bytes(data[:22] + b"\0\0" + data[24:])
    no_audio_chunk = tmp_path / "no_data.wav"
    end = data.index(b"data")
    no_audio_chunk.write_bytes(data[:4] + struct.pack("<I", end - 8) + data[8:end])
    compressed = tmp_path / "alaw.wav"
    compressed.write_bytes(data[:20] + struct.pack("<H", 6) + data[22:])

    result = run_cli("--json", no_channels, no_audio_chunk, compressed, clips["clean"])
    assert result.returncode == 2, result.stderr
    assert not result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [row["status"] for row in rows] == ["error", "error", "error", "pass"]
    assert rows[2]["error"] == "unknown format: 6"


def test_extensible_pcm_matches_regular_pcm(tmp_path):
    stereo = np.column_stack((tone(0.08), tone(0.16)))
    normal = write_wav(tmp_path / "pcm.wav", stereo)
    extensible = write_extensible_wav(tmp_path / "extensible.wav", (stereo * 32768).astype("<i2"))

    result = run_cli("--json", extensible)
    assert result.returncode == 0, result.stdout
    assert not result.stderr
    assert json.loads(result.stdout) == {**measure(normal, Thresholds()), "file": str(extensible)}


@pytest.mark.parametrize("kind", ["float64", "truncated"])
def test_extensible_unsupported_or_truncated_input_is_an_error(tmp_path, kind):
    path = tmp_path / "invalid-extensible.wav"
    stereo = np.column_stack((tone(0.08), tone(0.16)))
    if kind == "float64":
        write_extensible_wav(path, stereo.astype("<f8"), subformat=3)
    else:
        write_extensible_wav(path, (stereo * 32768).astype("<i2"))
        path.write_bytes(path.read_bytes()[:-4])

    result = run_cli("--json", path)
    assert result.returncode == 2, result.stdout
    assert not result.stderr
    assert json.loads(result.stdout)["status"] == "error"


@pytest.mark.parametrize(("name", "exit_code", "status"), [
    ("clean", 0, "pass"), ("clipping", 1, "fail"),
])
def test_json_and_exit_code(clips, name, exit_code, status):
    result = run_cli("--json", clips[name])
    assert result.returncode == exit_code
    assert not result.stderr
    row = json.loads(result.stdout)
    assert row["file"] == str(clips[name])
    assert row["status"] == status
    assert row["defects"] == ([] if name == "clean" else [name])
    assert row["sample_rate_hz"] == RATE
    assert row["floor_8k_dbfs"] is None


@pytest.mark.parametrize("kind", ["missing", "invalid", "empty", "truncated", "wrong_depth", "low_rate"])
def test_invalid_input_is_exit_code_two(tmp_path, kind):
    path = tmp_path / "bad.wav"
    if kind == "invalid":
        path.write_bytes(b"not audio")
    elif kind == "empty":
        write_wav(path, np.array([]))
    elif kind == "truncated":
        write_wav(path, tone())
        path.write_bytes(path.read_bytes()[:-1])
    elif kind == "wrong_depth":
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 1, RATE, 0, "NONE", "not compressed"))
            output.writeframes(bytes([128] * RATE))
    elif kind == "low_rate":
        write_wav(path, tone(rate=4000), 4000)

    result = run_cli("--json", path)
    assert result.returncode == 2
    assert not result.stderr
    row = json.loads(result.stdout)
    assert row["file"] == str(path)
    assert row["status"] == "error"
    assert row["error"]


def test_batch_continues_after_error_and_reports_highest_exit_code(clips, tmp_path):
    result = run_cli("--json", clips["click"], tmp_path / "missing.wav", clips["clean"])
    assert result.returncode == 2
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [row["status"] for row in rows] == ["fail", "error", "pass"]


@pytest.mark.parametrize("flags", [(), ("--json",)])
def test_github_annotations_only_add_errors_to_stderr(clips, tmp_path, flags):
    silent = write_wav(tmp_path / "take 50%, quiet.wav", np.zeros(RATE))
    files = [clips["clean"], clips["click"], silent]
    regular = run_cli(*flags, *files)
    annotated = run_cli("--github-annotations", *flags, *files)

    assert regular.returncode == annotated.returncode == 1
    assert annotated.stdout == regular.stdout
    assert not regular.stderr
    errors = annotated.stderr.splitlines()
    assert len(errors) == 2
    assert errors[0].endswith("/click.wav::click")
    assert errors[1].endswith("/take 50%25%2C quiet.wav::no_audio")
    for line, path in zip(errors, files[1:], strict=True):
        assert line.startswith("::error file=")
        filename = line.removeprefix("::error file=").split("::", 1)[0]
        assert ":" not in filename
        assert unquote(filename) == path.as_posix()


def test_github_annotations_report_read_errors(clips, tmp_path):
    missing = tmp_path / "missing.wav"
    result = run_cli("--github-annotations", "--json", missing, clips["clean"])
    assert result.returncode == 2
    error, clean = map(json.loads, result.stdout.splitlines())
    assert error["status"] == "error"
    assert clean["status"] == "pass"
    assert result.stderr.strip().endswith(f"/missing.wav::{error['error']}")


def test_threshold_can_be_overridden(clips):
    result = run_cli("--json", "--lufs-low", "-50", clips["low_loudness"])
    assert result.returncode == 0
    assert json.loads(result.stdout)["defects"] == []


def test_help_works_when_stdout_uses_cp949(monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "cp949")
    result = run_cli("--help", encoding="cp949")
    assert result.returncode == 0
    assert "default: -42.0" in " ".join(result.stdout.split())


def test_text_output_escapes_filename_outside_stdout_encoding(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "cp949")
    path = write_wav(tmp_path / "sample-\U0001f3b5.wav", tone())
    result = run_cli(path, encoding="cp949")
    assert result.returncode == 0
    assert result.stdout.startswith("PASS | ")
    assert "sample-\\U0001f3b5.wav" in result.stdout


@pytest.mark.parametrize("args", [(), ("--lufs-low", "nan"), ("--lufs-low", "0", "a.wav")])
def test_invalid_arguments_are_exit_code_two(args):
    result = run_cli(*args)
    assert result.returncode == 2
    assert "usage:" in result.stderr


def test_version_flag():
    result = run_cli("--version")
    assert result.returncode == 0
    assert result.stdout.strip() == f"sound-gate {version('sound-gate')}"
