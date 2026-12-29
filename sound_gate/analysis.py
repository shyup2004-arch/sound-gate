"""Signal measurements and configurable defect thresholds."""

import math
import struct
import warnings
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, correlate, resample_poly, sosfilt


ANALYSIS_RATE = 16_000
MIN_SAMPLE_RATE = 8_000
LOUDNESS_RATE = 48_000
EPSILON = 1e-12

# K-weighting biquads at 48 kHz, in second-order-section order.
K_WEIGHTING = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285,
     1.0, -1.69065929318241, 0.73248077421585],
    [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
])


@dataclass(frozen=True)
class Thresholds:
    clip_crest: float = 1.8
    clip_hf_db: float = -30.0
    hiss_floor_db: float = -65.0
    hiss_spread_db: float = 6.0
    hf8_floor_db: float = -80.0
    click_db: float = 35.0
    click_abs_db: float = -45.0
    drop_db: float = 24.0
    lufs_low: float = -42.0
    lufs_high: float = -14.0
    seam_ac: float = 0.6


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        source = wave.open(str(path), "rb")
    except wave.Error as error:
        # Older Python versions reject all extensible headers. Newer ones
        # report the float subtype GUID for extensible IEEE float files.
        if str(error) not in {
            "unknown format: 65534",
            "unknown format: 3",
            "unknown extended format: 00000003-0000-0010-8000-00aa00389b71",
        }:
            raise
        return _load_scipy_wav(path, str(error))

    with source:
        if source.getsampwidth() in (3, 4):
            return _load_scipy_wav(path)
        rate = source.getframerate()
        channels = source.getnchannels()
        frame_count = source.getnframes()
        if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError("expected a 16-bit PCM WAV file")
        if rate < MIN_SAMPLE_RATE:
            raise ValueError(f"sample rate must be at least {MIN_SAMPLE_RATE} Hz")
        if not frame_count:
            raise ValueError("WAV contains no audio frames")
        payload = source.readframes(frame_count)
    if len(payload) != frame_count * channels * 2:
        raise ValueError("WAV audio data is truncated")
    samples = np.frombuffer(payload, dtype="<i2").reshape(-1, channels)
    return samples.mean(axis=1) / 32768, rate


def _load_scipy_wav(path: Path, unsupported: str = "expected a 16-bit PCM WAV file") -> tuple[np.ndarray, int]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Chunk \(non-data\) not understood", category=wavfile.WavFileWarning,
        )
        warnings.filterwarnings(
            "error", message="Reached EOF prematurely|Incomplete chunk ID", category=wavfile.WavFileWarning,
        )
        try:
            rate, samples = wavfile.read(path)
        except (wavfile.WavFileWarning, struct.error) as error:
            raise ValueError("WAV audio data is truncated") from error
        except (ZeroDivisionError, UnboundLocalError) as error:
            # SciPy can raise these for zero channels or a missing data chunk.
            raise ValueError("incomplete or invalid WAV file") from error

    if rate < MIN_SAMPLE_RATE:
        raise ValueError(f"sample rate must be at least {MIN_SAMPLE_RATE} Hz")
    if not len(samples):
        raise ValueError("WAV contains no audio frames")
    if samples.dtype.kind == "i" and samples.dtype.itemsize in (2, 4):
        # SciPy left-aligns packed 24-bit PCM in int32, so it shares the 32-bit scale.
        scale = 2 ** (8 * samples.dtype.itemsize - 1)
    elif samples.dtype.kind == "f" and samples.dtype.itemsize == 4:
        if not np.isfinite(samples).all():
            raise ValueError("WAV contains non-finite samples")
        scale = 1
    else:
        raise ValueError(unsupported)
    mono = samples.reshape(len(samples), -1).mean(axis=1, dtype=np.float64)
    mono /= scale
    return mono, rate


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    if rate == target:
        return samples
    divisor = math.gcd(rate, target)
    return resample_poly(samples, target // divisor, rate // divisor)


def amplitude_db(amplitude):
    return 20 * np.log10(amplitude + EPSILON)


def frame_levels(samples: np.ndarray, rate: int, duration: float) -> np.ndarray:
    size = int(duration * rate)
    count = len(samples) // size
    frames = samples[:count * size].reshape(count, size)
    return amplitude_db(np.sqrt(np.mean(frames ** 2, axis=1)))


def bandpass(samples: np.ndarray, rate: int, low: int, high: int) -> np.ndarray:
    limits = [low, min(high, rate * 0.47)]
    return sosfilt(butter(4, limits, "bandpass", fs=rate, output="sos"), samples)


def highpass(samples: np.ndarray, rate: int) -> np.ndarray:
    return sosfilt(butter(4, 3000, "highpass", fs=rate, output="sos"), samples)


def spectral_flatness(samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples))
    return float(np.exp(np.mean(np.log(spectrum + 1e-9))) / (np.mean(spectrum) + 1e-9))


def integrated_loudness(samples: np.ndarray) -> float | None:
    signal = resample(samples, ANALYSIS_RATE, LOUDNESS_RATE)
    size = 4 * (LOUDNESS_RATE // 10)
    if len(signal) < size:
        signal = np.pad(signal, (0, size - len(signal)))
    weighted = sosfilt(K_WEIGHTING, signal)
    energy_sum = np.r_[0.0, np.cumsum(weighted ** 2)]
    starts = np.arange(0, len(weighted) - size + 1, LOUDNESS_RATE // 10)
    energies = np.maximum(0.0, energy_sum[starts + size] - energy_sum[starts]) / size
    above_absolute = energies[energies >= 10 ** ((-70 + 0.691) / 10)]
    if not above_absolute.size:
        return None
    above_relative = above_absolute[above_absolute >= above_absolute.mean() / 10]
    return float(-0.691 + 10 * np.log10(above_relative.mean()))


def clipping(samples: np.ndarray, rate: int, min_hf_db: float):
    peak = np.abs(samples).max()
    size = int(rate * 0.25)
    if peak < 1e-4 or len(samples) < size:
        return None, None

    starts = np.arange(0, len(samples) - size + 1, int(rate * 0.01))
    high = highpass(samples, rate)
    energy = np.r_[0.0, np.cumsum(samples ** 2)]
    high_energy = np.r_[0.0, np.cumsum(high ** 2)]
    rms = np.sqrt(np.maximum(energy[starts + size] - energy[starts], 0) / size)
    high_rms = np.sqrt(np.maximum(high_energy[starts + size] - high_energy[starts], 0) / size)
    eligible = (rms >= peak * 10 ** (-15 / 20)) & (amplitude_db(high_rms / (rms + EPSILON)) > min_hf_db)
    if not eligible.any():
        return None, None

    peaks = maximum_filter1d(np.abs(samples), size, origin=-(size // 2))[starts]
    crests = np.where(eligible, peaks / (rms + EPSILON), np.inf)
    index = int(np.argmin(crests))
    return float(crests[index]), float(starts[index] / rate)


def clicks(samples: np.ndarray, thresholds: Thresholds):
    duration = 0.002
    levels = frame_levels(highpass(samples, ANALYSIS_RATE), ANALYSIS_RATE, duration)
    times = []
    max_jump = None
    if len(levels) < 20:
        return times, max_jump

    medians = np.median(np.lib.stride_tricks.sliding_window_view(levels, 6), axis=1)
    for index in np.flatnonzero(levels[8:-8] > thresholds.click_abs_db) + 8:
        jump = float(levels[index] - max(medians[index - 8], medians[index + 3]))
        max_jump = jump if max_jump is None else max(max_jump, jump)
        time = float(index * duration)
        if jump > thresholds.click_db and (not times or time - times[-1] > 0.05):
            times.append(time)
    return times, max_jump


def dropouts(samples: np.ndarray, min_drop_db: float):
    duration = 0.02
    levels = frame_levels(samples, ANALYSIS_RATE, duration)
    intervals = []
    start = 25
    while start + 15 < len(levels):
        baseline = levels[start - 3]
        cutoff = baseline - min_drop_db
        if baseline > -45 and levels[start] < cutoff and levels[start - 15:start - 2].min() > baseline - 25:
            end = start
            while end < len(levels) - 1 and end - start < 50 and levels[end] < cutoff:
                end += 1
            if (8 <= end - start < 50 and end + 15 < len(levels)
                    and abs(levels[end + 2] - baseline) < 10
                    and levels[end + 2:end + 15].min() > baseline - 25):
                intervals.append([start * duration, end * duration])
                start = end
        start += 1
    return intervals


def seam(levels: np.ndarray):
    radius = 20
    if len(levels) < 200:
        return None, None, None

    medians = np.median(np.lib.stride_tricks.sliding_window_view(levels, 2 * radius + 1), axis=1)
    baseline = np.pad(medians, radius, mode="edge")
    dip_depth = baseline - levels
    dips = np.maximum(0, dip_depth - 6) * (baseline > -70)
    dip_count = int((dip_depth > 10).sum())
    if not dips.any():
        return 0.0, None, dip_count

    centered = dips - dips.mean()
    count = len(centered)
    correlation = correlate(centered, centered, mode="full", method="fft")[count - 1:]
    correlation = correlation / (correlation[0] + EPSILON)
    correlation *= count / (count - np.arange(count))
    low, high = 20, min(170, count // 2)
    peak = correlation[low:high].max()
    if peak <= 0:
        return 0.0, None, dip_count

    # Find the first strong peak to prefer the fundamental period over its multiples.
    index = low + int(np.flatnonzero(correlation[low:high] >= 0.8 * peak)[0])
    while index + 1 < high and correlation[index + 1] > correlation[index]:
        index += 1
    return float(correlation[index]), index * 0.05, dip_count


def noise_floor(samples: np.ndarray, rate: int):
    levels = frame_levels(samples, rate, 0.1)
    levels = levels[levels > -100]
    if len(levels) < 10:
        return None, None
    floor, median = np.percentile(levels, [10, 50])
    return float(floor), float(median - floor)


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def measure(path: Path, thresholds: Thresholds) -> dict:
    native, rate = load_wav(path)
    samples = resample(native, rate, ANALYSIS_RATE)
    levels = frame_levels(samples, ANALYSIS_RATE, 0.05)
    if not levels.size:
        levels = np.array([amplitude_db(np.sqrt(np.mean(samples ** 2)))])
    active_pct = float((levels > -50).mean() * 100)
    peak_db = float(amplitude_db(np.abs(native).max()))
    crest, clip_at = clipping(native, rate, thresholds.clip_hf_db)
    mid_high = bandpass(samples, ANALYSIS_RATE, 4000, 7500)
    floor_4k, spread_4k = noise_floor(mid_high, ANALYSIS_RATE)
    floor_8k, spread_8k = (None, None)
    if rate >= 32_000:
        floor_8k, spread_8k = noise_floor(bandpass(native, rate, 8000, 15000), rate)
    click_times, max_jump = clicks(samples, thresholds)
    dropout_times = dropouts(samples, thresholds.drop_db)
    loudness = integrated_loudness(samples)
    seam_ac, seam_sec, seam_dips = seam(frame_levels(mid_high, ANALYSIS_RATE, 0.05))
    size = 2 * ANALYSIS_RATE
    chunks = (samples[start:start + size] for start in range(0, len(samples) - size + 1, size))
    flatness = [spectral_flatness(chunk) for chunk in chunks if np.abs(chunk).max() > 1e-4]

    defects = []
    if active_pct == 0:
        defects.append("no_audio")
    else:
        if crest is not None and crest < thresholds.clip_crest:
            defects.append("clipping")
        if any(floor is not None and floor > limit and spread < thresholds.hiss_spread_db
               for floor, spread, limit in ((floor_4k, spread_4k, thresholds.hiss_floor_db),
                                            (floor_8k, spread_8k, thresholds.hf8_floor_db))):
            defects.append("hiss")
        if click_times:
            defects.append("click")
        if dropout_times:
            defects.append("dropout")
        if loudness is None or loudness < thresholds.lufs_low:
            defects.append("low_loudness")
        elif loudness > thresholds.lufs_high:
            defects.append("high_loudness")
        if seam_ac is not None and seam_ac >= thresholds.seam_ac:
            defects.append("loop_seam")

    return {
        "file": str(path),
        "status": "fail" if defects else "pass",
        "defects": defects,
        "sample_rate_hz": rate,
        "duration_sec": round(len(native) / rate, 3),
        "peak_dbfs": round(peak_db, 1),
        "active_pct": round(active_pct, 1),
        "clip_crest": _rounded(crest, 3),
        "clip_at_sec": _rounded(clip_at, 3),
        "floor_4k_dbfs": _rounded(floor_4k, 1),
        "spread_4k_db": _rounded(spread_4k, 1),
        "floor_8k_dbfs": _rounded(floor_8k, 1),
        "spread_8k_db": _rounded(spread_8k, 1),
        "click_sec": [round(time, 3) for time in click_times],
        "click_max_db": _rounded(max_jump, 1),
        "dropout_sec": [[round(start, 2), round(end, 2)] for start, end in dropout_times],
        "lufs": _rounded(loudness, 2),
        "seam_ac": _rounded(seam_ac, 3),
        "seam_sec": _rounded(seam_sec, 2),
        "seam_dips": seam_dips,
        "flatness_first_2s": round(spectral_flatness(samples[:size]), 3),
        "flatness_median": round(float(np.median(flatness)), 3) if flatness else None,
    }
