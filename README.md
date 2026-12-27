# Sound Gate

Sound Gate checks WAV files for common audio defects and returns an exit code for batch jobs and CI. It accepts uncompressed WAV files at 8 kHz and above with 16-, 24-, or 32-bit integer PCM or 32-bit IEEE float samples. Channels are averaged to mono. Most checks run at 16 kHz, while the upper hiss band uses the native audio at 32 kHz and above.

## Install

Install with Python 3.10 or newer. Git must be on your `PATH`.

```sh
python -m pip install "git+https://github.com/shyup2004-arch/sound-gate"
```

To pin a release, add its tag: `"git+https://github.com/shyup2004-arch/sound-gate@v0.3.0"`. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

To install from a local clone instead, run `python -m pip install .` from its root.

NumPy and SciPy are the runtime dependencies.

## Use

```sh
sound-gate --json clean.wav mix.wav
```

Use `sound-gate --help` to see all threshold flags and their defaults. For example, `--lufs-low -46` lowers the quietness cutoff to −46 LUFS. Omit `--json` for a one-line text summary per file. `sound-gate --version` prints the installed version.

Exit codes are `0` when all files pass, `1` when a defect is detected, and `2` for an input or argument error. All inputs are processed in order even when one fails, and the highest applicable exit code wins.

### GitHub Actions

```yaml
- uses: shyup2004-arch/sound-gate@v0.3.0
  with:
    files: assets/sfx/**/*.wav
    args: --lufs-low -46
```

`files` takes space- or newline-separated paths and glob patterns. `args` passes extra flags. The step fails when a defect is found or no file matches. The action uses the runner's Python (3.10 or newer); GitHub-hosted runners already have one.

### JSON output

`--json` emits one JSON object per input on its own line. A pass includes an empty `defects` array. An unavailable measurement is `null`. An input error emits `file`, `status` (`"error"`), and `error`. Argument errors use the usual command-line usage message on standard error.

```json
{"file":"clean.wav","status":"pass","defects":[],"sample_rate_hz":16000,"duration_sec":3.0,"peak_dbfs":-21.9,"active_pct":100.0,"clip_crest":null,"clip_at_sec":null,"floor_4k_dbfs":null,"spread_4k_db":null,"floor_8k_dbfs":null,"spread_8k_db":null,"click_sec":[],"click_max_db":null,"dropout_sec":[],"lufs":-25.63,"seam_ac":null,"seam_sec":null,"seam_dips":null,"flatness_first_2s":0.0,"flatness_median":0.0}
```

## Default defect rules

| Defect | When it is reported | Threshold flags |
| --- | --- | --- |
| `no_audio` | No 50 ms RMS frame exceeds −50 dBFS. A shorter clip uses the available samples. This verdict takes precedence over the other defects. | — |
| `clipping` | A 250 ms window, stepped by 10 ms, has a crest factor (peak divided by RMS) below 1.8. Eligible windows have RMS within 15 dB of the file peak and a high-pass-to-full-band RMS ratio above −30 dB. The high-pass cutoff is 3 kHz. | `--clip-crest`, `--clip-hf-db` |
| `hiss` | In either measured band (4–7.5 kHz or 8–15 kHz), the 10th-percentile level exceeds −65 or −80 dBFS respectively and is less than 6 dB below the median. The rule uses 100 ms frames above −100 dBFS and needs at least ten. | `--hiss-floor-db`, `--hf8-floor-db`, `--hiss-spread-db` |
| `click` | A 2 ms high-passed frame exceeds −45 dBFS and sits more than 35 dB above the higher of the two nearby median levels. Reports within 50 ms of the previous report are merged. | `--click-abs-db`, `--click-db` |
| `dropout` | A sustained signal drops more than 24 dB within 60 ms, stays down for at least 160 ms and less than 1 second, and returns to a similar level. | `--drop-db` |
| `low_loudness` | Integrated mono loudness is below −42 LUFS or no block clears the loudness gate. | `--lufs-low` |
| `high_loudness` | Integrated mono loudness is above −14 LUFS. | `--lufs-high` |
| `loop_seam` | A recording of at least 10 seconds has recurring dips in the 4–7.5 kHz band with a normalized autocorrelation score of at least 0.6. Candidate periods start at 1 second and extend to less than 8.5 seconds, within half the measured duration. | `--seam-ac` |

These are heuristics. Intentional transients, bright tones, or rhythmic gaps can trigger a check. Mono averaging can hide channel-specific defects. The loop check estimates periodic dips within the recording, so include several repetitions when checking a loop. Loudness uses 400 ms K-weighted blocks and pads clips shorter than one block with silence. Measurements use the full file in memory.

### How this differs from FFmpeg filters

FFmpeg filters such as `astats`, `silencedetect`, and `ebur128` expose individual statistics, silence intervals, and loudness. Sound Gate combines waveform, spectral, and timing checks into one configurable verdict with timestamps for selected defects, JSON Lines, and a batch exit code. Its loudness calculation uses resampled mono audio, so its results can differ from `ebur128` run on the original channels and sample rate.

## Run tests

```sh
python -m pip install ".[test]"
python -m pytest
```

The tests generate their WAV inputs on demand using Python.

## Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests, and pull request guidelines.
