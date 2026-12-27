# Changelog

## Unreleased

- Accept 24-bit and 32-bit integer PCM and 32-bit float WAV files, including extensible headers (#1).
- The GitHub Action annotates each failing WAV with its defect names or read error. The CLI's text and JSON output and exit codes are unchanged.

## 0.3.0 - 2026-12-08

- Add a GitHub Action: `uses: shyup2004-arch/sound-gate@v0.3.0`.

## 0.2.0 - 2026-12-08

- Add a `--version` flag (#3, thanks @s1reyash).
- Run the test suite in CI on Ubuntu and Windows with Python 3.10 and 3.13.
- Add a contributing guide and document installing from the Git URL.

## 0.1.0 - 2026-12-06

- First release.
