# Contributing to media-hare

## Native development on macOS

From the repository root, install the tools with [Homebrew](https://brew.sh/) and create a Python 3.12 environment. Reuse an existing Python 3.12 `.venv` if you have one.

```sh
brew bundle install --file=Brewfile
export UV_CACHE_DIR="$PWD/.uv-cache"
uv venv --python "$(brew --prefix python@3.12)/bin/python3.12" .venv
uv pip install --python .venv/bin/python -r requirements.txt -r dev_requirements.txt
```

### Install the Subtitle Edit CLI

The `subtitle-edit` cask installs the desktop application. Install the separate
`seconv` command-line converter for native subtitle conversion and OCR.
Use the release matching `SUBTITLE_EDIT_VERSION` in [Dockerfile](Dockerfile)
for parity with the container. Open the release's **Assets** and download
`SeConv-macOS-ARM64.zip` for Apple Silicon or `SeConv-macOS-x64.zip` for
Intel. The project currently uses [Subtitle Edit v5.3.0](https://github.com/SubtitleEdit/subtitleedit/releases/tag/v5.3.0).

From the repository root, run the following with the downloaded ZIP path.
Change the archive name for Intel. The repository wrapper looks for
`/usr/local/bin/seconv` and reads `/usr/local/bin/Settings.json` on macOS.
Keep a copy of any existing settings you want to retain before replacing them.

```sh
archive="$HOME/Downloads/SeConv-macOS-ARM64.zip"
seconv_tmp="$(mktemp -d)"
unzip "$archive" -d "$seconv_tmp" &&
  test -f "$seconv_tmp/seconv" &&
  sudo mkdir -p /usr/local/bin &&
  sudo install -m 0755 "$seconv_tmp/seconv" /usr/local/bin/seconv &&
  sudo install -m 0644 "$seconv_tmp/libHarfBuzzSharp.dylib" \
    "$seconv_tmp/libSkiaSharp.dylib" "$seconv_tmp/libse.xml" /usr/local/bin/ &&
  sudo install -m 0644 SubtitleEdit-Settings.json /usr/local/bin/Settings.json &&
  ./subtitle-edit --version
```

The last command should print the installed version. If macOS blocks the
downloaded executable, verify its source and use the per-app approval in
**System Settings → Privacy & Security**.

### LanguageTool and tests

Grammar-aware subtitle processing can use the LanguageTool 6.6 container.
Start a Docker engine before running Compose. The Brewfile provides the
Docker client and Compose tooling.

```sh
docker compose -p mh -f dev-native/docker-compose-langtools.yml up -d
export LANGUAGE_TOOL_HOST=localhost LANGUAGE_TOOL_PORT=8100
```

## Python quality checks

Run these commands from the repository root. On macOS, set
`KMP_DUPLICATE_LIB_OK=TRUE` if your environment loads duplicate OpenMP libraries.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv run --no-project ruff check .
uv run --no-project ruff format --check .
(cd dvrprocess && uv run --no-project python -m pytest test_subtitleedit.py)
(cd dvrprocess && uv run --no-project python -m pytest .)
.github/scripts/run-python-coverage.sh
uv run --no-project python .github/scripts/check-python-coverage-floor.py coverage.json \
  --changed-from "$(git merge-base HEAD origin/main)"
```

The full suite runs serially. pytest-xdist is available in
`dev_requirements.txt` for targeted runs, but a full parallel run was
measured slower and flakier than serial on a 10-CPU machine, so it is not
the default. The pre-change serial baseline (2026-12-22) was 43:20, with
979 passed, 1 failed (the pre-existing
`test_comtune_units.py::ComtuneBranchTest::test_cli_all_options`), 7
skipped, and 7 xfailed; the current code ran serially in 40:28 with
identical counts. With `-n auto` the full suite took 1:39:24 with an
extra failure, and with `-n auto --dist loadgroup` 2:04:45 with 5 failed
entries in total: the pre-existing failure above, one failure in
`test_comtune.py::test_cli_waits_for_workers_before_returning_on_time_limit`,
and 3 SUBFAILED entries in
`test_comtune.py::test_config_default_membership_in_tied_best_solutions`,
and only 1 skipped (instead of 7 serially). The loadgroup failures and
the skip-count shift were not root-caused, so loadgroup parallel runs are
not understood to be handled; other real-subprocess and heavy tests
remain, such as real ffmpeg in `test_profanity_filter_streams.py` and
env-gated Whisper inference. Individual files do speed up (for example
`test_subtitle_alignment.py`: 3:59 serial, 1:06 with `-n auto`), but in
the full run the workers contend for CPU: each worker imports torch and
may start its own LanguageTool JVM, and `seconv` OCR tests block each
other when run concurrently.

If you do run pytest-xdist, use `--dist loadgroup`: it keeps tests marked
with `@pytest.mark.xdist_group` on one worker. The `seconv` OCR tests in
`test_subtitleedit.py` use that (6 tests: 26 minutes with `-n auto`, 46
minutes with `-n 2`, 6 passed in 1:39 with `--dist loadgroup`).
Subtest parameters must be execnet-serializable (plain `str`/`int`/`bool`,
not enums), because xdist ships subtest reports from workers to the
controller; the `SurroundMuteTest` in `test_profanity_filter_streams.py`
passes `mode.name` for that reason.

The coverage runner executes pytest from `dvrprocess` and writes XML, HTML,
and JSON reports. Pass `--report-dir DIR` to choose a report directory and
append pytest arguments to select tests. The checker uses an 80% floor for
each of line and branch coverage. Use the Git base of your change with
`--changed-from` to check production Python files changed since that revision,
including staged and unstaged edits to tracked files. Stage new files to
include them in this check. Pull request CI checks changed production Python
files against the same floors. Omit `--changed-from` to audit every measured file.

For changes that need Comskip, use the project container, which builds
Comskip from source. See the [README](README.md#development-recommendation)
for container setup and local `media-hare.ini` configuration.

## Media-processing changes

Follow [AGENTS.md](AGENTS.md) for production defaults and subtitle recovery.
Keep reusable benchmarks and reports in `docs/research` and compare changes
against a reproducible baseline. For profanity muting, verify that the mute
covers the target word and preserves adjacent dialogue.
