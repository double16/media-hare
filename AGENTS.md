# Repository guidance

## Production defaults

Choose one default for production improvements and apply it automatically.
No opt-in options for specific cue behavior.
Select the behavior that gives the best verified coverage while preserving
valid output. For profanity muting, verify that the mute covers the target
word and preserves adjacent dialogue.

## Subtitle alignment and transcription recovery

Base production corrections on evidence that generalizes across recordings,
such as word timing, alignment to source captions, or consistency within a
speech segment. Avoid hard-coding dialogue, names, or phrases to correct an
isolated transcription error. If a correction depends on the exact wording
from a particular recording, leave the transcription as-is and capture the
known error in a fixture or research note.

When available evidence cannot support a reliable fix, document the
limitation and move on to a case with stronger evidence.

## Research and benchmarks

Keep benchmark reports and reusable harnesses in `docs/research`. Compare
changes against a reproducible baseline and inspect regressions before
selecting a production default.

Changes to the Subtitle Edit dependency pin do not advance the OCR version
marker. Update `OCR_SUBTITLE_VERSION` manually when a reproducible comparison
against the production baseline shows that refreshing existing OCR subtitles
is warranted. Record that comparison in `docs/research`.

## Python code quality

- Use the repository's Python 3.12 environment through `uv run --no-project`.
  Set `UV_CACHE_DIR="$PWD/.uv-cache"` from the repository root. See
  [CONTRIBUTING.md](CONTRIBUTING.md) for environment setup and test commands.
- Follow PEP 8 with a 120-character line limit. Use double-quoted strings,
  f-strings for interpolation, and triple quotes for multiline strings.
  Limit each line inside multiline strings to 100 characters.
- Sort imports using Ruff's isort rules. Access attributes initialized in
  `__init__` directly.
- After making changes, run both Ruff checks exactly as CI does, from the
  repository root with `UV_CACHE_DIR="$PWD/.uv-cache"`, and require both to
  pass: `uv run --no-project ruff check .` and
  `uv run --no-project ruff format --check .`. Do not specify rule selection
  or formatting settings on the Ruff CLI; configure Ruff only in
  `pyproject.toml` (import sorting is enforced by the `I` rule).
- Run unit tests for executable changes. Add positive and negative tests for
  new or changed business logic in the corresponding test module.
- Require at least 80% line and 80% branch coverage per new or changed Python
  source file. Use the coverage runner and per-file checker in
  `.github/scripts`. Documentation-only changes are exempt.
