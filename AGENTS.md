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
