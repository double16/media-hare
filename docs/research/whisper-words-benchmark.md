# Single-pass Whisper Words benchmark

## Deployment recommendation

Retain the current production settings. Both stereo changes failed the required
Battle mute check. All three fresh transcriptions recovered “Damn”, but each
matched-word mute covered only part of the measured word. The existing Words
fixture yields a projected mute of 21:45.896–21:48.029 and passes the reviewed
coverage check. The combined stereo configuration is skipped because neither
individual change qualifies.

## Method

Each run transcribes the full Original audio stream once with OpenAI Whisper
medium, Apple Metal, English, FP32, word timestamps, beam size 5, patience 2.5,
and the installed Whisper version's default temperature schedule. All input WAVs
use 48 kHz mono. A timestamp-aware resample keeps the WAV on the recording
timeline. Bough Breaks had malformed AC-3 frames. Timestamp compensation
restored 64 ms missing from the first extraction, and the incomplete run was
restarted with the corrected WAV. The revised extraction yielded byte-identical
Battle WAVs. The normalized and context-off runs use the same WAV for each episode.

Runtime measures the full Whisper call, including its audio load, and excludes
WAV extraction, model loading, and replay. Near-zero words last at most 20 ms.
The score files contain separate raw Words and aligned subtitle comparisons
against Combined with the alignment tests' token normalization. Timing
differences over 400 ms are reported for cues with matching normalized text.
Replay uses the existing alignment and filtering functions without invoking
transcription.

## Battle decision check

The measured coverage required 21:46.661–21:47.284. The new mutes begin 39–59 ms
late and end 64–124 ms early. Each mute ends before the next line at 21:49.208.

Context off restores the Stargazer line omitted by the fresh baseline and plain
mono, but also adds “Picard has” from the portion removed in the recording's
commercial cut. Plain mono introduces “the star” around 03:31 and “possession
of” around 14:26 relative to Combined. These are text differences against the
reviewed subtitle file.

## Follow-up setup

Hotel Rwanda uses its verified six-channel Original AC-3 5.1(side) stream. The
control's mono pan uses center plus 0.5 times each front channel. The experiment
uses 0.25 times each front channel and keeps loudness normalization and all
Whisper settings fixed. The dialogue windows around 02:21–03:42 and profanity-bearing lines at
06:27, 37:59, and 1:32:43 were cross-checked between the caption and legacy
Words streams. Their timestamps are caption boundaries. The first
center-weighted attempt hit the Metal memory limit after the baseline. The
full-recording pass restarted in a fresh process and retained the same settings.

The silence run uses the stereo baseline with a two-second
`hallucination_silence_threshold`.

## Stereo comparison

- The Neutral Zone baseline and context-off runs both recovered “Damn,” with
  context off closer at both edges. Each mute falls short of the measured word.
  Plain mono missed the word and replay used the early caption fallback.
- In the Neutral Zone silence window, context off emitted “Oh” at
  11:14.760–11:16.160. Replay kept it out of the subtitle track. The other two
  stereo runs emitted zero overlapping Words.
- In Bough Breaks, all three runs recovered portions of the 05:09 promo. Each
  rendition changed the reviewed transcript and none met the full promo check.
  Both experimental runs removed words longer than ten seconds. Context off
  fixed the closing insertion, while plain mono replaced “Thank you” with another
  insertion absent from reviewed captions, “Yes, sir.” Plain mono matched the 48:39 lead-in and
  context off substituted “Vajor” for “Bajor.”
- The previously reviewed false phrases at 16:10 and 26:05 did not occur in
  the fresh raw streams. The resulting cues still differ from Combined in
  those windows. At 16:10 plain mono added “for the bad guys” ahead of the
  reviewed ad text. At 26:05 both variants omitted the known false repeat,
  but the surrounding window contains other cue additions or omissions.
- Full-recording changes included the Battle commercial-cut regression
  above, the missing Electrolux ad cue around 17:05 in plain mono Bough Breaks,
  and “Are you pleased to extend call” around 33:52 in context-off Neutral Zone.
  The per-run files give the complete text and timing changes for inspection.

## Surround comparison

The more center-weighted mix omitted dialogue that the 5.1 baseline recovered
around 02:34, 06:27, and 37:59. Its raw Words miss both profanity-bearing
lines at 06:27 and 37:59. Both replays use their original caption spans for
those mutes. Both transcriptions recover “You bastard” at 1:32:44. The
center-weighted word mute is 80 ms shorter and 40 ms earlier at onset.
The caption/legacy Words review does not supply measured speech edges for
that comparison. The more center-weighted mix also increases the counts of
near-zero and over-ten-second words and takes longer.

## Separate silence-threshold comparison

At two seconds, the silence threshold removed the false Bough Breaks closing
“Thank you” and reduced the number of ≤20 ms word timings on all three
recordings. It retained raw “Damn” in The Battle with incomplete mute coverage.
It missed “Damn” in The Neutral Zone, where the fresh baseline recovered it.
The threshold and baseline both kept the reviewed Neutral Zone silence window
clear in the raw Words and the replay. The threshold introduced two words
over ten seconds in that episode. These results provide no basis to deploy
this threshold.

## Full-recording results
| Recording | Configuration | Whisper seconds | Words | ≤20 ms | >10 s | Raw text diff blocks | Aligned text diff blocks | Matching cues shifted >400 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| The Battle | baseline | 1168.72 | 2642 | 86 | 3 | 177 | 6 | 457 |
| The Battle | context-off | 1824.85 | 3429 | 57 | 2 | 220 | 6 | 556 |
| The Battle | plain-mono | 1246.49 | 3075 | 88 | 2 | 202 | 7 | 499 |
| The Battle | silence-threshold | 1414.12 | 2889 | 67 | 1 | 198 | 6 | 480 |
| When the Bough Breaks | baseline | 1849.00 | 4036 | 87 | 4 | 247 | 43 | 551 |
| When the Bough Breaks | context-off | 4246.64 | 6407 | 76 | 0 | 282 | 27 | 432 |
| When the Bough Breaks | plain-mono | 2794.36 | 5680 | 114 | 0 | 259 | 30 | 464 |
| When the Bough Breaks | silence-threshold | 1455.42 | 3777 | 31 | 3 | 243 | 41 | 519 |
| The Neutral Zone | baseline | 2233.22 | 4711 | 65 | 0 | 187 | 8 | 556 |
| The Neutral Zone | context-off | 3436.36 | 4719 | 65 | 1 | 191 | 7 | 562 |
| The Neutral Zone | plain-mono | 1864.27 | 4282 | 86 | 0 | 185 | 8 | 549 |
| The Neutral Zone | silence-threshold | 1250.47 | 3427 | 22 | 2 | 219 | 4 | 578 |
| Hotel Rwanda | surround-baseline | 3286.06 | 6962 | 371 | 5 | — | — | — |
| Hotel Rwanda | center-weighted | 4294.80 | 7248 | 386 | 7 | — | — | — |

## Reviewed mutes
| Episode | Configuration | Raw Damn timing | Raw onset/offset error in ms | Replay mute | Pass |
|---|---|---|---|---|---|
| The Battle | baseline | 21:46.720–21:47.220 | +58.4/-63.9 | 21:46.720–21:47.220 | No |
| The Battle | context-off | 21:46.720–21:47.200 | +58.4/-83.9 | 21:46.720–21:47.200 | No |
| The Battle | plain-mono | 21:46.700–21:47.160 | +38.4/-123.9 | 21:46.700–21:47.160 | No |
| The Battle | silence-threshold | 21:46.720–21:47.200 | +58.4/-83.9 | 21:46.720–21:47.200 | No |
| The Neutral Zone | baseline | 35:26.360–35:26.740 | +108.5/-124.6 | 35:26.360–35:26.740 | No |
| The Neutral Zone | context-off | 35:26.300–35:26.760 | +48.5/-104.6 | 35:26.300–35:26.760 | No |
| The Neutral Zone | plain-mono | None | — | 35:23.143–35:24.643 | No |
| The Neutral Zone | silence-threshold | None | — | 35:24.500–35:25.500 | No |

## The Neutral Zone silence window
| Configuration | Word onsets | Words overlapping the 11:00–11:35 window | Dialogue-free replay |
|---|---:|---:|---|
| baseline | 0 | 0 | Yes |
| context-off | 1 | 1 | Yes |
| plain-mono | 0 | 0 | Yes |
| silence-threshold | 0 | 0 | Yes |

## When the Bough Breaks reviewed windows
| Configuration | Promo survives | 16:10 false phrase in Words / cues match review | 26:05 false phrase / cue match | 48:39 false phrase / cue match | 59:56 false phrase / cue match |
|---|---|---|---|---|---|
| baseline | No | No / No | No / No | No / No | Yes / No |
| context-off | No | No / No | No / No | No / No | No / Yes |
| plain-mono | No | No / No | No / No | No / Yes | No / No |
| silence-threshold | No | No / No | No / No | No / No | No / Yes |

## Hotel Rwanda reviewed dialogue
| Caption onset | Caption | Baseline word diff blocks | Center-weighted word diff blocks | Baseline mute | Center-weighted mute |
|---|---|---:|---:|---|---|
| 2:21.080 | OH, THAT IS A FINE CIGAR, SIR. | 2 | 2 | None | None |
| 2:33.959 | WHAT DO YOU MEAN, SIR? | 2 | 1 | None | None |
| 2:51.211 | STYLE. | 1 | 1 | None | None |
| 3:18.571 | POLITICS IS POWER, PAUL. HUTU POWER. | 1 | 2 | None | None |
| 3:21.907 | AND MONEY. | 0 | 0 | None | None |
| 3:27.747 | IT'S TIME FOR YOU TO JOIN YOUR PEOPLE. | 0 | 0 | None | None |
| 3:36.623 | I NEED SIX EXTRA CASES OF BEER TODAY, | 0 | 0 | None | None |
| 3:39.626 | ALONG WITH THE REGULAR ORDER. | 0 | 1 | None | None |
| 6:27.092 | OH, SHIT! OH, SORRY, SIR. | 1 | 1 | 6:27.092–6:30.027 | 6:27.092–6:30.027 |
| 37:59.317 | DAVID, THE SHIT'S GOING DOWN OUTSIDE THESE WALLS. | 2 | 1 | 37:59.317–38:01.484 | 37:59.317–38:01.484 |
| 92:43.764 | YOU BASTARD! | 0 | 0 | 92:44.580–92:45.180 | 92:44.540–92:45.060 |

## Per-run evidence
The score JSON files contain raw timing and cue excerpts for each reviewed window, all replay mute spans, and timestamped normalized text edits. The Words JSON files contain the original Whisper word timestamps and probabilities. Aligned and filtered SRTs are saved beside each generated Words SRT.

## Reproducing the benchmark

Run from the repository's `dvrprocess` directory so the replay can load the
media-hare configuration. Set `SEASON_DIR` to the folder containing the three
season-one MKVs. The [benchmark harness](benchmark_whisper_words.py) writes
generated WAVs, Words files, and replay scores to the designated scratch directory.

```sh
cd dvrprocess
../.venv/bin/python ../docs/research/benchmark_whisper_words.py \
  /private/tmp/whisper-words-reproduction --season "$SEASON_DIR" --device mps
```

Use `--replay-only` to score existing benchmark outputs without transcribing
again. See `--help` for the separate 5.1 and silence-threshold options.

## Matched mute padding replay

A follow-up replay tested up to 130 ms of padding at each edge of a
transcript-matched mute. Added time is bounded by neighboring Whisper words and
the recording boundaries. Cue-based and projected mutes use their existing
intervals. This initial comparison used an unpadded control.

| Recording | Words configuration | Changed cues | Additional audio muted | Reviewed “Damn” mute |
|---|---|---:|---:|---|
| The Battle | Baseline | 2 | 520 ms | 21:46.590–21:47.350, pass |
| The Battle | Context off | 1 | 260 ms | 21:46.590–21:47.330, pass |
| The Battle | Plain mono | 1 | 260 ms | 21:46.570–21:47.290, pass |
| When the Bough Breaks | Baseline | 0 | 0 ms | — |
| When the Bough Breaks | Context off | 0 | 0 ms | — |
| When the Bough Breaks | Plain mono | 1 | 130 ms | — |
| The Neutral Zone | Baseline | 5 | 930 ms | 35:26.230–35:26.870, pass |
| The Neutral Zone | Context off | 5 | 950 ms | 35:26.170–35:26.890, pass |
| The Neutral Zone | Plain mono | 1 | 230 ms | 35:23.143–35:24.643, missed word |

Across the nine replays, padding changed 16 of 46 mute spans and added 3.28
seconds of muted audio. The two baseline target mutes account for 520 ms of
the 1.45 seconds added across the three baseline episodes. Other changes
include “Oh, my God, sir!” in The Battle and “what the hell” in The Neutral
Zone. All passing mutes end before the next measured line. The two passing
Neutral Zone mutes last 640 ms and 720 ms, within the 1.5-second limit.
Neighboring Whisper timestamps bound the extra muting, so the replay does not
establish whether the added audio contains untranscribed speech.

Run from `dvrprocess` with the existing benchmark output directory to
reproduce the comparison. Each `.padding-130ms.json` contains the complete
before/after mute lists, changed cues, and reviewed-window scores.

```sh
../.venv/bin/python ../docs/research/benchmark_whisper_words.py \
  "$BENCHMARK_OUTPUT" --replay-only --matched-padding-ms 130
```

### Production default

Matched mutes now get up to 125 ms per edge, bounded by neighboring Whisper
words. This is the smallest whole-millisecond setting that covers the measured
shortfall in the fresh baselines. The Battle baseline mute is
21:46.595–21:47.345. The Neutral Zone baseline mute is 35:26.235–35:26.865,
lasting 630 ms. The default replay reproduced the explicit 125 ms comparison.

Across the nine replays, 125 ms preserved every coverage pass from the 130 ms
trial. It changed the same 16 spans and added 3.16 seconds of muting, 120 ms
less than the 130 ms trial. The filter version advances to 27 so the normal
filter pass can refresh earlier output using the saved Words.

## Fallback when the profanity is absent from Words

A replay experiment interpolated the DVR timing offset between the nearest
fully matched dialogue cues on either side of an unmatched single-word
censor cue. It required at least three matched words per anchor, at most
30 seconds between the DVR anchors, and agreement within 750 ms between the
two offsets. The proposed mute had to fit between the anchors, cover no
recognized Words, and last at most 1.5 seconds. The experiment preserved
existing projected and matched mutes.

For the plain-mono Neutral Zone replay, the last anchor ended at 35:13.000
and the next fully matched anchor began at 35:42.400. Their offsets from the
DVR boundaries were +2.505 s and +3.174 s. The interpolated mute moved from
35:23.143–35:24.643 to **35:25.960–35:27.460**. It covers the measured word,
lasts 1.500 s, and ends before the next line at 35:30.613. Allowing partial
anchor matches picked a nearer but less reliable following cue. Its offset
disagreed by 1.360 s, and its estimated mute missed the start of the word.

This was the only mute moved across 15 replays covering the three episodes,
their reviewed Words fixtures, and the four saved configurations per episode.
The Battle fixture still produced its passing 21:45.896–21:48.029 projected
mute. The Neutral Zone fixture's nearby anchors disagreed, and the
silence-threshold replay retained its existing early projection. Both still
missed the measured word. The interpolation was evaluated as a research
candidate. It remains outside the production filter because it corrected only
one of the three observed missing-word cases.

## Short dialogue after the final caption

Filter version 28 suppresses an unclaimed run of fewer than four normalized
words when it starts at least eight seconds after the final original cue's
aligned end. The rule applies only to new dialogue in the closing gap.
Regression cases cover a nearby short reply, a detached short reply, and a
detached four-word line.

Across the 12 saved Words replays, the rule removed the reviewed false
“Thank you” and “Yes, sir” at 59:56 in Bough Breaks. It also removed closing
insertions absent from Combined at 59:32 and 59:52 in Bough Breaks and 44:31
in The Neutral Zone. These three additional removals were checked against
Combined. The 05:09 promo cues kept their exact text and timings in all four
Bough Breaks replays. The reviewed fixture still produces the full promo.
