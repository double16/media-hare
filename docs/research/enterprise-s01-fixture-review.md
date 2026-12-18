# Star Trek Enterprise Season 01 fixture review

The baseline is commit `8c3acd63b606`, filter version 32. The
create-media-fixtures collector builds Combined drafts from the embedded
Original and Words tracks. All 26 episodes had both tracks, and 23 had
embedded Filtered audio. The 24,200 cues in the Combined drafts all had
positive durations and no overlaps. These structural checks covered the
full season. The audio review covered the excerpts below.

The fixtures retain recording timestamps so the caption, word, and mute
times can be compared directly. The audio checks used independent Whisper
transcriptions of the decoded Original track with previous-text
conditioning disabled.

## S01E02 caption alignment

At 44:36, both the embedded Words track and an independent Whisper
medium pass include the conjunction “that” omitted from the source
caption. The baseline restores it, preserving the original line break and
the surrounding pre-echo annotation. The reviewed Combined reference
starts this line at 44:36.320, near the independently timed onset. The
baseline starts it at 44:36.700. It also starts the preceding “You're very
curious, John.” cue at 44:30.620, 460 ms ahead of the independently timed
onset. The review uses 44:31.080 for that cue. The fixture checks text
and timing anchors with the suite's existing 400 ms tolerance.

At 36:23, the embedded Words track and independent pass both include
the first seven words of a sentence whose Original caption contains
only the ending. The baseline restores a single missing word earlier
in the excerpt but leaves the seven-word omission. Filter version 33
uses the fully matched sentence ending and the contiguous timed lead-in
to restore the sentence from 36:23.060. The cue stays on screen until
36:26.660 with the additional words, and the two preceding growl cues
are retained.

## S01E02 profanity filtering

At 43:42, the Original captions spell out “hell is” and both the embedded
Words track and an independent Whisper base pass identify the spoken
contraction “hell's”. The filter applies the expected text mask but
falls back to muting 2621.980–2623.280 seconds. An independent pass on
the embedded Filtered audio also omitted the entire question. Filter
version 33 maps the spelled-out phrase to the timed contraction when
the surrounding cue tokens match, retaining the same text mask. The
fixture checks the mask and the target and neighboring speech boundaries.

Both the baseline and the production 2622.060–2622.360 interval were applied to
48 kHz stereo PCM from the Original track with FFmpeg's 128-sample
framing used in production. The table gives peak absolute signed 16-bit
sample values in short windows identified by the independent word
timings. The production replay zeroed the target window and preserved
the original samples in the other listed windows.

| Speech | Window in seconds | Original | Baseline replay | Production replay |
| --- | ---: | ---: | ---: | ---: |
| What | 2621.990–2622.020 | 2804 | 0 | 2804 |
| hell's | 2622.140–2622.360 | 6920 | 0 | 0 |
| that | 2622.380–2622.420 | 5770 | 0 | 5770 |
| supposed | 2622.440–2622.660 | 5291 | 0 | 5291 |
| mean | 2622.920–2623.030 | 5580 | 0 | 5580 |

S01E11 supplies a comparison. At 36:14, the captions and embedded
Words both use the contraction. The baseline mutes 2174.820–2175.120,
ending just as “that” begins in both the embedded Words track and the
independent audio pass. The production update retains that interval.

## Other reviewed excerpts

- S01E01 at 52:58 and 53:06 is a transcription limitation. The draft
  Combined captions contain repetitions of “I?” during a commercial.
  An independent base pass on the Original audio decoded continuous
  commercial speech there. The embedded Words track provides little
  usable text for that passage.
- S01E01 at 48:13 is a separate full-cue mute. The embedded Words track
  has no word timing for the question. Independent transcriptions of
  the Original and Filtered audio confirm that the question is audible
  in the former and mostly absent in the latter. Recovering target
  timing would require another source of evidence.

## Season replay

Compared all 26 staged Original and Words pairs with the baseline.
The final alignment changes affect one existing cue in S01E02 and
one in S01E26. An independent Whisper medium pass on the Original audio
of S01E26 confirmed the six restored words at 27:53. All 24,200 cues
still have positive durations and no overlaps. The SRT mute replay
changed only the S01E02 question.
The production rule rejects recovered openings that repeat adjacent
content words from the preceding caption. This prevented duplicate
speech in S01E18 “Rogue Planet,” S01E22 “Vox Sola,” and the existing
“Angel One” test.

## Reproduce

Stage the recordings with the create-media-fixtures collector at the
baseline revision and again with the production change. Compare the
Combined SRTs and the fixture references. Replay filtering with
`mute_intervals` from `compare_mute_intervals.py` using the embedded
Original and Words tracks and sanitized probe data. To
replay the intervals on an audio excerpt beginning at 2618 seconds,
decode the Original stereo track to 48 kHz PCM and apply
`asetnsamples=n=128:p=0,volume=enable='between(t,3.980,5.280)':volume=0`.
For the production replay, use `between(t,4.060,4.360)`.
