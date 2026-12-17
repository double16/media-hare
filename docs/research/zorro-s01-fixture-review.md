# Zorro Season 01 fixture review

Probed 41 recordings representing 39 episodes, with alternate recordings for
S01E15 and S01E16. All had text captions and embedded Words tracks.
S01E02, S01E32, and S01E38 also had a Filtered audio stream. Staged S01E01
through S01E09 plus S01E32 and S01E38 for this pass. The existing S01E01
fixture already covers episode-wide alignment.

## S01E32 music mistaken for dialogue

The fixture under `fixtures/subtitle_alignment/zorro_s01e32_music` retains the
recording timeline around 24:35–25:24. The Original track captions two spoken
lines followed by music. The embedded Words track repeats “Senor” across
the music, with two alleged words lasting just 20 and 40 ms. A separate
Whisper base transcription of the decoded Original audio, with previous-text
conditioning disabled, found speech near the two captioned lines and produced
no speech in the 25:07–25:10 window.

The baseline full-episode draft and excerpt both append six words to the
25:07.164 music cue. The reviewed reference keeps the music cue and the two
captioned lines, and moves the second line's start from 24:54.084 to
24:55.673 using the local word timing.

Filter version 32 rejects runs over a music annotation when every word
normalizes to the same token and at least two word timestamps span 40 ms or
less. Gap recovery also skips a nearby lead-in of the same repeated token
between music annotations. The regression test compares the full text in
the excerpt and checks the timing of the first line and nearby sound cues.
A separate test verifies that repeated speech with usable word timings still
appears over a music cue. The production start of the second line remains
24:54.084.

Replayed the same Original and Words tracks through the updated aligner and
compared each cue's start, end, and text with the collector's baseline
Combined SRT. Only the S01E32 cue at 25:07.164 changed across the 11 staged
recordings. All resulting cues had positive durations and no overlaps.

The full-episode output still contains four separate repeated-token cues
starting at 26:34.893, 26:56.093, 27:27.053, and 27:35.933. A separate
Whisper base pass on the Original audio from 26:30 to 27:40 returned no
speech. These cues originate in general gap recovery. Some runs lack the
collapsed timings used by the music rule, so they need separate evidence
for a production correction.

## S01E38 clean dialogue muted

At 26:27 the speaker proposes destroying a cannon with its own gunpowder.
The baseline filter masked the opening contraction and verb and emitted a
full-cue mute from 1586.634 to 1589.360 seconds. The source captions, embedded
Words track, and an independent transcription of the Original audio agree on
the meaning. With “blow up” in the allow list, the filter preserves the
caption and emits no mute.

Replayed the baseline interval on a 48 kHz mono decode of the Original audio
using the production 128-sample frame size. The signed 16-bit peaks in the
following windows show the effect before encoding.

| Word | Source window in seconds | Original peak | Muted peak |
| --- | ---: | ---: | ---: |
| cannon | 1588.290–1588.370 | 4964 | 0 |
| gunpowder | 1588.870–1589.350 | 5348 | 0 |
| must | 1589.670–1589.830 | 5543 | 5543 |

The samples in the “must” window of the following cue were identical.
The fixture under `fixtures/profanity_filter/zorro_s01e38` verifies that
re-filtering copies the Original audio, drops the previous filter outputs,
and retains the clean dialogue in the aligned subtitles.

## Reproduce

Stage the recordings with the create-media-fixtures collector. Replay the
Original and Words tracks with `mute_intervals` from
`compare_mute_intervals.py` for baseline commit `3fa81601ca57` and the
working tree. The harness loads allow rules from the working tree, so
exclude the rule compiled from `blow up` from the baseline module's
`load_allow_list()` result before replaying.

| Episode | Baseline mute in ms | With the allow rule |
| --- | ---: | ---: |
| S01E02 | 1279593–1282113 | 1279593–1282113 |
| S01E32 | 1783873–1784873 | 1783873–1784873 |
| S01E38 | 1586634–1589360 | No mute |
