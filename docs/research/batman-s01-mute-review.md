# Batman Season 01 mute review

Compared the Original and Filtered audio streams in the version 30 recordings.
Each measurement uses mono PCM at 48 kHz and reports window RMS in dBFS.
The interior window excludes 150 ms at each boundary. The adjacent windows
run from 750 ms to 150 ms before and after the stop interval.

| Episode | Stop interval | Before, original / filtered | Interior, original / filtered | After, original / filtered |
| --- | --- | ---: | ---: | ---: |
| S01E19 | 18:50.630–18:53.064 | −25.9 / −25.9 | −27.3 / −116.1 | −25.4 / −25.5 |
| S01E20 | 21:35.820–21:39.660 | −40.0 / −39.9 | −25.7 / −107.8 | −25.1 / −25.0 |
| S01E23 | 23:49.380–23:51.280 | −25.9 / −26.0 | −27.1 / −122.2 | −26.8 / −26.8 |

All three interiors are attenuated by at least 82 dB. In the sampled adjacent
windows, the RMS difference is at most 0.1 dB. The measurements establish
attenuation and compare energy away from the transitions. They do not establish
word boundaries or sample-level preservation.

S01E20 has an independently timed alternative to the source caption's
word split. The Words track places the botanical phrase at 21:37.180–21:37.800
and places the surrounding words inside the same mute. The aligner retimes the
cue but keeps the source caption's spelling. A candidate correction would need
agreement across nearby timed words and evidence that competing word splits are
reliably distinguishable. The paired S01E19 case lacks word timings for the
target line. S01E23 depends on the grammatical context of the stop phrase.

A fresh Whisper large-v2 transcription of 13-second Original audio excerpts,
using English, temperature 0, and mono 16 kHz PCM, recovered the botanical
phrase in both S01E19 and S01E20. This corroborates the S01E20 reference
transcript. The S01E19 fixture still exercises the missing evidence in the
embedded Words track. The alignment test checks the surrounding cues and
records the affected S01E20 cue as a known discrepancy.

The exported Filtered Only cue extends 266 ms past the S01E19 audio mute
and 220 ms past the S01E23 audio mute. The stream regression tests check the
subtitle boundaries and audio intervals independently.

A search of the 34 staged Original subtitle tracks found the two botanical
readings in S01E19 and S01E20 and the instrumental use of “sleep with” in
S01E23. It yielded no intended stop examples for those terms. The checked-in
Numbers S01E05 Combined track contains another incidental “sleep with,”
across a product name and its following preposition. These examples document
different contexts that yield the same token sequence. The available sample
does not establish how a rule would behave on intended stops.

## Word-boundary candidate scan

Run `docs/research/scan_subtitle_word_boundaries.py` with the staging directory
and the repository Python environment. The scan compares one-to-two and
two-to-one word replacements bounded by three or more matching words on each
side. It uses character similarity and a loose timing window to screen out
unrelated passages. The cutoffs are for candidate discovery.

The 34 Batman episodes yielded 152 candidates. S01E12 has a comparable
candidate in the riddle dialogue at 21:53.840, where Words reads “clincher”
and Original reads “clinch here.” S01E34 has two likely caption errors at
11:07.820 and 25:25.580. These are subtitle-based candidates for audio review.
The same scan proposes incorrect substitutions such as “corch screws” for
“corkscrews” in S01E03 and “colon guard” for “Cologuard” in S01E22. Matching
neighbors, timing proximity, and character similarity therefore need additional
evidence before they can support automatic replacement.

## Follow-up alignment fixtures

Fresh Whisper large-v2 transcripts of 11-second Original audio excerpts
corroborated “clincher” in S01E12 and “twitch again” and “easy it” in S01E34.
The reviewed Combined references start from the production aligner's drafts
and correct those three word boundaries. Tests check surrounding alignment
and mark each target cue's current wording as a known discrepancy.

The same transcription pass recovered “corkscrews” in S01E03. Its Combined
reference keeps the caption wording and the test checks that the aligned cue
preserves it despite the embedded Words reading.

## Offline replacement benchmark

Run from the repository root:

```sh
.venv/bin/python docs/research/benchmark_subtitle_word_boundaries.py \
  fixtures/subtitle_alignment --skip-identical-letters --details
```

The candidate rule proposes the Words reading when the scanner finds matching
neighbors, a nearby timestamp, and sufficient character similarity after
removing spaces. The benchmark excludes spacing-only variants in this run.
It scores each proposal against the local Combined reference. If both or
neither reading appears nearby, it marks the result uncertain. The baseline
keeps the original caption wording. This is a text-only comparison. The rule
was never integrated with alignment, so the benchmark does not measure timing
stability.

| Minimum similarity | Batman corrections recovered | Batman reference wordings replaced | Other reference wordings replaced | Other uncertain replacements |
| --- | ---: | ---: | ---: | ---: |
| Preserve captions | 0 / 4 | 0 | 0 | 0 |
| 0.90 | 2 / 4 | 0 | 11 | 0 |
| 0.80 | 3 / 4 | 3 | 32 | 1 |
| 0.70 | 3 / 4 | 4 | 51 | 1 |
| 0.58 | 4 / 4 | 5 | 67 | 1 |

A 0.90 threshold recovers both S01E34 corrections, while missing S01E12
and S01E20. It also proposes changing a possessive to “announcement is”
in Numbers and “systems” to “system is” in Star Trek. Some other differences
are spelling variants or potential corrections that the existing references
retain, so the reference disagreement counts are not counts of confirmed errors.
The other recordings supply preservation cases but no locally labeled recoveries
in this scan. At 0.80 the rule would also replace the reviewed “corkscrews”
caption with the embedded transcript's incorrect reading. No tested threshold
supports a production change.

## S01E15 stop word in a sound description

The version 30 recording mutes a spoken stop word's cue at
21:33.940–21:36.960 and a second cue at 21:37.620–21:39.120.
In the second cue, the stop word appears in the caption's laughing
description. The embedded Words track places only “Examination papers.”
inside the second mute. The filtered mono PCM measures −122.3 dBFS versus
−25.6 dBFS in the original over the interior window 21:37.770–21:38.970.
The fixture checks both mute intervals and both Filtered Only cues.

A screening pass over the staged Batman captions and checked-in Original
alignment tracks found this one mixed cue whose stop match disappeared when
simple parenthetical and bracketed spans were removed. That screening does not
classify annotations. Parentheses can also contain spoken material, so a
production change would need evidence that distinguishes descriptions from
dialogue and preserves the first, spoken stop in this fixture.

Version 31 masks a qualifying trailing SRT annotation in the Filtered subtitle
and keeps the clean speech audible. This requires a separate annotation line
after a complete sentence, a stop match confined to that annotation, and
timed words matching the dialogue exactly from cue start to cue end. The
fixture asserts a single mute and a single Filtered Only cue for the spoken stop.
Rendering the version 30 and 31 volume graphs on the same decoded mono PCM
muted the spoken-stop interior under both versions. Version 31 preserved every
sample of the clean-dialogue interior at 21:37.770–21:38.970.

The remuxed S01E15 recording reports version 31 and only the spoken-stop
interval. Extracted subtitles preserve “Examination papers.” followed by
“(***)” in Filtered, with only the spoken stop in Filtered Only. The remuxed
clean-dialogue interior measured −25.6 dBFS on both tracks, and the spoken-stop
interior measured −25.3 dBFS original versus −125.6 dBFS filtered. A read-only
rerun returned `CMD_RESULT_UNCHANGED`.

The allow list now exempts “pussy willows,” including across a subtitle line
break. S01E19 publishes its aligned Filtered subtitle without a mute or a
Filtered Only stream, and the remux clears any previous stop metadata.
S01E20 still exercises the source-caption word-boundary error.

## Season-wide rerun inspection

All 34 rerun MKVs report filter version 31. Compared with the staged version
30 probes, the only differences in stream titles/types or stop-cue metadata
were the intended changes in S01E15 and S01E19. S01E15 dropped the annotation
stop interval. S01E19 cleared its stop metadata, removed Filtered audio and
Filtered Only subtitles, and retained the aligned Filtered subtitle with
“pussy willows” intact. This probe comparison does not cover word-level mute
intervals.

The files contain two hashes. Eighteen match the current checkout and sixteen
share a different hash. S01E19 is in the second group despite its verified
allow-list behavior.
A dry run from the current checkout returned `CMD_RESULT_MARKED` for S01E19,
meaning it would refresh metadata without remuxing.
