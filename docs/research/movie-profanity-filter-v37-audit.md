# Version 37 movie profanity filter audit

Probed 227 MKVs one directory below `/Volumes/magscathach/Movies` on
December 31, 2026. The completed sample comprised 39 files with
`PFILTER_VERSION=37` and hash prefix `4e3feef5a08b8fb3`, including
Backdraft after its transcode finished and two additional editions of
Young Indiana Jones titles. The full hash agreed with the checked-out
production rule lists.

The broad pass sampled five 55-second windows at 16%, 36%, 56%, 76%, and
88% of playback, plus short windows around tagged stops. Backdraft had
five 24-second windows plus its two tagged stops. The broad reads
timed out on Blade Runner and Braveheart, where shorter windows around
three tags per film were available. Additional targeted windows
revisited earlier findings. The broad pass screened over 2,100 Original
subtitle cues on 37 files. The automated audio pass measured 69 distinct
candidate windows across 22 files, followed by two tagged stops in
Backdraft and other targeted checks.
The sample includes dialogue that the rules leave alone, whole-cue
stops, and word-level masks. These measurements cannot estimate
title-wide recall.

## Timing opportunities

| Copy and playback interval | Evidence from the saved tracks |
| --- | --- |
| Superman (1978), 00:49:36.144–00:49:36.964 | The subtitle masks the cue containing “orgies.” The stop ends at 00:49:35.987, 157 ms before the Words track starts the target. The center channel changes by +0.07 dB with waveform correlation 0.994. |
| My Stepmother is an Alien (1988), 00:52:21.284–00:52:21.944 | The subtitle masks the cue containing “have sex,” but the tagged stop ends at 00:52:21.069. Both timed words retain their signal within 0.1 dB, with correlation 0.996 across the phrase. |
| My Stepmother is an Alien (1988), 01:38:06.764–01:38:06.924 | The first 160 ms of the timed “making” retain their signal within 0.11 dB, with correlation 0.991. The following “love” is reduced by about 74 dB. |
| My Stepmother is an Alien (1988), 01:43:50.824–01:43:52.004 | The sampled “make love” lyric retains its level within 0.01 dB, with waveform correlation 0.996. The masked subtitle starts more than three seconds before the timed phrase. Singing adds uncertainty to phonetic boundaries. |
| Fletch Lives (1989), about 00:55:42.7 onward | In sampled clean windows, Filtered goes from 1 ms behind Original to 63 ms ahead. The post-gap correlation is 0.995–0.998. The step accounts for the apparent early mute endings around the timed “damn,” “screwed,” and “horny” intervals. |

The first four rows support testing a shared whole-cue timing recovery.
The v37 path requires a unique exact cue sequence near the subtitle.
A benchmark candidate could accept bounded edits to surrounding words
when the target itself matches exactly, several clean words anchor one
local speech run, and adjacent clean speech supplies a reliable mute
limit. The two other “making love” cues in the Alien copy, at
00:44:01.164 and 01:38:17.524, already lose about 83 dB and 150 dB across
their timed targets. They serve as controls. Keep the current whole-cue
policy, with ambiguous boundaries favoring target coverage and reliable
adjacent words constraining extensions.

For Fletch Lives, `ashowinfo` finds a repeated Original frame timestamp
at 3342.695 s and forward gaps of 64 ms and 32 ms at the following
discontinuity. The Filtered timeline has no corresponding jumps. A
scratch center-channel Opus encode across 3340–3347.5 s reproduced a
64 ms advance after the discontinuity. Inserting
`aresample=async=1:min_hard_comp=0.01:first_pts=0` before frame splitting
gave zero measured offset against a source decode that honored those
timestamp gaps. FFmpeg reported an AC-3 decode error in both renders.
This is a candidate to benchmark on actual surround remuxes, clean
audio, nonzero starts, and files with several discontinuities. The
scratch result does not establish a production resampling default.

## Filtering opportunities

| Copy | Evidence and candidate |
| --- | --- |
| Braveheart (1995), 01:18:35.345 | The Gaelic chant caption “ALBA GU BRA!” matches the English garment rule. The saved cue shows a mask, and center-channel RMS drops about 33 dB over the cue. Try a narrow allow-list entry for the chant spelling. |
| The Librarian Return to King Solomon's Mines (2006), 00:46:57.240, 01:04:21.580, and 01:04:25.840 | The same named landmark, “breasts of Sheba,” triggers three whole-cue stops. Each timed occurrence of “breasts” loses at least 90 dB. A phrase-level allow-list entry can retain these cues while ordinary uses of “breasts” still match. |
| Superman (1978), 01:07:18.018, and Superman III (1983), 01:17:40.356 | The stop rule matches the spatial instruction “get it up there.” In Superman the same cue refers to a helicopter. Both copies mute the instruction. Test a narrow spatial exception against the confirmed Blade Runner use of “get it up.” |
| The Man Without a Face (1993), 00:11:31.240–00:11:38.220 | The matcher interprets “jump, you're” as “jump you.” It consumes the comma as a separator and recognizes a word boundary before the apostrophe. The whole 6.98-second caption is masked, and a four-second interior drops 149 dB. Test a constrained exception for the contracted construction and keep a positive control for the actual stop phrase. |

Spaceballs provides a control for the existing firearm allow list.
`[ Cocks Weapon ]` appears in both subtitle tracks, and the measured
dialogue interval near 00:37:22 has a 0.00 dB difference and correlation
0.996. Genuine “slept with” and “sleep with” stops remain useful
positive controls, including Fletch Lives and Wagons East.

An in-memory trial with four narrow allow-list patterns changed seven
of 2,195 unique sampled Original cues. All seven are in the table.
Direct matcher controls still stopped the actual “jump you” phrase,
ordinary references to a bra or breasts, “you better get it up,” and
“I slept with him.”

Backdraft has two stops synthesized from Words segments that the
Original subtitle track omits. At 00:23:11.200, the timed profanity
loses about 89 dB. At 00:23:51.980, the transcript reports “hookers”
in a firefighting instruction. That stop suppresses the timed target
and “standpipe,” while the next line retains its level within 0.01 dB.
The second term's transcription needs listening confirmation before
changing the rule or suppressing ASR-only stops.

## Reproduction

Probe the same local MKVs using
`ffprobe -v error -show_format -show_streams -of json "$input"`.
Use timed subtitle packets with
`ffprobe -v error -select_streams s -read_intervals "$start%$end" -show_packets -show_data -show_entries packet=stream_index,pts_time,duration_time,data -of json "$input"`.
Compare Original, Filtered, Filtered Only, and Words by stream title.
Trim before and after the target with the same absolute playback time
on both audio tracks, starting the input seek at least 700 ms before the
comparison. Decode the front-left channel for stereo files and the
center for surround to 8 kHz PCM. Measure RMS in 10 ms blocks, and use
waveform correlation within ±150 ms to distinguish retained signal
from different audio at a similar level. Compare post-gap timing to a
source decode that preserves timestamp discontinuities. The local
audio reader did not provide audible playback to the reviewer, so the
report uses packet timings and signal measurements. No production code
or library files were changed.

## Version 38 comparison

I replayed the published v37 timing function and the v38 candidate on
the same Original and Words packets from Superman and My Stepmother is
an Alien. The table gives absolute playback seconds. Attenuation is
relative to an unmuted scratch Opus encode of the same Original channel.
The scratch encodes applied the production 128-sample frame split and
volume gate. They used the center channel for Superman and the left
channel for My Stepmother is an Alien.

| Case | v37 mute | v38 mute | Target change | Following audio change |
| --- | --- | --- | --- | --- |
| Superman, “orgies” | 2973.787–2975.987 | 2973.583–2976.964 | −58.18 dB | −0.05 dB |
| My Stepmother is an Alien, “have sex” | 3137.668–3141.069 | 3140.364–3141.944 | −75.64 dB | +0.04 dB |
| My Stepmother is an Alien, “making” onset | 5886.914–5889.748 | 5885.964–5889.444 | −191.01 dB | +0.01 dB |
| My Stepmother is an Alien, “make love” lyric | 6227.455–6229.488 | 6228.724–6232.004 | −65.91 dB | +0.06 dB |

The following measurement covers 60–300 ms after each new mute. The
two control cues at 2640.904 and 5896.164 kept their v37 mute boundaries
and reached −87.03 and −85.74 dB across the targets in scratch renders.
The timing results depend on the Words intervals and do not establish
phonetic boundaries. The Blade Runner listener-marked interval retains
its strict expected-failure test.

The allow-list uses the four patterns from the in-memory trial.
Backdraft remains open pending listening confirmation. No library
files were rewritten.

### Fletch Lives follow-up

The scratch normalization candidate stayed out of v38. An 80 ms
nonzero first timestamp produced output beginning at timestamp zero
with `first_pts=0`. Leading silence preserves signal timing in this
simple case, but changes stream onset. The local benchmark has not yet
established that this is safe for nonzero-start surround remuxes and
all mute modes. The saved file's 63 ms sync step remains open.

The production entry point also produced identical return codes,
filtered and forced subtitle cues, and audio mute expressions on the
eight common Batman, Perry Mason, and Zorro fixtures used in the prior
comparison. This fixture check captured remux arguments at the FFmpeg
boundary.

### Targeted refresh

Start with Superman (1978) and My Stepmother is an Alien (1988) at the
timing checkpoints above. Then refresh Braveheart (1995), Superman III
(1983), The Librarian Return to King Solomon's Mines (2006), and The Man
Without a Face (1993) for the allow-list changes. Use the false-positive
table for playback checkpoints. The v38 benchmark does not establish a
sync fix for Fletch Lives.

### Refreshed library verification

On January 1, 2027, all six refreshed MKVs reported v38 and hash
prefix `8d69e7af2166d2bb`. The saved Filtered audio attenuated the
timed “orgies” in Superman by 55.73 dB. In My Stepmother is an Alien,
the measured “have sex,” “making” onset, and “make love” lyric windows
were 129.43, 151.96, and 79.08 dB below Original. The four measured
windows immediately after those mutes stayed within 0.12 dB of Original.
The corresponding subtitles remained masked.

The Filtered subtitles restored all seven false-positive cues. The
measured audio on the restored chant, landmark, spatial instructions,
and contracted dialogue stayed within 0.30 dB of Original. Measurements
use the center channel for surround and left for stereo. The library
check was read-only and based on signal measurements and subtitle
packets.

## Version 39 broadcast audio timestamp repair

The profanity filter now repairs decoded audio timestamps before splitting
audio into mute frames. The same repair runs ahead of channel separation
for voice-only muting, so muted and unmuted channels share the same
timeline. It uses `aresample=async=1:min_hard_comp=0.01` without forcing a
zero start. A forward discontinuity can add silence, and repeated
timestamps can trim overlapping samples. FFmpeg cannot recover speech
from an AC-3 frame it could not decode.

I stream-copied the Fletch Lives Original AC-3 excerpt near 3340 seconds,
then ran the v38 and v39 Opus graphs from `map_opus_audio_stream` with
the production timestamp options. I compared the center channel against
an Original decode that preserved timestamp gaps. Each graph had the
same test mute at 4.9–5.2 seconds relative to the excerpt. The post-gap
measurements use clean audio starting at 5.6 seconds relative to the
excerpt and mute attenuation uses the 4.94–5.16 second interior.

| Mute mode | v38 offset | v39 offset | v38 attenuation | v39 attenuation |
| --- | --- | --- | --- | --- |
| All channels | 64 ms early | 0.0 ms | −5.0 dB | −51.4 dB |
| Voice only | 0.5 ms late | 0.0 ms | −48.0 dB | −51.4 dB |

The waveform correlation at the post-gap alignment was 0.996 for both
v39 modes. The two pre-mute comparison windows measured 0.0 ms offset.
The AC-3 decode error reproduced in all four renders. Automated PCM
checks use stereo and both surround mute modes with an 80 ms initial
offset, two forward gaps, and a repeated frame timestamp. They verify
silence in the gaps, the requested mute at its absolute time, intact
unselected channels, and preserved dialogue samples after the second gap.

After a v39 refresh of Fletch Lives, check sync around 00:55:42.7 and
the later cue targets near 01:07:52.600, 01:31:39.860, and 01:33:25.140.
The scratch remux did not rewrite the library copy.

### Refreshed Fletch Lives verification

The refreshed library MKV reports v39 and hash prefix
`b6e45757f97335ec`. On the center channel, Filtered measured 1.0 ms
behind Original both before and after the discontinuity and in three
later clean windows. Waveform correlation was at least 0.995. The
v38 copy's 64 ms change in offset was absent.

The timed “damn,” “screwed,” and “horny” windows were attenuated by
68.62, 22.16, and 107.90 dB, respectively. The sampled following
dialogue stayed within 0.01 dB of Original. The first 20 ms of
“screwed” was attenuated by only 10.1 dB and remains a listening
checkpoint. The check used the saved tracks and was read-only.
