---
name: merge-subtitle-captions
description: Produce a combined SRT from human-authored DVR captions and a word-timed Whisper SRT for the same recording. Use when reconciling subtitle timing and recovering omitted dialogue while preserving the original captions.
---

# Merge subtitle captions

Use the human-authored captions as the baseline for wording, spelling, punctuation, line breaks, speaker labels, and sound effects. Use Whisper as evidence for timing and for candidate speech missing from the original. Preserve dialogue the transcription missed. Use the requested output path or write a sibling `<recording>-combined.srt` for inputs named `<recording>-original.srt` and `<recording>-words.srt`. Keep both inputs intact.

## Align and review

1. Parse both SRTs into ordered cues. Match normalized dialogue tokens in sequence and retain their original cue and word positions. Exclude speaker labels and sound descriptions from matching while retaining them in the output. Normalize only for comparison. Prefer neighboring multiword anchors and plausible local timing when repeated phrases or contractions create ambiguous matches.
2. Review unmatched Whisper spans between nearby anchors. Add coherent speech that fills a clear gap. Insert a missing word in the existing cue where it belongs, or use a separate cue for a missing line. Check the beginning and end as well as internal gaps. Include transcribed promos and commercials from the same recording when the DVR captions omit them. Apply the same evidence standard as for episode dialogue, and keep the word timings when grouping commercial speech into readable cues. Keep the human wording where the two sources conflict. Reject artifacts such as repeated words over long silent intervals and misrecognized names. Use the audio to resolve consequential ambiguities if it is available. With subtitles alone, omit uncertain machine-only readings and report any consequential uncertainty.
3. Retime dialogue cues to the first and last reliably matched spoken words, accounting for any additions. If either edge lacks a reliable match, estimate that edge from nearby cue offsets in the same passage. Keep the original timing where evidence is weak. Preserve standalone sound cue timing unless the surrounding passage supports shifting it. Review timing conflicts in context and keep cue boundaries readable without clipping known speech.
4. After reconciling speech timing, target 300 ms per visible word, with a 1-second floor and a 4-second cap. Count space-separated tokens containing letters or digits, including speaker labels and sound descriptions. Ignore formatting tags, treat line breaks as spaces, and skip empty cues. Extend only the end, up to the next cue's start or the known recording duration for the final cue. Use partial gaps and preserve existing ends when the limit leaves no room. Verify every extension preserves the cue's start and introduces no overlap.

## Verify and deliver

Parse the final SRT. Check sequential numbering, chronological starts, positive durations, and any overlaps. Compare against the DVR to confirm that all original dialogue, speaker labels, and sound effects survive, with text changes limited to reviewed additions. Account for unmatched Whisper spans and spot-check timing at the opening, scene transitions, and closing. Report the output path, additions, and any unresolved passages. State when the result was assessed using subtitles alone.
