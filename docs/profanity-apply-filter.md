# profanity-apply-filter.py

## Subtitle alignment diagnostics

When the profanity filter compares DVR captions with a word-timed transcription, it records diagnostics in the Matroska `sub_alignment_stats` tag. Inspect the format tags with:

```sh
ffprobe -v error -show_entries format_tags -of json recording.mkv
```

- `confidence` is a 0–100 score for how much original dialogue matches the transcription. Matched words contribute more when both cue boundaries have reliable timing. Music, standalone sound descriptions, and inserted speech are excluded. Use lower scores to find recordings with weak matches.
- `max_offset_jump_ms` is the largest change in the DVR-to-transcription start offset between consecutive reliable start anchors. Use higher values to find possible drift or broadcast splices. The value is `n/a` when there are fewer than two start anchors.
- `dialogue_words`, `matched_words`, `dialogue_cues`, `fully_anchored_cues`, and `start_anchors` give the counts behind those metrics. Confidence is `n/a` when there is no scorable dialogue or the filter skips timing alignment.

These are triage metrics. Confirm candidate cases against the recording before using them as test fixtures. Recordings acquire the metrics when the filter runs subtitle alignment.

