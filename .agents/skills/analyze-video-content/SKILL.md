---
name: analyze-video-content
description: Review a local video for violence and sexual content using picture, audio, and subtitles. Use for timestamped content advisories, scene-level severity ratings, and whole-recording screenings of MKV, MP4, or other FFmpeg-readable files.
---

# Analyze video content

Review the selected file locally with FFmpeg and ffprobe. Read [the FFmpeg reference](references/ffmpeg.md) for stream selection and extraction. Work in a temporary directory, preserve the source, and remove extracts after verification. Use local frame and audio readers available in the session. Keep media and extracts out of upload or remote analysis tools.

Use the active agent's model for the review by default. Use another model only
if the user explicitly requests it and it can follow the local-media
requirements above.

## Start and resume

Call the host shell now and run the CLI in the foreground from the repository root.
Pass the exact source path as a quoted argument. Use `--language eng` when English
is requested or `--captions PATH` for an explicitly supplied SRT. Use the run path
returned by `start`. Report a start only after the preview returns verified frames
and a timestamp index. Report actual tool errors when a step is blocked.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv run --no-project python dvrprocess/video_content_review.py start "$input"
uv run --no-project python dvrprocess/video_content_review.py extract "$run" --preview
uv run --no-project python dvrprocess/video_content_review.py status "$run"
uv run --no-project python dvrprocess/video_content_review.py extract "$run" --window 0
```

For each window, read its packet JSON. Use the local image reader to open each
distinct contact-sheet path in the packet. The labels show frame IDs and source playback times.
Read the caption excerpt and use the numbered cue IDs in the packet. Before claiming audio
coverage, use a local audio reader and check that you actually received audible dialogue against
an early caption. Paths, command output, and extracted files do not establish inspection. If a
reader fails, leave that modality unreviewed. Do not batch-record uninspected windows.

Save the review JSON to a local file, then call the shell.

```sh
uv run --no-project python dvrprocess/video_content_review.py record "$run" --window INDEX --json-file "$review_json"
uv run --no-project python dvrprocess/video_content_review.py report "$run"
```

Use the exact packet path and IDs actually inspected. Give each observation a range within the
current window, a category of `Violence` or `Sexual content`, a level of `low`, `medium`, or `high`,
a specific reason, and at least one evidence ID whose time overlaps that range. For events
spanning windows, use the same reason, category, and level in both records when supported.

```json
{
  "packet": "/actual/extraction/packet.json",
  "inspected": ["frame-000000"],
  "reviewed": {"picture": [[0, 1000]], "audio": [], "captions": []},
  "observations": [],
  "rechecks": []
}
```

Process one window at a time. Resume with `status` in a fresh context after up to four windows
or sooner if media fills the context. The final advisory must come from `report`. Never add
rows from memory or infer coverage from extraction. Use the reference for optional denser
boundary checks and bitmap or sidecar workflows. Keep validated records and their packet JSON
when removing media extracts, and retain the run directory if interrupted.

## Review the timeline

1. Probe the file and select the primary moving-picture stream and main soundtrack. Prefer the requested language when provided and the original audio when the recording contains Original and Filtered tracks. Exclude attached pictures and commentary. Report the chosen tracks when alternatives matter.
2. Read timed captions from explicitly supplied subtitles, a full matching embedded track, or a matching local sidecar, in that order. Inspect bitmap captions rendered over their source picture. Check sync against dialogue near the beginning and later in the recording. Forced-only or misaligned captions provide limited evidence.
3. Cover the entire playback timeline in consecutive chunks of up to 60 seconds. Inspect frames roughly once per second plus frames at detected cuts. Listen to the full soundtrack in each chunk and read all overlapping cues. Break output into smaller pages when needed. Track each modality and interval actually inspected. If a reader or track is unavailable, continue with usable evidence and disclose the gap.
4. Recheck candidate scenes and their boundaries in shorter windows with denser frames, nearby audio, and surrounding captions. Include adjacent chunks when an event crosses a boundary. Use source playback time for all findings. A clear event may be supported by one modality. Describe dialogue as a reference and off-screen sound as audible evidence. Use converging evidence to resolve ambiguity and leave uncertain interpretations qualified.

## Apply the rubric

| Level | Violence | Sexual content |
|---|---|---|
| none | No qualifying evidence found in the reviewed material | No qualifying evidence found in the reviewed material |
| low | Mild threats, slapstick, or brief non-graphic aggression | Mild innuendo or brief sexual references |
| medium | Clear assaults, sustained threats, or visible non-graphic injury | Strong sexual dialogue, implied sexual activity, or sexualized nudity |
| high | Graphic injury, gore, torture, or sustained brutal violence | Explicitly depicted sexual activity or sexual violence |

Use context to distinguish ordinary affection and nonsexual nudity from sexual content. Rate each category independently. A single scene can qualify in both categories. Consider depiction, intensity, and duration. Keep reasons brief and non-graphic.

## Report

Open with the overall violence and sexual-content ratings. Use the highest supported interval rating for each category when coverage supports an overall assessment. With incomplete coverage, state the highest observed level as a lower bound if one was confirmed and leave the overall rating unassigned when the evidence cannot support it. Reserve `none` for a completed assessment with adequate evidence.

List qualifying intervals chronologically in a Markdown table with **Playback range**, **Category**, **Level**, and **Brief reason**. Use `HH:MM:SS.mmm–HH:MM:SS.mmm`, mark estimated boundaries as approximate, and keep intervals within the source duration. Merge contiguous findings about the same event at the same category and level. Omit neutral intervals.

Summarize coverage in one note. Include the timeline reviewed, frame sampling, and any absent, unreadable, or unreviewed modalities or ranges. Sampled picture review can miss brief events between frames.
