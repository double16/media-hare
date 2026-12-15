# Perry Mason Season 05 mute comparison

Compared all nine Season 05 recordings with a `Filtered` audio stream. The baseline was filter version 29 at commit `c2fe38eb2950d7a2bb60488b61f8f20a6146bf91`. The candidate was filter version 30 with whole-dollar matching. Both versions used the same extracted Original and Words SRTs, stream metadata, and filter lists.

Each recording produced one masked cue under both versions. Only S05E07 changed. The mute shrank from 1,720 ms to 120 ms. The masked subtitle text and stop-list decisions matched across all nine recordings.

| Episode | Version 29 interval in ms | Version 30 interval in ms |
| --- | ---: | ---: |
| S05E04 | 474770–476656 | 474770–476656 |
| S05E06 | 1804340–1805700 | 1804340–1805700 |
| S05E07 | 264060–265780 | 264420–264540 |
| S05E10 | 1726866–1728098 | 1726866–1728098 |
| S05E12 | 2146020–2147753 | 2146020–2147753 |
| S05E19 | 885187–886353 | 885187–886353 |
| S05E21 | 1975940–1976220 | 1975940–1976220 |
| S05E29 | 993380–993700 | 993380–993700 |
| S05E30 | 103159–105960 | 103159–105960 |

## Audio check

Decoded the S05E07 Original stereo audio starting at 263 seconds and applied the candidate volume filter using 128-sample frames. The Words track places “darn” at 264.420–264.540 s. The check used PCM samples inside the word intervals to leave room for transcription and filter-frame boundaries.

| Speech | Checked window in seconds | Original peak (signed 16-bit magnitude) | Candidate peak |
| --- | ---: | ---: | ---: |
| “you’re” | 264.230–264.400 | 6251 | 6251 |
| “darn” | 264.430–264.530 | 5988 | 0 |
| “right” | 264.550–264.710 | 4955 | 4955 |

The adjacent PCM samples were identical before and after applying the filter. Every candidate sample in the checked target window was zero. The check covers this stereo excerpt with these word timings and measures PCM before encoding.

## Reproduce

Use the media fixture collector to stage the season. From the repository root, with its Python environment installed:

```sh
cd dvrprocess
../.venv/bin/python ../docs/research/compare_mute_intervals.py \
  "/path/to/staged-season" --baseline c2fe38eb2950d7a2bb60488b61f8f20a6146bf91
```

The harness emits JSON with each version’s cue text after masking, stop decisions, and mute intervals. It selects staged recordings with a Filtered audio stream and exercises the text-subtitle alignment and mute computation in both versions. The comparison uses the current checkout’s configuration and dependencies for both versions.

## Hotel Rwanda 5.1 cross-check

Ran the same version 29 versus version 30 comparison on Hotel Rwanda (2004), using its Original captions and embedded Words track. Both versions produced the same 29 masked cues and 29 mute intervals. The comparison replays those inputs through the two versions. The file's existing Filtered track was produced by version 12.

For a channel-level check, used the shared 387.655–388.885 s mute on the Original AC-3 5.1(side) track. Ran the production audio filter graph in both mute modes and examined decoded PCM before Opus encoding. The window from 387.665 to 388.875 s contained 58,080 frames at 48 kHz.

- All-channel mode produced zero samples on all six channels during the checked window. Five source channels carried signal. The LFE source was already silent in that window.
- Voice-only mode produced zero samples on the front left, right, and center channels. The other channels matched the source samples after mapping the surrounds from side to back.
- For both modes, all samples outside the mute and its 10 ms boundary margins matched the source in the checked excerpt.

Stage the film separately and pass that staging directory to the same comparison command to reproduce the cue and interval results.
