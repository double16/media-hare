# Video review CLI preview comparison

The baseline used the FFmpeg picture extraction in the skill reference.
Both paths used a zero-second input seek, a five-second limit, video stream
7, the same 960-pixel scale and selection filter, and JPEG output. The
input was the local *Blade Runner* (1982) Director’s Cut MKV. Probe results
were 6,999,576 ms, 117 windows, and streams 7, 1, and 4 for picture, Original
English audio, and Original English captions.

From the repository root, set `UV_CACHE_DIR="$PWD/.uv-cache"`. Run
`uv run --no-project python dvrprocess/video_content_review.py start "$input"`
and save its run path. Alternate the following baseline and CLI calls three
times, timing each call after the initial probe. Use a fresh baseline
directory each time.

```sh
ffmpeg -hide_banner -nostdin -ss 0.000 -i "$input" -t 5.000 -map 0:7 -an \
  -vf "trim=duration=5.000,select='isnan(prev_selected_t)+gte(t-prev_selected_t,1)+gt(scene,0.30)',showinfo,scale=960:-2" \
  -fps_mode passthrough -start_number 0 "$baseline/frame-%06d.jpg" 2>"$baseline/frames.log"
uv run --no-project python dvrprocess/video_content_review.py extract "$run" --preview
```

All three comparisons produced five byte-identical frame pairs with matching
playback timestamps at 33, 1051, 2052, 3087, and 4088 ms. Warm-run wall times
were 0.075–0.095 s for FFmpeg and 0.138–0.157 s for the CLI. The CLI adds
process startup and verification overhead. It consolidates a normal review
window into one shell call and writes a reusable timestamp index. The measured
preview does not establish a full-review speedup.

The synthetic integration fixture checks the end of a 241-second recording
and a caption that crosses the minute boundary. The preview benchmark checks
picture parity on the mounted file. It does not assess audio interpretation,
caption sync, or advisory ratings.

A separate CLI extraction of 00:05:00–00:06:00 on the mounted file
produced 62 timestamped frames, a 60-second Original English WAV, and a
caption excerpt from the cached full Original English track. The first
full caption scan on the mounted file was substantially slower than the
preview. Later windows reuse that scan.

OpenCode with the configured local oMLX Gemma 12B model recorded successful
foreground shell calls for the probe and five-second preview on the same
file. The 60-second extraction was verified directly through the CLI.

## Evidence grounding regression

The failed OpenCode and oMLX Gemma 12B run produced 118 extraction folders
including its preview and 117 audio windows. Its tool trace returned text
only. Two saved review records claimed inspection, both with empty findings,
and the final prose listed six findings absent from those records. Running
the new `report RUN` command on that same directory produced zero rows and
marked the entire 01:56:39.576 runtime unreviewed in all three modalities.

For a model-side comparison, extract windows 3, 7, 72, 86, and 93 of the same
file. Inspect labeled pages nearest 00:03:35, 00:07:34, 01:11:55–01:12:09,
01:26:05, and 01:33:19 respectively. Check the opening cityscape as a
negative control and the interview shooting, coercive encounter, Tyrell
attack, and Pris fight as positive controls. Check actual image delivery in
tool results and record each finding with a source timestamp and frame ID.

The OpenCode read-tool test returned five JPEG file results to the same
configured model. Gemma omitted the original shootout claim, but labeled
the cityscape as a concert and did not correctly identify any of the four
positive controls. It also returned incorrect frame IDs or timestamps.
Image delivery therefore passed and scene interpretation failed. Keep
Gemma's full-film acceptance open. The renderer can reject a mismatched
reference, but a valid reference does not guarantee a correct interpretation.

A follow-up with only the interview-shooting page attached to OpenCode
also failed. Gemma described classroom surveillance footage and did not
identify the shooting. Reducing the test from five pages to one did not
resolve that miss. Audio interpretation and caption-to-audio sync were
outside this reproduction.
