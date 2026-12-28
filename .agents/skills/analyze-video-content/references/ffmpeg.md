# Local FFmpeg review

Use a recent FFmpeg and ffprobe. Set `input` to the absolute local path, `work` to a fresh temporary directory, and `v`, `a`, and `s` to the selected absolute stream indices. Set `start` and `length` in playback seconds. Use a fresh subdirectory per window to keep filenames and timestamps paired.

## Probe and select streams

```sh
ffprobe -v error -show_format -show_streams -of json "$input"
```

Read stream types, dispositions, language, and titles. Prefer default then lowest-index eligible video or audio when no other selection rule distinguishes them. For captions, prefer full cues in the selected audio language, including sound cues when available. Use format duration for planning and verify the actual playable end if stream timings disagree or duration is unavailable.

## Extract picture and audio

```sh
ffmpeg -hide_banner -nostdin -ss "$start" -i "$input" -t "$length" \
  -map "0:$v" -an \
  -vf "trim=duration=$length,select='isnan(prev_selected_t)+gte(t-prev_selected_t,1)+gt(scene,0.30)',showinfo,scale=960:-2" \
  -fps_mode passthrough -start_number 0 "$work/frame-%06d.jpg" 2>"$work/frames.log"

ffmpeg -hide_banner -nostdin -v error -ss "$start" -i "$input" -t "$length" \
  -map "0:$a" -vn -af 'aresample=async=1:first_pts=0' -c:a pcm_s16le "$work/audio.wav"
```

Pair each numbered JPEG with its `showinfo` frame number and `pts_time` from the same run. Add the window start to the logged time. For boundary checks use a short window and remove the `select` filter to inspect every decoded frame. Listen to the WAV with a local audio reader, splitting long output into consecutive smaller windows as needed. Skip audio extraction for video-only files.

Use the same seek and source origin for both streams. Keep relative offsets, including initial audio silence. If timestamps look inconsistent, decode from the beginning and inspect logged presentation timestamps and known cue anchors before reporting.

## Inspect subtitles

For an embedded text stream, extract the full track once. Read cues overlapping each window, including cues that begin earlier.

```sh
ffmpeg -hide_banner -nostdin -v error -i "$input" -map "0:$s" -c:s srt "$work/captions.srt"
```

For a bitmap stream such as PGS or VobSub, composite it over the selected picture in a short review window. Seek on output so cues active at the window start can be decoded. Use the clean frames for picture evidence and the captioned frames for cue text. If the bitmap track fails to render, record the limitation and continue with picture and audio.

```sh
ffmpeg -hide_banner -nostdin -v error -i "$input" \
  -filter_complex "[0:$v][0:$s]overlay,fps=2[out]" -map '[out]' \
  -ss "$start" -t "$length" -start_number 0 "$work/caption-%06d.jpg"
```

Bitmap frames are sampled twice per second. Increase the frame rate in a narrow window to check short or ambiguous cues. Confirm cue timing against picture or audio. If the file starts at a nonzero timestamp, check the extracted cues against playback before applying any offset.
