# DVD OCR high-contrast palette experiment

Tested 2026-12-18 with Hotel Rwanda (2004), English DVD subtitle stream 6.
Run the repository shell wrapper directly, rather than the Python filter:

```sh
ffmpeg -hide_banner -y -i "$MOVIE" -map 0:6 -c:s dvdsub "$WORK/Hotel Rwanda.vob"
./subtitle-edit "$WORK/Hotel Rwanda.vob"
```

The experimental wrapper demuxed VOB to VobSub, then replaced only palette/custom-color
settings in the generated IDX, preserving timestamp/file-position records.
It used the legacy black/white custom colors. Following this result, the
palette override and legacy IDX generator were removed; production uses
seconv's generated IDX and colors.

Earlier baseline without reapplying custom colors produced 9,378 words,
8,227 dictionary matches (88%). That temporary SRT was cleaned up, so this
is a historical comparison, not a retained reproducible baseline artifact.

The high-contrast run found 1,449 images, completed in 2m 30s, and dropped
359 images with no recognized text. Opening cues are visibly worse than
the baseline, with severe character substitutions and lost words.
Successful conversion does not establish usable OCR quality. Do not treat
this palette as a verified quality improvement for modern seconv.

Local artifacts: /private/tmp/media-hare-dvd-contrast (VOB, SUB, IDX, SRT,
and ocr.log). These are temporary local artifacts, not checked-in fixtures.
