"""Extract media fixture inputs without changing the recordings."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "dvrprocess"))

import profanity_filter
import pysrt
from common import constants, find_original_and_filtered_streams, find_streams_by_codec_and_language


def select(info, kind, codecs, language):
    original, _, _, words = find_original_and_filtered_streams(info, kind, codecs, language)
    eligible = find_streams_by_codec_and_language(info, kind, codecs, language)
    titles = (constants.TITLE_ORIGINAL, constants.TITLE_WORDS)
    for title in titles:
        if sum(stream["tags"].get("title") == title for stream in eligible) > 1:
            raise ValueError(f"Multiple {kind} streams titled {title}")
    if original and original["tags"].get("title") != constants.TITLE_ORIGINAL:
        derived = {constants.TITLE_FILTERED, constants.TITLE_FILTERED_FORCED, constants.TITLE_WORDS}
        candidates = [stream for stream in eligible if stream["tags"].get("title") not in derived]
        if len(candidates) > 1:
            raise ValueError(f"Multiple plausible original {kind} streams")
        original = next(iter(candidates), None)
    return original, words


def extract(source, stream, output):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-map", f"0:{stream['index']}", str(output)],
        check=True,
    )


def sanitized_probe(info):
    stream_fields = (
        "index",
        "codec_type",
        "codec_name",
        "channels",
        "channel_layout",
        "sample_rate",
        "width",
        "height",
        "start_time",
        "duration",
        "disposition",
    )
    tag_fields = {"title", "language", "duration"}
    format_info = info["format"]
    format_summary = {key: format_info[key] for key in ("format_name", "duration", "start_time") if key in format_info}
    format_summary["tags"] = {
        key: value for key, value in format_info.get("tags", {}).items() if key.startswith(("PFILTER_", "AUDIO2TEXT"))
    }
    return {
        "format": format_summary,
        "streams": [
            {
                **{key: stream[key] for key in stream_fields if key in stream},
                "tags": {
                    key: value
                    for key, value in stream["tags"].items()
                    if key.lower() in tag_fields or key.startswith(("PFILTER_", "AUDIO2TEXT"))
                },
            }
            for stream in info["streams"]
        ],
    }


def collect(source, destination, language):
    if destination.exists():
        raise ValueError(f"Fixture directory already exists: {destination.name}")
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source)], text=True
        )
    )
    for stream in info["streams"]:
        stream.setdefault("tags", {})
    original, words = select(info, constants.CODEC_SUBTITLE, constants.CODEC_SUBTITLE_TEXT_BASED, language)
    if not original or original["tags"].get(constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION):
        raise ValueError("No source text captions (missing, bitmap-only, or generated captions)")
    audio, _ = select(info, constants.CODEC_AUDIO, None, language)
    if not audio:
        raise ValueError("No original audio")

    with TemporaryDirectory(dir=destination.parent) as temporary:
        work = Path(temporary)
        original_path = work / f"{destination.name}-original.srt"
        words_path = work / f"{destination.name}-words.srt"
        extract(source, original, original_path)
        provenance = {"origin": "embedded"}
        if words:
            extract(source, words, words_path)
        else:
            audio_filter = "loudnorm=I=-16:TP=-1.5"
            if audio.get("channels", 0) > 2:
                audio_filter = "pan=mono|FC<FC+0.5*FL+0.5*FR," + audio_filter
            generated, notes = profanity_filter.audio_to_words_srt(info, audio, str(work), audio_filter, language)
            if not generated:
                raise ValueError("Transcription produced no Words track")
            shutil.copyfile(generated, words_path)
            provenance = {
                "origin": "transcribed",
                "version": profanity_filter.AUDIO_TO_TEXT_VERSION,
                "notes": notes,
                "audio_filter": audio_filter,
            }
        captions, timed_words = (
            pysrt.open(path, error_handling=pysrt.ERROR_RAISE) for path in (original_path, words_path)
        )
        for path, cues in ((original_path, captions), (words_path, timed_words)):
            if not cues:
                raise ValueError(f"Empty subtitle file: {path.name}")

        bundle = work / "bundle"
        bundle.mkdir()
        profanity_filter.fix_subtitle_audio_alignment(captions, timed_words, lang=language, should_add_new_events=True)
        profanity_filter.extend_subtitle_display_times(captions)
        captions.save(bundle / f"{destination.name}-combined.srt", encoding="utf-8")
        original_path.rename(bundle / original_path.name)
        words_path.rename(bundle / words_path.name)
        for name, data in (
            ("probe", sanitized_probe(info)),
            (
                "collection",
                {
                    "language": language,
                    "audio": audio["index"],
                    "original": original["index"],
                    "words": words["index"] if words else None,
                    "word_provenance": provenance,
                },
            ),
        ):
            (bundle / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        bundle.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("staging", type=Path)
    parser.add_argument("--language", default=constants.LANGUAGE_ENGLISH)
    args = parser.parse_args()
    source, staging = args.source.resolve(), args.staging.resolve()
    if not source.is_dir() or staging.is_relative_to(source):
        parser.error("Provide an input directory and a staging directory outside it")
    staging.mkdir(parents=True, exist_ok=True)
    collected = 0
    failed = False
    for recording in sorted(source.rglob("*")):
        if not recording.is_file() or recording.is_symlink():
            continue
        relative = recording.relative_to(source)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if recording.suffix.lower() not in {".mkv", ".mp4", ".mov", ".ts", ".m2ts", ".avi", ".webm", ".mpg", ".mpeg"}:
            print(f"Skipped {relative}: unsupported extension", file=sys.stderr)
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", recording.stem.lower()).strip("_")[:60] or "recording"
        digest = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:12]
        fixture_id = f"{slug}_{digest}"
        # Reserve a case while collecting so concurrent runs cannot replace it.
        lock = staging / f".{fixture_id}.lock"
        try:
            lock.mkdir()
            try:
                collect(recording, staging / fixture_id, args.language)
            finally:
                lock.rmdir()
            print(f"Collected {relative} as {fixture_id}", flush=True)
            collected += 1
        except (OSError, KeyError, ValueError, pysrt.Error, subprocess.SubprocessError, RuntimeError) as exc:
            print(f"Skipped {relative}: {exc}", file=sys.stderr)
            failed = True
    return int(failed or not collected)


if __name__ == "__main__":
    sys.exit(main())
