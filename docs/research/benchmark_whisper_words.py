"""Benchmark single-pass Whisper Words on reviewed recordings."""

import argparse
import gc
import json
import math
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path

import pysrt
import torch
import whisper

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "dvrprocess"))

import profanity_filter as pf

EPISODES = {"09": "The Battle", "17": "When the Bough Breaks", "26": "The Neutral Zone"}
CONFIGS = {
    "baseline": ("normalized", True),
    "context-off": ("normalized", False),
    "plain-mono": ("plain", True),
    "combined": ("plain", False),
    "silence-threshold": ("normalized", True),
    "surround-baseline": ("surround-baseline", True),
    "center-weighted": ("center-weighted", True),
}
NORMALIZE = "loudnorm=I=-16:TP=-1.5"
FIXTURES = REPO_ROOT / "fixtures" / "subtitle_alignment"


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def source(recording, expected_channels):
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(recording)]
        )
    )
    (audio,) = (
        stream
        for stream in probe["streams"]
        if stream["codec_type"] == "audio" and stream.get("tags", {}).get("title") == "Original"
    )
    if audio["channels"] != expected_channels or (
        expected_channels == 6 and audio.get("channel_layout") not in ("5.1", "5.1(side)")
    ):
        raise ValueError(f"Unexpected Original audio layout in {recording}: {audio}")
    return audio, probe


def extraction_filter(mix):
    # WAV has no start timestamp. Pad the onset and replace gaps from dropped audio frames.
    audio_filter = "aresample=async=1:min_hard_comp=0.02:first_pts=0"
    if mix in ("surround-baseline", "center-weighted"):
        front_weight = 0.5 if mix == "surround-baseline" else 0.25
        audio_filter += f",pan=mono|FC<FC+{front_weight}*FL+{front_weight}*FR"
    if mix != "plain":
        audio_filter += f",{NORMALIZE}"
    return audio_filter


def extract_audio(recording, stream_index, output, audio_filter):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-copyts",
        "-i",
        str(recording),
        "-map",
        f"0:{stream_index}",
        "-ar",
        "48000",
        "-ac",
        "1",
    ]
    pending = output.with_suffix(".tmp.wav")
    subprocess.run([*command, "-af", audio_filter, str(pending)], check=True)
    pending.replace(output)


def write_words(path, raw_words):
    words = pysrt.SubRipFile(
        pysrt.SubRipItem(
            index=index,
            start=pysrt.SubRipTime(seconds=word["start"]),
            end=pysrt.SubRipTime(seconds=word["end"]),
            text=word["word"].strip(),
        )
        for index, word in enumerate(raw_words, 1)
    )
    pending = path.with_suffix(".tmp")
    words.save(pending, encoding="utf-8")
    pending.replace(path)


def generate(args):
    torch.set_num_threads(args.threads)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple Metal is unavailable")

    metadata = {
        "model": "medium",
        "device": args.device,
        "threads": args.threads,
        "whisper": whisper.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
    }
    manifest = args.output / "environment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Use a new output directory when the benchmark environment changes")
    save_json(manifest, metadata)
    options = dict(language="en", fp16=False, word_timestamps=True, beam_size=5, patience=2.5, verbose=False)
    model = None
    for episode in args.episodes:
        if episode == "surround":
            recording = args.surround_recording
            stream, media = source(recording, 6)
        else:
            (recording,) = args.season.glob(f"*S01E{episode} - {EPISODES[episode]}.mkv")
            stream, media = source(recording, 2)
        file_stat = recording.stat()
        save_json(args.output / f"{episode}.media.json", media)
        for config in args.configs:
            mix, context = CONFIGS[config]
            label = args.output / f"{episode}-{config}"
            raw_path = label.with_suffix(".words.json")
            words_path = label.with_suffix(".words.srt")
            run_options = dict(options, condition_on_previous_text=context)
            if config == "silence-threshold":
                run_options["hallucination_silence_threshold"] = args.silence_threshold
            audio_filter = extraction_filter(mix)
            provenance = {
                "recording": str(recording.resolve()),
                "stream": stream["index"],
                "size": file_stat.st_size,
                "mtime_ns": file_stat.st_mtime_ns,
                "duration": float(media["format"]["duration"]),
                "mix": mix,
                "audio_filter": audio_filter,
                "options": run_options,
            }
            if raw_path.exists():
                raw = json.loads(raw_path.read_text())
                if raw["source"] != provenance:
                    raise ValueError(f"Input or settings changed for {label.name}")
                if not words_path.exists():
                    write_words(words_path, raw["words"])
                continue
            wav = args.output / f"{episode}-{mix}.wav"
            wav_manifest = wav.with_suffix(".json")
            wav_source = {key: value for key, value in provenance.items() if key != "options"}
            if not wav.exists() or not wav_manifest.exists() or json.loads(wav_manifest.read_text()) != wav_source:
                extract_audio(recording, stream["index"], wav, audio_filter)
                save_json(wav_manifest, wav_source)
            if model is None:
                model = (
                    pf.load_whisper_model("medium")
                    if args.device == "mps"
                    else whisper.load_model("medium", device=args.device)
                )
            print(f"Transcribing {label.name}", flush=True)
            started = time.monotonic()
            result = model.transcribe(str(wav), **run_options)
            runtime = time.monotonic() - started
            words = [word for segment in result["segments"] for word in segment.get("words", [])]
            save_json(raw_path, {"source": provenance, "seconds": runtime, "words": words})
            write_words(words_path, words)
            print(f"Finished {label.name} in {runtime:.1f} seconds ({len(words)} words)", flush=True)
            if args.device == "mps":
                # Release the model and cached allocations before another full recording.
                model = None
                gc.collect()
                torch.mps.empty_cache()


def tokens(text):
    # Match the Combined fixture comparison in test_subtitle_alignment.py.
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*|♪", text.casefold().replace("’", "'"))


def differences(reference, actual):
    def flatten(cues):
        return [(word, cue.start.ordinal) for cue in cues for word in tokens(cue.text)]

    expected = flatten(reference)
    observed = flatten(actual)
    matcher = SequenceMatcher(None, [word for word, _ in expected], [word for word, _ in observed], autojunk=False)
    return [
        {"operation": operation, "expected": expected[left:right], "actual": observed[start:end]}
        for operation, left, right, start, end in matcher.get_opcodes()
        if operation != "equal"
    ]


def timing_differences(reference, actual):
    by_text = defaultdict(list)
    for cue in actual:
        by_text[tuple(tokens(cue.text))].append(cue)
    changes = []
    for cue in reference:
        matches = by_text.get(tuple(tokens(cue.text)))
        if not matches:
            continue
        closest = min(matches, key=lambda match: abs(match.start.ordinal - cue.start.ordinal))
        start_error = closest.start.ordinal - cue.start.ordinal
        end_error = closest.end.ordinal - cue.end.ordinal
        if max(abs(start_error), abs(end_error)) > 400:
            changes.append(
                {
                    "text": cue.text,
                    "reference_start_ms": cue.start.ordinal,
                    "start_error_ms": start_error,
                    "end_error_ms": end_error,
                }
            )
    return changes


def in_window(cues, start, end, *, onset_only=False):
    return [
        cue
        for cue in cues
        if cue.start.ordinal < end
        and (cue.start.ordinal >= start if onset_only else cue.end.ordinal > start or cue.start.ordinal >= start)
    ]


def cue_rows(cues):
    return [[cue.start.ordinal, cue.end.ordinal, cue.text] for cue in cues]


def reviewed_windows(episode, raw_words, words, captions, reference, mutes):
    if episode == "17":
        checks = {}
        for label, start, end, false_phrase in (
            ("promo", 309_820, 326_120, None),
            ("ad-lead-in", 970_000, 981_000, "hello"),
            ("late-repeat", 1_536_000, 1_572_000, "that's why i've got to keep them talking"),
            ("promo-lead-in", 2_918_000, 2_924_000, "the well"),
            ("closing-fragment", 3_595_000, 3_603_000, "thank you"),
        ):
            actual = in_window(captions, start, end, onset_only=True)
            expected = in_window(reference, start, end, onset_only=True)
            delta = differences(expected, actual)
            # The earlier occurrence of the 26:05 line is genuine.
            raw_window = in_window(words, 1_564_000 if label == "late-repeat" else start, end)
            raw_text = " ".join(word for cue in raw_window for word in tokens(cue.text))
            checks[label] = {
                "words": cue_rows(raw_window),
                "known_false_phrase_in_words": (f" {false_phrase} " in f" {raw_text} " if false_phrase else None),
                "cues": cue_rows(actual),
                "reference": cue_rows(expected),
                "differences": delta,
                "matches_review": not delta,
            }
            if label == "promo":
                checks[label]["survives"] = bool(actual) and not delta and actual[-1].end.ordinal <= end
        return checks

    if episode == "09":
        measured_start, measured_end, following = 1_306_661.563, 1_307_283.939, 1_309_208
    else:
        measured_start, measured_end, following = 2_126_251.452, 2_126_864.587, 2_130_613
    # Round outward for the integer millisecond mute coverage check.
    start, end = math.floor(measured_start), math.ceil(measured_end)
    # Include the early DVR cue and any Whisper detections near the measured speech.
    window_start = start - 3500
    hits = [
        dict(
            word,
            start_error_ms=round(word["start"] * 1000 - measured_start, 3),
            end_error_ms=round(word["end"] * 1000 - measured_end, 3),
        )
        for word in raw_words
        if tokens(word["word"]) == ["damn"] and window_start <= word["start"] * 1000 < following
    ]
    spans = [span for span in mutes if span[0] < following and span[1] > window_start]
    passed = any(left <= start and end <= right for left, right in spans) and all(
        right <= following if episode == "09" else right < following and right - left <= 1500 for left, right in spans
    )
    checks = {
        "damn": {
            "measured_word_ms": [measured_start, measured_end],
            "words": hits,
            "mute_passes": passed,
            "mute_spans_ms": spans,
            "cues": cue_rows(in_window(captions, window_start, following)),
        }
    }
    if episode == "26":
        silent_words = in_window(words, 660_000, 695_000)
        silent_cues = in_window(captions, 660_000, 695_000)
        checks["silence"] = {
            "overlapping_word_count": len(silent_words),
            "word_onset_count": sum(word.start.ordinal >= 660_000 for word in silent_words),
            "words": cue_rows(silent_words),
            "cues": cue_rows(silent_cues),
            "dialogue_free": not silent_cues,
        }
    return checks


def replay(args):
    filter_lists = pf.load_censor_list(), pf.load_stop_list(), pf.load_allow_list()
    for episode in args.episodes:
        if episode == "surround":
            original_path = args.surround_original
            reference_path = args.dialogue_reference
        else:
            name = f"st_tng_s01e{episode}"
            fixture = FIXTURES / name
            original_path = fixture / f"{name}-original.srt"
            reference_path = fixture / f"{name}-combined.srt"
        reference = pysrt.open(reference_path, encoding="utf-8")
        metadata_path = args.output / f"{episode}.media.json"
        input_info = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
        for config in args.configs:
            label = args.output / f"{episode}-{config}"
            raw = json.loads(label.with_suffix(".words.json").read_text(encoding="utf-8"))
            words_path = label.with_suffix(".words.srt")
            if not words_path.exists():
                write_words(words_path, raw["words"])
            words = pysrt.open(words_path, encoding="utf-8")
            captions = pysrt.open(original_path, encoding="utf-8")
            timeline = pf.CensorWordTimeline(words, "eng")
            projected = {}
            if words:
                pf.fix_subtitle_audio_alignment(
                    captions, words, lang="eng", input_info=input_info, projected_speech=projected
                )
            duration = int(raw["source"]["duration"] * 1000)
            filtered = deepcopy(captions)
            spans = []
            padded_spans = []
            changes = []
            for cue, masked in zip(captions, filtered):
                masked.text, _, ranges = pf._filter_text(*filter_lists, cue.text)
                if masked.text != cue.text:
                    match_args = (cue.text, ranges, cue.start.ordinal, cue.end.ordinal, projected.get(id(cue)))
                    if args.matched_padding_ms:
                        baseline = timeline.mute_spans(*match_args, matched_padding_ms=0)
                        spans.extend(baseline)
                        padded = timeline.mute_spans(*match_args, matched_padding_ms=args.matched_padding_ms)
                        padded = [
                            (start, max(old_end, min(end, duration)))
                            for (start, end), (_, old_end) in zip(padded, baseline, strict=True)
                        ]
                        padded_spans.extend(padded)
                        if baseline != padded:
                            changes.append({"cue": cue_rows([cue])[0], "before_ms": baseline, "after_ms": padded})
                    else:
                        spans.extend(timeline.mute_spans(*match_args))
            if args.matched_padding_ms:
                save_json(
                    label.with_suffix(f".padding-{args.matched_padding_ms}ms.json"),
                    {
                        "reviewed_before": reviewed_windows(episode, raw["words"], words, captions, reference, spans),
                        "reviewed_after": reviewed_windows(
                            episode, raw["words"], words, captions, reference, padded_spans
                        ),
                        "before_ms": spans,
                        "after_ms": padded_spans,
                        "changed_cues": changes,
                    },
                )
                print(f"Compared {label.name}: {len(changes)} changed cues", flush=True)
                continue
            word_counts = [pf.subtitle_display_word_count(cue.text) for cue in captions]
            pf.extend_subtitle_display_times(captions, word_counts, duration)
            pf.extend_subtitle_display_times(filtered, word_counts, duration)
            captions.save(label.with_suffix(".aligned.srt"), encoding="utf-8")
            filtered.save(label.with_suffix(".filtered.srt"), encoding="utf-8")
            durations = [round(word["end"] - word["start"], 6) for word in raw["words"]]
            if episode == "surround":
                reviewed = []
                for cue in reference:
                    start, end = cue.start.ordinal, cue.end.ordinal
                    raw_window = in_window(words, start, end)
                    aligned_window = in_window(captions, start, end)
                    reviewed.append(
                        {
                            "reference": cue_rows([cue]),
                            "words": cue_rows(raw_window),
                            "cues": cue_rows(aligned_window),
                            "word_differences": differences([cue], raw_window),
                            "nearby_mutes_ms": [span for span in spans if span[0] < end and span[1] > start],
                        }
                    )
                comparison = None
            else:
                reviewed = reviewed_windows(episode, raw["words"], words, captions, reference, spans)
                comparison = differences(reference, captions)
            save_json(
                label.with_suffix(".score.json"),
                {
                    "transcription_seconds": raw["seconds"],
                    "word_count": len(words),
                    "words_at_most_20ms": sum(length <= 0.020 for length in durations),
                    "words_over_10s": sum(length > 10 for length in durations),
                    "reviewed": reviewed,
                    "mute_spans_ms": spans,
                    "combined_differences": comparison,
                    "raw_words_combined_differences": differences(reference, words) if episode != "surround" else None,
                    "combined_timing_differences_over_400ms": (
                        timing_differences(reference, captions) if episode != "surround" else None
                    ),
                },
            )
            print(f"Scored {label.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "The default stereo matrix is baseline, context-off, and plain-mono. "
            "Use --configs combined for the interaction check and --replay-only to score saved Words."
        ),
    )
    parser.add_argument("output", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--season", type=Path)
    inputs.add_argument("--surround-recording", type=Path)
    parser.add_argument("--surround-original", type=Path, help="Full Original captions for the surround replay")
    parser.add_argument("--dialogue-reference", type=Path, help="Reviewed surround dialogue excerpts as SRT")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--episodes", nargs="+", choices=EPISODES, default=list(EPISODES))
    parser.add_argument("--configs", nargs="+", choices=CONFIGS)
    parser.add_argument("--silence-threshold", type=float)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument(
        "--matched-padding-ms", type=int, default=0, help="Compare matched mute padding in a stereo replay"
    )
    args = parser.parse_args()
    if args.matched_padding_ms < 0 or (args.matched_padding_ms and (not args.replay_only or args.surround_recording)):
        parser.error("matched padding requires a nonnegative value and stereo --replay-only")
    surround_configs = ("surround-baseline", "center-weighted")
    if args.surround_recording:
        if args.surround_original is None or args.dialogue_reference is None:
            parser.error("surround replay requires --surround-original and --dialogue-reference")
        args.episodes = ["surround"]
        args.configs = args.configs or surround_configs
        if any(config not in surround_configs for config in args.configs):
            parser.error("select surround configurations for the 5.1 recording")
    else:
        args.configs = args.configs or list(CONFIGS)[:3]
        if any(config in surround_configs for config in args.configs):
            parser.error("surround configurations require --surround-recording")
        if not args.replay_only and args.season is None:
            parser.error("--season is required for stereo generation")
    if (
        "silence-threshold" in args.configs
        and not args.replay_only
        and not (args.silence_threshold is not None and args.silence_threshold > 0)
    ):
        parser.error("silence-threshold requires a positive --silence-threshold in seconds")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.replay_only:
        generate(args)
    replay(args)


if __name__ == "__main__":
    main()
