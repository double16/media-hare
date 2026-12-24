"""Benchmark ``fix_subtitle_audio_alignment`` on a full-episode fixture.

Standalone harness: it does not use pytest fixtures. Each repetition reloads
both SRT files from disk so the in-place alignment starts from the same input,
then times only the call to ``fix_subtitle_audio_alignment`` (file loading is
excluded). Run from the repository root with:

    UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project python \
        docs/research/benchmark_fix_subtitle_audio_alignment.py --repetitions 3

Use ``--profile`` to run one call under ``cProfile`` and print the top
functions by cumulative and total time. Use ``--snapshot PATH`` to write a
deterministic text snapshot of the aligned output and ``--check-hash HASH``
to fail if the output hash differs from a previously recorded baseline.
"""

import argparse
import cProfile
import hashlib
import io
import json
import logging
import os
import pstats
import sys
import time
from pathlib import Path

import pysrt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "dvrprocess"))
# profanity_filter loads media-hare.defaults.ini relative to the working
# directory, as pytest does when run from dvrprocess/.
os.chdir(REPO_ROOT / "dvrprocess")

import profanity_filter


def load_inputs(original_path: Path, words_path: Path):
    return pysrt.open(original_path), pysrt.open(words_path)


def run_once(original_path: Path, words_path: Path, *, should_add_new_events: bool) -> tuple[bool, str, list]:
    original, words = load_inputs(original_path, words_path)
    changed, stats = profanity_filter.fix_subtitle_audio_alignment(
        original, words, should_add_new_events=should_add_new_events
    )
    snapshot = [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in original]
    return changed, stats, snapshot


def snapshot_text(snapshot) -> str:
    return "".join(f"{start}\t{end}\t{ text!r}\n" for start, end, text in snapshot)


def snapshot_hash(snapshot) -> str:
    return hashlib.sha256(snapshot_text(snapshot).encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original",
        type=Path,
        default=REPO_ROOT / "fixtures" / "men-in-black-original.srt",
        help="Original SRT fixture (default: men-in-black-original.srt)",
    )
    parser.add_argument(
        "--words",
        type=Path,
        default=REPO_ROOT / "fixtures" / "men-in-black-words.srt",
        help="Word-timed SRT fixture (default: men-in-black-words.srt)",
    )
    parser.add_argument("--repetitions", type=int, default=3, help="Timed repetitions (default: 3)")
    parser.add_argument(
        "--should-add-new-events",
        action="store_true",
        help="Pass should_add_new_events=True (default: False, matching test_meninblack)",
    )
    parser.add_argument("--profile", action="store_true", help="Also run one call under cProfile")
    parser.add_argument("--profile-top", type=int, default=25, help="Rows shown for each cProfile sort (default: 25)")
    parser.add_argument("--profile-output", type=Path, help="Write the raw cProfile stats to this .prof file")
    parser.add_argument("--snapshot", type=Path, help="Write a deterministic snapshot of the aligned output")
    parser.add_argument("--check-hash", metavar="SHA256", help="Fail if the output hash differs from this value")
    parser.add_argument("--json", type=Path, help="Write timing/profile summary as JSON")
    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    logging.disable(logging.CRITICAL)

    timings = []
    snapshots = []
    first_changed = first_stats = None
    for _ in range(args.repetitions):
        started = time.perf_counter()
        changed, stats, snapshot = run_once(args.original, args.words, should_add_new_events=args.should_add_new_events)
        timings.append(time.perf_counter() - started)
        snapshots.append(snapshot)
        if first_changed is None:
            first_changed, first_stats = changed, stats

    if any(snapshot != snapshots[0] for snapshot in snapshots[1:]):
        print("ERROR: aligned output differed between repetitions", file=sys.stderr)
        return 1

    result = {
        "original": str(args.original),
        "words": str(args.words),
        "should_add_new_events": args.should_add_new_events,
        "repetitions": args.repetitions,
        "changed": first_changed,
        "stats": first_stats,
        "cue_count": len(snapshots[0]),
        "output_sha256": snapshot_hash(snapshots[0]),
        "timings_s": timings,
        "min_s": min(timings),
        "median_s": sorted(timings)[len(timings) // 2]
        if len(timings) % 2
        else 0.5 * (sorted(timings)[len(timings) // 2 - 1] + sorted(timings)[len(timings) // 2]),
        "mean_s": sum(timings) / len(timings),
    }
    print(f"fixture: {args.original.name} + {args.words.name} ({len(snapshots[0])} cues)")
    print(f"changed={first_changed} stats={first_stats}")
    print(f"timings_s={timings}")
    print(f"min_s={result['min_s']:.3f} median_s={result['median_s']:.3f} mean_s={result['mean_s']:.3f}")
    print(f"output_sha256={result['output_sha256']}")

    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(snapshot_text(snapshots[0]), encoding="utf-8")
        print(f"snapshot={args.snapshot}")

    if args.check_hash and result["output_sha256"] != args.check_hash:
        print(f"ERROR: output hash {result['output_sha256']} != expected {args.check_hash}", file=sys.stderr)
        return 1

    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        try:
            changed, stats, snapshot = run_once(
                args.original, args.words, should_add_new_events=args.should_add_new_events
            )
        finally:
            profiler.disable()
        if snapshot_hash(snapshot) != result["output_sha256"]:
            print("ERROR: profiled run produced different output", file=sys.stderr)
            return 1
        print(f"profiled run: changed={changed} stats={stats}")
        if args.profile_output:
            profiler.dump_stats(str(args.profile_output))
            print(f"profile_output={args.profile_output}")
        for sort_key in ("tottime", "cumulative"):
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).sort_stats(sort_key).print_stats(args.profile_top)
            print(f"--- cProfile sorted by {sort_key} (top {args.profile_top}) ---")
            print(stream.getvalue(), end="")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"json={args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
