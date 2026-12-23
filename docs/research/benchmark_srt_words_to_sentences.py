"""Benchmark ``srt_words_to_sentences`` on the full ``rp_s01e01`` fixture.

Standalone harness: it does not use pytest fixtures. Each repetition reloads
the word-timed SRT from disk, then times only the call to
``srt_words_to_sentences(words, "eng")`` (file loading is excluded), matching
``test_full_transcription1`` except that the comparison against the expected
subtitle and the file round-trip are not timed. Run from the repository root
with:

    UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project python \
        docs/research/benchmark_srt_words_to_sentences.py --repetitions 2

A warmup call runs first by default (``--warmup 0`` to disable) so timed
repetitions measure the cached ``LanguageTool`` rather than JVM/server
startup; ``--warmup-timings`` also reports the warmup time. Each call creates
a fresh ``LangToolSpellchecker``, so the spell-check cache under test is
exercised only by repeated words within a single call, exactly as in
production. Use ``--profile`` to run one call under ``cProfile`` and print the
top functions by cumulative and total time, ``--snapshot PATH`` to write a
deterministic snapshot of the sentences, and ``--check-hash HASH`` to fail if
the output hash differs from a previously recorded baseline.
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


def run_once(words_path: Path) -> list:
    words = pysrt.open(words_path)
    return profanity_filter.srt_words_to_sentences(words, "eng")


def snapshot_text(sentences) -> str:
    return "".join(f"{cue.start.ordinal}\t{cue.end.ordinal}\t{cue.text!r}\n" for cue in sentences)


def snapshot_hash(sentences) -> str:
    return hashlib.sha256(snapshot_text(sentences).encode("utf-8")).hexdigest()


def median(values: list[float]) -> float:
    ordered = sorted(values)
    return (
        ordered[len(ordered) // 2]
        if len(ordered) % 2
        else 0.5 * (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2])
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--words",
        type=Path,
        default=REPO_ROOT / "fixtures" / "rp_s01e01.words.srt.txt",
        help="Word-timed SRT fixture (default: rp_s01e01.words.srt.txt)",
    )
    parser.add_argument("--repetitions", type=int, default=2, help="Timed repetitions (default: 2)")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed warmup calls before timing (default: 1)")
    parser.add_argument("--profile", action="store_true", help="Also run one call under cProfile")
    parser.add_argument("--profile-top", type=int, default=25, help="Rows shown for each cProfile sort (default: 25)")
    parser.add_argument("--profile-output", type=Path, help="Write the raw cProfile stats to this .prof file")
    parser.add_argument("--snapshot", type=Path, help="Write a deterministic snapshot of the sentences")
    parser.add_argument("--check-hash", metavar="SHA256", help="Fail if the output hash differs from this value")
    parser.add_argument("--json", type=Path, help="Write timing/profile summary as JSON")
    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup must be at least 0")

    logging.disable(logging.CRITICAL)

    warmup_timings = []
    for _ in range(args.warmup):
        started = time.perf_counter()
        run_once(args.words)
        warmup_timings.append(time.perf_counter() - started)

    timings = []
    snapshots = []
    for _ in range(args.repetitions):
        started = time.perf_counter()
        sentences = run_once(args.words)
        timings.append(time.perf_counter() - started)
        snapshots.append(snapshot_text(sentences))

    if any(snapshot != snapshots[0] for snapshot in snapshots[1:]):
        print("ERROR: sentence output differed between repetitions", file=sys.stderr)
        return 1

    result = {
        "words": str(args.words),
        "warmup": args.warmup,
        "warmup_timings_s": warmup_timings,
        "repetitions": args.repetitions,
        "cue_count": len(snapshots[0].splitlines()),
        "timings_s": timings,
        "min_s": min(timings),
        "median_s": median(timings),
        "mean_s": sum(timings) / len(timings),
    }
    # Hash the snapshot text directly: the cue objects are not retained.
    result["output_sha256"] = hashlib.sha256(snapshots[0].encode("utf-8")).hexdigest()
    print(f"fixture: {args.words.name} ({result['cue_count']} cues)")
    if warmup_timings:
        print(f"warmup_timings_s={warmup_timings}")
    print(f"timings_s={timings}")
    print(f"min_s={result['min_s']:.3f} median_s={result['median_s']:.3f} mean_s={result['mean_s']:.3f}")
    print(f"output_sha256={result['output_sha256']}")

    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(snapshots[0], encoding="utf-8")
        print(f"snapshot={args.snapshot}")

    if args.check_hash and result["output_sha256"] != args.check_hash:
        print(f"ERROR: output hash {result['output_sha256']} != expected {args.check_hash}", file=sys.stderr)
        return 1

    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        try:
            sentences = run_once(args.words)
        finally:
            profiler.disable()
        if snapshot_hash(sentences) != result["output_sha256"]:
            print("ERROR: profiled run produced different output", file=sys.stderr)
            return 1
        print(f"profiled run: {len(sentences)} cues")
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
