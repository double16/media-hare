"""Compare SRT-based profanity mute intervals from staged media fixture inputs."""

import argparse
import json
import subprocess
import sys
import types
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dvrprocess"))

import profanity_filter
import pysrt


def load_baseline(revision):
    filename = "dvrprocess/profanity_filter.py"
    source = subprocess.check_output(["git", "show", f"{revision}:{filename}"], cwd=ROOT)
    baseline = types.ModuleType("mute_baseline")
    baseline.__file__ = str(ROOT / filename)
    sys.modules[baseline.__name__] = baseline
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)
    return baseline


def mute_intervals(module, original, words, probe, filename):
    captions = deepcopy(original)
    projection = {}
    aligned, _ = module.fix_subtitle_audio_alignment(
        captions,
        deepcopy(words),
        lang="eng",
        filename=filename,
        input_info=deepcopy(probe),
        projected_speech=projection,
    )
    if not aligned:
        captions = original
    rules = module.load_censor_list(), module.load_stop_list(), module.load_allow_list()
    timeline = module.CensorWordTimeline(words, "eng")
    results = []
    for cue in captions:
        masked, stopped, ranges = module._filter_text(*rules, cue.text)
        if masked == cue.text:
            continue
        start, end = cue.start.ordinal, cue.end.ordinal
        results.append(
            {
                "cue_ms": [start, end],
                "masked": masked,
                "stopped": stopped,
                "mute_ms": timeline.mute_spans(cue.text, ranges, start, end, projection.get(id(cue))),
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    parser.add_argument("--baseline", required=True, help="Trusted local Git revision")
    args = parser.parse_args()
    baseline = load_baseline(args.baseline)
    results = []
    for case in sorted(args.staging.iterdir()):
        probe_path = case / "probe.json"
        if not probe_path.is_file():
            continue
        probe = json.loads(probe_path.read_text())
        if not any(
            stream["codec_type"] == "audio" and stream["tags"].get("title") == "Filtered" for stream in probe["streams"]
        ):
            continue
        originals = list(case.glob("*-original.srt"))
        words = list(case.glob("*-words.srt"))
        (original_path,) = originals
        (words_path,) = words
        original, timed_words = pysrt.open(original_path), pysrt.open(words_path)
        old = mute_intervals(baseline, original, timed_words, probe, case.name)
        new = mute_intervals(profanity_filter, original, timed_words, probe, case.name)
        results.append({"case": case.name, "baseline": old, "current": new, "changed": old != new})
        print(f"{case.name}: {len(old)} baseline masks, {len(new)} current masks", file=sys.stderr, flush=True)
    if not results:
        parser.error("No staged recordings with a Filtered audio stream")
    print(
        json.dumps(
            {
                "baseline_version": baseline.FILTER_VERSION,
                "current_version": profanity_filter.FILTER_VERSION,
                "recordings": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
