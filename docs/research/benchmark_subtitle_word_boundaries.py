"""Compare word-boundary replacement thresholds against Combined references."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from scan_subtitle_word_boundaries import candidates, timed_tokens


def review(root):
    for combined in sorted(root.glob("*/*-combined.srt")):
        stem = combined.name.removesuffix("-combined.srt")
        original = combined.with_name(f"{stem}-original.srt")
        words = combined.with_name(f"{stem}-words.srt")
        if not original.is_file() or not words.is_file():
            continue
        reference = timed_tokens(combined)
        cohort = "Batman" if stem.startswith("batman_") else "Other recordings"
        for original_ms, words_ms, old, new in candidates(timed_tokens(original), timed_tokens(words)):
            nearby = " " + " ".join(token for token, ms in reference if abs(ms - words_ms) <= 8500) + " "
            has_old, has_new = f" {old} " in nearby, f" {new} " in nearby
            label = "uncertain" if has_old == has_new else "recover" if has_new else "preserve"
            score = SequenceMatcher(None, old.replace(" ", ""), new.replace(" ", "")).ratio()
            yield cohort, stem, original_ms, old, new, label, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--skip-identical-letters", action="store_true", help="Exclude pairs that differ only in spacing"
    )
    args = parser.parse_args()
    rows = [row for row in review(args.fixtures) if not args.skip_identical_letters or row[-1] < 1.0]
    print("cohort\tpolicy\trecovered\tmissed\treplaced reference wording\tpreserved\tuncertain replaced")
    for cohort in sorted({row[0] for row in rows}):
        for threshold in (None, 1.0, 0.9, 0.8, 0.7, 0.58):
            counts = Counter(
                (label, threshold is not None and score >= threshold)
                for group, _, _, _, _, label, score in rows
                if group == cohort
            )
            order = (
                ("recover", True),
                ("recover", False),
                ("preserve", True),
                ("preserve", False),
                ("uncertain", True),
            )
            print(
                cohort,
                "preserve captions" if threshold is None else threshold,
                *(counts[key] for key in order),
                sep="\t",
            )
    if args.details:
        for row in rows:
            print(*row, sep="\t")


if __name__ == "__main__":
    main()
