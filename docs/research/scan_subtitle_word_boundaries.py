"""List candidate word-boundary disagreements in staged Original and Words tracks."""

import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import pysrt


def timed_tokens(path):
    return [
        (token, cue.start.ordinal)
        for cue in pysrt.open(path, encoding="utf-8-sig")
        for token in re.findall(r"[a-z]+(?:'[a-z]+)?", cue.text.lower())
    ]


def candidates(original, words):
    original_tokens = [token for token, _ in original]
    word_tokens = [token for token, _ in words]
    operations = SequenceMatcher(None, original_tokens, word_tokens, autojunk=False).get_opcodes()
    for before, operation, after in zip(operations, operations[1:], operations[2:]):
        tag, start, end, word_start, word_end = operation
        if tag != "replace" or before[0] != "equal" or after[0] != "equal":
            continue
        if min(before[2] - before[1], after[2] - after[1]) < 3:
            continue
        if sorted((end - start, word_end - word_start)) != [1, 2]:
            continue
        original_time, word_time = original[start][1], words[word_start][1]
        if abs(original_time - word_time) > 8500:
            continue
        old = " ".join(original_tokens[start:end])
        new = " ".join(word_tokens[word_start:word_end])
        left, right = old.replace(" ", ""), new.replace(" ", "")
        if min(len(left), len(right)) >= 5 and SequenceMatcher(None, left, right).ratio() >= 0.58:
            yield original_time, word_time, old, new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    args = parser.parse_args()
    for probe in sorted(args.staging.glob("*/probe.json")):
        (original,) = probe.parent.glob("*-original.srt")
        (words,) = probe.parent.glob("*-words.srt")
        for original_ms, words_ms, old, new in candidates(timed_tokens(original), timed_tokens(words)):
            print(probe.parent.name, original_ms, words_ms, old, new, sep="\t")


if __name__ == "__main__":
    main()
