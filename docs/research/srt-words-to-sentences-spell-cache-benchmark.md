# `srt_words_to_sentences` spell-check caching benchmark

Goal: media-hare-zu6.5. Profile `test_full_transcription1` first, then reduce
its LanguageTool cost without weakening its assertions.

## Fixture (parsed, not line counts)

`fixtures/rp_s01e01.words.srt.txt` parses to 3,103 word items (12,412 lines)
and `fixtures/rp_s01e01.srt.txt` to 250 expected cues (1,179 lines). The
words carry no punctuation and no capitalized-then-lowercase word, so
`srt_words_to_sentences` takes its full `correct_text` path: `_capitalize`
spell-checks most words, and `lang_tool.correct()` runs once per assembled
sentence.

## Harness

`benchmark_srt_words_to_sentences.py` (this directory) is standalone and does
not use pytest fixtures. Each repetition reloads the words fixture from disk,
then times only the `srt_words_to_sentences(words, "eng")` call (matching
`test_full_transcription1` except for the `_compare_subtitles` comparison and
the file round-trip, which profiling showed to be negligible). A warmup call
runs first by default so timed repetitions measure the cached
`LanguageTool` rather than server startup; `--profile` runs one call under
`cProfile`, and `--check-hash` fails if the output hash differs from a
recorded baseline.

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project python \
    docs/research/benchmark_srt_words_to_sentences.py --repetitions 2 \
    --check-hash 0cfac8863b65c64fa30fc4c799e0293a4a0435284425d9fd8b459b9a88c7abdb
```

## Baseline (before the change)

Single test, unprofiled:

```sh
(cd dvrprocess && UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project pytest \
    test_subtitle_alignment.py::SubtitleAlignmentTest::test_full_transcription1 -q)
# 1 passed in 30.67s
```

`cProfile` on the same test (33.53s wall, 34.128s profiled) confirmed the
hotspot is per-word spell checking, not parsing or comparison:

| function | calls | cumulative |
| --- | ---: | ---: |
| `srt_words_to_sentences` | 1 | 30.124s |
| `language_tool_python.server.check` | 2,861 | 30.026s |
| `language_tool_python.server._query_server` | 2,862 | 29.764s |
| `_capitalize` | 2,658 | 26.974s |
| `LangToolSpellchecker.spell` | 2,611 | 26.966s |
| `language_tool_python.server.correct` | 250 | 3.067s |

The remaining ~1.1s of the test (31.260s test body vs 30.124s in
`srt_words_to_sentences`) covers fixture parsing (already cached at module
level since media-hare-zu6.2), the file round-trip, and `_compare_subtitles`.

Two facts ruled out the cheaper fixes:

- `_get_lang_tool` already caches one `LanguageTool` per language in
  `_LANG_TOOLS`, so JVM/server startup is not repeated per word and does not
  dominate. `get_spell_checker` returns a new `LangToolSpellchecker` wrapper
  per call, but `srt_words_to_sentences` reuses one wrapper for the whole
  assembly, and `words_in_dictionary_pct` likewise.
- Spell results are heavily duplicated: after the suspicious-word filter
  2,859 words remain, of which at most 2,808 reach `spell()`, but only 967
  distinct strings. `the` alone accounts for 126 spell-eligible occurrences.
  A truncated-words test subset would instead have dropped most of the 250
  cues and the sentence shapes they exercise, so it was not used.

Harness baseline: warmup 30.383s, timed median 25.333s (min 25.190s, mean
25.333s), 250 cues,
`output_sha256=0cfac8863b65c64fa30fc4c799e0293a4a0435284425d9fd8b459b9a88c7abdb`.

## Change (behavior-preserving)

In `dvrprocess/profanity_filter.py`, `LangToolSpellchecker.spell` memoizes
its result in a per-instance `_spell_cache` keyed by the exact word string,
and breaks on the first `MORFOLOGIK_RULE` misspelling instead of scanning the
rest of the match list (the first such match already decides the result).

No thresholds, capitalization, punctuation, or correction logic changed, and
nothing is hard-coded to dialogue, names, or phrases. The cache is
per-instance on purpose: `spell()` is a pure function of the word for a given
`LanguageTool`, so repeated words within one transcription are served from
the cache while a fresh spellchecker (e.g. a later `get_spell_checker` call)
re-queries as before.

## Post-change

Harness (`--repetitions 2 --check-hash <baseline hash>`): warmup 15.435s,
timed median 11.059s (min 10.949s, mean 11.059s), 250 cues,
`output_sha256=0cfac8863b65c64fa30fc4c799e0293a4a0435284425d9fd8b459b9a88c7abdb`
— identical to the baseline. That is 56.4% faster than the baseline harness
median (2.29x).

Single test, unprofiled: `1 passed in 16.47s` (46.3% faster than the 30.67s
baseline, 43.8% faster than the 29.30s reported for the goal).

Post-change `cProfile` (17.59s wall, 18.098s profiled):
`srt_words_to_sentences` 15.115s, `server.check` 1,155 calls / 15.036s.
Check calls fell from 2,861 to 1,155 — 905 distinct spell words plus the
250 unavoidable `correct()` calls. The remaining cost is the per-word and
per-sentence LanguageTool HTTP round-trips for distinct inputs.

## What the test still exercises (nothing dropped)

The full 3,103-word fixture and all 250 expected cues are still compared
with the unchanged `_compare_subtitles` assertion
(`self.assertEqual(0, len(failed), ...)`): sentence assembly on silence,
duration, and 80-character limits; capitalization through `_capitalize` and
the spell checker; punctuation added when the source has none; and
`lang_tool.correct()` on every sentence. The only behaviour removed is the
duplicate HTTP round-trip for an exact repeated word, which is why the
output hash is byte-identical.

## Verification

- New test `test_spellchecker_caches_repeated_words` in
  `dvrprocess/test_profanity_filter.py` uses a fake `LanguageTool` to lock in
  the cache: clean words and `MORFOLOGIK_RULE` misspellings are cached,
  non-misspelling matches and other rules stay `True`, and cache keys are
  case-sensitive. The existing real-LanguageTool `test_spellchecker_en` still
  passes.
- Alignment tests:

  ```sh
  (cd dvrprocess && UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project pytest \
      test_subtitle_alignment.py test_tng_subtitle_excerpts.py \
      test_voyager_subtitle_excerpts.py -q --tb=short)
  # 88 passed, 7 xfailed, 13 subtests passed in 155.04s
  ```

  Identical pass/xfail/subtest counts to the pre-change baseline
  (88 / 7 / 13, ~169s).
- Coverage (targeted run):

  ```sh
  UV_CACHE_DIR="$PWD/.uv-cache" .github/scripts/run-python-coverage.sh \
      --report-dir <tmp>/coverage-zu6.5 -k "test_spellchecker or test_full_transcription1"
  # 3 passed, 995 deselected in 152.86s
  UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project python \
      .github/scripts/check-python-coverage-floor.py <tmp>/coverage-zu6.5/coverage.json \
      --changed-from HEAD
  # fails: profanity_filter.py: line 16.9%, branch 7.2%
  ```

  All changed lines (`LangToolSpellchecker.__init__` / `spell`, lines
  1659-1677) are covered by this run, including both cache branches and the
  misspelling break. The whole-file floor fails only because the targeted
  run covers 3 tests of a 2,114-statement module, exactly as for
  media-hare-zu6.3; the full-suite coverage gate remains for CI and is
  flagged as the one unverified gate here.
- Ruff: `UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project ruff check .`
  and `uv run --no-project ruff format --check .` from the repository root —
  both pass (`All checks passed!`, `96 files already formatted`).

## Remaining limitation

The cache is per `LangToolSpellchecker` instance, so a process that creates
a spellchecker per file re-queries words it has already checked. A shared
cache keyed by the underlying `LanguageTool` would help that case, but it
adds cross-call mutable state for a benefit the current callers (one
spellchecker per transcription / dictionary scan) do not need. The remaining
~11s harness median is distinct-word and per-sentence `correct()` calls;
batching those would need a LanguageTool API the current client does not
expose per word.
