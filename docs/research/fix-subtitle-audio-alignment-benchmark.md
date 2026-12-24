# `fix_subtitle_audio_alignment` candidate-generation benchmark

Goal: media-hare-zu6.3. Profile first, then optimize only if a
behavior-preserving change is benchmarked as worthwhile.

## Harness

`benchmark_fix_subtitle_audio_alignment.py` (this directory) is standalone
and does not use pytest fixtures. It reloads
`fixtures/men-in-black-original.srt` and `fixtures/men-in-black-words.srt`
from disk for every repetition (the function mutates its input in place),
times only the `fix_subtitle_audio_alignment(..., should_add_new_events=False)`
call (matching `test_meninblack`), and reports wall timings, the aligned
cue count, and a SHA-256 hash of a deterministic `(start, end, text)`
snapshot. `--profile` runs one call under `cProfile`; `--check-hash`
fails if the output hash differs from a recorded baseline.

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project python \
    docs/research/benchmark_fix_subtitle_audio_alignment.py --repetitions 3 --profile
```

## Baseline (before the change)

3 repetitions, median 22.303s (min 22.270s, mean 22.342s), 1270 cues,
`output_sha256=2632271eddd2b3de734799747d819e8d9cacaf28fc24a9981978d9d55b59b110`.

`cProfile` (67.725s profiled; overhead inflates wall time) confirmed the
hotspot in candidate generation:

| function | calls | cumulative |
| --- | ---: | ---: |
| `build_candidates_for_event` | 1,270 | 64.857s |
| `candidate_score` | 283,952 | 64.711s |
| `best_event_text_match` | 235,449 | 61.402s |
| `token_coverage` (SequenceMatcher) | 1,751,109 | 51.624s |
| `difflib.find_longest_match` | 6,027,233 | 23.772s |
| `thefuzz.fuzz.ratio` | 1,750,927 | 5.417s |

Every normalized variant of every candidate paid both a `fuzz.ratio` and a
`SequenceMatcher` coverage pass, and spans/event variants were re-split and
rebuilt for neighbouring events whose ±5s windows overlap.

## Change (behavior-preserving)

In `dvrprocess/profanity_filter.py`, inside `fix_subtitle_audio_alignment`:

1. `best_event_text_match` is two-phase: compute all `fuzz.ratio` values
   first, then compute `token_coverage` only for ratio-maximal variants.
   The selected variant is the lexicographic maximum of `(ratio, coverage)`,
   i.e. maximum ratio and, among ties, maximum coverage, so the result is
   identical while `token_coverage` calls fall from 1,751,109 to 491,411.
2. Transcribed word spans are cached per `(start_word_idx, end_word_idx)`
   (joined text + token tuple), and normalized event variants are cached
   per event (text/token pairs plus word count) for the candidate-building
   phase, when normalized texts do not change.
3. `candidate_has_large_silence` uses an O(1) prefix count of gaps larger
   than `max_candidate_silence_ms` instead of scanning each span; the
   comparison stays strict (`>`).

No thresholds, scoring, or candidate selection changed, and nothing is
hard-coded to dialogue, names, or phrases.

Attempts that were measured and rejected: a sequential variant that
computed coverage as soon as a variant beat the running best ratio took
11.05s median (worse than two-phase), and adding length/token upper-bound
prunes to the two-phase version took 8.83s versus 8.64s, so both were
removed in favour of the simple two-phase form above.

## Post-change

5 repetitions, median 8.636s (min 8.588s, mean 8.648s), 1270 cues,
`output_sha256=2632271eddd2b3de734799747d819e8d9cacaf28fc24a9981978d9d55b59b110`
— identical to the baseline, also verified with `--check-hash` on the
profiled run. That is 61.3% faster than the baseline median (2.58x).

Post-change `cProfile` (24.475s profiled): `candidate_score` 20.795s,
`best_event_text_match` 19.645s, `token_coverage` 12.082s (491,411 calls).
The remaining cost is the unavoidable `fuzz.ratio` pass over all variants
(1,750,927 calls) plus coverage for ratio ties.

## Verification

- New tests in `dvrprocess/test_subtitle_alignment.py` lock in the
  silence-prefix behaviour: a clean span is preferred over a
  silence-crossing span, a span crossing a 2800ms gap is rejected for a
  short cue, and a gap of exactly 2400ms (`SILENCE_FOR_NEW_SENTENCE * 2`)
  is allowed.
- Alignment tests:

  ```sh
  (cd dvrprocess && UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project pytest \
      test_subtitle_alignment.py test_tng_subtitle_excerpts.py \
      test_voyager_subtitle_excerpts.py -q --tb=short)
  # 88 passed, 7 xfailed, 13 subtests passed in 175.68s
  ```

- Coverage (targeted run, as suggested for this goal):

  ```sh
  UV_CACHE_DIR="$PWD/.uv-cache" .github/scripts/run-python-coverage.sh \
      --report-dir <tmp>/coverage-zu6.3 -k "subtitle_alignment or tng or voyager"
  # 88 passed, 902 deselected, 7 xfailed, 13 subtests passed
  UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project python \
      .github/scripts/check-python-coverage-floor.py <tmp>/coverage-zu6.3/coverage.json \
      --changed-from HEAD
  # fails: profanity_filter.py: line 53.4%, branch 45.2%
  ```

  This is expected for a targeted run: `profanity_filter.py` has 2,110
  statements covering many unrelated features (Whisper, filtering, EDL),
  so no alignment-only selection can reach the 80% whole-file floor that
  CONTRIBUTING.md gates on the full suite. Of the 61 added lines in the
  first version of this change, 60 were covered by the targeted run (the
  exception was a defensive empty-variants guard, since replaced with
  `max(..., default=...)`); the changed candidate-generation lines in
  2660-2800 are otherwise covered. The full-suite coverage gate therefore
  remains for CI, and is flagged as the one unverified gate here.
- Ruff: `UV_CACHE_DIR="$PWD/.uv-cache" uv run --no-project ruff check .`
  and `uv run --no-project ruff format --check .` from the repository
  root — both pass (`All checks passed!`, `95 files already formatted`).
