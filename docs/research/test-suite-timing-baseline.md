# Test-suite timing baseline

Goal: media-hare-zu6.4. This records a reproducible pre-change serial
baseline and a fresh post-change full-suite timing from the same
machine/setup, plus the per-goal measurements recorded by
media-hare-zu6.1, zu6.2, zu6.3, and zu6.5. Documentation and measurement
only; no production, test, or script code was changed for this goal.

## Setup (both runs)

- Machine: Apple Silicon Mac (Apple M1 Pro), 10 CPUs, arm64.
- Python 3.12.16 via `uv run --no-project` (`.venv` pointing at Homebrew
  `python@3.12`).
- Working directory: `dvrprocess/`. `UV_CACHE_DIR` exported as
  `$PWD/.uv-cache` from the repository root before changing directory.
- Serial: no `-n` / pytest-xdist for the full suite (serial is the
  default; see `CONTRIBUTING.md` for the parallel measurements).
- `LANGUAGE_TOOL_PORT` unset, so LanguageTool runs locally (cached under
  `~/.cache/language_tool_python`) rather than via the Docker service.

Reproduction command:

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
(cd dvrprocess && uv run --no-project python -m pytest . -q \
    -p no:cacheprovider --durations=40)
```

Wrap the run in `/usr/bin/time -p` (or equivalent) if wall-clock time
separate from pytest's own reported time is wanted.

## Pre-change baseline (2026-12-22)

Serial full suite:

- Wall-clock: **43:20** (2,600s).
- Counts: **979 passed, 1 failed, 7 skipped, 7 xfailed**.
- The single failure was the pre-existing
  `test_comtune_units.py::ComtuneBranchTest::test_cli_all_options`.
- Collection took 9.6s; importing `profanity_filter` took 1.3s.
- Top-40 durations summed to 2,409.8s, i.e. 92.7% of the 43:20 run
  (reported as 93%). The top 6 were:

  | Rank | Duration |
  | ---: | ---: |
  | 1 | 415.80s |
  | 2 | 375.06s |
  | 3 | 208.78s |
  | 4 | 188.84s |
  | 5 | 138.91s |
  | 6 | 114.32s |

  (Top 6 summed to 1,441.71s, 55.5% of the run.) The remaining 34 entries
  of the baseline top 40 were not retained in the original record, so only
  their sum is reproduced here; do not infer their individual values from
  the post-change table below.

An intermediate serial run recorded in `CONTRIBUTING.md` after
media-hare-zu6.1 (before zu6.2/zu6.3/zu6.5) took 40:28 with identical
counts to the baseline.

## Post-change full suite (2026-12-23)

Fresh run, first full-suite run after zu6.2, zu6.3, and zu6.5 combined.
Started 2026-12-23 11:07:04 CST, ended 11:30:42 CST.

- Wall-clock (`/usr/bin/time -p`): **23:37.57** (1,417.57s real;
  1,420.12s user, 39.00s sys). This is a single fresh run, not a
  guaranteed steady-state figure; see "Per-test durations in the full
  run are context-dependent" below.
- Pytest-reported time: **23:30** (1,410.64s).
- Counts: **983 passed, 1 failed, 7 skipped, 7 xfailed**,
  70 subtests passed, 1 warning. Exit code 1.
- The single failure is again the pre-existing
  `test_comtune_units.py::ComtuneBranchTest::test_cli_all_options`
  (`AssertionError: 0 != 255`).
- Versus the pre-change baseline: 1,182.43s (45.5%) faster wall-clock
  than 43:20 in this single fresh run. That percentage is this run's
  result, not a guaranteed steady-state figure; see "Per-test durations
  in the full run are context-dependent" below. The pass count is +4,
  not a discrepancy: zu6.3 added three
  tests to `test_subtitle_alignment.py` (silence-span behaviour) and
  zu6.5 added one to `test_profanity_filter.py`
  (`test_spellchecker_caches_repeated_words`). Failed, skipped, and
  xfailed counts are unchanged.

Top 40 durations, as printed by `--durations=40` (test IDs as printed
by pytest). These are this run's durations; see "Per-test durations in
the full run are context-dependent" below before comparing them with
isolated runs:

| Duration | Phase | Test |
| ---: | --- | --- |
| 140.00s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_idempotent_meninblack` |
| 130.55s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_idempotent_bones_s02e11` |
| 80.01s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_idempotent_house_s03e07` |
| 69.60s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_meninblack` |
| 66.08s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_bones_s02e11` |
| 56.83s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_bones_s02e01` |
| 51.82s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_st_tng_s01e01` |
| 50.37s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_numbers_s01e05_preserves_both_thumb_cues` |
| 39.84s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_house_s03e07` |
| 37.05s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_perrymason_s05e01` |
| 32.58s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_tng_when_the_bough_breaks` |
| 30.17s | setup | `dvrprocess/test_tng_subtitle_excerpts.py::test_when_the_bough_breaks_matches_audio_review[ad-lead-in]` |
| 29.03s | call | `dvrprocess/test_tng_subtitle_excerpts.py::test_when_the_bough_breaks_keeps_new_line_with_repeated_opening` |
| 21.32s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_voyager_cathexis` |
| 20.97s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_tng_the_neutral_zone` |
| 19.34s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_voyager_full_alignment_preserves_dvr_tokens_and_cue_order[12]` |
| 19.24s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_tng_angel_one` |
| 19.12s | call | `dvrprocess/test_tng_subtitle_excerpts.py::test_the_neutral_zone_does_not_recover_speech_at_end_of_stretched_word` |
| 19.01s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_cathexis_reviewed_passages_have_no_speech[intro-music]` |
| 18.98s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_tng_11001001` |
| 18.97s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_cathexis_reviewed_passages_have_no_speech[sigh]` |
| 18.92s | call | `dvrprocess/test_tng_subtitle_excerpts.py::test_the_neutral_zone_mute_covers_measured_word_without_muting_next_line` |
| 18.19s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_tng_the_battle` |
| 18.04s | call | `dvrprocess/test_tng_subtitle_excerpts.py::test_11001001_recovers_report_without_repeating_access_command` |
| 17.53s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_voyager_prime_factors` |
| 17.18s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_tng_well_always_have_paris` |
| 16.54s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_voyager_full_alignment_preserves_dvr_tokens_and_cue_order[9]` |
| 15.66s | call | `dvrprocess/test_tng_subtitle_excerpts.py::test_the_battle_recovers_only_speech_surviving_the_commercial_cut` |
| 15.10s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_zorro_s01e01` |
| 14.42s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_full_transcription1` |
| 12.33s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_voyager_faces` |
| 11.96s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_voyager_phage` |
| 11.41s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_voyager_full_alignment_preserves_dvr_tokens_and_cue_order[13]` |
| 11.31s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_faces_reviewed_cue_text[quiet-crying]` |
| 11.08s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_voyager_full_alignment_preserves_dvr_tokens_and_cue_order[4]` |
| 11.05s | call | `dvrprocess/test_voyager_subtitle_excerpts.py::test_faces_reviewed_cue_text[navage]` |
| 10.83s | call | `dvrprocess/test_subtitle_alignment.py::SubtitleAlignmentTest::test_combined_batman_s01e01` |
| 8.62s | call | `dvrprocess/test_profanity_filter_streams.py::ProfanityFilterStreamsTest::test_uncensored_subtitles_use_material_alignment` |
| 6.03s | call | `dvrprocess/test_profanity_filter_streams.py::ProfanityFilterStreamsTest::test_batman_whole_cue_stop_masks` |
| 5.07s | call | `dvrprocess/test_scene_extract.py::SceneExtractTest::test_main_block_exits_255_without_args` |

### Per-test durations in the full run are context-dependent

The full-suite total and counts above (23:37.57 wall-clock;
983 passed, 1 failed, 7 skipped, 7 xfailed) are the reproducible
headline figures. The individual durations in the table above are
this run's durations only and do not reproduce in isolation.
Coordinator re-runs on the same machine, serially, after this run
gave:

- `test_idempotent_meninblack`: 140.00s in the full run, but 18.65s
  run alone, 16.87s when the whole suite was collected with only that
  test selected via `-k`, and 16.79s when run after
  `test_profanity_filter.py`.
- `test_idempotent_bones_s02e11`: 130.55s in the full run, but 15.15s
  when `test_subtitle_alignment.py` was run alone (120.94s total for
  the file).
- `test_idempotent_house_s03e07`: 80.01s in the full run, but 8.39s
  in the same single-file run.

That is 7.5-9.5x slower in the full run than alone. The cause was
not identified. Ruled out by the re-runs above: collection/import
state (the `-k` run) and `test_profanity_filter.py` as the
immediately preceding file. Therefore do not compare per-test
durations across isolated and full-suite runs; only totals and
counts are comparable across those kinds of runs.

The top 40 sum to 1,222.15s: 86.6% of the pytest-reported 1,410.64s
(top 6: 543.07s, 38.5%). The top 37 entries are all in the three
alignment files (`test_subtitle_alignment.py` 23 entries,
`test_tng_subtitle_excerpts.py` 6, `test_voyager_subtitle_excerpts.py`
8), summing to 1,202.43s. As recorded in this run's top 40, these
files, not collection or import, are where remaining serial time
concentrates; that is why the fast-iteration workflow in
`CONTRIBUTING.md` starts with them. Per-test durations are
context-dependent, as noted above, so this concentration is a
description of this full run, not a set of stable per-test timings.

After the summary, pytest printed known atexit noise, unrelated to the
counts above: `Exception ignored in atexit callback` from
`CursesLogHandler.flush_logs` ending in
`TypeError: '>=' not supported between instances of 'Mock' and 'int'`.
It appears after the summary, does not change any test outcome, and the
exit code 1 comes solely from the pre-existing
`test_cli_all_options` failure.

## Per-goal measurements already recorded

| Goal | Change | Measurement | Record |
| --- | --- | --- | --- |
| media-hare-zu6.1 (`f262027`) | pytest-xdist added; serial kept as default | `-n auto`: 1:39:24, 2 failed; `-n auto --dist loadgroup`: 2:04:45, 5 failed entries; serial was faster and stable | `CONTRIBUTING.md`, "Python quality checks" |
| media-hare-zu6.3 (`804085b`) | `fix_subtitle_audio_alignment` candidate-generation optimisation | Harness median 22.303s -> 8.636s (2.58x), 1270 cues, identical output SHA-256 `2632271eddd2b3de734799747d819e8d9cacaf28fc24a9981978d9d55b59b110` | [fix-subtitle-audio-alignment-benchmark.md](fix-subtitle-audio-alignment-benchmark.md), harness [benchmark_fix_subtitle_audio_alignment.py](benchmark_fix_subtitle_audio_alignment.py) |
| media-hare-zu6.2 (`fdbb18c`) | Parsed-fixture caching in the three alignment test files | Three alignment files 174.39s -> 169.07s, identical pass/xfail counts | Commit message of `fdbb18c` (no separate report) |
| media-hare-zu6.5 (`1085596`) | `LangToolSpellchecker.spell()` memoised | `test_full_transcription1`: 29.30s -> 16.78s as reported for the goal; the benchmark report's own unprofiled runs were 30.67s -> 16.47s, harness median 25.333s -> 11.059s, 250 cues, identical output SHA-256. Three alignment files post-change: 157.41s as reported for the goal; the committed benchmark report records 155.04s for the same three files (88 passed, 7 xfailed) | [srt-words-to-sentences-spell-cache-benchmark.md](srt-words-to-sentences-spell-cache-benchmark.md), harness [benchmark_srt_words_to_sentences.py](benchmark_srt_words_to_sentences.py) |

Note the small difference between the two post-zu6.5 three-file figures
(155.04s vs 157.41s): they are separate runs of the same files and both
are reported as recorded; the 2.37s gap is run-to-run variation, not a
different test set. The zu6.3 report's three-file run (175.68s) is the
earlier point in the same sequence, before zu6.2 and zu6.5.

## Reading the comparison

The combined effect is visible in the full-suite totals (43:20 ->
23:37.57 wall-clock, same failed/skipped/xfailed counts) from the two
full-suite runs recorded here, not just in isolated harnesses. The
45.5% wall-clock saving is the result of the single 2026-12-23 run,
not a guaranteed steady-state figure. The two largest post-change
durations in that run are the double-pass
`test_idempotent_meninblack` (140.00s) and
`test_idempotent_bones_s02e11` (130.55s), against baseline top durations
of 415.80s and 375.06s (whose test identities were not retained), and
`test_full_transcription1` is 14.42s in the full run. Those are
full-run durations only: they are context-dependent (see "Per-test
durations in the full run are context-dependent" above) and, because
the baseline identities were not retained, they are not a like-for-like
per-test comparison. No attempt is made here to attribute the 1,182s
wall-clock saving precisely among
zu6.2/zu6.3/zu6.5, because no full-suite run was taken after any one of
them alone; the per-goal table above is the attribution evidence that
was recorded.
