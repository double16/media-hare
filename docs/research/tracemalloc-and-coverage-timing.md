# Why the suite took 23 minutes plain and 2.5 hours in CI

Measured 2026-12-23 on an Apple M1 Pro (10 CPUs, Python 3.12.16 via
`uv run --no-project`, serial, from `dvrprocess/`). Two independent
causes, both measured rather than assumed.

## 1. `tracemalloc` leaked by `test_procprofile.py`

`common/procprofile.py::memory_monitor()` calls `tracemalloc.start()`
and never stopped it. `test_memory_monitor_takes_snapshot_after_rss_growth`
and `test_memory_monitor_skips_snapshot_without_growth` exercise it, so
tracing stayed enabled for the rest of the process and every allocation
after `test_procprofile.py` was traced.

Evidence (before the fix):

- `tracemalloc.is_tracing()`: `False` before `test_procprofile.py`,
  `True` after.
- `test_subtitle_alignment.py::SubtitleAlignmentTest::test_idempotent_meninblack`:
  16.65s alone, 131.17s after the 37 alphabetically-earlier files,
  16.71s after `test_profanity_filter_streams.py` alone, 1.99s for a
  streams test after `test_procprofile.py` alone (0.22s without it).
- Full serial suite: 23:37, 983 passed, 1 failed
  (`test_comtune_units.py::ComtuneBranchTest::test_cli_all_options`).

Fix: `memory_monitor()` wraps its loop in `try/finally: tracemalloc.stop()`,
and `ProcProfileTest.tearDown()` stops tracing as a belt-and-braces guard.
Four regression tests assert tracing is off after a stop command, after a
snapshot, when the queue raises, and after `tearDown()`.

After the fix:

- Full serial suite: **3:12**, 987 passed, 7 skipped, 7 xfailed,
  70 subtests passed. (The one remaining failure,
  `test_comtune_units.py::ComtuneBranchTest::test_cli_all_options`,
  passes alone and with `test_comtune.py`; it is a pre-existing
  order-dependent failure that also failed in every pre-fix full run.)
- `tracemalloc.is_tracing()` is `False` after `test_procprofile.py`.

## 2. Coverage tracing dominates the CI run

`.github/workflows/publish.yaml` runs
`.github/scripts/run-python-coverage.sh`, i.e. the whole suite under
`--cov=. --cov-branch`. That took **43:03** locally after the
`tracemalloc` fix (vs 3:12 plain), with the alignment tests at
80–165s each instead of 8–17s.

Evidence:

- `test_idempotent_meninblack` alone: 16.79s plain, 164.51s with
  `--cov=. --cov-branch`, 171.45s with `--cov=.` alone, 161.50s with
  `--cov=common/procprofile.py` alone, 161.79s under
  `coverage.Coverage(source=["."])` and 161.81s under
  `source=["profanity_filter"]`.
- `cProfile` on one `fix_subtitle_audio_alignment()` call: 93.5M
  function calls, 492,155 `difflib.SequenceMatcher` constructions,
  1.75M `thefuzz.fuzz.ratio` calls.
- `coverage debug sys` shows the C tracer is available; branch mode is
  not the cause (branch on/off differ by ~3%).

Conclusion: coverage.py traces every executed line globally (including
`difflib` and `thefuzz`) and only filters which files appear in the
report; restricting `--cov=`/`source=` does not untrace the hot loops.
The coverage cost is therefore inherent to measuring this suite, not a
misconfiguration, and no marker change removes it: OCR tests already
skip when `seconv` is absent (CI installs only `ffmpeg`/hunspell), the
Whisper integration test is already env-gated, and the alignment files
take only ~2.5 minutes in isolation.

## 3. Follow-up: CI split and hot-path caching (2026-12-24)

**CI split (done).** `.github/workflows/publish.yaml` now runs plain
pytest (`-q -p no:cacheprovider --junitxml=...`, `timeout-minutes: 15`)
as the `test` gate on every event, and the coverage script plus the
80% changed-file floor check only in a separate `coverage` job on
pull requests (`needs: [test]`, `timeout-minutes: 120`).
`build-and-push-image` still needs only `test`.

**Hot-path caching (tried, rejected on measurement).** Memoizing
`fuzz.ratio` and `token_coverage` per `fix_subtitle_audio_alignment()`
call, keyed by their (immutable) arguments, kept the output hash
identical but was slower on the men-in-black harness (3 repetitions,
median): baseline 8.529s, both caches 9.754s, ratio-only 9.352s.
Duplicate (text, candidate) pairs are too rare for dict hashing to pay
for itself. Both caches were reverted; `profanity_filter.py` is
unchanged. A further speedup would need to change the matching
algorithm itself (e.g. replacing `SequenceMatcher`), which changes
scores and would require re-validating every alignment fixture --
deliberately not done, as it adds correctness risk for the
coverage-tracing cost above. The coverage floor check itself passes
on the post-fix run: `check-python-coverage-floor.py coverage.json
--changed-from HEAD~1` reports all selected files at or above 80%
line and branch coverage.
