import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import Mock, patch

import comtune
from common import edl_util


class ComTuneTest(unittest.TestCase):
    commercial_breaks_disjoint = [
        [
            edl_util.EdlEvent(0, 300, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(600, 900, edl_util.EdlType.COMMERCIAL),
        ],
        [
            edl_util.EdlEvent(2, 150, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(400, 500, edl_util.EdlType.COMMERCIAL),
        ],
        [
            edl_util.EdlEvent(2, 152, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(410, 460, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(602, 880, edl_util.EdlType.COMMERCIAL),
        ],
    ]
    commercial_breaks_perfect = [
        [
            edl_util.EdlEvent(2, 152, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(410, 460, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(602, 880, edl_util.EdlType.COMMERCIAL),
        ],
        [
            edl_util.EdlEvent(2, 152, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(410, 460, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(602, 880, edl_util.EdlType.COMMERCIAL),
        ],
        [
            edl_util.EdlEvent(2, 152, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(410, 460, edl_util.EdlType.COMMERCIAL),
            edl_util.EdlEvent(602, 880, edl_util.EdlType.COMMERCIAL),
        ],
    ]

    def test_fitness_value_same_sigma(self):
        s1 = comtune.fitness_value(60, 0, 0)
        s2 = comtune.fitness_value(60, 0, 0)
        self.assertEqual(s1, s2)

    def test_fitness_value_different_sigma(self):
        s1 = comtune.fitness_value(30, 0, 0)
        s2 = comtune.fitness_value(60, 0, 0)
        self.assertGreater(s1, s2)

    def test_fitness_value_different_duration_under_min(self):
        s1 = comtune.fitness_value(60, 2, 0)
        s2 = comtune.fitness_value(60, 10, 0)
        self.assertEqual(s1, s2)

    def test_fitness_value_different_duration(self):
        s1 = comtune.fitness_value(60, 62, 0)
        s2 = comtune.fitness_value(60, 70, 0)
        self.assertGreater(s1, s2)

    # def test_fitness_value_different_default_count(self):
    #     s1 = comtune.fitness_value(60, 70, 1)
    #     s2 = comtune.fitness_value(60, 70, 10)
    #     self.assertGreater(s1, s2)

    def test_fitness_value_prioritize_average(self):
        s1 = comtune.fitness_value(60, 62, 1)
        s2 = comtune.fitness_value(5, 90, 1)
        self.assertGreater(s1, s2)

    def test_fitness_value_prioritize_sigma(self):
        s1 = comtune.fitness_value(40, 62, 10)
        s2 = comtune.fitness_value(60, 62, 10)
        self.assertGreater(s1, s2)
        s1 = comtune.fitness_value(40, 62, 1)
        s2 = comtune.fitness_value(60, 62, 10)
        self.assertGreater(s1, s2)

    def test_fitness_value_commercial_breaks(self):
        s1 = comtune.fitness_value(40, 62, 10, commercial_breaks=self.commercial_breaks_perfect)
        s2 = comtune.fitness_value(40, 62, 10, commercial_breaks=self.commercial_breaks_disjoint)
        self.assertGreater(s1, s2)

    def test_fitness_value_prioritize_commercial_breaks(self):
        s1 = comtune.fitness_value(60, 74, 10, commercial_breaks=self.commercial_breaks_perfect)
        s2 = comtune.fitness_value(40, 62, 1, commercial_breaks=self.commercial_breaks_disjoint)
        self.assertGreater(s1, s2)


class ComTuneRegressionTest(unittest.TestCase):
    def test_plateau_stop_and_resume(self):
        for resumed in (False, True):
            for disabled in (False, True):
                with (
                    self.subTest(resumed=resumed, disabled=disabled),
                    tempfile.TemporaryDirectory() as workdir,
                    ExitStack() as stack,
                ):
                    state = os.path.join(workdir, "gad.pkl")
                    if resumed:
                        with open(state, "wb") as f:
                            comtune.cloudpickle.dump(
                                {"generations_completed": 35, "best_solutions_fitness": [1] * 35}, f
                            )
                    ga = Mock()
                    ga.best_solution.return_value = ([], 1, 0)
                    ga.best_solutions = []
                    ga.best_solutions_fitness = []
                    results = []

                    def create_ga(**kwargs):
                        callback = kwargs["on_generation"]

                        def run():
                            ga.best_solutions_fitness = [1] * 35
                            results.append(callback(ga))
                            ga.best_solutions_fitness = [1] * 35 + [2]
                            results.append(callback(ga))
                            ga.best_solutions_fitness = [1] * 36
                            results.append(callback(ga))

                        ga.run.side_effect = run
                        return ga

                    stack.enter_context(patch.object(comtune, "generate_initial_solutions", return_value=[[]]))
                    stack.enter_context(patch.object(comtune.pygad, "GA", side_effect=create_ga))
                    stack.enter_context(patch.object(comtune.progress, "gauge"))
                    stack.enter_context(patch.object(comtune, "ga_instance_save"))
                    stack.enter_context(patch.object(comtune.shutil, "move"))
                    write = stack.enter_context(patch.object(comtune, "write_ini_from_solution"))
                    pool = Mock()
                    files = ["episode.mkv"]
                    comtune._tune_show_ga(
                        workdir,
                        pool,
                        files,
                        workdir,
                        None,
                        comtune.configparser.ConfigParser(),
                        os.path.join(workdir, "comskip.ini"),
                        state,
                        state + ".tmp",
                        os.path.join(workdir, "gad.ini"),
                        100,
                        1,
                        1,
                        0,
                        Mock(),
                        [],
                        [],
                        [],
                        None,
                        disabled,
                    )
                    self.assertEqual([None, None, None if disabled else "stop"], results)
                    write.assert_called()
                    pool.apply_async.assert_called_once()

    def test_cli_plateau_stop_option(self):
        for options, disabled in (([], False), (["--disable-plateau-stop"], True)):
            with (
                self.subTest(disabled=disabled),
                patch.object(comtune.common, "cli_wrapper", return_value=0) as wrapper,
            ):
                self.assertEqual(0, comtune.comtune_cli(["--processes=2"] + options + ["season"]))
                self.assertEqual(disabled, wrapper.call_args.kwargs["disable_plateau_stop"])

    def test_media_and_csv_limits_are_independent(self):
        with tempfile.TemporaryDirectory() as workdir:
            media_started = threading.Event()
            csv_started = threading.Event()
            release = threading.Event()
            lock = threading.Lock()
            active = {"media": 0, "csv": 0}
            maximum = {"media": 0, "csv": 0}

            def work(kind):
                with lock:
                    active[kind] += 1
                    maximum[kind] = max(maximum[kind], active[kind])
                    if kind == "media":
                        media_started.set()
                    elif active[kind] == 2:
                        csv_started.set()
                try:
                    if not release.wait(5):
                        raise TimeoutError("workers not released")
                finally:
                    with lock:
                        active[kind] -= 1

            def run(command, **kwargs):
                work("media")
                output = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--output-filename="))
                with open(os.path.join(workdir, output + ".csv"), "w"):
                    pass

            def csv_work(*args, **kwargs):
                work("csv")
                return 0

            media_limit = threading.BoundedSemaphore(1)
            csv_limit = threading.BoundedSemaphore(2)
            with (
                patch.object(comtune, "get_comskip_hwassist_options", return_value=[]),
                patch.object(comtune, "comskip_supports_audio_stream", return_value=False),
                patch.object(comtune.tools.comskip, "array_as_command", return_value="comskip"),
                patch.object(comtune.tools.comskip, "run", side_effect=run),
                patch.object(comtune, "comchap", side_effect=csv_work),
                ThreadPoolExecutor(max_workers=4) as pool,
            ):
                for i in range(2):
                    with open(os.path.join(workdir, f"cached{i}.csv"), "w"):
                        pass
                futures = [
                    pool.submit(
                        comtune.csv_and_comchap_generate,
                        f"episode{i}.mkv",
                        "season.ini",
                        "fitness.ini",
                        os.path.join(workdir, name + ".csv"),
                        workdir,
                        {},
                        name + ".edl",
                        False,
                        False,
                        media_limit,
                        csv_limit,
                    )
                    for i, name in enumerate(("cached0", "cached1", "new0", "new1"))
                ]
                try:
                    self.assertTrue(media_started.wait(3))
                    self.assertTrue(csv_started.wait(3))
                finally:
                    release.set()
                for future in futures:
                    future.result()
            self.assertEqual({"media": 1, "csv": 2}, maximum)

    def test_cli_rejects_nonpositive_parallelism(self):
        for option in ("--processes=0", "--csv-processes=0"):
            with self.subTest(option=option):
                self.assertEqual(255, comtune.comtune_cli([option]))

    def test_cli_passes_separate_parallelism(self):
        with patch.object(comtune.common, "cli_wrapper", return_value=0) as wrapper:
            self.assertEqual(0, comtune.comtune_cli(["--processes=2", "--csv-processes=6", "season"]))
        self.assertEqual(2, wrapper.call_args.kwargs["processes"])
        self.assertEqual(6, wrapper.call_args.kwargs["csv_processes"])

    def test_framearray_no_commercials_message_is_not_suppressed(self):
        invoker = comtune.tools.ComskipProcInvoker()
        code = (
            "import sys; " 'print("Commercials were not found." if "--quiet" not in sys.argv else ""); ' "sys.exit(1)"
        )

        def run(command, **kwargs):
            return invoker._run([sys.executable, "-c", code] + command, kwargs)

        with (
            tempfile.TemporaryDirectory() as workdir,
            patch.object(comtune, "get_comskip_hwassist_options", return_value=[]),
            patch.object(comtune, "comskip_supports_audio_stream", return_value=False),
            patch.object(comtune.tools.comskip, "array_as_command", return_value="comskip"),
            patch.object(comtune.tools.comskip, "run", side_effect=run),
        ):
            comtune.ensure_framearray("episode.mkv", "episode", "comskip.ini", workdir)

    def _fitness_setup(self, stack, workdir, files, worker, expensive_genes=False, black_frame_tuned=True):
        season = os.path.dirname(files[0])
        os.makedirs(season, exist_ok=True)
        with open(os.path.join(season, "comskip.ini"), "w") as f:
            f.write("[Main Settings]\n" + ("max_avg_brightness=20\n" if black_frame_tuned else ""))
        pool = Mock()

        def submit(fn, *args, **kwargs):
            future = Future()
            try:
                future.set_result(worker(*args, **kwargs))
            except Exception as e:
                future.set_exception(e)
            return future

        pool.submit.side_effect = submit
        stack.enter_context(
            patch.object(comtune.common, "find_input_info", side_effect=lambda f: {"format": {"filename": f}})
        )
        stack.enter_context(patch.object(comtune.common, "episode_info", return_value=(1, 1800, 1800)))
        stack.enter_context(patch.object(comtune.common, "is_from_dvr", return_value=True))
        stack.enter_context(patch.object(comtune.common, "get_common_episode_duration", return_value=1800))
        stack.enter_context(patch.object(comtune.common, "round_episode_duration", return_value=1800))
        stack.enter_context(patch.object(comtune, "get_expected_adjusted_duration", return_value=1200))
        stack.enter_context(patch.object(comtune.progress, "progress"))
        stack.enter_context(patch.object(comtune, "write_ini_from_solution"))
        return comtune.setup_gad(Mock(), pool, files, workdir, check_compute=False, expensive_genes=expensive_genes)

    def test_season_blackframe_csv_rebuilt(self):
        with tempfile.TemporaryDirectory() as workdir, ExitStack() as stack:
            files = [
                os.path.join(workdir, "season", f"episode{i}.mkv") for i in range(comtune.TUNE_SHOW_MIN_VIDEO_COUNT)
            ]
            for file in files:
                with open(os.path.join(workdir, comtune.temporary_basename(file) + "-blackframe.csv"), "w"):
                    pass
            stack.enter_context(patch.object(comtune, "find_comskip_starter_ini", return_value="starter.ini"))
            stack.enter_context(patch.object(comtune, "compute_black_frame_tunings", return_value=(20, 500, 300)))
            run = stack.enter_context(patch.object(comtune.tools.comskip, "run"))

            def worker(*args, **kwargs):
                return comtune.ensure_framearray(*args, **kwargs)

            self._fitness_setup(stack, workdir, files, worker, black_frame_tuned=False)
            self.assertEqual(len(files), run.call_count)

    def test_fitness_csv_keys_depend_only_on_file_and_expensive_genes(self):
        with tempfile.TemporaryDirectory() as workdir, ExitStack() as stack:
            files = [
                os.path.join(workdir, "season", f"episode{i}.mkv") for i in range(comtune.TUNE_SHOW_MIN_VIDEO_COUNT)
            ]
            paths = []

            def worker(**kwargs):
                paths.append(kwargs["csvfile"])

            fitness, genes, _, _, _, _ = self._fitness_setup(stack, workdir, files, worker, expensive_genes=True)

            def write_solution(path, *args):
                with open(path, "a"):
                    pass

            comtune.write_ini_from_solution.side_effect = write_solution
            solution = [gene.default_value for gene in genes]
            expensive = next(i for i, gene in enumerate(genes) if not gene.use_csv and len(gene.space) > 1)
            cheap = next(i for i, gene in enumerate(genes) if gene.use_csv and len(gene.space) > 1)
            fitness(Mock(generations_completed=0), solution, 0)
            first = paths[:]
            paths.clear()
            solution[cheap] = next(v for v in genes[cheap].space if v != solution[cheap])
            fitness(Mock(generations_completed=0), solution, 1)
            self.assertEqual(first, paths)
            paths.clear()
            solution[expensive] = next(v for v in genes[expensive].space if v != solution[expensive])
            fitness(Mock(generations_completed=0), solution, 2)
            self.assertTrue(set(first).isdisjoint(paths))

    def test_fitness_csv_is_generated_once(self):
        with tempfile.TemporaryDirectory() as workdir:
            csv = os.path.join(workdir, "episode-fitness.csv")

            def run(command, **kwargs):
                with open(csv, "w") as f:
                    f.write("cached")

            with (
                patch.object(comtune, "get_comskip_hwassist_options", return_value=[]),
                patch.object(comtune, "comskip_supports_audio_stream", return_value=False),
                patch.object(comtune.tools.comskip, "array_as_command", return_value="comskip"),
                patch.object(comtune.tools.comskip, "run", side_effect=run) as comskip,
                patch.object(comtune, "comchap", return_value=0) as comchap,
            ):
                for _ in range(2):
                    comtune.csv_and_comchap_generate(
                        "episode.mkv", "season.ini", "fitness.ini", csv, workdir, {}, "episode.edl", False, False
                    )
            self.assertEqual(1, comskip.call_count)
            self.assertEqual(2, comchap.call_count)

    def test_fitness_artifacts_do_not_collide_for_same_basename(self):
        with tempfile.TemporaryDirectory() as workdir, ExitStack() as stack:
            files = [
                os.path.join(workdir, f"season{i}", "episode.mkv") for i in range(comtune.TUNE_SHOW_MIN_VIDEO_COUNT)
            ]
            artifacts = {}

            def worker(**kwargs):
                artifacts[kwargs["file_path"]] = (kwargs["csvfile"], kwargs["edlfile"])

            fitness, genes, _, _, _, _ = self._fitness_setup(stack, workdir, files, worker)
            fitness(Mock(generations_completed=0), [gene.default_value for gene in genes], 0)
            self.assertEqual(set(files), set(artifacts))
            for index in (0, 1):
                self.assertEqual(len(files), len({paths[index] for paths in artifacts.values()}))

    def test_season_failure_keeps_retry_marker_until_success(self):
        with tempfile.TemporaryDirectory() as workdir, ExitStack() as stack:
            defaults = os.path.join(workdir, "defaults.ini")
            with open(defaults, "w"):
                pass
            files = [os.path.join(workdir, f"episode{i}.mkv") for i in range(comtune.TUNE_SHOW_MIN_VIDEO_COUNT)]
            pool = Mock()
            callbacks = []

            def apply_async(func, args, kwargs, callback, error_callback):
                callbacks.append(callback)

            pool.apply_async.side_effect = apply_async
            ga = Mock()
            ga.best_solution.return_value = ([], 1, 0)
            ga.best_solutions = []
            ga.best_solutions_fitness = []
            stack.enter_context(patch.object(comtune, "ThreadPoolExecutor"))
            stack.enter_context(patch.object(comtune, "find_comskip_ini"))
            stack.enter_context(patch.object(comtune, "build_comskip_ini", return_value=defaults))
            stack.enter_context(patch.object(comtune, "setup_gad", return_value=(Mock(), [], [], [], Mock(), None)))
            stack.enter_context(patch.object(comtune, "generate_initial_solutions", return_value=[[]] * 500))
            stack.enter_context(patch.object(comtune.pygad, "GA", return_value=ga))
            stack.enter_context(patch.object(comtune.progress, "gauge"))
            stack.enter_context(patch.object(comtune, "write_ini_from_solution"))
            with open(os.path.join(workdir, "comskip.ini"), "w") as f:
                f.write(
                    f"[{comtune.INI_GROUP_VERSIONS}]\n"
                    f"{comtune.INI_ITEM_VERSIONS_VIDEO_STATS}={comtune.VERSION_VIDEO_STATS}\n"
                    f"{comtune.INI_ITEM_VERSIONS_GAD_TUNING}={comtune.VERSION_GAD_TUNING}\n"
                    "[Main Settings]\nmax_avg_brightness=1\ntest_brightness=1\n"
                    "max_brightness=1\nmax_volume=1\n"
                )
            self.assertTrue(comtune.is_tuned(workdir, workdir))
            comtune.tune_show(workdir, pool, files, workdir, False, 0, check_compute=False)
            marker = os.path.join(workdir, ".comtune-pending")
            self.assertTrue(os.path.exists(marker))
            self.assertEqual(len(files), len(callbacks))
            callbacks[0](7)
            for callback in callbacks[1:]:
                callback(0)
            self.assertTrue(os.path.exists(marker))
            self.assertFalse(comtune.is_tuned(workdir, workdir))
            with open(defaults, "w"):
                pass
            callbacks.clear()
            comtune.tune_show(workdir, pool, files, workdir, False, 0, check_compute=False)
            self.assertEqual(len(files), len(callbacks))
            for callback in callbacks[:-1]:
                callback(0)
            self.assertTrue(os.path.exists(marker))
            callbacks[-1](0)
            self.assertFalse(os.path.exists(marker))
            self.assertTrue(comtune.is_tuned(workdir, workdir))

    def test_config_default_membership_in_tied_best_solutions(self):
        for configured_default, expected in [("2", None), ("4", 2), ("1", None)]:
            with (
                self.subTest(configured_default=configured_default),
                tempfile.TemporaryDirectory() as workdir,
                ExitStack() as stack,
            ):
                defaults = os.path.join(workdir, "defaults.ini")
                with open(defaults, "w") as f:
                    f.write(f"[Main Settings]\ntest_gene={configured_default}\n")
                gene = Mock(
                    config=("Main Settings", "test_gene"), default_value=1, space=[1, 2, 3, 4], exclude_if_default=True
                )
                ga = Mock()
                ga.best_solution.return_value = ([2], 10, 0)
                ga.best_solutions = [[2], [3]]
                ga.best_solutions_fitness = [10, 10]
                stack.enter_context(patch.object(comtune, "ThreadPoolExecutor"))
                stack.enter_context(patch.object(comtune, "find_comskip_ini"))
                stack.enter_context(patch.object(comtune, "build_comskip_ini", return_value=defaults))
                stack.enter_context(
                    patch.object(comtune, "setup_gad", return_value=(Mock(), [gene], [gene.space], [int], Mock(), None))
                )
                stack.enter_context(patch.object(comtune, "generate_initial_solutions", return_value=[[2]] * 500))
                stack.enter_context(patch.object(comtune.pygad, "GA", return_value=ga))
                stack.enter_context(patch.object(comtune.progress, "gauge"))
                write = stack.enter_context(patch.object(comtune, "write_ini_from_solution"))
                files = [os.path.join(workdir, f"episode{i}.mkv") for i in range(comtune.TUNE_SHOW_MIN_VIDEO_COUNT)]
                comtune.tune_show(workdir, Mock(), files, workdir, False, 0, check_compute=False)
                self.assertEqual(expected, write.call_args.args[2][0])

    def test_cleanup_when_initial_solution_generation_fails(self):
        with tempfile.TemporaryDirectory() as workdir, ExitStack() as stack:
            defaults = os.path.join(workdir, "defaults.ini")
            with open(defaults, "w"):
                pass
            pool = stack.enter_context(patch.object(comtune, "ThreadPoolExecutor")).return_value
            tuning_progress = Mock()
            stack.enter_context(patch.object(comtune, "find_comskip_ini"))
            stack.enter_context(patch.object(comtune, "build_comskip_ini", return_value=defaults))
            stack.enter_context(
                patch.object(comtune, "setup_gad", return_value=(Mock(), [], [], [], tuning_progress, None))
            )
            stack.enter_context(
                patch.object(
                    comtune, "generate_initial_solutions", side_effect=RuntimeError("initial solutions failed")
                )
            )
            files = [os.path.join(workdir, f"episode{i}.mkv") for i in range(comtune.TUNE_SHOW_MIN_VIDEO_COUNT)]
            with self.assertRaisesRegex(RuntimeError, "initial solutions failed"):
                comtune.tune_show(workdir, Mock(), files, workdir, False, 0, check_compute=False)
            pool.shutdown.assert_called()
            tuning_progress.stop.assert_called_once()

    def test_season_dry_run_does_not_start_tuning(self):
        with patch.object(comtune, "build_comskip_ini") as build_ini, patch.object(comtune, "setup_gad") as setup_gad:
            comtune.tune_show("/season", Mock(), ["episode.mkv"] * 5, "/work", True, 0)
        build_ini.assert_not_called()
        setup_gad.assert_not_called()

    def test_single_file_dry_run_does_not_modify_files_or_video(self):
        with tempfile.TemporaryDirectory() as workdir:
            video = os.path.join(workdir, "episode.mkv")
            ini = os.path.join(workdir, "episode.comskip.ini")
            with open(video, "wb") as f:
                f.write(b"video")
            with open(ini, "w") as f:
                f.write("[Main Settings]\nmax_volume=123\n")
            with (
                patch.object(comtune, "find_comskip_starter_ini", return_value="starter.ini"),
                patch.object(comtune, "ensure_framearray"),
                patch.object(comtune, "compute_black_frame_tunings", return_value=(20, 500, 300)),
                patch.object(comtune, "comchap") as comchap,
            ):
                comtune.do_comtune(video, workdir=workdir, dry_run=True)
            with open(ini) as f:
                self.assertEqual("[Main Settings]\nmax_volume=123\n", f.read())
            with open(video, "rb") as f:
                self.assertEqual(b"video", f.read())
            comchap.assert_not_called()

    def test_single_file_reports_comchap_failure(self):
        with (
            patch.object(comtune, "find_comskip_starter_ini", return_value="starter.ini"),
            patch.object(comtune, "ensure_framearray"),
            patch.object(comtune, "compute_black_frame_tunings", return_value=(20, 500, 300)),
            patch.object(comtune, "write_ini"),
            patch.object(comtune, "comchap", return_value=7),
        ):
            self.assertNotEqual(0, comtune.do_comtune("episode.mkv", workdir="/work"))

    def test_fitness_generation_rejects_comchap_failure(self):
        with tempfile.TemporaryDirectory() as workdir:
            csv = os.path.join(workdir, "episode.csv")
            with open(csv, "w"):
                pass
            with patch.object(comtune, "ensure_framearray"), patch.object(comtune, "comchap", return_value=7):
                with self.assertRaises((subprocess.CalledProcessError, RuntimeError)):
                    comtune.csv_and_comchap_generate(
                        "episode.mkv", "season.ini", "fitness.ini", csv, workdir, {}, "episode.edl", False, False
                    )

    def _setup_gad_until_write(self, workdir, stats, ini_contents=None):
        files = [os.path.join(workdir, f"episode{i}.mkv") for i in range(comtune.TUNE_SHOW_MIN_VIDEO_COUNT)]
        if ini_contents is not None:
            with open(os.path.join(workdir, "comskip.ini"), "w") as f:
                f.write(ini_contents)
        thread_pool = Mock()
        thread_pool.submit.return_value.result.return_value = None
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(comtune.common, "find_input_info", side_effect=lambda f: {"format": {"filename": f}})
            )
            stack.enter_context(patch.object(comtune.common, "episode_info", return_value=(1, 1800, 1800)))
            stack.enter_context(patch.object(comtune.common, "is_from_dvr", return_value=True))
            stack.enter_context(patch.object(comtune.common, "get_common_episode_duration", return_value=1800))
            stack.enter_context(patch.object(comtune.common, "round_episode_duration", return_value=1800))
            stack.enter_context(patch.object(comtune, "get_expected_adjusted_duration", return_value=1200))
            stack.enter_context(patch.object(comtune, "find_comskip_starter_ini", return_value="starter.ini"))
            stack.enter_context(patch.object(comtune, "compute_black_frame_tunings", return_value=stats))
            stack.enter_context(patch.object(comtune.progress, "progress"))
            writer = stack.enter_context(
                patch.object(comtune, "write_ini", side_effect=RuntimeError("stop after write"))
            )
            with self.assertRaisesRegex(RuntimeError, "stop after write"):
                comtune.setup_gad(Mock(), thread_pool, files, workdir, check_compute=False)
            return writer.call_args.kwargs

    def test_season_volume_uses_volume_samples_independently(self):
        for stats, expected in [((20, 500, None), 500), ((20, None, 300), None)]:
            with self.subTest(stats=stats), tempfile.TemporaryDirectory() as workdir:
                self.assertEqual(expected, self._setup_gad_until_write(workdir, stats)["max_volume"])

    def test_season_ini_without_main_settings_is_tuned(self):
        with tempfile.TemporaryDirectory() as workdir:
            values = self._setup_gad_until_write(workdir, (20, 500, 300), "[Other]\nvalue=1\n")
            self.assertEqual(500, values["max_volume"])

    def test_cli_waits_for_workers_before_returning_on_time_limit(self):
        with tempfile.TemporaryDirectory() as workdir:
            video = os.path.join(workdir, "episode.mkv")
            with open(video, "w"):
                pass
            pool = Mock()
            callbacks = []
            pool.apply_async.side_effect = lambda *args, **kwargs: callbacks.append(kwargs["callback"])

            def join(_pool):
                for callback in callbacks:
                    callback(7)

            with (
                patch.object(comtune, "Pool", return_value=pool),
                patch.object(comtune.common, "pool_join_with_timeout", side_effect=join),
                patch.object(comtune.common, "is_video_file", return_value=True),
                patch.object(comtune.common, "find_input_info", return_value={}),
                patch.object(comtune.common, "is_from_dvr", return_value=True),
                patch.object(comtune, "is_tuned", return_value=False),
                patch.object(comtune.progress, "progress"),
                patch.object(comtune.time, "time", side_effect=[0, 2]),
            ):
                result = comtune.comtune_cli_run([video], False, workdir, 0, False, False, False, 1, 1)
            self.assertNotEqual(0, result)

    def test_cli_reports_worker_exception(self):
        with tempfile.TemporaryDirectory() as workdir:
            video = os.path.join(workdir, "episode.mkv")
            with open(video, "w"):
                pass
            pool = Mock()
            pool.apply_async.side_effect = lambda *args, **kwargs: kwargs["error_callback"](
                RuntimeError("worker failed")
            )
            with (
                patch.object(comtune, "Pool", return_value=pool),
                patch.object(comtune.common, "pool_join_with_timeout"),
                patch.object(comtune.common, "error_callback_dump"),
                patch.object(comtune.common, "is_video_file", return_value=True),
                patch.object(comtune.common, "find_input_info", return_value={}),
                patch.object(comtune.common, "is_from_dvr", return_value=True),
                patch.object(comtune, "is_tuned", return_value=False),
                patch.object(comtune.progress, "progress"),
            ):
                result = comtune.comtune_cli_run([video], False, workdir, 0, False, False, False, 0, 1)
            self.assertNotEqual(0, result)

    def test_cli_reports_season_exception(self):
        with tempfile.TemporaryDirectory() as workdir:
            season = os.path.join(workdir, "Season 1")
            os.mkdir(season)
            video = os.path.join(season, "episode.mkv")
            with open(video, "w"):
                pass
            with (
                patch.object(comtune, "Pool"),
                patch.object(comtune.common, "pool_join_with_timeout"),
                patch.object(
                    comtune.common,
                    "filter_video_files",
                    side_effect=lambda root, files: [video] if root == season else [],
                ),
                patch.object(comtune, "is_tuned", return_value=False),
                patch.object(comtune, "tune_show", side_effect=RuntimeError("season failed")),
                patch.object(comtune.progress, "progress"),
            ):
                result = comtune.comtune_cli_run([workdir], False, workdir, 0, False, False, False, 0, 1)
            self.assertNotEqual(0, result)


if __name__ == "__main__":
    unittest.main()
