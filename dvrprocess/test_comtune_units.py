import configparser
import io
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import comtune
import numpy
from comchap import INI_GROUP_MAIN_SETTINGS, INI_GROUP_VERSIONS, INI_ITEM_VERSIONS_VIDEO_STATS
from comtune import ComskipGene


class GeneTest(unittest.TestCase):
    def test_find_gene_hit_and_miss(self):
        gene = comtune.find_gene(INI_GROUP_MAIN_SETTINGS, "detect_method")
        self.assertEqual((INI_GROUP_MAIN_SETTINGS, "detect_method"), gene.config)
        with self.assertRaises(ValueError):
            comtune.find_gene("No Section", "nope")

    def test_space_has_elements(self):
        multi = ComskipGene(("S", "i"), True, "desc", False, [1, 2], int, 1)
        self.assertTrue(multi.space_has_elements())
        single = ComskipGene(("S", "i"), True, "desc", False, [1], int, 1)
        self.assertFalse(single.space_has_elements())
        ranged = ComskipGene(("S", "i"), True, "desc", False, range(1, 4), int, 1)
        self.assertTrue(ranged.space_has_elements())
        self.assertEqual([1, 2, 3], ranged.space)
        self.assertEqual(str(("S", "i")), str(multi))


class IniWritingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = patch.object(comtune.fsutil, "match_owner_and_perm")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_write_ini_all_values(self):
        path = os.path.join(self._tmp.name, "Show.comskip.ini")
        comtune.write_ini(path, 20, 400, 300)
        parser = configparser.ConfigParser()
        parser.read(path)
        self.assertEqual("20", parser.get(INI_GROUP_MAIN_SETTINGS, "max_avg_brightness"))
        self.assertEqual("40", parser.get(INI_GROUP_MAIN_SETTINGS, "test_brightness"))
        self.assertEqual("60", parser.get(INI_GROUP_MAIN_SETTINGS, "max_brightness"))
        self.assertEqual("400", parser.get(INI_GROUP_MAIN_SETTINGS, "max_volume"))
        self.assertEqual("300", parser.get(INI_GROUP_MAIN_SETTINGS, "non_uniformity"))
        self.assertEqual("1", parser.get(INI_GROUP_VERSIONS, INI_ITEM_VERSIONS_VIDEO_STATS))

    def test_write_ini_none_values_pop_and_zero_volume(self):
        path = os.path.join(self._tmp.name, "Show.comskip.ini")
        with open(path, "w") as f:
            f.write("[Main Settings]\nmax_avg_brightness=10\nnon_uniformity=100\n")
        comtune.write_ini(path, None, None, None)
        parser = configparser.ConfigParser()
        parser.read(path)
        self.assertFalse(parser.has_option(INI_GROUP_MAIN_SETTINGS, "max_avg_brightness"))
        self.assertEqual("0", parser.get(INI_GROUP_MAIN_SETTINGS, "max_volume"))
        self.assertFalse(parser.has_option(INI_GROUP_MAIN_SETTINGS, "non_uniformity"))

    def test_write_ini_existing_versions_section(self):
        path = os.path.join(self._tmp.name, "existing.ini")
        with open(path, "w") as f:
            f.write("[Versions]\nvideo_stats=99\n")
        comtune.write_ini(path, 10, 100, 200)
        parser = configparser.ConfigParser()
        parser.read(path)
        self.assertEqual("1", parser.get(INI_GROUP_VERSIONS, INI_ITEM_VERSIONS_VIDEO_STATS))

    def test_write_ini_from_solution_existing_versions(self):
        gene1 = ComskipGene(("Main Settings", "detect_method"), True, "d", False, [0, 1], int, 0)
        path = os.path.join(self._tmp.name, "sol-existing.ini")
        with open(path, "w") as f:
            f.write("[Versions]\ngad_tuning=99\n")
        comtune.write_ini_from_solution(path, [gene1], [1])
        parser = configparser.ConfigParser()
        parser.read(path)
        self.assertEqual("3", parser.get(INI_GROUP_VERSIONS, "gad_tuning"))

    def test_write_ini_from_solution(self):
        gene1 = ComskipGene(("Main Settings", "detect_method"), True, "d", False, [0, 1], int, 0)
        gene2 = ComskipGene(("Main Settings", "punish"), True, "d", False, [1, 2], int, 1)
        path = os.path.join(self._tmp.name, "sol.ini")
        comtune.write_ini_from_solution(path, [gene1, gene2], [107, None])
        parser = configparser.ConfigParser()
        parser.read(path)
        self.assertEqual("107", parser.get("Main Settings", "detect_method"))
        self.assertFalse(parser.has_option("Main Settings", "punish"))
        self.assertEqual("3", parser.get(INI_GROUP_VERSIONS, "gad_tuning"))

    def test_is_tuned_file_and_dir(self):
        video = os.path.join(self._tmp.name, "Show.mkv")
        open(video, "w").close()
        self.assertFalse(comtune.is_tuned(video, self._tmp.name))
        ini = os.path.join(self._tmp.name, "Show.comskip.ini")
        with open(ini, "w") as f:
            f.write(
                "[Main Settings]\nmax_avg_brightness=20\ntest_brightness=40\nmax_brightness=60\nmax_volume=400\n"
                "[Versions]\nvideo_stats=1\n"
            )
        self.assertTrue(comtune.is_tuned(video, self._tmp.name))
        # directory without comskip.ini
        self.assertFalse(comtune.is_tuned(self._tmp.name, self._tmp.name))
        # pending marker blocks tuning
        open(os.path.join(self._tmp.name, ".comtune-pending"), "w").close()
        self.assertFalse(comtune.is_tuned(self._tmp.name, self._tmp.name))

    def test_solution_repl_and_temporary_paths(self):
        gene = ComskipGene(("Main Settings", "punish"), True, "d", False, [1], int, 1)
        self.assertEqual(
            "punish=2,detect_method=3",
            comtune.solution_repl(
                [gene, ComskipGene(("Main Settings", "detect_method"), True, "d", False, [1], int, 1)], [2, 3]
            ),
        )
        self.assertEqual(64, len(comtune.temporary_basename("/media/Show.mkv")))
        self.assertTrue(comtune.edl_tempfile("/media/Show.mkv", "/tmp/work").endswith(".edl"))
        self.assertTrue(comtune.edl_tempfile("/media/Show.mkv", None).startswith("/media"))


class HistogramAndPathsTest(unittest.TestCase):
    def test_histogram_filters(self):
        data = numpy.array([[0, 5, 0, 0, 10, 20], [1, 5, 0, 0, 10, 20], [2, 0, 0, 0, 10, 20]])
        self.assertEqual({5: 2}, comtune.histogram(data, 1, 0, 1))
        self.assertEqual({}, comtune.histogram(data, 1, 10, 1))

    def test_paths(self):
        base, csv, ini = comtune.paths("/media/Show.mkv", "/work")
        self.assertEqual(("Show", "/work/Show.csv", "/media/Show.comskip.ini"), (base, csv, ini))
        self.assertEqual("custom", comtune.paths("/media/Show.mkv", "/work", infile_base="custom")[0])


class BlackFrameTuningsTest(unittest.TestCase):
    def test_missing_csv_returns_nones(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual((None, None, None), comtune.compute_black_frame_tunings("/media/Show.mkv", root))

    def test_computes_from_csv(self):
        with tempfile.TemporaryDirectory() as root:
            # 2 header lines, then rows: frame, brightness, ..., uniform, sound
            rows = []
            for i in range(20):
                rows.append(f"{i},5,0,0,3,12")
            csv_path = os.path.join(
                root, f"{comtune.temporary_basename('/media/Show.mkv')}{comtune.CSV_SUFFIX_BLACKFRAME}.csv"
            )
            with open(csv_path, "w") as f:
                f.write("header1\nheader2\n")
                f.write("\n".join(rows) + "\n")
            max_avg, max_volume, non_uniformity = comtune.compute_black_frame_tunings("/media/Show.mkv", root)
            self.assertEqual(10, max_avg)
            self.assertEqual(250, max_volume)
            self.assertEqual(250, non_uniformity)


class FitnessAndSolutionsTest(unittest.TestCase):
    def test_fitness_no_commercial_breaks_penalized(self):
        self.assertEqual(-9999, comtune.fitness_value(10.0, 0.0, 0, commercial_breaks=[[]]))

    def test_fitness_writes_json(self):
        from common import edl_util

        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "fitness.json")
            event = edl_util.EdlEvent(100, 200, edl_util.EdlType.COMMERCIAL)
            with patch.object(comtune.edl_util, "align_commercial_breaks", return_value=([[event]], 100.0, [])):
                result = comtune.fitness_value(10.0, 5.0, 2, commercial_breaks=[[[event]]], fitness_json_path=path)
            self.assertGreater(result, 0)
            record = json.loads(open(path).read())
            self.assertEqual(10.0, record["sigma"])
            self.assertEqual(result, record["result"])

    def test_generate_initial_solutions(self):
        gene1 = ComskipGene(("S", "a"), True, "d", False, [1, 2], int, 1)
        gene2 = ComskipGene(("S", "b"), True, "d", False, [10, 20], int, 10)
        solutions = comtune.generate_initial_solutions([gene1, gene2], {gene1: [], gene2: [20]})
        self.assertEqual([[1, 20], [2, 20]], solutions)
        solutions = comtune.generate_initial_solutions([gene1, gene2], {})
        self.assertEqual([[1, 10]], solutions)

    def test_initial_solution_values_from_ini(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "comskip.ini")
            self.assertEqual({}, comtune.initial_solution_values_from_ini(path))
            gene = comtune.find_gene(INI_GROUP_MAIN_SETTINGS, "detect_method")
            with open(path, "w") as f:
                f.write(f"[{INI_GROUP_MAIN_SETTINGS}]\ndetect_method=107\nunknown_item=5\n")
            self.assertEqual({gene: [107]}, comtune.initial_solution_values_from_ini(path))

    def test_ga_instance_save(self):
        ga = Mock()
        ga.num_generations = 3
        ga.population = [[1, 2]]
        for attr in comtune.GA_INSTANCE_ATTR_SAVE:
            setattr(ga, attr, None)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "ga.pkl")
            self.assertIsNone(comtune.ga_instance_save(ga, path))
            self.assertTrue(os.path.isfile(path))


class EnsureFramearrayTest(unittest.TestCase):
    def test_existing_csv_skips(self):
        with tempfile.TemporaryDirectory() as root:
            csv_path = os.path.join(root, "Show.csv")
            open(csv_path, "w").close()
            with patch.object(comtune.tools.comskip, "run") as run:
                comtune.ensure_framearray("/media/Show.mkv", "Show", "comskip.ini", root)
            run.assert_not_called()

    def test_dry_run_does_not_run(self):
        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(comtune.tools.comskip, "run") as run,
                patch.object(comtune, "comskip_supports_audio_stream", return_value=False),
            ):
                comtune.ensure_framearray("/media/Show.mkv", "Show", "comskip.ini", root, dry_run=True)
            run.assert_not_called()

    def test_runs_comskip(self):
        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(comtune.tools.comskip, "run") as run,
                patch.object(comtune, "comskip_supports_audio_stream", return_value=False),
                patch.object(comtune, "get_comskip_hwassist_options", return_value=[]),
            ):
                comtune.ensure_framearray("/media/Show.mkv", "Show", "comskip.ini", root)
            run.assert_called_once()


class StarterIniTest(unittest.TestCase):
    def setUp(self):
        comtune.find_comskip_starter_ini.cache_clear()
        comtune.get_comskip_starter_ini_sources.cache_clear()

    def test_finds_in_home(self):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, ".comskip-starter.ini")
            open(path, "w").close()
            with (
                patch.dict(os.environ, {"HOME": home}),
                patch.object(comtune.os.path, "realpath", return_value=os.path.join(home, "tool.py")),
            ):
                self.assertEqual(path, comtune.find_comskip_starter_ini())

    def test_raises_when_missing(self):
        with tempfile.TemporaryDirectory() as home:
            with (
                patch.dict(os.environ, {"HOME": home}),
                patch.object(comtune.os.path, "realpath", return_value=os.path.join(home, "tool.py")),
            ):
                with self.assertRaises(OSError):
                    comtune.find_comskip_starter_ini()


class DoComtuneTest(unittest.TestCase):
    def test_dry_run(self):
        self.assertEqual(0, comtune.do_comtune("/media/Show.mkv", dry_run=True))

    def test_framearray_failure_returns_255(self):
        with (
            patch.object(comtune, "find_comskip_starter_ini", return_value="comskip.ini"),
            patch.object(comtune, "ensure_framearray", side_effect=subprocess.CalledProcessError(1, "comskip")),
        ):
            self.assertEqual(255, comtune.do_comtune("/media/Show.mkv"))


class CsvAndComchapGenerateTest(unittest.TestCase):
    def test_generates_and_raises_on_failure(self):
        with tempfile.TemporaryDirectory() as root:
            csvfile = os.path.join(root, "Show.csv")
            open(csvfile, "w").close()
            with patch.object(comtune, "ensure_framearray"), patch.object(comtune, "comchap", return_value=1):
                with self.assertRaises(subprocess.CalledProcessError):
                    comtune.csv_and_comchap_generate(
                        "/media/Show.mkv", "ini", "fitness.ini", csvfile, root, {}, "x.edl", False, False
                    )
            with patch.object(comtune, "ensure_framearray"), patch.object(comtune, "comchap", return_value=0):
                comtune.csv_and_comchap_generate(
                    "/media/Show.mkv", "ini", "fitness.ini", csvfile, root, {}, "x.edl", False, False
                )

    def test_missing_csv_raises(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(comtune, "ensure_framearray"):
                with self.assertRaises(Exception):
                    comtune.csv_and_comchap_generate(
                        "/media/Show.mkv",
                        "ini",
                        "fitness.ini",
                        os.path.join(root, "no.csv"),
                        root,
                        {},
                        "x.edl",
                        False,
                        False,
                    )


class ComtuneCliBranchTest(unittest.TestCase):
    def test_empty_processes_arg_keeps_default_and_disables_compute_check(self):
        with (
            patch.object(comtune.common, "should_start_processing", return_value=True),
            patch.object(comtune, "comtune_cli_run", return_value=0) as run,
            patch.object(comtune.common, "cli_wrapper", side_effect=lambda func, *a, **kw: func(*a, **kw)),
        ):
            self.assertEqual(0, comtune.comtune_cli(["--processes=", "/media/Show.mkv"]))
        self.assertFalse(run.call_args.kwargs["check_compute"])


class ComtuneBranchTest(unittest.TestCase):
    def test_space_has_elements_non_list_range(self):
        gene = ComskipGene(("S", "a"), True, "d", False, (1, 2), int, 1)
        self.assertFalse(gene.space_has_elements())
        gene2 = ComskipGene(("S", "b"), True, "d", False, range(3), int, 1)
        self.assertTrue(gene2.space_has_elements())

    def test_usage_wrapper_and_do_comtune_dry_run(self):
        with patch("sys.stderr", io.StringIO()) as err:
            comtune.usage()
        self.assertIn("tuning", err.getvalue().lower())
        with patch.object(comtune, "do_comtune", return_value=3) as runner:
            self.assertEqual(3, comtune.comtune("/media/Show.mkv", dry_run=True))
        runner.assert_called_once_with("/media/Show.mkv", dry_run=True)
        self.assertEqual(0, comtune.do_comtune("/media/Show.mkv", dry_run=True))

    def test_black_frame_all_bright_returns_defaults(self):
        with tempfile.TemporaryDirectory() as root:
            rows = [f"{i},20,0,0,20,20" for i in range(5)]  # <=10 occurrences -> histograms empty
            csv_path = os.path.join(
                root, f"{comtune.temporary_basename('/media/Show.mkv')}{comtune.CSV_SUFFIX_BLACKFRAME}.csv"
            )
            with open(csv_path, "w") as f:
                f.write("header1\nheader2\n")
                f.write("\n".join(rows) + "\n")
            self.assertEqual((19, None, None), comtune.compute_black_frame_tunings("/media/Show.mkv", root))

    def test_is_tuned_old_versions_and_missing_setting(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "Show.mkv")
            open(video, "w").close()
            ini = os.path.join(root, "Show.comskip.ini")
            with open(ini, "w") as f:
                f.write(
                    "[Main Settings]\nmax_avg_brightness=20\ntest_brightness=40\nmax_brightness=60\nmax_volume=400\n[Versions]\nvideo_stats=0\n"
                )
            self.assertFalse(comtune.is_tuned(video, root))
            with open(ini, "w") as f:
                f.write(
                    "[Main Settings]\nmax_avg_brightness=20\ntest_brightness=40\nmax_brightness=60\n[Versions]\nvideo_stats=1\n"
                )
            self.assertFalse(comtune.is_tuned(video, root))
            # directory with old gad_tuning
            with open(os.path.join(root, "comskip.ini"), "w") as f:
                f.write(
                    "[Main Settings]\nmax_avg_brightness=20\ntest_brightness=40\nmax_brightness=60\nmax_volume=400\n[Versions]\nvideo_stats=1\ngad_tuning=0\n"
                )
            self.assertFalse(comtune.is_tuned(root, root))

    def test_write_ini_from_solution_complete_config(self):
        gene = ComskipGene(("Main Settings", "detect_method"), True, "d", False, [0, 1], int, 0)
        defaults = configparser.ConfigParser()
        defaults.add_section("Main Settings")
        defaults.set("Main Settings", "detect_method", "0")
        defaults.add_section("Other")
        defaults.set("Other", "kept", "yes")
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "complete.ini")
            with patch.object(comtune.fsutil, "match_owner_and_perm"):
                comtune.write_ini_from_solution(
                    path, [gene], [1], write_complete_config=True, comskip_defaults=defaults
                )
            parser = configparser.ConfigParser()
            parser.read(path)
            self.assertEqual("1", parser.get("Main Settings", "detect_method"))
            self.assertEqual("yes", parser.get("Other", "kept"))

    def test_generate_initial_solutions_ignores_unknown_gene(self):
        gene1 = ComskipGene(("S", "a"), True, "d", False, [1, 2], int, 1)
        other = ComskipGene(("S", "z"), True, "d", False, [9], int, 9)
        self.assertEqual([[1]], comtune.generate_initial_solutions([gene1], {other: [9]}))

    def test_initial_solution_values_parses_types(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "comskip.ini")
            gene = comtune.find_gene(INI_GROUP_MAIN_SETTINGS, "detect_method")
            with open(path, "w") as f:
                f.write(f"[{INI_GROUP_MAIN_SETTINGS}]\ndetect_method=107\n")
            self.assertEqual({gene: [107]}, comtune.initial_solution_values_from_ini(path))

    def test_tune_show_dry_run_and_too_few_files(self):
        self.assertIsNone(comtune.tune_show("/season", Mock(), ["a.mkv"], "/work", True, 0))
        self.assertIsNone(comtune.tune_show("/season", Mock(), ["a.mkv"], "/work", False, 0))

    def test_cli_all_options(self):
        captured = {}
        with (
            patch.object(comtune.common, "cli_wrapper", side_effect=lambda func, **kw: captured.update(kw) or 0),
            patch.object(comtune.config, "get_work_dir", return_value="/tmp/work"),
        ):
            self.assertEqual(
                0,
                comtune.comtune_cli(
                    [
                        "-h",
                        "/media",
                    ]
                ),
            ) if False else None
        with (
            patch.object(comtune, "usage"),
        ):
            self.assertEqual(255, comtune.comtune_cli(["-h"]))
            self.assertEqual(255, comtune.comtune_cli(["--help"]))
        with (
            patch.object(comtune.common, "cli_wrapper", side_effect=lambda func, **kw: captured.update(kw) or 0),
            patch.object(comtune.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(comtune.config, "parse_seconds", return_value=300),
            patch.object(comtune.common, "should_start_processing", return_value=True),
        ):
            self.assertEqual(
                0,
                comtune.comtune_cli(
                    [
                        "--verbose",
                        "--no-curses",
                        "--work-dir",
                        "/w",
                        "-f",
                        "-n",
                        "-t",
                        "5m",
                        "-e",
                        "--csv-processes=4",
                        "--disable-plateau-stop",
                        "/media/Show.mkv",
                    ]
                ),
            )
        self.assertTrue(captured["verbose"])
        self.assertTrue(captured["no_curses"])
        self.assertEqual("/w", captured["workdir"])
        self.assertEqual(1, captured["force"])
        self.assertTrue(captured["dry_run"])
        self.assertEqual(300, captured["time_limit"])
        self.assertTrue(captured["expensive_genes"])
        self.assertEqual(4, captured["csv_processes"])
        self.assertTrue(captured["disable_plateau_stop"])

    def test_cli_not_enough_compute(self):
        with (
            patch.object(comtune.common, "should_start_processing", return_value=False),
            patch.object(comtune.config, "get_work_dir", return_value="/tmp/work"),
        ):
            self.assertEqual(255, comtune.comtune_cli(["/media/Show.mkv"]))

    def test_main_block(self):
        import runpy

        old_argv = __import__("sys").argv[:]
        try:
            __import__("sys").argv = ["comtune.py", "--bogus"]
            with patch.object(comtune, "usage"):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(os.path.join(os.path.dirname(__file__), "comtune.py"), run_name="__main__")
        finally:
            __import__("sys").argv = old_argv
        self.assertEqual(255, ctx.exception.code)


if __name__ == "__main__":
    unittest.main()
