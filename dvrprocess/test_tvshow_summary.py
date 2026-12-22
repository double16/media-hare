import importlib.util
import io
import os
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import common
from imdb import IMDbDataAccessError


def _load():
    spec = importlib.util.spec_from_file_location(
        "tvshow_summary", os.path.join(os.path.dirname(__file__), "tvshow-summary.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SECTIONS = '<MediaContainer><Directory type="show" key="1" title="TV"/><Directory type="show" key="2" title="DVR"/></MediaContainer>'
SECTION_ALL = '<MediaContainer><Directory type="show" key="/library/metadata/10/children" title="Show" year="2020"/></MediaContainer>'
EPISODES = (
    '<MediaContainer><Video type="episode" key="/library/metadata/100" index="1" parentIndex="1" duration="2700000" title="Pilot">'
    '<Media videoCodec="h264" audioCodec="aac" videoResolution="1080" videoFrameRate="25" bitrate="4000">'
    '<Part size="1000000"/></Media></Video>'
    '<Video type="episode" key="/library/metadata/101" index="2" parentIndex="1" title="Second">'
    "<Media/></Video></MediaContainer>"
)


class TvshowSummaryTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _responses(self):
        return {
            "http://plex/library/sections": SECTIONS,
            "http://plex/library/sections/1/all": SECTION_ALL,
            "http://plex/library/metadata/10/allLeaves": EPISODES,
        }

    def test_read_from_api(self):
        with patch.object(self.mod.requests, "get", side_effect=lambda url: Mock(text=self._responses()[url])):
            result = self.mod.read_from_api("http://plex")
        self.assertIn("Show", result)
        self.assertEqual(2, len(result["Show"]))
        entry = result["Show"][0]
        self.assertEqual(("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 1000000), entry)
        self.assertIsNone(result["Show"][1][5])

    def test_read_from_api_limit(self):
        with patch.object(self.mod.requests, "get", side_effect=lambda url: Mock(text=self._responses()[url])):
            self.assertEqual(1, len(self.mod.read_from_api("http://plex", limit=1)))

    def test_sort_and_csv(self):
        shows = {
            "Show": [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)],
            "The Other": [("TV", "The Other", "2021", 1, 1, 30, "h264", "aac", "720", "2000", 25.0, 50)],
        }
        output = io.StringIO()
        self.mod.print_episode_csv(shows, output)
        self.assertEqual(3, len(output.getvalue().strip().splitlines()))
        self.assertEqual("S01", self.mod.format_season(1))
        self.assertEqual("S01E02", self.mod.format_episode(1, 2))

    def test_hash_and_cache_json(self):
        self.assertEqual(
            __import__("hashlib").sha256(b"Show,2020").hexdigest(),
            self.mod.hash_str_sha256(["Show", None, "2020"]),
        )
        with patch.object(self.mod, "os") as mock_os:
            mock_os.path.isfile.return_value = False
            self.assertIsNone(self.mod.read_cached_json("/cache", "x.json"))
        with tempfile.TemporaryDirectory() as root:
            self.mod.write_cached_json(root, "x.json", {"a": 1})
            self.assertEqual({"a": 1}, self.mod.read_cached_json(root, "x.json", consider_expiry=False))
            self.assertEqual({"a": 1}, self.mod.read_cached_json(root, "x.json"))
            old = time.time() - 100 * 86400
            os.utime(os.path.join(root, "x.json"), (old, old))
            self.assertIsNone(self.mod.read_cached_json(root, "x.json"))

    def test_infer_show_stats(self):
        show = [
            ("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100),
            ("TV", "Show", "2020", 2, 3, 45, "h264", "aac", "1080", "4000", 25.0, 100),
        ]
        stats = self.mod.infer_show_stats(show)
        self.assertEqual([1, 2], stats["seasons"])
        self.assertEqual([1, 2, 3], stats["episodes"]["1"])

    def test_completion_percent_and_missing(self):
        show = [
            ("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100),
            ("TV", "Show", "2020", 1, 3, 45, "h264", "aac", "1080", "4000", 25.0, 100),
        ]
        completed, missing = self.mod.completion(show, None)
        self.assertEqual(66, completed)
        self.assertEqual(["S01E02"], missing)

    def test_completion_collapses_missing_seasons(self):
        show = [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        with patch.object(
            self.mod,
            "get_show_stats",
            return_value={"seasons": [1, 2, 3], "episodes": {"1": [1], "2": [1, 2], "3": [1]}},
        ):
            completed, missing = self.mod.completion(show, None)
        self.assertEqual(25, completed)
        self.assertEqual(["S02-S03"], missing)

    def test_get_show_stats_without_cache_dir(self):
        show = [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        self.assertEqual(self.mod.infer_show_stats(show), self.mod.get_show_stats(show, None))

    def test_imdb_get_movie_id_uses_cache_and_search(self):
        show = [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(self.mod.imdb_get_movie_id(show, None))
            self.mod.ia = Mock()
            self.mod.ia.search_movie.return_value = [Mock(movieID="tt123")]
            self.assertEqual("tt123", self.mod.imdb_get_movie_id(show, root))
            # second call reads the cache
            self.mod.ia.search_movie.reset_mock()
            self.assertEqual("tt123", self.mod.imdb_get_movie_id(show, root))
            self.mod.ia.search_movie.assert_not_called()

    def test_get_show_stats_with_imdb(self):
        show = [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        with tempfile.TemporaryDirectory() as root:
            self.mod.ia = Mock()
            self.mod.ia.search_movie.return_value = [Mock(movieID="tt123")]
            self.mod.ia.get_movie.return_value = {
                "episodes": {"-1": {"1": {}}, "1": {"1": {}, "2": {}}, "2": {"1": {}}}
            }
            stats = self.mod.get_show_stats(show, root)
            self.assertEqual(["1", "2"], stats["seasons"])
            self.assertEqual(["1", "2"], stats["episodes"]["1"])

    def test_get_show_stats_imdb_error_falls_back(self):
        show = [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        with tempfile.TemporaryDirectory() as root:
            self.mod.ia = Mock()
            self.mod.ia.search_movie.side_effect = IMDbDataAccessError("offline")
            self.assertEqual(self.mod.infer_show_stats(show), self.mod.get_show_stats(show, root))

    def test_cli_bad_option_and_dispatch(self):
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(2, self.mod.tvshow_summary_cli(["--bogus"]))
            self.assertEqual(2, self.mod.tvshow_summary_cli(["-h"]))
        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(common, "get_plex_url", return_value="http://plex"),
                patch.object(self.mod, "read_from_api", return_value={}),
                patch.object(self.mod.config, "get_work_dir", return_value=root),
            ):
                self.assertEqual(0, self.mod.tvshow_summary_cli(["-u", "http://plex", "-t", root]))
            self.assertTrue(os.path.isdir(root))

    def test_read_cached_json_old_year_recent_mtime(self):
        with tempfile.TemporaryDirectory() as root:
            data = {"year": 2000, "expected": {"seasons": [1], "episodes": {"1": [1]}}}
            self.mod.write_cached_json(root, "x.json", data)
            self.assertEqual(data, self.mod.read_cached_json(root, "x.json"))

    def test_imdb_get_movie_id_no_year_and_no_results(self):
        show = [("TV", "Show", None, 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(self.mod.imdb_get_movie_id(show, root))
        show[0] = ("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)
        with tempfile.TemporaryDirectory() as root:
            self.mod.ia = Mock()
            self.mod.ia.search_movie.return_value = []
            self.assertIsNone(self.mod.imdb_get_movie_id(show, root))

    def test_get_show_stats_from_cache_and_fallbacks(self):
        show = [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        with tempfile.TemporaryDirectory() as root:
            filename = f"episodes-{self.mod.hash_str_sha256(['Show', '2020'])}.json"
            self.mod.write_cached_json(root, filename, {"expected": {"seasons": [9], "episodes": {"9": [1]}}})
            self.assertEqual({"seasons": [9], "episodes": {"9": [1]}}, self.mod.get_show_stats(show, root))
        with tempfile.TemporaryDirectory() as root:
            self.mod.ia = None
            self.assertEqual(self.mod.infer_show_stats(show), self.mod.get_show_stats(show, root))
        with tempfile.TemporaryDirectory() as root:
            self.mod.ia = Mock()
            self.mod.ia.search_movie.return_value = [Mock(movieID="tt123")]
            self.mod.ia.get_movie.return_value = {"main": {}}
            self.assertEqual(self.mod.infer_show_stats(show), self.mod.get_show_stats(show, root))

    def test_completion_collapses_missing_episodes(self):
        show = [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]
        with patch.object(
            self.mod,
            "get_show_stats",
            return_value={"seasons": [1], "episodes": {"1": [1, 2, 3, 4]}},
        ):
            completed, missing = self.mod.completion(show, None)
        self.assertEqual(25, completed)
        self.assertEqual(["S01E02-S01E04"], missing)

    def test_print_completion_csv(self):
        shows = {"Show": [("TV", "Show", "2020", 1, 1, 45, "h264", "aac", "1080", "4000", 25.0, 100)]}
        output = io.StringIO()
        self.mod.print_completion_csv(shows, output, None)
        self.assertIn('"Show",', output.getvalue())
        self.assertIn("100%", output.getvalue())

    def test_cli_writes_episode_and_completion_files(self):
        with tempfile.TemporaryDirectory() as root:
            episode_csv = os.path.join(root, "episodes.csv")
            completion_csv = os.path.join(root, "completion.csv")
            with (
                patch.object(common, "get_plex_url", return_value="http://plex"),
                patch.object(self.mod, "read_from_api", return_value={}),
                patch.object(self.mod.config, "get_work_dir", return_value=root),
            ):
                self.assertEqual(0, self.mod.tvshow_summary_cli(["-e", episode_csv, "-c", completion_csv, "-t", root]))
            self.assertIn("Show", open(episode_csv).read())
            self.assertIn("Show", open(completion_csv).read())

    def test_main_block(self):
        import runpy

        old_argv = __import__("sys").argv[:]
        try:
            __import__("sys").argv = ["tvshow-summary.py", "--bogus"]
            with patch.object(common, "setup_cli"), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(os.path.join(os.path.dirname(__file__), "tvshow-summary.py"), run_name="__main__")
        finally:
            __import__("sys").argv = old_argv
        self.assertEqual(2, ctx.exception.code)


if __name__ == "__main__":
    unittest.main()
