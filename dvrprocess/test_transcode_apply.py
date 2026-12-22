import importlib.util
import io
import os
import unittest
from subprocess import CalledProcessError
from unittest.mock import Mock, patch

import common
import requests


def _load():
    spec = importlib.util.spec_from_file_location(
        "transcode_apply", os.path.join(os.path.dirname(__file__), "transcode-apply.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FileInfo:
    def __init__(self, path, item_key="/library/metadata/1", library="1"):
        self.host_file_path = path
        self.item_key = item_key
        self.library = library


class TranscodeApplyTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_processes_and_analyzes_changed_file(self):
        info = FileInfo("/media/Show.mkv")
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=[info]),
            patch.object(self.mod, "dvr_post_process", return_value=0),
            patch.object(os, "stat", side_effect=[Mock(st_size=100), Mock(st_size=200)]),
            patch.object(os.path, "exists", return_value=True),
            patch.object(requests, "put") as put,
        ):
            self.assertEqual(0, self.mod.transcode_apply("http://plex"))
        put.assert_called_once_with("http://plex/library/metadata/1/analyze")

    def test_dry_run_skips_http(self):
        info = FileInfo("/media/Show.mkv")
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=[info]),
            patch.object(self.mod, "dvr_post_process", return_value=0),
            patch.object(os, "stat", return_value=Mock(st_size=100)),
            patch.object(os.path, "exists", return_value=True),
            patch.object(requests, "put") as put,
        ):
            self.mod.transcode_apply("http://plex", dry_run=True)
        put.assert_not_called()

    def test_library_refresh_when_file_disappears(self):
        info = FileInfo("/media/Show.mkv")
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=[info]),
            patch.object(self.mod, "dvr_post_process", return_value=0),
            patch.object(os, "stat", return_value=Mock(st_size=100)),
            patch.object(os.path, "exists", return_value=False),
            patch.object(requests, "get") as get,
        ):
            self.mod.transcode_apply("http://plex")
        get.assert_called_once_with("http://plex/library/sections/1/refresh")

    def test_limit_and_post_process_errors(self):
        infos = [FileInfo("/media/A.mkv"), FileInfo("/media/B.mkv")]
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=infos),
            patch.object(self.mod, "dvr_post_process", side_effect=[CalledProcessError(1, "x"), FileExistsError()]),
            patch.object(os, "stat", return_value=Mock(st_size=100)),
            patch.object(os.path, "exists", return_value=True),
        ):
            self.assertEqual(0, self.mod.transcode_apply(None, limit=1))

    def test_no_plex_url_skips_http(self):
        info = FileInfo("/media/Show.mkv", item_key=None, library=None)
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=[info]),
            patch.object(self.mod, "dvr_post_process", return_value=0),
            patch.object(os, "stat", return_value=Mock(st_size=100)),
            patch.object(os.path, "exists", return_value=True),
            patch.object(requests, "put") as put,
        ):
            self.mod.transcode_apply(None)
        put.assert_not_called()

    def test_should_transcode_run(self):
        with (
            patch.object(common, "core_count", return_value=2),
            patch.object(self.mod.hwaccel, "find_hwaccel_method", return_value=self.mod.hwaccel.HWAccelMethod.NONE),
        ):
            self.assertFalse(self.mod.should_transcode_run())
        with (
            patch.object(common, "core_count", return_value=8),
            patch.object(common, "should_start_processing", return_value=True),
        ):
            self.assertTrue(self.mod.should_transcode_run())

    def test_cli_bad_option_and_help(self):
        with patch.object(self.mod, "usage"):
            self.assertEqual(2, self.mod.transcode_apply_cli(["--bogus"]))
            self.assertEqual(2, self.mod.transcode_apply_cli(["-h"]))

    def test_cli_dispatches_to_cli_wrapper(self):
        captured = {}

        def fake_wrapper(func, *args, **kwargs):
            captured["func"] = func
            captured["args"] = args
            captured["kwargs"] = kwargs

        with (
            patch.object(common, "get_plex_url", return_value="http://plex"),
            patch.object(common, "check_already_running", return_value=False),
            patch.object(self.mod, "should_transcode_run", return_value=True),
            patch.object(common, "cli_wrapper", side_effect=fake_wrapper),
        ):
            self.assertEqual(
                0,
                self.mod.transcode_apply_cli(
                    [
                        "-n",
                        "-u",
                        "http://other",
                        "-v",
                        "h264,h265",
                        "-a",
                        "opus",
                        "-f",
                        "25",
                        "--maxres",
                        "720",
                        "--verbose",
                        "--limit",
                        "3",
                    ]
                ),
            )
        self.assertIs(self.mod.transcode_apply, captured["func"])
        self.assertEqual("http://other", captured["args"][0])
        self.assertEqual(["h264", "h265"], captured["kwargs"]["desired_video_codecs"])
        self.assertEqual(["opus"], captured["kwargs"]["desired_audio_codecs"])
        self.assertEqual(720, captured["kwargs"]["max_resolution"])
        self.assertEqual(3, captured["kwargs"]["limit"])
        self.assertTrue(captured["kwargs"]["dry_run"])
        self.assertTrue(captured["kwargs"]["verbose"])

    def test_cli_already_running_and_no_compute(self):
        with patch.object(common, "check_already_running", return_value=True):
            self.assertEqual(0, self.mod.transcode_apply_cli([]))
        with (
            patch.object(common, "check_already_running", return_value=False),
            patch.object(self.mod, "should_transcode_run", return_value=False),
            patch("sys.stderr", io.StringIO()),
        ):
            self.assertEqual(255, self.mod.transcode_apply_cli([]))

    def test_cli_media_paths_clear_plex_url(self):
        captured = {}
        with (
            patch.object(common, "get_plex_url", return_value="http://plex"),
            patch.object(common, "check_already_running", return_value=False),
            patch.object(self.mod, "should_transcode_run", return_value=True),
            patch.object(common, "cli_wrapper", side_effect=lambda func, *a, **kw: captured.update(args=a, kwargs=kw)),
        ):
            self.mod.transcode_apply_cli(["/media/Show.mkv"])
        self.assertIsNone(captured["args"][0])
        self.assertEqual(["/media/Show.mkv"], captured["kwargs"]["media_paths"])


if __name__ == "__main__":
    unittest.main()
