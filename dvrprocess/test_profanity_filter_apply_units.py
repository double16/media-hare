import importlib.util
import io
import os
import tempfile
import unittest
from unittest.mock import patch

import common
import requests
from common import constants
from find_need_transcode import TranscodeFileInfo


def _load():
    spec = importlib.util.spec_from_file_location(
        "profanity_filter_apply", os.path.join(os.path.dirname(__file__), "profanity-filter-apply.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tfi(path, tags, streams=None):
    return TranscodeFileInfo(
        file_name=os.path.basename(path),
        host_file_path=path,
        item_key=None,
        video_resolution=1080,
        runtime=3600,
        tags=tags,
        streams=streams,
    )


class FakeAsyncResult:
    def __init__(self, result=0, side_effect=None):
        self._result = result
        self._side_effect = side_effect
        self._calls = 0

    def get(self, timeout=None):
        self._calls += 1
        if isinstance(self._side_effect, list):
            effect = self._side_effect.pop(0) if self._side_effect else None
            if effect:
                raise effect
        elif self._side_effect:
            raise self._side_effect
        return self._result


class FakePool:
    def __init__(self, processes=1):
        self.results = []

    def apply_async(self, func, args, kwargs):
        self.results.append((func, args, kwargs))
        return FakeAsyncResult(0)

    def close(self):
        pass

    def terminate(self):
        pass


class SelectorTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _run_selector(self, items, selectors=None, **patches):
        with (
            patch.object(self.mod, "compute_filter_hash", return_value="hash1"),
            patch.object(self.mod, "is_filter_version_outdated", return_value=patches.pop("outdated", False)),
            patch.object(self.mod, "needs_ocr_with_filter_skipped", return_value=patches.pop("needs_ocr", True)),
            patch.object(self.mod.common, "find_input_info", return_value={"streams": []}),
        ):
            return list(getattr(self.mod, "__profanity_filter_selector")(iter(items), selectors))

    def test_selector_priorities_and_exclusions(self):
        items = [
            _tfi("/media/Unfiltered.mkv", {}),
            _tfi("/media/OtherHash.mkv", {constants.K_FILTER_HASH: "other"}),
            _tfi("/media/Current.mkv", {constants.K_FILTER_HASH: "hash1"}),
            _tfi("/media/Skipped.mkv", {constants.K_FILTER_SKIP: "true"}),
            _tfi("/media/OldVersion.mkv", {constants.K_FILTER_HASH: "hash1"}),
        ]
        selected = self._run_selector(items, outdated=False)
        names = [os.path.basename(item.host_file_path) for item in selected]
        self.assertIn("Unfiltered.mkv", names)
        self.assertIn("OtherHash.mkv", names)
        self.assertIn("Skipped.mkv", names)
        self.assertNotIn("Current.mkv", names)
        self.assertNotIn("OldVersion.mkv", names)

    def test_selector_new_version_priority(self):
        items = [_tfi("/media/OldVersion.mkv", {constants.K_FILTER_HASH: "hash1"})]
        selected = self._run_selector(items, outdated=True)
        self.assertEqual(["OldVersion.mkv"], [os.path.basename(item.host_file_path) for item in selected])

    def test_selector_filtered_by_choice(self):
        items = [
            _tfi("/media/Unfiltered.mkv", {}),
            _tfi("/media/OtherHash.mkv", {constants.K_FILTER_HASH: "other"}),
        ]
        selected = self._run_selector(items, selectors={self.mod.ProfanityFilterSelector.config_change})
        self.assertEqual(["OtherHash.mkv"], [os.path.basename(item.host_file_path) for item in selected])

    def test_selector_producer_exception_propagates(self):
        def bad_generator():
            yield _tfi("/media/Show.mkv", {})
            raise RuntimeError("boom")

        with patch.object(self.mod, "compute_filter_hash", return_value="hash1"):
            with self.assertRaises(RuntimeError):
                list(getattr(self.mod, "__profanity_filter_selector")(bad_generator()))


class ProfanityFilterApplyTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_dry_run_lists_items(self):
        items = [_tfi("/media/Show.mkv", {})]
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=iter(items)),
            patch.object(self.mod, "compute_filter_hash", return_value="hash1"),
        ):
            self.assertEqual(0, self.mod.profanity_filter_apply(["/media"], dry_run=True))

    def test_processes_items_with_pool(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"x" * 100)
            items = [_tfi(path, {})]
            with (
                patch.object(self.mod, "need_transcode_generator", return_value=iter(items)),
                patch.object(self.mod, "compute_filter_hash", return_value="hash1"),
                patch.object(self.mod, "Pool", FakePool),
                patch.object(common, "pool_join_with_timeout"),
            ):
                self.assertEqual(
                    0,
                    self.mod.profanity_filter_apply(
                        [root], size_limit=1000000, time_limit=0, processes=1, check_compute=False
                    ),
                )

    def test_pool_result_error_paths(self):
        from multiprocessing import TimeoutError
        from subprocess import CalledProcessError

        class CustomPool(FakePool):
            def __init__(self, processes=1, outcomes=None):
                super().__init__(processes)
                self.outcomes = list(outcomes or [])

            def apply_async(self, func, args, kwargs):
                outcome = self.outcomes.pop(0) if self.outcomes else 0
                if isinstance(outcome, BaseException):
                    return FakeAsyncResult(result=0, side_effect=[outcome])
                return FakeAsyncResult(result=outcome)

        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"x" * 100)
            info_tfi = _tfi(path, {})
            info_tfi.item_key = "/library/metadata/1"
            for outcomes, expect_put in (
                ([TimeoutError()], True),
                ([CalledProcessError(1, "x")], False),
                ([UnicodeDecodeError("utf-8", b"\xfe", 0, 1, "bad")], False),
                ([FileNotFoundError("gone")], False),
            ):
                with (
                    patch.object(self.mod, "need_transcode_generator", return_value=iter([info_tfi])),
                    patch.object(self.mod, "compute_filter_hash", return_value="hash1"),
                    patch.object(self.mod, "Pool", lambda processes=1: CustomPool(processes, outcomes)),
                    patch.object(common, "pool_join_with_timeout"),
                    patch.object(requests, "put") as put,
                ):
                    self.assertEqual(
                        0,
                        self.mod.profanity_filter_apply(
                            [root],
                            plex_url="http://plex",
                            size_limit=1000000,
                            time_limit=0,
                            processes=1,
                            check_compute=False,
                        ),
                    )
                self.assertEqual(expect_put, put.called)

    def test_size_limit_exits_early(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"x" * 100)
            items = [_tfi(path, {})]
            with (
                patch.object(self.mod, "need_transcode_generator", return_value=iter(items)),
                patch.object(self.mod, "compute_filter_hash", return_value="hash1"),
                patch.object(self.mod, "Pool", FakePool),
                patch.object(common, "pool_join_with_timeout"),
            ):
                self.assertEqual(
                    0,
                    self.mod.profanity_filter_apply(
                        [root], size_limit=10, time_limit=0, processes=1, check_compute=False
                    ),
                )


class ProfanityFilterApplyCliTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _config_patches(self):
        return [
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(self.mod.config, "get_global_config_bytes", return_value=1000),
            patch.object(self.mod.config, "get_global_config_time_seconds", return_value=3600),
        ]

    def test_bad_option(self):
        with patch.object(self.mod, "usage"):
            self.assertEqual(255, self.mod.profanity_filter_apply_cli(["--bogus"]))

    def test_cli_url_processes_and_compute_options(self):
        captured = {}
        with (
            patch.object(self.mod.config, "get_global_config_boolean", return_value=True),
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(self.mod.config, "get_global_config_bytes", return_value=1000),
            patch.object(self.mod.config, "get_global_config_time_seconds", return_value=3600),
            patch.object(common, "get_plex_url", return_value="http://plex"),
            patch.object(common, "check_already_running", return_value=False),
            patch.object(common, "cli_wrapper", side_effect=lambda func, *a, **kw: captured.update(args=a, kwargs=kw)),
        ):
            self.mod.profanity_filter_apply_cli(
                ["-u", ".", "-p", "2", "--ignore-compute", "--verbose", "--no-curses", "--work-dir", "/w"]
            )
        self.assertEqual(2, captured["kwargs"]["processes"])
        self.assertFalse(captured["kwargs"]["check_compute"])
        self.assertEqual("/w", captured["kwargs"]["workdir"])
        self.assertTrue(captured["kwargs"]["no_curses"])

    def test_not_enabled_returns_zero(self):
        with patch.object(self.mod.config, "get_global_config_boolean", return_value=False):
            self.assertEqual(0, self.mod.profanity_filter_apply_cli([]))

    def test_no_plex_returns_255(self):
        with (
            patch.object(self.mod.config, "get_global_config_boolean", return_value=True),
            patch.object(common, "get_media_paths", return_value=[]),
            patch("sys.stderr", io.StringIO()),
        ):
            self.assertEqual(255, self.mod.profanity_filter_apply_cli([]))

    def test_dispatches(self):
        captured = {}
        with (
            patch.object(self.mod.config, "get_global_config_boolean", return_value=True),
            patch.object(common, "check_already_running", return_value=False),
            patch.object(common, "should_start_processing", return_value=True),
            patch.object(common, "cli_wrapper", side_effect=lambda func, *a, **kw: captured.update(args=a, kwargs=kw)),
        ):
            self.mod.profanity_filter_apply_cli(
                ["--force", "-n", "-b", "1m", "-t", "5m", "-s", "unfiltered,config_change", "/media"]
            )
        self.assertTrue(captured["kwargs"]["dry_run"])
        self.assertEqual(1024 * 1024, captured["kwargs"]["size_limit"])
        self.assertEqual(300, captured["kwargs"]["time_limit"])
        self.assertEqual(
            {
                self.mod.ProfanityFilterSelector.unfiltered,
                self.mod.ProfanityFilterSelector.config_change,
            },
            captured["kwargs"]["selectors"],
        )


if __name__ == "__main__":
    unittest.main()
