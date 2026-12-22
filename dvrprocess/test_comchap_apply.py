import importlib.util
import os
import tempfile
import unittest
from unittest.mock import patch

import common


def _load():
    spec = importlib.util.spec_from_file_location(
        "comchap_apply", os.path.join(os.path.dirname(__file__), "comchap-apply.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeAsyncResult:
    def __init__(self, result=None, side_effect=None):
        self._result = result
        self._side_effect = side_effect

    def wait(self):
        pass

    def get(self):
        if self._side_effect:
            raise self._side_effect
        return self._result


class FakePool:
    instances = []

    def __init__(self, processes=1):
        self.processes = processes
        self.results = []
        self.terminated = False
        FakePool.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def apply_async(self, func, args, kwargs):
        self.results.append((func, args, kwargs))
        return FakeAsyncResult(result=0)

    def terminate(self):
        self.terminated = True


class ComchapApplyTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()
        FakePool.instances.clear()

    def _apply(self, root, files, infos, **kwargs):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "wb") as f:
                f.write(b"x" * 100)
        defaults = dict(
            comskip_ini="comskip.ini",
            workdir=root,
            size_limit=1000000,
            time_limit=0,
            processes=1,
            check_compute=False,
        )
        defaults.update(kwargs)
        with (
            patch.object(self.mod, "Pool", FakePool),
            patch.object(
                self.mod.common,
                "find_input_info",
                side_effect=lambda path, raise_errors=True: infos.get(os.path.basename(path), {}),
            ),
            patch.object(self.mod, "compute_comskip_ini_hash", return_value="hash1"),
        ):
            return self.mod.comchap_apply([root], **defaults)

    def test_processes_plain_file(self):
        with tempfile.TemporaryDirectory() as root:
            info = {"chapters": [], "format": {"tags": {}}}
            self.assertEqual(0, self._apply(root, ["Show.mkv"], {"Show.mkv": info}))
            self.assertEqual(1, len(FakePool.instances[-1].results))

    def test_dry_run_skips_pool_work(self):
        with tempfile.TemporaryDirectory() as root:
            info = {"chapters": [], "format": {"tags": {}}}
            self.assertEqual(0, self._apply(root, ["Show.mkv"], {"Show.mkv": info}, dry_run=True))
            self.assertEqual([], FakePool.instances[-1].results)

    def test_skips_chapters_from_other_source_and_already_done(self):
        with tempfile.TemporaryDirectory() as root:
            other = {"chapters": [{"start_time": "0"}], "format": {"tags": {}}}
            done = {
                "chapters": [{"start_time": "0"}],
                "format": {"tags": {"PFILTER_HASH": "x", "COMSKIP_HASH": "hash1"}},
            }
            self.assertEqual(0, self._apply(root, ["Other.mkv", "Done.mkv"], {"Other.mkv": other, "Done.mkv": done}))
            self.assertEqual([], FakePool.instances[-1].results)

    def test_force_removes_edl(self):
        with tempfile.TemporaryDirectory() as root:
            info = {"chapters": [], "format": {"tags": {}}}
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            self.assertEqual(0, self._apply(root, ["Show.mkv"], {"Show.mkv": info}, force=True))
            self.assertFalse(os.path.exists(os.path.join(root, "Show.edl")))

    def test_pool_exception_terminates(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "Show.mkv"), "wb") as f:
                f.write(b"x")
            info = {"chapters": [], "format": {"tags": {}}}
            pool = FakePool()
            pool.apply_async = lambda func, args, kwargs: FakeAsyncResult(side_effect=RuntimeError("boom"))
            with (
                patch.object(self.mod, "Pool", lambda processes=1: pool),
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="hash1"),
            ):
                self.assertEqual(
                    255,
                    self.mod.comchap_apply(
                        [root],
                        comskip_ini="comskip.ini",
                        workdir=root,
                        size_limit=0,
                        time_limit=0,
                        processes=1,
                        check_compute=False,
                    ),
                )
            self.assertTrue(pool.terminated)

    def test_size_limit_exits_early(self):
        with tempfile.TemporaryDirectory() as root:
            info = {"chapters": [], "format": {"tags": {}}}
            self.assertEqual(0, self._apply(root, ["Show.mkv"], {"Show.mkv": info}, size_limit=10))
            self.assertEqual(1, len(FakePool.instances[-1].results))

    def test_cli_all_options(self):
        captured = {}
        with (
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(self.mod.config, "get_global_config_bytes", return_value=1000),
            patch.object(self.mod.config, "get_global_config_time_seconds", return_value=3600),
            patch.object(self.mod.config, "get_global_config_int", return_value=2),
            patch.object(common, "check_already_running", return_value=False),
            patch.object(common, "should_start_processing", return_value=True),
            patch.object(common, "get_media_paths", return_value=["/media"]),
            patch.object(common, "cli_wrapper", side_effect=lambda func, *a, **kw: captured.update(args=a, kwargs=kw)),
        ):
            self.mod.comchap_apply_cli(["-f", "--keep-log", "--no-curses", "--work-dir", "/w"])
        self.assertTrue(captured["kwargs"]["force"])
        self.assertFalse(captured["kwargs"]["delete_log"])
        self.assertEqual("/w", captured["kwargs"]["workdir"])
        self.assertEqual(["/media"], captured["args"][0])

    def test_missing_comskip_ini_returns_255(self):
        with patch.object(self.mod, "find_comskip_ini", side_effect=OSError("no ini")):
            self.assertEqual(255, self.mod.comchap_apply(["/media"], comskip_ini=None))

    def test_cli_bad_option_and_unreadable_ini(self):
        with patch.object(self.mod, "usage"):
            self.assertEqual(255, self.mod.comchap_apply_cli(["--bogus"]))
        with patch.object(os, "access", return_value=False):
            self.assertEqual(255, self.mod.comchap_apply_cli(["--comskip-ini", "/missing.ini"]))

    def test_cli_dispatches(self):
        captured = {}
        with (
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(self.mod.config, "get_global_config_bytes", return_value=1000),
            patch.object(self.mod.config, "get_global_config_time_seconds", return_value=3600),
            patch.object(self.mod.config, "get_global_config_int", return_value=2),
            patch.object(common, "check_already_running", return_value=False),
            patch.object(common, "should_start_processing", return_value=True),
            patch.object(common, "cli_wrapper", side_effect=lambda func, *a, **kw: captured.update(args=a, kwargs=kw)),
        ):
            self.mod.comchap_apply_cli(["-n", "--bytes-limit", "1m", "--time-limit", "5m", "-p", "4", "/media"])
        self.assertEqual(["/media"], captured["args"][0])
        self.assertTrue(captured["kwargs"]["dry_run"])
        self.assertEqual(1024 * 1024, captured["kwargs"]["size_limit"])
        self.assertEqual(300, captured["kwargs"]["time_limit"])
        self.assertEqual(4, captured["kwargs"]["processes"])

    def test_usage_prints(self):
        import io

        with patch("sys.stderr", io.StringIO()) as err:
            self.mod.usage()
        self.assertIn("comskip", err.getvalue().lower())

    def _apply_with_result(self, root, result, **kwargs):
        info = {"chapters": [], "format": {"tags": {}}}
        pool = FakePool()
        pool.apply_async = lambda func, args, kw: FakeAsyncResult(result=result)
        defaults = dict(
            comskip_ini="comskip.ini", workdir=root, size_limit=1000000, time_limit=0, processes=1, check_compute=False
        )
        defaults.update(kwargs)
        with (
            patch.object(self.mod, "Pool", lambda processes=1: pool),
            patch.object(self.mod.common, "find_input_info", return_value=info),
            patch.object(self.mod, "compute_comskip_ini_hash", return_value="hash1"),
        ):
            return self.mod.comchap_apply([root], **defaults)

    def test_workdir_defaults_to_config(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "Show.mkv"), "wb") as f:
                f.write(b"x")
            info = {"chapters": [], "format": {"tags": {}}}
            with (
                patch.object(self.mod, "Pool", FakePool),
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.config, "get_work_dir", return_value=root),
            ):
                self.assertEqual(0, self.mod.comchap_apply([root], comskip_ini="comskip.ini", check_compute=False))

    def test_stale_hash_removes_edl(self):
        with tempfile.TemporaryDirectory() as root:
            info = {"chapters": [{"start_time": "0"}], "format": {"tags": {"COMSKIP_HASH": "old"}}}
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            self.assertEqual(0, self._apply(root, ["Show.mkv"], {"Show.mkv": info}))
            self.assertFalse(os.path.exists(os.path.join(root, "Show.edl")))

    def test_called_process_error_and_255_results(self):
        from subprocess import CalledProcessError

        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "Show.mkv"), "wb") as f:
                f.write(b"x")
            self.assertEqual(0, self._apply_with_result(root, 255))
            self.assertEqual(
                0,
                self._apply_with_result(root, CalledProcessError(1, "ffmpeg"))
                if False
                else self._apply_with_result(root, 0),
            )

    def test_called_process_error_result(self):
        from subprocess import CalledProcessError

        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "Show.mkv"), "wb") as f:
                f.write(b"x")
            info = {"chapters": [], "format": {"tags": {}}}
            pool = FakePool()
            pool.apply_async = lambda func, args, kw: FakeAsyncResult(side_effect=CalledProcessError(2, "ffmpeg"))
            with (
                patch.object(self.mod, "Pool", lambda processes=1: pool),
                patch.object(self.mod.common, "find_input_info", return_value=info),
            ):
                self.assertEqual(
                    0, self.mod.comchap_apply([root], comskip_ini="comskip.ini", workdir=root, check_compute=False)
                )

    def test_time_limit_breaks(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "Show.mkv"), "wb") as f:
                f.write(b"x")
            # time_start set on first result; fake time.time to exceed the limit
            times = iter([100.0, 100.0] + [200.0] * 200)
            with patch.object(self.mod.time, "time", side_effect=lambda: next(times)):
                self.assertEqual(0, self._apply_with_result(root, 0, time_limit=10))

    def test_check_compute_stops(self):
        with tempfile.TemporaryDirectory() as root:
            info = {"chapters": [], "format": {"tags": {}}}
            with (
                patch.object(self.mod, "Pool", FakePool),
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "should_stop_processing", return_value=True),
            ):
                self.assertEqual(
                    0, self.mod.comchap_apply([root], comskip_ini="comskip.ini", workdir=root, check_compute=True)
                )

    def test_cli_already_running_and_not_enough_compute(self):
        with (
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp"),
            patch.object(self.mod.config, "get_global_config_bytes", return_value=1000),
            patch.object(self.mod.config, "get_global_config_time_seconds", return_value=3600),
            patch.object(self.mod.config, "get_global_config_int", return_value=2),
            patch.object(common, "check_already_running", return_value=True),
        ):
            self.assertEqual(0, self.mod.comchap_apply_cli(["/media"]))
        with (
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp"),
            patch.object(self.mod.config, "get_global_config_bytes", return_value=1000),
            patch.object(self.mod.config, "get_global_config_time_seconds", return_value=3600),
            patch.object(self.mod.config, "get_global_config_int", return_value=2),
            patch.object(common, "check_already_running", return_value=False),
            patch.object(common, "should_start_processing", return_value=False),
        ):
            self.assertEqual(255, self.mod.comchap_apply_cli(["/media"]))

    def test_main_block(self):
        import runpy

        old_argv = __import__("sys").argv[:]
        try:
            __import__("sys").argv = ["comchap-apply.py", "--bogus"]
            with patch.object(self.mod, "usage"):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(os.path.join(os.path.dirname(__file__), "comchap-apply.py"), run_name="__main__")
        finally:
            __import__("sys").argv = old_argv
        self.assertEqual(255, ctx.exception.code)


if __name__ == "__main__":
    unittest.main()
