import importlib.util
import io
import os
import tempfile
import unittest
from unittest.mock import patch


def _load():
    spec = importlib.util.spec_from_file_location(
        "scene_extract", os.path.join(os.path.dirname(__file__), "scene-extract.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EDL = """0.00 10.00 2 Intro
10.00 20.00 2 S01E01 Episode One
20.00 30.00 2
30.00 40.00 0
"""


class SceneExtractTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _run(self, root, outfile, dry_run=False):
        infile = os.path.join(root, "Show.mkv")
        with open(infile, "wb") as f:
            f.write(b"x")
        with open(os.path.join(root, "Show.edl"), "w") as f:
            f.write(EDL)
        with (
            patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 10.0, 20.0, 30.0]),
            patch.object(self.mod.common, "find_desired_keyframe", side_effect=lambda keys, t, pref: t),
            patch.object(self.mod.tools.ffmpeg, "run") as run,
            patch.object(self.mod.tools.ffmpeg, "array_as_command", return_value="ffmpeg concat"),
        ):
            code = self.mod.scene_extract(infile, outfile, dry_run=dry_run)
        return code, run

    def test_missing_edl_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(255, self.mod.scene_extract(os.path.join(root, "Show.mkv"), os.path.join(root, "out.mp4")))

    def test_extracts_scenes_with_titles(self):
        with tempfile.TemporaryDirectory() as root:
            code, run = self._run(root, os.path.join(root, "out.mp4"))
            self.assertEqual(0, code)
            self.assertEqual(3, run.call_count)
            outputs = [call.args[0][-1] for call in run.call_args_list]
            self.assertEqual(
                [
                    os.path.join(root, "out - Intro.mp4"),
                    os.path.join(root, "S01E01 Episode One.mp4"),
                    os.path.join(root, "out - Part 1.mp4"),
                ],
                outputs,
            )
            self.assertEqual([], [f for f in os.listdir(root) if f.endswith(".parts.txt")])
            self.assertIn("-metadata", run.call_args_list[0].args[0])
            self.assertNotIn("-metadata", run.call_args_list[2].args[0])

    def test_dry_run_does_not_run_ffmpeg(self):
        with tempfile.TemporaryDirectory() as root:
            code, run = self._run(root, os.path.join(root, "out.mp4"), dry_run=True)
            self.assertEqual(0, code)
            run.assert_not_called()
            self.assertEqual([], [f for f in os.listdir(root) if f.endswith(".parts.txt")])

    def test_cli_bad_option_returns_255(self):
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(255, self.mod.scene_extract_cli(["--bogus"]))

    def test_cli_no_args_exits(self):
        with (
            patch("sys.stderr", io.StringIO()),
            patch.object(self.mod.sys, "exit", side_effect=SystemExit) as exit_mock,
        ):
            with self.assertRaises(SystemExit):
                self.mod.scene_extract_cli([])
        exit_mock.assert_called_once_with(255)

    def test_cli_option_flags_reach_cli_wrapper(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            captured = {}

            def fake_cli_wrapper(func, **kwargs):
                captured.update(kwargs)
                return func()

            with (
                patch.object(self.mod, "scene_extract", return_value=0),
                patch.object(self.mod.common, "cli_wrapper", side_effect=fake_cli_wrapper),
                patch.object(self.mod.atexit, "register"),
            ):
                self.mod.scene_extract_cli(["--verbose", "--no-curses", "-n", infile])
            self.assertEqual({"no_curses": True}, captured)

    def test_cli_two_args_invokes_scene_extract(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            outfile = os.path.join(root, "out.mp4")
            open(infile, "w").close()
            with (
                patch.object(self.mod, "scene_extract", return_value=0) as extract,
                patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: func()),
                patch.object(self.mod.atexit, "register"),
            ):
                self.mod.scene_extract_cli([infile, outfile])
            extract.assert_called_once_with(infile, outfile, verbose=False, dry_run=False)

    def test_cli_single_file_walks_and_skips_non_mkv(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            open(os.path.join(root, "notes.txt"), "w").close()
            with (
                patch.object(self.mod, "scene_extract", return_value=0) as extract,
                patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: func()),
                patch.object(self.mod.atexit, "register"),
            ):
                self.mod.scene_extract_cli([infile])
            # The single-file pass calls scene_extract; the walk pass skips the
            # non-.mkv file and the .mkv without an .edl sibling.
            self.assertEqual(1, extract.call_count)

    def test_cli_walk_finds_mkv_with_edl_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            open(os.path.join(root, "Show.edl"), "w").close()
            open(os.path.join(root, ".hidden.mkv"), "w").close()
            with (
                patch.object(self.mod, "scene_extract", return_value=255) as extract,
                patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: func()),
                patch.object(self.mod.atexit, "register"),
            ):
                self.mod.scene_extract_cli([root])
            extract.assert_called_once()
            self.assertEqual(infile, extract.call_args.args[0])

    def test_cli_two_args_existing_outfile(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            outfile = os.path.join(root, "out.mp4")
            open(infile, "w").close()
            open(outfile, "w").close()
            with (
                patch.object(self.mod, "scene_extract", return_value=0) as extract,
                patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: func()),
                patch.object(self.mod.atexit, "register"),
            ):
                self.mod.scene_extract_cli([infile, outfile])
            extract.assert_called_once_with(infile, outfile, verbose=False, dry_run=False)

    def test_main_block_exits_255_without_args(self):
        import runpy

        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(os.path.join(os.path.dirname(__file__), "scene-extract.py"), run_name="__main__")
        self.assertEqual(255, ctx.exception.code)


if __name__ == "__main__":
    unittest.main()
