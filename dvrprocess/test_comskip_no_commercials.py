import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import comchap
from common import tools


class ComskipNoCommercialsTest(unittest.TestCase):
    def test_invoker_recognizes_output_for_video(self):
        invoker = tools.ComskipProcInvoker()
        for filename in ("input.mkv",):
            for stream in ("stdout", "stderr"):
                with self.subTest(filename=filename, stream=stream):
                    code = f'import sys; print("Commercials were not found.", file=sys.{stream}); sys.exit(1)'
                    with patch.object(invoker, "_find_filename_in_arguments", return_value=filename):
                        result = invoker._run([sys.executable, "-c", code, filename], {"check": True})
                    self.assertEqual(0, result)
                    self.assertTrue(result.no_commercials)

    def test_other_failures_remain_errors(self):
        invoker = tools.ComskipProcInvoker()
        for filename in ("input.mkv",):
            with self.subTest(filename=filename):
                with self.assertRaises(subprocess.CalledProcessError):
                    invoker._run([sys.executable, "-c", "import sys; sys.exit(1)", filename], {"check": True})

    def test_csv_uses_quiet_no_pipe_path_and_handles_exit_codes(self):
        invoker = tools.ComskipProcInvoker()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "input.csv")
            with open(path, "w") as f:
                f.write("data")
            for code in (0, 1, 2):
                with (
                    self.subTest(code=code),
                    patch("common.tools.subprocess.run", return_value=Mock(returncode=code)) as run,
                ):
                    if code == 2:
                        with self.assertRaises(subprocess.CalledProcessError):
                            invoker._run(["comskip", path], {"check": True})
                    else:
                        result = invoker._run(["comskip", path], {"check": True})
                        self.assertEqual(0, result)
                        self.assertEqual(code == 1, getattr(result, "no_commercials", False))
                    args, kwargs = run.call_args
                    self.assertIn("--quiet", args[0])
                    self.assertEqual(subprocess.DEVNULL, kwargs["stdout"])
                    self.assertEqual(subprocess.DEVNULL, kwargs["stderr"])

            with patch("common.tools.subprocess.run", return_value=Mock(returncode=1)) as run:
                result = invoker._run(["comskip", path], {"check": True, "capture_output": True})
                self.assertTrue(result.no_commercials)
                self.assertTrue(run.call_args.kwargs["capture_output"])
            with patch("common.tools.subprocess.run", return_value=Mock(returncode=2)):
                self.assertEqual(2, invoker._run(["comskip", path], {"check": False}))

    def test_invalid_csv_is_rejected_without_running(self):
        invoker = tools.ComskipProcInvoker()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "input.csv")
            for state in ("missing", "empty", "unreadable"):
                with self.subTest(state=state):
                    if state != "missing":
                        with open(path, "w") as f:
                            if state == "unreadable":
                                f.write("data")
                    with (
                        patch("common.tools.os.access", return_value=state != "unreadable"),
                        patch("common.tools.subprocess.run") as run,
                    ):
                        with self.assertRaises(OSError):
                            invoker._run(["comskip", path], {"check": True})
                        run.assert_not_called()

    def test_comchap_creates_empty_edl_and_succeeds(self):
        with tempfile.TemporaryDirectory() as workdir:
            infile = os.path.join(workdir, "input.mkv")
            with open(infile, "w"):
                pass
            with open(os.path.join(workdir, ".~input.edl"), "w") as f:
                f.write("10\t20\t0\n")
            info = {"format": {"duration": "60"}}
            with (
                patch.object(comchap.tools.comskip, "run", return_value=tools.NO_COMMERCIALS),
                patch.object(comchap.common, "has_chapters_from_source_media", return_value=(False, [])),
                patch.object(comchap.common, "assert_not_transcoding", return_value=0),
                patch.object(comchap.common, "write_mkv_tags"),
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash"),
                patch.object(comchap, "build_comskip_ini", return_value="comskip.ini"),
                patch.object(comchap, "get_comskip_hwassist_options", return_value=[]),
                patch.object(comchap, "get_comskip_audio_options", return_value=[]),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
                patch.object(comchap.tools.mkvpropedit, "run"),
            ):
                result = comchap.do_comchap(
                    infile, infile, comskipini="comskip.ini", workdir=workdir, input_info=info, delete_edl=False
                )
            self.assertEqual(0, result)
            self.assertEqual(0, os.path.getsize(os.path.join(workdir, "input.edl")))

    def test_comchap_rejects_failure_or_missing_edl(self):
        for returncode, expected in ((1, 1), (0, 255)):
            with self.subTest(returncode=returncode), tempfile.TemporaryDirectory() as workdir:
                infile = os.path.join(workdir, "input.mkv")
                info = {"format": {"duration": "60"}}
                with (
                    patch.object(comchap.tools.comskip, "run", return_value=returncode),
                    patch.object(comchap.common, "has_chapters_from_source_media", return_value=(False, [])),
                    patch.object(comchap, "compute_comskip_ini_hash", return_value="hash"),
                    patch.object(comchap, "build_comskip_ini", return_value="comskip.ini"),
                    patch.object(comchap, "get_comskip_hwassist_options", return_value=[]),
                    patch.object(comchap, "get_comskip_audio_options", return_value=[]),
                ):
                    result = comchap.do_comchap(
                        infile, infile, comskipini="comskip.ini", workdir=workdir, modify_video=False, input_info=info
                    )
                self.assertEqual(expected, result)
