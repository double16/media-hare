import io
import os
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from common import proc_invoker, tools
from common.proc_invoker import MockProcInvoker, SubprocessProcInvoker


class FakeStream(io.StringIO):
    def fileno(self):
        return 0


class FakeProc:
    def __init__(self, stdout_text="", stderr_text="", returncode=0):
        self.stdout = FakeStream(stdout_text) if stdout_text is not None else None
        self.stderr = FakeStream(stderr_text) if stderr_text is not None else None
        self.returncode = returncode
        self.args = ["ffmpeg"]
        self._polls = 0

    def poll(self):
        self._polls += 1
        return self.returncode if self._polls > 2 else None

    def wait(self):
        self._polls = 99


def _patched_popen(proc):
    return patch.object(subprocess, "Popen", return_value=proc)


class VersionParserTest(unittest.TestCase):
    def test_ffmpeg_version_parser(self):
        with patch.object(proc_invoker.subprocess, "check_output", return_value="ffmpeg version 6.1.1"):
            self.assertEqual(6.1, tools._ffmpeg_version_parser("/usr/bin/ffmpeg"))
        with patch.object(proc_invoker.subprocess, "check_output", return_value="ffmpeg version 3.4"):
            with self.assertRaises(FileNotFoundError):
                tools._ffmpeg_version_parser("/usr/bin/ffmpeg")

    def test_ffprobe_version_parser(self):
        with patch.object(proc_invoker.subprocess, "check_output", return_value="ffprobe version 9.0"):
            self.assertEqual(9.0, tools._ffprobe_version_parser("/usr/bin/ffprobe"))
        with patch.object(proc_invoker.subprocess, "check_output", return_value="ffprobe version 2.0"):
            with self.assertRaises(FileNotFoundError):
                tools._ffprobe_version_parser("/usr/bin/ffprobe")

    def test_ccextractor_version_parser_both_forms(self):
        with patch.object(proc_invoker.subprocess, "check_output", return_value="CCExtractor 1.2.3"):
            self.assertEqual("1.2.3", tools.CCExtractorProcInvoker.version_parser("/usr/bin/ccextractor"))
        with patch.object(proc_invoker.subprocess, "check_output", return_value="Version: 0.9"):
            self.assertEqual("0.9", tools.CCExtractorProcInvoker.version_parser("/usr/bin/ccextractor"))

    def test_subtitle_edit_version_parser(self):
        with patch.object(proc_invoker.subprocess, "check_output", return_value="Subtitle Edit 5.3.0"):
            self.assertEqual("5.3.0", tools.SubtitleEditProcInvoker.version_parser("/x"))
        with patch.object(proc_invoker.subprocess, "check_output", return_value="  weird output  "):
            self.assertEqual("weird output", tools.SubtitleEditProcInvoker.version_parser("/x"))
        with patch.object(proc_invoker.subprocess, "check_output", side_effect=OSError("nope")):
            self.assertEqual("0.0.0", tools.SubtitleEditProcInvoker.version_parser("/x"))


class FFmpegRunTest(unittest.TestCase):
    def test_capture_output_delegates(self):
        invoker = tools.FFmpegProcInvoker()
        with patch.object(SubprocessProcInvoker, "_run", return_value=0) as base:
            self.assertEqual(0, invoker._run(["-i", "x"], {"capture_output": True}))
        base.assert_called_once()

    def test_run_parses_duration_and_time(self):
        proc = FakeProc(
            stdout_text=None,
            stderr_text="Duration: 00:01:40.00\ntime=00:00:30.00 bitrate=1\ntime=00:01:40.00\n",
            returncode=0,
        )
        progress = Mock()
        with _patched_popen(proc), patch.object(tools.progress, "progress", return_value=progress):
            self.assertEqual(0, tools.FFmpegProcInvoker()._run(["-i", "/media/Show.mkv"], {}))
        progress.progress.assert_called()
        progress.stop.assert_called_once_with()

    def test_run_interrupt_and_check(self):
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=255)
        with _patched_popen(proc):
            with self.assertRaises(KeyboardInterrupt):
                tools.FFmpegProcInvoker()._run(["-i", "x"], {})
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=1)
        with _patched_popen(proc):
            with self.assertRaises(subprocess.CalledProcessError):
                tools.FFmpegProcInvoker()._run(["-i", "x"], {"check": True})
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=1)
        with _patched_popen(proc):
            self.assertEqual(1, tools.FFmpegProcInvoker()._run(["-i", "x"], {}))


class SimpleProgressInvokersTest(unittest.TestCase):
    def test_ccextractor_run_parses_percent(self):
        proc = FakeProc(stdout_text="  42% | done\n 99% | done\n", stderr_text=None, returncode=0)
        progress = Mock()
        with _patched_popen(proc), patch.object(tools.progress, "progress", return_value=progress):
            self.assertEqual(0, tools.CCExtractorProcInvoker()._run(["ccextractor", "input.srt"], {}))
        progress.progress.assert_any_call(42)
        progress.stop.assert_called_once_with()

    def test_subtitle_edit_run_parses_percent_and_check(self):
        proc = FakeProc(stdout_text="50% complete\n", stderr_text=None, returncode=130)
        with _patched_popen(proc), patch.object(tools.progress, "progress", return_value=Mock()):
            with self.assertRaises(KeyboardInterrupt):
                tools.SubtitleEditProcInvoker()._run(["a.srt"], {})
        proc = FakeProc(stdout_text="", stderr_text=None, returncode=2)
        with _patched_popen(proc):
            with self.assertRaises(subprocess.CalledProcessError):
                tools.SubtitleEditProcInvoker()._run(["a.srt"], {"check": True})

    def test_capture_output_delegates(self):
        for cls in (tools.CCExtractorProcInvoker, tools.SubtitleEditProcInvoker):
            with patch.object(SubprocessProcInvoker, "_run", return_value=0) as base:
                self.assertEqual(0, cls()._run([], {"capture_output": True}))
            base.assert_called_once()


class SubtitleEditFindCommandTest(unittest.TestCase):
    def test_installed_location(self):
        invoker = tools.SubtitleEditProcInvoker()
        with patch.object(os.path, "isfile", return_value=True), patch.object(os, "access", return_value=True):
            self.assertEqual("/usr/local/bin/subtitle-edit", invoker.find_command())

    def test_searches_up_from_module_dir(self):
        invoker = tools.SubtitleEditProcInvoker()

        def isfile(path):
            return path == "/repo/dvrprocess/subtitle-edit"

        with (
            patch.object(os.path, "isfile", side_effect=isfile),
            patch.object(os, "access", return_value=True),
            patch.object(os.path, "abspath", return_value="/repo/dvrprocess/common"),
        ):
            self.assertEqual("/repo/dvrprocess/subtitle-edit", invoker.find_command())

    def test_falls_back_to_which(self):
        invoker = tools.SubtitleEditProcInvoker()
        with (
            patch.object(os.path, "isfile", return_value=False),
            patch.object(proc_invoker, "which", return_value="/usr/bin/subtitle-edit"),
        ):
            self.assertEqual("/usr/bin/subtitle-edit", invoker.find_command())


class ComskipRunTest(unittest.TestCase):
    def _csv(self, root, content=b"1,2,3\n"):
        path = os.path.join(root, "Show.csv")
        with open(path, "wb") as f:
            f.write(content)
        return path

    def test_csv_missing_unreadable_empty(self):
        invoker = tools.ComskipProcInvoker()
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                invoker._run(["comskip", os.path.join(root, "no.csv")], {})
            csv_path = self._csv(root)
            with patch.object(os, "access", return_value=False):
                with self.assertRaises(PermissionError):
                    invoker._run(["comskip", csv_path], {})
            empty = self._csv(root, content=b"")
            with self.assertRaises(OSError):
                invoker._run(["comskip", empty], {})

    def test_csv_no_commercials_and_quiet(self):
        invoker = tools.ComskipProcInvoker()
        with tempfile.TemporaryDirectory() as root:
            csv_path = self._csv(root)
            with patch.object(proc_invoker.subprocess, "run", return_value=Mock(returncode=1)) as run:
                result = invoker._run(["comskip", csv_path], {})
            self.assertTrue(result.no_commercials)
            self.assertEqual("--quiet", run.call_args.args[0][-2])

    def test_csv_check_failure(self):
        invoker = tools.ComskipProcInvoker()
        with tempfile.TemporaryDirectory() as root:
            csv_path = self._csv(root)
            with patch.object(proc_invoker.subprocess, "run", return_value=Mock(returncode=2, stdout="", stderr="")):
                with self.assertRaises(subprocess.CalledProcessError):
                    invoker._run(["comskip", csv_path], {"check": True})

    def test_non_csv_progress_and_no_commercials_text(self):
        proc = FakeProc(stdout_text="", stderr_text="Commercials were not found\n, 42% done\n", returncode=1)
        progress = Mock()
        with _patched_popen(proc), patch.object(tools.progress, "progress", return_value=progress):
            result = tools.ComskipProcInvoker()._run(["comskip", "Show.mkv"], {})
        self.assertTrue(result.no_commercials)
        progress.progress.assert_any_call(42)

    def test_non_csv_capture_output_delegates(self):
        with patch.object(SubprocessProcInvoker, "_run", return_value=0) as base:
            self.assertEqual(0, tools.ComskipProcInvoker()._run(["Show.mkv"], {"capture_output": True}))
        base.assert_called_once()


class PopenEncodingMixin:
    def run_with_encoding(self, invoker, arguments, kwargs=None):
        proc = FakeProc(stdout_text="", stderr_text="", returncode=0)
        with _patched_popen(proc) as popen, patch.object(tools, "POPEN_ENCODING", "ascii"):
            result = invoker._run(arguments, kwargs or {})
        self.assertEqual("ascii", popen.call_args.kwargs["encoding"])
        self.assertNotIn("text", popen.call_args.kwargs)
        return result


class FFmpegRunBranchesTest(unittest.TestCase):
    def test_stderr_pipe_delegates(self):
        with patch.object(SubprocessProcInvoker, "_run", return_value=0) as base:
            self.assertEqual(0, tools.FFmpegProcInvoker()._run(["-i", "x"], {"stderr": subprocess.PIPE}))
        base.assert_called_once()

    def test_concat_ffmeta_filename_and_130(self):
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=130)
        with _patched_popen(proc):
            with self.assertRaises(KeyboardInterrupt):
                tools.FFmpegProcInvoker()._run(["-f", "concat", "-i", "list.ffmeta"], {})
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=0)
        with _patched_popen(proc), patch.object(tools.progress, "progress", return_value=Mock()):
            self.assertEqual(0, tools.FFmpegProcInvoker()._run(["-f", "concat", "-i", "list.ffmeta"], {}))

    def test_time_without_duration_and_no_progress(self):
        proc = FakeProc(stdout_text=None, stderr_text="time=00:00:10.00\n", returncode=0)
        with _patched_popen(proc), patch.object(tools.progress, "progress") as progress_factory:
            self.assertEqual(0, tools.FFmpegProcInvoker()._run(["-i", "x"], {}))
        progress_factory.assert_not_called()

    def test_popen_encoding(self):
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=0)
        with _patched_popen(proc) as popen, patch.object(tools, "POPEN_ENCODING", "ascii"):
            self.assertEqual(0, tools.FFmpegProcInvoker()._run(["-i", "x"], {}))
        self.assertEqual("ascii", popen.call_args.kwargs["encoding"])
        self.assertNotIn("text", popen.call_args.kwargs)


class SimpleProgressBranchesTest(unittest.TestCase):
    def test_ccextractor_filename_interrupt_and_check(self):
        proc = FakeProc(stdout_text="", stderr_text=None, returncode=130)
        with _patched_popen(proc):
            with self.assertRaises(KeyboardInterrupt):
                tools.CCExtractorProcInvoker()._run(["ccextractor", "input.srt"], {})
        proc = FakeProc(stdout_text="", stderr_text=None, returncode=3)
        with _patched_popen(proc):
            with self.assertRaises(subprocess.CalledProcessError):
                tools.CCExtractorProcInvoker()._run(["ccextractor", "input.srt"], {"check": True})

    def test_ccextractor_popen_encoding(self):
        proc = FakeProc(stdout_text="", stderr_text=None, returncode=0)
        with _patched_popen(proc) as popen, patch.object(tools, "POPEN_ENCODING", "utf-8"):
            self.assertEqual(0, tools.CCExtractorProcInvoker()._run(["ccextractor", "input.srt"], {}))
        self.assertEqual("utf-8", popen.call_args.kwargs["encoding"])

    def test_subtitle_edit_filename_and_encoding(self):
        proc = FakeProc(stdout_text="", stderr_text=None, returncode=0)
        with _patched_popen(proc) as popen, patch.object(tools, "POPEN_ENCODING", "utf-8"):
            self.assertEqual(0, tools.SubtitleEditProcInvoker()._run(["subtitle-edit", "input.srt"], {}))
        self.assertEqual("utf-8", popen.call_args.kwargs["encoding"])
        proc = FakeProc(stdout_text="", stderr_text=None, returncode=0)
        with _patched_popen(proc):
            self.assertEqual(0, tools.SubtitleEditProcInvoker()._run(["subtitle-edit", "input.srt"], {}))


class ComskipRunBranchesTest(unittest.TestCase):
    def test_csv_with_streams_and_success_and_interrupt(self):
        invoker = tools.ComskipProcInvoker()
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.csv")
            with open(path, "wb") as f:
                f.write(b"1,2,3\n")
            with patch.object(proc_invoker.subprocess, "run", return_value=Mock(returncode=0)) as run:
                self.assertEqual(
                    0, invoker._run(["comskip", path], {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE})
                )
            self.assertNotIn("--quiet", run.call_args.args[0])
            with patch.object(proc_invoker.subprocess, "run", return_value=Mock(returncode=130)):
                with self.assertRaises(KeyboardInterrupt):
                    invoker._run(["comskip", path], {})
            with patch.object(proc_invoker.subprocess, "run", return_value=Mock(returncode=0, stdout="", stderr="")):
                self.assertEqual(0, invoker._run(["comskip", path], {"check": True}))

    def test_non_csv_check_failure_and_plain_return(self):
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=2)
        with _patched_popen(proc):
            with self.assertRaises(subprocess.CalledProcessError):
                tools.ComskipProcInvoker()._run(["comskip", "Show.mkv"], {"check": True})
        proc = FakeProc(stdout_text=None, stderr_text="", returncode=1)
        with _patched_popen(proc):
            self.assertEqual(1, tools.ComskipProcInvoker()._run(["comskip", "Show.mkv"], {}))

    def test_non_csv_csv_in_name_skips_progress_and_encoding(self):
        proc = FakeProc(stdout_text=None, stderr_text=", 10% done\n", returncode=0)
        with (
            _patched_popen(proc) as popen,
            patch.object(tools.progress, "progress") as factory,
            patch.object(tools, "POPEN_ENCODING", "ascii"),
        ):
            self.assertEqual(0, tools.ComskipProcInvoker()._run(["comskip", "Show.csv.mkv"], {}))
        factory.assert_not_called()
        self.assertEqual("ascii", popen.call_args.kwargs["encoding"])


class AudioLayoutStringAndMapTest(unittest.TestCase):
    def test_str_and_repr(self):
        layout = tools.AudioLayout("5.1", ["FL", "FR", "FC"], ["FC", "FR", "FL"])
        self.assertEqual("5.1 - FL+FR+FC", str(layout))
        self.assertEqual("5.1, all(FL+FR+FC), voice(FC+FR+FL)", repr(layout))

    def test_position_not_found_center_and_other_substitutions(self):
        # Target FL not found by position (only FC present), falls back to C/R/L filter for FL -> picks FC? check branches: position_ch found via C/R/L, not found -> "C" in target? FL no -> filter C
        source = tools.AudioLayout("mono", ["FC"], ["FC"])
        target = tools.AudioLayout("stereo", ["FL", "FR"], ["FR", "FL"])
        mapping = source.map_to(target)
        self.assertEqual({"FL": ["FC"], "FR": ["FC"]}, mapping)  # fallback filter does not consume source

    def test_position_found_and_lfe(self):
        source = tools.AudioLayout("wide", ["FC", "L", "R"], ["FC"])
        target = tools.AudioLayout("5.0", ["FL", "FR", "FC", "LFE"], ["FC", "FR", "FL"])
        mapping = source.map_to(target)
        self.assertEqual({"FL": ["L"], "FR": ["R"], "FC": ["FC"], "LFE": []}, mapping)

    def test_center_target_gets_l_or_r(self):
        source = tools.AudioLayout("stereo", ["FL", "FR"], ["FR", "FL"])
        target = tools.AudioLayout("mono", ["FC"], ["FC"])
        self.assertEqual({"FC": ["FL", "FR"]}, source.map_to(target))


class MockAllTest(unittest.TestCase):
    def test_mock_all_and_verify(self):
        originals = {
            name: getattr(tools, name)
            for name in ("ffmpeg", "ffprobe", "comskip", "comskip_gui", "mkvpropedit", "ccextractor", "subtitle_edit")
        }
        try:
            tools.mock_all()
            for name in originals:
                self.assertIsInstance(getattr(tools, name), MockProcInvoker)
            self.assertEqual([], tools._ffmpeg_audio_layouts)
            tools.mock_verify_all()
        finally:
            for name, value in originals.items():
                setattr(tools, name, value)


class AudioLayoutTest(unittest.TestCase):
    def test_map_unmapped_source_channels_warns(self):
        source = tools.AudioLayout("weird", ["FC", "FL", "FR", "XX"], ["FC", "FR", "FL"])
        target = tools.AudioLayout("mono", ["FC"], ["FC"])
        mapping = source.map_to(target)
        self.assertEqual({"FC": ["FC"]}, mapping)

    def test_map_lfe_dropped_and_center_substitution(self):
        source = tools.AudioLayout("5.1", ["FL", "FR", "FC", "LFE", "BL", "BR"], ["FC", "FR", "FL"])
        target = tools.AudioLayout("stereo", ["FL", "FR"], ["FR", "FL"])
        self.assertEqual({"FL": ["FL"], "FR": ["FR"]}, source.map_to(target))

    def test_get_audio_layouts_parses_and_caches(self):
        tools.mock_all()
        try:
            tools.ffmpeg = MockProcInvoker(
                "ffmpeg",
                mocks=[
                    {"method_name": "check_output", "result": "5.1 FL+FR+FC+LFE+BL+BR\n7.1 FL+FR+FC+LFE+BL+BR+SL+SR\n"}
                ],
            )
            layouts = tools.get_audio_layouts(refresh=True)
            self.assertEqual(["5.1", "7.1"], [layout.name for layout in layouts])
            self.assertEqual(["FL", "FR", "FC"], layouts[0].voice_channels)
            self.assertIs(layouts, tools.get_audio_layouts())
            self.assertEqual("5.1", tools.get_audio_layout_by_name("5.1").name)
            self.assertIsNone(tools.get_audio_layout_by_name("nope"))
        finally:
            tools.mock_all()


if __name__ == "__main__":
    unittest.main()
