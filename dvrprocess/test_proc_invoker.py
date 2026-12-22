import io
import logging
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from common import proc_invoker
from common.proc_invoker import (
    BaseProcInvoker,
    MockProcInvoker,
    ProcessStreamGenerator,
    StreamCapturingLogger,
    StreamCapturingProgress,
    SubprocessProcInvoker,
)
from common.progress import Progress


class BaseProcInvokerTest(unittest.TestCase):
    def test_defaults_and_not_implemented(self):
        invoker = BaseProcInvoker("tool", version="1.0")
        self.assertEqual("tool", invoker.command_basename)
        self.assertEqual("1.0", invoker.version)
        with self.assertRaises(NotImplementedError):
            invoker.run([])
        with self.assertRaises(NotImplementedError):
            invoker.check_output([])
        with self.assertRaises(NotImplementedError):
            invoker.Popen([])
        self.assertFalse(invoker.present())
        self.assertTrue(invoker.required())
        self.assertFalse(invoker.install())

    def test_array_as_command_quoting(self):
        self.assertEqual("tool 'a' \"it's\" 'b c'", BaseProcInvoker("tool").array_as_command(["a", "it's", "b c"]))


class SubprocessProcInvokerTest(unittest.TestCase):
    def make(self, **kwargs):
        return SubprocessProcInvoker("tool", **kwargs)

    def test_run_logs_output_and_returns_code(self):
        invoker = self.make()
        result = Mock(returncode=0, stdout=b"out", stderr=b"err")
        with patch.object(proc_invoker.subprocess, "run", return_value=result) as run:
            self.assertEqual(0, invoker._run(["-v"], {}))
        self.assertTrue(run.call_args.kwargs["capture_output"])
        self.assertFalse(run.call_args.kwargs["text"])

    def test_run_without_log_output(self):
        invoker = self.make()
        result = Mock(returncode=3, stdout=None, stderr=None)
        with patch.object(proc_invoker.subprocess, "run", return_value=result):
            self.assertEqual(3, invoker._run([], {"stdout": subprocess.PIPE}))

    def test_run_interrupt(self):
        with patch.object(proc_invoker.subprocess, "run", return_value=Mock(returncode=130, stdout=None, stderr=None)):
            with self.assertRaises(KeyboardInterrupt):
                self.make()._run([], {})

    def test_run_check_output_popen_with_semaphore(self):
        semaphore = Mock()
        invoker = self.make(semaphore=semaphore)
        invoker.command_path = "/usr/bin/tool"
        with patch.object(proc_invoker.subprocess, "run", return_value=Mock(returncode=0)) as run:
            self.assertEqual(0, invoker.run(["a"]))
        semaphore.acquire.assert_called_once()
        semaphore.release.assert_called_once()
        self.assertEqual(["/usr/bin/tool", "a"], run.call_args.args[0])
        with patch.object(proc_invoker.subprocess, "check_output", return_value="out"):
            self.assertEqual("out", invoker.check_output(["a"]))
        proc = Mock()
        with patch.object(proc_invoker.subprocess, "Popen", return_value=proc):
            self.assertIs(proc, invoker.Popen(["a"]))

    def test_build_command_empty_arguments(self):
        invoker = self.make()
        invoker.command_path = "/usr/bin/tool"
        self.assertEqual(["/usr/bin/tool"], invoker._build_command([]))

    def test_get_command_caches_and_parses_version(self):
        invoker = self.make(version_parser=lambda path: "6.1")
        with patch.object(invoker, "_find_or_install", return_value="/usr/bin/tool"):
            self.assertEqual("/usr/bin/tool", invoker._get_command())
            self.assertEqual("/usr/bin/tool", invoker._get_command())
        self.assertEqual("6.1", invoker.version)

    def test_find_or_install_paths(self):
        invoker = self.make(required=True)
        with (
            patch.object(invoker, "find_command", return_value="/usr/bin/tool"),
            patch.object(os.path, "exists", return_value=True),
        ):
            self.assertEqual("/usr/bin/tool", invoker._find_or_install())
        optional = self.make(required=False)
        with (
            patch.object(optional, "find_command", return_value=None),
            patch.object(optional, "install", return_value=False),
        ):
            self.assertIsNone(optional._find_or_install())
        with (
            patch.object(optional, "find_command", return_value=None),
            patch.object(optional, "install", return_value=True),
            patch.object(os.path, "exists", return_value=False),
        ):
            self.assertIsNone(optional._find_or_install())
        required = self.make(required=True)
        with (
            patch.object(required, "find_command", return_value=None),
            patch.object(required, "install", return_value=False),
        ):
            with self.assertRaises(FileNotFoundError):
                required._find_or_install()

    def test_find_command_uses_which_and_required_install_present(self):
        invoker = self.make(required=False, version_target=["5."])
        with patch.object(proc_invoker, "which", return_value="/usr/bin/tool"):
            self.assertEqual("/usr/bin/tool", invoker.find_command())
        self.assertFalse(invoker.required())
        self.assertFalse(invoker.install())
        invoker.command_path = "/usr/bin/tool"
        with patch.object(os, "access", return_value=True):
            self.assertTrue(invoker.present())
        invoker.command_path = None
        with patch.object(invoker, "_get_command", return_value=None):
            self.assertFalse(invoker.present())

    def test_is_filename_and_find_filename(self):
        invoker = self.make()
        self.assertFalse(invoker._is_filename(""))
        self.assertFalse(invoker._is_filename("noext"))
        self.assertTrue(invoker._is_filename("file.mkv"))
        self.assertEqual("Show.mkv", invoker._find_filename_in_arguments(["-i", "/media/Show.mkv", "out"]))
        self.assertEqual("Show.mkv", invoker._find_filename_in_arguments(["-i", "--input=/media/Show.mkv"]))
        self.assertIsNone(invoker._find_filename_in_arguments(["-i"]))


class MockProcInvokerTest(unittest.TestCase):
    def test_run_and_check_output_dict_mock(self):
        invoker = MockProcInvoker(
            "tool",
            mocks=[
                {"method_name": "run", "result": 0, "arguments": ["a"], "kwargs": {}},
                {"method_name": "check_output", "result": "out"},
            ],
        )
        self.assertTrue(invoker.present())
        self.assertTrue(invoker.required())
        self.assertEqual(0, invoker.run(["a"]))
        self.assertEqual("out", invoker.check_output(["b"]))
        invoker.verify()

    def test_get_mock_errors(self):
        invoker = MockProcInvoker("tool", mocks=[])
        with self.assertRaises(ChildProcessError):
            invoker.run([])
        invoker = MockProcInvoker("tool", mocks=[{"method_name": "run", "result": 0}])
        with self.assertRaises(ChildProcessError):
            invoker.check_output([])
        invoker = MockProcInvoker("tool", mocks=[{"result": 5, "arguments": ["x"]}])
        with self.assertRaises(ChildProcessError):
            invoker.run(["y"])
        invoker = MockProcInvoker("tool", mocks=[{"result": 5, "kwargs": {"check": True}}])
        with self.assertRaises(ChildProcessError):
            invoker.run([])
        invoker = MockProcInvoker("tool", mocks=[{"result": 7}])
        self.assertEqual(7, invoker.run(["anything"]))
        invoker = MockProcInvoker("tool", mocks=[lambda method, args, **kw: (method, args)])
        self.assertEqual(("run", ["z"]), invoker.run(["z"]))

    def test_popen_variants(self):
        proc = subprocess.Popen(["true"])
        invoker = MockProcInvoker("tool", mocks=[proc])
        self.assertIs(proc, invoker.Popen([]))
        invoker = MockProcInvoker("tool", mocks=["text-output"])
        opened = invoker.Popen([])
        self.assertEqual("text-output", opened.stdout.read())
        invoker = MockProcInvoker("tool", mocks=[b"bytes-output"])
        opened = invoker.Popen([])
        self.assertEqual(b"bytes-output", opened.stdout.read())

    def test_verify_reports_remaining(self):
        invoker = MockProcInvoker("tool", mocks=[{"result": 0}])
        with self.assertRaises(AssertionError):
            invoker.verify()
        self.assertFalse(MockProcInvoker("tool", mocks=[], required=False).required())


class PreFlightCheckTest(unittest.TestCase):
    def test_disabled_returns_early(self):
        with patch.object(proc_invoker.config, "get_global_config_boolean", return_value=False):
            self.assertIsNone(proc_invoker.pre_flight_check())

    def test_all_present_returns(self):
        invoker = Mock(required=lambda: True, present=lambda: None, command_basename="tool")
        with (
            patch.object(proc_invoker.config, "get_global_config_boolean", return_value=True),
            patch.object(proc_invoker, "_all_invokers", [invoker]),
        ):
            self.assertIsNone(proc_invoker.pre_flight_check())

    def test_missing_required_exits_255(self):
        invoker = Mock(required=lambda: True, command_basename="missing")
        invoker.present.side_effect = FileNotFoundError("nope")
        with (
            patch.object(proc_invoker.config, "get_global_config_boolean", return_value=True),
            patch.object(proc_invoker, "_all_invokers", [invoker]),
            patch.object(proc_invoker.sys, "exit", side_effect=SystemExit) as exit_mock,
        ):
            with self.assertRaises(SystemExit):
                proc_invoker.pre_flight_check()
        exit_mock.assert_called_once_with(255)


class FakeStream(io.StringIO):
    def fileno(self):
        return 0


class FakeProc:
    def __init__(self, stdout_text="", stderr_text=""):
        self.stdout = FakeStream(stdout_text) if stdout_text is not None else None
        self.stderr = FakeStream(stderr_text) if stderr_text is not None else None
        self._polls = 0

    def poll(self):
        self._polls += 1
        return 0 if self._polls > 2 else None


class ProcessStreamGeneratorTest(unittest.TestCase):
    def test_generator_yields_lines(self):
        proc = FakeProc("out1\nout2\n", "err1\n")
        gen = ProcessStreamGenerator(proc)
        with patch.object(proc_invoker.os, "set_blocking"):
            pairs = list(gen.generator())
        self.assertEqual([("out1\n", "err1\n"), ("out2\n", "")], pairs)
        self.assertEqual("out1\nout2\n", gen.stdout_str())
        self.assertEqual("err1\n", gen.stderr_str())

    def test_generator_without_streams(self):
        gen = ProcessStreamGenerator(FakeProc(None, None))
        self.assertEqual([], list(gen.generator()))


class StreamCapturingLoggerTest(unittest.TestCase):
    def setUp(self):
        self.original_stdout = sys.stdout

    def tearDown(self):
        sys.stdout = self.original_stdout

    def test_write_with_logger(self):
        logger = Mock()
        capture = StreamCapturingLogger("stdout", logger=logger)
        capture.write("partial")
        self.assertEqual([], logger.log.call_args_list)
        capture.write("done\n")
        logger.log.assert_called_once()
        self.assertIn("partialdone", logger.log.call_args.args[1])
        capture.finish()
        self.assertIs(self.original_stdout, sys.stdout)

    def test_write_without_logger_and_flush(self):
        capture = StreamCapturingLogger("stdout")
        capture.write("line\n")
        capture.write("tail")
        capture.flush()
        self.assertEqual(["line\n", "tail"], capture.captured)
        capture.finish(output=False)
        self.assertIs(self.original_stdout, sys.stdout)

    def test_finish_outputs_captured_lines(self):
        capture = StreamCapturingLogger("stdout")
        capture.write("hello\n")
        output = io.StringIO()
        capture.save = output
        capture.finish()
        self.assertEqual("hello\n", output.getvalue())

    def test_isatty_delegates(self):
        capture = StreamCapturingLogger("stdout", logger=Mock())
        self.assertFalse(capture.isatty())
        capture.save = io.StringIO()
        self.assertFalse(capture.isatty())
        capture.finish(output=False)

    def test_pickle_state_roundtrip(self):
        logger = logging.getLogger("roundtrip")
        capture = StreamCapturingLogger("stdout", logger=logger)
        state = capture.__getstate__()
        restored = object.__new__(StreamCapturingLogger)
        restored.name = "stdout"
        restored.save = self.original_stdout
        restored.__setstate__(state)
        self.assertEqual("stdout", restored.name)
        self.assertIs(logger, restored.logger)
        restored.finish()


class StreamCapturingProgressTest(unittest.TestCase):
    def setUp(self):
        self.original_stdout = sys.stdout

    def tearDown(self):
        sys.stdout = self.original_stdout

    def test_write_reports_percentage_and_finish_stops(self):
        progress = Progress("job")
        capture = StreamCapturingProgress("stdout", progress)
        capture.write("progress 42% done")
        self.assertEqual(42, progress.last_position)
        capture.write("no percent here")
        self.assertEqual(42, progress.last_position)
        capture.flush()
        capture.finish()
        self.assertIs(self.original_stdout, sys.stdout)


if __name__ == "__main__":
    unittest.main()
