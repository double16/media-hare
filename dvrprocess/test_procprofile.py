import os
import sys
import tracemalloc
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from common import procprofile


class ProcProfileTest(unittest.TestCase):
    def setUp(self):
        procprofile._MONITOR_THREAD = None

    def tearDown(self):
        procprofile._MONITOR_THREAD = None
        while not procprofile._QUEUE.empty():
            procprofile._QUEUE.get_nowait()
        if tracemalloc.is_tracing():
            tracemalloc.stop()

    def test_memory_monitor_returns_immediately_on_command(self):
        queue = Mock()
        queue.get.return_value = "stop"
        with patch.object(procprofile, "getrusage") as getrusage:
            procprofile.memory_monitor(queue, poll_interval=0.01)
        getrusage.assert_not_called()

    def test_memory_monitor_stops_tracing_after_stop_command(self):
        queue = Mock()
        queue.get.return_value = "stop"
        procprofile.memory_monitor(queue, poll_interval=0.01)
        self.assertFalse(tracemalloc.is_tracing())

    def test_memory_monitor_stops_tracing_after_snapshot(self):
        class FakeQueue:
            def __init__(self):
                self.calls = 0

            def get(self, timeout=None):
                self.calls += 1
                if self.calls == 1:
                    raise procprofile.Empty("empty")
                return "stop"

        with (
            patch.object(procprofile, "getrusage", return_value=SimpleNamespace(ru_maxrss=1024)),
            patch.object(procprofile.tracemalloc, "take_snapshot", return_value=Mock()),
            patch.object(procprofile, "display_top") as display_top,
        ):
            procprofile.memory_monitor(FakeQueue(), poll_interval=0.01)
        display_top.assert_called_once()
        self.assertFalse(tracemalloc.is_tracing())

    def test_memory_monitor_stops_tracing_when_queue_raises(self):
        queue = Mock()
        queue.get.side_effect = RuntimeError("boom")
        with self.assertRaises(RuntimeError):
            procprofile.memory_monitor(queue, poll_interval=0.01)
        self.assertFalse(tracemalloc.is_tracing())

    def test_tear_down_stops_tracing(self):
        tracemalloc.start()
        self.assertTrue(tracemalloc.is_tracing())
        self.tearDown()
        self.assertFalse(tracemalloc.is_tracing())

    def test_memory_monitor_takes_snapshot_after_rss_growth(self):
        class FakeQueue:
            def __init__(self):
                self.calls = 0

            def get(self, timeout=None):
                self.calls += 1
                if self.calls == 1:
                    raise procprofile.Empty("empty")
                return "stop"

        queue = FakeQueue()
        with (
            patch.object(procprofile, "getrusage", return_value=SimpleNamespace(ru_maxrss=1024)),
            patch.object(procprofile.tracemalloc, "take_snapshot", return_value=Mock()),
            patch.object(procprofile, "display_top") as display_top,
        ):
            procprofile.memory_monitor(queue, poll_interval=0.01)
        display_top.assert_called_once()

    def test_memory_monitor_skips_snapshot_without_growth(self):
        class FakeQueue:
            def __init__(self):
                self.calls = 0

            def get(self, timeout=None):
                self.calls += 1
                if self.calls == 1:
                    raise procprofile.Empty("empty")
                return "stop"

        queue = FakeQueue()
        with patch.object(procprofile, "getrusage", return_value=SimpleNamespace(ru_maxrss=0)):
            procprofile.memory_monitor(queue, poll_interval=0.01)

    def test_display_top_prints_stats_and_total(self):
        frame = SimpleNamespace(filename="/home/user/module/sub/file.py", lineno=42)
        stat = SimpleNamespace(traceback=[frame], size=2048)
        snapshot = Mock()
        snapshot.filter_traces.return_value = snapshot
        snapshot.statistics.return_value = [stat, stat]
        stderr = sys.stderr
        with (
            patch.object(procprofile.linecache, "getline", return_value="  return value  "),
            patch("sys.stderr") as mock_stderr,
        ):
            procprofile.display_top(snapshot, key_type="lineno", limit=1)
        output = "".join(call.args[0] for call in mock_stderr.write.call_args_list)
        self.assertIn("Top 1 lines", output)
        self.assertIn("return value", output)
        self.assertIn("other", output)
        self.assertIn("Total allocated size", output)
        self.assertEqual(stderr, sys.stderr)

    def test_memory_monitor_start_and_stop(self):
        thread = Mock()
        with (
            patch.dict(os.environ, {"MEMORY_MONITOR": "1"}),
            patch.object(procprofile, "Thread", return_value=thread) as thread_cls,
        ):
            procprofile.memory_monitor_start()
            self.assertIsNotNone(procprofile._MONITOR_THREAD)
            procprofile.memory_monitor_start()
            self.assertEqual(1, thread_cls.call_count)
            procprofile.memory_monitor_stop()
            self.assertIsNone(procprofile._MONITOR_THREAD)
            thread.join.assert_called_once_with()

    def test_memory_monitor_start_disabled_by_env(self):
        with patch.dict(os.environ, {"MEMORY_MONITOR": ""}, clear=False):
            procprofile.memory_monitor_start()
        self.assertIsNone(procprofile._MONITOR_THREAD)

    def test_memory_monitor_stop_without_thread(self):
        procprofile.memory_monitor_stop()
        self.assertIsNone(procprofile._MONITOR_THREAD)


if __name__ == "__main__":
    unittest.main()
