import logging
import signal
import unittest
from unittest.mock import Mock, mock_open, patch

from common import progress
from common.progress import Gauge, Progress, ProgressLog


class ProgressTest(unittest.TestCase):
    def test_progress_percent_and_eta(self):
        p = Progress("job")
        p.start(0, 100)
        p.progress(50)
        self.assertEqual(50, p.pct)
        self.assertIsNotNone(p.eta)
        self.assertEqual(50, p.last_position)

    def test_progress_none_and_invalid_range(self):
        p = Progress("job")
        p.progress(None)
        self.assertEqual(0, p.last_position)
        p.start(10, 10)
        p.progress(10)
        self.assertIsNone(p.pct)
        self.assertIsNone(p.eta)

    def test_progress_eta_uses_pct_history(self):
        p = Progress("job")
        p.start(0, 100)
        p.progress(30)
        p.progress(60)
        self.assertIsNotNone(p.eta)

    def test_progress_inc_and_end_inc(self):
        p = Progress("job")
        p.start(0, 100)
        p.progress_inc(25, start_inc=0, end_inc=0)
        self.assertEqual(25, p.last_position)
        p.progress_inc(-5)  # non-positive value is a no-op
        self.assertEqual(25, p.last_position)
        p.end_inc(100)
        self.assertEqual(13, p.pct)  # ceil(100 * 25 / 200)

    def test_human_durations(self):
        p = Progress("job")
        self.assertEqual("00:00", p.human_duration(0))
        self.assertEqual("01:30", p.human_duration(90))
        self.assertEqual("01:00:05", p.human_duration(3605))
        self.assertEqual("??:??", p.remaining_human_duration())
        p.eta = 10**10
        self.assertNotEqual("??:??", p.remaining_human_duration())
        p._start_time = 0.0
        self.assertNotEqual("00:00", p.elapsed_human_duration())

    def test_position_str_and_range(self):
        p = Progress("job")
        p.start(0, 100)
        self.assertEqual("", p.position_str(0))
        p.progress(50)
        self.assertEqual(" 50%", p.position_str(50))
        p.renderer = lambda pos: f"pos={pos}"
        self.assertEqual("pos=42", p.position_str(42))
        self.assertEqual((0, 100), p.range())

    def test_update_reporting_throttling(self):
        p = Progress("job")
        p.start(0, 100)
        p.progress(10)
        self.assertTrue(p.update_reporting())
        self.assertFalse(p.update_reporting())
        p._last_report_time = 0.0
        p.progress(20)
        self.assertTrue(p.update_reporting())


class ProgressLogTest(unittest.TestCase):
    def test_start_stop_progress_logging(self):
        p = ProgressLog("job")
        with self.assertLogs("common.progress", level="INFO") as logs:
            p.start(0, 10, "going")
            p.start(10, 10, "flat with msg")
            p.start(10, 10)
            p.progress(5, "half")
            p.stop()
        self.assertTrue(any("job" in line for line in logs.output))

    def test_progress_with_renderer(self):
        p = ProgressLog("job")
        p.start(0, 10)
        p.renderer = lambda pos: f"r{pos}"
        p.progress(5)
        self.assertEqual(5, p.last_position)


class GaugeTest(unittest.TestCase):
    def test_value_and_ranges(self):
        g = Gauge("cpu", 0, 100)
        self.assertTrue(g.is_normal(10))  # no normal_range means anything is normal
        g.normal_range = (0, 80)
        self.assertTrue(g.is_normal(50))
        self.assertFalse(g.is_normal(90))
        self.assertFalse(g.is_normal())  # no last value
        g.value(95)
        self.assertFalse(g.is_normal())  # last_value 95 is outside (0, 80)
        self.assertFalse(g.is_warning(50))
        g.warning_range = (80, 90)
        self.assertTrue(g.is_warning(85))
        self.assertFalse(g.is_critical(95))
        g.critical_range = (90, 101)
        self.assertTrue(g.is_critical(None))  # falls back to last_value
        self.assertEqual("95", g.value_str(95))
        self.assertEqual("", g.value_str(None))
        g.renderer = lambda v: f"{v:.1f}%"
        self.assertEqual("95.0%", g.value_str(95))

    def test_update_reporting_throttling(self):
        g = Gauge("mem")
        self.assertFalse(g.update_reporting())
        g.value(1.0)
        self.assertTrue(g.update_reporting())
        self.assertFalse(g.update_reporting())


class ReporterTest(unittest.TestCase):
    def tearDown(self):
        progress.set_progress_reporter(None)

    def test_module_level_progress_and_gauge(self):
        p = progress.progress("job", 0, 10)
        self.assertIsInstance(p, ProgressLog)
        p.progress(5)
        g = progress.gauge("cpu", 0, 100)
        self.assertIsInstance(g, progress.GaugeLog)
        g.value(1.0)

    def test_gauge_log_value_logging(self):
        gauge = progress.GaugeLog("cpu", 0, 100)
        progress._GAUGES[:] = [gauge]
        try:
            with self.assertLogs("common.progress", level="INFO"):
                gauge.value(50.0)
        finally:
            progress._GAUGES.clear()

    def test_set_progress_reporter_none_restores_default(self):
        progress.set_progress_reporter(progress.SubprocessProgressReporter(Mock()))
        progress.set_progress_reporter(None)
        self.assertIsInstance(progress._progress_reporter, progress.ProgressReporter)


class MessageTest(unittest.TestCase):
    def setUp(self):
        progress._PROGRESS_BY_TASK.clear()
        progress._GAUGE_BY_NAME.clear()

    def test_start_progress_stop_messages(self):
        progress.ProgressStartMessage("job", 0, 10).apply()
        self.assertIn("job", progress._PROGRESS_BY_TASK)
        progress.ProgressProgressMessage("job", 5).apply()
        self.assertEqual(5, progress._PROGRESS_BY_TASK["job"].last_position)
        progress.ProgressProgressMessage("missing", 5).apply()  # KeyError swallowed
        progress.ProgressStopMessage("job").apply()
        self.assertNotIn("job", progress._PROGRESS_BY_TASK)
        progress.ProgressStopMessage("missing").apply()

    def test_gauge_messages(self):
        progress.GaugeCreateMessage("cpu", 0, 100).apply()
        self.assertIn("cpu", progress._GAUGE_BY_NAME)
        progress.GaugeValueMessage("cpu", 42).apply()
        self.assertEqual(42, progress._GAUGE_BY_NAME["cpu"].last_value)
        progress.GaugeValueMessage("missing", 1).apply()

    def test_log_message_and_handler(self):
        queue = Mock()
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hi", (), None)
        handler = progress.SubprocessLogHandler(queue)
        handler.emit(record)
        self.assertIsInstance(queue.put_nowait.call_args.args[0], progress.LogMessage)
        progress.LogMessage(record).apply()  # delegates to root handlers; no assertion needed

    def test_subprocess_progress_and_gauge(self):
        queue = Mock()
        p = progress.SubprocessProgress("job", queue)
        p.start(0, 10)
        p.progress(5, "half")
        p.stop("done")
        self.assertEqual(3, queue.put_nowait.call_count)
        g = progress.SubprocessGauge("cpu", 0, 100, queue)
        g.value(1.0)
        self.assertEqual(5, queue.put_nowait.call_count)


class QueueFeedTest(unittest.TestCase):
    def test_feed_processes_until_none(self):
        class FakeQueue:
            def __init__(self):
                self.items = [Mock(), None]
                self.done = 0

            def get(self, block=False, timeout=None):
                return self.items.pop(0)

            def task_done(self):
                self.done += 1

        queue = FakeQueue()
        progress._progress_queue_feed(queue)
        self.assertEqual(1, queue.done)

    def test_feed_tolerates_empty_and_errors(self):
        from multiprocessing.managers import RemoteError
        from queue import Empty

        class FlakyQueue:
            def __init__(self):
                self.calls = 0

            def get(self, block=False, timeout=None):
                self.calls += 1
                if self.calls == 1:
                    raise Empty()
                if self.calls == 2:
                    raise RemoteError("closed")
                return None

            def task_done(self):
                pass

        progress._progress_queue_feed(FlakyQueue())  # returns without raising

    def test_feed_swallows_apply_errors(self):
        class BadQueue:
            def __init__(self):
                self.items = [Mock(apply=Mock(side_effect=ValueError("boom"))), None]

            def get(self, block=False, timeout=None):
                return self.items.pop(0)

            def task_done(self):
                pass

        with patch.object(progress, "_logger"):
            progress._progress_queue_feed(BadQueue())


class SetupTest(unittest.TestCase):
    def test_setup_parent_progress_caches(self):
        progress._PROGRESS_QUEUE = None
        queue = Mock()
        manager = Mock()
        manager.Queue.return_value = queue
        thread = Mock()
        with (
            patch.object(progress.multiprocessing, "Manager", return_value=manager),
            patch.object(progress.threading, "Thread", return_value=thread),
        ):
            self.assertIs(queue, progress.setup_parent_progress())
            self.assertIs(queue, progress.setup_parent_progress())
        progress._PROGRESS_QUEUE = None

    def test_setup_subprocess_progress_once(self):
        progress._subprocess_progress_configured = False
        old_handlers = logging.root.handlers[:]
        try:
            with patch.object(progress.signal, "signal") as sig:
                progress.setup_subprocess_progress(Mock(), logging.INFO)
                progress.setup_subprocess_progress(Mock(), logging.INFO)
            sig.assert_called_once_with(signal.SIGINT, signal.SIG_IGN)
            self.assertTrue(progress._subprocess_progress_configured)
        finally:
            logging.root.handlers[:] = old_handlers
            progress.set_progress_reporter(None)
            progress._subprocess_progress_configured = False


class ComputeGaugesTest(unittest.TestCase):
    def setUp(self):
        progress._GAUGES.clear()

    def tearDown(self):
        progress._GAUGES.clear()
        progress.set_progress_reporter(None)

    def test_no_gpu_when_not_tty(self):
        with (
            patch.object(progress.sys.stdout, "isatty", return_value=False),
            patch.object(progress.hwaccel, "hwaccel_gpustat", return_value=(50, 60)) as gpustat,
        ):
            gauges = progress.ComputeGauges()
            gpustat.assert_not_called()
        self.assertIsNone(gauges.gpu_percent)
        with (
            patch.object(progress.os, "getloadavg", return_value=(1.0, 2.0, 3.0)),
            patch.object(progress.psutil, "cpu_percent", return_value=25.0),
            patch.object(progress.psutil, "virtual_memory", return_value=Mock(percent=40.0)),
        ):
            gauges.update()

    def test_gpu_gauges_when_tty(self):
        with (
            patch.object(progress.sys.stdout, "isatty", return_value=True),
            patch.object(progress.hwaccel, "hwaccel_gpustat", return_value=(50, 60)),
        ):
            gauges = progress.ComputeGauges()
        self.assertIsNotNone(gauges.gpu_percent)
        self.assertEqual(50, gauges.gpu_percent.last_value)
        self.assertEqual(60, gauges.gmem_percent.last_value)


class LinuxIOWaitGaugeTest(unittest.TestCase):
    def setUp(self):
        progress._GAUGES.clear()

    def tearDown(self):
        progress._GAUGES.clear()

    def _open_with(self, content):
        return patch("builtins.open", mock_open(read_data=content))

    def test_stats_and_update(self):
        content = "cpu  100 0 50 800 10 1 2 3 0 0\n"
        with self._open_with(content):
            gauge_obj = progress.LinuxIOWaitGauge()
            self.assertEqual(10, gauge_obj._last_stats["iowait"])
            gauge_obj.update()  # same total -> no value recorded
            self.assertIsNone(gauge_obj.gauge.last_value)
        content2 = "cpu  200 0 100 1600 20 2 4 6 0 0\n"
        with self._open_with(content2):
            gauge_obj.update()
            self.assertIsNotNone(gauge_obj.gauge.last_value)

    def test_stats_failure_returns_none(self):
        with (
            patch("builtins.open", Mock(side_effect=OSError("no proc"))),
            patch.object(progress.logging.root, "warning"),
        ):
            gauge_obj = progress.LinuxIOWaitGauge()
            self.assertIsNone(gauge_obj._last_stats)
            gauge_obj.update()  # no-op without current stats


class ProgressBranchTest(unittest.TestCase):
    def _open_with(self, content):
        return patch("builtins.open", mock_open(read_data=content))

    def test_eta_uses_pct_history_bucket(self):
        p = Progress("job")
        p.start(0, 100)
        p.progress(40)
        p.progress(60)
        self.assertIsNotNone(p.eta)

    def test_progresslog_renderer_and_msg(self):
        p = ProgressLog("job")
        p.start(0, 10)
        p.renderer = lambda pos: f"r{pos}"
        p._last_report_time = 0.0
        with self.assertLogs("common.progress", level="INFO"):
            p.progress(5, "half")

    def test_gauge_warning_none_fallbacks(self):
        g = Gauge("g", 0, 100)
        self.assertFalse(g.is_warning(None))
        g.warning_range = (80, 90)
        g.value(85)
        self.assertTrue(g.is_warning(None))
        self.assertFalse(g.is_warning(50))

    def test_gauge_log_critical_and_warning_levels(self):
        progress._GAUGES.clear()
        try:
            g = progress.GaugeLog("cpu", 0, 100)
            g.warning_range = (80, 90)
            g.critical_range = (90, 101)
            progress._GAUGES[:] = [g]
            with self.assertLogs("common.progress", level="CRITICAL"):
                g.value(95.0)
            g._last_report_time = 0.0
            with self.assertLogs("common.progress", level="WARNING"):
                g.value(85.0)
        finally:
            progress._GAUGES.clear()

    def test_subprocess_reporter_creates(self):
        queue = Mock()
        reporter = progress.SubprocessProgressReporter(queue)
        p = reporter._create_progress("job")
        self.assertIsInstance(p, progress.SubprocessProgress)
        g = reporter._create_gauge("cpu", 0, 100)
        self.assertIsInstance(g, progress.SubprocessGauge)

    def test_compute_gauges_update_with_gpu(self):
        progress._GAUGES.clear()
        try:
            with (
                patch.object(progress.sys.stdout, "isatty", return_value=True),
                patch.object(progress.hwaccel, "hwaccel_gpustat", return_value=(50, 60)),
            ):
                gauges = progress.ComputeGauges()
            with (
                patch.object(progress.os, "getloadavg", return_value=(1.0, 2.0, 3.0)),
                patch.object(progress.psutil, "cpu_percent", return_value=25.0),
                patch.object(progress.psutil, "virtual_memory", return_value=Mock(percent=40.0)),
                patch.object(progress.hwaccel, "hwaccel_gpustat", return_value=(55, None)),
            ):
                gauges.update()
            self.assertEqual(55, gauges.gpu_percent.last_value)
            # gmem None branch: value unchanged from init
            self.assertEqual(60, gauges.gmem_percent.last_value)
        finally:
            progress._GAUGES.clear()
            progress.set_progress_reporter(None)

    def test_start_compute_gauges_no_proc_and_first_update(self):
        progress._GAUGES.clear()
        timer = Mock()
        try:
            with (
                patch.object(progress.os.path, "exists", return_value=False),
                patch.object(progress.threading, "Timer", return_value=timer),
                patch.object(progress, "ComputeGauges", return_value=Mock()),
            ):
                progress.start_compute_gauges(interval=5)
            timer.start.assert_called_once()
            # invoke the captured update(first=False) to cover update branch
            timer_factory = patch.object(progress.threading, "Timer", return_value=timer)
            with timer_factory as tf:
                progress.start_compute_gauges(interval=5)
            fn = tf.call_args.args[1]
            fn(first=False)
        finally:
            progress._GAUGES.clear()
            progress.set_progress_reporter(None)

    def test_is_critical_none_without_last_value(self):
        g = Gauge("g", 0, 100)
        self.assertFalse(g.is_critical(None))

    def test_compute_gauges_update_gpu_none_gmem_set(self):
        progress._GAUGES.clear()
        try:
            with (
                patch.object(progress.sys.stdout, "isatty", return_value=True),
                patch.object(progress.hwaccel, "hwaccel_gpustat", return_value=(50, 60)),
            ):
                gauges = progress.ComputeGauges()
            with (
                patch.object(progress.os, "getloadavg", return_value=(1.0, 2.0, 3.0)),
                patch.object(progress.psutil, "cpu_percent", return_value=25.0),
                patch.object(progress.psutil, "virtual_memory", return_value=Mock(percent=40.0)),
                patch.object(progress.hwaccel, "hwaccel_gpustat", return_value=(None, 70)),
            ):
                gauges.update()
            self.assertEqual(50, gauges.gpu_percent.last_value)
            self.assertEqual(70, gauges.gmem_percent.last_value)
        finally:
            progress._GAUGES.clear()
            progress.set_progress_reporter(None)

    def test_get_last_progress_time(self):
        p = Progress("job")
        self.assertIsNone(p.get_last_progress_time())
        p._last_report_time = 123.0
        self.assertEqual(123.0, p.get_last_progress_time())

    def test_start_compute_gauges_with_io_gauge(self):
        progress._GAUGES.clear()
        try:
            with (
                patch.object(progress.os.path, "exists", return_value=True),
                patch.object(progress, "LinuxIOWaitGauge", return_value=Mock()) as io_cls,
                patch.object(progress.threading, "Timer", return_value=Mock()) as timer_cls,
                patch.object(progress, "ComputeGauges", return_value=Mock()) as cg,
            ):
                progress.start_compute_gauges(interval=5)
            io_cls.assert_called_once()
            cg.assert_called_once()
            fn = timer_cls.call_args.args[1]
            fn(first=False)
            cg.return_value.update.assert_called()
            io_cls.return_value.update.assert_called()
        finally:
            progress._GAUGES.clear()
            progress.set_progress_reporter(None)

    def test_stats_no_cpu_line_returns_none(self):
        with self._open_with("MemTotal: 1\n"):
            self.assertIsNone(progress.LinuxIOWaitGauge()._last_stats)

    def test_update_sets_last_stats_when_first_was_none(self):
        with (
            patch("builtins.open", Mock(side_effect=OSError("no proc"))),
            patch.object(progress.logging.root, "warning"),
        ):
            gauge_obj = progress.LinuxIOWaitGauge()
        with self._open_with("cpu  100 0 50 800 10 1 2 3 0 0\n"):
            gauge_obj.update()
        self.assertIsNotNone(gauge_obj._last_stats)


if __name__ == "__main__":
    unittest.main()
