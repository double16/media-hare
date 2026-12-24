import curses
import logging
import unittest
from unittest.mock import Mock, patch

from common import progress, terminalui


def _make_screen(lines=24, cols=80):
    screen = Mock()
    screen.getmaxyx.return_value = (lines, cols)
    screen.getch.return_value = -1
    return screen


def _set_curses_ui(screen=None):
    ui = Mock()
    ui.screen.getch.return_value = -1
    terminalui._CURSESUI = ui
    return ui


def _make_log_handler(pad, window):
    # Prevent the handler's flush_logs callback from being registered with the
    # real atexit module, where it would fire at interpreter shutdown.
    with patch.object(terminalui.atexit, "register"):
        return terminalui.CursesLogHandler(pad, window)


class LogHandlerTest(unittest.TestCase):
    def setUp(self):
        self._old_ui = terminalui._CURSESUI
        _set_curses_ui()
        self.pad = Mock()
        self.pad.getmaxyx.return_value = (10, 40)
        self.window = Mock()
        self.window.getbegyx.return_value = (0, 0)
        self.window.getmaxyx.return_value = (5, 40)
        self.handler = _make_log_handler(self.pad, self.window)
        self.addCleanup(setattr, terminalui, "_CURSESUI", self._old_ui)

    def _record(self, level=logging.INFO, msg="hello\nworld"):
        return logging.LogRecord("test", level, __file__, 42, msg, (), None)

    def test_emit_writes_cleaned_message(self):
        self.handler.emit(self._record())
        self.pad.insnstr.assert_called_once()
        args = self.pad.insnstr.call_args.args
        self.assertIn("hello world", args[2])
        self.assertEqual(0, self.handler.y - 1)

    def test_emit_error_record_is_kept(self):
        self.handler.emit(self._record(logging.ERROR, "boom"))
        self.assertEqual(1, len(self.handler.log_records_on_close))

    def test_emit_wraps_when_full(self):
        self.handler.y = 10
        self.handler.emit(self._record())
        self.pad.move.assert_called_once_with(0, 0)
        self.pad.insdelln.assert_called_once_with(-1)

    def test_emit_swallows_window_errors(self):
        self.pad.getmaxyx.side_effect = curses.error("broken")
        self.handler.emit(self._record())  # must not raise

    def test_refresh_and_resize(self):
        self.handler.refresh()
        self.pad.refresh.assert_called_once()
        self.handler.resize()
        self.window.clear.assert_called_once()
        self.window.border.assert_called_once()


class ProgressWindowTest(unittest.TestCase):
    def setUp(self):
        self._old_ui = terminalui._CURSESUI
        _set_curses_ui()
        self.window = Mock()
        self.window.getmaxyx.return_value = (10, 40)
        self.window.getbegyx.return_value = (0, 0)
        self.pw = terminalui.ProgressWindow(self.window)
        self.addCleanup(setattr, terminalui, "_CURSESUI", self._old_ui)

    def test_start_progress_stop_cycle(self):
        task = terminalui.ProgressCurses("job", self.pw)
        task.start(0, 100)
        self.assertIn("job", self.pw.tasks)
        self.assertGreaterEqual(task.relative_row, 0)
        task.progress(50)
        task.stop()
        self.assertNotIn("job", self.pw.tasks)

    def test_start_with_existing_task_reuses_row(self):
        task1 = terminalui.ProgressCurses("job", self.pw)
        task1.start(0, 100)
        row = task1.relative_row
        task2 = terminalui.ProgressCurses("job", self.pw)
        task2.start(0, 100)
        self.assertEqual(row, task2.relative_row)

    def test_draw_narrow_window_draws_nothing(self):
        self.window.getmaxyx.return_value = (10, 8)
        task = terminalui.ProgressCurses("job", self.pw)
        task.relative_row = 0
        self.pw._draw(task, 10, "msg")
        self.window.addstr.assert_called_with("")

    def test_draw_with_eta_and_renderer(self):
        self.window.getmaxyx.return_value = (10, 40)
        task = terminalui.ProgressCurses("job", self.pw)
        task.relative_row = 0
        task.pct = 50
        task.eta = 9999999999.0
        task.renderer = lambda pos: f"{pos}%"
        self.pw._draw(task, 50, "half")
        drawn = self.window.addstr.call_args.args[0]
        self.assertIn("50%", drawn)
        self.assertIn("=", drawn)

    def test_allocate_row_replaces_oldest_when_full(self):
        self.window.getmaxyx.return_value = (1, 40)
        first = terminalui.ProgressCurses("first", self.pw)
        first.start(0, 100)
        self.assertEqual(0, first.relative_row)
        second = terminalui.ProgressCurses("second", self.pw)
        second.start(0, 100)
        self.assertEqual(0, second.relative_row)
        self.assertNotIn("first", self.pw.tasks)

    def test_closed_window_ignores_events(self):
        self.pw.close()
        task = terminalui.ProgressCurses("job", self.pw)
        self.pw.start(task)
        self.pw.progress(task, 10, "x")
        self.pw.stop(task)
        self.pw.resize()
        self.pw.refresh()
        self.assertEqual({}, self.pw.tasks)

    def test_resize_resets_out_of_range_rows(self):
        task = terminalui.ProgressCurses("job", self.pw)
        task.relative_row = 99
        self.pw.tasks["job"] = task
        self.pw.resize()
        self.assertEqual(-1, task.relative_row)


class GaugeWindowTest(unittest.TestCase):
    def setUp(self):
        self._old_ui = terminalui._CURSESUI
        _set_curses_ui()
        self.window = Mock()
        self.window.getmaxyx.return_value = (5, 40)
        self.window.getbegyx.return_value = (0, 0)
        self.gw = terminalui.GaugeWindow(self.window)
        self.addCleanup(setattr, terminalui, "_CURSESUI", self._old_ui)

    def test_create_and_value_redraw(self):
        gauge = terminalui.GaugeCurses("cpu", 0.0, 100.0, self.gw)
        self.assertIn("cpu", self.gw.gauges)
        gauge.value(50.0)
        self.gw.resize()
        self.assertTrue(any("cpu" in str(call) for call in self.window.addstr.call_args_list))

    def test_resize_swallows_curses_error(self):
        gauge = Mock()
        gauge.name = "cpu"
        gauge.last_value = 10.0
        gauge.is_critical.return_value = True
        gauge.value_str.return_value = "10%"
        self.gw.gauges["cpu"] = gauge
        self.window.addstr.side_effect = curses.error("outside")
        self.gw.resize()  # must not raise
        self.window.refresh.assert_called()

    def test_closed_ignores_events(self):
        self.gw.close()
        gauge = Mock(name="cpu")
        self.gw.create(gauge)
        self.gw.value(gauge, 1.0)
        self.gw.resize()
        self.assertEqual({}, self.gw.gauges)


class CursesUITest(unittest.TestCase):
    def test_compute_window_dims(self):
        ui = object.__new__(terminalui.CursesUI)
        ui.screen = _make_screen(24, 80)
        self.assertEqual(
            [(1, 80, 0, 0), (8, 80, 1, 0), (15, 80, 9, 0)],
            ui._compute_window_dims(),
        )

    def test_init_and_close(self):
        screen = _make_screen()
        win = Mock()
        win.getbegyx.return_value = (0, 0)
        win.getmaxyx.return_value = (5, 40)
        old_handlers = logging.root.handlers[:]
        with (
            patch.object(terminalui.curses, "curs_set"),
            patch.object(terminalui.curses, "newpad", return_value=Mock(getmaxyx=lambda: (1000, 500))),
            patch.object(terminalui.curses, "newwin", return_value=win),
            patch.object(progress, "set_progress_reporter"),
            patch.object(terminalui.atexit, "register"),
        ):
            ui = terminalui.CursesUI(screen)
            self.assertIsNotNone(ui.log_handler)
            ui.close()
            ui.close()  # second close is a no-op
        logging.root.handlers[:] = old_handlers
        self.assertTrue(ui._closed)

    def test_resize(self):
        screen = _make_screen()
        ui = object.__new__(terminalui.CursesUI)
        ui._closed = False
        ui.screen = screen
        win = Mock()
        ui.gauge_win = Mock(window=win)
        ui.progress_win = Mock(window=win)
        ui.log_handler = Mock(window=win)
        ui.resize()
        win.resize.assert_called()
        win.mvwin.assert_called()


class TerminalUIWrapperTest(unittest.TestCase):
    def test_wrapper_runs_func_and_closes_ui(self):
        screen = _make_screen()
        ui = Mock()
        with (
            patch.object(terminalui, "pre_flight_check"),
            patch.object(terminalui, "CursesUI", return_value=ui),
            patch.object(terminalui.progress, "start_compute_gauges"),
            patch.object(terminalui.curses, "wrapper", side_effect=lambda main: main(screen)),
            patch.object(terminalui, "StreamCapturingLogger") as capture,
            patch("common.setup_debugging"),
        ):
            result = terminalui.terminalui_wrapper(lambda: 42)
        self.assertEqual(42, result)
        ui.close.assert_called_once_with()
        self.assertIsNone(terminalui._CURSESUI)
        capture.assert_any_call("stderr")
        capture.assert_any_call("stdout")


class TerminalUIBranchTest(unittest.TestCase):
    def setUp(self):
        self._old_ui = terminalui._CURSESUI
        _set_curses_ui()
        self.addCleanup(setattr, terminalui, "_CURSESUI", self._old_ui)

    def test_flush_logs_on_close(self):
        pad = Mock()
        pad.getmaxyx.return_value = (10, 40)
        window = Mock()
        registered = {}
        with patch.object(terminalui.atexit, "register", side_effect=lambda fn: registered.setdefault("fn", fn)):
            handler = terminalui.CursesLogHandler(pad, window)
        record = logging.LogRecord("test", logging.ERROR, __file__, 1, "boom", (), None)
        handler.log_records_on_close.append(record)
        with patch.object(logging, "basicConfig"), patch.object(logging.getLogger("summary"), "handle") as handle:
            registered["fn"]()
        handle.assert_called_once_with(record)

    def test_emit_trims_close_records_to_50(self):
        pad = Mock()
        pad.getmaxyx.return_value = (10, 40)
        handler = _make_log_handler(pad, Mock())
        handler.log_records_on_close = [
            logging.LogRecord("test", logging.ERROR, __file__, 1, "boom", (), None) for _ in range(50)
        ]
        handler.emit(logging.LogRecord("test", logging.ERROR, __file__, 1, "boom", (), None))
        self.assertEqual(50, len(handler.log_records_on_close))

    def test_listener_noops(self):
        listener = terminalui.CursesProgressListener()
        listener.start("t")
        listener.progress("t", 1, "m")
        listener.stop("t")
        listener.close()
        gauge_listener = terminalui.CursesGaugeListener()
        gauge_listener.create(Mock())
        gauge_listener.value(Mock(), 1.0)
        gauge_listener.close()

    def test_allocate_row_early_return_and_draw_guards(self):
        window = Mock()
        window.getmaxyx.return_value = (10, 40)
        pw = terminalui.ProgressWindow(window)
        task = terminalui.ProgressCurses("job", pw)
        task.relative_row = 3
        pw._allocate_row(task)
        self.assertEqual(3, task.relative_row)
        task.relative_row = -1
        pw._draw(task, 1)
        task.relative_row = 99
        pw._draw(task, 1)
        self.assertEqual(-1, task.relative_row)

    def test_draw_medium_width_eta_zero(self):
        window = Mock()
        window.getmaxyx.return_value = (10, 16)
        pw = terminalui.ProgressWindow(window)
        task = terminalui.ProgressCurses("job", pw)
        task.relative_row = 0
        task.pct = 50
        task.eta = 9999999999.0
        pw._draw(task, 50)
        self.assertIn("[", window.addstr.call_args.args[0])

    def test_resize_draws_in_range_tasks(self):
        window = Mock()
        window.getmaxyx.return_value = (10, 40)
        pw = terminalui.ProgressWindow(window)
        task = terminalui.ProgressCurses("job", pw)
        task.relative_row = 0
        task.pct = 10
        pw.tasks["job"] = task
        pw.resize()
        window.addstr.assert_called()

    def test_progress_allocate_failure_returns(self):
        window = Mock()
        window.getmaxyx.return_value = (0, 40)
        pw = terminalui.ProgressWindow(window)
        task = terminalui.ProgressCurses("job", pw)
        task.relative_row = -1
        pw.progress(task, 10, "m")
        self.assertEqual(-1, task.relative_row)

    def test_gauge_window_multiple_and_critical(self):
        window = Mock()
        window.getmaxyx.return_value = (5, 40)
        window.getbegyx.return_value = (0, 0)
        gw = terminalui.GaugeWindow(window)
        g1 = terminalui.GaugeCurses("cpu", 0, 100, gw)
        g1.critical_range = (90, 101)
        g1.value(95.0)
        g2 = terminalui.GaugeCurses("mem", 0, 100, gw)
        g2.value(10.0)
        gw.resize()
        self.assertTrue(any(c.args and c.args[0] == " | " for c in window.addstr.call_args_list))

    def test_curses_progress_reporter(self):
        pw = Mock()
        gw = Mock()
        reporter = terminalui.CursesProgressReporter(pw, gw)
        self.assertIsInstance(reporter._create_progress("job"), terminalui.ProgressCurses)
        self.assertIsInstance(reporter._create_gauge("cpu", 0, 100), terminalui.GaugeCurses)

    def test_curses_ui_curs_set_exceptions(self):
        screen = _make_screen()
        win = Mock()
        win.getbegyx.return_value = (0, 0)
        win.getmaxyx.return_value = (5, 40)
        old_handlers = logging.root.handlers[:]
        with (
            patch.object(terminalui.curses, "curs_set", side_effect=Exception("no curs")),
            patch.object(terminalui.curses, "newpad", return_value=Mock(getmaxyx=lambda: (1000, 500))),
            patch.object(terminalui.curses, "newwin", return_value=win),
            patch.object(progress, "set_progress_reporter"),
            patch.object(terminalui.atexit, "register"),
        ):
            ui = terminalui.CursesUI(screen)
            ui.close()  # curs_set exception swallowed again
        logging.root.handlers[:] = old_handlers

    def test_resize_closed_is_noop(self):
        ui = object.__new__(terminalui.CursesUI)
        ui._closed = True
        ui.resize()


if __name__ == "__main__":
    unittest.main()
