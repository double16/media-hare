import importlib.util
import os
import unittest
from unittest.mock import patch


def _load():
    spec = importlib.util.spec_from_file_location(
        "pre_flight_check", os.path.join(os.path.dirname(__file__), "pre_flight_check.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreFlightCheckTest(unittest.TestCase):
    def test_main_returns_zero_when_check_passes(self):
        module = _load()
        with (
            patch.object(module.common, "setup_cli"),
            patch.object(module.proc_invoker, "pre_flight_check", return_value=True),
        ):
            self.assertEqual(0, module.main())

    def test_main_block_exits_zero(self):
        import runpy

        import common
        from common import proc_invoker

        with (
            patch.object(common, "setup_cli"),
            patch.object(proc_invoker, "pre_flight_check", return_value=True),
        ):
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(os.path.join(os.path.dirname(__file__), "pre_flight_check.py"), run_name="__main__")
        self.assertEqual(0, ctx.exception.code)

    def test_main_returns_255_when_check_fails(self):
        module = _load()
        with (
            patch.object(module.common, "setup_cli"),
            patch.object(module.proc_invoker, "pre_flight_check", return_value=False),
        ):
            self.assertEqual(255, module.main())
