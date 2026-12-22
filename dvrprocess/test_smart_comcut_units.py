import importlib.util
import os
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from common import edl_util


def _load():
    spec = importlib.util.spec_from_file_location(
        "smart_comcut", os.path.join(os.path.dirname(__file__), "smart-comcut.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SmartComcutUnitsTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_duration_error_range(self):
        self.assertEqual([30, 30], self.mod.duration_error_range_seconds(1800, sigma=30))
        self.assertEqual([60, 60], self.mod.duration_error_range_seconds(1800, strict=True))
        self.assertEqual([120, 120], self.mod.duration_error_range_seconds(1800))

    def test_commercial_range_and_stats(self):
        cr = self.mod.CommercialRange([100.0, 110.0, 120.0], [10, 10])
        self.assertEqual(110.0, cr.average)
        self.assertEqual(100.0, cr.begin)
        self.assertEqual(120.0, cr.end)
        self.assertIn("min/max", str(cr))
        stats = self.mod.CommercialBreakStats(cr, cr, cr)
        self.assertIn("duration", str(stats))

    def test_breaks_to_populated(self):
        event = edl_util.EdlEvent(1, 2, edl_util.EdlType.CUT)
        self.assertEqual([True, False], self.mod._breaks_to_populated([event, None]))

    def test_cli_bad_option_and_no_args(self):
        with patch.object(self.mod, "usage"):
            self.assertEqual(255, self.mod.smart_comcut_cli(["--bogus"]))
            self.assertEqual(255, self.mod.smart_comcut_cli([]))

    def test_cli_all_options(self):
        captured = {}
        with (
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: captured.update(kw)),
        ):
            self.mod.smart_comcut_cli(
                [
                    "-n",
                    "-k",
                    "-c",
                    "--strict",
                    "-a",
                    "--sigma",
                    "30",
                    "--force-encode",
                    "--crop-frame-fixed",
                    "1280:720",
                    "-v",
                    "h265",
                    "/season",
                ]
            )
        self.assertTrue(captured["dry_run"])
        self.assertTrue(captured["keep"])
        self.assertTrue(captured["commercial_details"])
        self.assertTrue(captured["strict"])
        self.assertTrue(captured["all_videos"])
        self.assertEqual(30.0, captured["sigma"])
        self.assertEqual(["h265"], captured["desired_video_codecs"])
        self.assertEqual("1280:720", captured["crop_frame_fixed"])

    def test_cli_help_returns_255(self):
        with patch.object(self.mod, "usage"):
            self.assertEqual(255, self.mod.smart_comcut_cli(["--help"]))


class SmartComcutRunTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _run(self, root, infos, **overrides):
        files = list(infos)
        breaks = [edl_util.EdlEvent(100, 400, edl_util.EdlType.COMMERCIAL)]
        progress = Mock()
        kwargs = dict(
            dry_run=False,
            keep=False,
            workdir=None,
            preset=None,
            force_encode=False,
            crop_frame_op=self.mod.crop_frame.CropFrameOperation.NONE,
            crop_frame_fixed=None,
            desired_video_codecs=None,
            commercial_details=False,
            strict=False,
            all_videos=False,
            sigma=None,
        )
        is_from_dvr = overrides.pop("is_from_dvr", True)
        expected = overrides.pop("expected", 1500)
        kwargs.update(overrides)
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.mod.os, "walk", return_value=[(root, [], files)]))
            stack.enter_context(patch.object(self.mod.os, "access", return_value=True))
            stack.enter_context(
                patch.object(
                    self.mod.common, "find_input_info", side_effect=lambda path, **kw: infos[os.path.basename(path)]
                )
            )
            stack.enter_context(
                patch.object(
                    self.mod.common,
                    "episode_info",
                    side_effect=lambda info: (
                        info.get("count", 1),
                        info["duration"],
                        info.get("total", info["duration"]),
                    ),
                )
            )
            stack.enter_context(patch.object(self.mod.common, "is_from_dvr", return_value=is_from_dvr))
            stack.enter_context(patch.object(self.mod.common, "get_common_episode_duration", return_value=1800))
            stack.enter_context(
                patch.object(
                    self.mod.common, "round_episode_duration", side_effect=lambda info: info.get("rounded", 1800)
                )
            )
            stack.enter_context(patch.object(self.mod, "get_expected_adjusted_duration", return_value=expected))
            stack.enter_context(
                patch.object(
                    self.mod.edl_util,
                    "parse_commercials",
                    return_value=(True, breaks, 300),
                )
            )
            stack.enter_context(patch.object(self.mod.edl_util, "align_commercial_breaks", return_value=([], 0, [])))
            stack.enter_context(patch.object(self.mod.progress, "progress", return_value=progress))
            cutter = stack.enter_context(patch.object(self.mod, "cut", return_value=0))
            return self.mod.smart_comcut_cli_run([root], **kwargs), cutter

    def test_comchap_failure_returns_255(self):
        infos = {f"episode{i}.mkv": {"duration": 1800} for i in range(5)}
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.mod.os, "walk", return_value=[("/season", [], list(infos))]))
            stack.enter_context(patch.object(self.mod.os, "access", return_value=False))
            stack.enter_context(
                patch.object(
                    self.mod.common,
                    "find_input_info",
                    side_effect=lambda path, **kw: infos[os.path.basename(path)],
                )
            )
            stack.enter_context(
                patch.object(
                    self.mod.common,
                    "episode_info",
                    side_effect=lambda info: (1, info["duration"], info["duration"]),
                )
            )
            stack.enter_context(patch.object(self.mod.common, "is_from_dvr", return_value=True))
            stack.enter_context(patch.object(self.mod, "comchap", return_value=255))
            result = self.mod.smart_comcut_cli_run(
                ["/season"],
                False,
                False,
                None,
                None,
                False,
                self.mod.crop_frame.CropFrameOperation.NONE,
                None,
                None,
                False,
                False,
                False,
                None,
            )
        self.assertEqual(255, result)

    def test_non_dvr_videos_are_skipped(self):
        infos = {f"episode{i}.mkv": {"duration": 1800} for i in range(5)}
        result, cutter = self._run("/season", infos, is_from_dvr=False)
        self.assertEqual(0, result)
        self.assertEqual(0, cutter.call_count)

    def test_dry_run_logs_without_cutting(self):
        infos = {f"episode{i}.mkv": {"duration": 1800} for i in range(5)}
        result, cutter = self._run("/season", infos, dry_run=True)
        self.assertEqual(0, result)
        cutter.assert_not_called()

    def test_expected_duration_abort_skips_season(self):
        infos = {f"episode{i}.mkv": {"duration": 1800} for i in range(5)}
        result, cutter = self._run("/season", infos, expected=1000)
        self.assertEqual(0, result)
        self.assertEqual(0, cutter.call_count)


if __name__ == "__main__":
    unittest.main()
