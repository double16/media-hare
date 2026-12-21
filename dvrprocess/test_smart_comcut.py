import importlib.util
import os
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from common import edl_util

spec = importlib.util.spec_from_file_location(
    "smart_comcut", os.path.join(os.path.dirname(__file__), "smart-comcut.py")
)
smart_comcut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smart_comcut)


class SmartComcutTest(unittest.TestCase):
    def run_season(self, root, infos, *, cut_result=0, all_videos=True, parse_results=None, commercial_details=False):
        files = list(infos)
        breaks = [edl_util.EdlEvent(100, 400, edl_util.EdlType.COMMERCIAL)]
        progress = Mock()
        with ExitStack() as stack:
            stack.enter_context(patch.object(smart_comcut.os, "walk", return_value=[(root, [], files)]))
            stack.enter_context(patch.object(smart_comcut.os, "access", return_value=True))
            stack.enter_context(
                patch.object(
                    smart_comcut.common, "find_input_info", side_effect=lambda path, **kw: infos[os.path.basename(path)]
                )
            )
            stack.enter_context(
                patch.object(
                    smart_comcut.common,
                    "episode_info",
                    side_effect=lambda info: (
                        info.get("count", 1),
                        info["duration"],
                        info.get("total", info["duration"]),
                    ),
                )
            )
            stack.enter_context(patch.object(smart_comcut.common, "is_from_dvr", return_value=True))
            stack.enter_context(patch.object(smart_comcut.common, "get_common_episode_duration", return_value=1800))
            stack.enter_context(
                patch.object(
                    smart_comcut.common, "round_episode_duration", side_effect=lambda info: info.get("rounded", 1800)
                )
            )
            expected = stack.enter_context(
                patch.object(smart_comcut, "get_expected_adjusted_duration", return_value=1500)
            )
            parse = stack.enter_context(
                patch.object(
                    smart_comcut.edl_util,
                    "parse_commercials",
                    return_value=(True, breaks, 300),
                    side_effect=parse_results,
                )
            )
            stack.enter_context(
                patch.object(smart_comcut.edl_util, "align_commercial_breaks", return_value=([], 0, []))
            )
            stack.enter_context(patch.object(smart_comcut.progress, "progress", return_value=progress))
            cutter = stack.enter_context(
                patch.object(
                    smart_comcut,
                    "cut",
                    side_effect=cut_result if isinstance(cut_result, list) else None,
                    return_value=cut_result,
                )
            )
            result = smart_comcut.smart_comcut_cli_run(
                [root],
                False,
                False,
                None,
                None,
                False,
                smart_comcut.crop_frame.CropFrameOperation.NONE,
                None,
                None,
                commercial_details,
                False,
                all_videos,
                None,
            )
        return result, cutter, expected, parse

    def test_existing_backup_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "episode.mkv")
            backup = os.path.join(root, ".~episode.mkv")
            with open(video, "w") as f:
                f.write("original")
            with open(backup, "w") as f:
                f.write("older backup")

            def create_output(source, dest, **kwargs):
                with open(dest, "w") as f:
                    f.write("converted")
                return 0

            with (
                patch.object(smart_comcut.common, "assert_not_transcoding", return_value=0),
                patch.object(smart_comcut, "comcut", side_effect=create_output),
            ):
                result = smart_comcut.cut(video, keep=True)
            with open(backup) as f:
                self.assertEqual("older backup", f.read())
            with open(video) as f:
                self.assertEqual("original", f.read())
            self.assertTrue(result)

    def test_keep_preserves_original_and_installs_conversion(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "episode.mkv")
            with open(video, "w") as f:
                f.write("original")

            def create_output(source, dest, **kwargs):
                with open(dest, "w") as f:
                    f.write("converted")
                return 0

            with (
                patch.object(smart_comcut.common, "assert_not_transcoding", return_value=0),
                patch.object(smart_comcut, "comcut", side_effect=create_output),
            ):
                self.assertEqual(0, smart_comcut.cut(video, keep=True))
            with open(video) as f:
                self.assertEqual("converted", f.read())
            with open(os.path.join(root, ".~episode.mkv")) as f:
                self.assertEqual("original", f.read())

    def test_original_restored_if_installing_conversion_fails(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "episode.mkv")
            with open(video, "w") as f:
                f.write("original")
            replace = os.replace

            def create_output(source, dest, **kwargs):
                with open(dest, "w") as f:
                    f.write("converted")
                return 0

            def fail_install(source, dest):
                if source.endswith(".transcoded.mkv"):
                    raise OSError("install failed")
                return replace(source, dest)

            with (
                patch.object(smart_comcut.common, "assert_not_transcoding", return_value=0),
                patch.object(smart_comcut, "comcut", side_effect=create_output),
                patch.object(smart_comcut.os, "replace", side_effect=fail_install),
            ):
                result = smart_comcut.cut(video, keep=True)
            with open(video) as f:
                self.assertEqual("original", f.read())
            self.assertIsInstance(result, int)
            self.assertNotEqual(0, result)

    def test_conversion_failure_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "episode.mkv")
            with open(video, "w") as f:
                f.write("original")
            with (
                patch.object(smart_comcut.common, "assert_not_transcoding", return_value=0),
                patch.object(smart_comcut, "comcut", return_value=1),
            ):
                result = smart_comcut.cut(video)
            with open(video) as f:
                self.assertEqual("original", f.read())
            self.assertIsInstance(result, int)
            self.assertNotEqual(0, result)

    def test_single_commercial_sample_is_not_used_for_statistics(self):
        infos = {f"episode{i}.mkv": {"duration": 1800 if i == 0 else 1500} for i in range(5)}
        breaks = [edl_util.EdlEvent(100, 400, edl_util.EdlType.COMMERCIAL)]
        for commercial_details in (False, True):
            with (
                self.subTest(commercial_details=commercial_details),
                patch.object(smart_comcut, "CommercialRange") as commercial_range,
            ):
                result, cutter, _, _ = self.run_season(
                    "/season",
                    infos,
                    commercial_details=commercial_details,
                    parse_results=[(True, breaks, 300)] + [(False, [], 0)] * 4,
                )
                self.assertEqual(0, result)
                commercial_range.assert_not_called()
                self.assertEqual(0 if commercial_details else 1, cutter.call_count)

    def test_expected_duration_uses_retained_episode(self):
        infos = {"special.mkv": {"duration": 3600, "rounded": 3600}}
        infos.update({f"episode{i}.mkv": {"duration": 1800} for i in range(5)})
        result, cutter, expected, _ = self.run_season("/season", infos, all_videos=False)
        self.assertEqual(0, result)
        self.assertEqual(5, cutter.call_count)
        self.assertIn(expected.call_args.args[0], list(infos.values())[1:])

    def test_failed_cut_is_reported_and_other_episodes_continue(self):
        infos = {f"episode{i}.mkv": {"duration": 1800} for i in range(5)}
        result, cutter, _, _ = self.run_season("/season", infos, cut_result=[1, 0, 0, 0, 0])
        self.assertEqual(5, cutter.call_count)
        self.assertIsInstance(result, int)
        self.assertNotEqual(0, result)

    def test_cli_propagates_runner_failure(self):
        with (
            patch.object(smart_comcut.common, "get_arguments_from_config", return_value=[]),
            patch.object(smart_comcut.common, "cli_wrapper", return_value=1),
        ):
            self.assertEqual(1, smart_comcut.smart_comcut_cli(["--no-curses", "/season"]))

    def test_edl_parser_receives_total_duration_for_multi_episode_recording(self):
        infos = {f"episode{i}.mkv": {"duration": 1800, "count": 2, "total": 3600} for i in range(5)}
        _, _, _, parse = self.run_season("/season", infos)
        self.assertEqual(5, parse.call_count)
        for call in parse.call_args_list:
            self.assertEqual(3600, call.args[1])


if __name__ == "__main__":
    unittest.main()
