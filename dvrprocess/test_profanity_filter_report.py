import importlib.util
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ass_parser import errors
from common import constants


def _load():
    spec = importlib.util.spec_from_file_location(
        "profanity_filter_report", os.path.join(os.path.dirname(__file__), "profanity-filter-report.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SRT_ORIGINAL = """1
00:00:01,000 --> 00:00:02,000
Hello there

2
00:00:03,000 --> 00:00:04,000
Bad word here
"""
SRT_FILTERED = """1
00:00:01,000 --> 00:00:02,000
Hello there

2
00:00:03,000 --> 00:00:04,000
*** word here
"""


def _streams(codec="subrip"):
    return (
        {constants.K_STREAM_INDEX: 0, "codec_name": codec},
        {constants.K_STREAM_INDEX: 1, "codec_name": codec},
        None,
        None,
    )


def _input_info(tags=None):
    return {"format": {"filename": "/media/Show.mkv", "tags": tags or {}}}


class ProfanityFilterReportTest(unittest.TestCase):
    def setUp(self):
        self.report = _load()

    def _extract_with_ffmpeg(self, codec, original_content, filtered_content, input_info=None, streams=None):
        def fake_run(command, **kwargs):
            # command ends with ..., file_original, "-map", "0:1", file_filtered
            with open(command[-4], "w") as f:
                f.write(original_content)
            with open(command[-1], "w") as f:
                f.write(filtered_content)

        with (
            patch.object(self.report.common, "find_input_info", return_value=input_info or _input_info()),
            patch.object(
                self.report.common, "find_original_and_filtered_streams", return_value=streams or _streams(codec)
            ),
            patch.object(self.report.tools.ffmpeg, "run", side_effect=fake_run),
        ):
            return self.report.extract_pf_data("/media/Show.mkv")

    def test_extract_srt_detects_changes(self):
        data = self._extract_with_ffmpeg("subrip", SRT_ORIGINAL, SRT_FILTERED)
        self.assertEqual("/media/Show.mkv", data["filename"])
        self.assertEqual(1, len(data["changes"]))
        self.assertEqual("Bad word here", data["changes"][0]["original"])
        self.assertEqual("*** word here", data["changes"][0]["filtered"])
        self.assertEqual("00:00:03.000", data["changes"][0]["when"])

    def test_extract_no_filtered_stream_returns_none(self):
        with (
            patch.object(self.report.common, "find_input_info", return_value=_input_info()),
            patch.object(
                self.report.common, "find_original_and_filtered_streams", return_value=(None, None, None, None)
            ),
        ):
            self.assertIsNone(self.report.extract_pf_data("/media/Show.mkv"))

    def test_extract_ass_branch(self):
        fake_events = [SimpleNamespace(start=1500, text="*** masked")]
        with (
            patch.object(self.report.common, "find_input_info", return_value=_input_info()),
            patch.object(self.report.common, "find_original_and_filtered_streams", return_value=_streams("ass")),
            patch.object(self.report.tools.ffmpeg, "run", side_effect=lambda command, **kw: None),
            patch.object(self.report.subtitle, "clean_ssa", side_effect=lambda path: str(path)),
            patch.object(self.report, "read_ass", return_value=SimpleNamespace(events=fake_events)),
        ):
            data = self.report.extract_pf_data("/media/Show.mkv")
        self.assertIsNotNone(data)
        self.assertEqual(1, len(data["changes"]))

    def test_extract_corrupt_ass_returns_none(self):
        def raise_corrupt(path):
            raise errors.CorruptAssError("bad ass")

        with (
            patch.object(self.report.common, "find_input_info", return_value=_input_info()),
            patch.object(self.report.common, "find_original_and_filtered_streams", return_value=_streams("ass")),
            patch.object(self.report.tools.ffmpeg, "run", return_value=None),
            patch.object(self.report, "read_ass", side_effect=raise_corrupt),
        ):
            self.assertIsNone(self.report.extract_pf_data("/media/Show.mkv"))

    def test_extract_unknown_codec_is_fatal(self):
        with (
            patch.object(self.report.common, "find_input_info", return_value=_input_info()),
            patch.object(self.report.common, "find_original_and_filtered_streams", return_value=_streams("weird")),
            patch.object(self.report.tools.ffmpeg, "run", return_value=None),
            patch.object(self.report.common, "fatal", side_effect=SystemExit(255)) as fatal,
        ):
            with self.assertRaises(SystemExit):
                self.report.extract_pf_data("/media/Show.mkv")
        fatal.assert_called_once()

    def test_cli_collects_and_prints_json(self):
        with (
            patch.object(
                self.report.common,
                "generate_video_files",
                return_value=[("/media/A.mkv", None), ("/media/B.mkv", None)],
            ),
            patch.object(self.report, "extract_pf_data", side_effect=[{"filename": "/media/A.mkv"}, None]) as extract,
            patch("sys.stdout") as stdout,
        ):
            self.report.profanity_filter_report_cli(["/media"])
        self.assertEqual(2, extract.call_count)
        output = "".join(call.args[0] for call in stdout.write.call_args_list)
        self.assertEqual([{"filename": "/media/A.mkv"}], json.loads(output))


if __name__ == "__main__":
    unittest.main()
