import unittest
from unittest.mock import Mock, patch

from common import crop_frame
from common.crop_frame import CropFrameOperation


def _info(width=1920, height=1080, duration="100", filename="/media/Show.mkv"):
    return {
        "streams": [{"width": width, "height": height, "codec_type": "video"}],
        "format": {"duration": duration, "filename": filename},
    }


class CropFrameTest(unittest.TestCase):
    def test_none_returns_none(self):
        self.assertIsNone(crop_frame.find_crop_frame_filter(CropFrameOperation.NONE, _info(), "25"))

    def test_fixed_with_many_colons_passes_through(self):
        result = crop_frame.find_crop_frame_filter(
            CropFrameOperation.FIXED, _info(), "25", crop_frame_fixed="1280:720:10:20:extra"
        )
        self.assertEqual("1280:720:10:20:extra", result)

    def test_fixed_without_value_falls_through_to_detection(self):
        process = Mock()
        process.stderr = []
        with (
            patch.object(crop_frame, "get_video_width", return_value=1920),
            patch.object(crop_frame, "get_video_height", return_value=1080),
            patch.object(crop_frame.tools.ffmpeg, "Popen", return_value=process) as popen_mock,
        ):
            result = crop_frame.find_crop_frame_filter(CropFrameOperation.FIXED, _info(), "25", crop_frame_fixed=None)
        self.assertIsNone(result)
        popen_mock.assert_called_once()

    def test_fixed_two_parts_centered(self):
        result = crop_frame.find_crop_frame_filter(CropFrameOperation.FIXED, _info(), "25", crop_frame_fixed="1280:720")
        self.assertEqual("crop=1280:720:320:180", result)

    def test_fixed_three_parts_passes_through(self):
        result = crop_frame.find_crop_frame_filter(
            CropFrameOperation.FIXED, _info(), "25", crop_frame_fixed="1280:720:9999"
        )
        self.assertEqual("1280:720:9999", result)

    def test_fixed_four_parts_passes_through(self):
        result = crop_frame.find_crop_frame_filter(
            CropFrameOperation.FIXED, _info(), "25", crop_frame_fixed="1280:720:10:20"
        )
        self.assertEqual("1280:720:10:20", result)

    def test_fixed_equal_to_source_returns_none(self):
        self.assertIsNone(
            crop_frame.find_crop_frame_filter(CropFrameOperation.FIXED, _info(), "25", crop_frame_fixed="1920:1080")
        )

    def test_fixed_clamps_to_source_size(self):
        result = crop_frame.find_crop_frame_filter(
            CropFrameOperation.FIXED, _info(640, 480), "25", crop_frame_fixed="1280:720"
        )
        self.assertIsNone(result)

    def test_get_crop_filter_parts(self):
        self.assertIsNone(crop_frame.get_crop_filter_parts(None))
        self.assertEqual([1280, 720, 10, 20], crop_frame.get_crop_filter_parts("crop=1280:720:10:20"))

    def _detect(self, lines, operation=CropFrameOperation.DETECT, width=1920, height=1080, duration="100"):
        process = Mock()
        process.stderr = lines
        with (
            patch.object(crop_frame, "get_video_width", return_value=width),
            patch.object(crop_frame, "get_video_height", return_value=height),
            patch.object(crop_frame.tools.ffmpeg, "Popen", return_value=process),
        ):
            return crop_frame.find_crop_frame_filter(operation, _info(width, height, duration), "25")

    def test_detect_histogram_picks_dominant_crop(self):
        lines = [
            "noise t:0.0 crop=1760:1040:80:20",
            "x t:1.0 crop=1760:1040:80:20",
            "x t:20.0 crop=1760:1040:80:20",
            "x t:21.0 crop=1920:1080:0:0",
            "x t:22.0 crop=1920:1080:0:0",
        ]
        self.assertEqual("crop=1760:1040:80:20", self._detect(lines))

    def test_detect_filters_small_crops_and_short_duration(self):
        lines = [
            "x t:1.0 crop=1900:1080:10:0",
            "x t:20.0 crop=1900:1080:10:0",
            "x t:30.0 crop=1760:1040:80:20",
        ]
        self.assertIsNone(self._detect(lines))

    def test_detect_ntsc_snaps_to_resolution(self):
        lines = [
            "x t:1.0 crop=640:480:40:0",
            "x t:20.0 crop=640:480:40:0",
        ]
        result = self._detect(lines, operation=CropFrameOperation.NTSC, width=720, height=480, duration="100")
        self.assertEqual("crop=640:480:40:0", result)

    def test_detect_pal_no_crop_returns_none(self):
        self.assertIsNone(self._detect([], operation=CropFrameOperation.PAL, width=720, height=576))


if __name__ == "__main__":
    unittest.main()
