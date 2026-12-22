import json
import os
import subprocess
import unittest
from unittest.mock import Mock, patch

from common import hwaccel, tools
from common.hwaccel import HWAccelMethod, HWAccelRequest


class HwaccelTestCase(unittest.TestCase):
    def setUp(self):
        self._saved_ffmpeg = tools.ffmpeg
        tools.ffmpeg = tools.FFmpegProcInvoker()
        self._saved = (
            hwaccel.hwaccel_method,
            hwaccel.hwaccel_requested,
            list(hwaccel.vaapi_encoders),
            list(hwaccel.nvenc_encoders),
            list(hwaccel.video_toolbox_encoders),
            hwaccel._nvenc_gpustat_cache,
            hwaccel._nvenc_gpustat_cache_expire,
        )
        hwaccel.hwaccel_method = None
        hwaccel.vaapi_encoders.clear()
        hwaccel.nvenc_encoders.clear()
        hwaccel.video_toolbox_encoders.clear()

    def tearDown(self):
        (
            hwaccel.hwaccel_method,
            hwaccel.hwaccel_requested,
            vaapi,
            nvenc,
            toolbox,
            cache,
            expire,
        ) = self._saved
        hwaccel.vaapi_encoders[:] = vaapi
        hwaccel.nvenc_encoders[:] = nvenc
        hwaccel.video_toolbox_encoders[:] = toolbox
        hwaccel._nvenc_gpustat_cache = cache
        hwaccel._nvenc_gpustat_cache_expire = expire
        tools.ffmpeg = self._saved_ffmpeg


class ConfigureTest(HwaccelTestCase):
    def test_configure_values(self):
        self.assertEqual(HWAccelRequest.AUTO, hwaccel.hwaccel_configure(None))
        for value in ("none", "FALSE", "off"):
            self.assertEqual(HWAccelRequest.NONE, hwaccel.hwaccel_configure(value))
        for name in ("AUTO", "FULL", "VAAPI", "NVENC", "VIDEO_TOOLBOX"):
            self.assertEqual(HWAccelRequest[name], hwaccel.hwaccel_configure(name.lower()))
        self.assertEqual(HWAccelRequest.AUTO, hwaccel.hwaccel_configure("garbage"))

    def test_find_method_from_encoders(self):
        output = " V..... h264_vaapi H.264 vaapi\n V..... hevc_nvenc HEVC nvenc\n V..... h264_videotoolbox H.264 vt\n"
        with patch.object(tools.ffmpeg, "check_output", return_value=output):
            self.assertEqual(HWAccelMethod.VIDEO_TOOLBOX, hwaccel._find_hwaccel_method())
        self.assertIn("h264_vaapi", hwaccel.vaapi_encoders)
        self.assertIn("hevc_nvenc", hwaccel.nvenc_encoders)
        self.assertIn("h264_videotoolbox", hwaccel.video_toolbox_encoders)

    def test_find_method_caches(self):
        with patch.object(hwaccel, "_find_hwaccel_method", return_value=HWAccelMethod.NVENC) as finder:
            self.assertEqual(HWAccelMethod.NVENC, hwaccel.find_hwaccel_method())
            self.assertEqual(HWAccelMethod.NVENC, hwaccel.find_hwaccel_method())
        self.assertEqual(1, finder.call_count)

    def test_vaapi_method_filters_profiles(self):
        hwaccel.vaapi_encoders[:] = ["h264_vaapi", "hevc_vaapi"]
        with (
            patch.object(tools.vainfo, "present", return_value=True),
            patch.object(tools.vainfo, "check_output", return_value="VAProfileH264Main\nVAProfileH264High\n"),
        ):
            self.assertEqual(HWAccelMethod.VAAPI, hwaccel._find_vaapi_method())
        self.assertEqual(["h264_vaapi"], hwaccel.vaapi_encoders)
        with patch.object(tools.vainfo, "present", return_value=False):
            self.assertEqual(HWAccelMethod.NONE, hwaccel._find_vaapi_method())
        with (
            patch.object(tools.vainfo, "present", return_value=True),
            patch.object(tools.vainfo, "check_output", side_effect=subprocess.CalledProcessError(1, "vainfo")),
        ):
            self.assertEqual(HWAccelMethod.NONE, hwaccel._find_vaapi_method())

    def test_nvenc_method_via_proc_and_smi(self):
        with (
            patch.object(os.path, "exists", return_value=True),
            patch.object(os, "walk", return_value=[("/proc/driver/nvidia/gpus", [], [])]),
        ):
            self.assertEqual(HWAccelMethod.NVENC, hwaccel._find_nvenc_method())
        with (
            patch.object(os.path, "exists", return_value=False),
            patch.object(tools.nvidia_smi, "present", return_value=False),
        ):
            self.assertEqual(HWAccelMethod.NONE, hwaccel._find_nvenc_method())
        with (
            patch.object(os.path, "exists", return_value=False),
            patch.object(tools.nvidia_smi, "present", return_value=True),
            patch.object(hwaccel, "_is_nvidia_tool_running"),
            patch.object(tools.nvidia_smi, "check_output", return_value="GPU 0: NVIDIA RTX"),
        ):
            self.assertEqual(HWAccelMethod.NVENC, hwaccel._find_nvenc_method())
        with (
            patch.object(os.path, "exists", return_value=False),
            patch.object(tools.nvidia_smi, "present", return_value=True),
            patch.object(hwaccel, "_is_nvidia_tool_running"),
            patch.object(tools.nvidia_smi, "check_output", side_effect=subprocess.CalledProcessError(1, "nvidia-smi")),
        ):
            self.assertEqual(HWAccelMethod.NONE, hwaccel._find_nvenc_method())

    def test_is_nvidia_tool_running(self):
        proc = Mock()
        proc.cmdline.return_value = ["nvidia-smi", "--list-gpus"]
        with patch.object(hwaccel.psutil, "process_iter", return_value=[proc]):
            self.assertTrue(hwaccel._is_nvidia_tool_running())
        proc.cmdline.return_value = ["other"]
        with patch.object(hwaccel.psutil, "process_iter", return_value=[proc]):
            self.assertFalse(hwaccel._is_nvidia_tool_running())
        proc.cmdline.side_effect = hwaccel.psutil.AccessDenied()
        with patch.object(hwaccel.psutil, "process_iter", return_value=[proc]):
            self.assertFalse(hwaccel._is_nvidia_tool_running())

    def test_has_hw_codec_and_require(self):
        hwaccel.nvenc_encoders[:] = ["hevc_nvenc", "h264_nvenc"]
        hwaccel.hwaccel_method = HWAccelMethod.NVENC
        self.assertTrue(hwaccel.has_hw_codec("h265"))
        self.assertTrue(hwaccel.has_hw_codec("h264"))
        self.assertFalse(hwaccel.has_hw_codec("vp9"))
        hwaccel.hwaccel_method = HWAccelMethod.NONE
        self.assertFalse(hwaccel.has_hw_codec("h264"))
        self.assertTrue(hwaccel.require_hw_codec("hevc"))
        self.assertFalse(hwaccel.require_hw_codec("h264"))

    def test_ffmpeg_sw_codec(self):
        self.assertEqual("libx264", hwaccel.ffmpeg_sw_codec("h264"))
        self.assertEqual("libx265", hwaccel.ffmpeg_sw_codec("h265"))
        self.assertEqual("libopus", hwaccel.ffmpeg_sw_codec("opus"))
        self.assertEqual("aac", hwaccel.ffmpeg_sw_codec("aac"))
        self.assertEqual([], hwaccel.hwaccel_threads())
        self.assertEqual([], hwaccel.hwaccel_decoding("h264"))


class PrologueTest(HwaccelTestCase):
    def test_none_requested(self):
        hwaccel.hwaccel_configure("none")
        self.assertEqual([], hwaccel.hwaccel_prologue("mpeg2video", "h264"))

    def test_auto_and_switch_to_full_for_hw_codec(self):
        hwaccel.hwaccel_configure("auto")
        self.assertEqual(["-hwaccel", "auto"], hwaccel.hwaccel_prologue("mpeg2video", "h264"))
        hwaccel.hwaccel_method = HWAccelMethod.NVENC
        self.assertIn("-hwaccel:v", hwaccel.hwaccel_prologue("mpeg2video", "h265"))
        self.assertEqual(HWAccelRequest.FULL, hwaccel.hwaccel_requested)

    def test_full_with_nvenc_and_vaapi(self):
        hwaccel.hwaccel_method = HWAccelMethod.NVENC
        hwaccel.hwaccel_configure("full")
        self.assertIn("-hwaccel:v", hwaccel.hwaccel_prologue("mpeg2video", "h264"))
        hwaccel.hwaccel_method = HWAccelMethod.VAAPI
        result = hwaccel.hwaccel_prologue("mpeg2video", "h264")
        self.assertIn("vaapi", result)
        hwaccel.hwaccel_method = HWAccelMethod.NONE
        self.assertEqual([], hwaccel.hwaccel_prologue("mpeg2video", "h264"))

    def test_required_hwupload(self):
        hwaccel.hwaccel_configure("none")
        self.assertFalse(hwaccel.hwaccel_required_hwupload_filter())
        hwaccel.hwaccel_configure("full")
        hwaccel.hwaccel_method = HWAccelMethod.NVENC
        self.assertTrue(hwaccel.hwaccel_required_hwupload_filter())
        hwaccel.hwaccel_method = HWAccelMethod.VIDEO_TOOLBOX
        self.assertFalse(hwaccel.hwaccel_required_hwupload_filter())


class EncodingTest(HwaccelTestCase):
    def encode(self, **overrides):
        kwargs = dict(
            output_stream="1",
            codec="h264",
            output_type="mkv",
            tune=None,
            preset="slow",
            crf=23,
            qp=28,
            target_bitrate=1200,
            bit_depth=None,
        )
        kwargs.update(overrides)
        return hwaccel.hwaccel_encoding(**kwargs)

    def test_copy_preset(self):
        self.assertEqual((["-c:1", "copy"], HWAccelMethod.NONE), self.encode(preset="copy"))

    def test_sw_encoding(self):
        hwaccel.hwaccel_configure("none")
        options, method = self.encode(tune="animation")
        self.assertEqual(HWAccelMethod.NONE, method)
        self.assertIn("libx264", options)
        self.assertIn("animation", options)
        options, _ = self.encode(codec="h265", bit_depth=10)
        self.assertIn("main10", options)
        self.assertIn("hvc1", options)

    def test_nvenc_encoding(self):
        hwaccel.hwaccel_configure("full")
        hwaccel.hwaccel_method = HWAccelMethod.NVENC
        hwaccel.nvenc_encoders[:] = ["h264_nvenc", "hevc_nvenc"]
        options, method = self.encode(preset="veryslow")
        self.assertEqual(HWAccelMethod.NVENC, method)
        self.assertIn("h264_nvenc", options)
        self.assertIn("p7", options)
        self.assertIn("high", options)
        options, _ = self.encode(codec="h265", preset="fast", bit_depth=10)
        self.assertIn("hevc_nvenc", options)
        self.assertIn("p3", options)
        self.assertIn("main10", options)

    def test_vaapi_encoding(self):
        hwaccel.hwaccel_configure("full")
        hwaccel.hwaccel_method = HWAccelMethod.VAAPI
        hwaccel.vaapi_encoders[:] = ["h264_vaapi"]
        options, method = self.encode()
        self.assertEqual(HWAccelMethod.VAAPI, method)
        self.assertIn("h264_vaapi", options)
        self.assertIn("1200k", options)

    def test_video_toolbox_encoding(self):
        hwaccel.hwaccel_configure("full")
        hwaccel.hwaccel_method = HWAccelMethod.VIDEO_TOOLBOX
        hwaccel.video_toolbox_encoders[:] = ["h264_videotoolbox", "hevc_videotoolbox"]
        options, method = self.encode()
        self.assertEqual(HWAccelMethod.VIDEO_TOOLBOX, method)
        self.assertIn("h264_videotoolbox", options)
        options, _ = self.encode(codec="h265", bit_depth=8)
        self.assertIn("hevc_videotoolbox", options)
        self.assertIn("hvc1", options)

    def test_direct_encoder_helpers(self):
        nvenc = hwaccel._nvenc_encoding("0", "vp9", "mkv", None, "ultrafast", 23, 28, 1200, None)
        self.assertIn("vp9_nvenc", nvenc)
        vaapi = hwaccel._vaapi_encoding("0", "vp9", "mkv", None, "slow", 23, 28, 1200, None)
        self.assertIn("vp9_vaapi", vaapi)
        vt = hwaccel._video_toolbox_encoding("0", "vp9", "ts", None, "slow", 23, 28, 1200, None)
        self.assertIn("vp9_videotoolbox", vt)
        self.assertNotIn("a53cc", ",".join(vt))


class GpustatTest(HwaccelTestCase):
    def test_gpustat_not_present(self):
        with patch.object(tools.nvidia_gpustat, "present", return_value=False):
            self.assertEqual((None, None), hwaccel.hwaccel_gpustat())

    def test_gpustat_disabled_by_env(self):
        with (
            patch.object(tools.nvidia_gpustat, "present", return_value=True),
            patch.dict(os.environ, {"GPUSTAT_ENABLE": "false"}),
        ):
            self.assertEqual((None, None), hwaccel.hwaccel_gpustat())

    def test_gpustat_parses_json(self):
        hwaccel._nvenc_gpustat_cache = None, None
        hwaccel._nvenc_gpustat_cache_expire = 0.0
        payload = {"gpus": [{"utilization.gpu": 50.0, "memory.used": 512, "memory.total": 1024}]}
        with (
            patch.object(tools.nvidia_gpustat, "present", return_value=True),
            patch.dict(os.environ, {"GPUSTAT_ENABLE": "true"}),
            patch.object(hwaccel, "_is_nvidia_tool_running", return_value=False),
            patch.object(tools.nvidia_gpustat, "check_output", return_value=json.dumps(payload)),
        ):
            compute, memory = hwaccel.hwaccel_gpustat()
        self.assertEqual(50.0, float(compute))
        self.assertEqual(50.0, float(memory))

    def test_gpustat_empty_and_bad_payload(self):
        hwaccel._nvenc_gpustat_cache = None, None
        hwaccel._nvenc_gpustat_cache_expire = 0.0
        with (
            patch.object(tools.nvidia_gpustat, "present", return_value=True),
            patch.dict(os.environ, {"GPUSTAT_ENABLE": "true"}),
            patch.object(hwaccel, "_is_nvidia_tool_running", return_value=False),
            patch.object(tools.nvidia_gpustat, "check_output", return_value=json.dumps({"gpus": []})),
        ):
            self.assertEqual((None, None), hwaccel.hwaccel_gpustat())
        hwaccel._nvenc_gpustat_cache_expire = 0.0
        with (
            patch.object(tools.nvidia_gpustat, "present", return_value=True),
            patch.dict(os.environ, {"GPUSTAT_ENABLE": "true"}),
            patch.object(hwaccel, "_is_nvidia_tool_running", return_value=False),
            patch.object(hwaccel, "logger"),
            patch.object(tools.nvidia_gpustat, "check_output", return_value="not json"),
        ):
            self.assertEqual((None, None), hwaccel.hwaccel_gpustat())


class HwaccelBranchTest(HwaccelTestCase):
    def test_find_method_falls_through_nvenc_then_vaapi(self):
        with patch.object(tools.ffmpeg, "check_output", return_value=""):
            with patch.object(hwaccel, "_find_nvenc_method", return_value=HWAccelMethod.NVENC):
                self.assertEqual(HWAccelMethod.NVENC, hwaccel._find_hwaccel_method())
            with (
                patch.object(hwaccel, "_find_nvenc_method", return_value=HWAccelMethod.NONE),
                patch.object(hwaccel, "_find_vaapi_method", return_value=HWAccelMethod.VAAPI),
            ):
                self.assertEqual(HWAccelMethod.VAAPI, hwaccel._find_hwaccel_method())

    def test_nvenc_empty_proc_walk_and_smi_no_gpu(self):
        with patch.object(os.path, "exists", return_value=True), patch.object(os, "walk", return_value=iter([])):
            self.assertEqual(HWAccelMethod.NONE, hwaccel._find_nvenc_method())
        with (
            patch.object(os.path, "exists", return_value=False),
            patch.object(tools.nvidia_smi, "present", return_value=True),
            patch.object(hwaccel, "_is_nvidia_tool_running"),
            patch.object(tools.nvidia_smi, "check_output", return_value="no gpus"),
        ):
            self.assertEqual(HWAccelMethod.NONE, hwaccel._find_nvenc_method())

    def test_is_nvidia_tool_running_with_wait(self):
        with (
            patch.object(hwaccel.time, "time", side_effect=[0.0, 0.05]),
            patch.object(hwaccel.psutil, "process_iter", return_value=[]),
        ):
            self.assertFalse(hwaccel._is_nvidia_tool_running(wait_timeout=0.1))
        with patch.object(hwaccel.time, "time", side_effect=[0.0, 0.5]):
            self.assertTrue(hwaccel._is_nvidia_tool_running(wait_timeout=0.1))

    def test_nvenc_presets_and_main_profile(self):
        for preset, expected in (
            ("slower", "p6"),
            ("slow", "p5"),
            ("medium", "p4"),
            ("fast", "p3"),
            ("faster", "p2"),
            ("veryfast", "p1"),
            ("fastest", "p1"),
            ("unknown", None),
        ):
            opts = hwaccel._nvenc_encoding("0", "h264", "ts", None, preset, 23, 28, 1200, None)
            self.assertNotIn("-a53cc:0", opts)  # ts suppresses a53cc
            if expected:
                self.assertIn(expected, opts)
        opts = hwaccel._nvenc_encoding("0", "h265", "mkv", None, "slow", 23, 28, 1200, 8)
        self.assertIn("main", opts)

    def test_vaapi_and_videotoolbox_h265_variants(self):
        self.assertIn("hevc_vaapi", hwaccel._vaapi_encoding("0", "h265", "mkv", None, "slow", 23, 28, 1200, 8))
        self.assertIn(
            "hevc_videotoolbox", hwaccel._video_toolbox_encoding("0", "h265", "mkv", None, "slow", 23, 28, 1200, 10)
        )

    def test_gpustat_cache_paths(self):
        hwaccel._nvenc_gpustat_cache = (42.0, 43.0)
        hwaccel._nvenc_gpustat_cache_expire = 10**10
        with (
            patch.object(tools.nvidia_gpustat, "present", return_value=True),
            patch.dict(os.environ, {"GPUSTAT_ENABLE": "True"}),
        ):
            self.assertEqual((42.0, 43.0), hwaccel.hwaccel_gpustat())
        hwaccel._nvenc_gpustat_cache_expire = 0.0
        with (
            patch.object(tools.nvidia_gpustat, "present", return_value=True),
            patch.dict(os.environ, {"GPUSTAT_ENABLE": "true"}),
            patch.object(hwaccel, "_is_nvidia_tool_running", return_value=True),
        ):
            self.assertEqual((42.0, 43.0), hwaccel.hwaccel_gpustat())
        with (
            patch.object(tools.nvidia_gpustat, "present", return_value=False),
            patch.dict(os.environ, {"GPUSTAT_ENABLE": "true"}),
        ):
            self.assertEqual((None, None), hwaccel.hwaccel_gpustat())


if __name__ == "__main__":
    unittest.main()
