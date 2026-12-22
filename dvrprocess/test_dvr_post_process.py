import importlib.util
import os
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from common import constants, crop_frame, hwaccel


def _load():
    spec = importlib.util.spec_from_file_location(
        "dvr_post_process", os.path.join(os.path.dirname(__file__), "dvr_post_process.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _info(path, video_extra=None, audio_extra=None):
    video = {
        "index": 0,
        "codec_type": "video",
        "codec_name": "h264",
        "height": 1080,
        "width": 1920,
        "avg_frame_rate": "25/1",
        "profile": "Main",
        "tags": {},
    }
    if video_extra:
        video.update(video_extra)
    audio = {
        "index": 1,
        "codec_type": "audio",
        "codec_name": "aac",
        "channels": 2,
        "channel_layout": "stereo",
        constants.K_BIT_RATE: "128000",
    }
    if audio_extra:
        audio.update(audio_extra)
    return {
        constants.K_STREAMS: [video, audio],
        constants.K_FORMAT: {"filename": path, "duration": "3600", constants.K_BIT_RATE: "8000000"},
    }


class DvrPostProcessTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()
        self._saved_ffmpeg = self.mod.tools.ffmpeg
        self.mod.tools.ffmpeg = self.mod.tools.FFmpegProcInvoker()
        self.addCleanup(setattr, self.mod.tools, "ffmpeg", self._saved_ffmpeg)

    def _base_kwargs(self, **overrides):
        kwargs = dict(
            desired_video_codecs=["h264"],
            desired_audio_codecs=["aac"],
            desired_frame_rate=None,
            preset="medium",
            prevent_larger_file=False,
            hwaccel_requested="none",
            profanity_filter=False,
            verbose=False,
        )
        kwargs.update(overrides)
        return kwargs

    def _mock_common(self, input_info):
        from contextlib import ExitStack

        stack = ExitStack()
        stack.enter_context(patch.object(self.mod.common, "find_input_info", return_value=input_info))
        stack.enter_context(
            patch.object(self.mod.common, "find_audio_streams", return_value=[input_info["streams"][1]])
        )
        stack.enter_context(patch.object(self.mod.common, "find_video_stream", return_value=input_info["streams"][0]))
        stack.enter_context(patch.object(self.mod.common, "get_video_height", return_value=1080))
        stack.enter_context(patch.object(self.mod.common, "get_video_width", return_value=1920))
        stack.enter_context(patch.object(self.mod.common, "get_video_depth", return_value=8))
        stack.enter_context(patch.object(self.mod.common, "get_frame_rate", return_value="25/1"))
        stack.enter_context(
            patch.object(self.mod.common, "resolve_video_codec", side_effect=lambda desired, *a, **k: "h264")
        )
        stack.enter_context(patch.object(self.mod.common, "resolve_audio_codec", return_value="aac"))
        stack.enter_context(patch.object(self.mod.common, "should_adjust_frame_rate", return_value=False))
        stack.enter_context(patch.object(self.mod.common, "recommended_video_quality", return_value=(23, 1200, 28)))
        stack.enter_context(patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None))
        stack.enter_context(
            patch.object(self.mod.hwaccel, "hwaccel_encoding", return_value=([], hwaccel.HWAccelMethod.NONE))
        )
        stack.enter_context(patch.object(self.mod.hwaccel, "hwaccel_required_hwupload_filter", return_value=False))
        return stack

    def test_missing_input_returns_255(self):
        self.assertEqual(255, self.mod.do_dvr_post_process("/nope/missing.mkv", **self._base_kwargs()))

    def test_already_desired_format_returns_zero(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info(path)),
                patch.object(
                    self.mod.common,
                    "find_audio_streams",
                    return_value=[{"index": 1, "codec_name": "aac", "channels": 2}],
                ),
                patch.object(self.mod.common, "find_video_stream", return_value=_info(path)["streams"][0]),
                patch.object(self.mod.common, "resolve_video_codec", return_value="h264"),
                patch.object(self.mod.common, "resolve_audio_codec", return_value="aac"),
                patch.object(self.mod.common, "get_video_height", return_value=1080),
                patch.object(self.mod.common, "get_video_width", return_value=1920),
                patch.object(self.mod.common, "get_frame_rate", return_value="25/1"),
                patch.object(self.mod.common, "should_adjust_frame_rate", return_value=False),
                patch.object(self.mod.common, "recommended_video_quality", return_value=(23, 1200, 28)),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
            ):
                self.assertEqual(0, self.mod.do_dvr_post_process(path, **self._base_kwargs(dry_run=True)))

    def test_no_audio_stream_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info(path)),
                patch.object(self.mod.common, "find_audio_streams", return_value=[]),
            ):
                self.assertEqual(255, self.mod.do_dvr_post_process(path, **self._base_kwargs()))

    def test_dry_run_transcode_builds_command(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.tools.ffmpeg, "run") as run,
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], dry_run=True)
                    ),
                )
            run.assert_not_called()

    def test_closed_captions_dry_run(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path, video_extra={"closed_captions": 1})
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.common, "has_stream_with_language", return_value=False),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], dry_run=True)
                    ),
                )

    def test_real_transcode_moves_output(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path)

            def fake_run(arguments, **kwargs):
                with open(arguments[-1], "wb") as f:
                    f.write(b"transcoded!")

            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.tools.ffmpeg, "run", side_effect=fake_run),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
                patch.object(self.mod, "do_profanity_filter"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(path, **self._base_kwargs(desired_video_codecs=["h265"])),
                )
            self.assertTrue(os.path.exists(path))
            with open(path, "rb") as f:
                self.assertEqual(b"transcoded!", f.read())

    def test_parse_args_defaults_and_options(self):
        with (
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
        ):
            parsed = self.mod.parse_args(
                ["-v", "h264,h265", "-a", "opus", "-h", "720", "-p", "fast", "--dry-run", "/media/Show.mkv"]
            )
        self.assertIsNotNone(parsed)
        args, options = parsed
        self.assertEqual(["/media/Show.mkv"], args)
        self.assertEqual(["h264", "h265"], options["desired_video_codecs"])
        self.assertEqual(["opus"], options["desired_audio_codecs"])
        self.assertEqual(720, options["desired_height"])
        self.assertEqual("fast", options["preset"])
        self.assertTrue(options["dry_run"])
        self.assertTrue(options["no_curses"])

    def test_config_defaults_when_options_omitted(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            with (
                patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
                patch.object(self.mod.config, "get_global_config_frame_rate", return_value=None),
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(path, dry_run=True, hwaccel_requested="none", profanity_filter=False),
                )

    def test_forgiving_disables_crop_and_adds_flags(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.ts")
            open(path, "w").close()
            info = _info(path)
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter") as crop,
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path,
                        **self._base_kwargs(
                            desired_video_codecs=["h265"], dry_run=True, forgiving=True, output_type="ts"
                        ),
                    ),
                )
            crop.assert_not_called()

    def test_aac_audio_bitrate_and_stereo_encoding(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path, audio_extra={"codec_name": "ac3", "channels": 6, constants.K_BIT_RATE: "64000"})
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.common, "resolve_audio_codec", return_value="aac"),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], dry_run=True, stereo=True)
                    ),
                )

    def test_copy_video_path(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            with (
                self._mock_common(info),
                patch.object(self.mod.common, "resolve_video_codec", return_value="h264"),
                patch.object(self.mod.common, "should_adjust_frame_rate", return_value=False),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(preset="medium", dry_run=True, desired_frame_rate="25")
                    ),
                )

    def test_subtitle_loop_and_attached_pic(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            info["streams"].append(
                {"index": 2, "codec_type": "subtitle", "codec_name": "ass", "tags": {"language": "eng"}}
            )
            info["streams"].append(
                {"index": 3, "codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}}
            )
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.common, "find_streams_by_codec_and_language", return_value=[info["streams"][2]]),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], dry_run=True)
                    ),
                )

    def test_missing_height_or_width_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_audio_streams", return_value=[info["streams"][1]]),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "get_video_height", return_value=None),
            ):
                self.assertEqual(255, self.mod.do_dvr_post_process(path, **self._base_kwargs()))
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_audio_streams", return_value=[info["streams"][1]]),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "get_video_height", return_value=1080),
                patch.object(self.mod.common, "get_video_width", return_value=None),
            ):
                self.assertEqual(255, self.mod.do_dvr_post_process(path, **self._base_kwargs()))

    def test_hwupload_and_aspect_ratio_adjustment(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path, video_extra={"display_aspect_ratio": "16:9"})
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value="crop=1280:720:320:180"),
                patch.object(self.mod.hwaccel, "hwaccel_required_hwupload_filter", return_value=True),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], dry_run=True)
                    ),
                )

    def test_already_desired_different_output_type(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            del info[constants.K_FORMAT][constants.K_BIT_RATE]
            with (
                self._mock_common(info),
                patch.object(self.mod.common, "resolve_video_codec", return_value="h264"),
                patch.object(self.mod.common, "should_adjust_frame_rate", return_value=False),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(dry_run=True, rerun=False, output_type="mp4")
                    ),
                )

    def test_high_bitrate_rerun_check(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            info["streams"][0]["tags"] = {"ENCODER": "Lavf vaapi encoder"}
            with self._mock_common(info), patch.object(self.mod.tools.ffmpeg, "run"):
                self.assertEqual(0, self.mod.do_dvr_post_process(path, **self._base_kwargs(dry_run=True)))

    def test_parse_args_bad_and_empty(self):
        with (
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
        ):
            self.assertIsNone(self.mod.parse_args(["--bogus"]))
            self.assertIsNone(self.mod.parse_args([]))

    def test_wrapper_retries_on_signal_8(self):
        with (
            patch.object(self.mod, "parse_args", return_value=(["/media/Show.mkv"], {})),
            patch.object(
                self.mod, "do_dvr_post_process", side_effect=[subprocess.CalledProcessError(-8, "ffmpeg"), 0]
            ) as runner,
        ):
            self.assertEqual(0, self.mod.dvr_post_process("/media/Show.mkv"))
        self.assertEqual(2, runner.call_count)
        self.assertTrue(runner.call_args_list[1].kwargs["forgiving"])

    def test_find_mount_point(self):
        def stat_side_effect(path):
            return Mock(st_dev=1 if path in ("/a/b/c.mkv", "/a/b", "/a") else 2)

        with (
            patch.object(self.mod.os.path, "realpath", return_value="/a/b/c.mkv"),
            patch.object(self.mod.os, "stat", side_effect=stat_side_effect),
        ):
            self.assertEqual("/a", self.mod.find_mount_point("/a/b/c.mkv"))

    def test_parse_args_all_options(self):
        with (
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
        ):
            parsed = self.mod.parse_args(
                [
                    "-h",
                    "480",
                    "-o",
                    "mp4",
                    "-t",
                    "animation",
                    "-n",
                    "-k",
                    "-w",
                    "false",
                    "-s",
                    "--no-rerun",
                    "-p",
                    "slow",
                    "-f",
                    "pal",
                    "-c",
                    "--profanity-filter",
                    "--crop-frame-fixed=1280:720",
                    "--verbose",
                    "/media/Show.mkv",
                ]
            )
        args, options = parsed
        self.assertEqual(480, options["desired_height"])
        self.assertEqual("mp4", options["output_type"])
        self.assertEqual("animation", options["tune"])
        self.assertTrue(options["keep"])
        self.assertFalse(options["prevent_larger_file"])
        self.assertEqual("NONE", options["hwaccel_requested"])
        self.assertTrue(options["stereo"])
        self.assertFalse(options["rerun"])
        self.assertTrue(options["forgiving"])
        self.assertTrue(options["profanity_filter"])
        self.assertEqual(crop_frame.CropFrameOperation.FIXED, options["crop_frame_op"])
        self.assertEqual("1280:720", options["crop_frame_fixed"])
        self.assertEqual("25.0", options["desired_frame_rate"])
        self.assertTrue(options["verbose"])

    def test_no_video_stream_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info(path)),
                patch.object(self.mod.common, "find_audio_streams", return_value=[{"index": 1}]),
                patch.object(self.mod.common, "find_video_stream", return_value=None),
            ):
                self.assertEqual(255, self.mod.do_dvr_post_process(path, **self._base_kwargs()))

    def test_already_transcoding_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            with patch.object(self.mod.common, "assert_not_transcoding", return_value=255):
                self.assertEqual(255, self.mod.do_dvr_post_process(path, **self._base_kwargs()))

    def test_dry_run_opus_audio_and_filters(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path, audio_extra={"codec_name": "ac3", "channels": 6, "channel_layout": "5.1"})
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.common, "resolve_audio_codec", return_value="opus"),
                patch.object(self.mod.common, "should_adjust_frame_rate", return_value=True),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value="crop=1280:720:320:180"),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], desired_height=720, dry_run=True)
                    ),
                )

    def test_dry_run_subtitle_streams(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            info["streams"].append(
                {"index": 2, "codec_type": "subtitle", "codec_name": "mov_text", "tags": {"language": "eng"}}
            )
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.common, "find_streams_by_codec_and_language", return_value=[info["streams"][2]]),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], dry_run=True)
                    ),
                )

    def test_real_transcode_prevent_larger(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"x" * 100)
            info = _info(path)

            def fake_run(arguments, **kwargs):
                with open(arguments[-1], "wb") as f:
                    f.write(b"y" * 1000)

            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.tools.ffmpeg, "run", side_effect=fake_run),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], prevent_larger_file=True)
                    ),
                )
            with open(path, "rb") as f:
                self.assertEqual(b"x" * 100, f.read())

    def test_real_transcode_with_profanity_filter(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path)

            def fake_run(arguments, **kwargs):
                with open(arguments[-1], "wb") as f:
                    f.write(b"transcoded!")

            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda desired, *a, **k: "h265" if isinstance(desired, list) else "h264",
                ),
                patch.object(self.mod.tools.ffmpeg, "run", side_effect=fake_run),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
                patch.object(self.mod, "do_profanity_filter") as pf,
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], profanity_filter=True)
                    ),
                )
            pf.assert_called_once()

    def test_wrapper_with_kwargs_only(self):
        with (
            patch.object(self.mod, "parse_args", return_value=None),
            patch.object(self.mod, "do_dvr_post_process", return_value=0) as runner,
        ):
            self.assertEqual(0, self.mod.dvr_post_process("/media/Show.mkv", dry_run=True))
        runner.assert_called_once_with(("/media/Show.mkv",), dry_run=True)

    def test_cli_forgiving_retry(self):
        def failing(*args, **kwargs):
            if not kwargs.get("forgiving"):
                raise subprocess.CalledProcessError(-8, "ffmpeg")
            return 0

        with (
            patch.object(self.mod, "parse_args", return_value=(["/media/Show.mkv"], {})),
            patch.object(
                self.mod.common, "generate_video_files", return_value=[("/media/Show.mkv", "/media/Show.mkv")]
            ),
            patch.object(self.mod, "do_dvr_post_process", side_effect=failing),
            patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: func()),
        ):
            self.mod.dvr_post_process_cli(["/media/Show.mkv"])

    def test_cli_bad_parse_returns_255(self):
        with patch.object(self.mod, "parse_args", return_value=None), patch.object(self.mod, "usage"):
            self.assertEqual(255, self.mod.dvr_post_process_cli([]))

    def test_cli_dispatches(self):
        with (
            patch.object(self.mod, "parse_args", return_value=(["/media/Show.mkv"], {"preset": "medium"})),
            patch.object(
                self.mod.common, "generate_video_files", return_value=[("/media/Show.mkv", "/media/Show.mkv")]
            ),
            patch.object(self.mod, "do_dvr_post_process", return_value=0) as runner,
            patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: func()),
        ):
            self.mod.dvr_post_process_cli(["/media/Show.mkv"])
        runner.assert_called_once()

    def _run_real(self, path, info, **kwargs):
        def fake_run(arguments, **kw):
            with open(arguments[-1], "wb") as f:
                f.write(b"transcoded!")

        return self.mod.do_dvr_post_process(path, **self._base_kwargs(**kwargs))

    def test_usage_prints(self):
        import io

        with patch("sys.stderr", io.StringIO()) as err:
            self.mod.usage()
        self.assertIn("Plex DVR Post Processing", err.getvalue())

    def test_parse_args_remaining_options(self):
        with (
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
        ):
            parsed = self.mod.parse_args(
                [
                    "--no-curses",
                    "--prevent-larger=false",
                    "-w",
                    "full",
                    "-r",
                    "--crop-frame-ntsc",
                    "--verbose",
                    "/media/Show.mkv",
                ]
            )
        self.assertTrue(parsed[1]["no_curses"])
        self.assertFalse(parsed[1]["prevent_larger_file"])
        self.assertEqual("full", parsed[1]["hwaccel_requested"])
        self.assertTrue(parsed[1]["rerun"])
        self.assertEqual(crop_frame.CropFrameOperation.NTSC, parsed[1]["crop_frame_op"])
        self.assertTrue(parsed[1]["verbose"])
        for opt, expected in (
            ("--crop-frame", crop_frame.CropFrameOperation.DETECT),
            ("--crop-frame-pal", crop_frame.CropFrameOperation.PAL),
        ):
            with (
                patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
                patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
                patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
            ):
                self.assertEqual(expected, self.mod.parse_args([opt, "/media/Show.mkv"])[1]["crop_frame_op"])
        with (
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
        ):
            parsed = self.mod.parse_args(["-w", "false", "--crop-frame-fixed=1280:720:0:0", "/media/Show.mkv"])
        self.assertEqual("NONE", parsed[1]["hwaccel_requested"])
        self.assertEqual(crop_frame.CropFrameOperation.FIXED, parsed[1]["crop_frame_op"])
        self.assertEqual("1280:720:0:0", parsed[1]["crop_frame_fixed"])

    def test_wrapper_non_signal_error_propagates(self):
        with (
            patch.object(self.mod, "parse_args", return_value=(["/media/Show.mkv"], {})),
            patch.object(self.mod, "do_dvr_post_process", side_effect=subprocess.CalledProcessError(1, "ffmpeg")),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                self.mod.dvr_post_process("/media/Show.mkv")

    def test_already_desired_low_bitrate(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            info["format"]["bit_rate"] = "1000000"
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(
                    self.mod.common,
                    "find_audio_streams",
                    return_value=[{"index": 1, "codec_name": "aac", "channels": 2}],
                ),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "resolve_video_codec", return_value="h264"),
                patch.object(self.mod.common, "resolve_audio_codec", return_value="aac"),
                patch.object(self.mod.common, "get_video_height", return_value=1080),
                patch.object(self.mod.common, "get_video_width", return_value=1920),
                patch.object(self.mod.common, "get_frame_rate", return_value="25/1"),
                patch.object(self.mod.common, "should_adjust_frame_rate", return_value=False),
                patch.object(self.mod.common, "recommended_video_quality", return_value=(23, 1200, 28)),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
            ):
                self.assertEqual(0, self.mod.do_dvr_post_process(path, **self._base_kwargs()))

    def test_preset_copy_skips_frame_rate_adjust(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            info["format"]["bit_rate"] = "1000000"
            with (
                self._mock_common(info),
                patch.object(self.mod.common, "should_adjust_frame_rate", return_value=True) as adjust,
            ):
                self.assertEqual(
                    0, self.mod.do_dvr_post_process(path, **self._base_kwargs(preset="copy", dry_run=True))
                )
            adjust.assert_not_called()

    def test_forgiving_disables_crop(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path)
            with self._mock_common(info), patch.object(self.mod.crop_frame, "find_crop_frame_filter") as find_crop:
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path,
                        **self._base_kwargs(
                            desired_video_codecs=["h265"],
                            forgiving=True,
                            crop_frame_op=crop_frame.CropFrameOperation.DETECT,
                            dry_run=True,
                        ),
                    ),
                )
            find_crop.assert_not_called()

    def test_rerun_vaapi_encoder_and_opus_bitrate(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path, video_extra={"tags": {"ENCODER": "Lavf vaapi"}})
            info["format"]["duration"] = "10"  # short video: threshold doubled
            info["streams"][1].pop(constants.K_BIT_RATE)
            info["streams"][1].update({"codec_name": "opus", "tags": {"BPS-eng": "96000"}})
            with (
                self._mock_common(info),
                patch.object(self.mod.common, "find_audio_streams", return_value=[info["streams"][1]]),
                patch.object(self.mod.common, "resolve_audio_codec", return_value="opus"),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(0, self.mod.do_dvr_post_process(path, **self._base_kwargs(dry_run=True)))

    def test_audio_aac_stereo_low_bitrate(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path, audio_extra={"channels": 4, constants.K_BIT_RATE: "32000"})
            captured = {}
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.tools.ffmpeg,
                    "array_as_command",
                    side_effect=lambda a: captured.setdefault("args", a) or "cmd",
                ),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], stereo=True, dry_run=True)
                    ),
                )
            self.assertIn("-b:0", captured["args"])

    def test_aspect_ratio_with_crop(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = _info(path, video_extra={"display_aspect_ratio": "16:9"})
            captured = {}
            with (
                self._mock_common(info),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value="crop=960:540:480:270"),
                patch.object(self.mod.crop_frame, "get_crop_filter_parts", return_value=[960, 540]),
                patch.object(
                    self.mod.tools.ffmpeg,
                    "array_as_command",
                    side_effect=lambda a: captured.setdefault("args", a) or "cmd",
                ),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], dry_run=True)
                    ),
                )
            self.assertIn("-aspect:1", captured["args"])

    def test_mov_output_type(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.ts")
            open(path, "w").close()
            info = _info(path)
            captured = {}
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.tools.ffmpeg,
                    "array_as_command",
                    side_effect=lambda a: captured.setdefault("args", a) or "cmd",
                ),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path, **self._base_kwargs(desired_video_codecs=["h265"], output_type="mov", dry_run=True)
                    ),
                )
            self.assertIn("-c:d", captured["args"])

    def test_real_transcode_second_check_and_temp_exists(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path)
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda d, *a, **k: "h265" if isinstance(d, list) else "h264",
                ),
                patch.object(self.mod.common, "assert_not_transcoding", side_effect=[0, 255]),
            ):
                self.assertEqual(
                    255, self.mod.do_dvr_post_process(path, **self._base_kwargs(desired_video_codecs=["h265"]))
                )
            temp = os.path.join(root, ".~Show.transcoded.mkv")
            with open(temp, "wb") as f:
                f.write(b"stale")
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda d, *a, **k: "h265" if isinstance(d, list) else "h264",
                ),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    255, self.mod.do_dvr_post_process(path, **self._base_kwargs(desired_video_codecs=["h265"]))
                )

    def test_real_transcode_zero_length_output(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path)
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda d, *a, **k: "h265" if isinstance(d, list) else "h264",
                ),
                patch.object(self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: None),
            ):
                self.assertEqual(
                    255, self.mod.do_dvr_post_process(path, **self._base_kwargs(desired_video_codecs=["h265"]))
                )

    def test_real_transcode_move_failure_restores_original(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path)
            real_replace = os.replace
            calls = {"n": 0}

            def flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("disk full")
                return real_replace(src, dst)

            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda d, *a, **k: "h265" if isinstance(d, list) else "h264",
                ),
                patch.object(
                    self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: open(args[-1], "wb").write(b"new")
                ),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
                patch.object(self.mod.os, "replace", side_effect=flaky_replace),
            ):
                self.assertEqual(
                    255, self.mod.do_dvr_post_process(path, **self._base_kwargs(desired_video_codecs=["h265"]))
                )
            with open(path, "rb") as f:
                self.assertEqual(b"original", f.read())

    def test_real_transcode_profanity_non_mkv_and_corrupt(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.ts")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path)
            with (
                self._mock_common(info),
                patch.object(
                    self.mod.common,
                    "resolve_video_codec",
                    side_effect=lambda d, *a, **k: "h265" if isinstance(d, list) else "h264",
                ),
                patch.object(
                    self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: open(args[-1], "wb").write(b"new")
                ),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    self.mod.do_dvr_post_process(
                        path,
                        **self._base_kwargs(desired_video_codecs=["h265"], output_type="ts", profanity_filter=True),
                    ),
                )
            with tempfile.TemporaryDirectory() as root2:
                path2 = os.path.join(root2, "Show.mkv")
                with open(path2, "wb") as f:
                    f.write(b"original")
                info2 = _info(path2)
                from ass_parser import CorruptAssLineError

                with (
                    self._mock_common(info2),
                    patch.object(
                        self.mod.common,
                        "resolve_video_codec",
                        side_effect=lambda d, *a, **k: "h265" if isinstance(d, list) else "h264",
                    ),
                    patch.object(
                        self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: open(args[-1], "wb").write(b"new")
                    ),
                    patch.object(self.mod.fsutil, "match_owner_and_perm"),
                    patch.object(self.mod, "do_profanity_filter", side_effect=CorruptAssLineError(1, "bad")),
                ):
                    self.assertEqual(
                        0,
                        self.mod.do_dvr_post_process(
                            path2, **self._base_kwargs(desired_video_codecs=["h265"], profanity_filter=True)
                        ),
                    )

    def test_cc_real_run_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path, video_extra={"closed_captions": 1})
            cc_name = ".~Show.mkv.cc.srt"

            def fake_cc(arguments, **kw):
                open(os.path.join(root, cc_name), "w").write("cc")
                open(os.path.join(root, ".~Show.mkv.en.srt"), "w").write("extra")
                open(os.path.join(root, ".~Show.mkv.cc.en.srt"), "w").write("cc-meta")
                return 0

            with (
                self._mock_common(info),
                patch.object(self.mod.common, "has_stream_with_language", return_value=False),
                patch.object(self.mod.tools.ccextractor, "run", side_effect=fake_cc),
                patch.object(
                    self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: open(args[-1], "wb").write(b"new")
                ),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0, self.mod.do_dvr_post_process(path, **self._base_kwargs(desired_video_codecs=["h265"]))
                )
            self.assertFalse(os.path.exists(os.path.join(root, ".~Show.mkv.en.srt")))

    def test_cc_lavfi_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"original")
            info = _info(path, video_extra={"closed_captions": 1})
            with (
                self._mock_common(info),
                patch.object(self.mod.common, "has_stream_with_language", return_value=False),
                patch.object(self.mod.tools.ccextractor, "run", return_value=1),
                patch.object(self.mod, "find_mount_point", return_value="/"),
                patch.object(
                    self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: open(args[-1], "wb").write(b"new")
                ),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0, self.mod.do_dvr_post_process(path, **self._base_kwargs(desired_video_codecs=["h265"]))
                )


if __name__ == "__main__":
    unittest.main()
