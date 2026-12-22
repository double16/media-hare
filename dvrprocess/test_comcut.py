import importlib.util
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from common import constants, crop_frame


def _load():
    spec = importlib.util.spec_from_file_location("comcut", os.path.join(os.path.dirname(__file__), "comcut.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _info(path, duration="1000", chapters=None):
    return {
        constants.K_STREAMS: [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "mpeg2video",
                "height": 480,
                "width": 720,
                "avg_frame_rate": "30000/1001",
                "disposition": {"default": 1},
                "tags": {},
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "ac3",
                "channels": 2,
                "channel_layout": "stereo",
                constants.K_BIT_RATE: "128000",
                "disposition": {},
                "tags": {},
            },
        ],
        constants.K_FORMAT: {"filename": path, "duration": duration, "tags": {}},
        constants.K_CHAPTERS: chapters or [],
    }


class ComcutTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()
        self._saved_ffmpeg = self.mod.tools.ffmpeg
        self.mod.tools.ffmpeg = self.mod.tools.FFmpegProcInvoker()
        self.addCleanup(setattr, self.mod.tools, "ffmpeg", self._saved_ffmpeg)

    def _run_comcut(self, root, edl_content="100 200 0\n", outfile=None, **kwargs):
        infile = os.path.join(root, "Show.mkv")
        open(infile, "w").close()
        if edl_content is not None:
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write(edl_content)
        info = _info(infile, duration=kwargs.pop("duration", "1000"))
        patches = [
            patch.object(self.mod.common, "find_input_info", return_value=info),
            patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
            patch.object(
                self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
            ),
            patch.object(self.mod, "find_comskip_ini", return_value="comskip.ini"),
            patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc123"),
            patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
            patch.object(self.mod.config, "get_global_config_option", return_value="h264"),
        ]
        from contextlib import ExitStack

        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            return self.mod.comcut(
                infile,
                outfile or infile,
                comskipini="comskip.ini",
                workdir=root,
                dry_run=True,
                desired_video_codecs=["h264"],
                preset="medium",
                **kwargs,
            )

    def test_dry_run_single_cut(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(0, self._run_comcut(root))
            parts = os.path.join(root, ".~Show.parts.txt")
            with open(parts) as f:
                content = f.read()
            self.assertIn("inpoint 0", content)
            self.assertIn("outpoint 100", content)

    def test_edl_past_duration_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(255, self._run_comcut(root, edl_content="100 2000 0\n"))

    def test_empty_edl_same_file_noop(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(0, self._run_comcut(root, edl_content=""))

    def test_empty_edl_different_file_returns_1(self):
        with tempfile.TemporaryDirectory() as root:
            # with a sub-second file, the final part is <= 1s so nothing is cut
            self.assertEqual(
                1,
                self._run_comcut(root, edl_content="", outfile=os.path.join(root, "Out.mkv"), duration="0.5"),
            )

    def test_missing_edl_invokes_comchap(self):
        with tempfile.TemporaryDirectory() as root:

            def fake_comchap(infile, outfile, **kwargs):
                with open(os.path.join(root, "Show.edl"), "w") as f:
                    f.write("100 200 0\n")
                return 0

            with patch.object(self.mod, "comchap", side_effect=fake_comchap):
                self.assertEqual(0, self._run_comcut(root, edl_content=None))

    def test_comchap_failure_propagates(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(self.mod, "comchap", return_value=7):
                self.assertEqual(7, self._run_comcut(root, edl_content=None))

    def test_real_run_moves_temp_outfile(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            with open(infile, "wb") as f:
                f.write(b"original")
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            info = _info(infile)

            def fake_run(arguments, **kwargs):
                with open(arguments[-1], "wb") as f:
                    f.write(b"cut")

            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.tools.ffmpeg, "run", side_effect=fake_run),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=False,
                        desired_video_codecs=["h264"],
                    ),
                )
            with open(infile, "rb") as f:
                self.assertEqual(b"cut", f.read())

    def test_force_encode_and_crop_filter(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value="crop=1280:720:320:180"):
                self.assertEqual(
                    0,
                    self._run_comcut(root, force_encode=True),
                )

    def test_mute_and_blur_filters(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(
                0,
                self._run_comcut(root, edl_content="100 200 1\n300 400 4\n"),
            )

    def test_with_chapters(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            info = _info(
                infile,
                chapters=[
                    {"start_time": "0", "end_time": "100", "tags": {"title": "Intro"}},
                    {"start_time": "150", "end_time": "250", "tags": {"title": "Cut Chapter"}},
                    {"start_time": "300", "end_time": "400", "tags": {"title": "After"}},
                ],
            )
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=True,
                        desired_video_codecs=["h264"],
                    ),
                )
            with open(os.path.join(root, ".~Show.ffmeta")) as f:
                self.assertIn("Intro", f.read())

    def test_subtitle_extraction_and_masking(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 1\n")
            subtitle_stream = {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "disposition": {},
                "tags": {"title": "Original", "language": "eng"},
            }
            info = _info(infile)
            info["streams"].append(subtitle_stream)
            data = [Mock(start=Mock(ordinal=150000), end=Mock(ordinal=160000), text="hello")]
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.subtitle, "read_subtitle_data", return_value=data),
                patch.object(self.mod.subtitle, "write_subtitle_data"),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=True,
                        desired_video_codecs=["h264"],
                    ),
                )
            self.assertEqual("***", data[0].text)

    def test_real_run_different_outfile(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            outfile = os.path.join(root, "Out.mkv")
            with open(infile, "wb") as f:
                f.write(b"original")
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            info = _info(infile)

            def fake_run(arguments, **kwargs):
                with open(arguments[-1], "wb") as f:
                    f.write(b"cut")

            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.tools.ffmpeg, "run", side_effect=fake_run),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        outfile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=False,
                        desired_video_codecs=["h264"],
                    ),
                )
            with open(outfile, "rb") as f:
                self.assertEqual(b"cut", f.read())

    def test_commercial_chapters_ignored(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            info = _info(infile, chapters=[{"start_time": "0", "end_time": "100", "tags": {"title": "Commercial"}}])
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=True,
                        desired_video_codecs=["h264"],
                        preset="medium",
                    ),
                )

    def test_missing_comskip_ini_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info(infile)),
                patch.object(self.mod.common, "find_video_stream", return_value=_info(infile)["streams"][0]),
                patch.object(self.mod, "find_comskip_ini", side_effect=OSError("no ini")),
            ):
                self.assertEqual(255, self.mod.comcut(infile, infile, dry_run=True))

    def test_ass_mute_masking_and_scene_skip(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 1\n300 400 2 Scene Title\n")
            subtitle_stream = {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "ass",
                "disposition": {},
                "tags": {"title": "Original"},
            }
            info = _info(infile)
            info["streams"].append(subtitle_stream)
            event = Mock()
            event.start = 150000
            event.end = 160000
            data = Mock()
            data.events = [event]
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.subtitle, "read_subtitle_data", return_value=data),
                patch.object(self.mod.subtitle, "write_subtitle_data"),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=True,
                        desired_video_codecs=["h264"],
                        preset="medium",
                    ),
                )
            event.set_text.assert_called_once_with("***")

    def test_real_run_force_clear_edl_and_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            outfile = os.path.join(root, "Out.mkv")
            with open(infile, "wb") as f:
                f.write(b"original")
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with open(os.path.join(root, "Show.csv"), "w") as f:
                f.write("x")
            info = _info(infile)

            def fake_run(arguments, **kwargs):
                with open(arguments[-1], "wb") as f:
                    f.write(b"cut")

            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.tools.ffmpeg, "run", side_effect=fake_run),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        outfile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=False,
                        desired_video_codecs=["h264"],
                        preset="medium",
                        force_clear_edl=True,
                    ),
                )
            with open(os.path.join(root, "Show.edl")) as f:
                self.assertEqual("## cut complete v2\n", f.read())
            self.assertFalse(os.path.exists(os.path.join(root, "Show.csv")))

    def test_real_run_ffmpeg_failure_reraises(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            open(infile, "w").close()
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            info = _info(infile)
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(
                    self.mod.tools.ffmpeg, "run", side_effect=__import__("subprocess").CalledProcessError(1, "ffmpeg")
                ),
            ):
                with self.assertRaises(__import__("subprocess").CalledProcessError):
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=False,
                        desired_video_codecs=["h264"],
                        preset="medium",
                    )

    def test_cli_all_options_and_run_loop(self):
        captured = {}
        with (
            patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: captured.update(kw)),
        ):
            self.mod.comcut_cli(
                [
                    "--keep-edl",
                    "--keep-meta",
                    "--verbose",
                    "--debug",
                    "--comskip-ini",
                    "x.ini",
                    "--work-dir",
                    "/w",
                    "--force-encode",
                    "--preset",
                    "fast",
                    "--crop-frame-pal",
                    "-v",
                    "h265",
                    "/media/Show.mkv",
                ]
            )
        self.assertFalse(captured["delete_edl"])
        self.assertFalse(captured["delete_meta"])
        self.assertTrue(captured["force_encode"])
        self.assertEqual("fast", captured["preset"])
        self.assertEqual(crop_frame.CropFrameOperation.PAL, captured["crop_frame_op"])
        self.assertEqual(["h265"], captured["desired_video_codecs"])

    def test_comcut_cli_run_aggregates_return_codes(self):
        with (
            patch.object(
                self.mod.common,
                "generate_video_files",
                return_value=[("/media/A.mkv", "/media/A.mkv"), ("/media/B.mkv", "/media/B.mkv")],
            ),
            patch.object(self.mod, "comcut", side_effect=[0, 255]),
        ):
            self.assertEqual(
                255,
                self.mod.comcut_cli_run(
                    ["/media"],
                    delete_edl=True,
                    delete_meta=True,
                    verbose=False,
                    debug=False,
                    comskipini=None,
                    workdir="/tmp",
                    preset="medium",
                    force_encode=False,
                    dry_run=False,
                    crop_frame_op=crop_frame.CropFrameOperation.NONE,
                    crop_frame_fixed=None,
                    desired_video_codecs=None,
                ),
            )

    def test_cli_bad_option_and_no_args(self):
        with patch.object(self.mod, "usage"):
            self.assertEqual(255, self.mod.comcut_cli(["--bogus"]))
            self.assertEqual(255, self.mod.comcut_cli([]))

    def test_cli_dispatches(self):
        captured = {}
        with (
            patch.object(self.mod.config, "get_global_config_boolean", return_value=False),
            patch.object(self.mod.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(self.mod.common, "get_arguments_from_config", return_value=[]),
            patch.object(self.mod.config, "get_global_config_option", return_value="medium"),
            patch.object(self.mod.common, "cli_wrapper", side_effect=lambda func, **kw: captured.update(kw)),
        ):
            self.mod.comcut_cli(["--dry-run", "-v", "h264", "/media/Show.mkv"])
        self.assertTrue(captured["dry_run"])
        self.assertEqual(["h264"], captured["desired_video_codecs"])


class ComcutBranchTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()
        self._saved_ffmpeg = self.mod.tools.ffmpeg
        self.mod.tools.ffmpeg = self.mod.tools.FFmpegProcInvoker()
        self.addCleanup(setattr, self.mod.tools, "ffmpeg", self._saved_ffmpeg)

    def _run(self, root, edl_content="100 200 0\n", info=None, **kwargs):
        infile = os.path.join(root, "Show.mkv")
        open(infile, "w").close()
        if edl_content is not None:
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write(edl_content)
        info = info or _info(infile)
        patches = [
            patch.object(self.mod.common, "find_input_info", return_value=info),
            patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
            patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
            patch.object(self.mod, "find_comskip_ini", return_value="comskip.ini"),
            patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc123"),
            patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
            patch.object(self.mod.config, "get_global_config_option", return_value="h264"),
        ]
        from contextlib import ExitStack

        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            return self.mod.comcut(
                infile,
                infile,
                comskipini="comskip.ini",
                workdir=root,
                dry_run=True,
                desired_video_codecs=["h264"],
                preset="medium",
                **kwargs,
            )

    def test_usage_prints(self):
        import io

        with patch("sys.stderr", io.StringIO()) as err:
            self.mod.usage()
        self.assertIn("Remove commercial", err.getvalue())

    def test_start_time_from_video_stream_and_format(self):
        with tempfile.TemporaryDirectory() as root:
            info = _info(os.path.join(root, "Show.mkv"))
            info["streams"][0]["start_time"] = "5.5"
            with patch.object(self.mod, "USE_FIRST_KEYFRAME_FOR_START_TIME", False):
                self.assertEqual(0, self._run(root, info=info))
        with tempfile.TemporaryDirectory() as root:
            info = _info(os.path.join(root, "Show.mkv"))
            info[constants.K_FORMAT]["start_time"] = "2.5"
            with patch.object(self.mod, "USE_FIRST_KEYFRAME_FOR_START_TIME", False):
                self.assertEqual(0, self._run(root, info=info))

    def test_keyframe_ignore_for_encoding(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(self.mod, "KEYFRAME_IGNORE_FOR_ENCODING", True):
                # cut far from keyframes -> keyframes discarded
                self.assertEqual(0, self._run(root, edl_content="150 250 0\n"))
        with tempfile.TemporaryDirectory() as root:
            with patch.object(self.mod, "KEYFRAME_IGNORE_FOR_ENCODING", True):
                # force_encode discards keyframes immediately
                self.assertEqual(0, self._run(root, force_encode=True))
        with tempfile.TemporaryDirectory() as root:
            with patch.object(self.mod, "KEYFRAME_IGNORE_FOR_ENCODING", True):
                # on keyframes -> kept
                self.assertEqual(0, self._run(root, edl_content="100 200 0\n"))

    def test_concat_demux_and_debug_flags(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(self.mod, "FILTER_AV_CONCAT_DEMUX", True):
                self.assertEqual(0, self._run(root, force_encode=True))
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(0, self._run(root, debug=True))

    def test_format_tags_and_title_in_metafile(self):
        with tempfile.TemporaryDirectory() as root:
            info = _info(os.path.join(root, "Show.mkv"))
            info[constants.K_FORMAT]["tags"] = {
                "CUSTOM": "value",
                constants.K_COMSKIP_HASH: "old",
                constants.K_COMSKIP_SKIP: "true",
            }
            info[constants.K_FORMAT][constants.K_STREAM_TITLE] = "Show Title"
            self.assertEqual(0, self._run(root, info=info))
            with open(os.path.join(root, ".~Show.ffmeta")) as f:
                content = f.read()
            self.assertIn("CUSTOM=value", content)
            self.assertIn("Show Title", content)
            self.assertNotIn("old", content)

    def test_frame_rate_adjustment_and_encoder_options_tag(self):
        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(self.mod.config, "get_global_config_frame_rate", return_value="30"),
                patch.object(self.mod.common, "should_adjust_frame_rate", return_value=True),
                patch.object(
                    self.mod.hwaccel,
                    "hwaccel_encoding",
                    return_value=(["-c:0", "libx264"], self.mod.hwaccel.HWAccelMethod.NONE),
                ),
            ):
                self.assertEqual(0, self._run(root, force_encode=True))

    def test_subtitle_words_stream_not_muted(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 1\n")
            info = _info(infile)
            info["streams"].append(
                {
                    "index": 2,
                    "codec_type": "subtitle",
                    "codec_name": "subrip",
                    "disposition": {},
                    "tags": {"title": constants.TITLE_WORDS, "language": "eng"},
                }
            )
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(self.mod.subtitle, "read_subtitle_data", return_value=[]),
                patch.object(self.mod.subtitle, "write_subtitle_data"),
                patch.object(self.mod.tools.ffmpeg, "run"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=True,
                        desired_video_codecs=["h264"],
                    ),
                )

    def test_verify_failure_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            with open(infile, "wb") as f:
                f.write(b"original")
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            info = _info(infile)
            calls = {"n": 0}

            def find_info(path):
                calls["n"] += 1
                if calls["n"] > 1:
                    raise ValueError("not readable")
                return info

            with (
                patch.object(self.mod.common, "find_input_info", side_effect=find_info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(
                    self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: open(args[-1], "wb").write(b"cut")
                ),
            ):
                self.assertEqual(
                    255,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=False,
                        desired_video_codecs=["h264"],
                    ),
                )

    def test_clear_edl_not_delete_edl_same_file(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.mkv")
            with open(infile, "wb") as f:
                f.write(b"original")
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with open(os.path.join(root, "Show.bak.edl"), "w") as f:
                f.write("100 200 0\n")
            info = _info(infile)
            with (
                patch.object(self.mod.common, "find_input_info", return_value=info),
                patch.object(self.mod.common, "find_video_stream", return_value=info["streams"][0]),
                patch.object(self.mod.common, "load_keyframes_by_seconds", return_value=[0.0, 100.0, 200.0, 1000.0]),
                patch.object(self.mod, "compute_comskip_ini_hash", return_value="abc"),
                patch.object(self.mod.crop_frame, "find_crop_frame_filter", return_value=None),
                patch.object(
                    self.mod.tools.ffmpeg, "run", side_effect=lambda args, **kw: open(args[-1], "wb").write(b"cut")
                ),
                patch.object(self.mod.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    self.mod.comcut(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=root,
                        dry_run=False,
                        desired_video_codecs=["h264"],
                        delete_edl=False,
                    ),
                )
            with open(os.path.join(root, "Show.bak.edl")) as f:
                self.assertEqual("## cut complete v2\n", f.read())

    def test_cli_run_verbose(self):
        with (
            patch.object(self.mod.common, "generate_video_files", return_value=[("/media/A.mkv", "/media/A.mkv")]),
            patch.object(self.mod, "comcut", return_value=0),
        ):
            self.assertEqual(
                0,
                self.mod.comcut_cli_run(
                    ["/media"],
                    delete_edl=True,
                    delete_meta=True,
                    verbose=True,
                    debug=False,
                    comskipini=None,
                    workdir="/tmp",
                    preset="medium",
                    force_encode=False,
                    dry_run=False,
                    crop_frame_op=crop_frame.CropFrameOperation.NONE,
                    crop_frame_fixed=None,
                    desired_video_codecs=None,
                ),
            )

    def test_main_block(self):
        import runpy

        old_argv = __import__("sys").argv[:]
        try:
            __import__("sys").argv = ["comcut.py", "--bogus"]
            with patch.object(self.mod, "usage"):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(os.path.join(os.path.dirname(__file__), "comcut.py"), run_name="__main__")
        finally:
            __import__("sys").argv = old_argv
        self.assertEqual(255, ctx.exception.code)


if __name__ == "__main__":
    unittest.main()
