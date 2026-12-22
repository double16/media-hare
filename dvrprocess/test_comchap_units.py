import configparser
import io
import os
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import comchap
from common import constants, hwaccel


def _info(path, duration="3600", tags=None, chapters=None):
    return {
        constants.K_STREAMS: [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "mpeg2video",
                "height": 1080,
                "width": 1920,
                "avg_frame_rate": "30000/1001",
                "tags": {},
            }
        ],
        constants.K_FORMAT: {"filename": path, "duration": duration, "tags": tags or {}},
        constants.K_CHAPTERS: chapters or [],
    }


class BuildComskipIniTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = os.path.join(self._tmp.name, "comskip.ini")
        with open(self.base, "w") as f:
            f.write("[Main Settings]\nverbose=0\n")
        # duration + resolution overlays that exist on disk
        for name in ("comskip-60m.ini", "comskip-1080p.ini"):
            with open(os.path.join(self._tmp.name, name), "w") as f:
                f.write("[Main Settings]\nverbose=5\n")

    def test_build_merges_overlays(self):
        info = _info("/media/Show.mkv")
        result = comchap.build_comskip_ini(self.base, input_info=info, workdir=self._tmp.name, keep=True)
        self.assertTrue(os.path.isfile(result))
        parser = configparser.ConfigParser()
        parser.read(result)
        self.assertEqual("1", parser.get("Output Control", "output_edl"))
        self.assertEqual("0", parser.get("Main Settings", "verbose"))

    def test_build_log_file_sets_verbose(self):
        result = comchap.build_comskip_ini(
            self.base, input_info=_info("/media/Show.mkv"), workdir=self._tmp.name, keep=True, log_file=True
        )
        parser = configparser.ConfigParser()
        parser.read(result)
        self.assertEqual("10", parser.get("Main Settings", "verbose"))

    def test_compute_hash_and_added_recording(self):
        info = _info("/media/Show.mkv")
        with patch.object(comchap, "find_comskip_ini", return_value=self.base):
            digest = comchap.compute_comskip_ini_hash(
                self.base, input_info=info, workdir=self._tmp.name, log_file=False
            )
            self.assertEqual(128, len(digest))
            self.assertEqual(0.0, comchap.get_added_recording_seconds(info))

    def test_build_duration_and_resolution_overlays(self):
        for duration, height in (("600", 480), ("3600", 720), ("7200", 1080), ("12000", 2160), ("20000", 4320)):
            info = _info("/media/Show.mkv", duration=duration)
            info["streams"][0]["height"] = height
            result = comchap.build_comskip_ini(self.base, input_info=info, workdir=self._tmp.name, keep=True)
            self.assertTrue(os.path.isfile(result))
            os.remove(result)

    def test_build_video_specific_and_leaf_inis(self):
        sub = os.path.join(self._tmp.name, "sub")
        os.makedirs(sub)
        video = os.path.join(sub, "Show.mkv")
        open(video, "w").close()
        with open(os.path.join(sub, "comskip.ini"), "w") as f:
            f.write("[Main Settings]\nverbose=7\n")
        with open(os.path.join(sub, "Show.comskip.ini"), "w") as f:
            f.write("[Main Settings]\nverbose=9\n")
        leaf = os.path.join(self._tmp.name, "leaf.ini")
        with open(leaf, "w") as f:
            f.write("[Main Settings]\nverbose=3\n[Leaf]\nkey=leaf\n")
        result = comchap.build_comskip_ini(
            self.base,
            leaf_comskip_ini=leaf,
            video_path=video,
            input_info=_info(video),
            workdir=self._tmp.name,
            keep=True,
        )
        parser = configparser.ConfigParser()
        parser.read(result)
        self.assertEqual("leaf", parser.get("Leaf", "key"))

    def test_added_recording_minutes(self):
        with open(os.path.join(self._tmp.name, "comskip-60m.ini"), "w") as f:
            f.write("[Global Removes]\nadded_recording=2.0\n")
        with patch.object(comchap, "find_comskip_ini", return_value=self.base):
            self.assertEqual(180.0, comchap.get_added_recording_seconds(_info("/media/Show.mkv")))


class ChapterWritingTest(unittest.TestCase):
    def test_write_chapter_metadata_and_atom(self):
        buffer = io.StringIO()
        self.assertTrue(comchap.write_chapter_metadata(buffer, 0, 10, "Chapter 1"))
        self.assertIn("START=0", buffer.getvalue())
        self.assertFalse(comchap.write_chapter_metadata(buffer, -1, 10, "Bad"))
        self.assertFalse(comchap.write_chapter_metadata(buffer, 5, 5.5, "Short"))
        buffer = io.StringIO()
        self.assertTrue(comchap.write_chapter_atom(buffer, 1.5, 10, "Chapter 2"))
        self.assertIn("00:00:01.500", buffer.getvalue())
        self.assertFalse(comchap.write_chapter_atom(buffer, 5, 5.5, "Short"))


class HwassistAndAudioOptionsTest(unittest.TestCase):
    def test_hwassist_options(self):
        with patch.object(comchap.config, "get_global_config_boolean", return_value=False):
            self.assertEqual([], comchap.get_comskip_hwassist_options())
        with (
            patch.object(comchap.config, "get_global_config_boolean", return_value=True),
            patch.object(hwaccel, "find_hwaccel_method", return_value=hwaccel.HWAccelMethod.NVENC),
        ):
            self.assertEqual(["--hwassist", "--cuvid"], comchap.get_comskip_hwassist_options())
        with (
            patch.object(comchap.config, "get_global_config_boolean", return_value=True),
            patch.object(hwaccel, "find_hwaccel_method", return_value=hwaccel.HWAccelMethod.VAAPI),
        ):
            self.assertEqual(["--hwassist"], comchap.get_comskip_hwassist_options())

    def test_supports_audio_stream(self):
        comchap.comskip_supports_audio_stream.cache_clear()
        invoker = Mock()
        invoker.check_output.return_value = "Usage: comskip --audio-stream=N"
        self.assertTrue(comchap.comskip_supports_audio_stream(invoker))
        comchap.comskip_supports_audio_stream.cache_clear()
        invoker.check_output.side_effect = subprocess.CalledProcessError(1, "comskip", output=b"no audio stream")
        self.assertFalse(comchap.comskip_supports_audio_stream(invoker))
        comchap.comskip_supports_audio_stream.cache_clear()
        invoker.check_output.side_effect = OSError("missing")
        self.assertFalse(comchap.comskip_supports_audio_stream(invoker))

    def test_get_comskip_audio_options(self):
        comchap.comskip_supports_audio_stream.cache_clear()
        info = _info("/media/Show.mkv")
        info["streams"].append(
            {"index": 1, "codec_type": "audio", "tags": {constants.K_STREAM_TITLE: constants.TITLE_ORIGINAL}}
        )
        invoker = Mock()
        invoker.check_output.return_value = "--audio-stream available"
        self.assertEqual(["--audio-stream=1"], comchap.get_comskip_audio_options(invoker, info))
        info_no_original = _info("/media/Show.mkv")
        self.assertEqual([], comchap.get_comskip_audio_options(invoker, info_no_original))


class DoComchapTest(unittest.TestCase):
    def _setup(self, root, duration="3600", tags=None, chapters=None):
        infile = os.path.join(root, "Show.mkv")
        with open(infile, "wb") as f:
            f.write(b"video")
        ini = os.path.join(root, "comskip.ini")
        with open(ini, "w") as f:
            f.write("[Main Settings]\n")
        return infile, ini, _info(infile, duration=duration, tags=tags, chapters=chapters)

    def test_runs_comskip_and_applies_chapters(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)

            def fake_run(command, **kwargs):
                hidden = os.path.join(root, ".~Show.edl")
                with open(hidden, "w") as f:
                    f.write("100 200 0\n")
                return 0

            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap, "build_comskip_ini", return_value=ini),
                patch.object(comchap.tools.comskip, "run", side_effect=fake_run),
                patch.object(comchap.tools.mkvpropedit, "run"),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
                patch.object(comchap, "get_comskip_hwassist_options", return_value=[]),
                patch.object(comchap, "get_comskip_audio_options", return_value=[]),
            ):
                self.assertEqual(0, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info))
            self.assertTrue(os.path.isfile(os.path.join(root, "Show.edl")))

    def test_comskip_failure_returns_code(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap, "build_comskip_ini", return_value=ini),
                patch.object(comchap.tools.comskip, "run", return_value=3),
            ):
                self.assertEqual(3, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info))

    def test_skip_tag_returns_1(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root, tags={constants.K_COMSKIP_SKIP: "true"})
            with patch.object(comchap.common, "find_input_info", return_value=info):
                self.assertEqual(1, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root))

    def test_short_circuit_from_bak_edl(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            bak = os.path.join(root, "Show.bak.edl")
            with open(bak, "w") as f:
                f.write("00:01:40.000 00:03:20.000 0\n")
            now = 10**9
            os.utime(ini, (now - 10, now - 10))
            os.utime(infile, (now - 10, now - 10))
            os.utime(bak, (now, now))
            self.assertEqual(
                0,
                comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, delete_edl=False),
            )
            with open(os.path.join(root, "Show.edl")) as f:
                self.assertEqual("100.0 200.0 0\n", f.read())

    def test_existing_edl_and_hash_match_modifies_only(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            info[constants.K_FORMAT]["tags"] = {constants.K_COMSKIP_HASH: "hash1"}
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.tools.comskip, "run") as comskip_run,
                patch.object(comchap.tools.mkvpropedit, "run") as mkv_run,
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info),
                )
            comskip_run.assert_not_called()
            mkv_run.assert_called_once()

    def test_already_applied_chapters_short_circuits(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(
                root,
                chapters=[{"start_time": "100", "end_time": "200", "tags": {"title": "Commercial"}}],
                tags={constants.K_COMSKIP_HASH: "hash1"},
            )
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.tools.mkvpropedit, "run") as mkv_run,
            ):
                self.assertEqual(
                    0,
                    comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info),
                )
            mkv_run.assert_not_called()

    def test_non_mkv_uses_ffmpeg_remux(self):
        with tempfile.TemporaryDirectory() as root:
            infile = os.path.join(root, "Show.ts")
            with open(infile, "wb") as f:
                f.write(b"video")
            ini = os.path.join(root, "comskip.ini")
            open(ini, "w").close()
            info = _info(infile, tags={constants.K_COMSKIP_HASH: "hash1"})
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.tools.ffmpeg, "run") as ffmpeg_run,
            ):
                self.assertEqual(
                    0,
                    comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info),
                )
            ffmpeg_run.assert_called_once()

    def test_no_commercials_writes_empty_edl(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)

            class NoCommercials(int):
                no_commercials = True

            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap, "build_comskip_ini", return_value=ini),
                patch.object(comchap.tools.comskip, "run", return_value=NoCommercials(0)),
                patch.object(comchap.tools.mkvpropedit, "run"),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info, delete_edl=False),
                )
            self.assertEqual("", open(os.path.join(root, "Show.edl")).read())

    def test_missing_comskip_ini_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            with patch.object(comchap, "find_comskip_ini", side_effect=OSError("no ini")):
                self.assertEqual(
                    255,
                    comchap.do_comchap(infile, infile, workdir=root, input_info=info),
                )

    def test_invalid_workdir_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            self.assertEqual(
                255,
                comchap.do_comchap(
                    infile, infile, comskipini=ini, workdir=os.path.join(root, "missing"), input_info=info
                ),
            )

    def test_chapters_from_source_skip(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(
                root,
                chapters=[{"start_time": "0", "end_time": "100", "tags": {"title": "Intro"}}],
            )
            self.assertEqual(
                1,
                comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info),
            )

    def test_modify_video_false_returns_after_comskip(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)

            def fake_run(command, **kwargs):
                with open(os.path.join(root, ".~Show.edl"), "w") as f:
                    f.write("100 200 0\n")
                return 0

            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap, "build_comskip_ini", return_value=ini),
                patch.object(comchap.tools.comskip, "run", side_effect=fake_run),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    comchap.do_comchap(
                        infile, infile, comskipini=ini, workdir=root, input_info=info, modify_video=False
                    ),
                )

    def test_backup_edl_restores_and_no_commercials_tags_only(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            info[constants.K_FORMAT]["tags"] = {constants.K_COMSKIP_HASH: "hash1"}
            bak = os.path.join(root, "Show.bak.edl")
            with open(bak, "w") as f:
                f.write("00:01:40.000 00:03:20.000 0\n")
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.tools.mkvpropedit, "run") as mkv_run,
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info, backup_edl=True),
                )
            self.assertTrue(os.path.isfile(os.path.join(root, "Show.edl")))
            mkv_run.assert_called_once()

    def test_debug_uses_comskip_gui(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)

            def fake_run(command, **kwargs):
                with open(os.path.join(root, ".~Show.edl"), "w") as f:
                    f.write("100 200 0\n")
                return 0

            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap, "build_comskip_ini", return_value=ini),
                patch.object(comchap.tools.comskip_gui, "run", side_effect=fake_run) as gui_run,
                patch.object(comchap.tools.mkvpropedit, "run"),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(
                    0,
                    comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info, debug=True),
                )
            self.assertIn("-w", gui_run.call_args.args[0])

    def test_mark_skip(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap.common, "find_input_info", return_value=info),
                patch.object(comchap.tools.mkvpropedit, "run") as run,
            ):
                self.assertEqual(0, comchap.comchap_mark_skip(infile, root))
            self.assertTrue(any("--chapters" in str(call) for call in run.call_args_list))
            self.assertFalse(os.path.exists(os.path.join(root, "Show.edl")))


class ComchapCliTest(unittest.TestCase):
    def test_bad_option_and_no_args(self):
        with patch.object(comchap, "usage"):
            self.assertEqual(255, comchap.comchap_cli(["--bogus"]))
            self.assertEqual(255, comchap.comchap_cli([]))

    def test_dispatches(self):
        captured = {}
        with (
            patch.object(comchap.config, "get_global_config_boolean", return_value=False),
            patch.object(comchap.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(comchap.common, "cli_wrapper", side_effect=lambda func, **kw: captured.update(kw)),
        ):
            comchap.comchap_cli(["--only-edl", "--force", "-k", "/media/Show.mkv"])
        self.assertFalse(captured["modify_video"])
        self.assertTrue(captured["force"])
        self.assertFalse(captured["delete_ini"])

    def test_cli_run_aggregates(self):
        with (
            patch.object(
                comchap.common,
                "generate_video_files",
                return_value=[("/media/A.mkv", "/media/A.mkv"), ("/media/B.mkv", "/media/B.mkv")],
            ),
            patch.object(comchap, "comchap", side_effect=[0, 3]),
        ):
            self.assertEqual(
                3,
                comchap.comchap_cli_run(
                    ["/media"],
                    mark_skip=False,
                    delete_edl=True,
                    delete_meta=True,
                    delete_log=True,
                    delete_logo=True,
                    delete_txt=True,
                    delete_ini=True,
                    verbose=False,
                    workdir="/tmp",
                    comskipini=None,
                    modify_video=True,
                    force=False,
                    debug=False,
                    backup_edl=False,
                ),
            )


class ComchapBranchTest(unittest.TestCase):
    def test_usage_and_find_comskip_ini(self):
        with patch("sys.stderr", io.StringIO()) as err:
            comchap.usage()
        self.assertIn("comskip", err.getvalue().lower())
        with patch.object(comchap.config, "find_config", return_value="/cfg/comskip.ini"):
            self.assertEqual("/cfg/comskip.ini", comchap.find_comskip_ini())

    def test_expected_adjusted_duration(self):
        with (
            patch.object(comchap.common, "round_episode_duration", return_value=3600.0),
            patch.object(comchap, "get_added_recording_seconds", return_value=60.0),
        ):
            self.assertEqual(3540.0, comchap.get_expected_adjusted_duration({}))

    def test_comchap_wrapper(self):
        with patch.object(comchap, "do_comchap", return_value=7) as runner:
            self.assertEqual(7, comchap.comchap("/a", "/b", force=True))
        runner.assert_called_once_with("/a", "/b", force=True)

    def test_build_comskip_ini_input_info_sources(self):
        with tempfile.TemporaryDirectory() as root:
            base = os.path.join(root, "comskip.ini")
            open(base, "w").close()
            video = os.path.join(root, "Show.mkv")
            open(video, "w").close()
            with patch.object(comchap.common, "find_input_info", return_value=_info(video)) as finder:
                result = comchap.build_comskip_ini(base, video_path=video, workdir=root, keep=True)
            finder.assert_called_once_with(video)
            self.assertTrue(os.path.isfile(result))

    def test_build_comskip_ini_duration_tiers_and_height_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            base = os.path.join(root, "comskip.ini")
            open(base, "w").close()
            for duration in ("5400", "9000", "10800"):
                result = comchap.build_comskip_ini(
                    base, input_info=_info("/media/Show.mkv", duration=duration), workdir=root, keep=True
                )
                self.assertTrue(os.path.isfile(result))
                os.remove(result)
            with patch.object(comchap.common, "get_video_height", return_value=None):
                result = comchap.build_comskip_ini(base, input_info=_info("/media/Show.mkv"), workdir=root, keep=True)
            self.assertTrue(os.path.isfile(result))

    def test_supports_audio_stream_bytes_and_none_output(self):
        comchap.comskip_supports_audio_stream.cache_clear()
        invoker = Mock()
        invoker.check_output.return_value = b"Usage: comskip --audio-stream"
        self.assertTrue(comchap.comskip_supports_audio_stream(invoker))
        comchap.comskip_supports_audio_stream.cache_clear()
        invoker.check_output.side_effect = subprocess.CalledProcessError(1, "comskip")
        self.assertFalse(comchap.comskip_supports_audio_stream(invoker))
        comchap.comskip_supports_audio_stream.cache_clear()

    def test_audio_options_original_without_index(self):
        comchap.comskip_supports_audio_stream.cache_clear()
        info = _info("/media/Show.mkv")
        info["streams"].append({"codec_type": "audio", "tags": {constants.K_STREAM_TITLE: constants.TITLE_ORIGINAL}})
        self.assertEqual([], comchap.get_comskip_audio_options(Mock(), info))


class DoComchapBranchTest(unittest.TestCase):
    def _setup(self, root, duration="3600", tags=None, chapters=None):
        infile = os.path.join(root, "Show.mkv")
        with open(infile, "wb") as f:
            f.write(b"video")
        ini = os.path.join(root, "comskip.ini")
        with open(ini, "w") as f:
            f.write("[Main Settings]\n")
        return infile, ini, _info(infile, duration=duration, tags=tags, chapters=chapters)

    def _run_with_edl(self, root, edl_text, **kwargs):
        infile, ini, info = self._setup(root, tags={constants.K_COMSKIP_HASH: "hash1"})
        with open(os.path.join(root, "Show.edl"), "w") as f:
            f.write(edl_text)
        with (
            patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
            patch.object(comchap.tools.mkvpropedit, "run") as mkv_run,
            patch.object(comchap.fsutil, "match_owner_and_perm"),
        ):
            code = comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info, **kwargs)
        return code, mkv_run

    def test_workdir_defaults_to_config(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root, tags={constants.K_COMSKIP_HASH: "hash1"})
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap.config, "get_work_dir", return_value=root),
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.tools.mkvpropedit, "run"),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(0, comchap.do_comchap(infile, infile, comskipini=ini, input_info=info))

    def test_hash_mismatch_reruns_comskip(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root, tags={constants.K_COMSKIP_HASH: "old"})
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")

            def fake_run(command, **kwargs):
                with open(os.path.join(root, ".~Show.edl"), "w") as fh:
                    fh.write("100 200 0\n")
                return 0

            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap, "build_comskip_ini", return_value=ini),
                patch.object(comchap.tools.comskip, "run", side_effect=fake_run),
                patch.object(comchap.tools.mkvpropedit, "run"),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(0, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info))

    def test_missing_hidden_edl_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root)
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap, "build_comskip_ini", return_value=ini),
                patch.object(comchap.tools.comskip, "run", return_value=0),
            ):
                self.assertEqual(255, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info))

    def test_assert_not_transcoding_returns_255(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root, tags={constants.K_COMSKIP_HASH: "hash1"})
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.common, "assert_not_transcoding", return_value=255),
            ):
                self.assertEqual(255, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info))

    def test_tags_skip_removed_and_title_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(
                root, tags={constants.K_COMSKIP_SKIP: "false", constants.K_COMSKIP_HASH: "hash1"}
            )
            info[constants.K_FORMAT][constants.K_STREAM_TITLE] = "Show"
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.tools.mkvpropedit, "run"),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
                patch.object(comchap.common, "write_mkv_tags") as write_tags,
            ):
                self.assertEqual(0, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info))
            written = write_tags.call_args.args[0]
            self.assertNotIn(constants.K_COMSKIP_SKIP, written)
            self.assertEqual("Show", written[constants.K_STREAM_TITLE])

    def test_edl_end_before_start_and_duration_at_end(self):
        with tempfile.TemporaryDirectory() as root:
            code, _ = self._run_with_edl(root, "200 100 0\n")
            self.assertEqual(0, code)
        with tempfile.TemporaryDirectory() as root:
            code, _ = self._run_with_edl(root, "100 3600 0\n")
            self.assertEqual(0, code)

    def test_mkv_different_outfile_copies_first(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root, tags={constants.K_COMSKIP_HASH: "hash1"})
            outfile = os.path.join(root, "Out.mkv")
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("100 200 0\n")
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(comchap.tools.mkvpropedit, "run"),
                patch.object(comchap.fsutil, "match_owner_and_perm"),
                patch.object(comchap.shutil, "copyfile") as copyfile,
            ):
                self.assertEqual(0, comchap.do_comchap(infile, outfile, comskipini=ini, workdir=root, input_info=info))
            copyfile.assert_called_once_with(infile, outfile)

    def test_no_commercials_but_chapter_mismatch_tags_only(self):
        with tempfile.TemporaryDirectory() as root:
            infile, ini, info = self._setup(root, tags={constants.K_COMSKIP_HASH: "hash1"})
            open(os.path.join(root, "Show.edl"), "w").close()
            with (
                patch.object(comchap, "compute_comskip_ini_hash", return_value="hash1"),
                patch.object(
                    comchap.common,
                    "has_chapters_from_source_media",
                    return_value=(False, [{"start_time": "0", "end_time": "10"}]),
                ),
                patch.object(comchap.tools.mkvpropedit, "run") as mkv_run,
                patch.object(comchap.fsutil, "match_owner_and_perm"),
            ):
                self.assertEqual(0, comchap.do_comchap(infile, infile, comskipini=ini, workdir=root, input_info=info))
            self.assertTrue(any("--tags" in str(call) for call in mkv_run.call_args_list))
            self.assertFalse(any("--chapters" in str(call) for call in mkv_run.call_args_list))


class ComchapCliBranchTest(unittest.TestCase):
    def test_all_keep_and_flag_options(self):
        captured = {}
        with (
            patch.object(comchap.config, "get_global_config_boolean", return_value=False),
            patch.object(comchap.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(comchap.common, "cli_wrapper", side_effect=lambda func, **kw: captured.update(kw)),
        ):
            comchap.comchap_cli(
                [
                    "--keep-edl",
                    "--backup-edl",
                    "--keep-meta",
                    "--keep-log",
                    "--keep-ini",
                    "--verbose",
                    "--no-curses",
                    "--debug",
                    "--work-dir",
                    "/w",
                    "-f",
                    "--mark-skip",
                    "/media/Show.mkv",
                ]
            )
        self.assertFalse(captured["delete_edl"])
        self.assertTrue(captured["backup_edl"])
        self.assertFalse(captured["delete_meta"])
        self.assertFalse(captured["delete_log"])
        self.assertFalse(captured["delete_ini"])
        self.assertTrue(captured["verbose"])
        self.assertTrue(captured["debug"])
        self.assertTrue(captured["mark_skip"])
        self.assertEqual("/w", captured["workdir"])

    def test_comskip_ini_unreadable_exits(self):
        with patch.object(os, "access", return_value=False):
            with self.assertRaises(SystemExit) as ctx:
                comchap.comchap_cli(["--comskip-ini", "/missing.ini", "/media/Show.mkv"])
        self.assertEqual(255, ctx.exception.code)

    def test_cli_run_mark_skip(self):
        with (
            patch.object(comchap.common, "generate_video_files", return_value=[("/media/A.mkv", "/media/A.mkv")]),
            patch.object(comchap, "comchap_mark_skip", return_value=0) as mark,
        ):
            kwargs = dict(
                delete_edl=True,
                delete_meta=True,
                delete_log=True,
                delete_logo=True,
                delete_txt=True,
                delete_ini=True,
                verbose=False,
                workdir="/tmp",
                comskipini=None,
                modify_video=True,
                force=False,
                debug=False,
                backup_edl=False,
            )
            self.assertEqual(0, comchap.comchap_cli_run(["/media"], mark_skip=True, **kwargs))
        mark.assert_called_once_with("/media/A.mkv", "/tmp")

    def test_main_block(self):
        import runpy

        old_argv = __import__("sys").argv[:]
        try:
            __import__("sys").argv = ["comchap.py", "--bogus"]
            with patch.object(comchap, "usage"):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(os.path.join(os.path.dirname(__file__), "comchap.py"), run_name="__main__")
        finally:
            __import__("sys").argv = old_argv
        self.assertEqual(255, ctx.exception.code)


if __name__ == "__main__":
    unittest.main()
