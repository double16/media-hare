import io
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import common
from common import constants


def _video_stream(**overrides):
    stream = {
        constants.K_CODEC_TYPE: constants.CODEC_VIDEO,
        constants.K_CODEC_NAME: "h264",
        "width": 1920,
        "height": 1080,
        "avg_frame_rate": "30000/1001",
        "profile": "High 10",
        "tags": {"language": "eng"},
    }
    stream.update(overrides)
    return stream


def _audio_stream(**overrides):
    stream = {
        constants.K_CODEC_TYPE: constants.CODEC_AUDIO,
        constants.K_CODEC_NAME: "aac",
        "channels": 6,
        "channel_layout": "5.1",
        constants.K_BIT_RATE: "256000",
        "tags": {"language": "eng"},
    }
    stream.update(overrides)
    return stream


def _info(streams, duration="3600", tags=None, chapters=None):
    info = {
        constants.K_STREAMS: streams,
        constants.K_FORMAT: {
            "filename": "/media/Show.mkv",
            "duration": duration,
            "tags": tags or {},
        },
    }
    if chapters is not None:
        info[constants.K_CHAPTERS] = chapters
    return info


class MediaRootsTest(unittest.TestCase):
    def setUp(self):
        common.MEDIA_ROOTS = None

    def tearDown(self):
        common.MEDIA_ROOTS = None

    def test_find_media_roots_from_mounts(self):
        with tempfile.TemporaryDirectory() as home:
            sub = os.path.join(home, "media")
            os.makedirs(sub)
            with (
                patch.object(common.config, "get_global_config_option", return_value="media"),
                patch.object(common.psutil, "disk_partitions", return_value=[Mock(mountpoint=home)]),
            ):
                self.assertEqual([home], common._find_media_roots())

    def test_find_media_roots_from_root_option(self):
        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(
                    common.config,
                    "get_global_config_option",
                    side_effect=lambda s, o, **kw: "media" if o == "paths" else root,
                ),
                patch.object(common.psutil, "disk_partitions", return_value=[]),
            ):
                self.assertEqual([root], common._find_media_roots())

    def test_find_media_roots_falls_back_to_home(self):
        with tempfile.TemporaryDirectory() as home:
            with (
                patch.dict(os.environ, {"HOME": home}),
                patch.object(
                    common.config,
                    "get_global_config_option",
                    side_effect=__import__("configparser").NoOptionError("media", "paths"),
                ),
            ):
                self.assertEqual([home], common._find_media_roots())

    def test_get_media_roots_caches(self):
        with patch.object(common, "_find_media_roots", return_value=["/media"]) as finder:
            self.assertEqual(["/media"], common.get_media_roots())
            self.assertEqual(["/media"], common.get_media_roots())
        self.assertEqual(1, finder.call_count)

    def test_get_media_paths_variants(self):
        with tempfile.TemporaryDirectory() as root:
            sub = os.path.join(root, "Shows")
            os.makedirs(sub)
            with (
                patch.object(common.config, "get_global_config_option", return_value="Shows"),
                patch.object(common, "get_media_roots", return_value=[root]),
            ):
                self.assertEqual([sub], common.get_media_paths())
                self.assertEqual([sub], common.get_media_paths(root, "Shows"))
                self.assertEqual([], common.get_media_paths([root], ["Missing"]))
                self.assertEqual([sub], common.get_media_paths([root], [sub]))


class MiscTest(unittest.TestCase):
    def test_get_media_file_relative_to_root(self):
        self.assertEqual(("a/b.mkv", "/media/"), common.get_media_file_relative_to_root("/media/a/b.mkv", ["/media"]))
        self.assertEqual(("/a/b.mkv", "/"), common.get_media_file_relative_to_root("/a/b.mkv", []))
        self.assertEqual(("/x.mkv", "/"), common.get_media_file_relative_to_root("/x.mkv", ["/media"]))

    def test_fatal_exits_255(self):
        with self.assertRaises(SystemExit) as ctx:
            common.fatal("boom")
        self.assertEqual(255, ctx.exception.code)

    def test_exception_hook_keyboard_interrupt(self):
        with self.assertRaises(SystemExit) as ctx:
            common.exception_hook(KeyboardInterrupt, KeyboardInterrupt(), None)
        self.assertEqual(130, ctx.exception.code)

    def test_exception_hook_called_process_error_and_other(self):
        err = subprocess.CalledProcessError(1, "cmd", output=b"out", stderr=b"err")
        with self.assertRaises(SystemExit) as ctx:
            common.exception_hook(subprocess.CalledProcessError, err, None)
        self.assertEqual(255, ctx.exception.code)
        with self.assertRaises(SystemExit):
            common.exception_hook(ValueError, ValueError("bad"), None)

    def test_finish_removes_tempfiles(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "temp")
            with open(path, "w") as f:
                f.write("x")
            common.TEMPFILENAMES[:] = [path, os.path.join(root, "missing")]
            common.finish()
            self.assertFalse(os.path.exists(path))
            self.assertEqual([], common.TEMPFILENAMES)

    def test_get_plex_url(self):
        with patch.object(common.config, "get_global_config_option", return_value="http://plex") as getter:
            self.assertEqual("http://plex", common.get_plex_url())
        getter.assert_called_once_with("plex", "url", fallback=None)


class KeyframeTest(unittest.TestCase):
    def test_load_keyframes(self):
        ffprobe = Mock(version=5.0, check_output=Mock(return_value="0.0\n10.0\n20.0\n\n30.0\n"))
        with patch.object(common.tools, "ffprobe", ffprobe):
            self.assertEqual([0.0, 10.0, 20.0, 30.0], common.load_keyframes_by_seconds("x.mkv"))

    def test_load_keyframes_version_4_and_empty(self):
        ffprobe = Mock(version=4.0, check_output=Mock(return_value="5.0\n"))
        with patch.object(common.tools, "ffprobe", ffprobe):
            self.assertEqual([5.0], common.load_keyframes_by_seconds("x.mkv"))
            self.assertTrue(any("pkt_pts_time" in arg for arg in ffprobe.check_output.call_args.args[0]))
        ffprobe = Mock(version=6.0, check_output=Mock(return_value=""))
        with patch.object(common.tools, "ffprobe", ffprobe):
            with self.assertRaises(ChildProcessError):
                common.load_keyframes_by_seconds("x.mkv")

    def test_find_desired_keyframe_preferences(self):
        keys = [0.0, 10.0, 20.0, 30.0]
        self.assertEqual(10.0, common.find_desired_keyframe(keys, 12.0))
        self.assertEqual(20.0, common.find_desired_keyframe(keys, 12.0, common.KeyframeSearchPreference.AFTER))
        self.assertEqual(10.0, common.find_desired_keyframe(keys, 12.0, common.KeyframeSearchPreference.BEFORE))
        self.assertEqual(20.0, common.find_desired_keyframe(keys, 20.0))
        self.assertEqual(5.0, common.find_desired_keyframe([], 5.0))
        self.assertEqual(7.0, common.find_desired_keyframe([7.0], 1.0))
        self.assertEqual(10.0, common.find_desired_keyframe([0.0, 10.0], 9.0, common.KeyframeSearchPreference.AFTER))
        self.assertEqual(0.0, common.find_desired_keyframe([0.0, 10.0], 1.0, common.KeyframeSearchPreference.BEFORE))
        self.assertEqual(0.0, common.find_desired_keyframe([0.0, 10.0], 4.0))


class InputInfoTest(unittest.TestCase):
    def test_find_input_info_success_and_error(self):
        info = _info([_video_stream()])
        with patch.object(common.tools.ffprobe, "check_output", return_value=json.dumps(info)):
            self.assertEqual(info, common.find_input_info("x.mkv"))
        with patch.object(
            common.tools.ffprobe, "check_output", side_effect=subprocess.CalledProcessError(1, "ffprobe")
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                common.find_input_info("x.mkv")
            self.assertEqual({}, common.find_input_info("x.mkv", raise_errors=False))

    def test_fix_closed_caption_report(self):
        info = _info([_video_stream()])
        with patch.object(common.tools.ffprobe, "check_output", return_value="Closed Captions present"):
            common.fix_closed_caption_report(info, "x.mkv")
        self.assertEqual(1, info[constants.K_STREAMS][0]["closed_captions"])
        info = _info([_video_stream()])
        with patch.object(common.tools.ffprobe, "check_output", return_value="nothing"):
            common.fix_closed_caption_report(info, "x.mkv")
        self.assertNotIn("closed_captions", info[constants.K_STREAMS][0])

    def test_video_dimensions(self):
        self.assertEqual(1080, common.get_video_height(_info([_video_stream()])))
        self.assertEqual(1920, common.get_video_width(_info([_video_stream()])))
        self.assertEqual((1920, 1080), common.get_video_width_height(_info([_video_stream()])))
        self.assertEqual(10, common.get_video_depth(_info([_video_stream()])))
        self.assertEqual("30000/1001", common.get_frame_rate(_info([_video_stream()])))
        self.assertEqual(480, common.get_video_height({"height": "sd"}))
        self.assertEqual(2160, common.get_video_height({"height": "4k"}))
        self.assertEqual(4320, common.get_video_height({"height": "8k"}))
        self.assertIsNone(common.get_video_height({"height": 0}))
        self.assertIsNone(common.get_video_width({"width": 0}))
        self.assertIsNone(common.get_video_width_height({"width": 1920, "height": 0}))
        self.assertIsNone(common.get_video_depth({"profile": ""}))
        self.assertEqual(8, common.get_video_depth({"profile": "Main"}))
        self.assertIsNone(common.get_frame_rate({"avg_frame_rate": ""}))


class StreamSelectionTest(unittest.TestCase):
    def test_find_streams_by_codec_and_language_fallbacks(self):
        eng = _audio_stream(tags={"language": "eng"})
        fra = _audio_stream(tags={"language": "fra"})
        unlang = _audio_stream(tags={})
        info = _info([eng, fra, unlang])
        self.assertEqual([eng], common.find_streams_by_codec_and_language(info, "audio", None, "eng"))
        self.assertEqual([unlang], common.find_streams_by_codec_and_language(info, "audio", None, "deu"))
        self.assertEqual([unlang], common.find_streams_by_codec_and_language(info, "audio", None, "spa"))
        self.assertEqual([], common.find_streams_by_codec_and_language(info, "video", None, "eng"))

    def test_find_original_and_filtered_streams(self):
        orig = _audio_stream(tags={constants.K_STREAM_TITLE: constants.TITLE_ORIGINAL, "language": "eng"})
        filt = _audio_stream(tags={constants.K_STREAM_TITLE: constants.TITLE_FILTERED, "language": "eng"})
        forced = _audio_stream(tags={constants.K_STREAM_TITLE: constants.TITLE_FILTERED_FORCED, "language": "eng"})
        words = _audio_stream(tags={constants.K_STREAM_TITLE: constants.TITLE_WORDS, "language": "eng"})
        info = _info([orig, filt, forced, words])
        self.assertEqual((orig, filt, forced, words), common.find_original_and_filtered_streams(info, "audio"))
        info = _info([filt, forced])
        self.assertEqual((None, filt, forced, None), common.find_original_and_filtered_streams(info, "audio"))
        plain = _audio_stream(tags={"language": "eng"})
        self.assertEqual((plain, None, None, None), common.find_original_and_filtered_streams(_info([plain]), "audio"))

    def test_stream_predicates(self):
        self.assertTrue(common.is_video_stream(_video_stream()))
        self.assertFalse(common.is_video_stream(_video_stream(**{"avg_frame_rate": "0/0"})))
        self.assertFalse(common.is_video_stream(_video_stream(disposition={"attached_pic": 1})))
        self.assertTrue(common.is_audio_stream(_audio_stream()))
        self.assertFalse(common.is_audio_stream(_video_stream()))
        self.assertFalse(common.is_subtitle_text_stream(None))
        self.assertTrue(
            common.is_subtitle_text_stream({constants.K_CODEC_TYPE: "subtitle", constants.K_CODEC_NAME: "ass"})
        )
        self.assertFalse(
            common.is_subtitle_text_stream({constants.K_CODEC_TYPE: "subtitle", constants.K_CODEC_NAME: "dvd_subtitle"})
        )

    def test_find_video_stream_prefers_english(self):
        fra = _video_stream(tags={"language": "fra"})
        eng = _video_stream(tags={"language": "eng"})
        self.assertIs(eng, common.find_video_stream(_info([fra, eng])))
        self.assertIsNone(common.find_video_stream(_info([])))

    def test_find_audio_streams_filter_pair_and_bitrate(self):
        orig = _audio_stream(tags={constants.K_STREAM_TITLE: constants.TITLE_ORIGINAL})
        filt = _audio_stream(tags={constants.K_STREAM_TITLE: constants.TITLE_FILTERED})
        self.assertEqual([orig, filt], common.find_audio_streams(_info([orig, filt])))
        low = _audio_stream(**{constants.K_BIT_RATE: "64000"})
        high = _audio_stream(**{constants.K_BIT_RATE: "64001"})
        self.assertEqual([high], common.find_audio_streams(_info([low, high])))
        single = _audio_stream()
        self.assertEqual([single], common.find_audio_streams(_info([single])))

    def test_find_audio_streams_channels_and_default(self):
        two_ch = _audio_stream(channels=2)
        six_ch = _audio_stream(channels=6)
        del two_ch[constants.K_BIT_RATE], six_ch[constants.K_BIT_RATE]
        self.assertEqual([six_ch], common.find_audio_streams(_info([two_ch, six_ch])))
        plain = _audio_stream()
        default = _audio_stream(disposition={"default": 1})
        del (
            plain[constants.K_BIT_RATE],
            plain[constants.K_CHANNELS],
            default[constants.K_BIT_RATE],
            default[constants.K_CHANNELS],
        )
        self.assertEqual([default], common.find_audio_streams(_info([plain, default])))

    def test_find_attached_pic_and_sort_streams(self):
        pic = {constants.K_CODEC_TYPE: "video", "disposition": {"attached_pic": 1}}
        video = _video_stream()
        audio = _audio_stream()
        sub = {constants.K_CODEC_TYPE: "subtitle", "tags": {"MIMETYPE": "image/png"}}
        info = _info([pic, video, audio, sub])
        self.assertEqual([pic, sub], common.find_attached_pic_stream(info))
        self.assertEqual([video, audio, sub, pic], common.sort_streams([audio, pic, sub, video]))

    def test_english_streams(self):
        eng = _audio_stream(tags={"language": "eng"})
        self.assertEqual([eng], common.find_english_streams([eng, _audio_stream(tags={"language": "fra"})]))
        self.assertEqual([], common.find_english_streams([{"no_tags": True}]))

    def test_has_stream_with_language(self):
        self.assertTrue(common.has_stream_with_language(_info([_audio_stream()]), "audio", None, "eng"))
        self.assertFalse(common.has_stream_with_language(_info([_audio_stream()]), "audio", None, "fra"))


class CodecTest(unittest.TestCase):
    def test_resolve_human_codec(self):
        self.assertIsNone(common.resolve_human_codec(None))
        self.assertEqual("h265", common.resolve_human_codec("HEVC"))
        self.assertEqual("h264", common.resolve_human_codec(" AVC "))
        self.assertEqual("h266", common.resolve_human_codec("vvc"))
        self.assertEqual("opus", common.resolve_human_codec("Opus"))

    def test_resolve_codec_list_and_scalar(self):
        with patch.object(common, "is_codec_available", return_value=True):
            self.assertEqual("h264", common.resolve_video_codec(["h264", "h265"], video_info=_video_stream()))
            self.assertEqual("h264", common.resolve_video_codec(["h264", "h265"]))
            self.assertEqual("opus", common.resolve_audio_codec("opus"))
        with patch.object(common, "is_codec_available", return_value=False):
            with self.assertRaises(RuntimeError):
                common.resolve_video_codec(["h264"])

    def test_resolve_defaults_and_hw(self):
        with patch.object(common.hwaccel, "has_hw_codec", return_value=True):
            self.assertEqual("h265", common.resolve_video_codec(None, target_height=1080))
            self.assertEqual("h264", common.resolve_video_codec(None, target_height=720))
        self.assertEqual("opus", common.resolve_audio_codec(None))

    def test_is_codec_available(self):
        with (
            patch.object(common.hwaccel, "require_hw_codec", return_value=True),
            patch.object(common.hwaccel, "has_hw_codec", return_value=False),
        ):
            self.assertFalse(common.is_codec_available("h265"))
        with patch.object(common.hwaccel, "require_hw_codec", return_value=False):
            self.assertTrue(common.is_codec_available("h264"))

    def test_recommended_video_quality(self):
        self.assertEqual((23, 600, 28), common.recommended_video_quality(480, "h264", None))
        self.assertEqual((28, 440, 28), common.recommended_video_quality(480, "h265", None))
        self.assertEqual((23, 1200, 28), common.recommended_video_quality(720, "h264", None))
        self.assertEqual((28, 700, 28), common.recommended_video_quality(720, "h265", None))
        self.assertEqual((31, 1100, 30), common.recommended_video_quality(1080, "h264", None))
        self.assertEqual((28, 1200, 30), common.recommended_video_quality(1080, "h265", None))
        self.assertEqual((31, 2500, 30), common.recommended_video_quality(2160, "h264", None))
        self.assertEqual((28, 1700, 30), common.recommended_video_quality(2160, "h265", None))

    def test_fps_video_filter(self):
        self.assertIsNone(common.fps_video_filter(None))
        self.assertEqual("minterpolate=fps=25:mi_mode=blend", common.fps_video_filter(25))


class TitleTest(unittest.TestCase):
    def test_media_titles(self):
        self.assertIsNone(common.get_media_title_from_tags(None))
        self.assertEqual(
            "My Show", common.get_media_title_from_tags(_info([], tags={constants.K_MEDIA_TITLE: "My Show"}))
        )
        self.assertIsNone(common.get_media_title_from_tags(_info([])))
        info = _info([])
        self.assertEqual("Show", common.get_media_title_from_filename(info))
        self.assertIsNone(common.get_media_title_from_filename(None))
        info[constants.K_FORMAT]["filename"] = ""
        self.assertIsNone(common.get_media_title_from_filename(info))

    def test_should_replace_media_title(self):
        self.assertFalse(common.should_replace_media_title({}))
        info = _info([], tags={})
        info[constants.K_FORMAT]["filename"] = "/media/My_Show_(2020).mkv"
        self.assertTrue(common.should_replace_media_title(info))
        info[constants.K_FORMAT]["tags"] = {constants.K_MEDIA_TITLE: "My Show 2020"}
        self.assertTrue(common.should_replace_media_title(info))
        info[constants.K_FORMAT]["tags"] = {constants.K_MEDIA_TITLE: "My Show (2020)"}
        self.assertFalse(common.should_replace_media_title(info))
        info[constants.K_FORMAT]["tags"] = {constants.K_MEDIA_TITLE: "My_Show"}
        self.assertTrue(common.should_replace_media_title(info))


class DurationTest(unittest.TestCase):
    def test_round_duration(self):
        self.assertEqual(0, common.round_duration(300))
        self.assertEqual(1800, common.round_duration(1200))
        self.assertEqual(3600, common.round_duration(3000))

    def test_episode_info(self):
        info = _info([], duration="5400")
        info[constants.K_FORMAT]["filename"] = "/media/Show E01-E03.mkv"
        self.assertEqual((3, 1800.0, 5400.0), common.episode_info(info))
        self.assertEqual(1800, common.round_episode_duration(info))
        info[constants.K_FORMAT]["filename"] = "/media/Show.mkv"
        self.assertEqual((1, 5400.0, 5400.0), common.episode_info(info))

    def test_get_common_episode_duration(self):
        self.assertIsNone(common.get_common_episode_duration([]))
        infos = []
        for duration in ("1800", "1800", "3600"):
            info = _info([], duration=duration)
            info[constants.K_FORMAT]["filename"] = "/media/Show.mkv"
            infos.append(info)
        self.assertEqual(1800, common.get_common_episode_duration(infos))

    def test_is_truthy(self):
        self.assertFalse(common.is_truthy(None))
        for value in ("true", "T", "yes", "Y", "1"):
            self.assertTrue(common.is_truthy(value))
        self.assertFalse(common.is_truthy("false"))
        self.assertFalse(common.is_truthy(0))

    def test_is_from_dvr_and_ripped(self):
        self.assertFalse(common.is_from_dvr(_info([], tags={constants.K_COMSKIP_SKIP: "true"})))
        commercial = [{"start_time": "10", "end_time": "20", "tags": {"title": "Commercial"}}]
        self.assertTrue(common.is_from_dvr(_info([], chapters=commercial)))
        plain = [{"start_time": "10", "end_time": "20", "tags": {"title": "Intro"}}]
        self.assertFalse(common.is_from_dvr(_info([], chapters=plain)))
        self.assertTrue(common.is_from_dvr(_info([], duration="1800")))
        self.assertFalse(common.is_from_dvr(_info([], duration="900")))
        self.assertTrue(common.is_ripped_from_media(_info([], tags={"encoder": "MakeMKV"})))
        self.assertFalse(common.is_ripped_from_media(_info([])))
        self.assertFalse(common.is_ripped_from_media(None))

    def test_has_chapters_from_source_media(self):
        plain = [{"start_time": "10", "end_time": "20", "tags": {"title": "Intro"}}]
        self.assertEqual((True, []), common.has_chapters_from_source_media(_info([], chapters=plain)))
        commercial = [{"start_time": "10", "end_time": "20", "tags": {"title": "Commercial break"}}]
        self.assertEqual((False, commercial), common.has_chapters_from_source_media(_info([], chapters=commercial)))
        self.assertEqual((False, []), common.has_chapters_from_source_media(_info([], chapters=[])))


class MiscHelpersTest(unittest.TestCase):
    def test_s_to_ts_and_ms(self):
        self.assertEqual("00:01:02.500", common.s_to_ts(62.5))
        self.assertEqual("00:00:01.500", common.ms_to_ts(1500))

    def test_write_mkv_tags(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "tags.xml")
            common.write_mkv_tags({"title": "Show", "year": "2020"}, path)
            import xml.etree.ElementTree as ET

            root_el = ET.parse(path).getroot()
            names = [el.text for el in root_el.iter("Name")]
            self.assertEqual(["title", "year"], names)

    def test_filepath_helpers(self):
        self.assertTrue(common.filepath_is_mkv("/media/Show.mkv"))
        self.assertFalse(common.filepath_is_mkv("/media/.hidden.mkv"))
        self.assertFalse(common.filepath_is_mkv("/media/Show.mp4"))
        self.assertEqual(["A.mkv"], list(common.filter_for_mkv(["A.mkv", "B.mp4"])))
        self.assertEqual([["a", "b"], ["c", "d"]], common.split_every(2, ["a", "b", "c", "d"]))
        self.assertIsNone(common.remove_extension(None))
        self.assertEqual("/media/Show", common.remove_extension("/media/Show.mkv"))
        self.assertIsNone(common.replace_extension(None, "edl"))
        self.assertEqual("/media/Show.edl", common.replace_extension("/media/Show.mkv", "edl"))
        self.assertEqual("0:00:01.500000", common.seconds_to_timespec(1.5))
        self.assertEqual("-0:00:01.500000", common.seconds_to_timespec(-1.5))

    def test_edl_for_video(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "Show.mkv")
            self.assertEqual(os.path.join(root, "Show.edl"), common.edl_for_video(video))
            with open(os.path.join(root, "Show.bak.edl"), "w") as f:
                f.write("x")
            self.assertEqual(os.path.join(root, "Show.bak.edl"), common.edl_for_video(video))
            with open(os.path.join(root, "Show.edl"), "w") as f:
                f.write("x")
            self.assertEqual(os.path.join(root, "Show.edl"), common.edl_for_video(video))

    def test_return_code_reducer_and_error_dump(self):
        reducer = common.ReturnCodeReducer()
        self.assertEqual(0, reducer.code())
        reducer.callback(0)
        reducer.callback(3)
        reducer.callback(5)
        self.assertEqual(3, reducer.code())
        reducer.set_code(9)
        self.assertEqual(9, reducer.code())
        with self.assertLogs("common", level="ERROR"):
            common.error_callback_dump(KeyboardInterrupt())
            common.error_callback_dump(StopIteration("done"))
            common.error_callback_dump(subprocess.CalledProcessError(1, "cmd", output=b"o", stderr=b"e"))
            common.error_callback_dump(ValueError("bad"))

    def test_frame_rate_helpers(self):
        self.assertIsNone(common.frame_rate_from_s(None))
        self.assertEqual(25.0, common.frame_rate_from_s("25p"))
        self.assertEqual(25.0, common.frame_rate_from_s("pal"))
        self.assertIsNone(common.frame_rate_from_s("weird"))
        self.assertFalse(common.should_adjust_frame_rate(None, "25"))
        self.assertFalse(common.should_adjust_frame_rate("25", "25"))
        self.assertTrue(common.should_adjust_frame_rate("25", "40"))
        self.assertTrue(common.should_adjust_frame_rate(25, "40"))
        self.assertFalse(common.should_adjust_frame_rate("0/0", "25"))

    def test_is_file_in_hidden_dir(self):
        self.assertTrue(common.is_file_in_hidden_dir(".hidden/file.mkv"))
        self.assertTrue(common.is_file_in_hidden_dir("/media/.hidden/file.mkv"))
        self.assertFalse(common.is_file_in_hidden_dir("/media/file.mkv"))

    def test_core_count_and_processing_gates(self):
        self.assertGreaterEqual(common.core_count(), 1)
        with patch.object(common.os, "getloadavg", return_value=(9.0, 0, 0)):
            self.assertTrue(common.should_stop_processing())
            self.assertFalse(common.should_start_processing())
        with (
            patch.object(common.os, "getloadavg", return_value=(1.0, 0, 0)),
            patch.object(common.psutil, "sensors_battery", return_value=None),
        ):
            self.assertFalse(common.should_stop_processing())
            self.assertTrue(common.should_start_processing())
        battery = Mock(power_plugged=False)
        with (
            patch.object(common.os, "getloadavg", return_value=(1.0, 0, 0)),
            patch.object(common.psutil, "sensors_battery", return_value=battery),
        ):
            self.assertTrue(common.should_stop_processing())
            self.assertFalse(common.should_start_processing())

    def test_check_already_running(self):
        me = Mock()
        me.pid = 123
        me.cmdline.return_value = ["python3", "other.py"]
        other = Mock()
        other.pid = 456
        other.cmdline.return_value = ["python3", "mytool.py"]
        with (
            patch.dict(sys.modules, {}),
            patch.object(common, "psutil") as psutil,
            patch.object(common.sys, "argv", ["mytool.py"]),
        ):
            psutil.process_iter.return_value = [me, other]
            self.assertTrue(common.check_already_running(quiet=True))
            psutil.process_iter.return_value = [me]
            self.assertFalse(common.check_already_running())

    def test_setup_logging_and_debugging(self):
        with patch.object(common.signal, "signal") as sig:
            common.setup_debugging()
        self.assertEqual(2, sig.call_count)
        common.setup_logging(logging.ERROR)

    def test_setup_cli(self):
        with (
            patch.object(common, "pre_flight_check"),
            patch.object(common, "setup_logging"),
            patch.object(common, "setup_debugging"),
            patch.object(common.progress, "start_compute_gauges") as gauges,
        ):
            common.setup_cli()
            gauges.assert_called_once_with()
            common.setup_cli(start_gauges=False)
            self.assertEqual(1, gauges.call_count)


class FileGenerationTest(unittest.TestCase):
    def test_generate_video_files_special_case_and_walk(self):
        with tempfile.TemporaryDirectory() as root:
            input_file = os.path.join(root, "Show.mkv")
            output_file = os.path.join(root, "Show.edl")
            open(input_file, "w").close()
            self.assertEqual([(input_file, output_file)], list(common.generate_video_files([input_file, output_file])))
            sub = os.path.join(root, "sub")
            os.makedirs(sub)
            open(os.path.join(sub, "A.mkv"), "w").close()
            open(os.path.join(sub, "B.txt"), "w").close()
            open(os.path.join(sub, ".hidden.mkv"), "w").close()
            results = list(common.generate_video_files([sub]))
            self.assertEqual([(os.path.join(sub, "A.mkv"), os.path.join(sub, "A.mkv"))], results)

    def test_generate_video_files_missing_and_video_probe(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                list(common.generate_video_files([os.path.join(root, "missing")], fail_on_missing=True))
            video = os.path.join(root, "clip.avi")
            with open(video, "w") as f:
                f.write("x")
            info = {
                "streams": [
                    {constants.K_CODEC_TYPE: constants.CODEC_VIDEO},
                    {constants.K_CODEC_TYPE: constants.CODEC_AUDIO},
                ]
            }
            with patch.object(common.tools.ffprobe, "check_output", return_value=json.dumps(info)):
                self.assertEqual([(video, video)], list(common.generate_video_files([video], suffix=None)))

    def test_filter_video_files(self):
        with patch.object(common, "is_video_file", return_value=True):
            self.assertEqual(
                ["/root/A.avi", "/root/B.mkv"],
                common.filter_video_files("/root", ["A.avi", "B.mkv", ".hidden.mkv"], suffix=None),
            )
        self.assertEqual(["/root/B.mkv"], common.filter_video_files("/root", ["A.txt", "B.mkv"]))

    def test_is_video_file(self):
        self.assertFalse(common.is_video_file("/media/._Show.mkv"))
        self.assertTrue(common.is_video_file("/media/Show.mp4"))
        info = {"streams": [{constants.K_CODEC_TYPE: "video"}, {constants.K_CODEC_TYPE: "audio"}]}
        with patch.object(common.tools.ffprobe, "check_output", return_value=json.dumps(info)):
            self.assertTrue(common.is_video_file("/media/Show.avi"))
        info = {"streams": [{constants.K_CODEC_TYPE: "video"}]}
        with patch.object(common.tools.ffprobe, "check_output", return_value=json.dumps(info)):
            self.assertFalse(common.is_video_file("/media/Show.avi"))
        with patch.object(
            common.tools.ffprobe, "check_output", side_effect=subprocess.CalledProcessError(1, "ffprobe")
        ):
            self.assertFalse(common.is_video_file("/media/Show.avi"))

    def test_assert_not_transcoding(self):
        with tempfile.TemporaryDirectory() as root:
            target = os.path.join(root, "Show.mkv")
            common.TEMPFILENAMES.append(os.path.join(root, ".~Show.transcoded.mkv"))
            with open(os.path.join(root, ".~Show.transcoded.mkv"), "w") as f:
                f.write("x")
            self.assertEqual(255, common.assert_not_transcoding(target, exit=False))
            self.assertNotIn(os.path.join(root, ".~Show.transcoded.mkv"), common.TEMPFILENAMES)
            with self.assertRaises(SystemExit):
                common.assert_not_transcoding(target)
            with open(os.path.join(root, ".~Show.transcoded.mkv"), "w") as f:
                f.write("x")
            old = 10**9
            os.utime(os.path.join(root, ".~Show.transcoded.mkv"), (old, old))
            self.assertEqual(0, common.assert_not_transcoding(target))
            self.assertFalse(os.path.exists(os.path.join(root, ".~Show.transcoded.mkv")))


class CliWrapperTest(unittest.TestCase):
    def setUp(self):
        common._CLI_WRAPPED = False

    def tearDown(self):
        common._CLI_WRAPPED = False

    def test_cli_wrapper_non_tty_runs_func(self):
        with (
            patch.object(sys.stdout, "isatty", return_value=False),
            patch.object(common, "setup_cli"),
            patch.object(common.sys, "exit", side_effect=SystemExit) as exit_mock,
            patch.object(common.procprofile, "memory_monitor_start"),
            patch.object(common.procprofile, "memory_monitor_stop"),
        ):
            with self.assertRaises(SystemExit):
                common.cli_wrapper(lambda args: 7, ["--no-curses", "file"])
        exit_mock.assert_called_once_with(7)

    def test_cli_wrapper_reentry(self):
        common._CLI_WRAPPED = True
        self.assertEqual(5, common.cli_wrapper(lambda: 5))

    def test_cli_wrapper_uses_curses_when_tty(self):
        with (
            patch.object(sys.stdout, "isatty", return_value=True),
            patch.object(common, "terminalui_wrapper", return_value=11),
            patch.object(common.sys, "exit", side_effect=SystemExit) as exit_mock,
        ):
            with self.assertRaises(SystemExit):
                common.cli_wrapper(lambda args: 0)
        exit_mock.assert_called_once_with(11)


class MiscPoolTest(unittest.TestCase):
    def test_pool_join_with_timeout(self):
        pool = Mock()
        common.pool_join_with_timeout(pool)
        pool.join.assert_called_once_with()

    def test_pool_apply_wrapper(self):
        queue = Mock()
        wrapper = common.PoolApplyWrapper(lambda x: x * 2)
        wrapper.progress_queue = queue
        with (
            patch.object(common.progress, "setup_subprocess_progress"),
            patch.object(common, "StreamCapturingLogger", return_value=Mock()),
            patch.object(common.procprofile, "memory_monitor_start"),
            patch.object(common.procprofile, "memory_monitor_stop"),
        ):
            self.assertEqual(6, wrapper(3))
        self.assertIsInstance(common.pool_apply_wrapper(lambda: None), common.PoolApplyWrapper)

    def test_dumpstacks(self):
        stdout_err = io.StringIO()
        with (
            patch.object(sys, "stderr", stdout_err),
            patch.object(common.threading, "enumerate", return_value=[]),
            patch.object(common.sys, "_current_frames", return_value={}),
        ):
            common.dumpstacks(signal.SIGQUIT, None)
        self.assertTrue(stdout_err.getvalue().startswith("\n"))


class GetArgumentsFromConfigTest(unittest.TestCase):
    def test_reads_first_config_in_path_tree(self):
        with tempfile.TemporaryDirectory() as root:
            sub = os.path.join(root, "sub")
            os.makedirs(sub)
            media = os.path.join(sub, "Show.mkv")
            open(media, "w").close()
            with open(os.path.join(root, ".tool.args"), "w") as f:
                f.write("# comment\n\n--flag\nvalue\n")
            with patch.dict(os.environ, {"HOME": root}):
                self.assertEqual(["--flag", "value"], common.get_arguments_from_config([media], ".tool.args"))

    def test_reads_home_and_etc_fallbacks(self):
        with tempfile.TemporaryDirectory() as home:
            with open(os.path.join(home, "tool.args"), "w") as f:
                f.write("--home\n")
            with patch.dict(os.environ, {"HOME": home}):
                self.assertEqual(["--home"], common.get_arguments_from_config([], "tool.args"))

    def test_no_config_returns_empty(self):
        with tempfile.TemporaryDirectory() as home:
            with patch.dict(os.environ, {"HOME": home}):
                self.assertEqual([], common.get_arguments_from_config([], "missing-xyz.args"))


class MapOpusAudioStreamTest(unittest.TestCase):
    def _audio(self, **overrides):
        info = {
            constants.K_STREAM_INDEX: 1,
            constants.K_CHANNEL_LAYOUT: "stereo",
            constants.K_CHANNELS: 2,
            constants.K_BIT_RATE: "128000",
        }
        info.update(overrides)
        return info

    def test_basic_mapping_and_defaults(self):
        args = []
        with patch.object(common.hwaccel, "ffmpeg_sw_codec", return_value="libopus"):
            common.map_opus_audio_stream(args, self._audio(), 0, "a", mute_channels=common.config.MuteChannels.ALL)
        self.assertEqual(["-map", "0:1", "-c:a", "libopus", "-vbr:a", "on", "-mapping_family:a", "0"], args)

    def test_force_stereo_and_mono_mapping_family(self):
        args = []
        with patch.object(common.hwaccel, "ffmpeg_sw_codec", return_value="libopus"):
            common.map_opus_audio_stream(
                args,
                self._audio(channel_layout="mono", channels=1, **{constants.K_BIT_RATE: "32000"}),
                0,
                "a",
                force_stereo=True,
                mute_channels=common.config.MuteChannels.ALL,
            )
        self.assertIn("-ac:a", args)
        self.assertIn("2", args)
        self.assertIn("-b:a", args)
        self.assertEqual("32000", args[args.index("-b:a") + 1])
        self.assertEqual("0", args[args.index("-mapping_family:a") + 1])

    def test_channelmap_insertions(self):
        for layout, expected in (
            ("5.1(side)", "channelmap=channel_layout=5.1"),
            ("5.0(side)", "channelmap=channel_layout=5.0"),
            ("7.1(wide)", "channelmap=channel_layout=7.1"),
        ):
            args = []
            with patch.object(common.hwaccel, "ffmpeg_sw_codec", return_value="libopus"):
                common.map_opus_audio_stream(
                    args, self._audio(channel_layout=layout), 0, "a", mute_channels=common.config.MuteChannels.ALL
                )
            self.assertEqual(expected, args[args.index("-filter:a") + 1])

    def test_4_0_upmix_and_bitrate_cap(self):
        args = []
        with patch.object(common.hwaccel, "ffmpeg_sw_codec", return_value="libopus"):
            common.map_opus_audio_stream(
                args,
                self._audio(channel_layout="4.0", channels=4, **{constants.K_BIT_RATE: "64000"}),
                0,
                "a",
                mute_channels=common.config.MuteChannels.ALL,
            )
        self.assertIn("6", args[args.index("-ac:a") + 1])

    def test_voice_mute_with_layout(self):
        layout = common.tools.AudioLayout("stereo", ["FL", "FR"], ["FL", "FR"])
        args = []
        with (
            patch.object(common.tools, "get_audio_layout_by_name", return_value=layout),
            patch.object(common.hwaccel, "ffmpeg_sw_codec", return_value="libopus"),
        ):
            common.map_opus_audio_stream(
                args, self._audio(), 0, "a", audio_filters=["volume=0"], mute_channels=common.config.MuteChannels.VOICE
            )
        self.assertIn("-filter_complex", args)
        self.assertIn("[afiltered]", args)


if __name__ == "__main__":
    unittest.main()
