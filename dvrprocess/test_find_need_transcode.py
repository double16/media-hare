import importlib.util
import io
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from common import constants


def _load():
    spec = importlib.util.spec_from_file_location(
        "find_need_transcode", os.path.join(os.path.dirname(__file__), "find_need_transcode.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _info(codec="mpeg2video", audio_codec="ac3", height=1080, duration="3600"):
    return {
        constants.K_STREAMS: [
            {
                constants.K_CODEC_TYPE: "video",
                constants.K_CODEC_NAME: codec,
                "height": height,
                "avg_frame_rate": "25/1",
                "disposition": {},
            },
            {
                constants.K_CODEC_TYPE: "audio",
                constants.K_CODEC_NAME: audio_codec,
                "disposition": {},
            },
        ],
        constants.K_FORMAT: {"duration": duration, "tags": {"title": "Show"}},
    }


class FindNeedTranscodeTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_transcode_file_info_tags_property(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            info = self.mod.TranscodeFileInfo("Show.mkv", path, None, 1080, 3600)
            with patch.object(
                self.mod.tools.ffprobe, "check_output", return_value=json.dumps({"format": {"tags": {"title": "Show"}}})
            ):
                self.assertEqual({"title": "Show"}, info.tags)
            missing = self.mod.TranscodeFileInfo("x.mkv", os.path.join(root, "missing.mkv"), None, 1080, 3600)
            self.assertEqual({}, missing.tags)

    def test_os_walk_finds_codec_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            open(os.path.join(root, "Show.mkv"), "w").close()
            open(os.path.join(root, "notes.txt"), "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info()),
                patch.object(self.mod, "transcode_parse_args", return_value=([], {})),
            ):
                results = list(
                    self.mod._os_walk_media_generator(
                        [root],
                        desired_audio_codecs=["opus"],
                        desired_video_codecs=["h264"],
                        desired_subtitle_codecs=None,
                        max_resolution=None,
                        desired_frame_rate=None,
                    )
                )
            self.assertEqual(1, len(results))
            self.assertEqual("Show.mkv", results[0].file_name)
            self.assertEqual(1080, results[0].video_resolution)

    def test_os_walk_skips_matching_and_copy_preset(self):
        with tempfile.TemporaryDirectory() as root:
            open(os.path.join(root, "Show.mkv"), "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info(codec="h264", audio_codec="opus")),
                patch.object(self.mod, "transcode_parse_args", return_value=([], {})),
            ):
                self.assertEqual(
                    [],
                    list(self.mod._os_walk_media_generator([root], ["opus"], ["h264"], None, None, None)),
                )
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info()),
                patch.object(self.mod, "transcode_parse_args", return_value=([], {"preset": "copy"})),
            ):
                self.assertEqual(
                    [],
                    list(self.mod._os_walk_media_generator([root], ["opus"], ["h264"], None, None, None)),
                )

    def test_os_walk_max_resolution_and_missing_info(self):
        with tempfile.TemporaryDirectory() as root:
            open(os.path.join(root, "Show.mkv"), "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=_info()),
                patch.object(self.mod, "transcode_parse_args", return_value=([], {})),
            ):
                self.assertEqual(
                    [],
                    list(self.mod._os_walk_media_generator([root], ["opus"], ["h264"], None, 720, None)),
                )
            with patch.object(self.mod.common, "find_input_info", return_value={}):
                self.assertEqual(
                    [],
                    list(self.mod._os_walk_media_generator([root], ["opus"], ["h264"], None, None, None)),
                )

    def test_process_videos_yields_undesired_codec(self):
        with tempfile.TemporaryDirectory() as root:
            local = os.path.join(root, "Show.mkv")
            with open(local, "wb") as f:
                f.write(b"x" * 100)
            xml = (
                '<MediaContainer><Video type="movie" key="/library/metadata/1" title="Show" duration="3600000">'
                '<Media videoCodec="mpeg2video" audioCodec="ac3" videoResolution="1080" videoFrameRate="25">'
                f'<Part file="{root}/Show.mkv" size="100"/></Media></Video></MediaContainer>'
            )
            with (
                patch.object(self.mod.config, "get_global_config_option", return_value=""),
                patch.object(self.mod, "transcode_parse_args", return_value=([], {})),
            ):
                results = list(
                    self.mod._process_videos(["opus"], ["h264"], None, set(), [root], Mock(text=xml), None, None, "1")
                )
            self.assertEqual(1, len(results))
            self.assertEqual(local, results[0].host_file_path)
            self.assertEqual(60, results[0].runtime)

    def test_plex_host_name_to_local(self):
        with tempfile.TemporaryDirectory() as root:
            local = os.path.join(root, "media", "Show.mkv")
            os.makedirs(os.path.dirname(local))
            open(local, "w").close()
            with patch.object(self.mod.config, "get_global_config_option", return_value="media"):
                self.assertEqual(
                    (local, "media/Show.mkv"),
                    self.mod._plex_host_name_to_local("/host/media/Show.mkv", [root]),
                )
                self.assertEqual((None, None), self.mod._plex_host_name_to_local("/other/x.mkv", [root]))

    def test_generator_media_paths_and_no_plex(self):
        with patch.object(self.mod, "_os_walk_media_generator", return_value=iter([Mock()])) as walker:
            self.assertEqual(1, len(list(self.mod.need_transcode_generator(media_paths=["/media"]))))
        walker.assert_called_once()
        with self.assertRaises(Exception):
            list(self.mod.need_transcode_generator(plex_url=None, media_paths=None))

    def test_cli_plain_and_nagios(self):
        info = Mock(
            file_name="Show.mkv", host_file_path="/media/Show.mkv", video_resolution=1080, framerate=25.0, runtime=60
        )
        with (
            patch.object(self.mod.common, "get_plex_url", return_value="http://plex"),
            patch.object(self.mod, "need_transcode_generator", return_value=[info]),
            patch.object(self.mod.common, "get_media_roots", return_value=["/media"]),
        ):
            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                self.assertEqual(0, self.mod.find_need_transcode_cli(["-t", "\\n"]))
            self.assertEqual("/media/Show.mkv\n", stdout.getvalue())
            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                self.assertEqual(0, self.mod.find_need_transcode_cli(["--nagios"]))
            self.assertIn("TRANSCODE_PENDING OK", stdout.getvalue())

    def test_cli_nagios_thresholds(self):
        info = Mock(
            file_name="Show.mkv", host_file_path="/media/Show.mkv", video_resolution=1080, framerate=25.0, runtime=11000
        )
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=[info]),
            patch("sys.stdout", io.StringIO()),
        ):
            self.assertEqual(2, self.mod.find_need_transcode_cli(["--nagios"]))

    def test_cli_bad_option(self):
        with patch.object(self.mod, "usage"):
            self.assertEqual(2, self.mod.find_need_transcode_cli(["--bogus"]))

    def test_cli_all_options(self):
        with (
            patch.object(self.mod.common, "get_plex_url", return_value="http://plex"),
            patch.object(self.mod, "need_transcode_generator", return_value=[]) as gen,
            patch("sys.stdout", io.StringIO()),
        ):
            self.assertEqual(
                0,
                self.mod.find_need_transcode_cli(
                    [
                        "-u",
                        "http://x",
                        "-d",
                        "/media",
                        "-v",
                        "h264",
                        "-a",
                        "opus",
                        "-f",
                        "25",
                        "--maxres",
                        "720",
                        "-t",
                        "|",
                        "--verbose",
                    ]
                ),
            )
        kwargs = gen.call_args.kwargs
        self.assertEqual("http://x", kwargs["plex_url"])
        self.assertEqual(["h264"], kwargs["desired_video_codecs"])
        self.assertEqual(["opus"], kwargs["desired_audio_codecs"])
        self.assertEqual(720, kwargs["max_resolution"])
        self.assertEqual("25", kwargs["desired_frame_rate"])

    def test_cli_nagios_warning_threshold(self):
        info = Mock(
            file_name="Show.mkv", host_file_path="/media/Show.mkv", video_resolution=1080, framerate=25.0, runtime=3000
        )
        with (
            patch.object(self.mod, "need_transcode_generator", return_value=[info]),
            patch("sys.stdout", io.StringIO()),
        ):
            self.assertEqual(1, self.mod.find_need_transcode_cli(["--nagios"]))

    def test_generator_plex_path_dispatches_sections(self):
        sections = (
            '<MediaContainer><Directory type="movie" key="1" title="Movies"/>'
            '<Directory type="show" key="2" title="TV"/>'
            '<Directory type="show" key="3" title="DVR Shows"/></MediaContainer>'
        )
        responses = {
            "http://plex/library/sections": sections,
            "http://plex/library/sections/1/all": "<MediaContainer/>",
            "http://plex/library/sections/2/all": (
                '<MediaContainer><Directory type="show" key="/library/metadata/10/children" title="Show"/></MediaContainer>'
            ),
            "http://plex/library/metadata/10/allLeaves": "<MediaContainer/>",
        }
        with (
            patch.object(self.mod.requests, "get", side_effect=lambda url: Mock(text=responses[url])),
            patch.object(self.mod, "_process_videos", return_value=[]) as process,
        ):
            self.assertEqual(
                [], list(self.mod.need_transcode_generator(plex_url="http://plex", desired_video_codecs=["h264"]))
            )
        self.assertEqual(2, process.call_count)

    def test_process_videos_skips_missing_audio_and_size_mismatch(self):
        xml_no_audio = (
            '<MediaContainer><Video type="movie" key="/library/metadata/1" duration="3600000">'
            '<Media videoCodec="h264" videoResolution="720"><Part file="/host/media/Show.mkv" size="100"/></Media>'
            "</Video></MediaContainer>"
        )
        with patch.object(self.mod.config, "get_global_config_option", return_value="media"):
            self.assertEqual(
                [],
                list(
                    self.mod._process_videos(
                        ["opus"], ["h264"], None, set(), ["/media"], Mock(text=xml_no_audio), None, None, "1"
                    )
                ),
            )
        with tempfile.TemporaryDirectory() as root:
            local = os.path.join(root, "media", "Show.mkv")
            os.makedirs(os.path.dirname(local))
            with open(local, "wb") as f:
                f.write(b"x" * 50)
            xml = (
                '<MediaContainer><Video type="movie" key="/library/metadata/1" duration="3600000">'
                '<Media videoCodec="mpeg2video" audioCodec="ac3" videoResolution="sd" videoFrameRate="25">'
                '<Part file="/host/media/Show.mkv" size="999"/></Media></Video></MediaContainer>'
            )
            with patch.object(self.mod.config, "get_global_config_option", return_value="media"):
                self.assertEqual(
                    [],
                    list(
                        self.mod._process_videos(
                            ["opus"], ["h264"], None, set(), [root], Mock(text=xml), None, None, "1"
                        )
                    ),
                )

    def test_process_videos_subtitle_codec_handling(self):
        with tempfile.TemporaryDirectory() as root:
            local = os.path.join(root, "media", "Show.mkv")
            os.makedirs(os.path.dirname(local))
            with open(local, "wb") as f:
                f.write(b"x" * 100)
            xml = (
                '<MediaContainer><Video type="episode" key="/library/metadata/9" duration="3600000">'
                '<Media videoCodec="h264" audioCodec="opus" videoResolution="1080" videoFrameRate="25">'
                '<Part file="/host/media/Show.mkv" size="100">'
                '<Stream streamType="3" codec="ass"/></Part></Media></Video></MediaContainer>'
            )
            with (
                patch.object(self.mod.config, "get_global_config_option", return_value="media"),
                patch.object(self.mod, "transcode_parse_args", return_value=([], {})),
            ):
                self.assertEqual(
                    1,
                    len(
                        list(
                            self.mod._process_videos(
                                ["opus"], ["h264"], ["srt"], set(), [root], Mock(text=xml), None, None, "1"
                            )
                        )
                    ),
                )
                results = list(
                    self.mod._process_videos(
                        ["opus"], ["h264"], ["ass"], set(), [root], Mock(text=xml), None, None, "1"
                    )
                )
            self.assertEqual([], results)

    def test_os_walk_subtitle_branches(self):
        with tempfile.TemporaryDirectory() as root:
            open(os.path.join(root, "Show.mkv"), "w").close()
            subtitle_info = _info()
            subtitle_info[constants.K_STREAMS].append(
                {constants.K_CODEC_TYPE: "subtitle", constants.K_CODEC_NAME: "dvd_subtitle"}
            )
            with (
                patch.object(self.mod.common, "find_input_info", return_value=subtitle_info),
                patch.object(self.mod, "transcode_parse_args", return_value=([], {})),
            ):
                results = list(self.mod._os_walk_media_generator([root], ["opus"], ["h264"], ["ass"], None, None))
            self.assertEqual(1, len(results))


if __name__ == "__main__":
    unittest.main()
