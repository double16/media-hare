import importlib.util
import io
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from pysrt import SubRipItem, SubRipTime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load():
    spec = importlib.util.spec_from_file_location(
        "audio_transcribe", os.path.join(os.path.dirname(__file__), "audio_transcribe.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AudioTranscribeTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()
        self.mod.WHISPER_MODELS.clear()

    def test_compute_file_paths(self):
        words, text = self.mod.compute_file_paths("/media/Show.mkv")
        self.assertTrue(words.endswith("-words.srt"))
        self.assertTrue(text.endswith(".srt"))
        self.assertIn("-16000-1", words)
        words, text = self.mod.compute_file_paths("/media/Show.mkv", duration="00:10:00", buffer_size=100)
        self.assertIn("00:10:00-16000-1-100", words)
        words, text = self.mod.compute_file_paths("/media/Show.mkv", words_path="w.srt", text_path="t.srt")
        self.assertEqual(("w.srt", "t.srt"), (words, text))

    def test_clean_srt_text(self):
        self.assertEqual("Hello world", self.mod.clean_srt_text("<i>Hello</i>   {tag} [x] world"))
        self.assertEqual("", self.mod.clean_srt_text(""))

    def test_read_text_from_srt_filters_by_duration(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "out.srt")
            with open(path, "w") as f:
                f.write("1\n00:00:01,000 --> 00:00:02,000\nHello there\n\n" "2\n00:00:05,000 --> 00:00:06,000\nLater\n")
            self.assertEqual("Hello there", self.mod.read_text_from_srt(path, 3.0))
            self.assertEqual("Hello there Later", self.mod.read_text_from_srt(path, 10.0))

    def test_read_text_from_mkv(self):
        subtitle = {"index": 2, "codec_type": "subtitle", "codec_name": "ass", "tags": {"title": "Original"}}
        input_info = {"format": {"filename": "/media/Show.mkv"}, "streams": [subtitle]}
        proc = Mock()
        proc.stdout = io.StringIO("1\n00:00:01,000 --> 00:00:02,000\nHello\n")
        with (
            patch.object(self.mod.common, "find_streams_by_codec_and_language", return_value=[subtitle]),
            patch.object(self.mod.tools.ffmpeg, "Popen", return_value=proc),
        ):
            self.assertEqual("Hello", self.mod.read_text_from_mkv(input_info, 10.0))
        proc.wait.assert_called_once_with()

    def test_read_text_from_mkv_no_subtitles(self):
        with patch.object(self.mod.common, "find_streams_by_codec_and_language", return_value=[]):
            with self.assertRaises(FileNotFoundError):
                self.mod.read_text_from_mkv({"format": {"filename": "/media/Show.mkv"}}, 10.0)

    def _audio_info(self):
        return {
            "format": {"filename": "/media/Show.mkv"},
            "streams": [
                {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 6, "channel_layout": "5.1"}
            ],
        }

    def test_audio_transcribe_writes_outputs(self):
        whisper_result = {
            "segments": [
                {
                    "words": [
                        {"word": " Hello ", "start": 1.0, "end": 1.5, "probability": 0.9},
                        {"word": "world", "start": 1.5, "end": 2.0, "probability": 0.8},
                    ]
                }
            ]
        }
        with tempfile.TemporaryDirectory() as root:
            input_path = os.path.join(root, "Show.mkv")
            open(input_path, "w").close()
            with (
                patch.object(self.mod.common, "find_input_info", return_value=self._audio_info()),
                patch.object(
                    self.mod.common, "find_original_and_filtered_streams", return_value=([], None, None, None)
                ),
                patch.object(self.mod.common, "find_audio_streams", return_value=[{"index": 1, "channels": 6}]),
                patch.object(self.mod.tools.ffmpeg, "run") as run,
                patch.object(self.mod, "transcribe_with_whisper", return_value=whisper_result),
                patch.object(self.mod, "StreamCapturingProgress", return_value=Mock()),
                patch.object(
                    self.mod,
                    "srt_words_to_sentences",
                    return_value=[
                        SubRipItem(index=1, start=SubRipTime(seconds=1), end=SubRipTime(seconds=2), text="Hello world")
                    ],
                ),
            ):
                self.assertEqual(0, self.mod.audio_transcribe(input_path))
            run.assert_called_once()
            files = sorted(os.listdir(root))
            self.assertTrue(any(name.endswith("-words.srt") for name in files))
            self.assertTrue(any(name.endswith(".srt") and not name.endswith("-words.srt") for name in files))

    def test_audio_transcribe_no_clobber(self):
        with tempfile.TemporaryDirectory() as root:
            input_path = os.path.join(root, "Show.mkv")
            words, text = self.mod.compute_file_paths(input_path, model_name=self.mod.DEFAULT_MODEL)
            open(words, "w").close()
            open(text, "w").close()
            with patch.object(self.mod.tools.ffmpeg, "run") as run:
                self.assertEqual(0, self.mod.audio_transcribe(input_path, no_clobber=True))
            run.assert_not_called()

    def test_audio_transcribe_pan_for_multichannel(self):
        with tempfile.TemporaryDirectory() as root:
            input_path = os.path.join(root, "Show.mkv")
            open(input_path, "w").close()
            whisper_result = {"segments": [{"words": [{"word": "hi", "start": 0.0, "end": 1.0}]}]}
            with (
                patch.object(self.mod.common, "find_input_info", return_value=self._audio_info()),
                patch.object(
                    self.mod.common, "find_original_and_filtered_streams", return_value=([], None, None, None)
                ),
                patch.object(self.mod.common, "find_audio_streams", return_value=[{"index": 1, "channels": 6}]),
                patch.object(self.mod.tools.ffmpeg, "run") as run,
                patch.object(self.mod, "transcribe_with_whisper", return_value=whisper_result),
                patch.object(self.mod, "StreamCapturingProgress", return_value=Mock()),
                patch.object(self.mod, "srt_words_to_sentences", return_value=[]),
            ):
                self.mod.audio_transcribe(input_path, duration="00:01:00")
            command = run.call_args.args[0]
            self.assertIn("pan=mono|FC<FC+0.5*FL+0.5*FR", command)
            self.assertIn("-to", command)

    def test_cli_bad_option_and_no_args(self):
        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                self.mod.audio_transcribe_cli(["--bogus"])
            self.assertEqual(255, ctx.exception.code)
            with self.assertRaises(SystemExit):
                self.mod.audio_transcribe_cli([])

    def test_cli_simple_dispatch(self):
        with patch.object(self.mod, "audio_transcribe", return_value=0) as transcribe:
            self.assertEqual(0, self.mod.audio_transcribe_cli(["-f", "8000", "-c", "2", "/media/Show.mkv"]))
        self.assertEqual("/media/Show.mkv", transcribe.call_args.args[0])
        self.assertEqual(8000, transcribe.call_args.kwargs["freq"])
        self.assertEqual(2, transcribe.call_args.kwargs["num_channels"])
        self.assertFalse(transcribe.call_args.kwargs["no_clobber"])

    def test_cli_audio_filter_file(self):
        with tempfile.TemporaryDirectory() as root:
            filter_file = os.path.join(root, "filters.txt")
            with open(filter_file, "w") as f:
                f.write('# comment\n\nanlmdn\n"afftdn","large-v3"\n')
            input_info = {"format": {"filename": os.path.join(root, "Show.mkv"), "duration": "60"}}
            with (
                patch.object(self.mod.common, "find_input_info", return_value=input_info),
                patch.object(self.mod, "audio_transcribe") as transcribe,
                patch.object(self.mod.progress, "progress", return_value=Mock()),
                patch.object(self.mod, "read_text_from_mkv", return_value="expected text"),
                patch.object(self.mod, "read_text_from_srt", return_value="expected text"),
                patch.object(self.mod, "compute_file_paths", return_value=("words.srt", "text.srt")),
            ):
                self.assertEqual(
                    0, self.mod.audio_transcribe_cli(["--audio-filter-file", filter_file, "/media/Show.mkv"])
                )
            self.assertEqual(3, transcribe.call_count)  # default + anlmdn + afftdn

    def _transcribe_command(self, root, **kwargs):
        input_path = os.path.join(root, "Show.mkv")
        open(input_path, "w").close()
        subdir = tempfile.mkdtemp(dir=root)
        kwargs.setdefault("words_path", os.path.join(subdir, "words.srt"))
        kwargs.setdefault("text_path", os.path.join(subdir, "text.srt"))
        kwargs.setdefault("no_clobber", False)
        with (
            patch.object(self.mod.common, "find_input_info", return_value=self._audio_info()),
            patch.object(self.mod.common, "find_original_and_filtered_streams", return_value=([], None, None, None)),
            patch.object(
                self.mod.common,
                "find_audio_streams",
                return_value=[{"index": 1, "channels": kwargs.pop("channels", 6)}],
            ),
            patch.object(self.mod.tools.ffmpeg, "run") as run,
            patch.object(self.mod, "transcribe_with_whisper", return_value={"segments": []}),
            patch.object(self.mod, "StreamCapturingProgress", return_value=Mock()),
            patch.object(self.mod, "srt_words_to_sentences", return_value=[]),
        ):
            self.mod.audio_transcribe(input_path, **kwargs)
        return run.call_args.args[0]

    def test_audio_transcribe_filter_and_channel_variants(self):
        with tempfile.TemporaryDirectory() as root:
            cmd = self._transcribe_command(root, audio_filter="pan=stereo|FL<FL")
            self.assertIn("pan=stereo|FL<FL", cmd)
            cmd = self._transcribe_command(root, num_channels=2)
            self.assertIn("pan=stereo|FL<FL+FC|FR<FR+FC", cmd)
            cmd = self._transcribe_command(root, audio_filter="highpass=f=80")
            self.assertIn("pan=mono|FC<FC+0.5*FL+0.5*FR,highpass=f=80", cmd)
            cmd = self._transcribe_command(root, channels=2, audio_filter="highpass=f=80")
            self.assertIn("-ac", cmd)
            self.assertIn("highpass=f=80", cmd)
            cmd = self._transcribe_command(root, channels=2)
            self.assertIn("-ac", cmd)

    def test_cli_filter_file_with_duration(self):
        with tempfile.TemporaryDirectory() as root:
            filter_file = os.path.join(root, "filters.txt")
            with open(filter_file, "w") as f:
                f.write("anlmdn\n")
            input_info = {"format": {"filename": os.path.join(root, "Show.mkv"), "duration": "60"}}
            with (
                patch.object(self.mod.common, "find_input_info", return_value=input_info),
                patch.object(self.mod, "audio_transcribe") as transcribe,
                patch.object(self.mod.progress, "progress", return_value=Mock()),
                patch.object(self.mod, "read_text_from_mkv", return_value="expected"),
                patch.object(self.mod, "read_text_from_srt", return_value="expected"),
                patch.object(self.mod, "compute_file_paths", return_value=("words.srt", "text.srt")),
            ):
                self.assertEqual(
                    0,
                    self.mod.audio_transcribe_cli(
                        [
                            "-d",
                            "00:01:00",
                            "-w",
                            "w.srt",
                            "-t",
                            "t.srt",
                            "-b",
                            "50",
                            "-a",
                            "x",
                            "--audio-filter-file",
                            filter_file,
                            "/media/Show.mkv",
                        ]
                    ),
                )
            self.assertEqual(2, transcribe.call_count)

    def test_read_text_from_mkv_without_original_title(self):
        subtitle = {"index": 3, "codec_type": "subtitle", "codec_name": "subrip", "tags": {}}
        input_info = {"format": {"filename": "/media/Show.mkv"}, "streams": [subtitle]}
        proc = Mock()
        proc.stdout = io.StringIO("1\n00:00:01,000 --> 00:00:02,000\nFallback\n")
        with (
            patch.object(self.mod.common, "find_streams_by_codec_and_language", return_value=[subtitle]),
            patch.object(self.mod.tools.ffmpeg, "Popen", return_value=proc),
        ):
            self.assertEqual("Fallback", self.mod.read_text_from_mkv(input_info, 10.0))

    def test_main_block(self):
        import runpy

        import common

        old_argv = sys.argv[:]
        try:
            sys.argv = ["audio_transcribe.py", "--bogus"]
            with (
                patch.object(os, "nice"),
                patch.object(common, "setup_cli"),
                patch("sys.stderr", io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(os.path.join(os.path.dirname(__file__), "audio_transcribe.py"), run_name="__main__")
        finally:
            sys.argv = old_argv
        self.assertEqual(255, ctx.exception.code)


if __name__ == "__main__":
    unittest.main()
