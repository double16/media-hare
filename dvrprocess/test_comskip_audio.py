import os
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import comchap
import comtune


class ComskipAudioTest(unittest.TestCase):
    def setUp(self):
        comchap.comskip_supports_audio_stream.cache_clear()
        self.invoker = Mock()
        self.invoker.check_output.return_value = b"Options: --audio-stream=NUMBER\n"
        self.info = {
            "streams": [
                {"index": 0, "codec_type": "video", "tags": {"title": "Original"}},
                {"index": 1, "codec_type": "audio", "tags": {"title": "Filtered"}},
                {"index": 3, "codec_type": "audio", "tags": {"title": "Original"}},
            ]
        }

    def test_selects_global_stream_index(self):
        self.assertEqual(["--audio-stream=3"], comchap.get_comskip_audio_options(self.invoker, self.info))

    def test_fallbacks(self):
        self.invoker.check_output.return_value = b"Options: --other"
        self.assertEqual([], comchap.get_comskip_audio_options(self.invoker, self.info))
        comchap.comskip_supports_audio_stream.cache_clear()
        self.invoker.check_output.side_effect = OSError("cannot execute")
        self.assertEqual([], comchap.get_comskip_audio_options(self.invoker, self.info))
        self.invoker.check_output.side_effect = None
        self.invoker.check_output.reset_mock()
        self.assertEqual(
            [],
            comchap.get_comskip_audio_options(
                self.invoker,
                {
                    "streams": [
                        {"index": 1, "codec_type": "audio"},
                        {"index": 2, "codec_type": "video", "tags": {"title": "Original"}},
                    ]
                },
            ),
        )
        self.invoker.check_output.assert_not_called()

    def test_help_nonzero_exit(self):
        self.invoker.check_output.side_effect = subprocess.CalledProcessError(1, "comskip", output=b"--audio-stream=N")
        self.assertEqual(["--audio-stream=3"], comchap.get_comskip_audio_options(self.invoker, self.info))

    def test_tuning_command(self):
        with (
            patch.object(comtune.tools, "comskip", self.invoker),
            patch.object(comtune.common, "find_input_info", return_value=self.info),
            patch.object(comtune, "get_comskip_hwassist_options", return_value=[]),
        ):
            comtune.ensure_framearray("input.mkv", "input", "comskip.ini", "/work")
        command = self.invoker.run.call_args.args[0]
        self.assertIn("--audio-stream=3", command)
        self.assertEqual("input.mkv", command[-1])

    def test_comchap_video_and_csv_commands(self):
        info = dict(self.info, format={"duration": "60"})
        for debug, csv in [(False, False), (True, False), (False, True)]:
            with self.subTest(debug=debug, csv=csv), tempfile.TemporaryDirectory() as workdir:
                infile = os.path.join(workdir, "input.mkv")
                csvfile = os.path.join(workdir, "input.csv")
                if csv:
                    with open(csvfile, "w"):
                        pass

                def run(command, **kwargs):
                    with open(os.path.join(workdir, ".~input.edl"), "w"):
                        pass
                    return 0

                self.invoker.run.side_effect = run
                self.invoker.run.reset_mock()
                with (
                    patch.object(comchap.tools, "comskip", self.invoker),
                    patch.object(comchap.tools, "comskip_gui", self.invoker),
                    patch.object(comchap.common, "has_chapters_from_source_media", return_value=(False, [])),
                    patch.object(comchap, "compute_comskip_ini_hash", return_value="hash"),
                    patch.object(comchap, "build_comskip_ini", return_value="comskip.ini"),
                    patch.object(comchap, "get_comskip_hwassist_options", return_value=[]),
                    patch.object(comchap.fsutil, "match_owner_and_perm"),
                ):
                    result = comchap.do_comchap(
                        infile,
                        infile,
                        comskipini="comskip.ini",
                        workdir=workdir,
                        modify_video=False,
                        input_info=info,
                        debug=debug,
                        csvfile=csvfile,
                    )
                self.assertEqual(0, result)
                command = self.invoker.run.call_args.args[0]
                self.assertEqual(not csv, "--audio-stream=3" in command)
                self.assertEqual(csvfile if csv else infile, command[-1])
