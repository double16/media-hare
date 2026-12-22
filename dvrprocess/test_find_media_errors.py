import importlib.util
import io
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from common import config


def _load():
    spec = importlib.util.spec_from_file_location(
        "find_media_errors", os.path.join(os.path.dirname(__file__), "find_media_errors.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_process(data: bytes):
    process = Mock()
    process.stdout = io.BytesIO(data)
    return process


class FindMediaErrorsTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_detect_silent_audio(self):
        with patch.object(self.mod.tools.ffmpeg, "check_output", return_value="[silencedetect @ 0x1] silence start: 0"):
            self.assertTrue(self.mod.detect_silent_audio("x.mkv"))
        with patch.object(self.mod.tools.ffmpeg, "check_output", return_value="decoding fine"):
            self.assertFalse(self.mod.detect_silent_audio("x.mkv"))

    def test_detect_eas_tones_silence(self):
        data = np.zeros(44100 * 2, dtype=np.int16).tobytes()
        with patch.object(self.mod.tools.ffmpeg, "Popen", return_value=_fake_process(data)) as popen:
            self.assertFalse(self.mod.detect_eas_tones("x.mkv"))
        popen.return_value.terminate.assert_called_once()

    def test_detect_eas_tones_present(self):
        sample_rate = 44100
        duration = 4.0
        t = np.arange(int(sample_rate * duration)) / sample_rate
        eas_amplitude = np.where(t < 2.0, 20000, 8000)
        eas = eas_amplitude * np.sin(2 * np.pi * 1562.5 * t) + eas_amplitude * np.sin(2 * np.pi * 2083.3 * t)
        program = np.where(t < 2.0, 1000, 10000) * np.sin(2 * np.pi * 200 * t)
        data = np.clip(eas + program, -32768, 32767).astype(np.int16).tobytes()
        with patch.object(self.mod.tools.ffmpeg, "Popen", return_value=_fake_process(data)):
            self.assertTrue(self.mod.detect_eas_tones("x.mkv"))

    def test_generate_files(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "Show.mkv")
            open(video, "w").close()
            open(os.path.join(root, "notes.txt"), "w").close()
            self.assertEqual([video], list(self.mod._generate_files([root])))
            self.assertEqual([video], list(self.mod._generate_files([video])))
            self.assertEqual([], list(self.mod._generate_files([os.path.join(root, "notes.txt")])))

    def test_generator_uses_cache(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "Show.mkv")
            with open(video, "wb") as f:
                f.write(b"x" * 100)
            config.set_file_config_option(video, "error", "count", "500")
            config.set_file_config_option(video, "error", "eas", "false")
            config.set_file_config_option(video, "error", "silence", "false")
            with patch.object(self.mod.tools.ffmpeg, "check_output") as check_output:
                results = list(self.mod.media_errors_generator([root], [root], check_compute=False))
            check_output.assert_not_called()
            self.assertEqual(1, len(results))
            self.assertEqual(500, results[0].error_count)

    def test_generator_computes_and_caches(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "Show.mkv")
            with open(video, "wb") as f:
                f.write(b"x" * 100)
            with (
                patch.object(self.mod.tools.ffmpeg, "check_output", return_value="\n".join(["err"] * 400)),
                patch.object(self.mod, "detect_eas_tones", return_value=False),
                patch.object(self.mod, "detect_silent_audio", return_value=True),
            ):
                results = list(self.mod.media_errors_generator([root], [root], check_compute=False))
            self.assertEqual(1, len(results))
            self.assertTrue(results[0].silence_detected)
            self.assertEqual("400", config.get_file_config_option(video, "error", "count"))

    def test_generator_skips_healthy_and_cache_only(self):
        with tempfile.TemporaryDirectory() as root:
            video = os.path.join(root, "Show.mkv")
            open(video, "w").close()
            config.set_file_config_option(video, "error", "count", "3")
            config.set_file_config_option(video, "error", "eas", "false")
            config.set_file_config_option(video, "error", "silence", "false")
            self.assertEqual([], list(self.mod.media_errors_generator([root], [root], cache_only=True)))
            uncached = os.path.join(root, "Other.mkv")
            open(uncached, "w").close()
            self.assertEqual(
                [],
                list(self.mod.media_errors_generator([root], [root], cache_only=True, check_compute=False)),
            )

    def test_cli_plain_and_nagios(self):
        info = Mock(
            file_name="Show.mkv",
            host_file_path="/media/Show.mkv",
            error_count=500,
            eas_detected=True,
            silence_detected=False,
        )
        with (
            patch.object(self.mod, "media_errors_generator", return_value=[info]),
            patch.object(self.mod.common, "get_media_paths", return_value=["/media"]),
            patch.object(self.mod.common, "check_already_running", return_value=False),
            patch("sys.stdout", io.StringIO()) as stdout,
        ):
            self.assertEqual(0, self.mod.find_media_errors_cli(["-t", "\\n"]))
        self.assertEqual("Show.mkv\n", stdout.getvalue())
        with (
            patch.object(self.mod, "media_errors_generator", return_value=[info]),
            patch.object(self.mod.common, "get_media_paths", return_value=["/media"]),
            patch.object(self.mod.common, "check_already_running", return_value=False),
            patch("sys.stdout", io.StringIO()) as stdout,
        ):
            self.assertEqual(1, self.mod.find_media_errors_cli(["--nagios"]))
        self.assertIn("MEDIA_ERRORS WARNING", stdout.getvalue())

    def test_generator_time_limit_and_compute_gates(self):
        with tempfile.TemporaryDirectory() as root:
            open(os.path.join(root, "Show.mkv"), "w").close()
            with patch.object(self.mod.time, "time", side_effect=[0.0, 100.0, 100.0]):
                self.assertEqual(
                    [],
                    list(self.mod.media_errors_generator([root], [root], time_limit=10, check_compute=False)),
                )
            with patch.object(self.mod.common, "should_stop_processing", return_value=True):
                self.assertEqual(
                    [],
                    list(self.mod.media_errors_generator([root], [root], time_limit=0, check_compute=True)),
                )

    def test_generator_skips_hidden_dir(self):
        with tempfile.TemporaryDirectory() as root:
            hidden = os.path.join(root, ".hidden")
            os.makedirs(hidden)
            open(os.path.join(hidden, "Show.mkv"), "w").close()
            self.assertEqual([], list(self.mod._generate_files([root])))

    def test_cli_all_options(self):
        with (
            patch.object(self.mod, "media_errors_generator", return_value=[]) as gen,
            patch.object(self.mod.common, "get_media_paths", return_value=[]),
            patch.object(self.mod.common, "check_already_running", return_value=False),
            patch("sys.stdout", io.StringIO()),
        ):
            self.assertEqual(
                0,
                self.mod.find_media_errors_cli(
                    [
                        "-d",
                        "/media",
                        "-t",
                        "|",
                        "--time-limit",
                        "10m",
                        "--ignore-compute",
                        "--cache-only",
                        "--plot",
                        "--verbose",
                    ]
                ),
            )
        kwargs = gen.call_args.kwargs
        self.assertEqual(600, kwargs["time_limit"])
        self.assertFalse(kwargs["check_compute"])
        self.assertTrue(kwargs["cache_only"])
        self.assertTrue(kwargs["plot"])

    def test_cli_nagios_critical_and_bad_option(self):
        infos = [
            Mock(
                file_name=f"{i}.mkv",
                host_file_path=f"/{i}.mkv",
                error_count=500,
                eas_detected=False,
                silence_detected=False,
            )
            for i in range(26)
        ]
        with (
            patch.object(self.mod, "media_errors_generator", return_value=infos),
            patch.object(self.mod.common, "get_media_paths", return_value=["/media"]),
            patch.object(self.mod.common, "check_already_running", return_value=False),
            patch("sys.stdout", io.StringIO()),
        ):
            self.assertEqual(2, self.mod.find_media_errors_cli(["--nagios"]))
        with patch.object(self.mod, "usage"):
            self.assertEqual(2, self.mod.find_media_errors_cli(["--bogus"]))


if __name__ == "__main__":
    unittest.main()
