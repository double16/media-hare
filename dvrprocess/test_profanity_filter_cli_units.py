import io
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import profanity_filter as pf
from ass_parser import CorruptAssLineError
from common import config


class WhisperHelperTest(unittest.TestCase):
    def test_dtw_with_mps_moves_to_cpu(self):
        matrix = Mock()
        matrix.device.type = "mps"
        with patch.object(pf, "_whisper_dtw", return_value="done") as dtw:
            self.assertEqual("done", pf._whisper_dtw_with_mps(matrix))
        dtw.assert_called_once_with(matrix.cpu.return_value)

    def test_dtw_non_mps_passes_through(self):
        matrix = Mock()
        matrix.device.type = "cuda"
        with patch.object(pf, "_whisper_dtw", return_value="done") as dtw:
            pf._whisper_dtw_with_mps(matrix)
        dtw.assert_called_once_with(matrix)

    def test_load_whisper_model_cuda(self):
        model = Mock()
        with (
            patch.object(pf.torch.cuda, "is_available", return_value=True),
            patch.object(pf.whisper, "load_model", return_value=model) as load,
        ):
            self.assertIs(model, pf.load_whisper_model("large-v3"))
        load.assert_called_once_with("large-v3")

    def test_load_whisper_model_mps(self):
        model = Mock()
        model.alignment_heads = ["head"]
        with (
            patch.object(pf.torch.cuda, "is_available", return_value=False),
            patch.object(pf.torch.backends.mps, "is_available", return_value=True),
            patch.object(pf.whisper, "load_model", return_value=model) as load,
            patch.object(pf.whisper_timing, "dtw"),
        ):
            result = pf.load_whisper_model("large-v3")
        self.assertIs(result, model)
        load.assert_called_once_with("large-v3", device="cpu")
        model.to.assert_called_once_with("mps")
        self.assertEqual(["head"], model.alignment_heads)

    def test_lazy_get_whisper_models_loads_once(self):
        setattr(pf, "__WHISPER_MODELS", [])
        try:
            with patch.object(pf, "load_whisper_model", side_effect=["m1", "m2"]) as load:
                with patch.object(pf, "WHISPER_MODEL_NAME", "large-v3"):
                    self.assertEqual(["m1", "m2"], pf.lazy_get_whisper_models())
                    self.assertEqual(["m1", "m2"], pf.lazy_get_whisper_models())
            self.assertEqual(2, load.call_count)
            with patch.object(pf, "load_whisper_model", return_value="only") as load:
                setattr(pf, "__WHISPER_MODELS", [])
                with patch.object(pf, "WHISPER_MODEL_NAME", pf.WHISPER_MODEL_NAME_FALLBACK):
                    self.assertEqual(["only"], pf.lazy_get_whisper_models())
            self.assertEqual(1, load.call_count)
        finally:
            setattr(pf, "__WHISPER_MODELS", [])

    def test_transcribe_loads_missing_model(self):
        model = Mock()
        model.device.type = "cpu"
        models = {0: None}
        with patch.object(pf, "load_whisper_model", return_value=model):
            self.assertEqual(
                model.transcribe.return_value, pf.transcribe_with_whisper(models, 0, "tiny", verbose=False)
            )
        self.assertIs(model, models[0])

    def test_transcribe_mps_memory_pressure_reloads(self):
        model = Mock()
        model.device.type = "mps"
        models = {0: model}
        with (
            patch.dict(os.environ, {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0"}),
            patch.object(pf.torch.mps, "recommended_max_memory", return_value=1000.0),
            patch.object(pf.torch.mps, "driver_allocated_memory", return_value=950.0),
            patch.object(pf.torch.mps, "synchronize"),
            patch.object(pf.torch.mps, "empty_cache"),
            patch.object(pf, "load_whisper_model", return_value=model),
            patch.object(pf.gc, "collect"),
        ):
            pf.transcribe_with_whisper(models, 0, "tiny")
        model.transcribe.assert_called_once()

    def test_transcribe_mps_below_limit_no_reload(self):
        model = Mock()
        model.device.type = "mps"
        with (
            patch.object(pf.torch.mps, "recommended_max_memory", return_value=1000.0),
            patch.object(pf.torch.mps, "driver_allocated_memory", return_value=100.0),
            patch.object(pf, "load_whisper_model") as load,
        ):
            pf.transcribe_with_whisper({0: model}, 0, "tiny")
        load.assert_not_called()


class ProfanityFilterWrapperTest(unittest.TestCase):
    def test_wrapper_takes_max_and_catches_corrupt(self):
        with patch.object(pf, "do_profanity_filter", side_effect=[2, 0, CorruptAssLineError(1, "bad")]):
            self.assertEqual(pf.CMD_RESULT_ERROR, pf.profanity_filter("a.mkv", "b.mkv", "c.mkv"))

    def test_wrapper_success(self):
        with patch.object(pf, "do_profanity_filter", side_effect=[0, 1]):
            self.assertEqual(1, pf.profanity_filter("a.mkv", "b.mkv"))


class DoProfanityFilterGuardTest(unittest.TestCase):
    def test_mark_and_unmark_conflict(self):
        self.assertEqual(pf.CMD_RESULT_ERROR, pf.do_profanity_filter("x.mkv", mark_skip=True, unmark_skip=True))

    def test_missing_input(self):
        self.assertEqual(pf.CMD_RESULT_ERROR, pf.do_profanity_filter("/nope/missing.mkv"))

    def test_non_mkv_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.ts")
            open(path, "w").close()
            self.assertEqual(pf.CMD_RESULT_ERROR, pf.do_profanity_filter(path))

    def test_transcoding_check(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            open(path, "w").close()
            with patch.object(pf.common, "assert_not_transcoding", return_value=255):
                self.assertEqual(pf.CMD_RESULT_ERROR, pf.do_profanity_filter(path))


class ProfanityFilterCliTest(unittest.TestCase):
    def test_bad_option_and_no_args(self):
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(pf.CMD_RESULT_ERROR, pf.profanity_filter_cli(["--bogus"]))
            self.assertEqual(pf.CMD_RESULT_ERROR, pf.profanity_filter_cli([]))

    def test_all_options_dispatch(self):
        captured = {}
        pf.debug = False
        try:
            with (
                patch.object(pf.config, "get_work_dir", return_value="/tmp/work"),
                patch.object(pf, "profanity_filter", return_value=0),
                patch.object(
                    pf.common,
                    "cli_wrapper",
                    side_effect=lambda func, *a, **kw: captured.update(args=a, kwargs=kw) or func(*a, **kw),
                ),
                patch.object(pf.atexit, "register"),
            ):
                self.assertEqual(
                    0,
                    pf.profanity_filter_cli(
                        [
                            "-n",
                            "-k",
                            "-d",
                            "-r",
                            "--mark-skip",
                            "--unmark-skip",
                            "-f",
                            "--work-dir",
                            "/w",
                            "--mute-all-channels",
                            "--verbose",
                            "--no-curses",
                            "/media/Show.mkv",
                        ]
                    ),
                )
        finally:
            pf.debug = False
        self.assertEqual(("/media/Show.mkv",), captured["args"])
        self.assertTrue(captured["kwargs"]["dry_run"])
        self.assertTrue(captured["kwargs"]["keep"])
        self.assertTrue(captured["kwargs"]["force"])
        self.assertTrue(captured["kwargs"]["filter_skip"])
        self.assertTrue(captured["kwargs"]["mark_skip"])
        self.assertTrue(captured["kwargs"]["unmark_skip"])
        self.assertEqual("/w", captured["kwargs"]["workdir"])
        self.assertEqual(config.MuteChannels.ALL, captured["kwargs"]["mute_channels"])

    def test_mute_voice_channels(self):
        captured = {}
        with (
            patch.object(pf.config, "get_work_dir", return_value="/tmp/work"),
            patch.object(pf, "profanity_filter", return_value=0),
            patch.object(
                pf.common,
                "cli_wrapper",
                side_effect=lambda func, *a, **kw: captured.update(kwargs=kw) or func(*a, **kw),
            ),
            patch.object(pf.atexit, "register"),
        ):
            pf.profanity_filter_cli(["--mute-voice-channels", "/media/Show.mkv"])
        self.assertEqual(config.MuteChannels.VOICE, captured["kwargs"]["mute_channels"])
        self.assertFalse(captured["kwargs"]["dry_run"])


if __name__ == "__main__":
    unittest.main()
