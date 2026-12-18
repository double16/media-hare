import os
import unittest
from pathlib import Path

import profanity_filter


@unittest.skipUnless(os.getenv("MEDIA_HARE_TEST_WHISPER") == "1",
                     "Set MEDIA_HARE_TEST_WHISPER=1 to run real Whisper inference")
class WhisperIntegrationTest(unittest.TestCase):
    def test_transcribes_fixture_with_word_timestamps(self):
        audio = Path(__file__).resolve().parents[1] / "fixtures" / "filtered.wav"
        model = profanity_filter.lazy_get_whisper_models()[0]
        result = model.transcribe(
            audio=str(audio),
            language="en",
            fp16=False,
            word_timestamps=True,
            beam_size=profanity_filter.WHISPER_BEAM_SIZE,
            patience=profanity_filter.WHISPER_PATIENCE,
        )
        words = [word for segment in result["segments"] for word in segment["words"]]
        self.assertTrue(any(word["word"].strip() and 0 <= word["start"] < word["end"] for word in words))
