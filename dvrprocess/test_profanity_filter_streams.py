import json
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Union
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import profanity_filter
import pysrt
from common import config, constants, is_ripped_from_media, map_opus_audio_stream, proc_invoker, tools

#
# Testing scenarios:
#
# File states:
#   - A: unfiltered, original subtitle text
#   - B: unfiltered, original subtitle image
#   - C: unfiltered, original subtitle image and text
#   - D: unfiltered, no original subtitle
#   - E: unfiltered, original subtitle text, marked as skipped
#   - F: unfiltered, original subtitle image, marked as skipped
#   - G: unfiltered, original subtitle image and text, marked as skipped
#   - H: unfiltered, no original subtitle, marked as skipped
#   - I: filtered, original subtitle text, filtered subtitle
#   - J: filtered, original subtitle image, ocr subtitle text, filtered subtitle
#   - K: filtered, original subtitle text and image, filtered subtitle
#   - L: filtered, no original subtitle, transcribed subtitle text and words, filtered subtitle
#   - M: unfiltered, transcribed original subtitle, marked as skipped
#   - N: unfiltered, transcribed original subtitle and words, marked as skipped
#   - O: filtered, original subtitle text, transcribed subtitle text and words, filtered subtitle
#   - P: filtered, original subtitle image, ocr subtitle text, transcribed subtitle words, filtered subtitle
#   - Q: filtered, original subtitle text and image, transcribed subtitle words, filtered subtitle
#   - R: filtered, no original subtitle, transcribed subtitle text, filtered subtitle
#   - S: unfiltered, original subtitle image, ocr subtitle text, transcribed subtitle words
#   - T: unfiltered, original subtitle text and image, transcribed subtitle words
#
#  Apply filter:
#    x A -> I
#    x B -> J
#    x C -> K
#    x D -> L
#    x E -> E
#    x F -> F
#    x G -> G
#    x H -> N
#    x I -> O
#    x J -> P
#    x K -> Q
#    - L -> L
#    x M -> N
#    - N -> N
#    - O -> O
#    - P -> P
#    x Q -> Q
#    - R -> L
#    - S -> P
#    - T -> Q
#
#  Remove filter:
#    - A -> A, B -> B, C -> C, D -> D, E -> E, F -> F, G -> G, H -> H
#    x I -> A
#    - J -> C
#    - K -> C
#    - L -> N
#    - M -> M, N -> N
#    - O -> N
#    - P -> S
#    - Q -> T
#    - R -> M
#    - S -> S, T -> T
#
#  To extract .wav from .mkv
#      ffmpeg -ss 01:26:14 -i input.mkv -t 00:00:06 -ac 1 -map 0:1 filtered.wav
#

EMPTY_WAV: bytes = (
    b"RIFF"
    + b"\x24\x00\x00\x00"  # Chunk Size (36 bytes after this)
    + b"WAVE"
    + b"fmt "
    + b"\x10\x00\x00\x00"  # Subchunk 1 size (16 for PCM)
    + b"\x01\x00"  # Audio format (PCM)
    + b"\x01\x00"  # NumChannels (1 for mono)
    + b"\x80\xbb\x00\x00"  # Sample rate (48000 Hz)
    + b"\x00\xee\x02\x00"  # Byte rate (48000 * 1 * 16 / 8 = 96000)
    + b"\x02\x00"  # Block align (1 * 16 / 8 = 2)
    + b"\x10\x00"  # Bits per sample (16)
    + b"data"
    + b"\x00\x00\x00\x00"  # Subchunk 2 size (0 bytes, since it's empty)
)


class SurroundMuteTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for the relocated mute PCM check")
    def test_relocated_stop_mutes_target_and_preserves_following_speech(self):
        caption = "That was a truly awful mistake"
        rules = [re.compile(profanity_filter.phrase_to_pattern("awful"), re.IGNORECASE)]
        filtered, stopped, ranges = profanity_filter._filter_text([], rules, [], caption)
        self.assertEqual("***", filtered)
        self.assertTrue(stopped)
        words = [
            pysrt.SubRipItem(text=word, start=index * 100, end=(index + 1) * 100)
            for index, word in enumerate(caption.split(), start=1)
        ]
        words.append(pysrt.SubRipItem(text="Next", start=950, end=1150))
        timeline = profanity_filter.CensorWordTimeline(words, "eng")
        ((start, end),) = timeline.mute_spans(caption, ranges, 900, 1300, stopped=stopped)
        signal = "aevalsrc=0.25:s=48000:d=1.4"
        command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", signal]
        af = f"asetnsamples=n=128:p=0,volume=enable='between(t,{start / 1000},{end / 1000})':volume=0"
        pcm = subprocess.check_output([*command, "-af", af, "-f", "s16le", "pipe:1"])
        samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
        self.assertEqual({8192}, set(samples[: 90 * 48]))
        self.assertEqual({0}, set(samples[500 * 48 : 600 * 48]))
        self.assertEqual({8192}, set(samples[950 * 48 : 1150 * 48]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for the 5.1 PCM check")
    def test_mute_preserves_unselected_channels_and_adjacent_samples(self):
        self.enterContext(patch.object(tools, "ffmpeg", tools.FFmpegProcInvoker()))
        self.enterContext(patch.object(tools, "_ffmpeg_audio_layouts", []))
        sample_rate = 48000
        signal = "aevalsrc=0.0625|0.125|0.1875|0.25|0.3125|0.375:s=48000:d=0.1:c=5.1(side)"
        command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", signal]

        def render(arguments):
            pcm = subprocess.check_output([*command, *arguments, "-f", "s16le", "pipe:1"])
            return list(struct.iter_unpack("<6h", pcm))

        original = render(["-map", "0:a:0"])
        self.assertEqual(4800, len(original))
        self.assertEqual((2048, 4096, 6144, 8192, 10240, 12288), original[0])
        audio = {"index": 0, "channels": 6, "channel_layout": "5.1(side)"}

        # Keep the sample checks clear of the 128-sample filter frame boundaries.
        before = int(0.027 * sample_rate)
        inside = slice(int(0.033 * sample_rate), int(0.057 * sample_rate))
        after = int(0.063 * sample_rate)
        for mode, muted_channels in ((config.MuteChannels.ALL, 6), (config.MuteChannels.VOICE, 3)):
            with self.subTest(mode=mode.name):
                arguments = []
                filters = ["asetnsamples=n=128:p=0", "volume=enable='between(t,0.03,0.06)':volume=0"]
                map_opus_audio_stream(arguments, audio, 0, "a:0", audio_filters=filters, mute_channels=mode)
                # Render the production filter graph to PCM before lossy Opus encoding.
                filtered = render(arguments[: arguments.index("-c:a:0")])
                self.assertEqual(len(original), len(filtered))
                self.assertEqual(original[:before], filtered[:before])
                self.assertEqual(original[after:], filtered[after:])
                expected = [(0,) * muted_channels + frame[muted_channels:] for frame in original[inside]]
                self.assertEqual(expected, filtered[inside])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for the timestamp repair check")
    def test_audio_input_repair_preserves_gaps_and_mute_timestamps(self):
        self.enterContext(patch.object(tools, "ffmpeg", tools.FFmpegProcInvoker()))
        self.enterContext(patch.object(tools, "_ffmpeg_audio_layouts", []))
        # Start 80 ms late, insert two gaps, and repeat one 10 ms frame timestamp.
        times = r"asetnsamples=n=480:p=0,asetpts=PTS+(0.08+0.04*gte(N\,1440)-0.01*gte(N\,3360)+0.03*gte(N\,3840))/TB"
        modes = (
            ("stereo", 2, config.MuteChannels.ALL, 2),
            ("5.1(side)", 6, config.MuteChannels.ALL, 6),
            ("5.1(side)", 6, config.MuteChannels.VOICE, 3),
        )
        for layout, channels, mode, muted in modes:
            with self.subTest(layout=layout, mode=mode.name):
                signal = f"aevalsrc={'|'.join(['0.25'] * channels)}:s=48000:d=0.12:c={layout},{times}"
                args = []
                map_opus_audio_stream(
                    args,
                    {"index": 0, "channels": channels, "channel_layout": layout},
                    0,
                    "a:0",
                    mute_channels=mode,
                    audio_filters=["asetnsamples=n=128:p=0", "volume=enable='between(t,0.16,0.18)':volume=0"],
                    audio_input_filters=("aresample=async=1:min_hard_comp=0.01",),
                )
                encoded = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-copyts",
                        "-f",
                        "lavfi",
                        "-i",
                        signal,
                        *args[: args.index("-c:a:0")],
                        "-c:a",
                        "pcm_s16le",
                        "-f",
                        "matroska",
                        "pipe:1",
                    ]
                )
                pcm = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-copyts",
                        "-i",
                        "pipe:0",
                        "-af",
                        "aresample=first_pts=0",
                        "-f",
                        "s16le",
                        "pipe:1",
                    ],
                    input=encoded,
                )
                frames = list(struct.iter_unpack(f"<{channels}h", pcm))
                for time, expected in (
                    (60, (0,) * channels),
                    (95, (8192,) * channels),
                    (130, (0,) * channels),
                    (170, (0,) * muted + (8192,) * (channels - muted)),
                    (210, (0,) * channels),
                    (235, (8192,) * channels),
                ):
                    self.assertEqual(expected, frames[time * 48])


class ProfanityFilterStreamsTest(unittest.TestCase):
    def __init__(self, methodName: str = ...):
        super().__init__(methodName)

    def setUp(self) -> None:
        logging.getLogger().setLevel(logging.DEBUG)
        self.enterContext(patch.object(profanity_filter.os, "nice", return_value=0))
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(config, "get_work_dir", return_value=workdir))
        tools.mock_all()
        self.whisper = Mock()
        self.enterContext(patch.object(profanity_filter, "lazy_get_whisper_models", return_value=[self.whisper]))
        self.enterContext(patch.object(profanity_filter, "_get_lang_tool", return_value=None))
        self.enterContext(patch.object(profanity_filter, "words_in_dictionary_pct", return_value=100.0))

    def tearDown(self) -> None:
        tools.mock_verify_all()

    def _read_file(self, path):
        with open(path, "rt") as f:
            result = f.read()
        f.close()
        return result

    def _mock_ffprobe(self, input_info_basename: str, tags: dict[str, str] = None, update_streams=None):
        input_info_path = f"../fixtures/{input_info_basename}"
        input_info = self._read_file(input_info_path)
        if tags or update_streams:
            input_info_json = json.loads(input_info)
            input_info_json["format"]["tags"].update(tags or {})
            if update_streams:
                update_streams(input_info_json["streams"])
            input_info = json.dumps(input_info_json)

        tools.ffprobe = proc_invoker.MockProcInvoker(
            "ffprobe",
            mocks=[
                {"method_name": "check_output", "result": input_info},
                {"method_name": "check_output", "result": ""},  # closed captions check
            ],
        )

    def _mock_ffprobe_from_file(self, input_info_path: str):
        tools.ffprobe = proc_invoker.MockProcInvoker(
            "ffprobe",
            mocks=[
                {"method_name": "check_output", "result": self._read_file(input_info_path)},
                {"method_name": "check_output", "result": ""},  # closed captions check
            ],
        )

    def _mock_ffmpeg_extract_subtitle_original(self, subtitle_basename):
        def mock(method_name: str, arguments: list, **kwargs):
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-i", arguments))), "1 inputs expected: " + str(arguments)
            )
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-map", arguments))), "1 mapped stream expected: " + str(arguments)
            )
            output = arguments[-1]
            shutil.copy(f"../fixtures/{subtitle_basename}", output)
            return 0

        return mock

    def _mock_ffmpeg_extract_subtitle_original_filtered(self, original_basename, filtered_basename):
        def mock(method_name: str, arguments: list, **kwargs):
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-i", arguments))), "1 inputs expected: " + str(arguments)
            )
            self.assertEqual(
                2, len(list(filter(lambda e: e == "-map", arguments))), "2 mapped stream expected: " + str(arguments)
            )
            original_output = list(filter(lambda e: ".original." in e, arguments))[0]
            filtered_output = list(filter(lambda e: ".filtered." in e, arguments))[0]
            shutil.copy(f"../fixtures/{original_basename}", original_output)
            shutil.copy(f"../fixtures/{filtered_basename}", filtered_output)
            return 0

        return mock

    def _mock_ffmpeg_extract_subtitle_original_filtered_words(
        self, original_basename, filtered_basename, words_basename
    ):
        def mock(method_name: str, arguments: list, **kwargs):
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-i", arguments))), "1 inputs expected: " + str(arguments)
            )
            self.assertEqual(
                3, len(list(filter(lambda e: e == "-map", arguments))), "3 mapped stream expected: " + str(arguments)
            )
            original_output = list(filter(lambda e: ".original." in e, arguments))[0]
            filtered_output = list(filter(lambda e: ".filtered." in e, arguments))[0]
            words_output = list(filter(lambda e: ".words." in e, arguments))[0]
            shutil.copy(f"../fixtures/{original_basename}", original_output)
            shutil.copy(f"../fixtures/{filtered_basename}", filtered_output)
            shutil.copy(f"../fixtures/{words_basename}", words_output)
            return 0

        return mock

    def _mock_ffmpeg_extract_subtitle_original_words(self, words_basename):
        def mock(method_name: str, arguments: list, **kwargs):
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-i", arguments))), "1 inputs expected: " + str(arguments)
            )
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-map", arguments))), "1 mapped stream expected: " + str(arguments)
            )
            words_output = list(filter(lambda e: ".original.words." in e, arguments))[0]
            shutil.copy(f"../fixtures/{words_basename}", words_output)
            return 0

        return mock

    def _mock_ffmpeg_extract_subtitle_filtered_words(self, filtered_basename, words_basename):
        def mock(method_name: str, arguments: list, **kwargs):
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-i", arguments))), "1 inputs expected: " + str(arguments)
            )
            self.assertEqual(
                2, len(list(filter(lambda e: e == "-map", arguments))), "2 mapped stream expected: " + str(arguments)
            )
            filtered_output = list(filter(lambda e: ".filtered." in e, arguments))[0]
            words_output = list(filter(lambda e: ".words." in e, arguments))[0]
            shutil.copy(f"../fixtures/{filtered_basename}", filtered_output)
            shutil.copy(f"../fixtures/{words_basename}", words_output)
            return 0

        return mock

    def _mock_ffmpeg_extract_audio_for_transcribing(self, raw_audio_basename: [None, str]):
        def mock(method_name: str, arguments: list, **kwargs):
            self.assertTrue("-map" in arguments and "wav" in arguments, arguments)
            audio_filename = arguments[-1]
            self.assertTrue(audio_filename)
            if raw_audio_basename is None:
                with open(audio_filename, "wb") as fd:
                    fd.write(EMPTY_WAV)
            else:
                shutil.copy(f"../fixtures/{raw_audio_basename}", audio_filename)

            words = {
                "filtered.wav": [
                    ("Hey", 0.50, 0.80),
                    ("there", 0.80, 1.10),
                    ("what", 4.14, 4.40),
                    ("the", 4.40, 4.60),
                    ("hell.", 4.60, 5.00),
                ],
                "not_filtered.wav": [
                    ("Hey", 0.50, 0.80),
                    ("there", 0.80, 1.10),
                    ("how's", 4.14, 4.40),
                    ("it", 4.40, 4.60),
                    ("going?", 4.60, 5.00),
                ],
                None: [],
            }[raw_audio_basename]
            self.whisper.transcribe.return_value = {
                "segments": [{"words": [{"word": word, "start": start, "end": end} for word, start, end in words]}]
                if words
                else [],
            }

        return mock

    def _mock_ffmpeg_extract_subtitle_transcribe_check(self, srt_basename: [None, str]):
        def mock(method_name: str, arguments: list, **kwargs):
            self.assertTrue("-map" in arguments and "srt" in arguments, arguments)
            self.assertTrue(arguments[-1] == "-", "stream to stdout")
            with open(f"../fixtures/{srt_basename}", "rt") as f:
                subtitle = f.read()
            return subtitle

        return mock

    def _mock_ffmpeg_extract_dvdsub(self, method_name: str, arguments: list, **kwargs):
        self.assertTrue("-map" in arguments and "dvdsub" in arguments, arguments)
        return 0

    def _mock_subtitle_edit(self, subtitle_basename):
        def mock(method_name: str, arguments: list, **kwargs):
            output = ".".join(arguments[-1].split(".")[0:-1]) + ".srt"
            shutil.copy(f"../fixtures/{subtitle_basename}", output)
            return 0

        return mock

    def _mock_ffmpeg_create_with_filtered_streams(
        self, input_file_count: int, mapped_stream_count: [None, int] = None, expected_args: [None, list[str]] = None
    ):
        def mock(method_name: str, arguments: list, **kwargs):
            arguments_str = str(arguments)
            self.assertEqual(
                input_file_count,
                len(list(filter(lambda e: e == "-i", arguments))),
                f"{input_file_count} inputs expected: " + arguments_str,
            )
            if mapped_stream_count is not None:
                self.assertEqual(
                    mapped_stream_count,
                    len(list(filter(lambda e: e == "-map", arguments))),
                    f"{mapped_stream_count} mapped streams expected: " + arguments_str,
                )
            self.assertTrue(
                "'-metadata:s:s:0', 'title=Filtered'" in arguments_str, "Filtered subtitle expected: " + arguments_str
            )
            self.assertTrue(
                "'-metadata:s:s:1', 'title=Filtered Only'" in arguments_str,
                "Filtered Only subtitle expected: " + arguments_str,
            )
            self.assertTrue(
                "'-metadata:s:s:2', 'title=Original'" in arguments_str, "Original subtitle expected: " + arguments_str
            )
            self.assertTrue(
                "'-metadata:s:s:3', 'title=Words'" in arguments_str, "Words subtitle expected: " + arguments_str
            )
            self.assertTrue(
                "'-metadata:s:a:0', 'title=Filtered'" in arguments_str, "Filtered audio expected: " + arguments_str
            )
            self.assertTrue(
                "'-metadata:s:a:1', 'title=Original'" in arguments_str, "Original audio expected: " + arguments_str
            )
            self.assertTrue("':volume=0" in arguments_str, "audio filter with mute expected: " + arguments_str)
            self.assertIn("asetnsamples=n=128:p=0,volume=", arguments_str)
            self.assertTrue(
                f"{constants.K_AUDIO_TO_TEXT_VERSION}={profanity_filter.AUDIO_TO_TEXT_VERSION}" in arguments_str,
                "audio2text version expected: " + arguments_str,
            )
            self.assertTrue(
                f"{constants.K_FILTER_VERSION}={profanity_filter.FILTER_VERSION}" in arguments_str,
                "filter version expected: " + arguments_str,
            )
            self.assertTrue(
                f"{constants.K_FILTER_HASH}={profanity_filter.compute_filter_hash()}" in arguments_str,
                "filter hash expected: " + arguments_str,
            )
            stream_counts = [("Filtered", 2), ("Filtered Only", 1), ("Original", 2), ("Words", 1)]
            for title, count in stream_counts:
                self.assertEqual(
                    count,
                    len(list(filter(lambda e: e == f"title={title}", arguments))),
                    f"{count} {title} streams expected: " + arguments_str,
                )

            if expected_args is not None:
                for expected_arg in expected_args:
                    self.assertTrue(expected_arg in arguments_str, "expected: " + expected_arg + " in " + arguments_str)

            output = arguments[-1]
            if output[0] == "/":
                with open(output, "w") as f:
                    f.write("test")

            return 0

        return mock

    def _mock_ffmpeg_create_without_masks(
        self,
        input_file_count: int,
        mapped_stream_count: [None, int] = None,
        removed=False,
        aligned=False,
        expected_args: [None, list[str]] = None,
    ):
        def mock(method_name: str, arguments: list, **kwargs):
            arguments_str = str(arguments)
            self.assertEqual(
                input_file_count,
                len(list(filter(lambda e: e == "-i", arguments))),
                f"{input_file_count} inputs expected: " + arguments_str,
            )
            if mapped_stream_count is not None:
                self.assertEqual(
                    mapped_stream_count,
                    len(list(filter(lambda e: e == "-map", arguments))),
                    f"{mapped_stream_count} mapped streams expected: " + arguments_str,
                )
            if expected_args is not None:
                for expected_arg in expected_args:
                    self.assertTrue(expected_arg in arguments_str, "expected: " + expected_arg + " in " + arguments_str)
            original_idx = int(aligned)
            dispositions = [
                ("-metadata:s:a:0", "title=Original"),
                (f"-metadata:s:s:{original_idx}", "title=Original"),
                (f"-metadata:s:s:{original_idx + 1}", "title=Words"),
                (f"-disposition:s:{original_idx}", "0" if aligned else "default"),
            ]
            if aligned:
                dispositions.extend(
                    [
                        ("-metadata:s:s:0", "title=Filtered"),
                        ("-disposition:s:0", "default"),
                    ]
                )
            for option, value in dispositions:
                self.assertIn((option, value), zip(arguments, arguments[1:]))
            self.assertFalse(
                "'title=Filtered Only'" in arguments_str, "Filtered Only streams not expected: " + arguments_str
            )
            self.assertFalse("':volume=0" in arguments_str, "audio filter with mute unexpected: " + arguments_str)
            self.assertTrue(
                f"{constants.K_AUDIO_TO_TEXT_VERSION}={profanity_filter.AUDIO_TO_TEXT_VERSION}" in arguments_str,
                "audio2text version expected: " + arguments_str,
            )
            if removed:
                self.assertTrue(
                    f"{constants.K_FILTER_VERSION}='" in arguments_str, "filter version not expected: " + arguments_str
                )
                self.assertTrue(
                    f"{constants.K_FILTER_HASH}='" in arguments_str, "filter hash not expected: " + arguments_str
                )
            else:
                self.assertTrue(
                    f"{constants.K_FILTER_VERSION}={profanity_filter.FILTER_VERSION}" in arguments_str,
                    "filter version expected: " + arguments_str,
                )
                self.assertTrue(
                    f"{constants.K_FILTER_HASH}={profanity_filter.compute_filter_hash()}" in arguments_str,
                    "filter hash expected: " + arguments_str,
                )
            stream_counts = [("Filtered", int(aligned)), ("Filtered Only", 0), ("Original", 2), ("Words", 1)]
            for title, count in stream_counts:
                self.assertEqual(
                    count,
                    len(list(filter(lambda e: e == f"title={title}", arguments))),
                    f"{count} {title} streams expected: " + arguments_str,
                )

            output = arguments[-1]
            if output[0] == "/":
                with open(output, "w") as f:
                    f.write("test")

            return 0

        return mock

    def _mock_mkvpropedit_tags(self, expected_tags: dict[str, Union[None, str]] = None):
        def mock(method_name: str, arguments: list, **kwargs):
            if expected_tags is not None:
                global_tag_filename = None
                for arg in arguments:
                    if "global:" in arg:
                        global_tag_filename = arg[7:]
                self.assertTrue(global_tag_filename, "Expected mkvpropedit --tags global:...")
                self.assertTrue(os.path.exists(global_tag_filename), "tag filename exists")
                tree = ET.parse(global_tag_filename)
                root = tree.getroot()
                for k, v in expected_tags.items():
                    found = False
                    for el in root.findall(".//Simple"):
                        if el.find("Name").text == k:
                            found = True
                            if v is not None:
                                self.assertEqual(v, el.find("String").text, f"Tag {k} value")
                    self.assertTrue(found, f"Tag not found: {k}")
            return 0

        return mock

    def test_apply_unfiltered_sub_orig_text__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_text.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original("needs_filtered.ssa.txt"),
                self._mock_ffmpeg_create_with_filtered_streams(4, mapped_stream_count=8),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_text__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_text.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original("not_filtered.ssa.txt"),
                self._mock_ffmpeg_create_without_masks(4, mapped_stream_count=6, aligned=True),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_image__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_create_with_filtered_streams(5, mapped_stream_count=9),
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit", mocks=[self._mock_subtitle_edit("needs_filtered.srt.txt")]
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_image__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_create_without_masks(5, mapped_stream_count=7, aligned=True),
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit", mocks=[self._mock_subtitle_edit("not_filtered.srt.txt")]
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_image_text__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image_text.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original("needs_filtered.srt.txt"),
                self._mock_ffmpeg_create_with_filtered_streams(
                    4, mapped_stream_count=9, expected_args=["between(t,4.4,5.125)"]
                ),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_image_text__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image_text.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original("not_filtered.srt.txt"),
                self._mock_ffmpeg_create_without_masks(4, mapped_stream_count=7, aligned=True),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_stale_ocr_marker__vacuous_stamp_no_image_subtitle(self):
        # Stale OCR marker + text-only file: no OCR run, stamp the marker as current.
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
            },
        )
        tools.mkvpropedit = proc_invoker.MockProcInvoker(
            "mkvpropedit",
            mocks=[
                self._mock_mkvpropedit_tags(
                    {constants.K_OCR_SUBTITLE_VERSION: str(profanity_filter.OCR_SUBTITLE_VERSION)}
                ),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_native_ass_with_bitmap_gets_only_the_file_marker(self):
        # Human-authored ASS + bitmap + current Words: no OCR and no
        # transcription, only the global OCR marker stamp.
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)

        def use_ass(streams):
            streams[1][constants.K_CODEC_NAME] = constants.CODEC_SUBTITLE_ASS
            streams.append(
                {
                    "index": 3,
                    "codec_type": "subtitle",
                    "codec_name": "subrip",
                    "tags": {
                        "language": "eng",
                        "title": constants.TITLE_WORDS,
                        constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                        "DURATION": "02:18:17.393000000",
                    },
                }
            )

        self._mock_ffprobe(
            "media_state_unfiltered_sub_orig_image_text.json",
            {
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
                constants.K_OCR_SUBTITLE_VERSION: "unknown",
            },
            update_streams=use_ass,
        )
        tools.mkvpropedit = proc_invoker.MockProcInvoker(
            "mkvpropedit",
            mocks=[
                self._mock_mkvpropedit_tags(
                    {
                        constants.K_OCR_SUBTITLE_VERSION: str(profanity_filter.OCR_SUBTITLE_VERSION),
                    }
                ),
            ],
        )
        self.assertEqual(profanity_filter.CMD_RESULT_UNCHANGED, profanity_filter.do_profanity_filter(mkv_path))

    def test_apply_legacy_transcribed_original_with_bitmap__ocr_replaces_original(self):
        # Knowing (2009): text Original carries AUDIO2TEXT_NOTES but no
        # AUDIO2TEXT_SUBTITLE/AUDIO2TEXT_VERSION and no OCR_SUBTITLE tag,
        # while a dvd_subtitle bitmap stream exists. OCR must run without
        # --force and replace the transcribed Original.
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)

        def legacy_transcribed(streams):
            streams[1]["tags"][constants.K_AUDIO_TO_TEXT_NOTES] = "whisper(model=medium)"
            streams.append(
                {
                    "index": 3,
                    "codec_type": "subtitle",
                    "codec_name": "subrip",
                    "tags": {
                        "language": "eng",
                        "title": constants.TITLE_WORDS,
                        constants.K_AUDIO_TO_TEXT_VERSION: "0",
                        "DURATION": "02:18:17.393000000",
                    },
                }
            )

        self._mock_ffprobe(
            "media_state_unfiltered_sub_orig_image_text.json",
            {
                constants.K_FILTER_VERSION: "12",
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
            },
            update_streams=legacy_transcribed,
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_create_without_masks(
                    5,
                    mapped_stream_count=7,
                    aligned=True,
                    expected_args=[
                        f"'-metadata', '{constants.K_OCR_SUBTITLE_VERSION}={profanity_filter.OCR_SUBTITLE_VERSION}'",
                    ],
                ),
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit", mocks=[self._mock_subtitle_edit("not_filtered.srt.txt")]
        )
        self.assertEqual(profanity_filter.CMD_RESULT_FILTERED, profanity_filter.do_profanity_filter(mkv_path))

    def test_apply_force_on_human_original_with_bitmap__ocr_runs(self):
        # --force overrides human provenance: OCR is attempted even though
        # the text Original is untagged.
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image_text.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_create_without_masks(5, mapped_stream_count=7, aligned=True),
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit", mocks=[self._mock_subtitle_edit("not_filtered.srt.txt")]
        )
        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED, profanity_filter.do_profanity_filter(mkv_path, force=True)
        )

    def test_apply_filtered_stale_words_stream__transcription_runs_despite_current_global_version(self):
        # Global AUDIO2TEXT_VERSION is current but the Words stream's own
        # tag is stale: the already-filtered early return must not skip
        # regenerating Words.
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)

        def stale_words_stream(streams):
            words = next(s for s in streams if s["tags"].get("title") == constants.TITLE_WORDS)
            words["tags"][constants.K_AUDIO_TO_TEXT_VERSION] = "0"

        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
            },
            update_streams=stale_words_stream,
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original_filtered(
                    "needs_filtered.ssa.txt", "needs_filtered.ssa.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(4, mapped_stream_count=8),
            ],
        )
        self.assertEqual(profanity_filter.CMD_RESULT_FILTERED, profanity_filter.do_profanity_filter(mkv_path))

    def test_apply_stale_ocr_marker__ocr_runs_and_stamps_tag(self):
        # Stale OCR marker + image-based subtitle: OCR runs and the output stamps the tag.
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_create_without_masks(
                    5,
                    mapped_stream_count=7,
                    aligned=True,
                    expected_args=[
                        f"'-metadata', '{constants.K_OCR_SUBTITLE_VERSION}={profanity_filter.OCR_SUBTITLE_VERSION}'",
                    ],
                ),
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit", mocks=[self._mock_subtitle_edit("not_filtered.srt.txt")]
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_stale_ocr_marker__transcription_not_triggered(self):
        # Stale OCR marker + image-based subtitle + existing words stream + current
        # AUDIO_TO_TEXT_VERSION: OCR runs, but transcription must NOT run.
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        with open("../fixtures/media_state_unfiltered_sub_orig_image_text.json") as f:
            input_info_json = json.load(f)
        input_info_json["format"]["tags"].update(
            {
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
            }
        )
        input_info_json["streams"][1]["tags"][constants.K_OCR_SUBTITLE_VERSION] = "0"
        input_info_json["streams"][1]["tags"][constants.K_AUDIO_TO_TEXT_NOTES] = "old stream notes"
        input_info_json["format"]["tags"][constants.K_AUDIO_TO_TEXT_NOTES] = "word timing notes"
        words_stream = dict(input_info_json["streams"][1])
        words_stream["index"] = 10
        words_stream["tags"] = {"language": "eng", "title": constants.TITLE_WORDS, "DURATION": "02:17:24.318000000"}
        input_info_json["streams"].append(words_stream)
        fd, fixture_path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        with open(fixture_path, "wt") as f:
            json.dump(input_info_json, f)
        self._mock_ffprobe_from_file(fixture_path)

        def _mock_extract_words(method_name: str, arguments: list, **kwargs):
            self.assertEqual(
                1, len(list(filter(lambda e: e == "-map", arguments))), "1 mapped stream expected: " + str(arguments)
            )
            output = arguments[-1]
            shutil.copy("../fixtures/needs_filtered.srt.txt", output)
            return 0

        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                _mock_extract_words,
                self._mock_ffmpeg_create_with_filtered_streams(
                    4,
                    mapped_stream_count=9,
                    expected_args=[
                        f"'-metadata', '{constants.K_OCR_SUBTITLE_VERSION}={profanity_filter.OCR_SUBTITLE_VERSION}'",
                    ],
                ),
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit", mocks=[self._mock_subtitle_edit("needs_filtered.srt.txt")]
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_none__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_unfiltered_sub_orig_none.json",
            {
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_create_with_filtered_streams(
                    5,
                    mapped_stream_count=8,
                    expected_args=[
                        "between(t,4.4,5.125)",
                        f"'-metadata:s:s:2', '{constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION}={profanity_filter.AUDIO_TO_TEXT_SUBTITLE_VERSION}'",
                    ],
                ),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_none__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_none.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_create_without_masks(5, mapped_stream_count=5),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_text_skipped__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_text_skipped.json")
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_image_skipped__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_unfiltered_sub_orig_image_skipped.json", {constants.K_AUDIO_TO_TEXT_NOTES: "word timing notes"}
        )

        def check_remux(method_name, arguments, **kwargs):
            options = list(zip(arguments, arguments[1:]))
            ocr_tag = f"{constants.K_OCR_SUBTITLE_VERSION}={profanity_filter.OCR_SUBTITLE_VERSION}"
            self.assertIn(("-metadata:s:s:0", ocr_tag), options)
            self.assertIn(("-metadata", ocr_tag), options)
            self.assertIn(("-metadata", f"{constants.K_AUDIO_TO_TEXT_NOTES}=word timing notes"), options)
            self.assertIn(("-metadata:s:s:0", "language=eng"), options)
            self.assertIn(("-map", "1:0"), options)
            self.assertIn(("-map", "0:1"), options)
            self.assertLess(arguments.index("-i", arguments.index("-i") + 1), arguments.index("-map"))
            self.assertNotIn("title=Filtered", arguments)
            self.assertFalse(
                any(value.startswith("AUDIO2TEXT_") for option, value in options if option == "-metadata:s:s:0")
            )
            Path(arguments[-1]).write_text("muxed")
            return 0

        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                check_remux,
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit",
            mocks=[
                self._mock_subtitle_edit("not_filtered.srt.txt"),
            ],
        )
        self.assertEqual(profanity_filter.CMD_RESULT_FILTERED, profanity_filter.do_profanity_filter(mkv_path))

    def test_mark_skip_after_failed_ocr_without_advancing_marker(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image.json")

        def check_tags(method_name, arguments, **kwargs):
            self._mock_mkvpropedit_tags({constants.K_FILTER_SKIP: "true"})(method_name, arguments, **kwargs)
            tree = ET.parse(arguments[-1].removeprefix("global:"))
            self.assertNotIn(constants.K_OCR_SUBTITLE_VERSION, [el.text for el in tree.findall(".//Name")])
            return 0

        tools.mkvpropedit = proc_invoker.MockProcInvoker("mkvpropedit", mocks=[check_tags])
        with patch.object(
            profanity_filter,
            "ocr_subtitle_bitmap_to_srt",
            side_effect=subprocess.CalledProcessError(1, "subtitle-edit"),
        ) as ocr:
            self.assertEqual(
                profanity_filter.CMD_RESULT_MARKED, profanity_filter.do_profanity_filter(mkv_path, mark_skip=True)
            )
            ocr.assert_called_once()

    def test_skip_ocr_dry_run_keeps_input_untouched(self):
        with tempfile.NamedTemporaryFile(suffix=".mkv") as media:
            self._mock_ffprobe("media_state_unfiltered_sub_orig_image.json")
            tools.ffmpeg = proc_invoker.MockProcInvoker("ffmpeg", mocks=[self._mock_ffmpeg_extract_dvdsub])
            tools.subtitle_edit = proc_invoker.MockProcInvoker(
                "subtitle-edit",
                mocks=[
                    self._mock_subtitle_edit("not_filtered.srt.txt"),
                ],
            )
            self.assertEqual(
                profanity_filter.CMD_RESULT_FILTERED,
                profanity_filter.do_profanity_filter(media.name, mark_skip=True, dry_run=True),
            )
            self.assertEqual(b"", Path(media.name).read_bytes())

    def test_apply_unfiltered_sub_orig_image_text_skipped__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image_text_skipped.json")
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_none_skipped__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_none_skipped.json")
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_none__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_filtered_sub_orig_text_sub_filtered_sub_words_none.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original_filtered(
                    "needs_filtered.ssa.txt", "needs_filtered.ssa.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(
                    4, mapped_stream_count=8, expected_args=["between(t,4.4,5.125)"]
                ),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_orig_image_sub_filtered_sub_words_none__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_filtered_sub_orig_image_sub_filtered_sub_words_none.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original_filtered(
                    "needs_filtered.srt.txt", "needs_filtered.srt.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(4, mapped_stream_count=9),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_remove_filtered_tracks_leaves_pending_ocr_refresh(self):
        def mark_stale_ocr(streams):
            original = next(
                stream
                for stream in streams
                if stream.get("tags", {}).get("title") == constants.TITLE_ORIGINAL
                and stream["codec_type"] == "subtitle"
            )
            original["tags"][constants.K_OCR_SUBTITLE_VERSION] = "0"
            original["tags"][constants.K_AUDIO_TO_TEXT_NOTES] = "old transcription notes"

        def check_remux(method_name, arguments, **kwargs):
            options = list(zip(arguments, arguments[1:]))
            self.assertIn(("-map", "0:4"), options)
            self.assertIn(("-metadata:s:s:0", f"{constants.K_AUDIO_TO_TEXT_NOTES}="), options)
            self.assertFalse(any(value.startswith(f"{constants.K_OCR_SUBTITLE_VERSION}=") for value in arguments))
            self.assertNotIn("title=Filtered", arguments)
            Path(arguments[-1]).write_text("muxed")
            return 0

        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_image_sub_filtered_sub_words_none.json", update_streams=mark_stale_ocr
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker("ffmpeg", mocks=[check_remux])
        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED, profanity_filter.do_profanity_filter(mkv_path, mark_skip=True)
        )

    def test_apply_filtered_sub_orig_transcribed_skipped__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_transcribed_skipped.json")
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_subtitle_original_filtered_words(
                    "needs_filtered.ssa.txt", "needs_filtered.ssa.txt", "needs_filtered.srt.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(3, mapped_stream_count=8),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def _assert_srt_alignment_handoff(self, succeeds, shift=1000):
        with tempfile.NamedTemporaryFile(suffix=".mkv") as media:
            fixture = json.loads(
                self._read_file("../fixtures/media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json")
            )
            for stream in fixture["streams"]:
                if stream["codec_type"] == "subtitle":
                    stream["codec_name"] = "subrip"
            fixture["format"]["tags"].update(
                {
                    constants.K_FILTER_VERSION: "0",
                    constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                }
            )
            tools.ffprobe = proc_invoker.MockProcInvoker(
                "ffprobe",
                mocks=[
                    {"method_name": "check_output", "result": json.dumps(fixture)},
                    {"method_name": "check_output", "result": ""},
                ],
            )
            original_cue = pysrt.open("../fixtures/needs_filtered.srt.txt")[1]
            expected_start = original_cue.start.ordinal + (shift if succeeds else 0)
            expected_end = original_cue.end.ordinal + (shift if succeeds else 0)
            alignment_stats = "confidence=100.0, max_offset_jump_ms=0"
            create = self._mock_ffmpeg_create_with_filtered_streams(
                3, mapped_stream_count=8, expected_args=[f"between(t,{expected_start / 1000},{expected_end / 1000})"]
            )

            def verify_output(method_name, arguments, **kwargs):
                filtered = next(path for path in arguments if path.endswith(".filtered.srt"))
                cue = pysrt.open(filtered)[1]
                self.assertEqual((expected_start, expected_end), (cue.start.ordinal, cue.end.ordinal))
                metadata = f"{constants.K_SUB_ALIGNMENT_STATS}={alignment_stats}"
                self.assertEqual(succeeds, metadata in arguments)
                return create(method_name, arguments, **kwargs)

            tools.ffmpeg = proc_invoker.MockProcInvoker(
                "ffmpeg",
                mocks=[
                    self._mock_ffmpeg_extract_subtitle_original_filtered_words(
                        "needs_filtered.srt.txt", "needs_filtered.srt.txt", "needs_filtered.srt.txt"
                    ),
                    verify_output,
                ],
            )

            def align(cues, words, **kwargs):
                cues.shift(milliseconds=shift)
                if not succeeds:
                    raise ValueError("Alignment failed after mutating the working copy")
                return bool(shift), alignment_stats

            with (
                patch.object(profanity_filter.os, "nice"),
                patch.object(profanity_filter, "fix_subtitle_audio_alignment", side_effect=align) as align_mock,
            ):
                profanity_filter.do_profanity_filter(media.name, workdir=os.path.dirname(media.name))
            align_mock.assert_called_once()

    def test_srt_masking_uses_aligned_cues(self):
        self._assert_srt_alignment_handoff(succeeds=True)

    def test_srt_alignment_failure_keeps_original_cues(self):
        self._assert_srt_alignment_handoff(succeeds=False)

    def test_srt_alignment_reports_stats_when_cues_are_unchanged(self):
        self._assert_srt_alignment_handoff(succeeds=True, shift=0)

    def test_uncensored_subtitles_use_material_alignment(self):
        for shift, previous_shift, should_remux in (
            (50, None, False),
            (1000, None, True),
            (1000, 500, True),
            (1000, 1000, False),
        ):
            with (
                self.subTest(shift=shift, previous_shift=previous_shift),
                tempfile.NamedTemporaryFile(suffix=".mkv") as media,
            ):
                fixture = json.loads(
                    self._read_file("../fixtures/media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json")
                )
                removed_streams = {0, 4} if previous_shift is not None else {0, 3, 4}
                fixture["streams"] = [stream for stream in fixture["streams"] if stream["index"] not in removed_streams]
                for stream in fixture["streams"]:
                    if stream["codec_type"] == "subtitle":
                        stream["codec_name"] = "subrip"
                fixture["format"]["tags"].update(
                    {
                        constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                        constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                    }
                )
                tools.ffprobe = proc_invoker.MockProcInvoker(
                    "ffprobe",
                    mocks=[
                        {"method_name": "check_output", "result": json.dumps(fixture)},
                        {"method_name": "check_output", "result": ""},
                    ],
                )

                def extract(method_name, arguments, **kwargs):
                    self.assertEqual(2 if previous_shift is None else 3, arguments.count("-map"))
                    for path in arguments:
                        if path.endswith((".original.srt", ".words.srt")):
                            shutil.copy("../fixtures/not_filtered.srt.txt", path)
                        elif path.endswith(".filtered.previous.srt"):
                            previous = pysrt.open("../fixtures/not_filtered.srt.txt")
                            previous.shift(milliseconds=previous_shift)
                            previous.save(path, "utf-8")
                    return 0

                create = self._mock_ffmpeg_create_without_masks(3, mapped_stream_count=6, aligned=True)

                def remux(method_name, arguments, **kwargs):
                    filtered = next(path for path in arguments if path.endswith(".filtered.srt"))
                    original = pysrt.open("../fixtures/not_filtered.srt.txt")
                    original.shift(milliseconds=shift)
                    self.assertEqual([str(cue) for cue in original], [str(cue) for cue in pysrt.open(filtered)])
                    return create(method_name, arguments, **kwargs)

                def align(cues, words, **kwargs):
                    cues.shift(milliseconds=shift)
                    return True, "alignment stats"

                mocks = [extract, remux] if should_remux else [extract]
                tools.ffmpeg = proc_invoker.MockProcInvoker("ffmpeg", mocks=mocks)
                if not should_remux:
                    tools.mkvpropedit = proc_invoker.MockProcInvoker(
                        "mkvpropedit",
                        mocks=[
                            self._mock_mkvpropedit_tags(),
                        ],
                    )
                with (
                    patch.object(profanity_filter.os, "nice"),
                    patch.object(profanity_filter, "fix_subtitle_audio_alignment", side_effect=align),
                ):
                    result = profanity_filter.do_profanity_filter(media.name, workdir=os.path.dirname(media.name))
                expected = profanity_filter.CMD_RESULT_FILTERED if should_remux else profanity_filter.CMD_RESULT_MARKED
                self.assertEqual(expected, result)

    def test_perrymason_opening_publishes_aligned_subtitles_without_masks(self):
        name = "perrymason_s05e02_opening"
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "subtitle_alignment" / name
        info = json.loads((fixture / "probe.json").read_text())
        info["format"]["tags"][constants.K_AUDIO_TO_TEXT_VERSION] = str(profanity_filter.AUDIO_TO_TEXT_VERSION)
        tools.ffprobe = proc_invoker.MockProcInvoker(
            "ffprobe",
            mocks=[
                {"method_name": "check_output", "result": json.dumps(info)},
                {"method_name": "check_output", "result": ""},
            ],
        )

        def extract(method_name, arguments, **kwargs):
            for track in ("original", "words"):
                output = next(path for path in arguments if path.endswith(f".{track}.srt"))
                shutil.copyfile(fixture / f"{name}-{track}.srt", output)
            return 0

        create = self._mock_ffmpeg_create_without_masks(3, aligned=True)

        def remux(method_name, arguments, **kwargs):
            filtered = next(path for path in arguments if path.endswith(".filtered.srt"))
            expected = pysrt.open(fixture / f"{name}-combined.srt")
            self.assertEqual([str(cue) for cue in expected], [str(cue) for cue in pysrt.open(filtered)])
            return create(method_name, arguments, **kwargs)

        tools.ffmpeg = proc_invoker.MockProcInvoker("ffmpeg", mocks=[extract, remux])
        with tempfile.NamedTemporaryFile(suffix=".mkv") as media, patch.object(profanity_filter.os, "nice"):
            result = profanity_filter.do_profanity_filter(media.name, workdir=os.path.dirname(media.name))
        self.assertEqual(profanity_filter.CMD_RESULT_FILTERED, result)

    def _run_media_filter_fixture(self, name, output):
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "profanity_filter" / name
        info = json.loads((fixture / "probe.json").read_text())
        info["format"]["tags"][constants.K_AUDIO_TO_TEXT_VERSION] = str(profanity_filter.AUDIO_TO_TEXT_VERSION)
        tools.ffprobe = proc_invoker.MockProcInvoker(
            "ffprobe",
            mocks=[
                {"method_name": "check_output", "result": json.dumps(info)},
                {"method_name": "check_output", "result": ""},
            ],
        )

        def extract(method_name, arguments, **kwargs):
            for track in ("original", "words"):
                path = next(path for path in arguments if path.endswith(f".{track}.srt"))
                shutil.copyfile(fixture / f"{track}.srt", path)
            return 0

        mocks = [extract]
        if output is None:
            tools.mkvpropedit = proc_invoker.MockProcInvoker(
                "mkvpropedit",
                mocks=[
                    self._mock_mkvpropedit_tags(),
                ],
            )
        else:
            expected_forced_path = fixture / "forced.srt"
            if expected_forced_path.is_file():
                create = self._mock_ffmpeg_create_with_filtered_streams(
                    3, mapped_stream_count=8, expected_args=["'-disposition:s:1', '-default+forced'"]
                )
            else:
                create = self._mock_ffmpeg_create_without_masks(3, aligned=True)

            def remux(method_name, arguments, **kwargs):
                filtered = next(path for path in arguments if path.endswith(".filtered.srt"))
                expected = [cue.text for cue in pysrt.open(fixture / "filtered.srt")]
                actual = [cue.text for cue in pysrt.open(filtered)]
                # Alignment can recover additional dialogue at the excerpt boundaries.
                self.assertIn(expected, [actual[i : i + len(expected)] for i in range(len(actual))])
                if expected_forced_path.is_file():
                    forced = next(path for path in arguments if path.endswith(".filtered-forced.srt"))
                    expected_forced = pysrt.open(expected_forced_path)
                    actual_forced = pysrt.open(forced)
                    self.assertEqual(
                        [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in expected_forced],
                        [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in actual_forced],
                    )
                output(arguments)
                return create(method_name, arguments, **kwargs)

            mocks.append(remux)
        tools.ffmpeg = proc_invoker.MockProcInvoker("ffmpeg", mocks=mocks)
        with tempfile.NamedTemporaryFile(suffix=".mkv") as media, patch.object(profanity_filter.os, "nice"):
            return profanity_filter.do_profanity_filter(media.name, workdir=os.path.dirname(media.name))

    def test_perrymason_whole_cue_stop_mask(self):
        # This records a known false positive in dialogue about a ship.
        def check_output(arguments):
            self.assertIn("between(t,474.77,476.656)", str(arguments))
            self.assertTrue(any(arg.startswith("PFILTER_STOPPED=") and arg != "PFILTER_STOPPED=" for arg in arguments))

        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED, self._run_media_filter_fixture("perrymason_s05e04", check_output)
        )

    def test_perrymason_word_mask_covers_target(self):
        def check_output(arguments):
            ((start, end),) = re.findall(r"between\(t,([\d.]+),([\d.]+)\)", str(arguments))
            self.assertEqual((264.420, 264.540), (float(start), float(end)))
            self.assertFalse(any(arg.startswith("PFILTER_STOPPED=") and arg != "PFILTER_STOPPED=" for arg in arguments))

        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED, self._run_media_filter_fixture("perrymason_s05e07", check_output)
        )

    def test_perrymason_generated_captions_skip_alignment(self):
        with patch.object(profanity_filter, "fix_subtitle_audio_alignment") as align:
            self.assertEqual(
                profanity_filter.CMD_RESULT_MARKED, self._run_media_filter_fixture("perrymason_s05e17", None)
            )
        align.assert_not_called()

    def test_batman_allows_pussy_willows_without_word_timings(self):
        def check_output(arguments):
            self.assertEqual(["PFILTER_STOPPED="], [arg for arg in arguments if arg.startswith("PFILTER_STOPPED=")])

        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED, self._run_media_filter_fixture("batman_s01e19", check_output)
        )

    def test_zorro_allows_blow_up_and_removes_muted_audio(self):
        def check_output(arguments):
            maps = [value for option, value in zip(arguments, arguments[1:]) if option == "-map"]
            self.assertIn("0:1", maps)  # Original audio
            self.assertIn(("-c:a:0", "copy"), zip(arguments, arguments[1:]))
            self.assertTrue({"0:0", "0:2", "0:3"}.isdisjoint(maps))  # Previous filter outputs

        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED, self._run_media_filter_fixture("zorro_s01e38", check_output)
        )

    def test_batman_whole_cue_stop_masks(self):
        # These known false positives cover a mis-split botanical phrase
        # and a stop phrase that crosses a grammatical boundary.
        cases = (
            ("batman_s01e20", "00:21:35.820-00:21:39.660", (1295.820, 1299.660)),
            ("batman_s01e23", "00:23:49.380-00:23:51.280", (1429.380, 1431.280)),
        )
        for name, stopped, mute in cases:
            with self.subTest(episode=name):

                def check_output(arguments):
                    self.assertIn(f"PFILTER_STOPPED={stopped}", arguments)
                    spans = re.findall(r"between\(t,([\d.]+),([\d.]+)\)", str(arguments))
                    self.assertEqual([mute], [(float(start), float(end)) for start, end in spans])

                self.assertEqual(
                    profanity_filter.CMD_RESULT_FILTERED, self._run_media_filter_fixture(name, check_output)
                )

    def test_batman_stop_word_in_sound_description(self):
        # The spoken stop mutes audio, and the unspoken annotation remains visible.
        def check_output(arguments):
            self.assertIn("PFILTER_STOPPED=00:21:33.940-00:21:36.960", arguments)
            spans = re.findall(r"between\(t,([\d.]+),([\d.]+)\)", str(arguments))
            self.assertEqual([(1293.940, 1296.960)], [(float(start), float(end)) for start, end in spans])

        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED, self._run_media_filter_fixture("batman_s01e15", check_output)
        )

    def test_remove_filtered_sub_orig_text_sub_filtered_sub_words_text(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg", mocks=[self._mock_ffmpeg_create_without_masks(1, mapped_stream_count=5, removed=True)]
        )
        profanity_filter.do_profanity_filter(mkv_path, filter_skip=True)

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__filter_hash_not_changed(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
                constants.K_OCR_SUBTITLE_VERSION: str(profanity_filter.OCR_SUBTITLE_VERSION),
            },
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__filter_version_changed(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_FILTER_VERSION: "0",
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
            },
        )
        extract = self._mock_ffmpeg_extract_subtitle_original_filtered_words(
            "needs_filtered.ssa.txt", "needs_filtered.ssa.txt", "needs_filtered.srt.txt"
        )

        def extract_timed_words(method_name, arguments, **kwargs):
            result = extract(method_name, arguments, **kwargs)
            previous = next(path for path in arguments if ".filtered.previous." in path)
            with open(previous, "r+") as handle:
                filtered = handle.read().replace("what the hell", "what ***")
                handle.seek(0)
                handle.write(filtered)
                handle.truncate()
            words = next(path for path in arguments if path.endswith(".words.srt"))
            pysrt.SubRipFile(
                items=[
                    pysrt.SubRipItem(index=i, text=word, start=start, end=end)
                    for i, (word, start, end) in enumerate(
                        [
                            ("Hey", 500, 800),
                            ("there", 800, 1100),
                            ("what", 4140, 4400),
                            ("the", 4400, 4600),
                            ("hell", 4600, 5000),
                        ],
                        start=1,
                    )
                ]
            ).save(words, encoding="utf-8")
            return result

        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                extract_timed_words,
                self._mock_ffmpeg_create_with_filtered_streams(
                    3, mapped_stream_count=8, expected_args=["between(t,4.4,5.125)"]
                ),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__audio2text_version_changed(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: "0",
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original_filtered(
                    "needs_filtered.ssa.txt", "needs_filtered.ssa.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(4, mapped_stream_count=8),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__audio2text_version_unchanged(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION)},
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_subtitle_original_filtered_words(
                    "needs_filtered.ssa.txt", "needs_filtered.ssa.txt", "needs_filtered.ssa.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(3, mapped_stream_count=8),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_transcribed_text_sub_filtered_sub_words_text__audio2text_subtitle_version_changed(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_transcribed_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_subtitle_original_words("needs_filtered.srt.txt"),
                self._mock_ffmpeg_extract_subtitle_filtered_words("needs_filtered.srt.txt", "needs_filtered.srt.txt"),
                self._mock_ffmpeg_create_with_filtered_streams(
                    4,
                    mapped_stream_count=8,
                    expected_args=[
                        f"{constants.K_AUDIO_TO_TEXT_SUBTITLE_VERSION}={profanity_filter.AUDIO_TO_TEXT_SUBTITLE_VERSION}"
                    ],
                ),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_transcribed__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_transcribed_noversion.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original("needs_filtered.srt.txt"),
                self._mock_ffmpeg_create_with_filtered_streams(4, mapped_stream_count=8),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_transcribed__notfiltered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_transcribed_noversion.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("not_filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original("not_filtered.ssa.txt"),
                self._mock_ffmpeg_create_without_masks(4, mapped_stream_count=5),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_none__no_subtitle_generated(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_unfiltered_sub_orig_none.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: "0",
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing(None),
            ],
        )
        tools.mkvpropedit = proc_invoker.MockProcInvoker(
            "mkvpropedit",
            mocks=[
                self._mock_mkvpropedit_tags(
                    expected_tags={constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION)}
                )
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_unfiltered_sub_orig_none_audio_orig_none__no_subtitle_generated(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_none_audio_none.json")
        tools.mkvpropedit = proc_invoker.MockProcInvoker("mkvpropedit", mocks=[self._mock_mkvpropedit_tags()])
        profanity_filter.do_profanity_filter(mkv_path)

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__audio2text_version_greater_than_current(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION + 1),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
            },
        )
        self.assertEqual(
            profanity_filter.CMD_RESULT_UNCHANGED, profanity_filter.do_profanity_filter(mkv_path), "return code"
        )

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__audio2text_version_greater_than_current_forced(
        self,
    ):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION + 1),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION),
                constants.K_FILTER_HASH: profanity_filter.compute_filter_hash(),
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original_filtered(
                    "needs_filtered.ssa.txt", "needs_filtered.ssa.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(4, mapped_stream_count=8),
            ],
        )
        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED,
            profanity_filter.do_profanity_filter(mkv_path, force=True),
            "return code",
        )

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__filter_version_greater_than_current(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION + 1),
                constants.K_FILTER_HASH: "",
            },
        )
        self.assertEqual(
            profanity_filter.CMD_RESULT_UNCHANGED, profanity_filter.do_profanity_filter(mkv_path), "return code"
        )

    def test_apply_filtered_sub_orig_text_sub_filtered_sub_words_text__filter_version_greater_than_current_forced(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe(
            "media_state_filtered_sub_orig_text_sub_filtered_sub_words_text.json",
            {
                constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
                constants.K_FILTER_VERSION: str(profanity_filter.FILTER_VERSION + 1),
                constants.K_FILTER_HASH: "",
            },
        )
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing(None),
                self._mock_ffmpeg_extract_subtitle_original_filtered_words(
                    "needs_filtered.ssa.txt", "needs_filtered.ssa.txt", "needs_filtered.srt.txt"
                ),
                self._mock_ffmpeg_create_with_filtered_streams(3, mapped_stream_count=8),
            ],
        )
        self.assertEqual(
            profanity_filter.CMD_RESULT_FILTERED,
            profanity_filter.do_profanity_filter(mkv_path, force=True),
            "return code",
        )

    def test_apply_unfiltered_sub_orig_text__mute_voice_channels__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_text.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                self._mock_ffmpeg_extract_subtitle_original("needs_filtered.ssa.txt"),
                {"method_name": "check_output", "result": self._read_file("../fixtures/ffmpeg-5-layouts.txt")},
                self._mock_ffmpeg_create_with_filtered_streams(4, mapped_stream_count=8),
            ],
        )
        profanity_filter.do_profanity_filter(mkv_path, mute_channels=config.MuteChannels.VOICE)

    def test_apply_unfiltered_sub_orig_image__mute_voice_channels__filtered(self):
        fd, mkv_path = tempfile.mkstemp(suffix=".mkv")
        os.close(fd)
        self._mock_ffprobe("media_state_unfiltered_sub_orig_image.json")
        tools.ffmpeg = proc_invoker.MockProcInvoker(
            "ffmpeg",
            mocks=[
                self._mock_ffmpeg_extract_dvdsub,
                self._mock_ffmpeg_extract_audio_for_transcribing("filtered.wav"),
                {"method_name": "check_output", "result": self._read_file("../fixtures/ffmpeg-5-layouts.txt")},
                self._mock_ffmpeg_create_with_filtered_streams(5, mapped_stream_count=9, expected_args=["pan=5.1"]),
            ],
        )
        tools.subtitle_edit = proc_invoker.MockProcInvoker(
            "subtitle-edit", mocks=[self._mock_subtitle_edit("needs_filtered.srt.txt")]
        )
        profanity_filter.do_profanity_filter(mkv_path, mute_channels=config.MuteChannels.VOICE)

    def test_is_ripped_from_media_true(self):
        with open("../fixtures/media_state_ripped.json", "rt") as f:
            input_info_json = json.load(f)
        self.assertTrue(is_ripped_from_media(input_info_json))

    def test_is_ripped_from_media_false(self):
        with open("../fixtures/media_state_unfiltered_sub_orig_image.json", "rt") as f:
            input_info_json = json.load(f)
        self.assertFalse(is_ripped_from_media(input_info_json))
