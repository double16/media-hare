import copy
import logging
import os
import re
import tempfile
import unittest
from difflib import SequenceMatcher
from itertools import zip_longest
from pathlib import Path
from typing import Union

import profanity_filter
import pysrt
import pytest
from ass_parser import AssEventList, AssFile, read_ass
from common import s_to_ts, subtitle
from pysrt import SubRipFile
from thefuzz import fuzz

# Pristine parsed fixtures, parsed once per process. Callers always get a
# mutable copy: fix_subtitle_audio_alignment mutates its input, and some
# tests mutate SubRipTime.ordinal in place, so clones must not share
# SubRipTime objects (or AssFile objects) with the cached pristine fixture.
_srt_fixture_cache: dict[str, SubRipFile] = {}
_ass_fixture_cache: dict[str, AssFile] = {}


def _clone_subrip_file(subtitle_file: SubRipFile) -> SubRipFile:
    return SubRipFile(
        items=[
            pysrt.SubRipItem(
                index=item.index,
                start=pysrt.SubRipTime.from_ordinal(item.start.ordinal),
                end=pysrt.SubRipTime.from_ordinal(item.end.ordinal),
                text=item.text,
                position=item.position,
            )
            for item in subtitle_file
        ]
    )


def _cached_srt(path: Path) -> SubRipFile:
    key = str(path)
    if key not in _srt_fixture_cache:
        _srt_fixture_cache[key] = pysrt.open(path)
    return _clone_subrip_file(_srt_fixture_cache[key])


def _cached_ass(path: Path) -> AssFile:
    key = str(path)
    if key not in _ass_fixture_cache:
        _ass_fixture_cache[key] = read_ass(subtitle.clean_ssa(path))
    return copy.deepcopy(_ass_fixture_cache[key])


class SubtitleAlignmentTest(unittest.TestCase):
    def __init__(self, methodName: str = ...):
        super().__init__(methodName)
        self.event_re = re.compile(r"Dialogue: \d,")
        self.alignment_re = re.compile(r",\d\d:\d\d:\d\d[.]\d\d\d,\d\d:\d\d:\d\d[.]\d\d\d,")

    @pytest.fixture(autouse=True)
    def inject_fixtures(self, caplog):
        self._caplog = caplog
        self._caplog.set_level(logging.INFO)

    def _read_subtitle(self, filename: str) -> Union[AssFile, SubRipFile]:
        p = Path(f"../fixtures/{filename}")
        if filename.endswith(".srt"):
            return _cached_srt(p)
        else:
            return _cached_ass(p)

    def _read_words_srt(self, filename: str) -> SubRipFile:
        return _cached_srt(Path(f"../fixtures/{filename}"))

    def _assert_alignment(self, aligned_filename: str, original_filename: str, words_filename: str):
        original = subtitle.new_subtitle_file_facade(self._read_subtitle(original_filename))
        words = self._read_words_srt(words_filename)
        original_text = [event.text() for _, event in original.events()]
        changed, _ = profanity_filter.fix_subtitle_audio_alignment(original.file, words, should_add_new_events=False)
        self.assertEqual(original_text, [event.text() for _, event in original.events()])
        actual_fd, actual_path = tempfile.mkstemp(
            prefix=aligned_filename.split("aligned.")[0],
            suffix=".actual-aligned." + aligned_filename.split("aligned.")[1],
        )
        os.close(actual_fd)
        original.write(Path(actual_path))
        log_path = os.path.join(os.path.dirname(actual_path), aligned_filename.split("-aligned.")[0] + ".log")
        # log_path = actual_path.replace('.ssa', '.log').replace('.srt', '.log')
        with open(log_path, "w") as f:
            f.write(self._caplog.text)
        print(f"Wrote actual aligned file to {actual_path}, log to {log_path}")

        self.assertEqual(True, changed, "fix_subtitle_audio_alignment should have returned changed")
        previous = None
        for event_idx, event in original.events():
            self.assertLess(event.start(), event.end(), f"Event {event_idx} should have positive duration")
            if previous is not None:
                self.assertLessEqual(previous.end(), event.start(), f"Event {event_idx} overlaps previous")
            previous = event

    def _compare_subtitles(
        self, expected_alignment: subtitle.SubtitleFileFacade, original: subtitle.SubtitleFileFacade
    ) -> tuple[int, list]:
        expected_alignment_events = list(map(lambda e: e[1], expected_alignment.events()))
        failed = []
        original_count = 0
        for idx, actual_event in original.events():
            original_count += 1
            if idx < len(expected_alignment_events):
                expected_event = expected_alignment_events[idx]
                expected_start_diff = abs(expected_event.start() - actual_event.start())
                if actual_event.text() != expected_event.text():
                    failed.append(
                        (
                            s_to_ts(expected_event.start() / 1000),
                            s_to_ts(actual_event.start() / 1000),
                            expected_start_diff,
                            f"Event mismatch {idx}: '{actual_event.text()}' != '{expected_event.text()}'",
                        )
                    )
                    if fuzz.ratio(actual_event.text(), expected_event.text()) < 96:
                        break
                if expected_start_diff > 400:
                    failed.append(
                        (
                            s_to_ts(expected_event.start() / 1000),
                            s_to_ts(actual_event.start() / 1000),
                            expected_start_diff,
                            f"Start event {idx}: '{actual_event.text()}'",
                        )
                    )
                expected_end_diff = abs(expected_event.end() - actual_event.end())
                if expected_end_diff > 400:
                    failed.append(
                        (
                            s_to_ts(expected_event.end() / 1000),
                            s_to_ts(actual_event.end() / 1000),
                            expected_end_diff,
                            f"End event {idx}: '{actual_event.text()}'",
                        )
                    )
            else:
                failed.append(
                    (
                        0,
                        s_to_ts(actual_event.start() / 1000),
                        actual_event.start(),
                        f"Missing event {idx}: '{actual_event.text()}'",
                    )
                )
        failed.sort(key=lambda e: e[2], reverse=True)
        return original_count, failed

    def _assert_idempotent(self, original_filename: str, words_filename: str):
        original = self._read_subtitle(original_filename)
        words = self._read_words_srt(words_filename)
        changed1, _ = profanity_filter.fix_subtitle_audio_alignment(original, words, should_add_new_events=False)

        def snapshot():
            return [
                (event.start(), event.end(), event.text())
                for _, event in subtitle.new_subtitle_file_facade(original).events()
            ]

        once = snapshot()
        changed2, _ = profanity_filter.fix_subtitle_audio_alignment(original, words, should_add_new_events=False)
        self.assertEqual(once, snapshot())
        log_fd, log_path = tempfile.mkstemp(
            prefix=original_filename.split("-original.")[0] + "-aligned.", suffix=".log"
        )
        os.write(log_fd, self._caplog.text.encode("utf-8"))
        os.close(log_fd)
        print(f"idempotent log at {log_path}")
        self.assertEqual(True, changed1, "fix_subtitle_audio_alignment should have returned changed for first run")
        self.assertEqual(False, changed2, "fix_subtitle_audio_alignment should have returned unchanged for second run")

    def test_bones_s02e01(self):
        self._assert_alignment("bones-s02e01-aligned.ssa", "bones-s02e01-original.ssa", "bones-s02e01-words.srt")

    def test_bones_s02e11(self):
        self._assert_alignment("bones-s02e11-aligned.ssa", "bones-s02e11-original.ssa", "bones-s02e11-words.srt")

    def test_idempotent_bones_s02e11(self):
        self._assert_idempotent("bones-s02e11-original.ssa", "bones-s02e11-words.srt")

    def test_house_s03e07(self):
        self._assert_alignment("house-s03e07-aligned.ssa", "house-s03e07-original.ssa", "house-s03e07-words.srt")

    def test_idempotent_house_s03e07(self):
        self._assert_idempotent("house-s03e07-original.ssa", "house-s03e07-words.srt")

    def test_meninblack(self):
        self._assert_alignment("men-in-black-aligned.srt", "men-in-black-original.srt", "men-in-black-words.srt")

    def test_idempotent_meninblack(self):
        self._assert_idempotent("men-in-black-original.srt", "men-in-black-words.srt")

    @staticmethod
    def _combined_tokens(text: str) -> list[str]:
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*|♪", text.casefold().replace("’", "'"))

    def _assert_combined(
        self,
        episode: str,
        timing_cues: tuple[str, ...],
        *,
        verify_second_pass=False,
        word_variants=(),
        expected_failure_windows=(),
        cue_prefix_variants=(),
    ):
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "subtitle_alignment" / episode
        actual = _cached_srt(fixture / f"{episode}-original.srt")
        words = _cached_srt(fixture / f"{episode}-words.srt")
        expected = _cached_srt(fixture / f"{episode}-combined.srt")

        profanity_filter.fix_subtitle_audio_alignment(actual, words, should_add_new_events=True)

        if verify_second_pass:
            before = [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in actual]
            changed, stats = profanity_filter.fix_subtitle_audio_alignment(actual, words)
            self.assertEqual(before, [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in actual], stats)
            self.assertFalse(changed, stats)

        profanity_filter.extend_subtitle_display_times(actual)

        failures = []
        for index, cue in enumerate(actual):
            if cue.start >= cue.end:
                failures.append(f"Cue {index + 1} has nonpositive duration")
            if index and actual[index - 1].end > cue.start:
                failures.append(f"Cue {index + 1} overlaps")

        def compare_text(cue):
            return not any(start <= cue.start.ordinal < end for start, end in expected_failure_windows)

        expected_tokens = [
            (word, cue.start) for cue in expected if compare_text(cue) for word in self._combined_tokens(cue.text)
        ]
        actual_tokens = []
        for cue in actual:
            if not compare_text(cue):
                continue
            text = cue.text
            for start, end, variant, reference in cue_prefix_variants:
                if start <= cue.start.ordinal < end and text.startswith(variant):
                    text = reference + text[len(variant) :]
            for word in self._combined_tokens(text):
                word = next(
                    (
                        reference
                        for start, end, variant, reference in word_variants
                        if start <= cue.start.ordinal < end and word == variant
                    ),
                    word,
                )
                actual_tokens.append((word, cue.start))

        def context(tokens, index):
            if index >= len(tokens):
                return "<end of subtitles>"
            nearby = " ".join(word for word, _ in tokens[max(0, index - 3) : index + 6])
            return f"{tokens[index][1]} [{nearby}]"

        for index, (want, got) in enumerate(zip_longest(expected_tokens, actual_tokens)):
            if want is None or got is None or want[0] != got[0]:
                failures.append(
                    f"Text differs at token {index + 1}. Expected {context(expected_tokens, index)}, "
                    f"got {context(actual_tokens, index)}"
                )
                if episode.startswith("st_voyager_"):
                    matcher = SequenceMatcher(
                        None, [word for word, _ in expected_tokens], [word for word, _ in actual_tokens], autojunk=False
                    )
                    for operation, left, right, start, end in matcher.get_opcodes():
                        if operation == "equal":
                            continue
                        when = expected_tokens[min(left, len(expected_tokens) - 1)][1]
                        want_text = " ".join(word for word, _ in expected_tokens[left:right])
                        got_text = " ".join(word for word, _ in actual_tokens[start:end])
                        failures.append(f"{when} {operation}: {want_text!r} -> {got_text!r}")
                break

        for text in timing_cues:
            tokens = self._combined_tokens(text)
            reference = [cue for cue in expected if self._combined_tokens(cue.text) == tokens]
            if len(reference) != 1:
                failures.append(f"Timing cue must identify one reference cue: {text!r}")
                continue
            options = [cue for cue in actual if self._combined_tokens(cue.text) == tokens]
            if not options:
                failures.append(f"Timing cue is missing from aligned output: {text!r}")
                continue
            target = reference[0]
            match = min(options, key=lambda cue: abs(cue.start.ordinal - target.start.ordinal))
            for edge in ("start", "end"):
                difference = getattr(match, edge).ordinal - getattr(target, edge).ordinal
                if abs(difference) > 400:
                    failures.append(f"Cue {edge} differs by {difference:+d} ms: {text!r}")

        if failures:
            self.fail("\n".join(failures))

    def test_display_duration(self):
        for text, original, gap_limit, expected in (
            ("Word", 200, None, 1000),
            ("One two three", 200, None, 1000),
            ("word " * 10, 200, None, 3000),
            ("word " * 14, 200, None, 4000),
            ("word " * 14, 5000, None, 5000),
            ("Word", 400, 600, 600),
            ("Word", 400, 400, 400),
            ("Word", 400, 350, 400),
            ("", 200, None, 200),
        ):
            with self.subTest(text=text, original=original, gap_limit=gap_limit):
                cue = pysrt.SubRipItem(start={"milliseconds": 0}, end={"milliseconds": original}, text=text)
                cues = SubRipFile([cue])
                if gap_limit is not None:
                    cues.append(
                        pysrt.SubRipItem(
                            start={"milliseconds": gap_limit}, end={"milliseconds": gap_limit + 1000}, text="Next"
                        )
                    )
                profanity_filter.extend_subtitle_display_times(cues)
                self.assertEqual(expected, cue.end.ordinal)
                self.assertEqual(0, cue.start.ordinal)
                self.assertEqual(text, cue.text)
                if gap_limit is not None:
                    self.assertEqual(gap_limit, cues[1].start.ordinal)

    def test_display_duration_counts_unmasked_words_and_caps_final_cue(self):
        text = r"{\an8}<i>[DOOR SLAMS]</i>\NOne two three four five six seven eight ♪"
        count = profanity_filter.subtitle_display_word_count(text)
        self.assertEqual(10, count)
        cue = pysrt.SubRipItem(end={"milliseconds": 200}, text="***")
        profanity_filter.extend_subtitle_display_times(SubRipFile([cue]), [count], media_duration_ms=2500)
        self.assertEqual(2500, cue.end.ordinal)

    def test_display_duration_round_trip(self):
        ass = read_ass(Path("../fixtures/bones-s02e01-original.ssa"))
        ass.events = AssEventList()
        for extension, data in (
            ("srt", SubRipFile()),
            ("ass", ass),
        ):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as directory:
                track = subtitle.new_subtitle_file_facade(data)
                for index, start in enumerate((0, 650)):
                    cue = track.insert(index)
                    cue.set_index(index + 1)
                    cue.set_start(start)
                    cue.set_end(start + 200)
                    cue.set_text("Hello")
                profanity_filter.extend_subtitle_display_times(data)
                path = Path(directory) / f"captions.{extension}"
                track.write(path)
                result = subtitle.open_subtitle_file_facade(path)
                self.assertEqual([(0, 650), (650, 1650)], [(cue.start(), cue.end()) for _, cue in result.events()])

    def test_combined_synthetic_delayed_dialogue(self):
        self._assert_combined("synthetic_delayed_dialogue", ("Well damn today.",))

    def test_combined_perrymason_s05e02_opening(self):
        self._assert_combined(
            "perrymason_s05e02_opening",
            (
                "ALL RIGHT, MRS. MURDOCK,\nALL RIGHT. NOW, PLEASE,",
                "DO YOU OR DON'T YOU LIVE\nIN THAT NEIGHBORHOOD?",
                "WELL, LET ME SEE NOW.",
            ),
        )

    def test_combined_batman_s01e01(self):
        self._assert_combined("batman_s01e01", ("Don't mention it, Mr. Harris.", "A million dollars.", "I care."))

    def test_combined_batman_s01e20_word_boundary(self):
        # The aligner retimes the affected cue but retains the source word split.
        self._assert_combined(
            "batman_s01e20_word_boundary",
            (
                "Never again to face deprivation.",
                "- We are rich, Catwoman.",
            ),
            expected_failure_windows=((1_295_000, 1_300_000),),
        )

    def test_combined_batman_s01e03_preserves_caption_word(self):
        self._assert_combined("batman_s01e03_corkscrews", ("It'll be a sad\nday for corkscrews",))

    def test_combined_batman_s01e12_clincher(self):
        self._assert_combined(
            "batman_s01e12_clincher", ("- But how do we stop him?",), expected_failure_windows=((1_312_500, 1_314_000),)
        )

    def test_combined_batman_s01e34_twitch_again(self):
        self._assert_combined(
            "batman_s01e34_twitch_again",
            (
                "- Poor fellow.",
                "- But he was kidnapped.",
            ),
            expected_failure_windows=((665_700, 667_000),),
        )

    def test_combined_batman_s01e34_easy_it(self):
        self._assert_combined(
            "batman_s01e34_easy_it",
            (
                "the biggest eye opener\nthey've ever had.",
                "my phone or my receiver.",
            ),
            expected_failure_windows=((1_524_000, 1_526_000),),
        )

    def test_combined_st_tng_s01e01(self):
        self._assert_combined(
            "st_tng_s01e01",
            (
                "My orders are to examine Farpoint",
                "I recognize this court system",
                "We do exactly what we'd do if this Q never existed.",
            ),
            verify_second_pass=True,
        )

    def test_combined_tng_the_battle(self):
        self._assert_combined("st_tng_s01e09", ("Beamed himself to the Stargazer.",))

    def test_combined_tng_angel_one(self):
        self._assert_combined("st_tng_s01e14", ("to stimulate or enhance sexual pleasure.",))

    def test_combined_tng_11001001(self):
        self._assert_combined(
            "st_tng_s01e15", ("Picard. Access.",), word_variants=((1_844_000, 1_849_000, "binars", "bynars"),)
        )

    def test_combined_tng_when_the_bough_breaks(self):
        self._assert_combined(
            "st_tng_s01e17",
            ("The Elite Special Investigations Unit. " "We're the cops. He's busting the bad guys",),
            cue_prefix_variants=((2_918_000, 2_920_000, "The Well", "Well"),),
        )

    def test_combined_tng_well_always_have_paris(self):
        self._assert_combined("st_tng_s01e24", ("The truth.",))

    def test_combined_tng_the_neutral_zone(self):
        self._assert_combined(
            "st_tng_s01e26", ("Welcome to the 24th century.",), cue_prefix_variants=((0, 1, "Star date", "Stardate"),)
        )

    def test_combined_zorro_s01e01(self):
        self._assert_combined(
            "zorro_s01e01",
            (
                "I shall miss these daily bouts!",
                "Those who can't pay are flogged and thrown into prison.",
                "Fugitive shot while attempting to escape.",
            ),
        )

    def test_combined_zorro_s01e32_music(self):
        self._assert_combined(
            "zorro_s01e32_music",
            (
                "Oh, we meet again, señor.",
                "[whip cracks]",
                "[suspenseful music playing]",
            ),
        )

    def test_merge_recovers_repeated_speech_over_music(self):
        captions = SubRipFile(items=[self._srt_item(1, 2000, 5000, "[music playing]")])
        words = SubRipFile(
            items=[
                self._srt_item(index, start, start + 240, "Go.") for index, start in enumerate((2400, 2700, 3000), 1)
            ]
        )

        profanity_filter.fix_subtitle_audio_alignment(captions, words)

        self.assertEqual(["[music playing]\nGo. Go. Go."], [cue.text for cue in captions])

    def test_combined_perrymason_s05e01(self):
        self._assert_combined(
            "perrymason_s05e01",
            (
                "More violence in Derrick Flats",
                "Include Boyd Alison in that group",
                "Our circulation has gone into orbit.",
            ),
        )

    def test_combined_voyager_phage(self):
        self._assert_combined(
            "st_voyager_s01e04",
            ("OF COURSE I'M INTERESTED.",),
            word_variants=(
                (2_309_000, 2_322_000, "bluetooth", "bluechew"),
                (2_745_000, 2_760_000, "bluetooth", "bluechew"),
            ),
        )

    def test_combined_voyager_prime_factors(self):
        self._assert_combined(
            "st_voyager_s01e09",
            ("I DON'T ENJOY BEING JUDGED LIKE THIS.",),
            word_variants=(
                (1_291_000, 1_297_000, "echincar", "eckankar"),
                (2_547_000, 2_554_000, "chum", "chime"),
                (3_168_000, 3_173_000, "chom", "chime"),
                (3_195_000, 3_214_000, "satva", "saatva"),
            ),
        )

    @pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="Full Voyager merge differs from the combined reference"
    )
    def test_combined_voyager_cathexis(self):
        self._assert_combined("st_voyager_s01e12", ("BY NEXT WEEK.",))

    def test_combined_voyager_faces(self):
        self._assert_combined(
            "st_voyager_s01e13",
            ("IT IS RATHER... PIQUANT.",),
            word_variants=(
                (1_258_000, 1_262_000, "landscape", "manscaped"),
                (1_747_000, 1_753_000, "china", "chime"),
            ),
            expected_failure_windows=((3_376_350, 3_381_312), (3_498_780, 3_499_420)),
        )

    def test_combined_voyager_jetrel(self):
        self._assert_combined(
            "st_voyager_s01e14",
            (
                "THE DISEASE ATTACKS ITS VICTIMS ON A MOLECULAR LEVEL.",
                "If you spit blood when you brush,",
            ),
        )

    def test_combined_enterprise_recovers_missing_word(self):
        self._assert_combined(
            "st_enterprise_s01e02_missing_that",
            (
                "It would be unwise to discharge that weapon in this room.",
                "What goes on here?",
                "May I call you John?",
                "Am I supposed to be impressed that you know my name?",
                "I've learned a great deal about you--",
            ),
        )

    def test_combined_enterprise_recovers_missing_sentence_lead_in(self):
        self._assert_combined(
            "st_enterprise_s01e02_missing_lead_in",
            (
                "Any direction.",
                "I really don't want to have to carry you out of here.",
                "You okay?",
            ),
        )

    def test_numbers_s01e05_preserves_both_thumb_cues(self):
        episode = "numbers_s01e05"
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "subtitle_alignment" / episode
        actual = _cached_srt(fixture / f"{episode}-original.srt")
        words = _cached_srt(fixture / f"{episode}-words.srt")
        expected = _cached_srt(fixture / f"{episode}-combined.srt")

        profanity_filter.fix_subtitle_audio_alignment(actual, words)
        profanity_filter.extend_subtitle_display_times(actual)

        def thumb_cues(subtitles):
            return [
                (cue.start.ordinal, cue.end.ordinal, self._combined_tokens(cue.text))
                for cue in subtitles
                if "thumb" in self._combined_tokens(cue.text)
            ]

        reference = thumb_cues(expected)
        self.assertEqual(2, len(reference))
        self.assertEqual(reference, thumb_cues(actual))

    @staticmethod
    def _srt_item(index: int, start_ms: int, end_ms: int, text: str) -> pysrt.SubRipItem:
        return pysrt.SubRipItem(
            index=index,
            start=pysrt.SubRipTime.from_ordinal(start_ms),
            end=pysrt.SubRipTime.from_ordinal(end_ms),
            text=text,
        )

    def test_sequence_alignment_prefers_order_over_current_repeated_phrase(self):
        original = SubRipFile(
            items=[
                self._srt_item(1, 5000, 5700, "I love you"),
                self._srt_item(2, 5000, 6200, "I love you too"),
            ]
        )
        words = SubRipFile(
            items=[
                self._srt_item(1, 0, 100, "i"),
                self._srt_item(2, 200, 400, "love"),
                self._srt_item(3, 500, 700, "you"),
                self._srt_item(4, 5000, 5100, "i"),
                self._srt_item(5, 5200, 5400, "love"),
                self._srt_item(6, 5500, 5700, "you"),
                self._srt_item(7, 6000, 6200, "too"),
            ]
        )

        changed, _ = profanity_filter.fix_subtitle_audio_alignment(original, words, should_add_new_events=False)

        self.assertTrue(changed)
        self.assertEqual(0, original[0].start.ordinal)
        self.assertEqual(700, original[0].end.ordinal)
        self.assertEqual(5000, original[1].start.ordinal)
        self.assertEqual(6200, original[1].end.ordinal)

    def test_alignment_prefers_clean_span_over_large_silence_span(self):
        # The first three words form a matching phrase split by a 2800ms
        # gap, so that span is ineligible; the clean span at 12000ms is used.
        original = SubRipFile(items=[self._srt_item(1, 10000, 12000, "Alpha bravo charlie.")])
        words = SubRipFile(
            items=[
                self._srt_item(1, 10000, 10200, "alpha"),
                self._srt_item(2, 13000, 13200, "bravo"),
                self._srt_item(3, 13400, 13600, "charlie"),
                self._srt_item(4, 12000, 12200, "alpha"),
                self._srt_item(5, 12400, 12600, "bravo"),
                self._srt_item(6, 12800, 13000, "charlie"),
            ]
        )

        changed, _ = profanity_filter.fix_subtitle_audio_alignment(original, words, should_add_new_events=False)

        self.assertTrue(changed)
        self.assertEqual(12000, original[0].start.ordinal)
        self.assertEqual(13000, original[0].end.ordinal)

    def test_alignment_rejects_span_crossing_large_silence(self):
        # Only a span with a 2800ms gap matches the cue, so timing is kept.
        original = SubRipFile(items=[self._srt_item(1, 10000, 12000, "Alpha bravo.")])
        words = SubRipFile(
            items=[
                self._srt_item(1, 10000, 10200, "alpha"),
                self._srt_item(2, 13000, 13200, "bravo"),
            ]
        )

        changed, _ = profanity_filter.fix_subtitle_audio_alignment(original, words, should_add_new_events=False)

        self.assertFalse(changed)
        self.assertEqual(10000, original[0].start.ordinal)
        self.assertEqual(12000, original[0].end.ordinal)

    def test_alignment_allows_gap_at_large_silence_limit(self):
        # A gap of exactly SILENCE_FOR_NEW_SENTENCE * 2 is not large.
        original = SubRipFile(items=[self._srt_item(1, 10000, 12000, "Alpha bravo charlie.")])
        words = SubRipFile(
            items=[
                self._srt_item(1, 10000, 10200, "alpha"),
                self._srt_item(2, 12600, 12800, "bravo"),
                self._srt_item(3, 13000, 13200, "charlie"),
            ]
        )

        changed, _ = profanity_filter.fix_subtitle_audio_alignment(original, words, should_add_new_events=False)

        self.assertTrue(changed)
        self.assertEqual(10000, original[0].start.ordinal)
        self.assertEqual(13200, original[0].end.ordinal)

    def test_merge_recovers_gaps_and_preserves_dvr_substitutions(self):
        original = SubRipFile(
            items=[
                self._srt_item(1, 2000, 3200, "We are ready to go."),
                self._srt_item(2, 15000, 15900, "Visit Farpoint today."),
            ]
        )
        speech = [
            (0, "opening words"),
            (2000, "we are almost ready to go"),
            (7000, "an extended commercial break"),
            (12000, "the"),
            (15000, "visit powerpoint today"),
            (18000, "closing words"),
        ]
        words = SubRipFile(
            items=[
                self._srt_item(index, start + offset * 220, start + offset * 220 + 300, word)
                for index, (start, phrase) in enumerate(speech, 1)
                for offset, word in enumerate(phrase.split())
            ]
        )
        changed, _ = profanity_filter.fix_subtitle_audio_alignment(original, words)
        self.assertTrue(changed)
        self.assertEqual(
            [
                "Opening words.",
                "We are almost ready to go.",
                "An extended commercial break.",
                "Visit Farpoint today.",
                "Closing words.",
            ],
            [cue.text for cue in original],
        )
        once = [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in original]
        changed, _ = profanity_filter.fix_subtitle_audio_alignment(original, words)
        self.assertFalse(changed)
        self.assertEqual(once, [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in original])

    def test_alignment_stats_measure_dialogue_coverage_and_offset_jumps(self):
        original = SubRipFile(
            items=[
                self._srt_item(1, 700, 1700, "Open the door."),
                self._srt_item(2, 3500, 4500, "[footsteps]"),
                self._srt_item(3, 5000, 6500, "♪ Theme song ♪"),
                self._srt_item(4, 8500, 9500, "Close the window."),
                self._srt_item(5, 18000, 19000, "Missing dialogue."),
            ]
        )
        words = SubRipFile(
            items=[
                self._srt_item(i, start, start + 200, word)
                for i, (start, word) in enumerate(
                    [
                        (1000, "open"),
                        (1250, "the"),
                        (1500, "door"),
                        (10000, "close"),
                        (10250, "the"),
                        (10500, "window"),
                    ],
                    1,
                )
            ]
        )
        _, stats = profanity_filter.fix_subtitle_audio_alignment(original, words)
        metrics = dict(re.findall(r"(\w+)=([\w./]+)", stats))
        self.assertEqual(
            {
                "confidence": "75.0",
                "dialogue_words": "8",
                "matched_words": "6",
                "dialogue_cues": "3",
                "fully_anchored_cues": "2",
                "start_anchors": "2",
                "max_offset_jump_ms": "1200",
            },
            metrics,
        )

    def test_merge_preserves_recurring_name_and_discards_duplicate_word(self):
        original = SubRipFile(
            items=[
                self._srt_item(1, 1000, 2200, "ADAM YORK IS HERE."),
                self._srt_item(2, 5000, 6200, "ADAM YORK HAS LEFT."),
                self._srt_item(3, 9000, 10200, "THE MONEY IS GONE."),
            ]
        )
        words = SubRipFile(
            items=[
                self._srt_item(i, start + j * 220, start + j * 220 + 180, word)
                for i, (start, phrase) in enumerate(
                    [
                        (1000, "adam new york is here"),
                        (5000, "adam york has just left"),
                        (9000, "the the money is gone"),
                    ],
                    1,
                )
                for j, word in enumerate(phrase.split())
            ]
        )
        profanity_filter.fix_subtitle_audio_alignment(original, words)
        self.assertEqual(
            ["ADAM YORK IS HERE.", "ADAM YORK HAS just LEFT.", "THE MONEY IS GONE."], [cue.text for cue in original]
        )

    def test_merge_skips_fragment_attached_to_following_caption(self):
        original = SubRipFile(
            items=[
                self._srt_item(1, 1000, 2000, "I will leave now."),
                self._srt_item(2, 6000, 7000, "Towards the nearest town."),
            ]
        )
        words = SubRipFile(
            items=[
                self._srt_item(i, start + j * 250, start + j * 250 + 250, word)
                for i, (start, phrase) in enumerate(
                    [
                        (1000, "i will leave now"),
                        (5000, "blown away from home"),
                        (6000, "towards the nearest town"),
                    ],
                    1,
                )
                for j, word in enumerate(phrase.split())
            ]
        )
        profanity_filter.fix_subtitle_audio_alignment(original, words)
        self.assertEqual(["I will leave now.", "Towards the nearest town."], [cue.text for cue in original])

    def test_merge_checks_dvr_gap_before_recovering_speech(self):
        for end, following_start, expected in [
            (7000, 7035, ["Sale ends today.", "Welcome back everyone."]),
            (20000, 20035, ["Sale ends today.", "This is a commercial.", "Welcome back everyone."]),
        ]:
            with self.subTest(original_end=end):
                original = SubRipFile(
                    items=[
                        self._srt_item(1, 1000, end, "Sale ends today."),
                        self._srt_item(2, following_start, following_start + 750, "Welcome back everyone."),
                    ]
                )
                words = SubRipFile(
                    items=[
                        self._srt_item(i, start + j * 250, start + j * 250 + 200, word)
                        for i, (start, phrase) in enumerate(
                            [
                                (1000, "sale ends today"),
                                (5000, "this is a commercial"),
                                (following_start + 1500, "welcome back everyone"),
                            ],
                            1,
                        )
                        for j, word in enumerate(phrase.split())
                    ]
                )
                profanity_filter.fix_subtitle_audio_alignment(original, words)
                self.assertEqual(expected, [cue.text for cue in original])

    def test_transcribed_word_normalization_preserves_exact_homonym(self):
        self.assertEqual(["too"], profanity_filter._transcribed_word_to_plain_tokens("too"))

    def test_subtitle_text_to_plain(self):
        self.assertEqual(
            ["worked there for fifteen years", "worked there four fifteen years"],
            profanity_filter._subtitle_text_to_plain("Worked there for 15 years."),
        )
        self.assertEqual(
            ["it costs twenty three dollar zero cents"],
            profanity_filter._subtitle_text_to_plain("It costs $23"),
        )
        self.assertEqual(
            ["pet scan can't determine that with certainty"],
            profanity_filter._subtitle_text_to_plain("pet scan can’t determine that with certainty"),
        )
        self.assertEqual(
            [
                "call eight hundred five fifty five one thousand two hundred and twelve",
                "call eight hundred five fifty five one two one two",
                "call eight hundred five fifty five twelve twelve",
                "call eight hundred five five five one thousand two hundred and twelve",
                "call eight hundred five five five one two one two",
                "call eight hundred five five five twelve twelve",
                "call eight hundred five hundred and fifty five one thousand two hundred and " "twelve",
                "call eight hundred five hundred and fifty five one two one two",
                "call eight hundred five hundred and fifty five twelve twelve",
                "call eight zero five fifty five one thousand two hundred and twelve",
                "call eight zero five fifty five one two one two",
                "call eight zero five fifty five twelve twelve",
                "call eight zero five five five one thousand two hundred and twelve",
                "call eight zero five five five one two one two",
                "call eight zero five five five twelve twelve",
                "call eight zero five hundred and fifty five one thousand two hundred and " "twelve",
                "call eight zero five hundred and fifty five one two one two",
                "call eight zero five hundred and fifty five twelve twelve",
                "call eight zero zero five fifty five one thousand two hundred and twelve",
                "call eight zero zero five fifty five one two one two",
                "call eight zero zero five fifty five twelve twelve",
                "call eight zero zero five five five one thousand two hundred and twelve",
                "call eight zero zero five five five one two one two",
                "call eight zero zero five five five twelve twelve",
                "call eight zero zero five hundred and fifty five one thousand two hundred " "and twelve",
                "call eight zero zero five hundred and fifty five one two one two",
                "call eight zero zero five hundred and fifty five twelve twelve",
            ],
            profanity_filter._subtitle_text_to_plain("Call (800) 555-1212"),
        )

    def test_full_transcription1(self):
        words_srt = self._read_words_srt("rp_s01e01.words.srt.txt")
        expected_subtitle = subtitle.open_subtitle_file_facade(Path("../fixtures/rp_s01e01.srt.txt"))
        subtitle_items = profanity_filter.srt_words_to_sentences(words_srt, "eng")
        subtitle_fd, subtitle_path = tempfile.mkstemp(prefix="rp_s01e01.", suffix=".srt")
        os.close(subtitle_fd)
        SubRipFile(items=subtitle_items, path=subtitle_path).save(subtitle_path, "utf-8")
        print(f"Wrote transcribed subtitle to {subtitle_path}")
        original_count, failed = self._compare_subtitles(
            expected_subtitle, subtitle.open_subtitle_file_facade(Path(subtitle_path))
        )
        self.assertEqual(0, len(failed), str(failed) + "\n" + str(len(failed)) + "/" + str(original_count * 2))
