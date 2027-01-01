import logging
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import profanity_filter
import pysrt
import pytest
from ass_parser import AssEvent


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Blade Runner's Words track ends 'undress' about 43 ms before the listener-marked endpoint. "
        "The residual signal may be background rain, the word ending, or both."
    ),
)
def test_blade_runner_undress_mute_covers_listener_marked_interval():
    # Absolute word timings from the Director's Cut, recorded in the research spot check.
    words = [
        ("so", 3_223_400, 3_223_600),
        ("they", 3_223_600, 3_223_680),
        ("can", 3_223_680, 3_223_920),
        ("watch", 3_223_920, 3_224_160),
        ("a", 3_224_160, 3_224_340),
        ("lady", 3_224_340, 3_224_600),
        ("undress.", 3_224_600, 3_225_180),
    ]
    text = "SO THEY CAN\nWATCH A LADY UNDRESS."
    start = text.index("UNDRESS")
    timeline = profanity_filter.CensorWordTimeline(
        [pysrt.SubRipItem(text=word, start=left, end=right) for word, left, right in words], "eng"
    )
    spans = timeline.mute_spans(text, [(start, start + len("UNDRESS"))], 3_225_022, 3_228_123, stopped=True)
    # Round the listener-marked interval outward to whole milliseconds.
    assert any(left <= 3_224_570 and right >= 3_225_224 for left, right in spans)


class ProfanityFilterTest(unittest.TestCase):
    def __init__(self, methodName: str = ...):
        super().__init__(methodName)
        self.censor_list = profanity_filter.load_censor_list()
        self.stop_list = profanity_filter.load_stop_list()
        self.allow_list = profanity_filter.load_allow_list()

    def test_skipping_a_filtered_input_clears_its_stale_filter_metadata(self):
        constants = profanity_filter.constants
        tags = {
            constants.K_FILTER_VERSION: "36",
            constants.K_FILTER_HASH: "old",
            constants.K_FILTER_STOPPED: "00:00:01.000-00:00:02.000",
            constants.K_MUTE_CHANNELS: "ALL",
        }
        info = {constants.K_FORMAT: {constants.K_TAGS: tags}}
        with (
            patch.object(profanity_filter.common, "write_mkv_tags") as write_tags,
            patch.object(profanity_filter.common, "should_replace_media_title", return_value=False),
        ):
            result = profanity_filter._tag_as_skipped(
                "movie.mkv", "tags.xml", info, dry_run=True, debug=False, verbose=False
            )
        self.assertEqual(profanity_filter.CMD_RESULT_MARKED, result)
        write_tags.assert_called_once_with(
            {constants.K_FILTER_SKIP: "true", constants.K_MEDIA_PROCESSOR: constants.V_MEDIA_PROCESSOR},
            "tags.xml",
        )
        self.assertEqual("36", tags[constants.K_FILTER_VERSION])

    def test_filter_text(self):
        """
        Tests for a phrase that also contains a single word
        """
        text = "he acts like a bad-ass most of the time"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("he acts like a *** most of the time", filtered)

    def test_filter_text_with_markup(self):
        """
        Tests for a phrase that also contains a single word in markup
        """
        text = "{\\an7}{\\pos(76,228)}it is a damn\\N{\\an7}{\\pos(153,243)}shame"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("{\\an7}{\\pos(76,228)}it is a ***\\N{\\an7}{\\pos(153,243)}shame", filtered)

    def test_filter_text2(self):
        """
        Tests for a single word censor
        """
        text = "it is a damn shame"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("it is a *** shame", filtered)

    def test_filter_text3(self):
        """
        Tests for a hypenated word
        """
        text = "the shit-storm will be terrible"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("the *** will be terrible", filtered)
        text = "the shit storm will be terrible"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("the *** will be terrible", filtered)
        text = "the shitstorm will be terrible"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("the *** will be terrible", filtered)
        text = "chickenshit coward"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("*** coward", filtered)
        text = "chicken-shit coward"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("*** coward", filtered)
        text = "give a shit"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("***", filtered)
        text = "give a chicken-shit"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("***", filtered)
        text = "give a chickenshit"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("***", filtered)

    def test_filter_text_with_markup2(self):
        """
        Tests for a single word censor in markup
        """
        text = "{\\an7}{\\pos(76,228)}what the\\N{\\an7}{\\pos(153,243)}hell is going on?"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("{\\an7}{\\pos(76,228)}what ***\\N{\\an7}{\\pos(153,243)}*** is going on?", filtered)

    def test_stop(self):
        text = "talking about boobs is a stop phrase!"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("***", filtered)

    def test_stop_with_markup(self):
        text = "{\\an7}{\\pos(76,228)}do not talk \\N{\\an7}{\\pos(153,243)}about boobs !"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("{\\an7}{\\pos(76,228)}***", filtered)

    def test_stop_no_subpattern(self):
        text = "talking about cockatiels is ok !"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("talking about cockatiels is ok !", filtered)

    def test_exclamation(self):
        text = "{\\an7}{\\pos(76,228)} God, what is this?"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("{\\an7}{\\pos(76,228)} *** what is this?", filtered)

    def test_exclamation2(self):
        text = "{\\an7}{\\pos(115,228)}\\h\\h\\h\\h\\h\\h\\h\\h{\\i1}\\hGod! you were--\\N{\\an7}{\\pos(115,243)}{\\i0} {\\i1} We totally got you--"
        expected = "{\\an7}{\\pos(115,228)}\\h\\h\\h\\h\\h\\h\\h\\h{\\i1}\\h*** you were--\\N{\\an7}{\\pos(115,243)}{\\i0} {\\i1} We totally got you--"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_quoted(self):
        text = '{\\an7}{\\pos(76,228)} "God, what is this?'
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual('{\\an7}{\\pos(76,228)} "*** what is this?', filtered)

    def test_exclamation_quoted2(self):
        text = r'{\an7}{\pos(38,28)} "God, we’ve never worked\N{\an7}{\pos(38,44)} in place like this before.'
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(
            r'{\an7}{\pos(38,28)} "*** we’ve never worked\N{\an7}{\pos(38,44)} in place like this before.', filtered
        )

    def test_exclamation_phrase(self):
        text = r"{\an7}{\pos(115,243)} Oh, my God."
        expected = r"{\an7}{\pos(115,243)} ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase2(self):
        text = r"{\\an7}{\\pos(86,243)}God..."
        expected = r"{\\an7}{\\pos(86,243)}***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase3(self):
        text = r"{\an7}{\pos(115,243)}God"
        expected = r"{\an7}{\pos(115,243)}***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase4(self):
        text = r"God"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase5(self):
        text = r"God!"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

        text = r"God damn it."
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

        text = r"Please God!"
        expected = r"Please God!"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

        text = r"Please! God damn it."
        expected = r"Please! ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

        text = r"Please! God damn it. I hate this hacker crap."
        expected = r"Please! *** I hate this hacker ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

        text = r"Please! God damn it.\nI hate this hacker crap."
        expected = r"Please! ***\nI hate this hacker ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase6(self):
        text = r" God"
        expected = r" ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"  God"
        expected = r"  ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase7(self):
        text = r"son of a ..."
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"son of a bitch"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"son of a gun"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"son-of-a-gun"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"son of..."
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase8(self):
        text = r"{\an7}{\pos(115,243)} My God, what happened?"
        expected = r"{\an7}{\pos(115,243)} *** what happened?"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase9(self):
        text = r"Yes! But, by God,"
        expected = r"Yes! But, ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase10(self):
        text = r"oh, god almighty, lady"
        expected = r"*** lady"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase11(self):
        text = r"god almighty!"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase12(self):
        text = r"oh, crap!"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"oh, crap"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"oh, darn"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"crap-hole"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"craphole"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"crap face"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase13(self):
        text = r"he blows"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"we blow"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"we absolutely blow"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"grow a pair"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"grew a pair"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase14(self):
        text = r"mad as hell"
        expected = r"mad as ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"what the hell"
        expected = r"what ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"ah hell"
        expected = r"ah ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase_wildcards1(self):
        text = r"What the f"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"What the f.."
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"What the fu.."
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"What the fu..!"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase_wildcards2(self):
        text = r"you screwed the pooch"
        expected = r"you ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"screw the pooch"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase_wildcards3(self):
        text = r"that kicks ass"
        expected = r"that ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"that kicks freakin ass"
        expected = r"that ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"thumbs up their asses"
        expected = r"thumbs ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"mofos"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"mofo"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"mo-fos"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_phrase_wildcards4(self):
        text = r"metal-dick"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"metal-dicks"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"metal dicks"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase1(self):
        text = r"God bless you."
        expected = r"God bless you."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase2(self):
        text = r"God\'s plan?"
        expected = r"God\'s plan?"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase3(self):
        text = r"{\\an7}{\\pos(38,228)}and pray for God’s\\N{\\an7}{\\pos(38,243)}protection."
        expected = r"{\\an7}{\\pos(38,228)}and pray for God’s\\N{\\an7}{\\pos(38,243)}protection."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase4(self):
        text = r"{\\an7}{\\pos(86,228)}Oh, thank God,\\N{\\an7}{\\pos(86,243)}I can’t wait."
        expected = r"{\\an7}{\\pos(86,228)}Oh, thank God,\\N{\\an7}{\\pos(86,243)}I can’t wait."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase5(self):
        text = r"Lord Tennison"
        expected = r"Lord Tennison"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase6(self):
        text = r"{\\an7}{\\pos(134,228)}\\h\\h\\h\\his not praying\\N{\\an7}{\\pos(134,243)}to Ugbuh, the bug god."
        expected = r"{\\an7}{\\pos(134,228)}\\h\\h\\h\\his not praying\\N{\\an7}{\\pos(134,243)}to Ugbuh, the bug god."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase7(self):
        text = r"son of a rich man"
        expected = r"son of a rich man"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase8(self):
        text = r"I am Kahmunrah. I am half god,"
        expected = r"I am Kahmunrah. I am half god,"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase9(self):
        text = r"{\\an7}{\\pos(134,228)}\\h\\h\\h\\his not praying\\N{\\an7}{\\pos(134,243)}to Ugbuh, the bug god."
        expected = r"{\\an7}{\\pos(134,228)}\\h\\h\\h\\his not praying\\N{\\an7}{\\pos(134,243)}to Ugbuh, the bug god."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_exclamation_allowed_phrase10(self):
        text = r"may god almighty help us"
        expected = r"may god almighty help us"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_substring(self):
        text = r"In a nutshell, as you know,"
        expected = r"In a nutshell, as you know,"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_substring2(self):
        text = r"Using a hellfire missile"
        expected = r"Using a hellfire missile"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_pre_filtered(self):
        """
        Some broadcasts have the subtitles filtered but not the audio
        """
        text = r"Not pre-filtered - - - -"
        expected = r"Not pre-filtered - - - -"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"pre-filtered !@#$%"
        expected = r"pre-filtered ***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"pre-filtered ***"
        expected = r"pre-filtered *** _"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"What happened ?!?"
        expected = r"What happened ?!?"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"rr --- Ooomp!"
        expected = r"rr --- Ooomp!"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r" GO MY LIMIT -- $1,300."
        expected = r" GO MY LIMIT -- $1,300."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"Yes!-- ipsum"
        expected = r"Yes!-- ipsum"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_single_quote(self):
        text = r"for Christ's sake"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_dot(self):
        text = r"where's my freakin' gun"
        expected = r"where's my *** gun"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_dot2(self):
        text = r"where's my freakin gun"
        expected = r"where's my *** gun"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

    def test_freaking(self):
        text = r"where's my freaking gun"
        expected = r"where's my *** gun"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

    def test_freaking_out(self):
        text = r"He's freaking out"
        expected = r"He's freaking out"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

        text = r"He's freaking out."
        expected = r"He's freaking out."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

        text = r"He's freaking me out."
        expected = r"He's freaking me out."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

        text = r"He's freaking the hell out."
        expected = r"He's *** out."
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

    def test_hypen1(self):
        text = r"piss-off"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)
        text = r"piss off"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

    def test_phrase_to_pattern_single_world(self):
        phrase = "^god$"
        pattern = profanity_filter.phrase_to_pattern(phrase)
        # print(pattern)
        self.assertFalse(re.search(pattern, "half god,", re.IGNORECASE))

    def test_dot_splat(self):
        text = r"take your clothes off"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"take all your clothes off"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"take all your damn clothes off"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"take off your clothes"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"take off all your clothes"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"take off your damn clothes"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"take off his clothes"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"take off her clothes"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)

    def test_multiple_occurances(self):
        """
        Tests for multiple occurances of the same phrase
        """
        text = "it is a damn shame, a damn shame"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual("it is a *** shame, a *** shame", filtered)

    # TODO:
    # def test_mother1(self):
    #     text = r'I can help you, Mother.'
    #     expected = r'I can help you, Mother.'
    #     filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
    #     self.assertEqual(expected, filtered)

    def test_extra_words(self):
        text = r"up your butt"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"up your butt"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_sucks(self):
        text = r"that sucks"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"that really sucks"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        text = r"Don\'t suck your thumb"
        expected = r"Don\'t suck your thumb"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)

    def test_space_or_hypen(self):
        text = r"cock a doodle doo"
        expected = r"cock a doodle doo"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)
        text = r"cock-a-doodle-doo"
        expected = r"cock-a-doodle-doo"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

    def test_regex_pipe(self):
        text = r"your dick"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"your pecker"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertTrue(stopped)
        text = r"dickhead"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)
        text = r"pecker-head"
        expected = r"***"
        filtered, stopped = profanity_filter.filter_text(self.censor_list, self.stop_list, self.allow_list, text)
        self.assertEqual(expected, filtered)
        self.assertFalse(stopped)

    def test_dictionary_check_scores_repeated_words_and_rejects_sparse_long_transcripts(self):
        grammar = SimpleNamespace(ruleIssueType="grammar", ruleId="SUBJECT_VERB_AGREEMENT")
        typo = SimpleNamespace(ruleIssueType="misspelling", ruleId="MORFOLOGIK_RULE_EN_US")
        language_tool = Mock()
        language_tool.check.side_effect = {"hello": [grammar], "wrng": [typo]}.__getitem__
        words = pysrt.SubRipFile(items=[pysrt.SubRipItem(text="hello, hello wrng!", end=1000)])

        with tempfile.TemporaryDirectory() as directory:
            captions = Path(directory) / "captions.srt"
            words.save(captions, encoding="utf-8")
            with patch.object(profanity_filter, "_get_lang_tool", return_value=language_tool):
                self.assertEqual(67.0, profanity_filter.words_in_dictionary_pct(captions, "eng", 30))
                self.assertEqual(0.0, profanity_filter.words_in_dictionary_pct(captions, "eng", 700))
            self.assertEqual(
                ["hello", "wrng", "hello", "wrng"],
                [args.args[0] for args in language_tool.check.call_args_list],
            )
            with patch.object(profanity_filter, "_get_lang_tool", return_value=None):
                self.assertEqual(100.0, profanity_filter.words_in_dictionary_pct(captions, "eng", 30))

    def test_spellchecker_en(self):
        spell_checker = profanity_filter.get_spell_checker("en")
        self.assertTrue(spell_checker.spell("dog"), "dog")
        self.assertTrue(spell_checker.spell("cat"), "cat")
        self.assertFalse(spell_checker.spell("dron"), "dron")
        self.assertTrue(spell_checker.spell("peloton"), "peloton")
        self.assertTrue(spell_checker.spell("activewear"), "activewear")
        self.assertTrue(spell_checker.spell("amongst"), "amongst")

    def test_spellchecker_caches_repeated_words(self):
        class FakeLangTool:
            def __init__(self):
                self.checked = []

            def check(self, word):
                self.checked.append(word)
                if word == "dron":
                    return [SimpleNamespace(ruleIssueType="misspelling", ruleId="MORFOLOGIK_RULE_EN_US")]
                if word == "weird":
                    return [SimpleNamespace(ruleIssueType="other", ruleId="MORFOLOGIK_RULE_EN_US")]
                if word == "typo":
                    return [SimpleNamespace(ruleIssueType="misspelling", ruleId="OTHER_RULE")]
                return []

        lang_tool = FakeLangTool()
        spell_checker = profanity_filter.LangToolSpellchecker(lang_tool)
        # Positive: a clean word is cached; a repeated lookup does not
        # re-query LanguageTool.
        self.assertTrue(spell_checker.spell("dog"))
        self.assertTrue(spell_checker.spell("dog"))
        # Negative: a MORFOLOGIK misspelling is cached as False.
        self.assertFalse(spell_checker.spell("dron"))
        self.assertFalse(spell_checker.spell("dron"))
        # Non-misspelling matches, and misspellings from other rules, stay True.
        self.assertTrue(spell_checker.spell("weird"))
        self.assertTrue(spell_checker.spell("typo"))
        self.assertEqual(["dog", "dron", "weird", "typo"], lang_tool.checked)
        # Cache keys are exact strings: a differently-cased word re-queries.
        self.assertTrue(spell_checker.spell("Dog"))
        self.assertEqual(["dog", "dron", "weird", "typo", "Dog"], lang_tool.checked)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.DEBUG)
    unittest.main()


class CensorWordTimelineTest(unittest.TestCase):
    def mute(self, text, words, *, stop=(), allow=(), start=0, end=2000, padding=0):
        censor = [
            re.compile(profanity_filter.phrase_to_pattern(phrase), re.IGNORECASE)
            for phrase in ("awful dreadful", "awful", "dreadful")
        ]
        _, stopped, ranges = profanity_filter._filter_text(censor, stop, allow, text)
        timeline = profanity_filter.CensorWordTimeline(
            [pysrt.SubRipItem(text=word, start=left, end=right) for word, left, right in words], "eng"
        )
        return timeline.mute_spans(text, ranges, start, end, stopped=stopped, matched_padding_ms=padding)

    def test_annotation_preservation_requires_complete_clean_dialogue(self):
        stop = [re.compile(profanity_filter.phrase_to_pattern("awful"), re.IGNORECASE)]
        text = "Look here.\n(awful noise)"
        cases = (
            ([("Look", 0, 500), ("here", 500, 1000)], True),
            ([("here", 500, 1000)], False),
            ([("Look", 0, 250), ("here", 250, 500), ("awful", 500, 1000)], False),
            ([("Look", 0, 500), ("here", 500, 900)], False),
        )
        for words, expected in cases:
            with self.subTest(words=words):
                timeline = profanity_filter.CensorWordTimeline(
                    [pysrt.SubRipItem(text=word, start=start, end=end) for word, start, end in words], "eng"
                )
                self.assertEqual(
                    expected, profanity_filter._is_unspoken_trailing_annotation(text, [], stop, [], timeline, 0, 1000)
                )

    def test_ass_annotation_preservation_with_trailing_display_time(self):
        stop = [re.compile(profanity_filter.phrase_to_pattern("awful"), re.IGNORECASE)]
        text = r"{\an7}{\pos(76,197)}Look here.\N{\an7}\h[awful noise]"
        words = [pysrt.SubRipItem(text="Look", start=0, end=200), pysrt.SubRipItem(text="here", start=200, end=500)]
        timeline = profanity_filter.CensorWordTimeline(words, "eng")
        is_unspoken = profanity_filter._is_unspoken_trailing_annotation
        self.assertTrue(is_unspoken(text, [], stop, [], timeline, 0, 1750))
        self.assertFalse(is_unspoken(text, [], stop, [], timeline, 0, 2100))
        self.assertFalse(is_unspoken(text.replace("Look", "Awful"), [], stop, [], timeline, 0, 1750))
        words.append(pysrt.SubRipItem(text="awful", start=500, end=800))
        self.assertFalse(is_unspoken(text, [], stop, [], profanity_filter.CensorWordTimeline(words, "eng"), 0, 1750))

    def test_firearm_phrases_use_standard_allow_list(self):
        stop = [re.compile(profanity_filter.phrase_to_pattern(word), re.IGNORECASE) for word in ("cocks", "awful")]
        allow = profanity_filter.load_allow_list()
        captions = (r"{\an7}\h(COCKS PISTOL)", "[Cocks the rifle]", "[ Cocks Weapon ]", "He cocks a pistol.")
        for caption in captions:
            with self.subTest(caption=caption):
                self.assertEqual((caption, False), profanity_filter.filter_text([], stop, allow, caption))
        for caption in ("(Cocks)", "(Cocks pistol) That's awful."):
            with self.subTest(caption=caption):
                self.assertTrue(profanity_filter.filter_text([], stop, allow, caption)[1])

    def test_mute_repairs_unique_cue_edge_match(self):
        words = [("How", 100, 200), ("awful", 200, 360), ("Yes", 360, 400)]
        self.assertEqual([(200, 360)], self.mute("How awful", words, start=100, end=250))
        self.assertEqual([(200, 360)], self.mute("How awful", words, start=250, end=365))
        timeline = profanity_filter.CensorWordTimeline(
            [pysrt.SubRipItem(text=word, start=left, end=right) for word, left, right in words], "eng"
        )
        self.assertEqual([(100, 360)], timeline.mute_spans("How awful", [(4, 9)], 100, 250, stopped=True))
        self.assertEqual([(100, 250)], timeline.mute_spans("That awful", [(5, 10)], 100, 250, stopped=True))
        self.assertEqual([(100, 250)], timeline.mute_spans("How awful Yes", [(4, 9)], 100, 250, stopped=True))

    def test_stop_mute_relocates_displaced_cue_with_exact_context(self):
        words = [
            pysrt.SubRipItem(text=word, start=index * 100, end=(index + 1) * 100)
            for index, word in enumerate("That was a truly awful mistake".split(), start=1)
        ]
        timeline = profanity_filter.CensorWordTimeline(words, "eng")
        self.assertEqual(
            [(100, 700)], timeline.mute_spans("That was a truly awful mistake", [(17, 22)], 900, 1300, stopped=True)
        )
        self.assertEqual(
            [(900, 1300)], timeline.mute_spans("a truly awful mistake", [(8, 13)], 900, 1300, stopped=True)
        )

    def test_stop_mute_recovers_boundary_with_clean_transcript_edits(self):
        stop = [re.compile(profanity_filter.phrase_to_pattern("awful"), re.IGNORECASE)]
        text = "This really was a truly awful"
        heard = "This honestly was a very truly awful Next"
        words = [(word, index * 100, (index + 1) * 100) for index, word in enumerate(heard.split())]
        self.assertEqual([(0, 700)], self.mute(text, words, start=0, end=650, stop=stop))
        for invalid in (
            words[:6] + [("different", 600, 700)] + words[7:],
            words[:6] + [("awful", 600, 600)] + words[7:],
            words[:5] + [("truly", 2000, 2100), ("awful", 2100, 2200)],
            words[:7] + [("Next", 675, 800)],
            words + [(word, left + 900, right + 900) for word, left, right in words],
        ):
            with self.subTest(words=invalid):
                self.assertEqual([(0, 650)], self.mute(text, invalid, start=0, end=650, stop=stop))

    def test_stop_recovery_folds_clean_accents_and_checks_neighboring_cues(self):
        caption = "This exposé was a truly awful"
        words = [
            pysrt.SubRipItem(text=word, start=index * 100, end=(index + 1) * 100)
            for index, word in enumerate("This expose was a truly awful".split())
        ]
        timeline = profanity_filter.CensorWordTimeline(words, "eng")
        original = pysrt.SubRipItem(text=caption, start=0, end=450)
        neighbor = pysrt.SubRipItem(text="truly awful", start=400, end=600)
        facade = profanity_filter.subtitle.new_subtitle_file_facade
        events = [event for _, event in facade(pysrt.SubRipFile(items=[original, neighbor])).events()]
        ranges = [(caption.index("awful"), len(caption))]
        self.assertEqual([(0, 450)], timeline.mute_event(events, 0, caption, ranges, None, stopped=True))
        neighbor.text = "Independent dialogue"
        self.assertEqual([(0, 600)], timeline.mute_event(events, 0, caption, ranges, None, stopped=True))
        self.assertEqual(450, original.end.ordinal)
        self.assertEqual([(0, 600)], timeline.mute_event(events[:1], 0, caption, ranges, None, stopped=True))
        self.assertEqual(600, original.end.ordinal)

    def test_audit_allow_list_exceptions_keep_genuine_stop_matches(self):
        lists = (
            profanity_filter.load_censor_list(),
            profanity_filter.load_stop_list(),
            profanity_filter.load_allow_list(),
        )
        for text in ("ALBA GU BRA!", "The breasts of\nSheba", "Get it up there!", "Don't jump, you’re still a virgin."):
            with self.subTest(text=text):
                self.assertEqual((text, False), profanity_filter.filter_text(*lists, text))
        for text in (
            "I wore a bra.",
            "I saw her breasts.",
            "You better get it up.",
            "I'll jump you.",
            "I slept with him.",
        ):
            with self.subTest(text=text):
                self.assertTrue(profanity_filter.filter_text(*lists, text)[1])

    def test_displaced_word_mute_requires_unique_ordered_context(self):
        tokens = "we heard you call that awful thing again".split()
        words = [(word, i * 150, (i + 1) * 150) for i, word in enumerate(tokens, start=1)]
        text = "we heard you call that awful thing again"
        self.assertEqual([(900, 1050)], self.mute(text, words, start=5000, end=6200))
        self.assertEqual([(900, 1050)], self.mute(text.replace("call", "say"), words, start=5000, end=6200))
        self.assertEqual([(900, 1050)], self.mute(text.replace("you ", ""), words, start=5000, end=6200))
        self.assertEqual([(5000, 6200)], self.mute(text.replace("heard you", "saw them"), words, start=5000, end=6200))
        repeated = words + [(word, left + 2000, right + 2000) for word, left, right in words]
        self.assertEqual([(5000, 6200)], self.mute(text, repeated, start=5000, end=6200))
        gapped = words[:3] + [(word, left + 2000, right + 2000) for word, left, right in words[3:]]
        self.assertEqual([(5000, 6200)], self.mute(text, gapped, start=5000, end=6200))

    def test_displaced_mute_rejects_unreliable_context_and_partial_overlap(self):
        tokens = "we heard you call that awful dreadful thing again".split()
        words = [(word, i * 400, (i + 1) * 400) for i, word in enumerate(tokens)]
        text = " ".join(tokens)
        self.assertEqual([(2000, 2800)], self.mute(text, words, start=4200, end=5000))
        self.assertEqual([(2450, 3200)], self.mute(text, words, start=2450, end=3200))
        words[4] = ("that", 1600, 2400)
        self.assertEqual([(4200, 5000)], self.mute(text, words, start=4200, end=5000))

    def test_currency_expansion_keeps_local_target_matching(self):
        words = [("Pay", 100, 200), ("one", 200, 350), ("dollar", 350, 550), ("awful", 550, 750)]
        self.assertEqual([(550, 750)], self.mute("Pay $1 awful", words))
        self.assertEqual([(0, 2000)], self.mute("Pay $25 awful", words))

    def test_displaced_short_target_at_recording_start_clamps_padding(self):
        tokens = "awful thing happened just this morning".split()
        words = [(word, 110 + (i - 1) * 150, 110 + i * 150) for i, word in enumerate(tokens)]
        words[0] = ("awful", 40, 110)
        self.assertEqual([(0, 110)], self.mute(" ".join(tokens), words, start=5000, end=6200))

    def test_displaced_caption_moves_only_when_it_fits_between_neighbors(self):
        tokens = "i don't think that sounds awful today".split()
        words = [
            pysrt.SubRipItem(text=word, start=i * 150, end=(i + 1) * 150) for i, word in enumerate(tokens, start=1)
        ]
        timeline = profanity_filter.CensorWordTimeline(words, "eng")
        text = "i don■t think that sounds awful today"
        left = text.index("awful")
        for facade_type, event_type in (
            (profanity_filter.subtitle.AssElementFacade, AssEvent),
            (profanity_filter.subtitle.SubripElementFacade, pysrt.SubRipItem),
        ):
            with self.subTest(format=facade_type):
                previous, cue, following = (facade_type(event_type()) for _ in range(3))
                for event, start, end in ((previous, 0, 100), (cue, 5000, 6200), (following, 6300, 6400)):
                    event.set_start(start)
                    event.set_end(end)
                events = [previous, cue, following]
                ranges = [(left, left + 5)]
                self.assertEqual([(900, 1050)], timeline.mute_event(events, 1, text, ranges, None, stopped=False))
                self.assertEqual((150, 1200), (cue.start(), cue.end()))
                cue.set_start(5000)
                cue.set_end(6200)
                previous.set_end(1200)
                self.assertEqual([(900, 1050)], timeline.mute_event(events, 1, text, ranges, None, stopped=False))
                self.assertEqual((5000, 6200), (cue.start(), cue.end()))

    def test_zero_duration_word_must_be_inside_a_contiguous_mute(self):
        words = [("That", 0, 100), ("awful", 100, 250), ("dreadful", 250, 250), ("idea", 250, 400), ("Yes", 400, 500)]
        timeline = profanity_filter.CensorWordTimeline(
            [pysrt.SubRipItem(text=word, start=left, end=right) for word, left, right in words], "eng"
        )
        text = "That awful dreadful idea"
        self.assertEqual([(100, 400)], timeline.mute_spans(text, [(5, 24)], 0, 500))
        self.assertEqual([(0, 500)], timeline.mute_spans(text, [(5, 18)], 0, 500))
        self.assertEqual([(0, 500)], timeline.mute_spans(text, [(11, 24)], 0, 500))

    def test_mute_keeps_fallback_for_repeated_or_overlapping_edge_match(self):
        words = [("How", 100, 200), ("awful", 200, 360), ("How", 500, 600), ("awful", 600, 800)]
        self.assertEqual([(100, 200)], self.mute("How awful", words, start=100, end=200))
        overlap = [("How", 100, 200), ("awful", 200, 360), ("Yes", 350, 420)]
        self.assertEqual([(100, 200)], self.mute("How awful", overlap, start=100, end=200))

    def test_stop_mute_rejects_unreliable_timing_and_unmatched_stop_text(self):
        caption = "That was a truly awful mistake"
        stop_range = [(17, 22)]
        original_span = [(900, 1300)]
        entries = [(word, index * 100, (index + 1) * 100) for index, word in enumerate(caption.split(), start=1)]
        alternatives = {
            "following word overlaps": [*entries, ("Next", 650, 880)],
            "timed cue is distant": [(word, left + 3200, right + 3200) for word, left, right in entries],
            "empty token inside cue": [*entries, ("...", 430, 460)],
            "first word has zero duration": [("That", 100, 100), *entries[1:]],
        }
        for reason, words in alternatives.items():
            with self.subTest(reason=reason):
                timeline = profanity_filter.CensorWordTimeline(
                    [pysrt.SubRipItem(text=word, start=left, end=right) for word, left, right in words], "eng"
                )
                self.assertEqual(original_span, timeline.mute_spans(caption, stop_range, 900, 1300, stopped=True))

        timeline = profanity_filter.CensorWordTimeline(
            [pysrt.SubRipItem(text=word, start=left, end=right) for word, left, right in entries], "eng"
        )
        self.assertEqual(original_span, timeline.mute_spans(caption, [], 900, 1300, stopped=True))
        self.assertEqual(
            original_span,
            timeline.mute_spans(caption + "!", [(len(caption), len(caption) + 1)], 900, 1300, stopped=True),
        )
        self.assertEqual([(450, 650)], timeline.mute_spans(caption, stop_range, 450, 650, stopped=True))

    def test_aligned_mute_preserves_adjacent_dialogue(self):
        fixture_id = "synthetic_delayed_dialogue"
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "subtitle_alignment" / fixture_id
        captions = pysrt.open(fixture / f"{fixture_id}-original.srt")
        words = pysrt.open(fixture / f"{fixture_id}-words.srt")
        profanity_filter.fix_subtitle_audio_alignment(captions, words)
        cue = captions[0]
        masked, stopped, ranges = profanity_filter._filter_text(
            profanity_filter.load_censor_list(),
            profanity_filter.load_stop_list(),
            profanity_filter.load_allow_list(),
            cue.text,
        )
        self.assertEqual("Well *** today.", masked)
        self.assertFalse(stopped)
        ((start, end),) = profanity_filter.CensorWordTimeline(words, "eng").mute_spans(
            cue.text, ranges, cue.start.ordinal, cue.end.ordinal
        )
        # The synthetic source places the target at 1650 ms between two separate speech clips.
        self.assertLessEqual(1350, start)
        self.assertLessEqual(start, 1650)
        self.assertGreaterEqual(end, 2050)
        self.assertLessEqual(end, 2350)

    def test_enterprise_mute_preserves_dialogue_around_contraction(self):
        fixture = (
            Path(__file__).resolve().parents[1] / "fixtures" / "profanity_filter" / "st_enterprise_s01e02_contraction"
        )
        captions = pysrt.open(fixture / "original.srt")
        words = pysrt.open(fixture / "words.srt")
        projection = {}
        profanity_filter.fix_subtitle_audio_alignment(captions, words, projected_speech=projection)
        cue = next(cue for cue in captions if cue.text == "What the hell is that\nsupposed to mean?")
        masked, stopped, ranges = profanity_filter._filter_text(
            profanity_filter.load_censor_list(),
            profanity_filter.load_stop_list(),
            profanity_filter.load_allow_list(),
            cue.text,
        )
        self.assertEqual("What *** is that\nsupposed to mean?", masked)
        self.assertFalse(stopped)
        spans = profanity_filter.CensorWordTimeline(words, "eng").mute_spans(
            cue.text, ranges, cue.start.ordinal, cue.end.ordinal, projection.get(id(cue))
        )
        ((start, end),) = spans
        # Original audio confirms the target between the preserved parts of "What" and "that".
        self.assertLessEqual(start, 2_622_140)
        self.assertGreaterEqual(end, 2_622_360)
        self.assertGreaterEqual(start, 2_622_020)
        self.assertLessEqual(end, 2_622_380)

    def test_word_intervals(self):
        words = [
            ("well", 100, 180),
            ("awful", 200, 310),
            ("dreadful", 350, 400),
            ("and", 450, 500),
            ("awful", 550, 660),
        ]
        self.assertEqual([(200, 400), (550, 660)], self.mute(r"{\an7}Well awful dreadful\Nand awful", words))
        self.assertEqual([(200, 400)], self.mute("Dreadful awful", [("dreadful", 200, 310), ("awful", 350, 400)]))
        self.assertEqual([(200, 310)], self.mute("Well awful", words, end=325))
        self.assertEqual([(325, 400)], self.mute("Dreadful and", words, start=325, end=520))

    def test_matched_padding_uses_gaps_and_preserves_fallback(self):
        words = [("well", 100, 180), ("awful", 200, 350), ("day", 410, 510)]
        self.assertEqual([(180, 410)], self.mute("Awful", words, start=200, end=350, padding=130))
        self.assertEqual([(200, 350)], self.mute("Dreadful", words, start=200, end=350, padding=130))
        words[2] = ("day", 340, 510)
        self.assertEqual([(180, 350)], self.mute("Awful", words, start=200, end=340, padding=130))

    def test_short_word_gets_bounded_lead_in(self):
        words = [("a", 380, 500), ("awful", 500, 580), ("day", 580, 800)]
        self.assertEqual([(420, 580)], self.mute("a awful day", words))
        boundary_words = [("a", 700, 820), ("awful", 820, 920), ("day", 920, 1060)]
        self.assertEqual([(760, 920)], self.mute("a awful day", boundary_words))
        self.assertEqual([(470, 580)], self.mute("awful day", words, start=470))

    def test_one_uncensored_substitution_preserves_word_timing(self):
        words = [("people", 100, 180), ("that", 180, 200), ("say", 200, 250), ("awful", 250, 400)]
        self.assertEqual([(250, 400)], self.mute("People who say awful", words))
        self.assertEqual([(0, 2000)], self.mute("People who find awful", words))
        self.assertEqual([(0, 2000)], self.mute("People that say dreadful", words))

    def test_full_cue_fallback(self):
        for text, words in [
            ("Well awful", []),
            ("Well awful dreadful", [("well", 100, 180), ("awful", 200, 300)]),
            ("Awful", [("awful", 200, 300), ("awful", 350, 450)]),
            ("Awful @#$", [("awful", 200, 300)]),
        ]:
            with self.subTest(text=text, words=words):
                self.assertEqual([(0, 2000)], self.mute(text, words))
        self.assertEqual(
            [(0, 2000)], self.mute("Well awful", [("well", 100, 180), ("awful", 200, 300)], stop=[re.compile("Well")])
        )

    def test_mute_uses_projected_speech_only_when_target_is_missing(self):
        words = [
            pysrt.SubRipItem(text=word, start=start, end=end)
            for word, start, end in [("awful", 200, 300), ("day", 400, 500)]
        ]
        timeline = profanity_filter.CensorWordTimeline(words, "eng")
        self.assertEqual([(100, 550)], timeline.mute_spans("What a dreadful day", [(7, 15)], 0, 600, (100, 550)))
        self.assertEqual([(0, 600)], timeline.mute_spans("Awful awful day", [(0, 11)], 0, 600, (100, 550)))
        self.assertEqual([(0, 600)], timeline.mute_spans("What a dreadful day", [(7, 15)], 0, 600, (550, 100)))

    def test_mute_rejects_punctuation_and_suspicious_transcript_boundaries(self):
        word = pysrt.SubRipItem(text="the", start=100, end=950)
        timeline = profanity_filter.CensorWordTimeline([word], "eng")
        self.assertFalse(timeline.has_exact_dialogue("the", 100, 950))
        self.assertEqual([(0, 1000)], timeline.mute_spans("the", [(0, 3)], 0, 1000))
        self.assertEqual([(0, 1000)], timeline.mute_spans("the!", [(3, 4)], 0, 1000))

    def test_allowed_word_does_not_get_an_interval(self):
        words = [("awful", 200, 300), ("weather", 350, 400), ("dreadful", 450, 500)]
        self.assertEqual([(400, 500)], self.mute("Awful weather dreadful", words, allow=[re.compile("Awful weather")]))


def _subtitle_stream(tags):
    return {"codec_type": "subtitle", "codec_name": "subrip", "tags": tags}


class OriginalProvenanceTest(unittest.TestCase):
    def provenance(self, tags, global_version=None):
        return profanity_filter.original_subtitle_provenance(_subtitle_stream(tags), global_version)

    def test_missing_stream_has_no_provenance(self):
        self.assertIsNone(profanity_filter.original_subtitle_provenance(None))

    def test_ocr_marker_takes_precedence_over_audio_tags(self):
        tags = {"OCR_SUBTITLE": "1", "AUDIO2TEXT_SUBTITLE": "3"}
        self.assertIs(profanity_filter.OriginalProvenance.OCR, self.provenance(tags))

    def test_version_tags_mean_transcribed(self):
        self.assertIs(profanity_filter.OriginalProvenance.TRANSCRIBED, self.provenance({"AUDIO2TEXT_SUBTITLE": "6"}))
        self.assertIs(profanity_filter.OriginalProvenance.TRANSCRIBED, self.provenance({"AUDIO2TEXT_VERSION": "3"}))

    def test_legacy_notes_with_global_version_mean_transcribed(self):
        # Knowing (2009): stream carries AUDIO2TEXT_NOTES but no version tags,
        # while the global AUDIO2TEXT_VERSION is current.
        tags = {"AUDIO2TEXT_NOTES": "whisper(model=medium)"}
        self.assertIs(
            profanity_filter.OriginalProvenance.TRANSCRIBED,
            self.provenance(tags, global_version=str(profanity_filter.AUDIO_TO_TEXT_VERSION)),
        )

    def test_notes_without_global_version_is_human(self):
        self.assertIs(
            profanity_filter.OriginalProvenance.HUMAN, self.provenance({"AUDIO2TEXT_NOTES": "whisper(model=medium)"})
        )

    def test_untagged_stream_is_human(self):
        self.assertIs(profanity_filter.OriginalProvenance.HUMAN, self.provenance({"language": "eng"}))
        self.assertIs(profanity_filter.OriginalProvenance.HUMAN, self.provenance({}))


class NeedWordsTranscribedTest(unittest.TestCase):
    current = str(profanity_filter.AUDIO_TO_TEXT_VERSION)

    def test_missing_words_stream(self):
        self.assertTrue(profanity_filter.need_words_transcribed(None, self.current, False))

    def test_words_stream_current_tag_is_current(self):
        words = _subtitle_stream({"title": "Words", "AUDIO2TEXT_VERSION": self.current})
        self.assertFalse(profanity_filter.need_words_transcribed(words, None, False))

    def test_words_stream_stale_tag_wins_over_current_global(self):
        words = _subtitle_stream({"title": "Words", "AUDIO2TEXT_VERSION": "0"})
        self.assertTrue(profanity_filter.need_words_transcribed(words, self.current, False))

    def test_untagged_words_stream_falls_back_to_global(self):
        words = _subtitle_stream({"title": "Words"})
        self.assertFalse(profanity_filter.need_words_transcribed(words, self.current, False))
        self.assertTrue(profanity_filter.need_words_transcribed(words, "0", False))
        self.assertTrue(profanity_filter.need_words_transcribed(words, None, False))

    def test_non_numeric_versions_are_stale_not_a_crash(self):
        words = _subtitle_stream({"title": "Words", "AUDIO2TEXT_VERSION": "unknown"})
        self.assertTrue(profanity_filter.need_words_transcribed(words, self.current, False))
        self.assertTrue(profanity_filter.need_words_transcribed(_subtitle_stream({}), "unknown", False))

    def test_force_always_transcribes(self):
        words = _subtitle_stream({"title": "Words", "AUDIO2TEXT_VERSION": self.current})
        self.assertTrue(profanity_filter.need_words_transcribed(words, self.current, True))
