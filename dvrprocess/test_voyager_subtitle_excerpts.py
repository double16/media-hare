from pathlib import Path

import profanity_filter
import pysrt
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "subtitle_alignment"


# Pristine parsed fixtures, parsed once per process. Callers always get
# fresh SubRipItem/SubRipTime objects: fix_subtitle_audio_alignment mutates
# its input, and some tests mutate .ordinal in place, so clones must not
# share times with the cached pristine fixture. Cloning only the requested
# window avoids rebuilding (and discarding) the whole episode per test.
_pristine_srt: dict[Path, pysrt.SubRipFile] = {}


def excerpt(episode, stream, start_ms, end_ms):
    name = f"st_voyager_s01e{episode:02}"
    path = FIXTURES / name / f"{name}-{stream}.srt"
    if path not in _pristine_srt:
        _pristine_srt[path] = pysrt.open(path)
    return pysrt.SubRipFile(
        items=[
            pysrt.SubRipItem(
                index=cue.index,
                start=pysrt.SubRipTime.from_ordinal(cue.start.ordinal),
                end=pysrt.SubRipTime.from_ordinal(cue.end.ordinal),
                text=cue.text,
                position=cue.position,
            )
            for cue in _pristine_srt[path]
            if cue.start.ordinal < end_ms and cue.end.ordinal > start_ms
        ]
    )


@pytest.mark.parametrize("episode", [4, 9, 12, 13, 14])
def test_voyager_full_alignment_preserves_dvr_tokens_and_cue_order(episode):
    captions = excerpt(episode, "original", 0, 3_600_000)
    words = excerpt(episode, "words", 0, 3_600_000)

    def tokens(cues):
        return (match[0].casefold() for cue in cues for match in profanity_filter.DISPLAY_WORDS.finditer(cue.text))

    original = list(tokens(captions))
    profanity_filter.fix_subtitle_audio_alignment(captions, words)
    profanity_filter.extend_subtitle_display_times(captions)

    assert all(cue.start < cue.end for cue in captions)
    assert all(left.end <= right.start for left, right in zip(captions, captions[1:]))
    heard = tokens(captions)
    for token in original:
        assert any(token == actual for actual in heard), f"Missing DVR token {token!r}"


def test_cathexis_governess_keeps_following_captions_readable():
    captions = excerpt(12, "original", 100_000, 152_000)
    words = excerpt(12, "words", 100_000, 152_000)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)
    profanity_filter.extend_subtitle_display_times(captions)

    governess = next(cue for cue in captions if "GOVERNESS" in cue.text)
    following = next(cue for cue in captions if cue.text == "BY NEXT WEEK.")
    assert governess.text.casefold() == "i can make sure we have another governess"
    assert 117_340 <= following.start.ordinal <= 118_140
    assert following.duration.ordinal >= 700
    assert governess.end <= following.start


def test_phage_does_not_insert_restart_into_breakfast_cue():
    captions = excerpt(4, "original", 108_000, 124_000)
    words = excerpt(4, "words", 108_000, 124_000)
    expected = next(cue.text for cue in captions if "LITTLE BREAKFAST" in cue.text)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    assert next(cue.text for cue in captions if "LITTLE BREAKFAST" in cue.text) == expected


@pytest.mark.parametrize(
    ("episode", "start", "end"),
    [
        (4, 2_228_460, 2_244_700),
        (4, 3_294_779, 3_300_299),
        (13, 2_751_150, 2_756_750),
        (13, 3_498_780, 3_499_420),
    ],
)
def test_voyager_does_not_insert_speech_in_reviewed_silent_gaps(episode, start, end):
    captions = excerpt(episode, "original", start - 90_000, end + 15_000)
    words = excerpt(episode, "words", start - 90_000, end + 15_000)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    assert not [cue.text for cue in captions if start <= cue.start.ordinal < end]


def test_faces_recovers_ad_without_spurious_repeated_lead_in():
    captions = excerpt(13, "original", 1_700_000, 1_820_000)
    words = excerpt(13, "words", 1_700_000, 1_820_000)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    recovered = next(cue for cue in captions if "Don't believe me." in cue.text)
    assert recovered.text.startswith("Don't believe me.")


def test_faces_recovers_lawn_mower_line_with_usable_word_timings():
    captions = excerpt(13, "original", 1_200_000, 1_280_000)
    words = excerpt(13, "words", 1_200_000, 1_280_000)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    recovered = next(cue for cue in captions if "the lawn mower by" in cue.text.lower())
    assert abs(recovered.start.ordinal - 1_258_610) <= 400
    reference = excerpt(13, "combined", 1_258_610, 1_261_190)
    assert any(cue.text == "The lawn mower by Manscaped." for cue in reference)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(
            3_376_350,
            3_381_312,
            id="navage",
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason="Words mistranscribes the Naväge offer"),
        ),
        pytest.param(
            3_498_780,
            3_499_420,
            id="quiet-crying",
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason="Neither input captions the quiet crying"
            ),
        ),
    ],
)
def test_faces_reviewed_cue_text(start, end):
    captions = excerpt(13, "original", 0, 3_600_000)
    words = excerpt(13, "words", 0, 3_600_000)
    expected = excerpt(13, "combined", start, end)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    assert [cue.text for cue in captions if start <= cue.start.ordinal < end] == [
        cue.text for cue in expected if start <= cue.start.ordinal < end
    ]


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(
            148_000,
            151_000,
            id="sigh",
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason="Words renders a sigh as speech"),
        ),
        pytest.param(
            374_000,
            378_000,
            id="intro-music",
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason="Words inserts speech during intro music"
            ),
        ),
    ],
)
def test_cathexis_reviewed_passages_have_no_speech(start, end):
    captions = excerpt(12, "original", 0, 3_600_000)
    words = excerpt(12, "words", 0, 3_600_000)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    assert not [
        cue.text
        for cue in captions
        if start <= cue.start.ordinal < end
        and any(match.lastgroup == "word" for match in profanity_filter.DISPLAY_WORDS.finditer(cue.text))
    ]


def test_jetrel_question_marks_preserve_dvr_dialogue():
    captions = excerpt(14, "original", 600_000, 660_000)
    words = excerpt(14, "words", 600_000, 660_000)
    original = [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in captions]
    assert original and words and all(cue.text == "?" for cue in words)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    assert [(cue.start.ordinal, cue.end.ordinal, cue.text) for cue in captions] == original


def test_jetrel_recovers_dominos_offer_before_retimed_next_ad():
    captions = excerpt(14, "original", 290_000, 371_000)
    words = excerpt(14, "words", 290_000, 371_000)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)
    profanity_filter.extend_subtitle_display_times(captions)

    recovered = " ".join(cue.text.replace("\n", " ") for cue in captions if 344_000 <= cue.start.ordinal < 349_100)
    assert "for just $6.99 each this week only at Domino's." in recovered.replace("$6 .99", "$6.99")
    following = next(cue for cue in captions if "If you spit blood" in cue.text)
    assert abs(following.start.ordinal - 349_100) <= 400
    assert all(left.end <= right.start for left, right in zip(captions, captions[1:]))


def test_prime_factors_preserves_unanchored_cue_after_late_match():
    captions = excerpt(9, "original", 2_345_000, 2_375_000)
    words = excerpt(9, "words", 2_345_000, 2_375_000)
    cue = next(cue for cue in captions if "BEING JUDGED LIKE THIS" in cue.text)
    original = cue.start.ordinal, cue.end.ordinal

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    assert (cue.start.ordinal, cue.end.ordinal) == original


def test_prime_factors_omits_clipped_promo_sentence_start():
    captions = excerpt(9, "original", 195_000, 342_000)
    words = excerpt(9, "words", 195_000, 342_000)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    promo = next(cue for cue in captions if "game changer" in cue.text.lower())
    assert promo.text.endswith("game changer.")


@pytest.fixture(scope="module")
def filter_lists():
    return (profanity_filter.load_censor_list(), profanity_filter.load_stop_list(), profanity_filter.load_allow_list())


@pytest.mark.parametrize(
    ("start", "end", "text", "masked", "expected_spans"),
    [
        (
            1_363_300,
            1_365_980,
            "WHAT THE HELL\nIS GOING ON HERE?",
            "WHAT ***\nIS GOING ON HERE?",
            [(1_363_820, 1_364_320)],
        ),
        (
            2_453_018,
            2_454_853,
            "PUT UP ONE HELL\nOF A ROADBLOCK.",
            "PUT UP ONE ***\nOF A ROADBLOCK.",
            [(2_453_018, 2_454_853)],
        ),
    ],
)
def test_cathexis_phrase_mask_and_cue_fallback(start, end, text, masked, expected_spans, filter_lists):
    captions = excerpt(12, "original", start, end)
    assert any(cue.text == text for cue in captions)
    words = excerpt(12, "words", start, end)
    timeline = profanity_filter.CensorWordTimeline(words, "eng")

    filtered, stopped, ranges = profanity_filter._filter_text(*filter_lists, text)

    assert filtered == masked
    assert not stopped
    assert timeline.mute_spans(text, ranges, start, end) == expected_spans


def test_faces_preserves_piquant_and_stops_on_actual_match(filter_lists):
    captions = excerpt(13, "original", 400_000, 415_000)
    words = excerpt(13, "words", 400_000, 415_000)
    assert any(cue.text == "cunt." for cue in words)

    profanity_filter.fix_subtitle_audio_alignment(captions, words)

    piquant = next(cue for cue in captions if "PIQUANT" in cue.text)
    assert (piquant.text, False, []) == profanity_filter._filter_text(*filter_lists, piquant.text)
    assert not any("cunt" in cue.text.lower() for cue in captions)

    captions = excerpt(13, "original", 1_620_000, 1_633_000)
    words = excerpt(13, "words", 1_620_000, 1_633_000)
    profanity_filter.fix_subtitle_audio_alignment(captions, words)
    cue = next(cue for cue in captions if "VORACIOUS" in cue.text)
    masked, stopped, ranges = profanity_filter._filter_text(*filter_lists, cue.text)
    assert (masked, stopped) == ("***", True)
    timeline = profanity_filter.CensorWordTimeline(words, "eng")
    assert timeline.mute_spans(cue.text, ranges, cue.start.ordinal, cue.end.ordinal, stopped=stopped) == [
        (1_626_250, 1_629_650)
    ]
