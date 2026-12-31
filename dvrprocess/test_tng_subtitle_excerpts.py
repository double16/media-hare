from pathlib import Path

import profanity_filter as pf
import pysrt
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "subtitle_alignment"
EXCERPTS = {
    "09-duplicate": (580_000, 666_000),
    "09-mute": (1_280_000, 1_324_000),
    "14-stop": (550_000, 595_000),
    "15-timing": (2_090_000, 2_175_000),
    "17-promo": (270_000, 354_000),
    "24-timing": (1_615_000, 1_700_000),
    "26-idiom": (1_095_000, 1_148_000),
}


# Pristine parsed fixtures, parsed once per process. Callers always get
# fresh SubRipItem/SubRipTime objects: fix_subtitle_audio_alignment mutates
# its input, and one test mutates .ordinal in place, so clones must not
# share times with the cached pristine fixture. Cloning only the requested
# window avoids rebuilding (and discarding) the whole episode per test.
_pristine_srt: dict[Path, pysrt.SubRipFile] = {}


def _clone_cue(cue):
    return pysrt.SubRipItem(
        index=cue.index,
        start=pysrt.SubRipTime.from_ordinal(cue.start.ordinal),
        end=pysrt.SubRipTime.from_ordinal(cue.end.ordinal),
        text=cue.text,
        position=cue.position,
    )


def _load(episode, stream, start_ms=None, end_ms=None):
    path = FIXTURES / episode / f"{episode}-{stream}.srt"
    if path not in _pristine_srt:
        _pristine_srt[path] = pysrt.open(path)
    if start_ms is None:
        return pysrt.SubRipFile(items=[_clone_cue(cue) for cue in _pristine_srt[path]])
    return pysrt.SubRipFile(
        items=[
            _clone_cue(cue) for cue in _pristine_srt[path] if cue.start.ordinal < end_ms and cue.end.ordinal > start_ms
        ]
    )


def load_excerpt(case):
    episode = f"st_tng_s01e{case[:2]}"
    start, end = EXCERPTS[case]
    return _load(episode, "original", start, end), _load(episode, "words", start, end)


def align_excerpt(case):
    captions, words = load_excerpt(case)
    pf.fix_subtitle_audio_alignment(captions, words, lang="eng")
    pf.extend_subtitle_display_times(captions)
    return captions, words


def test_the_battle_does_not_repeat_a_caption_during_recovery():
    captions, _ = align_excerpt("09-duplicate")
    matching = [
        cue.text
        for cue in captions
        if 623_000 <= cue.start.ordinal < 630_000
        and ("the purpose of this" in cue.text.lower() or cue.text == "What...")
    ]
    assert matching == ["What is the purpose of this?", "What..."]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        pytest.param(
            "15-timing",
            ["They can neither send\nnor receive any messages.", "What about all those people\ndown there"],
            id="consecutive-unanchored-cues",
        ),
        pytest.param("24-timing", ["What?", "The truth."], id="short-reply"),
    ],
)
def test_unanchored_dialogue_remains_readable(case, expected):
    captions, _ = align_excerpt(case)
    matching = [cue for cue in captions if cue.text in expected]
    assert [cue.text for cue in matching] == expected
    assert all(left.end <= right.start for left, right in zip(captions, captions[1:]))
    assert all(cue.duration.ordinal >= 1000 for cue in matching)


def test_when_the_bough_breaks_recovers_multiple_promo_cues():
    original, _ = load_excerpt("17-promo")
    captions, _ = align_excerpt("17-promo")
    start, end = 309_820, 326_120
    assert not any(cue.start.ordinal < end and cue.end.ordinal > start for cue in original)
    promo = [cue for cue in captions if start <= cue.start.ordinal < end]
    assert len(promo) == 3
    assert promo[0].text.startswith("The Elite Special Investigations Unit.")
    assert "Nash Bridges every Monday" in " ".join(" ".join(cue.text.split()) for cue in promo)
    assert promo[-1].end.ordinal <= end
    assert all(left.end <= right.start for left, right in zip(captions, captions[1:]))


@pytest.fixture(scope="module")
def filter_lists():
    return pf.load_censor_list(), pf.load_stop_list(), pf.load_allow_list()


def test_the_neutral_zone_allows_television_idiom(filter_lists):
    captions, _ = align_excerpt("26-idiom")
    cue = next(cue for cue in captions if "boob tube" in cue.text)
    assert pf._filter_text(*filter_lists, cue.text) == (cue.text, False, [])
    masked, stopped, ranges = pf._filter_text(*filter_lists, "He said boob again.")
    assert (masked, stopped) == ("***", True)
    assert ranges


@pytest.fixture
def the_battle_damn_mute(filter_lists):
    captions, words = load_excerpt("09-mute")
    projected_speech = {}
    pf.fix_subtitle_audio_alignment(captions, words, lang="eng", projected_speech=projected_speech)
    cue = next(cue for cue in captions if cue.text == "Damn.")
    assert not any("damn" in word.text.lower() for word in words)
    masked, stopped, ranges = pf._filter_text(*filter_lists, cue.text)
    assert masked == "***"
    assert not stopped
    assert ranges
    timeline = pf.CensorWordTimeline(words, "eng")
    spans = timeline.mute_spans(cue.text, ranges, cue.start.ordinal, cue.end.ordinal, projected_speech.get(id(cue)))
    return cue, spans


def test_the_battle_mute_covers_measured_word_without_muting_next_line(the_battle_damn_mute):
    _, spans = the_battle_damn_mute
    # Round the word outward and the next onset down for millisecond spans.
    assert any(start <= 1_306_661 and end >= 1_307_284 for start, end in spans)
    assert all(end <= 1_309_208 for _, end in spans)


def test_angel_one_stop_rule_covers_full_cue(filter_lists):
    captions, words = align_excerpt("14-stop")
    cue = next(cue for cue in captions if "sexual pleasure" in cue.text)
    masked, stopped, ranges = pf._filter_text(*filter_lists, cue.text)
    assert (masked, stopped) == ("***", True)
    assert any(word.text.lower() == "sexual" and cue.start <= word.start < cue.end for word in words)
    timeline = pf.CensorWordTimeline(words, "eng")
    assert timeline.mute_spans(cue.text, ranges, cue.start.ordinal, cue.end.ordinal, stopped=stopped) == [
        (cue.start.ordinal, cue.end.ordinal)
    ]


def test_missing_censor_word_uses_projected_speech_before_display_padding(filter_lists):
    _, _, ranges = pf._filter_text(*filter_lists, "Damn.")
    words = pysrt.from_string("1\n00:00:01,000 --> 00:00:01,400\nYes.\n\n" "2\n00:00:03,000 --> 00:00:03,400\nOkay.\n")
    timeline = pf.CensorWordTimeline(words, "eng")
    assert timeline.mute_spans("Damn.", ranges, 1400, 3000, (1700, 2300)) == [(1700, 2300)]
    assert timeline.mute_spans("Damn.", ranges, 1400, 3000) == [(1400, 3000)]
    assert timeline.mute_spans("Damn.", [], 1400, 3000, (1700, 2300)) == [(1400, 3000)]
    words.append(pysrt.SubRipItem(index=3, text="Damn.", start=1800, end=2200))
    timeline = pf.CensorWordTimeline(words, "eng")
    assert timeline.mute_spans("Damn.", ranges, 1400, 3000, (1700, 2300)) == [(1675, 2325)]


@pytest.fixture(scope="module")
def when_the_bough_breaks_alignment():
    episode = "st_tng_s01e17"
    captions = _load(episode, "original")
    words = _load(episode, "words")
    combined = _load(episode, "combined")
    pf.fix_subtitle_audio_alignment(captions, words, lang="eng")
    return captions, combined


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(970_000, 981_000, id="ad-lead-in"),
        pytest.param(1_536_000, 1_572_000, id="late-repeat"),
        pytest.param(
            2_918_000,
            2_924_000,
            id="promo-lead-in",
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason="Whisper inserts a leading The"),
        ),
        pytest.param(3_428_000, 3_430_500, id="spoken-of"),
        pytest.param(3_595_000, 3_603_000, id="closing-fragment"),
    ],
)
def test_when_the_bough_breaks_matches_audio_review(when_the_bough_breaks_alignment, start, end):
    captions, combined = when_the_bough_breaks_alignment

    def text(cues):
        return [
            match[0].casefold()
            for cue in cues
            if start <= cue.start.ordinal < end
            for match in pf.DISPLAY_WORDS.finditer(cue.text)
            if match.lastgroup == "word"
        ]

    assert text(captions) == text(combined)


def test_when_the_bough_breaks_keeps_new_line_with_repeated_opening():
    episode = "st_tng_s01e17"
    captions = _load(episode, "original")
    words = _load(episode, "words")
    repeat = [word for word in words if 1_565_299 <= word.start.ordinal <= 1_570_380]
    assert len(repeat) == 8
    for word, text in zip(repeat[4:], ("to", "ask", "them", "again.")):
        word.text = text
    for index, word in enumerate(repeat):
        word.start.ordinal = 1_565_299 + 250 * index
        word.end.ordinal = word.start.ordinal + 250

    pf.fix_subtitle_audio_alignment(captions, words, lang="eng")

    assert any(
        cue.start.ordinal == 1_565_299 and "that's why i've got to ask them again" in " ".join(cue.text.lower().split())
        for cue in captions
    )


def test_when_the_bough_breaks_ad_starts_at_first_retained_word(when_the_bough_breaks_alignment):
    captions, combined = when_the_bough_breaks_alignment
    expected = next(cue for cue in combined if "by downloading one simple document" in cue.text)
    actual = next(cue for cue in captions if "by downloading one simple document" in cue.text)
    assert actual.start == expected.start


def test_the_neutral_zone_does_not_recover_speech_at_end_of_stretched_word():
    episode = "st_tng_s01e26"
    captions = _load(episode, "original")
    words = _load(episode, "words")

    pf.fix_subtitle_audio_alignment(captions, words, lang="eng")

    assert not any(cue.start.ordinal < 695_000 and cue.end.ordinal > 660_000 for cue in captions)
    assert any(cue.text == "Welcome to the 24th century." for cue in captions)


def test_11001001_recovers_report_without_repeating_access_command():
    episode = "st_tng_s01e15"
    captions = _load(episode, "original")
    words = _load(episode, "words")

    pf.fix_subtitle_audio_alignment(captions, words, lang="eng")

    passage = [cue for cue in captions if 1_838_000 <= cue.start.ordinal < 1_849_000]
    commands = [cue for cue in passage if "access" in cue.text.lower()]
    assert [(cue.start.ordinal, cue.text) for cue in commands] == [(1_842_060, "Picard. Access.")]
    assert any(
        cue.start.ordinal == 1_844_120
        and "We now know who has commandeered the Enterprise." in " ".join(cue.text.split())
        for cue in passage
    )


def test_the_battle_recovers_only_speech_surviving_the_commercial_cut():
    episode = "st_tng_s01e09"
    captions = _load(episode, "original")
    words = _load(episode, "words")

    pf.fix_subtitle_audio_alignment(captions, words, lang="eng")

    passage = [cue for cue in captions if 2_137_600 <= cue.start.ordinal < 2_145_300]
    assert [cue.start.ordinal for cue in passage] == [2_143_520]
    assert [
        match[0].casefold() for match in pf.DISPLAY_WORDS.finditer(passage[0].text) if match.lastgroup == "word"
    ] == ["beamed", "himself", "to", "the", "stargazer"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="The cue fallback misses the measured word")
def test_the_neutral_zone_mute_covers_measured_word_without_muting_next_line(filter_lists):
    episode = "st_tng_s01e26"
    captions = _load(episode, "original")
    words = _load(episode, "words")
    projected_speech = {}
    pf.fix_subtitle_audio_alignment(captions, words, lang="eng", projected_speech=projected_speech)
    cue = next(cue for cue in captions if 2_120_000 <= cue.start.ordinal < 2_128_000 and cue.text == "Damn.")
    _, _, ranges = pf._filter_text(*filter_lists, cue.text)
    timeline = pf.CensorWordTimeline(words, "eng")
    spans = timeline.mute_spans(cue.text, ranges, cue.start.ordinal, cue.end.ordinal, projected_speech.get(id(cue)))

    # Round the word outward and the next onset down for millisecond spans.
    assert any(start <= 2_126_251 and end >= 2_126_865 for start, end in spans)
    assert all(end <= 2_130_613 for _, end in spans)


@pytest.mark.parametrize(
    ("gap_ms", "tail", "expected"),
    [
        (1_500, "Yes sir.", True),
        (8_000, "Yes sir.", False),
        (8_000, "Please come back soon.", True),
    ],
)
def test_alignment_preserves_nearby_replies_and_longer_closing_dialogue(gap_ms, tail, expected):
    captions = pysrt.SubRipFile([pysrt.SubRipItem(index=1, start=1000, end=2200, text="We have arrived.")])
    timings = [(1000, "We"), (1400, "have"), (1800, "arrived.")]
    timings.extend((2200 + gap_ms + 400 * i, word) for i, word in enumerate(tail.split()))
    words = pysrt.SubRipFile(
        [
            pysrt.SubRipItem(index=index, start=start, end=start + 400, text=word)
            for index, (start, word) in enumerate(timings, start=1)
        ]
    )

    pf.fix_subtitle_audio_alignment(captions, words, lang="eng")

    assert [cue.text for cue in captions] == ["We have arrived."] + ([tail] if expected else [])
