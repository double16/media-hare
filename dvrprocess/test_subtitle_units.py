import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pysrt
from ass_parser import AssEvent, AssFile, read_ass
from common import subtitle
from pysrt import SubRipItem, SubRipTime


class CodecFromFilenameTest(unittest.TestCase):
    def test_hint_and_extension_detection(self):
        self.assertEqual("ass", subtitle.subtitle_codec_from_filename("Show.ass", None))
        self.assertEqual("ass", subtitle.subtitle_codec_from_filename("Show.SSA", None))
        self.assertEqual("srt", subtitle.subtitle_codec_from_filename("Show.srt", None))
        self.assertEqual("srt", subtitle.subtitle_codec_from_filename("Show.sub", None))
        self.assertEqual("custom", subtitle.subtitle_codec_from_filename("Show.xyz", "custom"))

    def test_unknown_extension_is_fatal(self):
        with self.assertRaises(SystemExit) as ctx:
            subtitle.subtitle_codec_from_filename("Show.xyz", None)
        self.assertEqual(255, ctx.exception.code)


class ReadWriteDataTest(unittest.TestCase):
    def setUp(self):
        self.srt_fixture = "../fixtures/audio_to_text.srt.txt"
        self.ass_fixture = "../fixtures/audio_to_text.ass.txt"

    def test_read_srt_and_ass(self):
        srt = subtitle.read_subtitle_data(None, self.srt_fixture)
        self.assertIsInstance(srt, pysrt.SubRipFile)
        self.assertGreater(len(srt), 0)
        ass = subtitle.read_subtitle_data(None, self.ass_fixture)
        self.assertIsInstance(ass, AssFile)
        self.assertGreater(len(ass.events), 0)

    def test_read_unknown_codec_raises(self):
        with self.assertRaises(TypeError):
            subtitle.read_subtitle_data("weird", self.srt_fixture)

    def test_write_srt_to_file_and_string(self):
        data = pysrt.open(self.srt_fixture)
        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "out.srt")
            self.assertIsNone(subtitle.write_subtitle_data(None, out, data))
            self.assertTrue(os.path.isfile(out))
        result = subtitle.write_subtitle_data("srt", None, data)
        self.assertIn("-->", result)

    def test_write_ass_to_file_and_string(self):
        data = read_ass(subtitle.clean_ssa(Path(self.ass_fixture)))
        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "out.ass")
            self.assertIsNone(subtitle.write_subtitle_data(None, out, data))
            self.assertTrue(os.path.isfile(out))
        self.assertIn("[Script Info]", subtitle.write_subtitle_data("ass", None, data))

    def test_read_subtitle_text_and_cmp(self):
        text = subtitle.read_subtitle_text(None, self.srt_fixture)
        self.assertIn("the", text.lower())
        self.assertTrue(subtitle.cmp_subtitle_text(None, self.srt_fixture, self.srt_fixture))
        with tempfile.TemporaryDirectory() as root:
            other = os.path.join(root, "other.srt")
            with open(other, "w") as f:
                f.write("1\n00:00:01,000 --> 00:00:02,000\nDifferent\n")
            self.assertFalse(subtitle.cmp_subtitle_text(None, self.srt_fixture, other))


class SubtitleCutTest(unittest.TestCase):
    def test_cut_srt_list(self):
        data = pysrt.open("../fixtures/audio_to_text.srt.txt")
        original_count = len(data)
        subtitle.subtitle_cut(data, 1.0, 5.0)
        self.assertLess(len(data), original_count)
        self.assertEqual([i + 1 for i in range(len(data))], [event.index for event in data])

    def test_cut_without_end_removes_before_start(self):
        events = [
            SimpleNamespace(start=SubRipTime(seconds=1), end=SubRipTime(seconds=2), text="a"),
            SimpleNamespace(start=SubRipTime(seconds=5), end=SubRipTime(seconds=6), text="b"),
        ]
        subtitle.subtitle_cut(events, 3.0)
        self.assertEqual(["a"], [event.text for event in events])

    def test_cut_plain_int_events(self):
        events = [
            SimpleNamespace(start=1000, end=2000, text="a"),
            SimpleNamespace(start=5000, end=6000, text="b"),
            SimpleNamespace(start=9000, end=10000, text="c"),
        ]
        subtitle.subtitle_cut(events, 2.0, 4.0)
        self.assertEqual(["a", "b", "c"], [event.text for event in events])
        self.assertEqual((3000, 4000), (events[1].start, events[1].end))
        self.assertEqual((7000, 8000), (events[2].start, events[2].end))

    def test_cut_with_events_container(self):
        container = SimpleNamespace(
            events=[SimpleNamespace(start=1000, end=2000), SimpleNamespace(start=5000, end=6000)]
        )
        subtitle.subtitle_cut(container, 3.0)
        self.assertEqual(1, len(container.events))


class FacadeTest(unittest.TestCase):
    def test_subrip_facade(self):
        item = SubRipItem(index=1, start=SubRipTime(seconds=1), end=SubRipTime(seconds=3), text="hello\nworld")
        facade = subtitle.SubripElementFacade(item)
        self.assertEqual("hello\nworld", facade.text())
        self.assertEqual("hello world", facade.log_text())
        self.assertEqual(1000, facade.start())
        self.assertEqual(3000, facade.end())
        self.assertEqual(2000, facade.duration())
        facade.set_text("new")
        self.assertEqual("new", item.text)
        facade.set_start(500)
        facade.set_end(1500)
        self.assertEqual((500, 1500), (facade.start(), facade.end()))
        facade.move(2000)
        self.assertEqual((2000, 3000), (facade.start(), facade.end()))
        facade.move(2000)  # no-op
        facade.move_end(4000)
        self.assertEqual((3000, 4000), (facade.start(), facade.end()))
        facade.move_end(4000)  # no-op
        self.assertEqual(1, facade.index())
        facade.set_index(7)
        self.assertEqual(7, item.index)

    def test_ass_facade(self):
        event = AssEvent()
        event.start = 1000
        event.end = 2000
        facade = subtitle.AssElementFacade(event)
        facade.set_text("line1\nline2")
        self.assertIn("\\N", event.get_text())
        self.assertEqual(1000, facade.start())
        facade.set_start(0)
        facade.set_end(500)
        self.assertEqual((0, 500), (facade.start(), facade.end()))

    def test_normalized_text_helpers(self):
        facade = subtitle.SubripElementFacade(
            SubRipItem(index=1, start=SubRipTime(seconds=0), end=SubRipTime(seconds=1), text="x")
        )
        with self.assertRaises(ValueError):
            facade.normalized_texts()
        facade.set_normalized_texts(["Hello world", "   "])
        self.assertEqual({"Hello", "world"}, facade.normalized_start_words())
        self.assertEqual(2, facade.get_normalized_word_count())
        self.assertTrue(facade.normalized_texts_startswith("Hello"))
        self.assertTrue(facade.normalized_texts_endswith("world"))
        self.assertFalse(facade.is_normalized_text_blank())
        facade.set_normalized_texts(["  "])
        self.assertTrue(facade.is_normalized_text_blank())

    def test_sound_effect_detection(self):
        def facade_with(text):
            return subtitle.SubripElementFacade(
                SubRipItem(index=1, start=SubRipTime(seconds=0), end=SubRipTime(seconds=1), text=text)
            )

        self.assertTrue(facade_with("[music]").is_sound_effect())
        self.assertFalse(facade_with("hello [music]").is_sound_effect())
        self.assertTrue(facade_with("[music] hello").has_beginning_sound_effect())
        self.assertFalse(facade_with("hello world").has_beginning_sound_effect())
        self.assertTrue(facade_with("hello [music]").has_ending_sound_effect())
        self.assertFalse(facade_with("[music] hello").has_ending_sound_effect())
        facade = facade_with("x")
        facade.event.text = None
        self.assertIsNone(facade.log_text())

    def test_file_facades(self):
        srt = pysrt.SubRipFile(
            items=[SubRipItem(index=1, start=SubRipTime(seconds=1), end=SubRipTime(seconds=2), text="hi")]
        )
        facade = subtitle.new_subtitle_file_facade(srt)
        self.assertIsInstance(facade, subtitle.SubripFileFacade)
        events = list(facade.events())
        self.assertEqual(1, len(events))
        self.assertEqual("hi", events[0][1].text())
        new_event = facade.insert(1)
        self.assertEqual(2, len(srt))
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "out.srt"
            facade.write(out)
            self.assertTrue(out.is_file())

        ass = read_ass(subtitle.clean_ssa(Path("../fixtures/audio_to_text.ass.txt")))
        facade = subtitle.new_subtitle_file_facade(ass)
        self.assertIsInstance(facade, subtitle.AssFileFacade)
        self.assertGreater(len(list(facade.events())), 0)
        new_event = facade.insert(0)
        self.assertEqual("Default", new_event.event.style_name)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "out.ass"
            facade.write(out)
            self.assertTrue(out.is_file())

    def test_new_facade_unknown_type(self):
        with self.assertRaises(NotImplementedError):
            subtitle.new_subtitle_file_facade("not a subtitle")

    def test_open_subtitle_file_facade(self):
        with tempfile.TemporaryDirectory() as root:
            srt_path = Path(root) / "Show.srt"
            srt_path.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n")
            self.assertIsInstance(subtitle.open_subtitle_file_facade(srt_path), subtitle.SubripFileFacade)
            ass_path = Path(root) / "Show.ass"
            ass_path.write_text(Path("../fixtures/audio_to_text.ass.txt").read_text())
            self.assertIsInstance(subtitle.open_subtitle_file_facade(ass_path), subtitle.AssFileFacade)
            with self.assertRaises(NotImplementedError):
                subtitle.open_subtitle_file_facade(Path(root) / "Show.txt")


class CleanSsaTest(unittest.TestCase):
    def test_clean_ssa_filters_bad_lines(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.ssa"
            path.write_text("[Script Info]\nTitle: Show\nnot a proper line\nKey: value\n\n")
            cleaned = subtitle.clean_ssa(path)
            self.assertIn("[Script Info]", cleaned)
            self.assertNotIn("not a proper line", cleaned)


if __name__ == "__main__":
    unittest.main()
