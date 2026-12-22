#!/usr/bin/env python3
import importlib.util
import pathlib
import threading
import time
import unittest


def _load_profanity_filter_apply():
    path = pathlib.Path(__file__).with_name("profanity-filter-apply.py")
    spec = importlib.util.spec_from_file_location("profanity_filter_apply", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.compute_filter_hash = lambda: "current-hash"
    return module


def _load_profanity_filter():
    path = pathlib.Path(__file__).with_name("profanity_filter.py")
    spec = importlib.util.spec_from_file_location("profanity_filter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profanity_filter_apply = _load_profanity_filter_apply()
profanity_filter = _load_profanity_filter()


class MediaItem:
    def __init__(self, name: str, tags: dict[str, str]):
        self.name = name
        self.tags = tags
        self.host_file_path = name
        self.streams = None


class ProfanityFilterApplyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.module = profanity_filter_apply
        self.constants = self.module.constants
        self.selector = getattr(self.module, "__profanity_filter_selector")
        self.current_tags = {
            self.constants.K_FILTER_HASH: "current-hash",
            self.constants.K_FILTER_VERSION: "999",
        }

    def _unfiltered_item(self, name="unfiltered"):
        return MediaItem(name, {})

    def _new_version_item(self, name="new-version"):
        tags = dict(self.current_tags)
        tags[self.constants.K_FILTER_VERSION] = "0"
        return MediaItem(name, tags)

    def _config_change_item(self, name="config-change"):
        tags = dict(self.current_tags)
        tags[self.constants.K_FILTER_HASH] = "old-hash"
        tags[self.constants.K_OCR_SUBTITLE_VERSION] = str(profanity_filter.OCR_SUBTITLE_VERSION)
        return MediaItem(name, tags)

    def test_is_filter_version_outdated_ocr_marker(self):
        current_version = str(profanity_filter.OCR_SUBTITLE_VERSION)
        base = {
            self.constants.K_FILTER_HASH: "current-hash",
            self.constants.K_FILTER_VERSION: "999",
        }

        missing_tag_tags = dict(base)
        self.assertTrue(profanity_filter.is_filter_version_outdated(missing_tag_tags))
        self.assertTrue(
            profanity_filter.is_filter_version_outdated({**base, self.constants.K_OCR_SUBTITLE_VERSION: "unknown"})
        )

        stale_tag_tags = dict(base)
        stale_tag_tags[self.constants.K_OCR_SUBTITLE_VERSION] = str(profanity_filter.OCR_SUBTITLE_VERSION - 1)
        self.assertTrue(profanity_filter.is_filter_version_outdated(stale_tag_tags))

        current_tag_tags = dict(base)
        current_tag_tags[self.constants.K_OCR_SUBTITLE_VERSION] = current_version
        self.assertFalse(profanity_filter.is_filter_version_outdated(current_tag_tags))

        future_tag_tags = dict(base)
        future_tag_tags[self.constants.K_OCR_SUBTITLE_VERSION] = str(profanity_filter.OCR_SUBTITLE_VERSION + 1)
        self.assertFalse(profanity_filter.is_filter_version_outdated(future_tag_tags))

        stale_via_audio2text_tags = dict(base)
        stale_via_audio2text_tags[self.constants.K_OCR_SUBTITLE_VERSION] = current_version
        stale_via_audio2text_tags[self.constants.K_AUDIO_TO_TEXT_VERSION] = "0"
        self.assertTrue(profanity_filter.is_filter_version_outdated(stale_via_audio2text_tags))

    def test_is_filter_version_outdated_words_stream(self):
        current_version = str(profanity_filter.OCR_SUBTITLE_VERSION)
        current_tags = {
            self.constants.K_FILTER_HASH: "current-hash",
            self.constants.K_FILTER_VERSION: "999",
            self.constants.K_OCR_SUBTITLE_VERSION: current_version,
            self.constants.K_AUDIO_TO_TEXT_VERSION: str(profanity_filter.AUDIO_TO_TEXT_VERSION),
        }

        def words_stream(version):
            return {
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {
                    "language": "eng",
                    "title": self.constants.TITLE_WORDS,
                    self.constants.K_AUDIO_TO_TEXT_VERSION: version,
                },
            }

        self.assertFalse(
            profanity_filter.is_filter_version_outdated(
                current_tags, [words_stream(str(profanity_filter.AUDIO_TO_TEXT_VERSION))]
            )
        )
        self.assertTrue(profanity_filter.is_filter_version_outdated(current_tags, [words_stream("0")]))
        self.assertTrue(profanity_filter.is_filter_version_outdated(current_tags, []))
        # Without streams, global tags alone decide (preserved behavior).
        self.assertFalse(profanity_filter.is_filter_version_outdated(current_tags))

    def test_selector_admits_skipped_bitmap_only_media_as_unfiltered(self):
        bitmap = {"codec_type": "subtitle", "codec_name": "dvd_subtitle", "tags": {"language": "eng"}}
        text = {"codec_type": "subtitle", "codec_name": "subrip", "tags": {"language": "eng"}}
        words = {**text, "tags": {"language": "eng", "title": self.constants.TITLE_WORDS}}
        skipped = {self.constants.K_FILTER_SKIP: "true"}
        image_only = MediaItem("image-only", skipped)
        image_only.streams = [bitmap, words]
        with_text = MediaItem("with-text", skipped)
        with_text.streams = [bitmap, text]
        self.assertEqual([image_only], list(self.selector(iter([image_only, with_text]))))
        self.assertEqual([], list(self.selector(iter([image_only]), {self.module.ProfanityFilterSelector.new_version})))

    def test_selector_yields_lower_priority_item_before_scan_completes(self):
        release_scan = threading.Event()

        def blocked_scan():
            yield self._config_change_item("config-first")
            release_scan.wait(timeout=5)
            yield self._unfiltered_item("unfiltered-second")

        selector = self.selector(blocked_scan(), set(self.module.ProfanityFilterSelector))
        try:
            started = time.monotonic()
            first = next(selector)
            elapsed = time.monotonic() - started

            self.assertEqual("config-first", first.name)
            self.assertLess(elapsed, 1)
        finally:
            release_scan.set()
            selector.close()

    def test_selector_uses_priority_order_for_available_items(self):
        def scanned_items():
            yield self._config_change_item()
            yield self._new_version_item()
            yield self._unfiltered_item()

        selected = list(self.selector(scanned_items(), set(self.module.ProfanityFilterSelector)))

        self.assertEqual(["unfiltered", "new-version", "config-change"], [item.name for item in selected])

    def test_selector_honors_requested_selectors(self):
        def scanned_items():
            yield self._unfiltered_item()
            yield self._new_version_item()
            yield self._config_change_item()

        selected = list(self.selector(scanned_items(), {self.module.ProfanityFilterSelector.config_change}))

        self.assertEqual(["config-change"], [item.name for item in selected])

    def test_selector_completes_when_queue_fills_before_sentinel(self):
        original_priority_queue = self.module.queue.PriorityQueue
        module_queue = self.module.queue

        class SmallPriorityQueue(original_priority_queue):
            def __init__(self, maxsize=0):
                super().__init__(maxsize=1)
                self.put_count = 0

            def put(self, item, block=True, timeout=None):
                self.put_count += 1
                if self.put_count == 2:
                    raise module_queue.Full
                return super().put(item, block=block, timeout=timeout)

        def scanned_items():
            yield self._unfiltered_item("first")
            yield self._unfiltered_item("second")

        self.module.queue.PriorityQueue = SmallPriorityQueue
        try:
            selected = list(self.selector(scanned_items(), {self.module.ProfanityFilterSelector.unfiltered}))
        finally:
            self.module.queue.PriorityQueue = original_priority_queue

        self.assertEqual(["first"], [item.name for item in selected])


if __name__ == "__main__":
    unittest.main()
