import importlib.util
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from common import constants


def _load():
    spec = importlib.util.spec_from_file_location(
        "conflict_resolve", os.path.join(os.path.dirname(__file__), "conflict-resolve.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _info(words=False, version=None, hash_=None):
    tags = {}
    if version is not None:
        tags[constants.K_FILTER_VERSION] = version
    if hash_ is not None:
        tags[constants.K_FILTER_HASH] = hash_
    return {
        constants.K_STREAMS: [{"tags": {constants.K_STREAM_TITLE: constants.TITLE_WORDS}}] if words else [],
        constants.K_FORMAT: {constants.K_TAGS: tags},
    }


class ConflictResolveTest(unittest.TestCase):
    def setUp(self):
        self.cr = _load()

    def test_get_pfilter_version_hash_present_and_missing(self):
        self.assertEqual((3, "abc"), self.cr.get_pfilter_version_hash(_info(version=3, hash_="abc")))
        self.assertEqual((None, None), self.cr.get_pfilter_version_hash({}))
        self.assertEqual((None, None), self.cr.get_pfilter_version_hash({constants.K_FORMAT: {}}))

    def test_has_words(self):
        self.assertTrue(self.cr.has_words(_info(words=True)))
        self.assertFalse(self.cr.has_words(_info(words=False)))
        self.assertFalse(self.cr.has_words({constants.K_STREAMS: [{"tags": {}}]}))

    def test_resolution_move_and_remove(self):
        with tempfile.TemporaryDirectory() as root:
            src = os.path.join(root, "src.mkv")
            dst = os.path.join(root, "dst.mkv")
            other = os.path.join(root, "other.mkv")
            for path in (src, dst, other):
                with open(path, "w") as f:
                    f.write(path)
            self.cr.Resolution(src, other, dst, "move").resolve()
            self.assertFalse(os.path.exists(src))
            with open(dst) as f:
                self.assertEqual(src, f.read())
            self.cr.Resolution(dst, other, dst, "remove").resolve()
            self.assertFalse(os.path.exists(other))
            self.assertTrue(os.path.exists(dst))

    def test_generator_yields_for_each_cause(self):
        conflict = "/media/Show (1 conflicted copy 2026-01-01).mkv"
        original = "/media/Show.mkv"
        cases = [
            (_info(words=True, version=1, hash_="old"), _info(version=1, hash_="old"), 1, "conflict has transcription"),
            (_info(version=1, hash_="old"), _info(words=True, version=1, hash_="old"), 1, "original has transcription"),
            (_info(version=2, hash_="old"), _info(version=1, hash_="old"), 1, "conflict has newer filter version"),
            (_info(version=1, hash_="old"), _info(version=2, hash_="old"), 1, "original has newer filter version"),
            (_info(version=1, hash_="latest"), _info(version=1, hash_="old"), 1, "conflict has latest filter hash"),
            (_info(version=1, hash_="old"), _info(version=1, hash_="latest"), 1, "original has latest filter hash"),
        ]
        for conflict_info, original_info, count, cause in cases:
            with self.subTest(cause=cause):
                with (
                    patch.object(self.cr.profanity_filter, "compute_filter_hash", return_value="latest"),
                    patch.object(
                        self.cr.common,
                        "generate_video_files",
                        return_value=[(conflict, None), ("/media/Plain.mkv", None)],
                    ),
                    patch.object(
                        self.cr.common,
                        "find_input_info",
                        side_effect={conflict: conflict_info, original: original_info}.__getitem__,
                    ),
                    patch.object(self.cr.os.path, "exists", return_value=True),
                ):
                    resolutions = list(self.cr.resolution_generator(["."]))
                self.assertEqual(count, len(resolutions))
                self.assertEqual(cause, resolutions[0].cause)

    def test_generator_skips_missing_original(self):
        conflict = "/media/Show (1 conflicted copy 2026-01-01).mkv"
        with (
            patch.object(self.cr.profanity_filter, "compute_filter_hash", return_value="x"),
            patch.object(self.cr.common, "generate_video_files", return_value=[(conflict, None)]),
            patch.object(self.cr.os.path, "exists", return_value=False),
        ):
            self.assertEqual([], list(self.cr.resolution_generator(["."])))

    def test_conflict_resolve_defaults_and_dispatches(self):
        resolution = Mock()
        with patch.object(self.cr, "resolution_generator", return_value=[resolution]) as gen:
            self.assertIsNone(self.cr.conflict_resolve([]))
        gen.assert_called_once_with(["."])
        resolution.resolve.assert_called_once_with()
        with patch.object(self.cr, "resolution_generator", return_value=[]):
            self.cr.conflict_resolve(["/media"])


if __name__ == "__main__":
    unittest.main()
