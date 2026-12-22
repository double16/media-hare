import importlib.util
import io
import os
import tempfile
import unittest
from unittest.mock import patch

from common import constants


def _load():
    spec = importlib.util.spec_from_file_location(
        "find_need_comcut", os.path.join(os.path.dirname(__file__), "find_need_comcut.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FindNeedComcutTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _make_media(self, root, edl_content="100 400 0" + "\n" * 20, duration="1000"):
        media = os.path.join(root, "Show.mkv")
        with open(media, "wb") as f:
            f.write(b"x" * 100)
        with open(os.path.join(root, "Show.edl"), "w") as f:
            f.write(edl_content)
        return media

    def _generator(self, root, info):
        with (
            patch.object(self.mod.common, "find_input_info", return_value=info),
            patch.object(self.mod.common, "get_media_file_relative_to_root", return_value=("Show.mkv", root + "/")),
        ):
            return list(self.mod.need_comcut_generator([root], [root]))

    def test_generator_finds_pending(self):
        with tempfile.TemporaryDirectory() as root:
            self._make_media(root)
            info = {constants.K_FORMAT: {constants.K_DURATION: "1000"}}
            pending = self._generator(root, info)
            self.assertEqual(1, len(pending))
            self.assertEqual("Show.mkv", pending[0].file_name)
            self.assertEqual(1, pending[0].cut_count)
            self.assertEqual(1000.0, pending[0].uncut_length)
            self.assertEqual(700.0, pending[0].cut_length)

    def test_generator_prefers_bak_edl(self):
        with tempfile.TemporaryDirectory() as root:
            self._make_media(root, edl_content="100 400 0\n")
            with open(os.path.join(root, "Show.bak.edl"), "w") as f:
                f.write("100 200 0" + "\n" * 20)
            pending = self._generator(root, {constants.K_FORMAT: {constants.K_DURATION: "1000"}})
            self.assertEqual(900.0, pending[0].cut_length)

    def test_generator_skips_small_and_empty_and_missing_info(self):
        with tempfile.TemporaryDirectory() as root:
            self._make_media(root, edl_content="short")
            self.assertEqual([], self._generator(root, {constants.K_FORMAT: {constants.K_DURATION: "1000"}}))
        with tempfile.TemporaryDirectory() as root:
            self._make_media(root, edl_content="100 400 0\n")
            self.assertEqual([], self._generator(root, None))
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(
                [],
                self._generator(os.path.join(root, "nope"), {constants.K_FORMAT: {constants.K_DURATION: "1000"}}),
            )

    def test_generator_skips_edl_without_cuts(self):
        with tempfile.TemporaryDirectory() as root:
            self._make_media(root, edl_content="\n" * 30)
            self.assertEqual([], self._generator(root, {constants.K_FORMAT: {constants.K_DURATION: "1000"}}))

    def test_cli_bad_option_returns_2(self):
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(2, self.mod.find_need_comcut_cli(["--bogus"]))

    def test_cli_plain_output(self):
        with tempfile.TemporaryDirectory() as root:
            self._make_media(root)
            stdout = io.StringIO()
            with (
                patch.object(
                    self.mod,
                    "need_comcut_generator",
                    return_value=[self.mod.ComcutPendingFileInfo("Show.mkv", "/media/Show.mkv", 100, 1000.0, 700.0, 1)],
                ),
                patch("sys.stdout", stdout),
                patch.object(self.mod.common, "get_media_paths", return_value=[root]),
            ):
                self.assertEqual(0, self.mod.find_need_comcut_cli(["-d", root, "-t", "\\n"]))
            self.assertEqual("Show.mkv\n", stdout.getvalue())

    def test_cli_nagios_output(self):
        stdout = io.StringIO()
        with (
            patch.object(
                self.mod,
                "need_comcut_generator",
                return_value=[self.mod.ComcutPendingFileInfo("Show.mkv", "/media/Show.mkv", 100, 1000.0, 700.0, 1)],
            ),
            patch("sys.stdout", stdout),
            patch.object(self.mod.common, "get_media_paths", return_value=["/media"]),
            patch.object(self.mod.common, "get_media_roots", return_value=["/media"]),
        ):
            self.assertEqual(0, self.mod.find_need_comcut_cli(["--nagios"]))
        self.assertIn("COMCUT_PENDING OK: files: 1", stdout.getvalue())

    def test_cli_defaults_to_roots_and_movies_filter(self):
        with (
            patch.object(self.mod.common, "get_media_roots", return_value=["/media"]),
            patch.object(self.mod.common, "get_media_paths", return_value=["/media/Movies/A.mkv", "/media/TV/B.mkv"]),
            patch.object(self.mod, "need_comcut_generator", return_value=[]) as gen,
        ):
            self.assertEqual(0, self.mod.find_need_comcut_cli([]))
        self.assertEqual(["/media/Movies/A.mkv"], gen.call_args.kwargs["media_paths"])

    def test_cli_terminator_default_null_and_literal(self):
        pending = [self.mod.ComcutPendingFileInfo("A.mkv", "/A.mkv", 1, 1.0, 1.0, 1)]
        for argv, expected in (
            (["-d", "/r", "-t", "\\0"], "A.mkv\0"),
            (["-d", "/r", "-t", "|"], "A.mkv|"),
        ):
            with self.subTest(argv=argv):
                stdout = io.StringIO()
                with (
                    patch.object(self.mod, "need_comcut_generator", return_value=pending),
                    patch("sys.stdout", stdout),
                    patch.object(self.mod.common, "get_media_paths", return_value=["/r"]),
                ):
                    self.mod.find_need_comcut_cli(argv)
                self.assertEqual(expected, stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
