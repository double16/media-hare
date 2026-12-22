import configparser
import os
import tempfile
import unittest
from unittest.mock import patch

from common import config


def _parser(text):
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return parser


class ParseTest(unittest.TestCase):
    def test_parse_seconds(self):
        self.assertEqual(0, config.parse_seconds(None))
        self.assertEqual(0, config.parse_seconds("  "))
        self.assertEqual(5, config.parse_seconds("5"))
        self.assertEqual(5, config.parse_seconds("5s"))
        self.assertEqual(120, config.parse_seconds("2m"))
        self.assertEqual(7200, config.parse_seconds("2H"))
        self.assertEqual(90, config.parse_seconds("1.5m"))

    def test_parse_bytes(self):
        self.assertEqual(0, config.parse_bytes(None))
        self.assertEqual(0, config.parse_bytes(""))
        self.assertEqual(42, config.parse_bytes("42"))
        self.assertEqual(42, config.parse_bytes("42b"))
        self.assertEqual(2048, config.parse_bytes("2k"))
        self.assertEqual(3 * 1024 * 1024, config.parse_bytes("3M"))
        self.assertEqual(2 * 1024 * 1024 * 1024, config.parse_bytes("2g"))

    def test_bytes_to_human_str(self):
        self.assertEqual("500", config.bytes_to_human_str(500))
        self.assertEqual("2.00M", config.bytes_to_human_str(2048))
        self.assertEqual("2.00M", config.bytes_to_human_str(2 * 1024 * 1024))
        self.assertEqual("1.50G", config.bytes_to_human_str(int(1.5 * 1024 * 1024 * 1024)))

    def test_mute_channels(self):
        self.assertEqual(config.MuteChannels.VOICE, config.mute_channels("voice"))
        self.assertEqual(config.MuteChannels.ALL, config.mute_channels("all"))
        with self.assertRaises(configparser.Error):
            config.mute_channels("some")


class ConfigSourcesTest(unittest.TestCase):
    def setUp(self):
        config.find_config.cache_clear()

    def test_get_config_sources_order(self):
        with patch.dict(os.environ, {"HOME": "/home/user"}), patch.object(config.sys, "argv", ["/opt/scripts/tool.py"]):
            self.assertEqual(
                [
                    "/home/user/.media-hare.ini",
                    "/etc/media-hare.ini",
                    "/opt/scripts/media-hare.ini",
                    "./media-hare.ini",
                ],
                config._get_config_sources("media-hare.ini"),
            )

    def test_find_config_returns_first_existing(self):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, ".media-hare.ini")
            with open(path, "w") as f:
                f.write("[general]\n")
            with patch.dict(os.environ, {"HOME": home}):
                self.assertEqual(path, config.find_config("media-hare.ini"))

    def test_find_config_raises_when_missing(self):
        with tempfile.TemporaryDirectory() as home:
            with (
                patch.dict(os.environ, {"HOME": home}),
                patch.object(config.sys, "argv", [os.path.join(home, "tool.py")]),
            ):
                with self.assertRaises(OSError):
                    config.find_config("missing-xyz.ini")


class LoadConfigTest(unittest.TestCase):
    def setUp(self):
        config.find_config.cache_clear()
        self._tmp = tempfile.TemporaryDirectory()
        self.home = self._tmp.name
        base = os.path.join(self.home, ".media-hare.ini")
        with open(base, "w") as f:
            f.write("[general]\nbase = yes\n")
        self.addCleanup(self._tmp.cleanup)

    def test_load_config_base_only(self):
        with patch.dict(os.environ, {"HOME": self.home}):
            parsed = config.load_config("media-hare.ini")
        self.assertEqual("yes", parsed.get("general", "base"))

    def test_load_config_start_path_override(self):
        sub = os.path.join(self.home, "sub")
        os.makedirs(sub)
        with open(os.path.join(sub, "media-hare.ini"), "w") as f:
            f.write("[general]\nbase = overridden\n")
        with patch.dict(os.environ, {"HOME": self.home}):
            parsed = config.load_config("media-hare.ini", start_path=os.path.join(sub, "file.mkv"))
        self.assertEqual("overridden", parsed.get("general", "base"))

    def test_load_config_input_info_file_and_dir(self):
        with patch.dict(os.environ, {"HOME": self.home}):
            media = os.path.join(self.home, "media.mkv")
            open(media, "w").close()
            parsed = config.load_config("media-hare.ini", input_info={"format": {"filename": media}})
            self.assertEqual("yes", parsed.get("general", "base"))
            parsed = config.load_config("media-hare.ini", input_info={"format": {"filename": self.home}})
            self.assertEqual("yes", parsed.get("general", "base"))
            parsed = config.load_config("media-hare.ini", input_info={})
            self.assertEqual("yes", parsed.get("general", "base"))

    def test_load_config_updates_existing_parser(self):
        existing = _parser("[other]\nx = 1\n")
        with patch.dict(os.environ, {"HOME": self.home}):
            parsed = config.load_config("media-hare.ini", config=existing)
        self.assertIs(existing, parsed)
        self.assertEqual("1", parsed.get("other", "x"))


class GlobalConfigTest(unittest.TestCase):
    def setUp(self):
        config.config_obj = None
        config.get_work_dir.cache_clear()
        config.get_global_config_frame_rate.cache_clear()

    def tearDown(self):
        config.config_obj = None

    def _stub(
        self, text="[general]\nwork_dir = /tmp/mh-test\nflag = true\nnum = 42\nsecs = 2m\nsize = 2k\nframerate = PAL\n"
    ):
        return patch.object(config, "get_global_config", return_value=_parser(text))

    def test_option_with_and_without_fallback(self):
        with self._stub():
            self.assertEqual("true", config.get_global_config_option("general", "flag"))
            self.assertEqual("fallback", config.get_global_config_option("general", "missing", fallback="fallback"))
            with self.assertRaises(configparser.NoOptionError):
                config.get_global_config_option("general", "missing")

    def test_boolean_int_time_bytes(self):
        with self._stub():
            self.assertTrue(config.get_global_config_boolean("general", "flag"))
            self.assertFalse(config.get_global_config_boolean("general", "missing", fallback=False))
            self.assertEqual(42, config.get_global_config_int("general", "num"))
            self.assertEqual(7, config.get_global_config_int("general", "missing", fallback=7))
            self.assertEqual(120, config.get_global_config_time_seconds("general", "secs"))
            self.assertEqual(9, config.get_global_config_time_seconds("general", "missing", fallback="9"))
            self.assertEqual(2048, config.get_global_config_bytes("general", "size"))
            self.assertEqual(11, config.get_global_config_bytes("general", "missing", fallback="11"))

    def test_frame_rate_named_numeric_and_missing(self):
        with self._stub():
            self.assertEqual("25.0", config.get_global_config_frame_rate("general", "framerate"))
        config.get_global_config_frame_rate.cache_clear()
        with self._stub("[general]\nframerate = 30\n"):
            self.assertEqual("30", config.get_global_config_frame_rate("general", "framerate"))
        config.get_global_config_frame_rate.cache_clear()
        with self._stub("[general]\n"):
            self.assertIsNone(config.get_global_config_frame_rate("general", "framerate", fallback=None))

    def test_mute_channels_global(self):
        with self._stub("[profanity_filter]\nmute_channels = voice\n"):
            self.assertEqual(config.MuteChannels.VOICE, config.get_global_config_mute_channels())
        with self._stub("[general]\n"):
            self.assertEqual(config.MuteChannels.ALL, config.get_global_config_mute_channels())

    def test_get_work_dir_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = os.path.join(tmp, "new", "work")
            with patch.object(config, "get_global_config_option", return_value=work_dir):
                self.assertEqual(work_dir, config.get_work_dir())
            self.assertTrue(os.path.isdir(work_dir))

    def test_get_global_config_loads_once(self):
        loaded = _parser("[general]\n")
        with patch.object(config, "_load_media_hare_config", return_value=loaded) as loader:
            self.assertIs(loaded, config.get_global_config())
            self.assertIs(loaded, config.get_global_config())
        self.assertEqual(1, loader.call_count)

    def test_load_media_hare_config_layers_defaults(self):
        with patch.object(
            config, "load_config", side_effect=lambda name, config=None: config or _parser("[general]\n")
        ) as load:
            config._load_media_hare_config()
        self.assertEqual("media-hare.defaults.ini", load.call_args_list[0].args[0])
        self.assertEqual("media-hare.ini", load.call_args_list[1].args[0])


class FileConfigTest(unittest.TestCase):
    def test_set_and_get_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"video-data")
            config.set_file_config_option(path, "general", "cut", "yes")
            self.assertEqual("yes", config.get_file_config_option(path, "general", "cut"))
            self.assertIsNone(config.get_file_config_option(path, "general", "missing"))
            self.assertEqual("yes", config.get_file_config(path).get("general", "cut"))

    def test_get_file_config_missing_returns_empty(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertFalse(config.get_file_config(os.path.join(root, "Show.mkv")).has_section("general"))

    def test_get_file_config_discards_stale_fingerprint(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "Show.mkv")
            with open(path, "wb") as f:
                f.write(b"video-data")
            config.set_file_config_option(path, "general", "cut", "yes")
            with open(path, "ab") as f:
                f.write(b"more")
            self.assertFalse(config.get_file_config(path).has_section("general"))


if __name__ == "__main__":
    unittest.main()
