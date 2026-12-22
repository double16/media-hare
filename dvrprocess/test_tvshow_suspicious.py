import importlib.util
import io
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import common


def _load():
    spec = importlib.util.spec_from_file_location(
        "tvshow_suspicious", os.path.join(os.path.dirname(__file__), "tvshow-suspicious.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SECTIONS = '<MediaContainer><Directory type="show" key="1" title="TV"/><Directory type="movie" key="2" title="Movies"/></MediaContainer>'

SECTION_ALL = (
    '<MediaContainer><Directory type="show" key="/library/metadata/10/children" title="Show" year="2020"/>'
    '<Directory type="show" key="/library/metadata/11/children" title="Short Show" year="2021"/>'
    '<Directory type="show" key="/library/metadata/12/children" title="Long Show" year="2022"/></MediaContainer>'
)


def _show_xml(genres):
    genre_xml = "".join(f'<Genre tag="{g}"/>' for g in genres)
    return f"<MediaContainer><Video>{genre_xml}</Video></MediaContainer>"


def _episodes_xml(episodes):
    parts = []
    for attrs, media in episodes:
        parts.append(
            f'<Video type="episode" {attrs}><Media videoCodec="h264" audioCodec="aac" videoResolution="720" '
            f'videoFrameRate="23.976" bitrate="4000"><Part size="1000000"/></Media></Video>'
        )
    return "<MediaContainer>" + "".join(parts) + "</MediaContainer>"


class TvshowSuspiciousTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _fake_requests(self, responses):
        def fake_get(url):
            return Mock(text=responses[url])

        return patch.object(self.mod.requests, "get", side_effect=fake_get)

    def test_read_from_api_collects_short_episodes(self):
        episodes = [
            ('index="1" parentIndex="1" duration="600000"', None),  # 10 min -> suspicious
            ('index="2" parentIndex="1" duration="2700000"', None),  # 45 min -> skipped
            ('index="1" parentIndex="0" duration="600000"', None),  # season 0 -> skipped
            ('index="3" parentIndex="1" duration="7200000"', None),  # 120 min -> skipped
            ('index="4" parentIndex="1"', None),  # no duration -> skipped
        ]
        responses = {
            "http://plex/library/sections": SECTIONS,
            "http://plex/library/sections/1/all": SECTION_ALL,
            "http://plex/library/metadata/10": _show_xml(["Drama"]),
            "http://plex/library/metadata/10/allLeaves": _episodes_xml(episodes),
            "http://plex/library/metadata/11": _show_xml(["Short"]),
            "http://plex/library/metadata/11/allLeaves": _episodes_xml(episodes),
            "http://plex/library/metadata/12": _show_xml(["Drama"]),
            "http://plex/library/metadata/12/allLeaves": _episodes_xml([]),
        }
        with self._fake_requests(responses):
            result = self.mod.read_from_api("http://plex")
        self.assertIn("TV:Show", result)
        self.assertEqual(1, len(result["TV:Show"]))
        entry = result["TV:Show"][0]
        self.assertEqual(("TV", "Show", "2020", 1, 1, 10, "h264", "aac", "720", "4000", 23976.0, 1000000), entry)

    def test_read_from_api_limit_early_return(self):
        responses = {
            "http://plex/library/sections": SECTIONS,
            "http://plex/library/sections/1/all": SECTION_ALL,
            "http://plex/library/metadata/10": _show_xml(["Drama"]),
            "http://plex/library/metadata/10/allLeaves": _episodes_xml(
                [('index="1" parentIndex="1" duration="600000"', None)]
            ),
        }
        with self._fake_requests(responses):
            self.assertEqual(1, len(self.mod.read_from_api("http://plex", limit=1)))

    def test_sort_helpers_and_csv(self):
        shows = {
            "TV:The B Show": [("TV", "The B Show", "2020", 1, 1, 10, "h264", "aac", "720", "4000", 25.0, 100)],
            "TV:A Show": [("TV", "A Show", "2021", 2, 3, 12, "hevc", "opus", "1080", "8000", 23.976, 200)],
        }
        self.assertEqual("S03", self.mod.format_season(3))
        self.assertEqual("S01E02", self.mod.format_episode(1, 2))
        output = io.StringIO()
        self.mod.print_episode_csv(shows, output)
        lines = output.getvalue().strip().splitlines()
        self.assertEqual(3, len(lines))
        self.assertIn('"Show"', lines[0])
        self.assertIn('"A Show"', lines[1])
        self.assertIn('"The B Show"', lines[2])
        self.assertEqual(
            ["A Show", "The B Show"],
            [entry[0][1] for entry in self.mod.episode_human_sort(shows.values())],
        )

    def test_cli_bad_option_and_help(self):
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(2, self.mod.tvshow_suspicious_cli(["--bogus"]))
            self.assertEqual(2, self.mod.tvshow_suspicious_cli(["-h"]))

    def test_cli_writes_csv_file(self):
        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "out.csv")
            with (
                patch.object(common, "get_plex_url", return_value="http://plex"),
                patch.object(self.mod, "read_from_api", return_value={}) as read,
            ):
                self.assertEqual(0, self.mod.tvshow_suspicious_cli(["-u", "http://plex", "-e", out]))
            read.assert_called_once_with("http://plex")
            with open(out) as f:
                self.assertIn('"Show"', f.read())

    def test_cli_prints_to_stdout(self):
        with (
            patch.object(common, "get_plex_url", return_value="http://plex"),
            patch.object(self.mod, "read_from_api", return_value={}),
            patch("sys.stdout", io.StringIO()) as stdout,
        ):
            self.assertEqual(0, self.mod.tvshow_suspicious_cli([]))
        self.assertIn('"Show"', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
