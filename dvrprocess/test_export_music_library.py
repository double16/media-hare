import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import export_music_library


class FakeTrack:
    def __init__(self, title):
        self.title = title


class FakeAlbum:
    def __init__(self, artist, title, year, tracks):
        self._artist = Mock()
        self._artist.title = artist
        self.title = title
        self.year = year
        self._tracks = tracks

    def artist(self):
        return self._artist

    def tracks(self):
        return self._tracks


class FakeLibrary:
    def __init__(self, albums):
        self._albums = albums

    def section(self, name):
        assert name == "Music"
        return Mock(albums=lambda: self._albums)


class ExportMusicLibraryTest(unittest.TestCase):
    def test_get_music_library_flattens_albums(self):
        plex = Mock(library=FakeLibrary([FakeAlbum("A", "Album", 1999, [FakeTrack("One"), FakeTrack("Two")])]))
        self.assertEqual(
            [
                {"artist": "A", "album": "Album", "year": 1999, "title": "One"},
                {"artist": "A", "album": "Album", "year": 1999, "title": "Two"},
            ],
            export_music_library.get_music_library(plex),
        )

    def test_get_music_library_empty(self):
        self.assertEqual([], export_music_library.get_music_library(Mock(library=FakeLibrary([]))))

    def test_main_writes_json(self):
        plex = Mock(library=FakeLibrary([FakeAlbum("B", "Album2", 2001, [FakeTrack("T")])]))
        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, "out.json")
            with (
                patch.object(export_music_library, "PlexServer", return_value=plex) as server,
                patch.object(export_music_library.common, "get_plex_url", return_value="http://plex"),
                patch("sys.argv", ["export_music_library.py", "--filename", filename]),
            ):
                export_music_library.main()
            self.assertEqual("http://plex", server.call_args[0][0])
            with open(filename) as f:
                self.assertEqual([{"artist": "B", "album": "Album2", "year": 2001, "title": "T"}], json.load(f))

    def test_main_uses_explicit_token_and_url(self):
        plex = Mock(library=FakeLibrary([]))
        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, "out.json")
            with (
                patch.object(export_music_library, "PlexServer", return_value=plex) as server,
                patch.object(export_music_library.common, "get_plex_url", return_value="http://plex"),
                patch(
                    "sys.argv",
                    ["export_music_library.py", "--token", "tok", "--url", "http://other", "--filename", filename],
                ),
            ):
                export_music_library.main()
            self.assertEqual(("http://other", "tok"), server.call_args[0])
