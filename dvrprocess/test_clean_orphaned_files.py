import os
import tempfile
import unittest
from unittest.mock import patch

import clean_orphaned_files


def _touch(path, content="x"):
    with open(path, "w") as f:
        f.write(content)


class CleanOrphanedFilesTest(unittest.TestCase):
    def test_removes_orphaned_edl_and_keeps_present_mkv(self):
        with tempfile.TemporaryDirectory() as root:
            _touch(os.path.join(root, "Show.mkv"))
            _touch(os.path.join(root, "Show.edl"))
            _touch(os.path.join(root, "Orphan.edl"))
            clean_orphaned_files.find_orphaned_files(root)
            self.assertTrue(os.path.exists(os.path.join(root, "Show.edl")))
            self.assertFalse(os.path.exists(os.path.join(root, "Orphan.edl")))
            self.assertTrue(os.path.exists(os.path.join(root, "Show.mkv")))

    def test_dry_run_keeps_files(self):
        with tempfile.TemporaryDirectory() as root:
            _touch(os.path.join(root, "Orphan.edl"))
            clean_orphaned_files.find_orphaned_files(root, dry_run=True)
            self.assertTrue(os.path.exists(os.path.join(root, "Orphan.edl")))

    def test_bak_edl_special_case_skipped(self):
        with tempfile.TemporaryDirectory() as root:
            _touch(os.path.join(root, "Show.mkv"))
            _touch(os.path.join(root, "Show.bak.edl"))
            clean_orphaned_files.find_orphaned_files(root)
            self.assertTrue(os.path.exists(os.path.join(root, "Show.bak.edl")))

    def test_dry_run_empty_directory_kept(self):
        with tempfile.TemporaryDirectory() as root:
            _touch(os.path.join(root, "Orphan.edl"))
            clean_orphaned_files.find_orphaned_files(root, dry_run=True)
            self.assertTrue(os.path.exists(root))
            self.assertTrue(os.path.exists(os.path.join(root, "Orphan.edl")))

    def test_empty_directory_removed_with_metadata_files(self):
        with tempfile.TemporaryDirectory() as root:
            sub = os.path.join(root, "sub")
            os.makedirs(sub)
            _touch(os.path.join(sub, "Orphan.edl"))
            _touch(os.path.join(sub, "comskip.ini"))
            clean_orphaned_files.find_orphaned_files(root)
            self.assertFalse(os.path.exists(sub))

    def test_directory_with_other_files_kept(self):
        with tempfile.TemporaryDirectory() as root:
            _touch(os.path.join(root, "Orphan.edl"))
            _touch(os.path.join(root, "keep.txt"))
            clean_orphaned_files.find_orphaned_files(root)
            self.assertTrue(os.path.exists(root))
            self.assertTrue(os.path.exists(os.path.join(root, "keep.txt")))

    def test_main_with_root_dir(self):
        with patch.object(clean_orphaned_files, "find_orphaned_files") as finder:
            clean_orphaned_files.main(["--root_dir", "/media", "--dry-run"])
        finder.assert_called_once_with("/media", dry_run=True)

    def test_main_without_root_dir_uses_media_paths(self):
        with (
            patch.object(clean_orphaned_files.common, "get_media_paths", return_value=["/a", "/b"]),
            patch.object(clean_orphaned_files, "find_orphaned_files") as finder,
        ):
            clean_orphaned_files.main([])
        self.assertEqual([("/a",), ("/b",)], [call.args for call in finder.call_args_list])
