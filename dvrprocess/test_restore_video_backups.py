import os
import tempfile
import unittest
from unittest.mock import patch

import restore_video_backups


class RestoreVideoBackupsTest(unittest.TestCase):
    def test_empty_argv_returns_255(self):
        self.assertEqual(255, restore_video_backups.restore_video_backups_cli([]))

    def test_restores_backup_and_skips_non_video(self):
        with tempfile.TemporaryDirectory() as root:
            backup = os.path.join(root, ".~Show.mkv")
            other = os.path.join(root, ".~notes.txt")
            with open(backup, "w") as f:
                f.write("video")
            with open(other, "w") as f:
                f.write("notes")
            with patch.object(
                restore_video_backups.common,
                "is_video_file",
                side_effect=lambda path: path.endswith(".mkv"),
            ):
                self.assertIsNone(restore_video_backups.restore_video_backups_cli([root]))
            self.assertTrue(os.path.exists(os.path.join(root, "Show.mkv")))
            self.assertFalse(os.path.exists(backup))
            self.assertTrue(os.path.exists(other))

    def test_main_uses_argv_and_setup_cli(self):
        with (
            patch.object(restore_video_backups.common, "setup_cli") as setup_cli,
            patch.object(restore_video_backups, "restore_video_backups_cli", return_value=0) as cli,
            patch.object(restore_video_backups.sys, "argv", ["restore_video_backups.py", "/media"]),
        ):
            self.assertEqual(0, restore_video_backups.main())
        setup_cli.assert_called_once_with()
        cli.assert_called_once_with(["/media"])
