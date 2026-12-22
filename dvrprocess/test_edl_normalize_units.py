import importlib.util
import os
import tempfile
import unittest


def _load():
    spec = importlib.util.spec_from_file_location(
        "edl_normalize", os.path.join(os.path.dirname(__file__), "edl_normalize.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EdlNormalizeTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def _write(self, root, name, content):
        path = os.path.join(root, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def test_normalize_converts_seconds(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(root, "Show.edl", "## comment 12.5\n100.0 200.5 0\n")
            self.assertEqual(0, self.mod.edl_normalize(path))
            with open(path) as f:
                self.assertEqual("## comment 12.5\n00:01:40.000 00:03:20.500 0\n", f.read())

    def test_normalize_to_new_filename_leaves_original(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(root, "Show.edl", "100.0 200.0 0\n")
            out = os.path.join(root, "Out.edl")
            self.mod.edl_normalize(path, out)
            with open(path) as f:
                self.assertEqual("100.0 200.0 0\n", f.read())
            with open(out) as f:
                self.assertEqual("00:01:40.000 00:03:20.000 0\n", f.read())

    def test_simplify_converts_timestamps(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(root, "Show.edl", "00:01:40.000 00:03:20.500 0\n")
            self.assertEqual(0, self.mod.edl_simplify(path))
            with open(path) as f:
                self.assertEqual("100.0 200.5 0\n", f.read())

    def test_no_change_does_not_rewrite(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(root, "Show.edl", "00:01:40.000 0\n")
            mtime = os.stat(path).st_mtime
            self.mod.edl_normalize(path)
            self.assertEqual(mtime, os.stat(path).st_mtime)

    def test_cli_processes_files(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._write(root, "Show.edl", "100.0 200.0 0\n")
            self.assertEqual(0, self.mod.edl_normalize_cli([path]))


if __name__ == "__main__":
    unittest.main()
