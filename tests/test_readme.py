"""Generated documentation follows actual examples and detects stale output."""

import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path


class TestReadme(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = Path(__file__).resolve().parents[1]
        package = tomllib.loads((source / "pyproject.toml").read_text())["project"]["name"].replace("-", "_")
        (self.root / "pyproject.toml").write_text(
            '[project]\nname = "newton-solver-check"\ndescription = "A documentation fixture"\ndependencies = []\n'
        )
        (self.root / "tools").mkdir()
        shutil.copyfile(source / "tools/build_readme.py", self.root / "tools/build_readme.py")
        (self.root / "docs").mkdir()
        (self.root / "docs/method.md").write_text("## Method\n\n$$M v = p$$\n")
        self.examples = self.root / "src/newton_solver_check/examples"
        self.examples.mkdir(parents=True)
        shutil.copyfile(source / "src" / package / "examples/__main__.py", self.examples / "__main__.py")
        self.add_example("first")

    def add_example(self, name, headless=False):
        (self.examples / f"example_{name}.py").write_text(
            f'"""Description for {name}."""\nHEADLESS = {headless}\n'
            'raise RuntimeError("documentation must not import examples")\n'
            'if __name__ == "__main__":\n    pass\n'
        )

    def build(self, *arguments):
        return subprocess.run(
            [sys.executable, str(self.root / "tools/build_readme.py"), *arguments],
            capture_output=True,
            text=True,
        )

    def test_discovery_and_stale_check(self):
        self.assertEqual(self.build().returncode, 0)
        self.assertEqual(self.build("--check").returncode, 0)
        self.add_example("second")
        stale = self.build("--check")
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("README.md is stale", stale.stderr)
        self.assertEqual(self.build().returncode, 0)
        text = (self.root / "README.md").read_text()
        self.assertIn("Description for second.", text)
        self.assertIn("src/newton_solver_check/examples/example_second.py", text)
        self.assertEqual(text.count("**[second]"), 1)
        self.assertNotIn("Create a solver", text)
        self.assertEqual(self.build("--check").returncode, 0)

    def test_method_edits_and_required_media_are_checked(self):
        self.assertEqual(self.build().returncode, 0)
        (self.root / "docs/method.md").write_text("## Method\n\n$$M a = f$$\n")
        self.assertNotEqual(self.build("--check").returncode, 0)
        required = self.build("--require-videos")
        self.assertNotEqual(required.returncode, 0)
        self.assertIn("Missing video or preview for first", required.stderr)
        self.assertEqual(self.build().returncode, 0)
        self.assertIn("$$M a = f$$", (self.root / "README.md").read_text())

    def test_a_terminal_only_example_without_a_clip_says_so_and_only_an_example_with_a_viewer_needs_one(self):
        self.add_example("first", headless=True)
        self.assertEqual(self.build("--require-videos").returncode, 0)
        cell = "Description for first.<br>Runs in the terminal and has no clip.<br>`./docker/run.sh first`"
        self.assertIn(cell, (self.root / "README.md").read_text())
        self.add_example("second")
        self.assertIn("Missing video or preview for second", self.build("--require-videos").stderr)
        self.assertEqual(self.build().returncode, 0)
        text = (self.root / "README.md").read_text()
        self.assertIn(cell, text)
        self.assertIn("Description for second.<br>Video not recorded yet: ", text)

    def test_an_overview_stands_in_the_readme_in_place_of_the_method(self):
        (self.root / "docs/method.md").write_text("## Method\n\n$$M a = f$$\n")
        (self.root / "docs/overview.md").write_text("# Overview\n\nShort. See the [method](method.md).\n")
        self.assertEqual(self.build().returncode, 0)
        text = (self.root / "README.md").read_text()
        self.assertIn("## Overview\n\nShort. See the [method](docs/method.md).", text)
        self.assertNotIn("$$M a = f$$", text)
        self.assertLess(text.index("## Examples"), text.index("## Overview"))


if __name__ == "__main__":
    unittest.main()
