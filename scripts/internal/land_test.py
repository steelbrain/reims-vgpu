#!/usr/bin/env python3
"""land.py's --checked: what runs again before a push, on an origin of two commits. No job is sent: the legs a
landing would run are noted instead. xtask's tests run it."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("land", HERE / "land.py")
land = importlib.util.module_from_spec(spec)
spec.loader.exec_module(land)

LIBRARY = "crates/reims-vgpu/src/lib.rs"
CTL = "crates/reims-ctl/src/main.rs"
CHEAP = ["lints", "lints-mac", "rustdoc"]


class Checked(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name).resolve()
        for name in ("AUTHOR", "COMMITTER"):
            os.environ[f"GIT_{name}_NAME"], os.environ[f"GIT_{name}_EMAIL"] = "Test", "test@example.invalid"
        os.environ["GIT_CONFIG_GLOBAL"] = os.environ["GIT_CONFIG_SYSTEM"] = os.devnull
        self.origin = f"file://{root}/origin.git"
        self.main = root / "main"
        self.git("init", "-q", "--bare", str(root / "origin.git"), cwd=root)
        self.git("init", "-q", "-b", "development", str(self.main), cwd=root)
        self.git("remote", "add", "origin", self.origin)
        (self.main / ".gitignore").write_text("target\n")
        self.commit("base", {LIBRARY: "// base\n", CTL: "// base\n", ".gitignore": "target\n"})
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.git("checkout", "-q", "-b", "change")
        self.commit("a change", {LIBRARY: "// changed\n"})
        self.runs, self.during = [], None

    def git(self, *words, cwd=None):
        return subprocess.run(["git", *words], cwd=cwd or self.main, check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self, message, files):
        for path, text in files.items():
            (self.main / path).parent.mkdir(parents=True, exist_ok=True)
            (self.main / path).write_text(text)
        self.git("add", *files)
        self.git("commit", "-q", "-m", message)

    def move_origin(self):
        """Another landing: reims-ctl changes on origin."""
        at = self.git("branch", "--show-current")
        self.git("checkout", "-q", "-b", "other", "origin/development")
        self.commit("another landing", {CTL: "// other\n"})
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.git("checkout", "-q", at)

    def land(self, *words):
        """The exit code of land.py; self.runs has the legs of each of its rounds."""
        self.runs = []

        def run(landing, plan, only=None):
            self.runs.append([name for name in plan.legs if only is None or name in only])
            if self.during:
                self.during, during = None, self.during
                during()
            return True

        patches = [mock.patch.object(land.Landing, "run", run), mock.patch.object(land, "machines", lambda repo: None),
                   mock.patch.object(land, "ci_is_red", lambda url: None), mock.patch.object(land, "windows", lambda *_: 0),
                   mock.patch.object(sys, "argv", ["land.py", *words])]
        at = os.getcwd()
        os.chdir(self.main)
        try:
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
                for patch in patches:
                    stack.enter_context(patch)
                return land.main()
        finally:
            os.chdir(at)

    def check_ahead(self):
        """The tip that a call without --push found green; the change then has another message."""
        self.assertEqual(self.land("change"), 0)
        self.assertEqual(self.runs, [[*CHEAP, "tests-mac", "tests-gpus"]])
        tip = self.git("rev-parse", "change")
        self.git("commit", "-q", "--amend", "-m", "a change, said better")
        return tip

    def landed(self):
        self.assertEqual(self.git("ls-remote", self.origin, "development").split()[0],
                         self.git("ls-remote", self.origin, "master").split()[0])
        return self.git("ls-remote", self.origin, "development").split()[0]

    def test_the_same_tree_runs_nothing_again(self):
        tip = self.check_ahead()
        self.assertEqual(self.land("--push", "--checked", tip, "change"), 0)
        self.assertEqual(self.runs, [[]])
        self.assertEqual(self.landed(), self.git("rev-parse", "change"))

    def test_a_tip_rebased_on_another_landing_runs_the_cheap_legs_again(self):
        tip = self.check_ahead()
        self.move_origin()
        self.assertEqual(self.land("--push", "--checked", tip, "change"), 0)
        self.assertEqual(self.runs, [CHEAP])
        self.assertEqual(self.git("show", f"{self.landed()}:{CTL}", cwd=self.main), "// other")

    def test_a_landing_between_the_check_of_the_tree_and_the_push_does_too(self):
        tip = self.check_ahead()
        self.during = self.move_origin
        self.assertEqual(self.land("--push", "--checked", tip, "change"), 0)
        self.assertEqual(self.runs, [[], CHEAP])

    def test_a_tip_no_landing_found_green_is_refused(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.land("--push", "--checked", "change", "change")
        self.assertEqual(self.runs, [])


if __name__ == "__main__":
    unittest.main()
