#!/usr/bin/env python3
"""land.py's --checked: what runs again before a push, on an origin of two commits. No job is sent: the legs a
landing would run are noted instead. And a leg's script run here: its jobs where the landing is stopped, and a
second call beside it. xtask's tests run it."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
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


class Here(unittest.TestCase):
    """A leg whose script runs beside land.py and sends its jobs itself."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name).resolve()
        (self.root / "tree").mkdir()
        potluck = self.root / "bin/potluck"
        potluck.parent.mkdir()
        potluck.write_text(f'#!/bin/sh\necho "$*" >> {self.root}/potluck.said\n')
        potluck.chmod(0o755)
        for patch in (mock.patch.dict(os.environ, PATH=f"{potluck.parent}:{os.environ['PATH']}"),
                      mock.patch.object(land.Landing, "head", lambda _: "0" * 40),
                      mock.patch.object(land, "say", lambda _: None)):
            patch.start()
            self.addCleanup(patch.stop)

    def landing(self):
        return land.Landing(self.root, self.root, types.SimpleNamespace(again=[]), "base")

    def begin(self, landing, script, *mended):
        """LANDING's run of SCRIPT on a thread, and the list its exit code goes to."""
        codes = []
        run = ["bash", "-c", script]
        thread = threading.Thread(target=lambda: codes.append(landing.here("cards", run, *mended)[0]))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(landing.stopping.set)
        return thread, codes

    def until(self, path):
        for _ in range(600):
            if path.exists():
                return
            time.sleep(0.05)
        self.fail(f"no {path.name}")

    def test_a_stop_ends_the_scripts_background_and_cancels_every_job_it_sent(self):
        landing = self.landing()
        answers = self.root / f"{'0' * 12}-cards"
        answers.mkdir()
        thread, codes = self.begin(landing, f"""
            echo 'test-archive: 1-a: job a-1'
            echo '{{"job":"a-2"}}' > '{answers}/1-a-or-1.json'
            sleep 300 &
            echo $! > '{self.root}/background'
            touch '{self.root}/ready'
            wait""")
        self.until(self.root / "ready")
        landing.stopping.set()
        thread.join(30)
        self.assertEqual(len(codes), 1)
        self.assertNotEqual(codes[0], 0)
        self.assertEqual((self.root / "potluck.said").read_text(), "cancel a-1\ncancel a-2\n")
        with self.assertRaises(ProcessLookupError):
            for _ in range(100):  # init may take a moment to reap it
                os.kill(int((self.root / "background").read_text()), 0)
                time.sleep(0.05)

    def test_a_second_call_waits_for_the_first_ones_cards_and_runs_none(self):
        script = f"echo ran >> '{self.root}/runs'; until [ -e '{self.root}/go' ]; do sleep 0.05; done"
        first, first_codes = self.begin(self.landing(), script)
        self.until(self.root / "runs")
        second, second_codes = self.begin(self.landing(), script)
        time.sleep(0.5)
        self.assertEqual(second_codes, [])
        (self.root / "go").touch()
        first.join(30)
        second.join(30)
        self.assertEqual((first_codes, second_codes), ([0], [0]))
        self.assertEqual((self.root / "runs").read_text(), "ran\n")

    def test_a_red_that_passed_alone_is_green_for_a_second_call_too(self):
        script = f"echo ran >> '{self.root}/runs'; exit 1"
        first, first_codes = self.begin(self.landing(), script, lambda log: True)
        first.join(30)
        second, second_codes = self.begin(self.landing(), script)
        second.join(30)
        self.assertEqual((first_codes, second_codes), ([0], [0]))
        self.assertEqual((self.root / "runs").read_text(), "ran\n")


if __name__ == "__main__":
    unittest.main()
