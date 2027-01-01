#!/usr/bin/env python3
"""mini-base.sh: which files a seeded job builds again. Stand-ins for the Windows machine's own tools come first
on the PATH, as they do there. xtask's tests run it."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = {
    # Windows' own, which take none of the options that the script gives them.
    "find": "echo 'FIND: Parameter format not correct' >&2; exit 2",
    "sort": "echo '-uThe system cannot find the file specified.' >&2; exit 1",
    # What the script has there and a Linux or a Mac has not.
    "cygpath": 'shift; echo "$1"',
    "robocopy": 'cp -pR "$1/." "$2/"',
    # What the packages asked for need, in cargo tree's lines.
    "cargo": 'printf "%s v0.1.0 (P:\\\\w)\\r\\n" $NEEDS',
}
OLD = 978307200  # 2001


class Seed(unittest.TestCase):
    """A base of one commit, and a workspace with another."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name).resolve()
        self.env = {**os.environ, "PATH": f"{self.root}/tools:{os.environ['PATH']}", "MINIBASE_DIR": f"{self.root}/named",
                    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        for name in ("MINIBASE", "RUSTC_WRAPPER", "GIT_DIR", "GIT_WORK_TREE"):
            self.env.pop(name, None)
        for name in ("AUTHOR", "COMMITTER"):
            self.env[f"GIT_{name}_NAME"], self.env[f"GIT_{name}_EMAIL"] = "Test", "test@example.invalid"
        (self.root / "tools").mkdir()
        for name, body in TOOLS.items():
            tool = self.root / "tools" / name
            tool.write_text(f"#!/bin/sh\n{body}\n")
            tool.chmod(0o755)
        self.base, self.job = self.root / "base", self.root / "job"
        self.base.mkdir()
        self.git(self.base, "init", "-q")
        for name in ("crates/a/same.rs", "crates/a/changed.rs", "b/sam\u00e9.rs", "b/gone.rs"):
            (self.base / name).parent.mkdir(parents=True, exist_ok=True)
            (self.base / name).write_text("// base\n")
        (self.base / ".gitignore").write_text("target\n")
        self.git(self.base, "add", ".")
        self.git(self.base, "commit", "-q", "-m", "base")
        (self.base / "target").mkdir()
        (self.base / "target/unit").write_text("the base's code")
        self.unit(self.base, "a", "crates\\a\\changed.rs", "crates\\a\\same.rs")
        self.run_script(self.base, "publish")
        self.git(self.root, "clone", "-q", str(self.base), str(self.job))

    def git(self, cwd, *words):
        subprocess.run(["git", *words], cwd=cwd, env=self.env, check=True, capture_output=True)

    def run_script(self, cwd, *words, script=HERE / "mini-base.sh"):
        ran = subprocess.run(["bash", str(script), *words], cwd=cwd, env=self.env, capture_output=True, text=True)
        self.said = ran.stdout + ran.stderr
        return ran.returncode

    def unit(self, tree, name, *read, kind="lib"):
        """One that cargo has the compiler make from the files READ, as it lists them on Windows: long before the
        seed in the base, and after it in the job. Both are said outright, as a file system's clock stands still
        for some milliseconds, in which the seed and a stand-in's whole build fit."""
        unit = tree / f"target/x86_64-pc-windows-gnullvm/debug/build/{name}/0123"
        for part in ("fingerprint", "out"):
            (unit / part).mkdir(parents=True, exist_ok=True)
        (unit / "fingerprint/invoked.timestamp").write_text("")
        made = OLD if tree == self.base else time.time() + 60
        os.utime(unit / "fingerprint/invoked.timestamp", (made, made))
        (unit / f"fingerprint/{kind}-{name}").write_text("")
        (unit / f"out/{name}.d").write_text(f"P:\\w\\{name}.d: {' '.join(read)}\n\n" + "".join(f"{f}:\n" for f in read))

    def change(self):
        (self.job / "crates/a/changed.rs").write_text("// changed\n")
        (self.job / "b/n\u00e9w.rs").write_text("// new\n")
        self.git(self.job, "rm", "-q", "b/gone.rs")
        self.git(self.job, "add", ".")
        self.git(self.job, "commit", "-q", "-m", "a change")

    def newer(self):
        return sorted(str(p.relative_to(self.job)) for p in self.job.rglob("*.rs") if p.stat().st_mtime > OLD)

    def test_what_differs_from_the_base_is_built_again_and_nothing_else(self):
        self.change()
        self.assertEqual(self.run_script(self.job, "seed"), 0, self.said)
        self.assertEqual(self.newer(), ["b/n\u00e9w.rs", "crates/a/changed.rs"])
        self.assertEqual((self.job / "target/unit").read_text(), "the base's code")
        self.assertNotIn("FIND", self.said)
        self.unit(self.job, "a", "crates\\a\\changed.rs", "crates\\a\\same.rs")
        self.assertEqual(self.run_script(self.job, "built"), 0, self.said)

    def test_a_build_that_kept_the_bases_unit_of_a_changed_file_fails(self):
        self.change()
        self.assertEqual(self.run_script(self.job, "seed"), 0, self.said)
        self.unit(self.job, "b", "b\\sam\u00e9.rs")
        self.assertEqual(self.run_script(self.job, "built"), 1, self.said)
        self.assertIn("this build has the base's code", self.said)
        self.assertIn("crates/a/changed.rs", self.said)

    def built_of_b(self, *needs, script=HERE / "mini-base.sh"):
        """What `built` answers of a build of package b, which needs NEEDS and compiled b, and zzz for another."""
        self.change()
        self.assertEqual(self.run_script(self.job, "seed"), 0, self.said)
        for name in ("b", "zzz"):
            self.unit(self.job, name, "crates\\b\\n\u00e9w.rs", "b\\n\u00e9w.rs")
        self.env["NEEDS"] = " ".join(("b", *needs))
        return self.run_script(self.job, "built", "-p", "b", script=script)

    def test_a_package_that_the_build_does_not_need_may_stay_the_bases(self):
        self.assertEqual(self.built_of_b(), 0, self.said)

    def test_a_package_that_the_build_needs_may_not(self):
        self.assertEqual(self.built_of_b("a"), 1, self.said)
        self.assertIn("crates/a/changed.rs", self.said)

    def test_a_unit_the_build_does_not_need_hides_none_wherever_it_is_listed(self):
        """find's order is the file system's: here the units of packages that the build does not need come first
        and last, by a find that sorts what it names."""
        for name in ("0", "zz"):
            self.unit(self.base, name, "b\\sam\u00e9.rs")
        sorts = self.root / "sorts.sh"
        text = (HERE / "mini-base.sh").read_text()
        sorts.write_text(text.replace('find() { /usr/bin/find "$@"; }', 'find() { /usr/bin/find "$@" | LC_ALL=C /usr/bin/sort; }'))
        self.assertNotEqual(sorts.read_text(), text)
        self.assertEqual(self.built_of_b("a", script=sorts), 1, self.said)
        self.assertIn("crates/a/changed.rs", self.said)

    def test_a_list_that_cannot_be_written_fails(self):
        self.change()
        self.assertEqual(self.run_script(self.job, "seed"), 0, self.said)
        (self.job / "target/minibase.read.new").mkdir()
        self.unit(self.job, "a", "crates\\a\\changed.rs", "crates\\a\\same.rs")
        self.assertEqual(self.run_script(self.job, "built"), 1, self.said)
        self.assertIn("could not be listed", self.said)

    def test_the_tests_of_a_package_that_the_build_needs_may(self):
        self.unit(self.base, "a", "crates\\a\\changed.rs", kind="test-lib")
        (self.base / "target/x86_64-pc-windows-gnullvm/debug/build/a/0123/fingerprint/lib-a").unlink()
        self.assertEqual(self.built_of_b("a"), 0, self.said)

    def test_the_bases_own_commit_builds_nothing_again(self):
        self.assertEqual(self.run_script(self.job, "seed"), 0, self.said)
        self.assertEqual(self.newer(), [])
        self.assertEqual(self.run_script(self.job, "built"), 0, self.said)

    def test_a_seed_that_marks_too_little_fails_and_leaves_no_build(self):
        self.change()
        broken = self.root / "broken.sh"
        text = (HERE / "mini-base.sh").read_text()
        broken.write_text(text.replace('sort() { /usr/bin/sort "$@"; }\n', ""))
        self.assertNotEqual(broken.read_text(), text)
        self.assertEqual(self.run_script(self.job, "seed", script=broken), 1, self.said)
        self.assertIn("mini-base: RED: 2 files differ", self.said)
        self.assertFalse((self.job / "target").exists())


if __name__ == "__main__":
    sys.exit(unittest.main())
