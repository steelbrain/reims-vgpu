#!/usr/bin/env python3
"""keep_qemu.py on a repository and clones of QEMU of the test's own: a commit that a branch names outlives the clone
it was made in, and one that is nowhere is told. xtask's tests run it."""

import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("keep_qemu", HERE / "keep_qemu.py")
keep_qemu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(keep_qemu)


class Keep(unittest.TestCase):
    """A main checkout whose development names a commit that QEMU's origin has."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        git = {f"GIT_{who}_{what}": "test@example.invalid"
               for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")}
        env = mock.patch.dict(os.environ, {**git, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull})
        env.start()
        self.addCleanup(env.stop)
        self.origin, self.main = self.root / "origin", self.root / "main"
        self.qemu = self.main / "vendor/qemu"
        self.git("init", "-q", "-b", "ours", str(self.origin), cwd=self.root)
        self.git("commit", "-q", "--allow-empty", "-m", "QEMU's first", cwd=self.origin)
        self.git("init", "-q", "-b", "development", str(self.main), cwd=self.root)
        self.git("clone", "-q", str(self.origin), str(self.qemu), cwd=self.root)
        self.name(self.main, self.git("rev-parse", "HEAD", cwd=self.origin))

    def git(self, *words, cwd=None):
        return subprocess.run(["git", *words], cwd=cwd or self.main, check=True, capture_output=True,
                              text=True).stdout.strip()

    def name(self, tree, commit, when=None):
        """A commit in TREE that names COMMIT of QEMU."""
        self.git("update-index", "--add", "--cacheinfo", f"160000,{commit},vendor/qemu", cwd=tree)
        with mock.patch.dict(os.environ, {"GIT_COMMITTER_DATE": when} if when else {}):
            self.git("commit", "-q", "--allow-empty", "-m", f"Take {commit[:8]}", cwd=tree)

    def lane(self, name, when=None):
        """A lane's worktree on a branch NAME, which names a commit made in its own clone of QEMU."""
        tree = self.root / name
        self.git("worktree", "add", "-q", "-b", name, str(tree))
        shutil.rmtree(tree / "vendor/qemu", ignore_errors=True)
        self.git("clone", "-q", str(self.origin), str(tree / "vendor/qemu"))
        self.git("commit", "-q", "--allow-empty", "-m", f"{name}'s own", cwd=tree / "vendor/qemu")
        commit = self.git("rev-parse", "HEAD", cwd=tree / "vendor/qemu")
        self.name(tree, commit, when)
        return tree, commit

    def keep(self, *clones, **how):
        """(the commits it found nowhere, what it said)."""
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            lost = keep_qemu.keep(str(self.main), clones, **how)
        return lost, said.getvalue()

    def kept(self):
        return self.git("for-each-ref", "--format=%(refname:lstrip=2)", "refs/kept", cwd=self.qemu).split()

    def test_a_named_commit_outlives_the_clone_it_was_made_in(self):
        tree, commit = self.lane("lane")
        self.assertEqual(self.keep()[0], {})
        shutil.rmtree(tree)
        self.git("gc", "-q", "--prune=now", cwd=self.qemu)
        self.assertEqual(self.git("log", "-1", "--format=%s", commit, cwd=self.qemu), "lane's own")
        self.assertEqual(self.kept(), [commit])
        self.assertEqual(self.keep(), ({}, ""))

    def test_one_that_lies_in_the_module_without_a_branch_is_held_there(self):
        tree, commit = self.lane("lane")
        self.git("fetch", "-q", str(tree / "vendor/qemu"), commit, cwd=self.qemu)
        self.keep()
        self.assertEqual(self.kept(), [commit])

    def test_what_origin_has_is_not_kept_again(self):
        self.assertEqual(self.keep(), ({}, ""))
        self.assertEqual(self.kept(), [])

    def test_a_dry_run_keeps_nothing(self):
        self.lane("lane")
        lost, said = self.keep(dry=True)
        self.assertEqual((lost, self.kept()), ({}, []))
        self.assertIn("would keep 1 ", said)

    def test_a_clone_outside_the_worktrees_is_looked_at_where_it_is_named(self):
        tree, commit = self.lane("lane")
        shutil.move(tree / "vendor/qemu", self.root / "elsewhere")
        self.assertEqual(self.keep()[0], {commit: ["lane"]})
        self.assertEqual(self.keep(self.root / "elsewhere")[0], {})
        self.assertEqual(self.kept(), [commit])

    def test_a_lost_commit_is_told_by_name_where_its_branch_is_new_and_counted_where_it_is_old(self):
        for name, when in (("new", None), ("old", "2026-01-01T00:00:00Z")):
            tree, commit = self.lane(name, when)
            shutil.rmtree(tree / "vendor/qemu")
            if name == "new":
                new = commit
        lost, said = self.keep()
        self.assertEqual(lost, {new: ["new"]})
        self.assertIn(f"no clone has {new[:12]}, which new names", said)
        self.assertIn("1 commits that only older branches name", said)
        self.assertEqual(len(self.keep(everything=True)[0]), 2)


if __name__ == "__main__":
    unittest.main()
