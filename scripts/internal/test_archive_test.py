#!/usr/bin/env python3
"""test-archive.sh: every job it sends has metal2vulkan at the commit Cargo.toml names, the cards' jobs too. Stand-ins
for dispatch.sh and potluck note what they were given. xtask's tests run it."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DISPATCH = """#!/bin/sh
for word; do printf '%s\\0' "$word"; done > "$SAID/$$.sent"
echo '{"job":"j-'$$'"}'
"""
POTLUCK = """#!/bin/sh
[ "$1" = why ] && echo "job $2 is running"
[ "$1" = wait ] && echo "     Summary [ 1.000s] 1 test run: 1 passed, 0 skipped"
exit 0
"""


@unittest.skipIf(sys.platform == "win32", "a landing's tests are not sent from Windows")
class Carried(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.env = {**os.environ, "PATH": f"{self.root}/bin:{os.environ['PATH']}", "SAID": f"{self.root}/said",
                    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        for name in ("CARRY", "OUT", "GIT_DIR", "GIT_WORK_TREE", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"):
            self.env.pop(name, None)
        self.runtime, self.main = self.root / "metal2vulkan", self.root / "main"
        self.put(self.root / "bin/potluck", POTLUCK)
        self.rev = self.repository(self.runtime)
        self.put(self.main / "scripts/internal/dispatch.sh", DISPATCH)
        shutil.copy(HERE / "test-archive.sh", self.main / "scripts/internal")
        self.pins(self.rev)
        self.repository(self.main)

    def put(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def pins(self, rev):
        self.put(self.main / "Cargo.toml", f'metal2vulkan = {{ git = "https://example.org/m", rev = "{rev}" }}\n')

    def git(self, where, *words):
        return subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@example.org", *words], cwd=where,
                              env=self.env, check=True, capture_output=True, text=True).stdout.strip()

    def repository(self, where):
        """The one commit of a new repository of what is in WHERE."""
        where.mkdir(exist_ok=True)
        self.git(where, "init", "-q")
        self.git(where, "add", ".")
        self.git(where, "commit", "-q", "--allow-empty", "-m", "a")
        return self.git(where, "rev-parse", "HEAD")

    def carried(self, where, **variables):
        """(the exit code, what each job sent from the checkout WHERE was given with --carry, what was said)."""
        said = self.root / "said"
        shutil.rmtree(said, ignore_errors=True)
        said.mkdir()
        ran = subprocess.run([where / "scripts/internal/test-archive.sh", "--build-on", "a", "1002:15bf/b", "10de:2c19/c"],
                             env={**self.env, **variables}, capture_output=True, text=True)
        sent = [job.read_text().split("\0") for job in said.glob("*.sent")]
        return ran.returncode, [[job[n + 1] for n, word in enumerate(job) if word == "--carry"] for job in sent], ran.stderr

    def test_the_build_and_each_cards_job_have_the_checkout_beside(self):
        worktree = self.root / "elsewhere/tree"
        self.git(self.main, "worktree", "add", "-q", str(worktree))
        for where in (self.main, worktree):
            self.assertEqual(self.carried(where)[:2], (0, [[f"{self.runtime}@{self.rev}"]] * 3))

    def test_a_checkout_that_is_named_is_taken(self):
        self.assertEqual(self.carried(self.main, CARRY="/other@0123")[:2], (0, [["/other@0123"]] * 3))

    def test_nothing_is_sent_where_the_checkout_beside_lacks_the_commit(self):
        self.pins("0" * 40)
        code, jobs, said = self.carried(self.main)
        self.assertEqual((code, jobs), (1, []))
        self.assertIn("fetch it there", said)

    def test_without_a_checkout_beside_the_jobs_go_as_they_are(self):
        shutil.rmtree(self.runtime)
        self.assertEqual(self.carried(self.main)[:2], (0, [[]] * 3))


if __name__ == "__main__":
    unittest.main()
