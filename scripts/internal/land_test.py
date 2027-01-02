#!/usr/bin/env python3
"""land.py's --checked: what runs again before a push, on an origin of two commits. No job is sent: the legs a
landing would run are noted instead. What runs again after a rebase, and where a job is sent. Whose Windows run
comes next, and what a push says of those that ended red or never ended. When a red run of GitHub's stops one.
Which fixes it refuses for want of a test or a guard. Which tests it repeats. That a push has the disk tidied, and
holds the landing meanwhile. How a leg waits for a machine of one job. And a leg's script run here: its jobs where
the landing is stopped, and a second call beside it. Which legs a landing takes from another that was green on the
same files, and which paths ask for the Mac's. xtask's tests run it."""

import ast
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("land", HERE / "land.py")
land = importlib.util.module_from_spec(spec)
spec.loader.exec_module(land)

LIBRARY = "crates/reims-vgpu/src/lib.rs"
CTL = "crates/reims-ctl/src/main.rs"
WINDOW = "crates/reims-vgpu-window/src/lib.rs"
CHEAP = ["lints", "docs"]


def held(machine, lane="early"):
    """land.hold's value where LANE holds MACHINE for an hour."""
    return f"{machine} {lane} {(datetime.now().astimezone() + timedelta(hours=1)).isoformat(timespec='seconds')}"


class Scripts(unittest.TestCase):
    def test_each_reads_on_python_3_9(self):
        """A job on a Mac can find Apple's Python alone, which is 3.9: a `match` in cancel.py and hold.py ended
        every script that reads them there (01-02)."""
        for script in sorted(Path(__file__).parent.glob("[!.]*.py")):
            with self.subTest(script.name):
                ast.parse(script.read_text(), script.name, feature_version=(3, 9))


class Origin(unittest.TestCase):
    """An origin of one commit, and its checkout on a branch `change` with another."""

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
        self.runs, self.during, self.red_run = [], None, None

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

    def tidy(self, main):
        """In tidy_disk.py's place, which cleans the machine it runs on: the landings that it would find held."""
        self.tidied.append([out.name for out in Path(main, "target/land").iterdir()
                            if out.name != land.GREEN and not self.free(out / "lock")])

    def free(self, lock):
        with open(lock) as f:
            return land.taken(f)

    def land(self, *words, legs=None, windows=lambda *_: 0, at_rest=lambda *_: 0):
        """The exit code of land.py; self.runs has the legs of each of its rounds, self.said what it printed. LEGS
        stands in for each leg instead, where a test is about which of them a round runs."""
        self.runs, self.tidied, said = [], [], io.StringIO()

        def run(landing, plan, only=None):
            self.runs.append([name for name in plan.legs if only is None or name in only])
            if self.during:
                self.during, during = None, self.during
                during()
            return True

        patches = [mock.patch.object(land, "tidy", self.tidy),
                   mock.patch.object(land.Landing, *(("run_leg", legs) if legs else ("run", run))),
                   mock.patch.object(land, "machines", lambda repo: None),
                   mock.patch.object(land, "ci_is_red", lambda url: self.red_run), mock.patch.object(land, "windows", windows),
                   mock.patch.object(land, "at_rest", at_rest),
                   mock.patch.object(sys, "argv", ["land.py", *words])]
        at = os.getcwd()
        os.chdir(self.main)
        try:
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(said):
                for patch in patches:
                    stack.enter_context(patch)
                return land.main()
        finally:
            os.chdir(at)
            self.said = said.getvalue()


class Checked(Origin):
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


FIXED = "pub fn f() -> u32 {\n    2\n}\n"
WITH_TEST = FIXED + """
#[cfg(test)]
mod tests {
    #[test]
    fn f_is_two() {
        assert_eq!(super::f(), 2);
    }
}
"""


class Tidied(Origin):
    def test_a_push_has_the_disk_tidied_while_its_landing_is_held(self):
        self.assertEqual(self.land("change"), 0)
        self.assertEqual(self.tidied, [])
        self.assertEqual(self.land("--push", "change"), 0)
        self.assertEqual([len(held) for held in self.tidied], [1])

    def left(self):
        """The landings' worktrees and branches that are there."""
        return ([str(tree) for tree in self.main.glob("target/land/*/tree")],
                self.git("for-each-ref", "--format=%(refname)", "refs/heads/steelbrain/landing-*", cwd=self.main))

    def test_no_landing_leaves_its_tree_whatever_became_of_it(self):
        self.assertEqual(self.land("change"), 0)
        self.assertEqual(self.left(), ([], ""), "a green one that was not pushed")
        self.assertEqual(self.land("change", legs=lambda landing, name: (name, False)), 1)
        self.assertEqual(self.left(), ([], ""), "a red one")
        self.during = mock.Mock(side_effect=KeyboardInterrupt)
        self.assertEqual(self.land("change"), 1)
        self.assertEqual(self.left(), ([], ""), "one that was stopped")
        with mock.patch.object(land, "Plan", side_effect=SystemExit(2)), self.assertRaises(SystemExit):
            self.land("change")
        self.assertEqual(self.left(), ([], ""), "one that was refused")
        self.assertEqual(self.land("--push", "change"), 0)
        self.assertEqual(self.left(), ([], ""), "one that landed")

    def test_a_tree_that_a_lane_took_for_its_own_stays_and_is_not_landed_from(self):
        def lane():
            tree, = self.main.glob("target/land/*/tree")
            self.git("checkout", "-q", "--detach", "HEAD~1", cwd=tree)
        self.during = lane
        self.assertEqual(self.land("change"), 0)
        self.assertIn("it is on no branch", self.said)
        tree, = self.main.glob("target/land/*/tree")
        at = self.git("rev-parse", "HEAD", cwd=tree)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as said:
            self.land("--push", "change")
        self.assertIn("is not this landing's", said.getvalue())
        self.assertEqual(self.git("rev-parse", "HEAD", cwd=tree), at)

    def test_a_tree_that_another_call_of_the_landing_is_at_stays(self):
        def another():
            path, = self.main.glob("target/land/*/lock")
            lock = open(path, "a")
            self.addCleanup(lock.close)
            land.fcntl.flock(lock, land.fcntl.LOCK_SH)
        self.during = another
        self.assertEqual(self.land("change"), 0)
        self.assertEqual(len(self.left()[0]), 1)

    def test_a_tidying_that_fails_leaves_the_landing_green(self):
        with mock.patch.object(land.subprocess, "run", side_effect=OSError("no python")), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            land.tidy(str(self.main))
        self.assertIn("no python", said.getvalue())


class FixBranch(Origin):
    """A branch `fix` for a test's commits, which land.py refuses before any leg or lands."""

    def setUp(self):
        super().setUp()
        self.git("checkout", "-q", "-b", "fix", "origin/development")

    def refused(self, *branches):
        """What land.py says as it refuses BRANCHES, before any leg."""
        said = io.StringIO()
        with self.assertRaises(SystemExit) as end, contextlib.redirect_stderr(said):
            self.land(*branches)
        self.assertEqual((end.exception.code, self.runs), (2, []))
        return said.getvalue()

    def lands(self, *branches):
        self.assertEqual(self.land(*branches), 0)
        self.assertEqual(len(self.runs), 1)
        return self.said


class Strays(FixBranch):
    """What macOS writes beside a file on a network volume is no part of a change."""

    STRAY = "crates/reims-vgpu/src/._lib.rs"

    def add_by_name(self):
        path = self.main / self.STRAY
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0\5\x16\7\0\2\0\0Mac OS X        \xd7\xff")
        self.git("add", "-f", "--", self.STRAY)
        self.git("commit", "-q", "-m", ":new: Give two")

    def test_a_branch_that_adds_one_is_refused_by_its_name(self):
        self.add_by_name()
        self.assertIn(self.STRAY, self.refused("fix"))
        self.assertIn(self.STRAY, self.refused("--dry-run", "fix"))
        self.assertIn(self.STRAY, self.refused("--leg", "lints", "fix"))

    def test_one_that_a_later_commit_took_out_again_lands(self):
        self.add_by_name()
        self.git("rm", "-q", "--", self.STRAY)
        self.commit(":new: Write two", {LIBRARY: FIXED})
        self.lands("fix")

    def test_a_name_that_only_holds_the_sign_is_no_stray(self):
        self.assertEqual([n for n in ("a/._b.rs", "._b", ".DS_Store", "a/.DS_Store", "a._b", "a/b._c", "a/.b") if
                          land.STRAY.search(n)], ["a/._b.rs", "._b", ".DS_Store", "a/.DS_Store"])


class Fixes(FixBranch):
    """A `:bug:` commit of product code has a test in its branch, or says why not."""

    def test_a_fix_with_no_test_is_refused_by_name(self):
        self.commit(":bug: Give two", {LIBRARY: FIXED})
        said = self.refused("fix")
        self.assertIn(":bug: Give two", said)
        self.assertIn("No test: WHY", said)

    def test_a_test_beside_the_fix_or_in_a_later_commit_is_enough(self):
        self.commit(":bug: Give two", {LIBRARY: FIXED})
        self.commit(":white_check_mark: Hold it", {LIBRARY: WITH_TEST})
        self.assertNotIn("without a test", self.lands("fix"))
        self.git("checkout", "-q", "-b", "one", "origin/development")
        self.commit(":bug: Give two", {LIBRARY: WITH_TEST})
        self.lands("one")

    def test_a_guests_test_counts_and_a_comment_or_a_helper_does_not(self):
        guest, its_test = "guest/kext/src/Fence.cpp", "guest/kext/tests/fence_test.cpp"
        self.commit(":bug: Count the fence", {guest: "int f;\n", its_test: "// says nothing\n",
                                              "crates/reims-vgpu/src/testkit/ram.rs": "pub fn ram() {}\n"})
        self.refused("fix")
        self.commit(":white_check_mark: Hold it", {its_test: "int main() { return 0; }\n"})
        self.lands("fix")

    def test_a_reason_in_the_message_lands_and_is_told(self):
        self.commit(":bug: Give two\n\nNo test: only a broken card shows it,\nand no host here has one.\n\nMore.",
                    {LIBRARY: FIXED})
        said = self.lands("fix")
        self.assertEqual(said.count("No test: only a broken card shows it, and no host here has one.\n"), 2)

    def test_a_fix_of_tests_tools_or_docs_needs_none(self):
        self.commit("a test", {LIBRARY: WITH_TEST})
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.commit(":bug: Mend a test", {LIBRARY: WITH_TEST.replace("f_is_two", "f_gives_two")})
        self.commit(":bug: Mend a tool", {"scripts/internal/x.sh": "true\n", "crates/reims-vgpu-video/tools/y.sh": "true\n",
                                          "docs/z.md": "Text.\n", "crates/reims-vgpu/README.md": "Text.\n"})
        self.lands("fix")

    def test_another_branchs_test_does_not_count(self):
        self.commit(":bug: Give two", {LIBRARY: FIXED})
        self.git("checkout", "-q", "-b", "tested", "fix")
        self.commit(":bug: Write three", {CTL: "// three\nfn main() {}\n", "crates/reims-ctl/tests/three.rs": "fn t() {}\n"})
        said = self.refused("fix", "tested")
        self.assertIn("Give two", said)
        self.assertNotIn("Write three", said)

    def test_what_origin_has_already_is_not_asked_of_the_branch(self):
        self.commit(":bug: Give two", {LIBRARY: FIXED})
        self.git("checkout", "-q", "-b", "again", "origin/development")
        self.commit("another", {CTL: "// other\n"})
        self.git("cherry-pick", "fix")
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.git("checkout", "-q", "fix")
        self.commit("more", {CTL + ".txt": "x\n"})
        self.lands("fix")

    def test_qemus_own_test_counts_for_its_fix(self):
        qemu = self.main / "vendor/qemu"
        qemu.mkdir(parents=True)
        self.git("init", "-q", cwd=qemu)
        at = []
        for name in ("hw/display/reims.c", "hw/usb/host.c", "tests/unit/test-reims.c"):
            (qemu / name).parent.mkdir(parents=True, exist_ok=True)
            (qemu / name).write_text("int x;\n")
            self.git("add", name, cwd=qemu)
            self.git("commit", "-q", "-m", name, cwd=qemu)
            at.append(self.git("rev-parse", "HEAD", cwd=qemu))
        (self.main / ".git/info/exclude").write_text("vendor\n")

        def move(commit, message):
            self.git("update-index", "--add", "--cacheinfo", f"160000,{commit},vendor/qemu")
            self.git("commit", "-q", "-m", message)

        move(at[0], "QEMU")
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        move(at[1], ":bug: Take the host's word in QEMU")
        self.assertIn("Take the host's word", self.refused("--no-boot", "a test", "fix"))
        move(at[2], ":white_check_mark: Hold it in QEMU")
        self.assertEqual(self.land("--no-boot", "a test", "fix"), 0)

    def test_the_products_code_that_a_test_build_has_too_is_no_test(self):
        found = land.rust_tests('#[cfg(any(windows, test))]\nfn a() {}\n#[cfg(all(test, windows))]\nfn b() {\n    c();\n}\n'
                                '#[cfg(not(test))]\nfn d() {}\n#[tokio::test]\nasync fn e(\n    x: u32,\n) {\n    f();\n}\n'
                                'fn g() {}\n#[cfg(test)]\nmod tests;\n')
        helper, test = [n for n in found if not found[n]], [n for n in found if found[n]]
        self.assertEqual((helper, test), ([3, 4, 5, 6], [9, 10, 11, 12, 13, 14, 16, 17]))


class Fork(FixBranch):
    """A commit of QEMU's goes to its fork as the landing's last step before its own push."""

    def setUp(self):
        super().setUp()
        self.fork, self.qemu = self.main.parent / "fork.git", self.main / "vendor/qemu"
        self.git("init", "-q", "--bare", str(self.fork))
        self.git("clone", "-q", str(self.fork), str(self.qemu))
        (self.main / ".git/info/exclude").write_text("vendor\n")
        self.first = self.qemu_commit("first")
        self.git("push", "-q", "origin", "HEAD:refs/heads/ours", cwd=self.qemu)
        self.commit("The fork", {".gitmodules": f'[submodule "vendor/qemu"]\n\tpath = vendor/qemu\n\turl = {self.fork}\n'
                                                "\tbranch = ours\n"})
        self.move(self.first)
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")

    def qemu_commit(self, name):
        self.git("commit", "-q", "--allow-empty", "-m", name, cwd=self.qemu)
        return self.git("rev-parse", "HEAD", cwd=self.qemu)

    def move(self, commit):
        self.git("update-index", "--add", "--cacheinfo", f"160000,{commit},vendor/qemu")
        self.git("commit", "-q", "-m", "QEMU")

    def at(self):
        return self.git("rev-parse", "ours", cwd=self.fork)

    def lands_it(self, *words, **how):
        return self.land("--push", "--no-boot", "a test", *words, "fix", **how)

    def test_the_commit_goes_there_only_once_every_leg_is_green(self):
        new, seen = self.qemu_commit("new"), []
        self.move(new)
        self.during = lambda: seen.append(self.at())
        self.assertEqual(self.lands_it(), 0)
        self.assertEqual((seen, self.at()), ([self.first], new))
        self.assertLess(self.said.index("is on its fork's ours"), self.said.index("landed"))

    def test_a_red_leg_or_a_call_without_a_push_leaves_the_fork_as_it_was(self):
        self.move(self.qemu_commit("new"))
        self.commit("and the library", {LIBRARY: "// more\n"})
        self.assertEqual(self.lands_it(legs=lambda landing, name: (name, False)), 1)
        self.assertEqual(self.land("--no-boot", "a test", "fix"), 0)
        self.assertEqual(self.at(), self.first)

    def test_one_that_another_landing_overtook_is_refused(self):
        self.move(self.qemu_commit("new"))
        self.git("checkout", "-q", "-b", "theirs", self.first, cwd=self.qemu)
        theirs = self.qemu_commit("theirs")
        self.git("push", "-q", "origin", "HEAD:refs/heads/ours", cwd=self.qemu)
        with self.assertRaises(SystemExit) as end, contextlib.redirect_stderr(io.StringIO()) as said:
            self.lands_it()
        self.assertEqual((end.exception.code, self.runs, self.at()), (1, [], theirs))
        self.assertIn("is not on top of its fork's ours", said.getvalue())

    def test_a_commit_on_the_way_names_only_what_goes_there(self):
        self.git("checkout", "-q", "-b", "left", cwd=self.qemu)
        left = self.qemu_commit("left out")
        self.git("checkout", "-q", "-b", "kept", self.first, cwd=self.qemu)
        step, last = self.qemu_commit("a step"), self.qemu_commit("the last")
        self.move(step)
        self.move(last)
        self.assertEqual(self.lands_it(), 0)
        for end in (self.qemu_commit("the next"), last):
            self.move(left)
            named = self.git("rev-parse", "--short=12", "HEAD")
            self.move(end)
            with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as said:
                self.lands_it()
            self.assertEqual((stopped.exception.code, self.runs, self.at()), (1, [], last))
            self.assertIn(f"{named} names vendor/qemu's {left[:12]}, which the tip's {end[:12]} does not hold", said.getvalue())
            self.git("reset", "-q", "--hard", "HEAD~2")


class Guards(FixBranch):
    """A `:bug:` commit of product code says what keeps its kind from coming back."""

    RULE = {"AGENTS.md": "It has a line `Guard: <what>`.\n"}

    def setUp(self):
        super().setUp()
        self.commit("The rule", self.RULE)
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")

    def test_a_fix_that_names_no_guard_is_refused_by_name(self):
        self.commit(":bug: Give two", {LIBRARY: WITH_TEST})
        said = self.refused("fix")
        self.assertIn(":bug: Give two", said)
        self.assertIn("Guard: none, WHY", said)
        self.git("commit", "-q", "--amend", "-m", ":bug: Give two\n\nGuard: none.")
        self.refused("fix")

    def test_a_guard_or_why_there_is_none_lands_and_is_told(self):
        self.commit(":bug: Give two\n\nNo test: no host has it.\nGuard: the type Two, which\nholds nothing else.\n"
                    "Co-Authored-By: A <a@example.invalid>", {LIBRARY: FIXED})
        self.commit(":bug: Give three\n\nGuard: none, a typo.", {CTL: "fn three() {}\n"
                                                                "#[test]\nfn t() {}\n"})
        said = self.lands("fix")
        self.assertIn("Give two\n    Guard: the type Two, which holds nothing else.\n", said)
        self.assertIn("Give three\n    Guard: none, a typo.\n", said)
        self.assertNotIn("No test: no host has it. Guard", said)

    def test_a_later_commit_of_the_branch_may_say_it_and_an_earlier_may_not(self):
        self.commit("a lint\n\nGuard: the lint.", {CTL: "// lint\n"})
        self.commit(":bug: Give two", {LIBRARY: WITH_TEST})
        self.refused("fix")
        self.commit("another\n\nGuard: its test.", {CTL: "// more\n"})
        self.assertIn("Guard: its test.", self.lands("fix"))

    def test_a_fix_from_before_the_rule_needs_none_though_rebased_since(self):
        self.commit(":bug: Give two", {LIBRARY: WITH_TEST})
        self.git("commit", "-q", "--amend", "--no-edit", "--date=2020-01-01T00:00:00Z")
        self.assertNotIn("Give two\n    ", self.lands("fix"))

    def test_another_authors_fix_and_an_excused_one_are_told_and_land(self):
        self.commit(":bug: Give two", {LIBRARY: WITH_TEST})
        self.assertEqual(self.land("--no-guard", "it is night", "fix"), 0)
        self.assertIn("Give two\n    no guard: it is night\n", self.said)
        self.git("commit", "-q", "--amend", "--no-edit", "--author=A <a@example.invalid>")
        self.assertIn("Give two\n    no guard: of another author\n", self.lands("fix"))

    def test_a_fix_of_a_tool_needs_none(self):
        self.commit(":bug: Mend a tool", {"scripts/internal/x.sh": "true\n"})
        self.lands("fix")


class Repeated(Origin):
    """Which tests a landing runs many times on one card."""

    TESTS = "#[cfg(test)]\nmod tests {\n    #[test]\n    fn kept() {\n        a();\n    }\n\n" \
            "    #[test]\n    #[ignore]\n    fn other() {\n        b();\n    }\n}\n"

    def setUp(self):
        super().setUp()
        self.commit("tests", {WINDOW: self.TESTS, LIBRARY: "impl Drop for A {\n    fn drop(&mut self) {\n        a();\n    }\n}\n"})

    def repeated(self):
        return land.Plan(self.main, "HEAD~1", "HEAD").repeat

    def test_those_it_adds_or_changes(self):
        self.commit("change one, add one", {WINDOW: self.TESTS.replace("b();", "c();").replace(
            "    #[test]\n    fn kept", "    #[test]\n    fn added() {\n        d();\n    }\n\n    #[test]\n    fn kept")})
        self.assertIsNone(self.repeated())  # no card runs this crate's tests for its own change
        self.assertEqual(land.repeat(self.main, "HEAD~1", "HEAD"), "test(/(^|::)added$/) | test(/(^|::)other$/)")

    def test_the_c_apis_where_a_drop_unsafe_code_or_a_thread_changes(self):
        self.commit("in a drop", {LIBRARY: "impl Drop for A {\n    fn drop(&mut self) {\n        b();\n    }\n}\n"})
        self.assertEqual(self.repeated(), "package(reims-vgpu-c)")
        for line, life in (("unsafe { f() }", True), ("std::thread::spawn(f)", True), ("// unsafe { f() }", False), ("f()", False)):
            self.commit(line, {LIBRARY: f"fn g() {{\n    {line}\n}}\n"})
            self.assertEqual(self.repeated(), "package(reims-vgpu-c)" if life else None, line)


class Ctl(Origin):
    """What a change to reims-ctl asks for."""

    def plan(self, *paths):
        base = self.git("rev-parse", "HEAD")
        self.commit("a change", {path: f"// {len(self.git('log', '--oneline').splitlines())}\n" for path in paths})
        return land.Plan(self.main, base, "HEAD")

    def test_the_tests_of_the_modules_that_changed(self):
        plan = self.plan("crates/reims-ctl/src/usb/linux.rs", "crates/reims-ctl/src/tui/forms/disk.rs",
                         "crates/reims-ctl/src/copy.rs", CTL, "crates/reims-ctl-gui/src/bin/shots.rs",
                         "crates/reims-restore/apfs/src/tree.rs")
        self.assertEqual(plan.legs, ["ctl-lints", "ctl-tests"])
        ctl, restore = plan.ctl.splitlines()
        self.assertTrue(ctl.endswith("reims-ctl/Cargo.toml --workspace --no-tests=pass -E 'test(/^copy::/) | test(/^tests::/)"
                                     " | test(/^tui::forms::/) | test(/^usb::/)'"), ctl)
        self.assertTrue(restore.endswith("reims-restore/Cargo.toml --workspace --no-tests=pass -E 'test(/^tree::/)'"), restore)

    def test_those_of_the_modules_that_read_a_changed_file(self):
        self.commit("a reader", {"crates/reims-ctl/src/install.rs": 'const A: &str = include_str!("../../../scripts/a.sh");\n',
                                  "crates/reims-ctl/src/paths.rs": 'const B: &str = "guest/Makefile";\n',
                                  "crates/reims-ctl/src/view.rs": 'const C: &str = include_str!("../../../Makefile");\n'})
        plan = self.plan("scripts/a.sh", "scripts/b.sh")
        self.assertEqual(plan.legs, ["ctl-tests"])
        self.assertIn("-E 'test(/^install::/)'", plan.ctl)
        self.assertIn("-E 'test(/^view::/)'", self.plan("Makefile").ctl)

    def test_the_tests_that_read_every_source_run_for_a_change_to_any(self):
        self.commit("one that reads them", {"crates/reims-ctl/src/testenv.rs": 'fn a(e: &str) -> bool { (e == "rs") }\n',
                                            "crates/reims-restore/apfs/src/tree.rs": "// none\n"})
        plan = self.plan("crates/reims-ctl/src/suspend/tests.rs")
        self.assertEqual(plan.legs, ["ctl-lints", "ctl-sources", "ctl-tests"])
        self.assertIn("-E 'test(/^testenv::/)'", plan.sources)
        self.assertNotIn("testenv", plan.ctl)
        self.assertEqual(len(plan.sources.splitlines()), 1)
        self.assertIn("ctl-sources", self.plan("crates/reims-restore/apfs/src/tree.rs").legs)
        self.assertNotIn("ctl-sources", self.plan("scripts/b.sh", LIBRARY).legs)

    def test_a_landing_never_leaves_those_out(self):
        self.commit("one that reads them", {CTL: 'fn a(e: &str) -> bool { (e == "rs") }\n'})
        for words in (("--skip", "ctl-sources=run by its author"), ("--green", "ctl-sources=n-123456")):
            said = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(said):
                self.land(*words, "change")
            self.assertIn(f"{words[0]} ctl-sources: ", said.getvalue())
            self.assertEqual(self.runs, [])

    def test_a_macs_own_code_runs_the_macs_suite_and_no_hand_leaves_it_out(self):
        """The reader of a Mac's battery landed with the suite left out, and ended the C harness there (01-02)."""
        macs = "crates/reims-vgpu/src/battery/macos.rs"
        self.commit("code of two systems", {macs: "// a\n", LIBRARY: '#[cfg(target_os = "macos")]\nmod macos;\n',
                                            WINDOW: "// none of a Mac's\n"})
        self.assertEqual(land.Plan(self.main, "HEAD~1", "HEAD").of_a_mac, [macs, LIBRARY])
        self.assertIn("tests-mac", self.plan("crates/reims-vgpu-window/src/native/macos.rs").legs)
        self.assertNotIn("tests-mac", self.plan(WINDOW).legs)
        said = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(said):
            self.land("--skip", "tests-mac=its author ran the reader there", "change")
        self.assertIn("not left out by hand where a Mac's own code changed", said.getvalue())
        self.assertEqual(self.runs, [])

    def test_none_where_no_module_changed(self):
        self.assertEqual(self.plan("crates/reims-ctl/Cargo.lock", "scripts/b.sh").legs, ["ctl-lints"])

    def test_a_leg_run_alone_runs_all_of_them(self):
        asked = []
        with mock.patch.object(land, "runtime", lambda *_: []):
            self.land("--leg", "ctl-tests", "change", legs=lambda landing, name: (asked.append(landing.ctl), (name, True))[1])
        self.assertEqual((asked[0].count("cargo nextest run"), asked[0].count(" -E ")), (3, 0))


class GreenElsewhere(FixBranch):
    """The leg that a job of a lane's own ran, which potluck stands in for here."""

    def setUp(self):
        super().setUp()
        self.commit("a change", {CTL: "// changed\n"})
        self.state, self.record, self.log, self.carried, run = "succeeded", None, "", False, subprocess.run

        def potluck(command, *words, **more):
            if command[0] != "potluck":
                return run(command, *words, **more)
            repo = {"commit": "0" * 40, "carried": [{"commit": self.record}]} if self.carried else {"commit": self.record}
            ended = [{"id": "n-123456", "spec": {"repo": repo}}] if self.record else []
            said = {"status": json.dumps({"recent": ended}), "logs": self.log, "why": f"job n-123456 {self.state}\n"}
            return subprocess.CompletedProcess(command, 0, said[command[1]], "")

        patch = mock.patch.object(land.subprocess, "run", potluck)
        patch.start()
        self.addCleanup(patch.stop)

    def test_one_that_ran_the_files_that_land_is_taken(self):
        self.record = self.git("rev-parse", "fix")
        self.move_library()
        self.assertEqual(self.land("--green", "ctl-tests=n-123456", "fix"), 0)
        self.assertEqual(self.runs, [["ctl-lints"]])
        self.carried = True  # by a job of another repository, a lane's own scripts
        self.assertEqual(self.land("--green", "ctl-tests=n-123456", "fix"), 0)
        self.record, self.log = None, f"COMMIT {self.git('rev-parse', 'fix')} a change\n"
        self.assertEqual(self.land("--green", "ctl-tests=n-123456", "fix"), 0)
        self.log = f"test-archive: run {self.git('rev-parse', 'fix')[:12]} on a node, workspace w1\n"  # a card's suite
        self.assertEqual(self.land("--green", "ctl-tests=n-123456", "fix"), 0)

    def move_library(self):
        self.git("checkout", "-q", "-b", "other", "origin/development")
        self.commit("another landing", {LIBRARY: "// other\n"})
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")

    def test_one_of_another_commit_a_red_one_and_one_that_tells_nothing_are_refused(self):
        self.record = self.git("rev-parse", "origin/development")
        self.assertIn(f"{CTL} is not what lands", self.refused("--green", "ctl-tests=n-123456", "fix"))
        self.record = None
        # Nor does a build of the cards' tests, which ran none, nor one of a commit that is not here.
        for self.log in "", f"test-archive: build {self.git('rev-parse', 'fix')[:12]} on a node\n", "test-archive: run 0123456789ab on a node\n":
            self.assertIn("which commit it ran", self.refused("--green", "ctl-tests=n-123456", "fix"))
        self.record, self.state = self.git("rev-parse", "fix"), "failed"
        self.assertIn("not that it succeeded", self.refused("--green", "ctl-tests=n-123456", "fix"))

    def test_one_of_a_runtime_that_was_not_public_yet_is_taken_where_the_public_ones_tree_is_the_same(self):
        """A pin's tests run before metal2vulkan's commit is public, and the public one is another commit of the same
        tree (2027-01-02)."""
        beside = self.main.parent / "metal2vulkan"
        beside.mkdir()
        self.git("init", "-q", cwd=beside)
        revs = []
        for text in "before", "new", "new", "else":
            (beside / "lib.rs").write_text(text)
            self.git("add", "lib.rs", cwd=beside)
            self.git("commit", "-q", "--allow-empty", "-m", f"{len(revs)}", cwd=beside)
            revs.append(self.git("rev-parse", "HEAD", cwd=beside))
        before, private, public, another = revs
        files = lambda rev, more="": {"Cargo.toml": f'metal2vulkan = {{ git = "file://{beside}", rev = "{rev}" }}\n{more}',
                                      "Cargo.lock": f"source = {rev}#{rev}\n"}
        self.git("checkout", "-q", "-b", "pinned", "origin/development")
        self.commit("a pin", files(before))
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.git("checkout", "-q", "-b", "trial")
        self.commit("the next one", files(private))
        self.record = self.git("rev-parse", "HEAD")
        words = "--no-boot", "a test", "--green", "tests-gpus=n-123456"
        for branch, (rev, more) in {"swapped": (public, ""), "other": (another, ""), "wider": (public, "# more\n")}.items():
            self.git("checkout", "-q", "-b", branch, "pinned")
            self.commit("the next one", files(rev, more))
            if branch == "swapped":
                self.assertEqual(self.land(*words, branch), 0)
                self.assertNotIn("tests-gpus", self.runs[0])
                self.assertIn(f"but for the commit of metal2vulkan, {private[:12]}, whose tree is the same", self.said)
            else:
                self.assertIn("Cargo.toml", self.refused(*words, branch))

    def test_one_of_a_runtime_that_differs_in_what_our_build_does_not_take_is_taken(self):
        """A package of its own landed in metal2vulkan between the commit that was tested and the public one, which our
        build takes nothing of (2027-01-02)."""
        beside = self.main.parent / "metal2vulkan"
        beside.mkdir()
        self.git("init", "-q", cwd=beside)
        workspace = """[workspace]
members = [
    "crates/rt",
    "crates/air", # the front end
]
resolver = "2"
[workspace.package]
edition = "2021" # every crate's
[workspace.dependencies]
ash = { version = "0.38", features = [
    "std",
] }
[profile.dev]
debug = 1
"""
        crate = '[package]\nname = "{}"\nedition.workspace = true\n'
        first = {"Cargo.toml": workspace, "README.md": "a", "tables/t.bin": "a", "crates/rt/Cargo.toml": crate.format("rt"),
                 "crates/rt/src/lib.rs": 'const T: &[u8] = include_bytes!("../../../tables/t.bin"); // ../../../README.md\n',
                 "crates/rt/src/tests.rs": 'include_str!("../../tools/list.txt")\n', "crates/rt/examples/a.rs": '"../../README.md"',
                 "crates/air/Cargo.toml": crate.format("air"), "crates/air/src/lib.rs": "// one\n",
                 "crates/tools/Cargo.toml": crate.format("tools"), "crates/tools/list.txt": "a"}

        def runtime(**files):
            self.git("checkout", "-q", "--orphan", f"b{len(files)}-{os.urandom(4).hex()}", cwd=beside)
            for path, text in {**first, **{path.replace("__", "/"): text for path, text in files.items()}}.items():
                (beside / path).parent.mkdir(parents=True, exist_ok=True)
                (beside / path).write_text(text)
            self.git("add", "-A", cwd=beside)
            self.git("commit", "-q", "-m", "one", cwd=beside)
            return self.git("rev-parse", "HEAD", cwd=beside)

        tested = runtime()
        files = lambda rev: {"Cargo.toml": f'metal2vulkan = {{ git = "file://{beside}", rev = "{rev}" }}\n',
                             "Cargo.lock": '[[package]]\nname = "rt"\n\n[[package]]\nname = "air"\n'}
        self.git("checkout", "-q", "-b", "pinned", "origin/development")
        self.commit("a pin", files("0" * 40))
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.git("checkout", "-q", "-b", "trial")
        self.commit("the next one", files(tested))
        self.record = self.git("rev-parse", "HEAD")
        words = "--no-boot", "a test", "--green", "tests-gpus=n-123456"
        new = {"crates__capi__Cargo.toml": crate.format("capi"), "crates__capi__capi.h": "// C\n", "README.md": "b",
               "crates__tools__list.txt": "b", "docs__C.md": "how",
               "Cargo.toml": workspace.replace('"crates/rt"', '"crates/capi",\n    "crates/rt"').replace("debug = 1", "debug = 2")
               .replace("[profile", 'cbindgen = "0.29"\n[profile')}
        for at, (more, differs) in enumerate([
                ({}, None), ({"crates__air__src__lib.rs": "// two\n"}, "crates/air"),
                ({"tables__t.bin": "b"}, "tables/t.bin, which crates/rt/src/lib.rs names"),
                ({"Cargo.toml": workspace.replace("2021", "2024")}, "Cargo.toml's workspace.package: edition"),
                ({"Cargo.toml": workspace.replace('"std",', '"std", "loaded",')}, "Cargo.toml's workspace.dependencies: ash"),
                ({"Cargo.toml": workspace.replace("[profile", '[workspace.lints.rust]\nunused = "deny"\n[profile')},
                 "Cargo.toml's workspace.lints.rust: unused")]):
            self.git("checkout", "-q", "-b", f"pin{at}", "pinned")
            self.commit("the next one", files(runtime(**{**new, **more})))
            if differs:
                self.assertIn(f"metal2vulkan's {differs} differs", self.refused(*words, f"pin{at}"))
                continue
            self.assertEqual(self.land(*words, f"pin{at}"), 0)
            self.assertNotIn("tests-gpus", self.runs[0])
            for said in ("takes the same: crates/air, crates/rt, by git's ids, 1 files that they read outside, and 3 entries",
                         "Only these differ there: Cargo.toml, README.md, crates/capi, crates/tools, docs/C.md"):
                self.assertIn(said, self.said)

    def test_a_skip_names_no_job(self):
        self.assertIn("--green LEG=JOB", self.refused("--skip", "ctl-tests=green in 123456", "fix"))


class GreenAlready(Origin):
    """The legs that a call takes from one before it."""

    def legs_of(self, *words, red=()):
        """The legs that ran, as the landing's machines answer: each green but those of RED."""
        ran = []

        def anew(landing, name):
            ran.append(name)
            (landing.out / f"{landing.head()[:12]}-lints-1.log").touch()
            return name, name not in red, "the log"

        with mock.patch.object(land.Landing, "run_anew", anew), mock.patch.object(land, "runtime", lambda *_: []):
            self.code = self.land(*words, legs=land.Landing.run_leg)
        return sorted(ran)

    def test_a_leg_run_alone_is_taken_by_the_landing(self):
        self.assertEqual(self.legs_of("--leg", "tests-gpus", "change"), ["tests-gpus"])
        self.assertEqual(self.git("ls-remote", self.origin, "development").split()[0],
                         self.git("rev-parse", "origin/development"))
        self.assertEqual(self.legs_of("--push", "change"), sorted([*CHEAP, "tests-mac"]))
        self.assertEqual(self.code, 0)
        self.assertRegex(self.said, r"tests-gpus: green already on these files: [0-9a-f]{12}, .*the log")

    def test_other_files_other_cards_a_red_and_again_take_none(self):
        self.legs_of("--leg", "tests-gpus", "change", red=["tests-gpus"])
        self.assertEqual(self.code, 1)
        self.assertEqual(self.legs_of("--leg", "tests-gpus", "--card", "amd=1/n0", "change"), ["tests-gpus"])
        self.assertEqual(self.legs_of("--leg", "tests-gpus", "change"), ["tests-gpus"])
        self.assertEqual(self.legs_of("--leg", "tests-gpus", "change"), [])
        self.assertEqual(self.legs_of("--leg", "tests-gpus", "--again", "tests-gpus", "change"), ["tests-gpus"])
        self.git("config", "--add", "land.amd", "node=n0 gpu=1")
        self.assertEqual(self.legs_of("--leg", "tests-gpus", "change"), ["tests-gpus"])
        self.commit("more", {LIBRARY: "// more\n"})
        self.assertEqual(self.legs_of("--leg", "tests-gpus", "change"), ["tests-gpus"])

    def test_it_pushes_nothing_and_names_a_leg(self):
        for words in (("--push", "--leg", "lints", "change"), ("--leg", "lint", "change"), ("--leg", "lints", "change", "other")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.land(*words)


class Windows(Origin):
    """The Windows host's tests of three landings, one after the other."""

    def begin(self, name, script="exit 0"):
        """The answer for the landing of `change` as it is, whose windows-tests.sh is SCRIPT, on a thread."""
        out = self.main / "target/land" / name
        self.commit(name, {LIBRARY: f"// {name}\n", "scripts/internal/windows-tests.sh": f"{script}\n"})
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.git("worktree", "add", "-q", "--detach", str(out / "tree"))
        land.owe(out, self.git("rev-parse", "HEAD"))
        said = []
        thread = threading.Thread(target=lambda: said.append(land.windows(self.main, out, self.origin)), daemon=True)
        thread.start()
        return thread, said, out

    def test_a_run_that_began_goes_to_its_end_and_the_last_landing_is_next(self):
        with mock.patch.object(land, "TURN", 0.05):
            first, one, out = self.begin("first", "touch began; while [ ! -e end ]; do sleep 0.05; done; exit 3")
            while not (out / "tree/began").exists():
                time.sleep(0.05)
            second, two, _ = self.begin("second")
            time.sleep(0.3)
            self.assertTrue(first.is_alive() and second.is_alive())
            third, three, _ = self.begin("third", "exit 4")
            second.join(20)
            self.assertEqual((two, one, three), ([None], [], []))
            (out / "tree/end").touch()
            first.join(20)
            third.join(20)
            self.assertEqual((one, three), ([3], [4]))

    def test_a_landing_that_asks_for_no_such_run_replaces_none(self):
        with mock.patch.object(land, "TURN", 0.05):
            first, one, out = self.begin("first", "while [ ! -e end ]; do sleep 0.05; done")
            while not (out / "windows-tests.log").exists():
                time.sleep(0.05)
            second, two, _ = self.begin("second", "exit 5")
            self.move_origin()
            time.sleep(0.3)
            (out / "tree/end").touch()
            first.join(20)
            second.join(20)
            self.assertEqual((one, two), ([0], [5]))

    def test_a_landing_that_left_its_run_out_replaces_none(self):
        with mock.patch.object(land, "TURN", 0.05):
            first, one, out = self.begin("first", "while [ ! -e end ]; do sleep 0.05; done")
            while not (out / "windows-tests.log").exists():
                time.sleep(0.05)
            second, two, _ = self.begin("second", "exit 5")
            self.commit("third", {LIBRARY: "// third\n"})
            self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
            time.sleep(0.3)
            (out / "tree/end").touch()
            first.join(20)
            second.join(20)
            self.assertEqual((one, two), ([0], [5]))


class RedRun(Origin):
    """A red run of GitHub's CI on master, and the pushes after it."""

    def at(self, commit):
        self.red_run = {"headSha": commit, "url": "the run"}

    def push(self, *words):
        """The answer for a push of one more change, and origin's tip after it."""
        self.count = getattr(self, "count", 0) + 1
        self.commit("the next", {LIBRARY: f"// next {self.count}\n"})
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                code = self.land("--push", *words, "change")
            except SystemExit as e:
                code = e.code
        return code, self.git("ls-remote", self.origin, "development").split()[0]

    def test_it_stops_a_push_until_its_mend_landed(self):
        red = self.git("rev-parse", "origin/development")
        self.at(red)
        self.assertEqual(self.push(), (2, red))
        code, mend = self.push("--fixes-ci")
        self.assertEqual(code, 0)
        self.assertEqual(self.push()[0], 0)  # though the newest ended run is the old one still
        self.assertIn(f"mended by {mend[:12]}", self.said)

    def test_one_that_has_the_mend_stops_a_push_again(self):
        self.at(self.git("rev-parse", "origin/development"))
        _, mend = self.push("--fixes-ci")
        self.at(mend)
        self.assertEqual(self.push(), (2, mend))
        code, later = self.push("--fixes-ci")
        self.assertEqual(code, 0)
        self.at(later)
        self.assertEqual(self.push(), (2, later))


class Empty(Origin):
    """A branch that adds nothing to what is on origin, beside one that does."""

    def refused(self, *words):
        said = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(said):
            self.land(*words)
        self.assertEqual(self.runs, [])
        self.assertEqual(self.git("ls-remote", self.origin, "development").split()[0],
                         self.git("rev-parse", "origin/development"))
        return said.getvalue()

    def test_one_that_was_reset_stops_the_landing_with_its_name(self):
        self.git("branch", "mend", "origin/development")
        self.assertIn("mend, at ", self.refused("--push", "--fixes-ci", "mend", "change"))
        self.assertEqual(list(self.main.glob(f"target/land/*/{land.MENDS}")), [])

    def test_so_does_one_whose_commit_landed_already(self):
        self.assertEqual(self.land("--push", "change"), 0)
        self.git("fetch", "-q", "origin")
        self.assertIn("change, at ", self.refused("change"))


class Behind(Origin):
    """What a landing's Windows run, which ends after the push, leaves for the next one."""

    def red(self, main, out, url):
        (out / "windows-tests.log").write_text("     FAIL [   1.000s] (1/2) reims-vgpu tests::odd_width\n")
        return 100

    def next(self, *words, **how):
        """The answer for the next landing's push."""
        self.count = getattr(self, "count", 0) + 1
        self.commit("the next", {LIBRARY: f"// next {self.count}\n"})
        with contextlib.redirect_stderr(io.StringIO()) as self.refused:
            try:
                return self.land("--push", *words, "change", **how)
            except SystemExit as e:
                return e.code

    def tip(self):
        return self.git("ls-remote", self.origin, "development")[:12]

    def test_a_red_run_stops_the_next_push_until_it_is_explained(self):
        self.assertEqual(self.land("--push", "change", windows=self.red), 4)
        self.assertIn("tests::odd_width", self.said)
        red = self.tip()
        self.assertEqual(self.next(), 2)
        self.assertEqual((self.runs, self.tip()), ([], red))
        self.assertIn(f"--behind {red}=WHY", self.refused.getvalue())
        self.assertEqual(self.next("--behind", f"{red}="), 2)
        self.assertEqual(self.next("--behind", f"{red}=its mend is this one", windows=self.red), 4)
        self.assertIn("its mend is this one", self.said)

    def test_a_green_run_closes_what_was_explained_and_nothing_else(self):
        self.land("--push", "change", windows=self.red)
        first = self.tip()
        self.assertEqual(self.next("--behind", f"{first}=a lane has it"), 0)
        self.assertEqual(self.next(), 0)
        self.assertNotIn("a lane has it", self.said)
        # One that went red while a later landing's run was on its way is not closed by that one's green.
        def meanwhile(main, out, url):
            other = self.main / "target/land/meanwhile"
            other.mkdir()
            land.owe(other, self.git("rev-parse", "HEAD"))
            self.red(main, other, url)
            return 0
        self.assertEqual(self.next(windows=meanwhile), 0)
        self.assertEqual(self.next(), 2)

    def test_a_run_that_never_ended_is_red_and_one_that_runs_is_not(self):
        def killed(*_):
            self.assertEqual(land.behind(self.main), [])
            raise SystemExit(130)
        with self.assertRaises(SystemExit):
            self.land("--push", "change", windows=killed)
        self.assertEqual(self.next(), 2)
        self.assertIn("it never began", self.said)

    def test_a_landing_with_no_such_run_and_a_check_without_a_push_owe_nothing(self):
        self.assertEqual(self.land("change"), 0)
        self.assertEqual(self.land("--push", "--skip", "windows=no file of its", "change", windows=self.red), 0)
        self.assertEqual(self.next(), 0)

    def test_a_reason_for_a_tip_that_owes_nothing_is_refused(self):
        self.assertEqual(self.next("--behind", "0123456789ab=nothing there"), 2)


class AtRest(Origin):
    """The tests that run one at a time from a card's lowest clock, on an empty machine, behind the push."""

    NAMED = ("config", "--add", "land.atrest", "node=n0 gpu=1002:1900")

    def red(self, main, out, url):
        land.log_of(out, land.AT_REST).write_text("     FAIL [   0.138s] (1/2) reims-vgpu tests::the_clear\n")
        return 1

    def test_the_push_does_not_wait_and_the_next_one_is_told_of_a_red(self):
        self.git(*self.NAMED)
        origin = lambda: self.git("ls-remote", self.origin, "development")[:12]
        pushed = []

        def red(*how):
            pushed.append(origin() == self.git("rev-parse", "change")[:12])
            return self.red(*how)

        self.assertEqual(self.land("--push", "change", at_rest=red), 4)
        self.assertEqual(pushed, [True])
        self.assertNotIn("tests-at-rest", self.runs[0])
        self.assertIn("tests::the_clear", self.said)
        tip = origin()
        self.commit("the next", {LIBRARY: "// next\n"})
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as refused:
            self.land("--push", "change")
        self.assertIn(f"--behind {tip}=WHY", refused.getvalue())
        self.assertIn("the tests from the clock at rest behind", self.said)
        self.assertEqual(self.land("--push", "--behind", f"{tip}=a lane mends it", "change"), 0)
        self.assertEqual(land.behind(self.main), [])

    def test_none_is_owed_where_no_machine_is_named_or_it_is_left_out(self):
        self.assertEqual(self.land("--push", "change", at_rest=self.red), 0)
        self.assertIn("tests-at-rest: NOT RUN", self.said)
        self.git(*self.NAMED)
        self.commit("the next", {LIBRARY: "// next\n"})
        self.assertEqual(self.land("--push", "--skip", "tests-at-rest=no code of its", "change", at_rest=self.red), 0)

    def test_the_red_tests_of_the_card_end_the_log(self):
        self.git(*self.NAMED)
        out = self.main / "target/land/one"
        self.commit("one", {LIBRARY: "// one\n", "scripts/internal/test-archive.sh": """
echo "$@"; mkdir -p "$OUT"; echo '     FAIL [   0.138s] (1/2) reims-vgpu tests::the_clear' > "$OUT/1-a.log"; exit 1\n"""})
        self.git("push", "-q", "origin", "HEAD:development", "HEAD:master")
        self.git("worktree", "add", "-q", "--detach", str(out / "tree"))
        (out / "tree/scripts/internal/test-archive.sh").write_text("#!/bin/bash" + (
            out / "tree/scripts/internal/test-archive.sh").read_text())
        (out / "tree/scripts/internal/test-archive.sh").chmod(0o755)
        self.assertEqual(land.at_rest(self.main, out, self.origin), 1)
        self.assertRegex(land.log_of(out, land.AT_REST).read_text(), r"--alone 1002:1900/n0\n +FAIL .* tests::the_clear\n$")

    def test_a_change_of_a_crate_that_makes_a_device_asks_for_them(self):
        asked = lambda path: any(pattern.search(path) and land.AT_REST in legs for pattern, legs in land.RULES)
        for path in "crates/reims-vgpu/src/graphics/decode/draw.rs", "crates/reims-vgpu-vulkan/src/gpu.rs", "Cargo.toml":
            self.assertTrue(asked(path), path)
        for path in "crates/reims-vgpu-video/src/codec.rs", "crates/reims-vgpu-window/src/lib.rs", "docs/lessons.md":
            self.assertFalse(asked(path), path)


class Scripts(Origin):
    def test_the_docs_leg_runs_what_githubs_job_does(self):
        job = (HERE.parents[1] / ".github/workflows/ci.yml").read_text().partition("\n  linux-doc:\n")[2]
        job = re.split(r"^  \S", job, maxsplit=1, flags=re.M)[0]
        commands = [line.strip().removeprefix("run: ") for line in job.splitlines() if "cargo doc" in line]
        self.assertEqual(len(commands), 2)
        self.assertEqual([line for line in land.DOCS.splitlines() if "cargo doc" in line], commands)
        for name in ("RUSTDOCFLAGS", "DOC_FEATURES"):
            value = re.search(rf"^ +{name}: (.*)$", job, re.M)[1]
            self.assertEqual(re.search(rf"\b{name}=(.*)$", land.DOCS, re.M)[1].strip('"'), value)

    def test_the_docs_are_read_where_the_librarys_code_changed(self):
        for path, reads in ((LIBRARY, True), (WINDOW, True), ("Cargo.lock", True), (CTL, False),
                            ("crates/reims-vgpu-window/features.md", False), ("docs/qemu.md", False)):
            with self.subTest(path):
                base = self.git("rev-parse", "HEAD")
                self.commit(path, {path: f"// {path}\n"})
                self.assertEqual("docs" in land.Plan(self.main, base, "HEAD").legs, reads)

    def test_a_landings_own_scripts_ask_for_the_lints_whose_xtask_runs_their_tests(self):
        for name in ("land.py", "land_test.py", "dispatch.sh", "hold.py", "without-card.sh", "tidy_disk.py", "tidy_disk_test.py",
                     "keep_qemu.py", "keep_qemu_test.py",
                     "dev-env.sh", "dev_env_test.py", "mini-base.sh", "mini_base_test.py", "windows-tests.sh",
                     "windows_tests_test.py", "windows-gpu-job.sh", "test-archive.sh", "at-rest.sh", "test_archive_test.py"):
            with self.subTest(name):
                base = self.git("rev-parse", "HEAD")
                self.commit(name, {f"scripts/internal/{name}": f"# {name}\n"})
                self.assertEqual(land.Plan(self.main, base, "HEAD").legs, ["lints"])


class Place(Origin):
    """The machine a job is sent to, of three that git's configuration names."""

    def setUp(self):
        super().setUp()
        for n in range(3):
            self.git("config", "--add", "land.linux", f"node=n{n}")

    def place(self, reserved, queued):
        """Its name, and whether it has room, with RESERVED of each one's 100 GiB in use and QUEUED (its number,
        GiB, priority, whether it asks for the machine to itself, and its lane if it has one)."""
        words, room = self.asked(reserved, queued, lambda: land.place("linux", 8, self.main))
        return words[0].removeprefix("node="), room

    def asked(self, reserved, queued, ask, running=()):
        status = {"nodes": [{"alive": True, "exclusive_job": None, "gpus_busy": [], "ram_capacity_mib": 102400,
                             "ram_reserved_mib": ram * 1024, "facts": {"node": f"n{n}", "os": "linux", "gpus": []}}
                            for n, ram in enumerate(reserved)],
                  "running": [*running],
                  "queued": [{"spec": {"on": {"node": f"n{n}"} if n < 2 else {}, "workspace": f"n{n}-w7" if n == 2 else None,
                                       "labels": {"lane": lane[0]} if lane else {},
                                       "priority": priority, "request": {"ram_mib": ram * 1024, "exclusive": alone}}}
                             for n, ram, priority, alone, *lane in queued]}
        said = types.SimpleNamespace(stdout=json.dumps(status))
        run = subprocess.run
        with mock.patch.object(subprocess, "run", lambda c, **k: said if c[0] == "potluck" else run(c, **k)):
            return ask()

    def test_the_first_with_room_takes_it(self):
        self.assertEqual(self.place([99, 90, 0], [(1, 50, 5, False)]), ("n1", True))

    def test_the_landings_own_tests_at_rest_keep_no_check_from_a_machine(self):
        """They waited for two of the three machines, and the next landing's checks queued on the third alone."""
        waits = lambda *lane: [(n, 5, 5, True, *lane) for n in range(2)]
        asked = lambda *lane: self.asked([0, 0, 0], waits(*lane), lambda: land.machines_of("linux", self.main))
        self.assertEqual(asked("apps"), [["node=n2"]])
        self.assertEqual(asked("land-tests-at-rest"), [["node=n0"], ["node=n1"], ["node=n2"]])
        self.assertEqual(self.place([0, 0, 0], waits("land-tests-at-rest")), ("n0", True))

    def test_one_that_refused_is_left_out_where_there_is_another(self):
        place = lambda *full: self.asked([0, 0, 0], [], lambda: land.place("linux", 8, self.main, full=full))[0]
        self.assertEqual(place(["node=n0"]), ["node=n1"])
        self.assertEqual(place(*([f"node=n{n}"] for n in range(3))), ["node=n0"])

    def test_one_that_takes_only_jobs_with_a_card_is_never_asked_for_another(self):
        self.git("config", "--add", "land.nvidia", "node=n0 gpu=10de:1e87")
        place = lambda kind: self.asked([0, 0, 0], [], lambda: land.place(kind, 8, self.main))[0]
        self.git("config", "--add", "land.atmost", "N0 1")
        self.assertEqual(place("linux"), ["node=n0"])
        self.git("config", "--replace-all", "land.atmost", "N0 0")
        self.assertEqual(place("linux"), ["node=n1"])
        self.assertEqual(self.asked([0, 0, 0], [], lambda: land.machines_of("linux", self.main)), [["node=n1"], ["node=n2"]])
        self.assertEqual(place("nvidia"), ["node=n0", "gpu=10de:1e87"])
        line, _ = self.asked([0, 0, 0], [], lambda: land.archive_line(land.LEGS["video-nvidia"], self.main))
        self.assertEqual(line[1:4], ["--build-on", "n1,n2", "10de:1e87/n0"])
        # Where it is the only one, dispatch.sh's refusal is the leg's.
        self.git("config", "--add", "land.lints", "node=n0")
        self.assertEqual(place("lints"), ["node=n0"])

    def test_one_that_a_lane_holds_is_left_to_it(self):
        self.git("config", "--add", "land.nvidia", "node=n0 gpu=10de:1e87")
        self.git("config", "--add", "land.nvidia", "node=n2 gpu=10de:2c19")
        self.git("config", "--add", "land.hold", held("N0"))
        place = lambda kind: self.asked([0, 0, 0], [], lambda: land.place(kind, 8, self.main))[0]
        self.assertEqual((place("linux"), place("nvidia")), (["node=n1"], ["node=n2", "gpu=10de:2c19"]))
        self.assertEqual(self.asked([0, 0, 0], [], lambda: land.machines_of("linux", self.main)), [["node=n1"], ["node=n2"]])
        line, missing = self.asked([0, 0, 0], [], lambda: land.archive_line(land.LEGS["video-nvidia"], self.main))
        self.assertEqual((line[1:4], missing), (["--build-on", "n1,n2", "10de:2c19/n2"], []))
        # Where it is the only one, the leg waits for it.
        self.git("config", "--add", "land.lints", "node=n0")
        self.assertEqual(place("lints"), ["node=n0"])
        # A landing's own hold keeps none of its legs away.
        self.git("config", "--replace-all", "land.hold", held("n0", "land"))
        self.assertEqual(place("linux"), ["node=n0"])

    def test_where_all_are_full_the_shortest_queue_takes_it(self):
        # A lane's jobs, of a lower priority, start behind the landing's.
        queued = [(n, ram, priority, False) for n, ram, priority in ((0, 18, 5), (1, 13, 5), (2, 6, 5), (2, 6, 5), (2, 90, 3))]
        self.assertEqual(self.place([99, 99, 99], queued), ("n2", False))
        self.assertEqual(self.place([99, 99, 99], []), ("n0", False))

    def test_a_leg_queues_on_none_that_a_job_has_alone(self):
        named = self.asked([99, 99, 99], [(1, 6, 5, True), (2, 6, 4, True)], lambda: land.machines_of("linux", self.main))
        self.assertEqual(named, [["node=n0"], ["node=n2"]])

    def test_one_that_a_job_measures_time_on_is_left_to_it(self):
        job = {"id": "a-1", "node": "n0", "started_at": 0, "spec": {"on": {"node": "n0"}, "labels": {"lane": "x", "timed": "yes"}}}
        ask = lambda: (land.place("linux", 8, self.main), land.machines_of("linux", self.main))
        self.assertEqual(self.asked([0, 0, 0], [], ask, [job]), ((["node=n1"], True), [["node=n1"], ["node=n2"]]))
        said = ("dispatch: refused: n0 has job a-1 of lane x, which measures time and runs there since 02:42 (timed=yes). "
                "Send yours to another machine, or again once it ended\n")
        self.assertEqual(land.FULL.search(said)[3], "n0 has job a-1 of lane x, which measures time and runs there since 02:42")

    def test_one_that_a_job_waits_to_have_alone_is_left_to_it(self):
        self.assertEqual(self.place([99, 99, 0], [(0, 60, 5, False), (1, 70, 5, False), (2, 1, 5, True)]), ("n0", False))
        # But not to a lane's.
        self.assertEqual(self.place([99, 99, 0], [(0, 60, 5, False), (2, 1, 4, True)]), ("n2", True))


class WithTheSuite(unittest.TestCase):
    """The video crate's tests on hardware run in the jobs of tests-gpus, on the card of their vendor."""

    def test_the_video_legs_go_with_the_suite_that_builds_for_them(self):
        both = ["lints", "tests-gpus", "video-vaapi", "video-nvidia", "conformance"]
        self.assertEqual(land.with_the_suite(both), ["video-vaapi", "video-nvidia"])
        self.assertEqual(land.with_the_suite(["video-vaapi"]), [], "alone, it builds for itself")
        with mock.patch.object(land, "git",
                               lambda *_, **__: types.SimpleNamespace(stdout="node=a gpu=1002:1900")), \
                mock.patch.object(land, "place", lambda *_: (["node=a"], True)):
            line, _ = land.archive_line(land.LEGS["tests-gpus"], None, folded=["video-vaapi", "video-nvidia"])
            alone, _ = land.archive_line(land.LEGS["video-vaapi"], None)
        given = [line[n + 1].partition("=") for n, word in enumerate(line) if word == "--ignored"]
        self.assertEqual([vendor for vendor, _, _ in given], ["1002", "8086", "10de"])
        self.assertIn("test(/^vaapi::/)", given[0][2])
        # An encoder's rest and then a second one hung a Radeon's video engine (12-30): Intel's card alone runs it.
        self.assertEqual(given[0][2], f"({given[1][2]}) - {land.NOT_ON_AMD}")
        self.assertNotIn(land.NOT_ON_AMD, given[1][2] + given[2][2])
        self.assertIn("test(/^nvidia::/)", given[2][2])
        self.assertIn(land.NOT_ON_AMD, alone[-1], "with a Radeon among its cards")
        name = land.NOT_ON_AMD.partition("::")[2].partition("$")[0]
        tests = Path(__file__).resolve().parents[2] / "crates/reims-vgpu/src/graphics/vaapi/encode/tests.rs"
        self.assertIn(f"fn {name}(", tests.read_text(), "the test has another name now")

    def test_the_arms_over_the_video_crate_are_tested_with_it(self):
        """reims-vgpu's ignored tests of a video arm ran in no landing, and one was red with nobody told (12-29)."""
        for leg, arm in ("video-vaapi", "vaapi::"), ("video-nvidia", "nvidia::"):
            self.assertRegex(land.LEGS[leg].arguments[-1], rf"package\(reims-vgpu\) & test\(/\^graphics::\({arm}")
        asked = lambda path: {leg for pattern, legs in land.RULES if pattern.search(path) for leg in legs}
        for path in ("crates/reims-vgpu/src/graphics/vaapi/fill.rs", "crates/reims-vgpu-vulkan/src/gpu/shaders.metal",
                     "crates/reims-vgpu-vulkan/metallibs/shaders.metallib"):
            self.assertIn("video-vaapi", asked(path), path)
        self.assertIn("video-nvidia", asked("crates/reims-vgpu/src/graphics/nvidia/encode.rs"))
        self.assertIn("video-nvidia", asked("crates/reims-vgpu-video/src/video_delay.rs"))


class Here(unittest.TestCase):
    """A leg whose script runs beside land.py and sends its jobs itself."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name).resolve()
        (self.root / "tree").mkdir()
        potluck = self.root / "bin/potluck"
        potluck.parent.mkdir()
        # Its status has every job these tests send.
        live = json.dumps({"running": [{"id": f"a-{n}", "spec": {"labels": {"lane": "land-cards"}}} for n in range(1, 4)],
                           "queued": []})
        potluck.write_text(f'#!/bin/sh\n[ "$1" != status ] || {{ echo \'{live}\'; exit; }}\necho "$*" >> {self.root}/potluck.said\n')
        potluck.chmod(0o755)
        for patch in (mock.patch.dict(os.environ, PATH=f"{potluck.parent}:{os.environ['PATH']}"),
                      mock.patch.object(land.Landing, "head", lambda _: "0" * 40),
                      mock.patch.object(land, "say", lambda _: None)):
            patch.start()
            self.addCleanup(patch.stop)

    def landing(self):
        return land.Landing(self.root, self.root, types.SimpleNamespace(again=[], priority=4), "base")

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
            echo '{{"job":"a-1"}}'
            echo 'dispatch: refused: n0 has job a-3 of lane early (timed=yes)'
            echo 'test-archive: 1-a: job a-3'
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

    def test_every_job_of_a_landing_takes_its_priority(self):
        landing = self.landing()
        landing.options.card = []
        landing.send = mock.Mock(side_effect=KeyboardInterrupt)  # what it was sent is all that is asked
        landing.here = mock.Mock(return_value=(1, None))
        with mock.patch.object(land, "git", lambda *_, **__: types.SimpleNamespace(stdout="")):
            with self.assertRaises(KeyboardInterrupt):
                landing.job("lints", 1, land.Leg("lints", []), land.Step("true", 1, 1), ["node=a"])
            landing.archive("tests-gpus", land.LEGS["tests-gpus"])
        line = landing.send.call_args.args[0]
        self.assertEqual(line[line.index("--priority") + 1], "4")
        self.assertIn("PRIORITY=4", landing.here.call_args.args[1])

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

    def test_a_red_from_the_clock_at_rest_is_one_at_once(self):
        """Such a test ran by itself already: one that fails in half its runs would pass the next."""
        landing, card, log = self.landing(), self.root / "card.log", self.root / "all.log"
        landing.alone = mock.Mock(return_value=True)
        log.write_text(f"FAIL 1002:1900/a (exit 100): 1 failed, log {card}\n")
        said = "test-archive: run 0123, workspace a-w1\n"
        for more, green in ("", True), ("test-archive: one at a time, from the card's lowest clock\n", False):
            card.write_text(said + more)
            self.assertIs(landing.cards_alone("tests-gpus", land.LEGS["tests-gpus"], log), green)

    def test_a_test_that_a_signal_ended_is_not_run_alone(self):
        landing, log = self.landing(), self.root / "card.log"
        landing.job = mock.Mock(return_value=(0, log, None))
        late = "        FAIL [   1.204s] (  7/900) reims-vgpu graphics::tests::late\n"
        died = "     SIGSEGV [   0.004s] (  8/900) reims-vgpu-c::c_harness a_refused_create_leaves_no_gpu_device_live\n"

        def alone():
            return landing.alone("cards", land.Leg("linux", []), [], "w1", log, str)

        log.write_text(late)
        self.assertTrue(alone())
        log.write_text(late + died + "test-archive: kernel: c_harness[7]: segfault at 0\n")
        said = []
        with mock.patch.object(land, "say", said.append):
            self.assertFalse(alone())
        self.assertEqual(landing.job.call_count, 1)
        self.assertIn("a_refused_create_leaves_no_gpu_device_live by SIGSEGV\n    kernel: c_harness[7]: segfault at 0", said[0])

    def test_a_green_leg_does_not_wait_for_its_workspaces_removal(self):
        (self.root / "bin/potluck").write_text(f"#!/bin/sh\necho $$ > {self.root}/removes\nexec sleep 300\n")
        landing = self.landing()
        landing.job, landing.boots = mock.Mock(return_value=(0, self.root / "log", "w1")), {}
        landing.record = lambda name: None
        with mock.patch.object(land, "place", lambda *_: (["node=n0"], True)):
            begun = time.monotonic()
            self.assertEqual(landing.run_leg("ctl-lints"), ("ctl-lints", True))
        self.assertLess(time.monotonic() - begun, 60)
        self.until(self.root / "removes")
        time.sleep(0.2)
        os.kill(int((self.root / "removes").read_text()), 15)

    def test_a_leg_that_waits_queues_on_every_machine_and_the_first_to_start_it_runs_it(self):
        landing, sent, at = self.landing(), [], iter([["queued"] * 3, ["queued", "running", "queued"]])
        states = {}

        def send(line, answer):
            sent.append(line)
            return f"a-{len(sent)}", mock.Mock()

        def state(job):
            if not states:
                states.update(zip(("a-1", "a-2", "a-3"), next(at)))
            return states.pop(job)

        landing.send, landing.state, landing.waits = send, state, lambda job: True
        machines = [[f"node=n{n}"] for n in range(3)]
        with mock.patch.object(land, "machines_of", lambda *_: machines), mock.patch.object(time, "sleep"), \
                mock.patch.object(land, "git", lambda *_, **__: types.SimpleNamespace(stdout="")):
            leg = land.LEGS["ctl-lints"]
            self.assertEqual(landing.job("ctl-lints", 1, leg, leg.steps[0], ["node=n0"])[0], 0)
        self.assertEqual([line[line.index("--on") + 1] for line in sent], ["node=n0", "node=n1", "node=n2"])
        self.assertEqual(len({line[line.index("--key") + 1] for line in sent}), 3)  # potluck joins jobs of one key
        said = (self.root / "potluck.said").read_text().splitlines()
        self.assertEqual([s for s in said if "cancel" in s], ["cancel a-1", "cancel a-3"])
        self.assertIn("wait -q --max-wait 30s a-2", said)
        self.assertEqual((self.root / f"{'0' * 12}-ctl-lints.on").read_text(), "node=n1")

    def test_a_leg_that_still_waits_goes_to_a_machine_that_came_free_since(self):
        landing, sent, clock = self.landing(), [], [1000.0]
        landing.waits = lambda job: True
        landing.state = lambda job: "running" if job == "a-2" else "queued"

        def send(words, copy):
            sent.append((clock[0], words, copy))
            # n2 refuses it once, as dispatch.sh does for a job that measures time there.
            return (None if words == ["node=n2"] and len(sent) == 1 else "a-2"), mock.Mock()

        def sleep(seconds):
            clock[0] += seconds
            self.assertLess(clock[0], 2000, "it never asked n2 again")

        machines = lambda *_: [["node=n0"]] + [["node=n2"]] * (clock[0] < 1001 or clock[0] >= 1120)
        with mock.patch.object(land, "machines_of", machines), mock.patch.object(time, "sleep", sleep), \
                mock.patch.object(time, "time", lambda: clock[0]), \
                mock.patch.object(land, "git", lambda *_, **__: types.SimpleNamespace(stdout="")):
            self.assertEqual(landing.first("lints", {"a-1": ["node=n0"]}, "lints", send), ("a-2", ["node=n2"]))
        self.assertEqual([(words, copy) for _, words, copy in sent], [(["node=n2"], "-2"), (["node=n2"], "-3")])
        self.assertTrue(1120 <= sent[1][0] <= 1140, sent)
        # The job left behind is cancelled, and the one that runs is not.
        said = (self.root / "potluck.said").read_text().splitlines()
        self.assertEqual([line for line in said if "cancel" in line], ["cancel a-1"])

    def test_the_lints_find_their_tools_on_a_machine_without_them(self):
        landing, sent = self.landing(), []
        landing.send = lambda line, answer: sent.append(line[-1]) or ("a-1", mock.Mock())
        for tools in ("/shared/tools", ""):
            config = lambda *words, tools=tools, **_: types.SimpleNamespace(stdout=tools if "land.tools" in words else "")
            with mock.patch.object(land, "git", config):
                for name in ("lints", "ctl-lints"):
                    landing.job(name, 1, land.LEGS[name], land.LEGS[name].steps[0], ["node=n0"])
        first = 'PATH="$PATH:/shared/tools"\n'
        self.assertEqual([text.startswith(first) for text in sent], [True, False, False, False])

    def one_job(self, *answers):
        """What a leg on the Mac came to and said, with ANSWERS dispatch.sh's: whom it names, or None once it sends."""
        landing, said, answers = self.landing(), [], list(answers)

        def send(line, answer):
            ahead = answers.pop(0)
            answer.write_text("" if ahead is None else f"dispatch: refused: mac takes one job of ours at a time (land.onejob), "
                              f"and {ahead} there. Send yours again once it ended.\n" if ahead else "dispatch: refused: other\n")
            return (None, None) if ahead is not None else ("a-1", mock.Mock())

        landing.send, landing.waits = send, lambda job: False
        leg = land.LEGS["videotoolbox"]
        for patch in (mock.patch.object(land, "ASKS_AGAIN", 0.01), mock.patch.object(land, "say", said.append),
                      mock.patch.object(land, "git", lambda *_, **__: types.SimpleNamespace(stdout=""))):
            patch.start()
            self.addCleanup(patch.stop)
        return landing, lambda: landing.job("videotoolbox", 1, leg, leg.steps[0], ["macos"])[0], said, answers

    def test_a_leg_refused_there_goes_to_another_machine_of_its_kind(self):
        landing, run, said, _ = self.one_job("a runs", None)
        with mock.patch.object(land, "place", lambda *_, full: (["node=other"], False)):
            self.assertEqual(run(), 0)
        self.assertEqual(said, ["videotoolbox: goes to node=other: a runs there", "videotoolbox: job a-1 (node=other)"])
        self.assertEqual((self.root / f"{'0' * 12}-videotoolbox.on").read_text(), "node=other")

    def test_a_leg_that_every_machine_refuses_asks_each_once_and_then_waits(self):
        """Two machines with a timed job each had a leg go from one to the other every two seconds (01-02)."""
        landing, run, said, left = self.one_job("a runs", "b runs", "c runs", "c runs", "b runs", "c runs", None)
        pauses = []
        landing.stopping = types.SimpleNamespace(wait=lambda s: pauses.append(s), is_set=lambda: False)
        machines = [["node=n0"], ["node=n1"]]
        with mock.patch.object(land, "place", lambda *_, full: (next((m for m in machines if m not in full), machines[0]), False)):
            self.assertEqual(run(), 0)
        self.assertEqual(pauses, [1, 1, 0.01, 1, 0.01, 1])
        self.assertEqual(said, ["videotoolbox: goes to node=n0: a runs there", "videotoolbox: goes to node=n1: b runs there",
                                "videotoolbox: waits for its turn: c runs there", "videotoolbox: goes to node=n0: c runs there",
                                "videotoolbox: waits for its turn: b runs there", "videotoolbox: goes to node=n1: c runs there",
                                "videotoolbox: job a-1 (node=n1)"])
        self.assertEqual(left, [])

    def test_a_leg_waits_for_its_turn_on_a_machine_of_one_job(self):
        _, run, said, left = self.one_job("a runs", "a runs", "b waits", None)
        self.assertEqual(run(), 0)
        self.assertEqual(said, ["videotoolbox: waits for its turn: a runs there", "videotoolbox: waits for its turn: b waits there",
                                "videotoolbox: job a-1 (macos)"])
        self.assertEqual(left, [])

    def test_a_machine_with_its_number_of_our_jobs_is_full(self):
        said = ("dispatch: refused: n0 takes 2 of our jobs without a card at a time (land.atmost), and a-1 (lane=x) runs, "
                "a-2 (lane=y) waits there. Send yours to another machine, or again once one of them ended\n")
        self.assertEqual(land.FULL.search(said)[1], "a-1 (lane=x) runs, a-2 (lane=y) waits there")

    def test_a_machine_that_a_lane_holds_is_waited_for(self):
        said = "dispatch: refused: n0 is held by lane early until 02:30 (land.hold). Send yours to another machine, or again then\n"
        self.assertEqual(land.FULL.search(said)[2], "n0 is held by lane early until 02:30")
        self.assertIsNone(land.FULL.search("dispatch: refused: land.hold does not say who holds n0\n"))

    def test_a_job_that_waits_on_a_machine_held_meanwhile_goes_to_another(self):
        """A landing that ran on sent and kept its legs on a machine that another lane measured on (12-30)."""
        subprocess.run(["git", "init", "-q", self.root], check=True)
        landing, sent, said = self.landing(), [], []

        def send(line, answer):
            at = line[line.index("--on") + 1]
            if sent and at == "node=n0":
                answer.write_text("dispatch: refused: n0 is held by lane early until 02:30 (land.hold). Send yours\n")
                return None, None
            if not sent:
                subprocess.run(["git", "config", "land.hold", held("n0")], cwd=self.root, check=True)
            sent.append(line)
            return f"a-{len(sent)}", mock.Mock()

        cancelled = lambda job: f"cancel {job}" in (self.root / "potluck.said").read_text() if (
            self.root / "potluck.said").exists() else False
        landing.send, landing.waits = send, lambda job: job == "a-1" and not cancelled(job)
        landing.state = lambda job: "cancelled" if cancelled(job) else "queued" if job == "a-1" else "running"
        leg = land.LEGS["ctl-lints"]
        with mock.patch.object(land, "machines_of", lambda *_: [["node=n0"]]), mock.patch.object(land, "say", said.append), \
                mock.patch.object(land, "place", lambda *_, full: (["node=n1"], True)), \
                mock.patch.object(land, "ASKS_AGAIN", 0.01):
            self.assertEqual(landing.job("ctl-lints", 1, leg, leg.steps[0], ["node=n0"])[0], 0)
        self.assertEqual([line[line.index("--on") + 1] for line in sent], ["node=n0", "node=n1"])
        self.assertEqual(len({line[line.index("--key") + 1] for line in sent}), 2)
        self.assertIn("lane=land-ctl-lints", sent[0])
        self.assertTrue(any(line.startswith("ctl-lints: job a-1 is taken back: n0 is held by lane early") for line in said), said)
        self.assertEqual((self.root / "potluck.said").read_text().splitlines().count("cancel a-2"), 0)

    def test_another_refusal_is_red_and_a_stop_ends_the_wait(self):
        for answer, stops, code in (("", False, 2), ("a runs", True, 130)):
            landing, run, _, _ = self.one_job(answer)
            if stops:
                landing.stopping.set()
            self.assertEqual(run(), code)

    def test_a_red_that_passed_alone_is_green_for_a_second_call_too(self):
        script = f"echo ran >> '{self.root}/runs'; exit 1"
        first, first_codes = self.begin(self.landing(), script, lambda log: True)
        first.join(30)
        second, second_codes = self.begin(self.landing(), script)
        second.join(30)
        self.assertEqual((first_codes, second_codes), ([0], [0]))
        self.assertEqual((self.root / "runs").read_text(), "ran\n")


def side_by_side():
    """The exit code of all tests, eight at a time, each in a process of its own: they wait more than they work, and
    every landing's lints wait for them."""
    tests = [test.id().removeprefix("__main__.") for group in unittest.defaultTestLoader.loadTestsFromModule(
        sys.modules["__main__"]) for test in group]

    def run(test):
        return test, subprocess.run([sys.executable, __file__, test], capture_output=True, text=True, stdin=subprocess.DEVNULL)

    with ThreadPoolExecutor(8) as pool:
        failed = [(test, r) for test, r in pool.map(run, tests) if r.returncode]
    for test, r in failed:
        print(f"{test}: exit {r.returncode}\n{r.stdout}{r.stderr}")
    print(f"{len(tests)} tests, {len(failed)} failed")
    return 1 if failed or not tests else 0


if __name__ == "__main__":
    sys.exit(side_by_side() if len(sys.argv) == 1 else unittest.main())
