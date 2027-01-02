#!/usr/bin/env python3
"""windows-tests.sh: what a job says of the files its tests leave behind, and how the kept build that jobs start
from is renewed and kept. Stand-ins for the Windows machine's own tools come first on the PATH, as they do there. xtask's
tests run it."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = {
    # Windows' own, which take none of the options that a script gives them.
    "find": "echo 'FIND: Parameter format not correct' >&2; exit 2",
    # What the script has there and a Linux or a Mac has not.
    "cygpath": 'shift; echo "$1"',
    # The tests: TESTS, run once, where cargo is to run and not only build them.
    "cargo": '''echo "$*" >> "$CALLS"
        case " $* " in *" --no-run "*) ;; *reims-restore*|*"(/vulkan/)"*) eval "$TESTS" ;; esac''',
    # The screen's state, into the file it is given last.
    "powershell": 'for at; do :; done; echo on > "$at"',
}


class Sent(unittest.TestCase):
    """What the script does where it was started, which runs no Windows of its own."""

    def test_a_job_waits_for_a_machine_that_a_lane_holds(self):
        with tempfile.TemporaryDirectory() as made:
            root = Path(made).resolve()
            env = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "OUT": f"{root}/out", "ASKS_AGAIN": "0",
                   "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
            for name in ("GIT_DIR", "GIT_WORK_TREE", "MINIBASE", "KEY", "LANE"):
                env.pop(name, None)
            for name in ("AUTHOR", "COMMITTER"):
                env[f"GIT_{name}_NAME"], env[f"GIT_{name}_EMAIL"] = "Test", "test@example.invalid"
            tree = root / "tree"
            files = {root / "bin/potluck": "echo '     Summary: potluck'", tree / "scripts/internal/dispatch.sh": f"""
                echo "$*" >> '{root}/asked'
                case $(wc -l < '{root}/asked' | tr -d ' ') in 1) why=land.hold ;; 2) why=timed=yes ;; *) why= ;; esac
                [ -z "$why" ] ||
                  {{ echo "dispatch: refused: win is held by lane early until 02:30 ($why). Send yours" >&2; exit 64; }}
                echo '{{"job":"a-1"}}'"""}
            for path, body in files.items():
                path.parent.mkdir(parents=True)
                path.write_text(f"#!/bin/sh\n{body}\n")
                path.chmod(0o755)
            (tree / "scripts/internal/windows-tests.sh").write_bytes((HERE / "windows-tests.sh").read_bytes())
            (tree / "Cargo.toml").write_text("")
            for git in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "a tree"]):
                subprocess.run(["git", *git], cwd=tree, env=env, check=True)
            ran = subprocess.run(["bash", "scripts/internal/windows-tests.sh", "ctl"], cwd=tree, env=env,
                                 capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            self.assertEqual(len((root / "asked").read_text().splitlines()), 3)
            self.assertEqual(ran.stderr.count("ctl waits: win is held by lane early until 02:30"), 1)
            self.assertIn("windows-tests: tests a-1", ran.stdout)


class Left(unittest.TestCase):
    def job(self, tests, *words):
        """The exit code of a job whose tests are the shell command TESTS, reims-ctl's or what WORDS ask for, and
        what it says."""
        with tempfile.TemporaryDirectory() as made:
            root = Path(made).resolve()
            env = {**os.environ, "PATH": f"{root}/tools:{os.environ['PATH']}", "TMPDIR": f"{root}/temp",
                   "USERPROFILE": f"{root}/user", "TESTS": tests, "POTLUCK_GPUS": "uhd", "MINIBASE_DIR": f"{root}/base",
                   "CALLS": f"{root}/calls",
                   "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
            for name in ("GIT_DIR", "GIT_WORK_TREE", "POTLUCK_MIRROR_metal2vulkan"):
                env.pop(name, None)
            for name in ("AUTHOR", "COMMITTER"):
                env[f"GIT_{name}_NAME"], env[f"GIT_{name}_EMAIL"] = "Test", "test@example.invalid"
            for name, body in TOOLS.items():
                tool = root / "tools" / name
                tool.parent.mkdir(exist_ok=True)
                tool.write_text(f"#!/bin/sh\n{body}\n")
                tool.chmod(0o755)
            tree = root / "tree"
            (tree / "scripts/internal").mkdir(parents=True)
            for name in ("windows-tests.sh", "dev-env.sh", "mini-base.sh"):
                (tree / "scripts/internal" / name).write_bytes((HERE / name).read_bytes())
            for name in ("Cargo.toml", "Cargo.lock"):
                (tree / name).write_text("")
            for git in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "a tree"], ["rev-parse", "HEAD"]):
                head = subprocess.run(["git", *git], cwd=tree, env=env, check=True, capture_output=True).stdout
            if "test" in words:  # what the build's job left: a job in a new workspace has no target/
                (tree / "target").mkdir()
                (tree / "target/windows-tests.built").write_bytes(head)
            ran = subprocess.run(["bash", "scripts/internal/windows-tests.sh", "--job", *(words or ["ctl"])], cwd=tree,
                                 env=env, capture_output=True, text=True)
            self.assertFalse((root / "temp/t").exists())
            self.assertEqual((root / "base/current").exists(), "--publish" in words, ran.stdout + ran.stderr)
            self.calls = (root / "calls").read_text().splitlines()
            return ran.returncode, ran.stdout + ran.stderr

    def test_tests_that_leave_nothing_pass(self):
        code, said = self.job('touch "$TEMP/a" && rm "$TEMP/a"')
        self.assertEqual(code, 0, said)
        self.assertNotIn("left in", said)

    def test_tests_that_leave_a_file_fail_and_it_is_named(self):
        for at in ("$TEMP/kept", "$LOCALAPPDATA/Temp/kept"):
            with self.subTest(at):
                # The user's own, which the job names with Windows' separators.
                code, said = self.job(f'touch "$(echo "{at}" | tr "\\\\" /)"')
                self.assertEqual(code, 1, said)
                self.assertRegex(said, "left in the tests' temporary directories: .*/kept")

    def test_a_directory_that_cannot_be_searched_fails(self):
        code, said = self.job('rm -r "$TEMP"')
        self.assertEqual(code, 1, said)
        self.assertIn("cannot be searched", said)

    def test_tests_that_fail_keep_their_code(self):
        code, said = self.job('touch "$TEMP/kept"; exit 7')
        self.assertEqual(code, 7, said)

    def test_the_job_that_holds_the_card_has_cargo_build_nothing(self):
        """Nextest builds what is not current, but where it is given the programs."""
        code, said = self.job("true", "build")
        self.assertEqual(code, 0, said)
        listed = [call for call in self.calls if "--list-type binaries-only" in call]
        self.assertEqual(len(listed), 1, self.calls)
        self.assertIn("-p reims-vgpu-c ", listed[0])
        code, said = self.job("true", "test")
        self.assertEqual(code, 0, said)
        self.assertEqual(len(self.calls), 2, self.calls)
        for call in self.calls:
            self.assertRegex(call, "^nextest run .*--binaries-metadata ")

    def test_a_build_is_published_whatever_its_tests_found(self):
        for tests, ends in (("true", 0), ("exit 7", 7)):
            with self.subTest(tests):
                code, said = self.job(tests, "test", "--publish")
                self.assertEqual(code, ends, said)
                self.assertIn("mini-base: published tree: ws=tree", said)
        self.assertEqual(self.job("true", "test")[0], 0)


class Renewed(unittest.TestCase):
    """The kept build, after a run whose jobs said what BUILD and TEST are."""

    SEEDED = "mini-base: seeded from old-w1 at 0123456789: from=old-w1;\n"
    NOTHING = "mini-base: no base is published (/p/current): a fresh build\n"
    PUBLISHED = "mini-base: published new-w2: ws=new-w2\n"

    def after(self, *words, build, test="", landed=True):
        """What the run says last, the tests' job's words, and what it asked potluck to hold."""
        with tempfile.TemporaryDirectory() as made:
            root = Path(made).resolve()
            env = {**os.environ, "PATH": f"{root}/tools:{os.environ['PATH']}", "OUT": f"{root}/out", "ROOT": str(root),
                   "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
            for name in ("GIT_DIR", "GIT_WORK_TREE", "KEY", "MINIBASE", "M2V_DIR"):
                env.pop(name, None)
            for name in ("AUTHOR", "COMMITTER"):
                env[f"GIT_{name}_NAME"], env[f"GIT_{name}_EMAIL"] = "Test", "test@example.invalid"
            tree = root / "tree"
            for at, body in {
                root / "tools/potluck": """case $1 in
                    why) echo "running on a machine in workspace new-w2 for 1s" ;;
                    wait) cat "$ROOT/$4" ;;
                    hold) echo "$2 $3" >> "$ROOT/held" ;;
                    release) echo "$2" >> "$ROOT/gone" ;;
                    esac""",
                tree / "scripts/internal/dispatch.sh": """case " $* " in *" --job build "*) j=build ;; *) j=test ;; esac
                    echo "$*" > "$ROOT/$j.words"; echo "{\\"job\\":\\"$j\\"}\"""",
            }.items():
                at.parent.mkdir(parents=True)
                at.write_text(f"#!/bin/sh\n{body}\n")
                at.chmod(0o755)
            (tree / "scripts/internal/windows-tests.sh").write_bytes((HERE / "windows-tests.sh").read_bytes())
            (tree / "Cargo.toml").write_text("")
            (root / "build").write_text(build)
            (root / "test").write_text(test)
            for git in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "a tree"],
                        *([["update-ref", "refs/remotes/origin/development", "HEAD"]] if landed else [])):
                subprocess.run(["git", *git], cwd=tree, env=env, check=True, capture_output=True)
            ran = subprocess.run(["bash", "scripts/internal/windows-tests.sh", *words], cwd=tree, env=env,
                                 capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            held = root / "held"
            # What release.py then does with the workspace and another.
            (tree / "scripts/internal/release.py").write_bytes((HERE / "release.py").read_bytes())
            self.released = subprocess.run([sys.executable, "-I", "scripts/internal/release.py", "new-w2", "old-w1"],
                                           cwd=tree, env=env, capture_output=True, text=True)
            self.gone = (root / "gone").read_text().split()
            return (ran.stdout.splitlines()[-1], (root / "test.words").read_text(),
                    held.read_text().splitlines() if held.exists() else [])

    def test_a_run_of_every_crate_on_development_leaves_the_next_base(self):
        said, words, held = self.after(build=self.SEEDED, test=self.PUBLISHED)
        self.assertIn("--hold 24h", words)
        self.assertIn("--job test --publish -p", words)
        self.assertEqual(held, ["old-w1 30m"])
        self.assertNotIn("FROM NOTHING", said)

    def test_a_published_base_is_not_released(self):
        """A run's last words named the command that ends its workspace's hold, and the workspace was the base."""
        self.after(build=self.SEEDED, test=self.PUBLISHED)
        self.assertEqual((self.released.returncode, self.gone), (1, ["old-w1"]))
        self.assertIn("release: refused: new-w2 is the build that", self.released.stderr)
        self.after(build=self.SEEDED, landed=False)
        self.assertEqual((self.released.returncode, self.gone), (0, ["new-w2", "old-w1"]))

    def test_any_other_run_keeps_the_base_it_started_from(self):
        for words, landed in (((), False), (("-p", "reims-vgpu-video"), True)):
            with self.subTest(words):
                _, sent, held = self.after(*words, build=self.SEEDED, landed=landed)
                self.assertIn("--hold 1h", sent)
                self.assertNotIn("--publish", sent)
                self.assertEqual(held, ["old-w1 24h"])

    def test_a_run_that_found_no_base_says_so_last(self):
        said, _, held = self.after(build=self.NOTHING, landed=False)
        self.assertIn("FROM NOTHING, as no base is published (/p/current); run this script on development's tip", said)
        self.assertEqual(held, [])
        said, _, _ = self.after(build=self.NOTHING, test=self.PUBLISHED)
        self.assertIn("FROM NOTHING, as no base is published (/p/current); the next base is this run's, new-w2", said)


class Named(unittest.TestCase):
    def test_a_script_for_windows_names_the_programs_that_windows_has_too_by_their_path(self):
        """Or has a function of the name that does."""
        for script in HERE.glob("[!.]*.sh"):
            text = script.read_text()
            if not re.search(r"cygpath|msys64|\.exe\b", text):
                continue
            for name in ("find", "sort", "timeout"):
                called = re.findall(rf"(?m)^(?!\s*#).*(?:^|[|;(&!{{]|\b(?:do|then|else|if|while|xargs))\s*{name}\s.*", text)
                with self.subTest(script=script.name, program=name):
                    self.assertTrue(not called or f'{name}() {{ /usr/bin/{name} "$@"; }}' in text, called)


if __name__ == "__main__":
    sys.exit(unittest.main())
