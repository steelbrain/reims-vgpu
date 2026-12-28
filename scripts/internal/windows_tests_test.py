#!/usr/bin/env python3
"""windows-tests.sh: what a job says of the files its tests leave behind. Stand-ins for the Windows machine's
own tools come first on the PATH, as they do there. xtask's tests run it."""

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
    "cargo": 'case " $* " in *" --no-run "*) ;; *reims-restore*) eval "$TESTS" ;; esac',
}


class Left(unittest.TestCase):
    def job(self, tests):
        """The exit code of a job of reims-ctl's whose tests are the shell command TESTS, and what it says."""
        with tempfile.TemporaryDirectory() as made:
            root = Path(made).resolve()
            env = {**os.environ, "PATH": f"{root}/tools:{os.environ['PATH']}", "TMPDIR": f"{root}/temp",
                   "USERPROFILE": f"{root}/user", "TESTS": tests,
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
            for name in ("windows-tests.sh", "dev-env.sh"):
                (tree / "scripts/internal" / name).write_bytes((HERE / name).read_bytes())
            for name in ("Cargo.toml", "Cargo.lock"):
                (tree / name).write_text("")
            for words in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "a tree"]):
                subprocess.run(["git", *words], cwd=tree, env=env, check=True, capture_output=True)
            ran = subprocess.run(["bash", "scripts/internal/windows-tests.sh", "--job", "ctl"], cwd=tree, env=env,
                                 capture_output=True, text=True)
            self.assertFalse((root / "temp/t").exists())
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
