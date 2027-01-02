#!/usr/bin/env python3
"""test-archive.sh: every job it sends has metal2vulkan at the commit Cargo.toml names, the cards' jobs too, and a
Radeon under a kernel that its tests could lock up runs without those. Stand-ins for dispatch.sh and potluck note
what they were given. xtask's tests run it."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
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
# What cancel.py asks for: every job that was sent, with its lane.
STATUS = """
[ "$1" = status ] && { printf '{"queued": [], "running": ['; c=
  for job in "$SAID"/*.sent; do job=${job##*/}; printf '%s{"id": "j-%s", "spec": {"labels": {"lane": "test-archive"}}}' "$c" "${job%.sent}"; c=,; done
  echo ']}'; exit 0; }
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
        for name in "test-archive.sh", "cancel.py":
            shutil.copy(HERE / name, self.main / "scripts/internal")
        self.pins(self.rev)
        self.repository(self.main)
        self.git(self.main, "config", "land.archives", "/share/archives")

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

    def test_the_tests_at_rest_have_a_job_and_a_machine_of_their_own(self):
        said = self.root / "said"
        said.mkdir()
        ran = subprocess.run([self.main / "scripts/internal/test-archive.sh", "--build-on", "a", "1002:1900/b", "--alone",
                              "1002:15bf/c", "--repeat", "test(=y)", "--ignored", "1002=test(=z)", "--", "-E", "all()"],
                             env=self.env, capture_output=True, text=True, cwd=self.main)
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        jobs = {job[-2].partition("1/2")[1] or "2/2": job for path in said.glob("*.sent")
                if "--job run" in (job := path.read_text().split("\0"))[-2]}
        self.assertTrue(jobs["1/2"][-2].endswith(r" 1/2 --repeat test\(=y\) --ignored test\(=z\) -E all\(\)"), jobs["1/2"])
        self.assertTrue(jobs["2/2"][-2].endswith(" 2/2 --alone"), jobs["2/2"])
        self.assertEqual(["--exclusive" in jobs[n] for n in ("1/2", "2/2")], [False, True])
        self.assertIn("PASS 1002:15bf/c, one at a time: Summary", ran.stdout)

    def test_a_test_begins_once_the_card_is_at_its_lowest_clock(self):
        clock, log = self.root / "clock", self.root / "log"
        for levels, waits, noted in (("0: 800Mhz *\n1: 2600Mhz \n", False, "rest"), ("0: 800Mhz \n1: 2600Mhz *\n", True, "up"),
                                     ("S: 0Mhz *\n1: 500Mhz \n2: 2371Mhz \n", False, "rest")):
            clock.write_text(levels)
            log.unlink(missing_ok=True)
            env = {**self.env, "AT_REST_CLOCK": str(clock), "AT_REST_LOG": str(log)}
            began = time.monotonic()
            ran = subprocess.run([HERE / "at-rest.sh", "/bin/sh", "-c", "exit 7"], env=env)
            self.assertEqual((ran.returncode, log.read_text(), time.monotonic() - began > 0.5), (7, f"{noted}\n", waits))
        log.unlink()
        self.assertEqual(subprocess.run([HERE / "at-rest.sh", "/bin/echo", "--list", "x"], env=env, capture_output=True,
                                        text=True).stdout, "--list x\n")
        self.assertFalse(log.exists(), "nextest asks what tests there are, which is no test")

    def test_a_card_whose_machine_is_its_owners_now_is_tested_on_another(self):
        """A machine whose owner starts a VM there ends the job, which is no answer of the tests'."""
        self.put(self.main / "scripts/internal/dispatch.sh", DISPATCH.replace("echo '", """case " $* " in *node=owners*)
  echo "$$" >> "$SAID/owners" ;; esac
echo '"""))
        self.put(self.root / "bin/potluck", POTLUCK.replace("[ \"$1\" = wait ]", """
[ "$1" = wait ] && grep -qxF "${2#j-}" "$SAID/owners" 2> /dev/null && {
  echo "yield-job: NOT RUN: a VM of its owner's runs on this machine (pid 8)"; exit 75; }
[ "$1" = wait ]"""))
        said = self.root / "said"
        for cards, code, lines in (
                (["10de:2c19/owners,10de:1e87/c"], 0, ["PASS 10de:1e87/c: Summary"]),
                (["10de:2c19/owners", "1002:15bf/b"], 1, ["NO ANSWER 10de:2c19/owners: NOT RUN: a VM", "PASS 1002:15bf/b"])):
            shutil.rmtree(said, ignore_errors=True)
            said.mkdir()
            ran = subprocess.run([self.main / "scripts/internal/test-archive.sh", "--build-on", "a", *cards],
                                 env=self.env, capture_output=True, text=True, cwd=self.main)
            self.assertEqual(ran.returncode, code, ran.stdout + ran.stderr)
            for line in lines:
                self.assertIn(line, ran.stdout)
            self.assertNotIn("FAIL", ran.stdout)

    def test_a_copy_cancelled_while_it_waited_ends_none_of_the_others(self):
        """The first place's job waits, the second's is cancelled there, and then the first's has room."""
        self.put(self.root / "bin/potluck", """#!/bin/sh
echo "$*" >> "$SAID/asked"
[ "$1" = wait ] && echo "     Summary [ 1.000s] 1 test run: 1 passed, 0 skipped"
[ "$1" = why ] || exit 0
grep -qF '"cancelled"' "$SAID/state-$2" 2> /dev/null && { echo "job $2 was cancelled"; exit 0; }
n=$(ls "$SAID" | grep -c "[.]sent$")
[ -e "$SAID/second" ] && { echo "job $2 is running"; exit 0; }
[ "$n" -lt 2 ] && { echo "job $2 is queued"; exit 0; }
grep -qa node=second "$SAID/${2#j-}.sent" && { : > "$SAID/second"; echo '"cancelled"' > "$SAID/state-$2"
  echo "job $2 was cancelled"; exit 0; }
echo "job $2 is queued"
""")
        said = self.root / "said"
        said.mkdir()
        ran = subprocess.run([self.main / "scripts/internal/test-archive.sh", "--build-on", "first,second", "10de:1e87/c"],
                             env=self.env, capture_output=True, text=True, cwd=self.main)
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        self.assertIn("was cancelled before it began", ran.stdout + ran.stderr)
        self.assertIn("build: first has room", ran.stdout + ran.stderr)

    def test_a_machine_that_a_lane_holds_is_left_to_it(self):
        """Refused, a job goes to the next place, or waits where there is none; one that waited there already as the
        hold was set is taken back."""
        shutil.copy(HERE / "hold.py", self.main / "scripts/internal")
        self.put(self.main / "scripts/internal/dispatch.sh", DISPATCH.replace("echo '", """
[ ! -e "$SAID/$$.sent" ] || case " $* " in *node=held*)
  if [ ! -e "$SAID/let-go" ]; then
    rm "$SAID/$$.sent"; echo refused >> "$SAID/refused"; [ "$(wc -l < "$SAID/refused")" -lt 5 ] || : > "$SAID/let-go"
    echo "dispatch: refused: held is held by lane early until 02:30 (${WHY:-land.hold}). Send yours" >&2; exit 64
  fi ;; esac
echo '"""))
        self.put(self.root / "bin/potluck", f"#!/bin/sh{STATUS}" + """
echo "$*" >> "$SAID/asked"
[ "$1" = wait ] && echo "     Summary [ 1.000s] 1 test run: 1 passed, 0 skipped"
[ "$1" = why ] || exit 0
grep -qa node=later "$SAID/${2#j-}.sent" && { echo "job $2 is queued"; exit 0; }
echo "job $2 is running"
""")
        end = (datetime.now().astimezone() + timedelta(hours=1)).isoformat(timespec="seconds")
        self.git(self.main, "config", "land.hold", f"later early {end}")
        said = self.root / "said"
        for places, left in (("held,free", 0), ("held", 4), ("later,free", 0)):
            shutil.rmtree(said, ignore_errors=True)
            said.mkdir()
            if places == "later,free":  # its dispatch took it a moment before the hold
                self.put(said / "let-go", "")
            ran = subprocess.run([self.main / "scripts/internal/test-archive.sh", "--build-on", places, "10de:1e87/c"],
                                 env={**self.env, "ASKS_AGAIN": "0", "WHY": "timed=yes" if left else "land.hold"},
                                 capture_output=True, text=True, cwd=self.main)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            refused = said / "refused"
            if left:
                self.assertEqual(len(refused.read_text().splitlines()), 5)
                self.assertIn("build: waits: held is held by lane early until 02:30", ran.stdout + ran.stderr)
            elif places == "held,free":
                self.assertEqual(len(refused.read_text().splitlines()), 1)
        self.assertIn("is taken back: later is held by lane early", ran.stdout + ran.stderr)
        self.assertEqual((said / "asked").read_text().count("cancel "), 1)

    def test_the_tests_at_rest_give_way_to_each_job_of_ours_with_a_card(self):
        """Their build's 9 GiB kept a boot of a branch to be landed waiting, and their cards' jobs gave way to the
        landing's own checks alone (2027-01-02)."""
        job = lambda id, node, runs=False, gpus=(), **labels: {
            "id": id, "node": node if runs else None,
            "spec": {"on": {} if runs else {"node": node}, "request": {"gpus": list(gpus)}, "labels": labels}}
        theirs = job("c-1", "b", gpus=["1002:1900"], lane="pin")
        for running, queued, left in (
                ([], [job("c-2", "b", gpus=["1002:1900"], lane="pin", **{"sent-by": "1"})], "build: waits: {} pin c-2"),
                ([], [job("c-3", "b", lane="land-boots")], "build: waits: {} land-boots c-3"),
                ([job("c-4", "b", True, ["1002:1900"], lane="pin", **{"sent-by": "1"})], [], "1-1002-1900-b: waits: {} pin c-4"),
                ([], [theirs, job("c-5", "c", gpus=["1002:1900"], lane="pin", **{"sent-by": "1"}),
                      job("c-6", "b", lane="pin", **{"sent-by": "1"})], None)):
            said = self.root / "said"
            shutil.rmtree(said, ignore_errors=True)
            said.mkdir()
            (said / "first").write_text(json.dumps({"running": running, "queued": queued}))
            self.put(self.root / "bin/potluck", """#!/bin/sh
case $1 in
  wait) echo "     Summary [ 1.000s] 1 test run: 1 passed, 0 skipped" ;;
  why) echo "job $2 is running" ;;
  status) echo >> "$SAID/looks"
    if [ "$(wc -l < "$SAID/looks")" -lt 12 ]; then cat "$SAID/first"; else echo '{"queued": [], "running": []}'; fi ;;
esac
""")
            ran = subprocess.run([self.main / "scripts/internal/test-archive.sh", "--build-on", "b", "--alone", "1002:1900/b"],
                                 env={**self.env, "ASKS_AGAIN": "0", "LANE": "land-tests-at-rest"},
                                 capture_output=True, text=True, cwd=self.main, timeout=60)
            told = ran.stdout + ran.stderr
            self.assertEqual(ran.returncode, 0, told)
            self.assertEqual(re.findall(r"\S+: waits: .*", told), [left.format("its machine is left to")] if left else [], told)

    def test_a_job_for_a_whole_machine_gives_way_to_a_landings_check(self):
        """The tests at rest waited for two machines to empty, and while they did nothing else began there (2027-01-02)."""
        self.put(self.root / "bin/potluck", """#!/bin/sh
echo "$*" >> "$SAID/asked"
case $1 in
  wait) echo "     Summary [ 1.000s] 1 test run: 1 passed, 0 skipped" ;;
  why) grep -qa -- --exclusive "$SAID/${2#j-}.sent" && [ ! -e "$SAID/empty" ] && { echo "job $2 is queued"; exit 0; }
    echo "job $2 is running" ;;
  status) checks= sent=$(grep -la -- --exclusive "$SAID"/*.sent 2> /dev/null | wc -l)
    # A check waits there at first, which ends, and one runs there once the whole machine's job waits.
    echo >> "$SAID/looks"
    looks=$(wc -l < "$SAID/looks")
    if [ "$looks" -lt 6 ]; then checks='{"id": "c-1", "spec": {"on": {"node": "b"}, "labels": {"lane": "land-ctl-tests"}}}'
    elif [ "$sent" -gt 0 ] && [ ! -e "$SAID/empty" ]; then
      checks='{"id": "c-2", "node": "b", "spec": {"on": {}, "labels": {"lane": "land-lints"}}}'
      ! grep -q '^cancel' "$SAID/asked" || : > "$SAID/empty"
    fi
    own=$(for job in "$SAID"/*.sent; do job=${job##*/}
      printf ', {"id": "j-%s", "node": "b", "spec": {"on": {}, "labels": {"lane": "land-tests-at-rest"}}}' "${job%.sent}"; done)
    own=${own#, }
    printf '{"queued": [%s], "running": [%s]}\n' "$checks" "$own" ;;
esac
exit 0
""")
        said = self.root / "said"
        said.mkdir()
        ran = subprocess.run([self.main / "scripts/internal/test-archive.sh", "--build-on", "b", "--alone", "1002:1900/b"],
                             env={**self.env, "ASKS_AGAIN": "0", "LOOKS_AGAIN": "0", "LANE": "land-tests-at-rest"},
                             capture_output=True, text=True, cwd=self.main, timeout=60)
        told = ran.stdout + ran.stderr
        self.assertEqual(ran.returncode, 0, told)
        self.assertIn("build: waits: its machine is left to land-ctl-tests c-1", told)
        self.assertRegex(told, r"job j-\d+ is taken back: its machine is left to land-lints c-2")
        self.assertEqual((said / "asked").read_text().count("cancel "), 1)
        sent = [x.read_bytes().split(b"\0") for x in said.glob("*.sent")]
        self.assertEqual(sorted(b"--exclusive" in x for x in sent), [False, True, True])

    def test_a_machine_that_was_let_go_is_asked_again(self):
        """A card's tests waited for a full machine, and never went to the one that a lane had let go (2027-01-02)."""
        self.put(self.main / "scripts/internal/dispatch.sh", DISPATCH.replace("echo '", """
case " $* " in *node=held*) echo asked >> "$SAID/held"
  if [ "$(wc -l < "$SAID/held")" -lt 3 ]; then
    rm "$SAID/$$.sent"; echo "dispatch: refused: held is held by lane early until 02:30 (land.hold). Send yours" >&2; exit 64
  fi ;; esac
echo '"""))
        self.put(self.root / "bin/potluck", f"#!/bin/sh{STATUS}" + """
[ "$1" = wait ] && echo "     Summary [ 1.000s] 1 test run: 1 passed, 0 skipped"
[ "$1" = why ] || exit 0
grep -qa node=full "$SAID/${2#j-}.sent" && { echo "job $2 is queued"; exit 0; }
echo "job $2 is running"
""")
        said = self.root / "said"
        said.mkdir()
        ran = subprocess.run([self.main / "scripts/internal/test-archive.sh", "--build-on", "held,full", "10de:1e87/c"],
                             env={**self.env, "LOOKS_AGAIN": "1"}, capture_output=True, text=True, cwd=self.main,
                             timeout=60)
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        self.assertIn("build: held has room", ran.stdout + ran.stderr)
        self.assertEqual(len((said / "held").read_text().splitlines()), 3)

    def test_a_checkout_that_is_named_is_taken(self):
        self.assertEqual(self.carried(self.main, CARRY="/other@0123")[:2], (0, [["/other@0123"]] * 3))

    def test_nothing_is_sent_where_the_checkout_beside_lacks_the_commit(self):
        self.pins("0" * 40)
        code, jobs, said = self.carried(self.main)
        self.assertEqual((code, jobs), (1, []))
        self.assertIn("fetch it there", said)

    def test_nothing_is_sent_where_no_directory_for_the_archives_is_named(self):
        self.git(self.main, "config", "--unset", "land.archives")
        code, jobs, said = self.carried(self.main)
        self.assertEqual((code, jobs), (1, []))
        self.assertIn("land.archives", said)

    def test_without_a_checkout_beside_the_jobs_go_as_they_are(self):
        shutil.rmtree(self.runtime)
        self.assertEqual(self.carried(self.main)[:2], (0, [[]] * 3))


@unittest.skipIf(sys.platform == "win32", "no card's job runs this on Windows")
class Profile(unittest.TestCase):
    def of(self, card, kernel):
        run = 'eval "$(sed -n "/^profile_of()/,/^}/p" "$0")"; profile_of "$@"'
        return subprocess.run(["bash", "-c", run, HERE / "test-archive.sh", card, kernel], check=True,
                              capture_output=True, text=True).stdout.strip()

    def test_a_radeon_leaves_the_imports_by_pointer_out_until_the_kernel_with_the_fix(self):
        for kernel in ("7.2.9-arch1-1", "7.3.9", "7.3.9-3-x", "7.3"):
            self.assertEqual(self.of("1002:15bf", kernel), "radeon-userptr", kernel)
        for kernel in ("7.3.10", "7.3.10-1-x", "7.4.0-arch1-1", "7.10.1"):
            self.assertEqual(self.of("1002:15bf", kernel), "default", kernel)
        self.assertEqual((self.of("10de:1e87", "7.3.9"), self.of("8086:a7a0", "7.3.9")), ("nvidia", "default"))

    def test_each_test_left_out_is_one(self):
        root = HERE.parent.parent
        # Not with tomllib, which a Mac's own Python 3.9 lacks.
        profile = (root / ".config/nextest.toml").read_text().split("\n[profile.radeon-userptr]\n")[1]
        left = profile.split("'''")[1]
        names = re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", left)
        self.assertEqual(len(names), 10)
        code = "".join(path.read_text() for name in ("reims-vgpu-vulkan", "reims-vgpu")
                       for path in (root / "crates" / name / "src").rglob("[!.]*.rs"))
        for name in names:
            self.assertEqual(len(re.findall(rf"#\[test\]\n(?:\s*#\[.*\]\n)*\s*fn {name}\(", code)), 1, name)
        # Each asks for itself too, so that a run without the profile makes no import, and nothing else does.
        tests = re.split(r"#\[test\]\n", code)
        asks = {re.search(r"\bfn (\w+)\(", body)[1] for body in tests[1:] if "pointer_import::check(&device)" in body}
        self.assertEqual(asks, set(names))


class Limits(unittest.TestCase):
    """A stuck test ends and is named, in each run of a landing's and of GitHub's."""

    def test_every_profile_ends_a_stuck_test(self):
        for name in ("nextest.toml", "nextest-ctl.toml"):
            # Not with tomllib, which a Mac's own Python 3.9 lacks. Each table's name, and what it sets.
            text = (HERE.parent.parent / ".config" / name).read_text()
            tables = re.findall(r"^(\[+[\w.-]+\]+)$(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
            limits = {}
            for table, sets in tables:
                limits.setdefault(table, []).extend(re.findall(r"^slow-timeout = (.*)$", sets, re.MULTILINE))
            self.assertRegex(" ".join(limits["[profile.default]"]), r"^\{ period = \"60s\", terminate-after = \d+ \}$")
            # A profile without one of its own has default's.
            own = [table for table in limits if limits[table] and re.match(r"\[profile\.(?!default\])", table)]
            self.assertEqual(own, [], name)


@unittest.skipIf(sys.platform != "linux", "the jobs run on Linux")
class Copied(unittest.TestCase):
    """What a card's job says of an archive on a share that FINDMNT stands in for."""

    def run_of(self, kind, spoil):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            tree, run = root / "tree", root / "archives/run"
            (tree / "scripts/internal").mkdir(parents=True)
            (root / "bin").mkdir()
            run.mkdir(parents=True)
            (root / "bin/findmnt").write_text(f"#!/bin/sh\necho {kind}\n")
            (root / "bin/findmnt").chmod(0o755)
            shutil.copy(HERE / "test-archive.sh", tree / "scripts/internal")
            (tree / "scripts/internal/dev-env.sh").write_text("")
            env = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "GIT_CONFIG_GLOBAL": os.devnull}
            for name in ("GIT_DIR", "GIT_WORK_TREE", "JOB_GPU", "POTLUCK_GPUS"):
                env.pop(name, None)
            git = ["git", "-c", "user.name=a", "-c", "user.email=a@example.org"]
            for words in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "a"]):
                subprocess.run([*git, *words], cwd=tree, env=env, check=True)
            head = subprocess.run([*git, "rev-parse", "HEAD"], cwd=tree, env=env, check=True, capture_output=True).stdout
            (run / "commit").write_bytes(head)
            (run / "tests.tar.zst").write_bytes(b"as built")
            with open(run / "sha256", "wb") as f:
                subprocess.run(["sha256sum"], input=b"as built", stdout=f, check=True)
            if spoil:
                (run / "tests.tar.zst").write_bytes(b"as buil\0")
            ran = subprocess.run(["bash", "scripts/internal/test-archive.sh", "--job", "run", run, "1/1"], cwd=tree,
                                 env=env, capture_output=True, text=True)
            return ran.stderr.strip(), (tree / "target/tests.tar.zst").exists(), run.exists()

    def test_an_archive_that_is_not_as_written_is_not_run(self):
        said, copied, left = self.run_of("nfs4", spoil=True)
        self.assertIn("is not as it was written", said)
        self.assertEqual((copied, left), (False, True))

    def test_one_as_written_is_taken_and_its_directory_goes_with_the_last_card(self):
        # It ends at the card, which this job holds none of.
        said, copied, left = self.run_of("nfs4", spoil=False)
        self.assertIn("the job holds no GPU", said)
        self.assertEqual((copied, left), (True, False))

    def test_a_directory_on_the_machines_own_disk_is_refused(self):
        said, copied, _ = self.run_of("ext4", spoil=False)
        self.assertIn("no network share", said)
        self.assertFalse(copied)


@unittest.skipIf(sys.platform == "win32", "a landing's tests are not sent from Windows")
class Skipped(unittest.TestCase):
    """What the tests that passed say is left out, but for what they did not check."""

    def told(self, *lines):
        body = re.search(r"^said_skipped\(\) \{\n.*?^\}\n", (HERE / "test-archive.sh").read_text(), re.M | re.S).group()
        out = subprocess.run(["bash", "-c", body + "said_skipped"], input="\n".join(lines) + "\n", capture_output=True,
                             text=True, check=True).stdout
        first, *reasons = [line for line in out.splitlines() if line.startswith("test-archive: ")]
        return [first, *sorted(reasons)]

    def test_a_pass_that_says_it_checked_nothing_is_counted_with_its_reason(self):
        self.assertEqual(self.told(
            "        PASS [   0.1s] (1/4) a one", "    skipped: no GPU",
            "        PASS [   0.1s] (2/4) a two", "    no dma-buf made here: skipped",
            "        PASS [   0.1s] (3/4) a three", "    the device gives no address again; unchecked",
            "        PASS [   0.1s] (4/4) a a_size_is_never_taken_unchecked", "    done"),
            ["test-archive: 3 of the tests that passed skipped themselves", "test-archive: skipped by 1: no GPU",
             "test-archive: skipped by 1: no dma-buf made here",
             "test-archive: skipped by 1: the device gives no address again"])


if __name__ == "__main__":
    unittest.main()
