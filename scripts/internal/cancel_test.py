#!/usr/bin/env python3
"""cancel.py: which jobs of potluck's it cancels for a lane, and that nothing beside it cancels one. A stand-in for
potluck notes what it is asked. xtask's tests run it."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
POTLUCK = """#!/bin/sh
[ "$1" = status ] && { cat "$SAID/status"; exit; }
echo "$*" >> "$SAID/asked"
[ "$2" != a-9 ] || { echo "error: a-9 is ending" >&2; exit 1; }
"""


@unittest.skipIf(sys.platform == "win32", "no job is sent from Windows")
class Cancel(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "potluck").write_text(POTLUCK)
        (self.root / "potluck").chmod(0o755)
        job = lambda number, **labels: {"id": f"a-{number}", "spec": {"labels": labels}}
        (self.root / "status").write_text(json.dumps({
            "running": [job(1, lane="land"), job(2, lane="early", timed="yes"), job(3), job(9, lane="land-cards")],
            "queued": [job(4, lane="land-cards"), job(5, lane="landing")]}))

    def cancel(self, *words):
        """(the exit code, the jobs that potluck was asked to cancel, what was said)."""
        asked = self.root / "asked"
        asked.unlink(missing_ok=True)
        ran = subprocess.run([HERE / "cancel.py", *map(str, words)], capture_output=True, text=True,
                             env={**os.environ, "PATH": f"{self.root}:{os.environ['PATH']}", "SAID": str(self.root)})
        told = asked.read_text().splitlines() if asked.exists() else []
        self.assertTrue(all(line.startswith("cancel ") for line in told), told)
        return ran.returncode, [line.split()[1] for line in told], ran.stdout + ran.stderr

    def test_a_lane_cancels_its_own_jobs_alone(self):
        self.assertEqual(self.cancel("land", "a-1", "a-4")[:2], (0, ["a-1", "a-4"]))
        code, asked, said = self.cancel("land", "a-2", "a-3", "a-5", "a-4")
        self.assertEqual((code, asked), (1, ["a-4"]))
        for line in ("a-2 is of lane early, not of land", "a-3 is of no named lane, not of land", "a-5 is of lane landing,"):
            self.assertIn(f"cancel: refused: {line}", said)
        # A lane's part is no name of the whole lane's.
        self.assertEqual(self.cancel("land-cards", "a-1")[:2], (1, []))

    def test_a_job_s_number_names_it_where_it_is_one_job_s(self):
        """A queued job's number alone was answered with "neither runs nor waits", and the job ran on (2027-01-02)."""
        self.assertEqual(self.cancel("land", "4", "1")[:2], (0, ["a-4", "a-1"]))
        self.assertEqual(self.cancel("land", "2", "77"), (1, [], "cancel: 77 neither runs nor waits\n"
                                                          "cancel: refused: a-2 is of lane early, not of land\n"))
        status = json.loads((self.root / "status").read_text())
        status["queued"] += [{"id": id, "spec": {"labels": {"lane": "land"}}} for id in ("b-4", "a-11")]
        (self.root / "status").write_text(json.dumps(status))
        self.assertEqual(self.cancel("land", "4", "1", "b-4"),
                         (1, ["a-1", "b-4"], "cancel: a-1 is cancelled\ncancel: b-4 is cancelled\n"
                                             "cancel: refused: 4 is the number of a-4 and of b-4\n"))

    def test_a_job_that_is_over_needs_nothing(self):
        self.assertEqual(self.cancel("land", "a-77"), (0, [], "cancel: a-77 neither runs nor waits\n"))

    def test_a_job_that_potluck_keeps_is_told(self):
        self.assertEqual(self.cancel("land", "a-9", "a-1"),
                         (1, ["a-9", "a-1"], "cancel: a-1 is cancelled\ncancel: a-9: error: a-9 is ending\n"))

    def test_a_job_is_taken_from_potlucks_answer_and_not_from_a_refusal(self):
        """A script took the first id in the output of a dispatch, which was that of another project's timed job in
        its way (2027-01-01)."""
        answer = self.root / "answer"
        answer.write_text("dispatch: refused: n0 has job a-2 of lane early, which measures time and runs there since 02:42 "
                          "(timed=yes). Send yours to another machine, or again once it ended\n"
                          'potluck: sent: job a-5\n{"node":"n0","job":"a-4"}\n')
        self.assertEqual(self.cancel("land", "--sent", answer)[:2], (0, ["a-4"]))
        answer.write_text("dispatch: refused: n0 has job a-1 of lane land (timed=yes)\n")
        self.assertEqual(self.cancel("land", "--sent", answer)[:2], (0, []))

    def test_nothing_is_cancelled_where_potluck_does_not_say_whose_a_job_is(self):
        for said in "", '{"running": []}':
            (self.root / "status").write_text(said)
            code, asked, _ = self.cancel("land", "a-1")
            self.assertEqual((code, asked), (2, []))

    def test_it_asks_for_a_lane_and_a_job(self):
        for words in [], ["land"], ["land", "--sent"], ["land", "--all"], ["", "a-1"], ["land", ""]:
            code, asked, _ = self.cancel(*words)
            self.assertEqual((code, asked), (1, []), words)

    def test_no_other_script_cancels_a_job(self):
        for script in HERE.iterdir():
            if script.suffix not in (".py", ".sh") or script.name.startswith("._") or script.stem.endswith("_test"):
                continue
            with self.subTest(script.name):
                calls = re.findall(r'(?m)^(?!\s*#).*\bpotluck\b["\s,]+cancel\b.*', script.read_text())
                self.assertEqual(len([c for c in calls if "`potluck cancel`" not in c]), script.name == "cancel.py")


if __name__ == "__main__":
    sys.exit(unittest.main())
