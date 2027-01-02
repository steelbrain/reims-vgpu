#!/usr/bin/env python3
"""dispatch.sh: which jobs it refuses, and the cards and drivers that a job it sends is shown. A stand-in for
potluck notes what it was given, and made-up reports stand in for Windows'. hold.py: which machines a lane holds,
and until when. xtask's tests run it."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
NONE = "/nonexistent/this-job-asked-for-no-gpu.json"
NODES = [{"facts": {"node": "both", "os": "linux", "gpus": [
    {"alias": "big", "id": "1002:744c@0000:03:00.0", "vendor": "1002"},
    {"alias": "stuck", "id": "10de:2204@0000:0a:00.0", "vendor": "10de"}]}},
    {"facts": {"node": "plain", "os": "linux", "gpus": [
        {"alias": "stuck", "id": "10de:1e87@0000:66:00.0", "vendor": "10de"}]}},
    {"facts": {"node": "pair", "os": "linux", "gpus": [
        {"alias": "big", "id": "1002:744c@0000:03:00.0", "vendor": "1002"},
        {"alias": "small", "id": "1002:15bf@0000:c8:00.0", "vendor": "1002"},
        {"alias": "2080", "id": "10de:1e87@0000:66:00.0", "vendor": "10de"}]}},
    {"facts": {"node": "desk", "os": "macos", "gpus": []}},
    {"facts": {"node": "win", "os": "windows", "gpus": [
        {"alias": "uhd", "id": "8086:3e9b@0000:00:02.0", "vendor": "8086"}]}}]
POTLUCK = """#!/bin/sh
[ "$1" = nodes ] && { cat "$SAID/nodes"; exit; }
[ "$1" = status ] && { cat "$SAID/status"; exit; }
for word; do printf '%s\\0' "$word"; done > "$SAID/sent"
"""


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name).resolve()
        (self.root / "potluck").write_text(POTLUCK)
        (self.root / "potluck").chmod(0o755)
        (self.root / "nodes").write_text(json.dumps(NODES))
        self.env = {**os.environ, "PATH": f"{self.root}:{os.environ['PATH']}", "SAID": str(self.root),
                    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
        # A job that runs this has the drivers that dispatch.sh gave it.
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS", "VK_DRIVER_FILES",
                     "VK_ICD_FILENAMES"):
            self.env.pop(name, None)
        # The script goes by the settings of the checkout it lies in.
        for name in ("dispatch.sh", "hold.py", "without-card.sh", "windows-gpu-job.sh", "yield-job.sh"):
            shutil.copy(HERE / name, self.root)
        self.status()
        self.git("init", "-q")
        self.git("config", "--add", "land.never", "theirs")
        self.git("config", "--add", "land.never-gpu", "Both 10DE")

    def status(self, running=(), queued=()):
        (self.root / "status").write_text(json.dumps({"nodes": NODES, "running": [*running], "queued": [*queued]}))

    def git(self, *words, cwd=None):
        subprocess.run(["git", *words], cwd=cwd or self.root, env=self.env, check=True)

    def call(self, *words, cwd=None):
        """(the exit code, the words potluck was given or None, what was said)."""
        sent = self.root / "sent"
        sent.unlink(missing_ok=True)
        ran = subprocess.run([self.root / "dispatch.sh", *words], cwd=cwd or self.root, env=self.env, capture_output=True,
                             text=True)
        return ran.returncode, sent.read_text().split("\0")[:-1] if sent.exists() else None, ran.stderr

    def sent(self, *words):
        code, sent, said = self.call(*words)
        self.assertEqual((code, said), (0, ""))
        self.assertEqual(sent[0], "dispatch")
        at = next(i for i, word in enumerate(sent) if word.startswith("sent-by="))
        self.assertEqual((sent[at - 1], sent[at]), ("--label", self.label()))
        return sent[1:at - 1] + sent[at + 1:]

    def label(self):
        """The one by which the script knows what it sent."""
        of = subprocess.run(["git", "hash-object", "--stdin"], input=f"{self.root / '.git'}\n", cwd=self.root, env=self.env,
                            check=True, capture_output=True, text=True).stdout
        return f"sent-by={of[:12]}"

    def refused(self, *words):
        code, sent, said = self.call(*words)
        self.assertEqual((code, sent), (64, None))
        return said

    def given(self, words):
        """The environment that WORDS give a job, by --env."""
        return dict(b.split("=", 1) for a, b in zip(words, words[1:]) if a == "--env")

    def test_a_job_names_a_machine_that_takes_ours(self):
        self.assertIn("names no machine", self.refused("--ram", "1", "--", "true"))
        self.assertIn("land.never", self.refused("--on", "node=theirs", "--", "true"))
        self.assertIn("land.never", self.refused("--workspace", "theirs-w3", "--gpu", "any", "--", "true"))

    def test_a_machine_where_no_vm_may_start_takes_a_job_that_says_it_starts_none(self):
        self.git("config", "--add", "land.no-vm", "Pair")
        for place in (["--on", "node=pair"], ["--workspace", "pair-w3"]):
            for label in ([], ["--label", "vm=yes"], ["--label", "lane=vm=no"], ["--label=vm=no", "--label", "vm=boot"]):
                said = self.refused(*place, "--gpu", "2080", *label, "--", "true")
                self.assertIn("(land.no-vm)", said)
                self.assertIn("--label vm=no", said)
            for label in (["--label", "vm=no"], ["--label=vm=no"]):
                sent = self.sent(*place, "--gpu", "2080", *label, "--", "true")
                self.assertEqual(self.given(sent)["LAND_NO_VM"], place[1].removeprefix("node=").removesuffix("-w3"))
        self.assertNotIn("LAND_NO_VM", self.given(self.sent("--on", "node=plain", "--", "true")))

    def test_a_guests_boot_starts_nothing_where_no_vm_may(self):
        boot = HERE.parents[1] / "firmware/ambrosia/check-boot.sh"
        ran = subprocess.run([boot, self.root], env={**self.env, "LAND_NO_VM": "pair"}, capture_output=True, text=True)
        self.assertNotEqual(ran.returncode, 0)
        self.assertIn("starts a VM on pair", ran.stderr)

    def test_a_call_from_another_repository_goes_by_the_scripts_own_settings(self):
        other = self.root / "kit"
        other.mkdir()
        self.git("init", "-q", cwd=other)
        self.git("config", "--add", "land.never", "plain", cwd=other)
        self.git("config", "--add", "land.atmost", "pair 0", cwd=other)
        self.git("config", "--add", "land.cpus", "Pair 4", cwd=other)
        for git_dir in ({}, {"GIT_DIR": str(other / ".git")}):
            self.env.update(git_dir)
            code, sent, said = self.call("--on", "node=theirs", "--", "true", cwd=other)
            self.assertEqual((code, sent), (64, None))
            self.assertIn("land.never", said)
            for node in "plain", "pair":
                code, sent, said = self.call("--on", f"node={node}", "--", "true", cwd=other)
                self.assertEqual((code, said, sent[-2:]), (0, "", ["--", "true"]))
        del self.env["GIT_DIR"]
        self.git("config", "--unset-all", "land.never")
        code, sent, said = self.call("--on", "node=theirs", "--", "true", cwd=other)
        self.assertEqual((code, sent), (64, None))
        self.assertIn("names no land.never", said)

    def has(self, state="running", ram=2048, source=None, key=None, workspace=None, on=None, node="desk", more=(),
            sent_by=None):
        """The machine of a person has this one job, and one that runs with each of MORE in its request."""
        job = {"id": "a-7", "node": node if state == "running" else None, "workspace": workspace, "spec": {
            "on": on or {"node": node}, "workspace": None, "key": key, "labels": {"lane": "x"}, "request": {"ram_mib": ram},
            "repo": {"source": source or str(self.root / ".git")}}}
        if sent_by:
            job["spec"]["labels"]["sent-by"] = sent_by
        jobs = {"running": [], "queued": []}
        for number, asks in enumerate(more, 8):
            request = {**job["spec"]["request"], **asks}
            jobs["running"].append({**job, "id": f"a-{number}", "node": node, "spec": {**job["spec"], "request": request}})
        jobs[state].append(job)
        self.status(**jobs)

    def test_a_persons_machine_takes_one_job_of_ours_at_a_time(self):
        self.git("config", "--add", "land.onejob", "Desk")
        big = ["--on", "node=desk", "--ram", "8", "--", "true"]
        self.has()
        said = self.refused(*big)
        self.assertIn("a-7 (lane=x) runs there. Send yours again", said)
        for words in (["--on=macos", "--ram=1", "--", "true"], ["--workspace", "desk-w3", "--", "true"],
                      ["--on", "node=desk", "--ram", "1024MiB", "--", "true"]):
            self.refused(*words)
        for on in ({"node": "desk"}, {"macos": ""}):
            self.has("queued", on=on)
            self.assertIn("a-7 (lane=x) waits there", self.refused(*big))
        # A small job, and one for another machine.
        for words in (["--on", "node=desk", "--ram", "0.5"], ["--on", "node=desk", "--ram=180M"], ["--on", "node=plain"]):
            self.sent(*words, "--", "true")
        # The job that a second call of its key joins, and the step that waits behind it in its workspace.
        self.has(key="k", workspace="desk-w3")
        self.sent("--on", "node=desk", "--key", "k", "--", "true")
        self.sent("--workspace", "desk-w3", "--", "true")
        # Beside a small job, another project's, and one elsewhere.
        for there in ({"ram": 180}, {"source": "/theirs/.git"}, {"node": "plain"}):
            self.has(**there)
            self.sent(*big)

    def test_a_job_the_script_sent_from_another_repository_counts(self):
        other = self.root / "kit"
        other.mkdir()
        self.git("init", "-q", cwd=other)
        self.git("config", "--add", "land.onejob", "desk")
        self.git("config", "--add", "land.atmost", "plain 1")
        ours = self.label().partition("=")[2]
        for node, words in ("desk", "one job of ours at a time"), ("plain", "1 of our jobs without a card"):
            job = ["--on", f"node={node}", "--ram", "8", "--", "true"]
            # One of the other repository stands before this one's and before one more of its own.
            self.has(node=node, source=str(other / ".git"), sent_by=ours)
            for cwd in self.root, other:
                code, sent, said = self.call(*job, cwd=cwd)
                self.assertEqual((code, sent), (64, None))
                self.assertIn(words, said)
                self.assertIn("a-7 (lane=x) runs", said)
            # This one's stands before the other's.
            self.has(node=node)
            self.assertEqual(self.call(*job, cwd=other)[0], 64)
            # Another project's, sent by a script of its own.
            self.has(node=node, source="/theirs/.git", sent_by="0123456789ab")
            self.assertEqual(self.call(*job, cwd=other)[0], 0)

    def test_two_calls_at_once_send_one(self):
        """Each looked before the other's job was there, and both were sent (12-27)."""
        self.git("config", "--add", "land.onejob", "desk")
        self.has(node="plain")
        empty = (self.root / "status").read_text()
        self.has()
        (self.root / "after").write_text((self.root / "status").read_text())
        (self.root / "status").write_text(empty)
        # A dispatch takes a while until the daemon has the job.
        (self.root / "potluck").write_text(POTLUCK.replace(
            "for word;", 'sleep 1; echo sent >> "$SAID/count"; cp "$SAID/after" "$SAID/status"\nfor word;'))
        calls = [subprocess.Popen([self.root / "dispatch.sh", "--on", "node=desk", "--ram", "8", "--", "true"], cwd=self.root,
                                  env=self.env, stderr=subprocess.PIPE, text=True) for _ in range(3)]
        said = [call.communicate()[1] for call in calls]
        self.assertEqual(sorted(call.returncode for call in calls), [0, 64, 64], said)
        self.assertEqual((self.root / "count").read_text(), "sent\n")

    def test_a_machine_takes_a_number_of_our_jobs_without_a_card(self):
        """Six builds at once ran on a laptop that then went down (12-29)."""
        self.git("config", "--add", "land.atmost", "Plain 2")
        build = ["--on", "node=plain", "--ram", "8", "--", "true"]
        for state, does in (("running", "runs"), ("queued", "waits")):
            self.has(state, node="plain", more=[{}])
            said = self.refused(*build)
            for words in ("plain takes 2 of our jobs without a card at a time (land.atmost)", "a-8 (lane=x) runs",
                          f"a-7 (lane=x) {does}", " there. Send yours to another machine"):
                self.assertIn(words, said)
            self.assertEqual(said.count("\n"), 1)
            self.refused("--workspace", "plain-w3", "--", "true")
            # A job with a card, a small one, and one for another machine.
            for words in (["--on", "node=plain", "--gpu", "any"], ["--on", "node=plain", "--exclusive"],
                          ["--on", "node=plain", "--ram", "512M"], ["--on", "node=desk", "--ram", "8"]):
                self.sent(*words, "--", "true")
        # Beside one build, whatever holds a card or is small there.
        self.has(node="plain", more=[{"gpus": ["10de:1e87"]}, {"exclusive": True}, {"ram_mib": 180}])
        self.sent(*build)

    def test_a_machine_of_none_takes_jobs_with_a_card_alone(self):
        """A laptop that overheats was sent lints while other machines had room (12-29)."""
        self.git("config", "--add", "land.atmost", "Plain 0")
        for words in (["--on", "node=plain", "--ram", "8"], ["--on", "node=plain", "--ram", "512M"],
                      ["--workspace", "plain-w3"]):
            said = self.refused(*words, "--", "true")
            self.assertIn("plain takes no job of ours without a card (land.atmost). Send yours to another machine", said)
            self.assertEqual(said.count("\n"), 1)
        for words in (["--on", "node=plain", "--gpu", "any"], ["--on", "node=plain", "--exclusive"],
                      ["--on", "node=desk", "--ram", "8"]):
            self.sent(*words, "--", "true")

    def test_a_number_of_jobs_is_a_number(self):
        for value in ("plain", "plain 00", "plain two"):
            self.git("config", "--replace-all", "land.atmost", value)
            self.assertIn("land.atmost gives plain no number", self.refused("--on", "node=plain", "--", "true"))

    def hold(self, *words):
        """(hold.py's exit code, what it printed, what it said of a refusal)."""
        ran = subprocess.run([self.root / "hold.py", *words], cwd=self.root, env=self.env, capture_output=True, text=True)
        return ran.returncode, ran.stdout, ran.stderr

    def holds(self):
        return subprocess.run(["git", "config", "--get-all", "land.hold"], cwd=self.root, env=self.env,
                              capture_output=True, text=True).stdout.splitlines()

    def test_a_held_machine_takes_its_lanes_jobs_alone(self):
        """Three jobs of ours started beside another lane's measurement in one night (12-30)."""
        self.has(node="desk")
        code, said, _ = self.hold("Plain", "early", "1h30m")
        self.assertEqual(code, 0)
        until = re.match(r"Plain is held by lane early until (\d\d:\d\d)\.", said)[1]
        for words in (["--on", "node=plain", "--ram", "8"], ["--on=node=plain", "--ram=100M"], ["--workspace", "plain-w3"],
                      ["--on", "node=plain", "--gpu", "any"], ["--on", "node=plain", "--label", "lane=earlybird"],
                      ["--on", "node=plain", "--label", "lane=late", "--label", "land=lints"]):
            said = self.refused(*words, "--", "true")
            self.assertEqual(said, f"dispatch: refused: Plain is held by lane early until {until} (land.hold). "
                                   "Send yours to another machine, or again then\n")
        for words in (["--on", "node=plain", "--label", "lane=early"], ["--on", "node=plain", "--label=lane=early-boots"],
                      ["--on", "node=desk"]):
            self.sent(*words, "--", "true")
        self.assertEqual(self.hold()[1], f"Plain is held by lane early until {until}\n")
        self.assertEqual(self.hold("--end", "plain", "early")[0], 0)
        self.assertEqual(self.holds(), [])
        self.sent("--on", "node=plain", "--", "true")

    def test_a_hold_ends_by_itself(self):
        self.has()
        at = lambda minutes: (datetime.now().astimezone() + timedelta(minutes=minutes)).isoformat(timespec="seconds")
        self.git("config", "--add", "land.hold", f"plain early {at(-1)}")
        self.sent("--on", "node=plain", "--", "true")
        self.assertEqual(self.hold(), (0, "", ""))
        # The next one set removes it.
        self.assertEqual(self.hold("desk", "late", "10m")[0], 0)
        self.assertEqual([line.split()[:2] for line in self.holds()], [["desk", "late"]])
        for bad in (f"plain early {at(200)}", "plain early", "plain early soon"):
            self.git("config", "--replace-all", "land.hold", bad)
            self.assertIn("land.hold", self.refused("--on", "node=plain", "--", "true"))

    def test_a_hold_has_a_time_a_machine_and_one_lane(self):
        self.has()
        for time in ("", "0m", "3h1m", "181m", "4h", "soon", "90"):
            self.assertIn("3h at most", self.hold("plain", "early", time)[2])
        self.assertNotEqual(self.hold("plain", "early")[0], 0)
        self.assertIn("no machine plane", self.hold("plane", "early", "1h")[2])
        self.assertEqual(self.holds(), [])
        self.assertEqual(self.hold("plain", "early", "3h")[0], 0)
        self.assertEqual(self.hold("plain", "early", "5m")[0], 0)
        self.assertEqual(len(self.holds()), 1)
        self.assertLess(datetime.fromisoformat(self.holds()[0].split()[2]) - datetime.now().astimezone(), timedelta(minutes=6))
        self.assertIn("plain is held by lane early", self.hold("PLAIN", "late", "5m")[2])
        self.assertIn("lane late holds no plain", self.hold("--end", "plain", "late")[2])
        self.assertEqual(len(self.holds()), 1)

    def test_a_hold_says_which_jobs_are_there_already(self):
        self.has("queued", more=[{}], sent_by="0123")
        said = self.hold("desk", "early", "1h")[1].splitlines()
        self.assertEqual(said[1:], ["  a-8 runs there already (lane=x)", "  a-7 waits there already (lane=x)"])
        self.has("queued", on={"macos": ""})
        self.assertEqual(self.hold("desk", "early", "1h")[1].splitlines()[1:], ["  a-7 waits there already (lane=x)"])
        for lane, machine in ("x", "desk"), ("early", "plain"):
            self.hold("--end", "desk", "early")
            self.assertEqual(self.hold(machine, lane, "1h")[1].splitlines()[1:], ["  no other job runs or waits there"])

    def test_no_job_starts_beside_one_that_measures_time(self):
        """A build ran beside another project's measurement, as the free memory looked like leave (12-30)."""
        at = datetime(2026, 12, 30, 2, 42).timestamp() * 1000

        def job(number, on="plain", **labels):
            return {"id": f"a-{number}", "node": None, "submitted_at": at, "started_at": None, "workspace": None, "spec": {
                "on": {"node": on}, "workspace": None, "key": f"k{number}", "labels": labels, "priority": 3,
                "request": {"ram_mib": 2048}, "repo": {"source": "/theirs/.git"}}}

        runs = lambda *words, **labels: {**job(*words, **labels), "node": "plain", "started_at": at}
        ours = ["--on", "node=Plain", "--label", "lane=ours"]
        self.status([runs(7, lane="early", timed="yes")])
        for words in ours, ["--workspace", "plain-w3"], [*ours, "--ram", "100M", "--priority", "5"]:
            self.assertRegex(self.refused(*words, "--", "true"), r"^dispatch: refused: [Pp]lain has job a-7 of lane early, which "
                             r"measures time and runs there since 02:42 \(timed=yes\)\. Send yours to another machine, or again "
                             r"once it ended\n$")
        for words in (["--on", "node=desk"], ["--on", "node=plain", "--label", "lane=early"],
                      ["--on", "node=plain", "--label=lane=early-2"], [*ours, "--key", "k7"]):
            self.sent(*words, "--", "true")
        # One that has the machine and hasn't begun there: potluck has no start of it yet.
        self.status([{**runs(7, lane="early", timed="yes"), "started_at": None}])
        self.assertIn("a-7 of lane early, which measures time and runs there since 02:42", self.refused(*ours, "--", "true"))
        # One that waits, unless ours goes before it.
        self.status(queued=[job(8, lane="early", timed="yes")])
        for priority in [], ["--priority", "3"], ["--priority=2"]:
            self.assertIn("a-8 of lane early, which measures time and waits there since 02:42",
                          self.refused(*ours, *priority, "--", "true"))
        self.sent(*ours, "--priority", "4", "--", "true")
        # The label says so, whatever else is there, and one without a lane is nobody's.
        self.status([runs(1, lane="early"), runs(2, lane="early", timed="no"), job(3, on="desk", lane="early", timed="yes")])
        self.sent(*ours, "--", "true")
        self.status([runs(7, timed="yes")])
        for lane in [], ["--label", "lane=ours"]:
            self.assertIn("a-7 of no named lane", self.refused("--on", "node=plain", *lane, "--", "true"))
        # Agreed for one job, that one alone is passed over.
        self.status([runs(7, lane="early", timed="yes")])
        for beside in ["--beside", "a-7"], ["--beside=a-7"]:
            sent = self.sent(*beside, *ours, "--", "make", "--beside", "a-7")
            self.assertEqual((sent.count("beside=a-7"), sent[-4:]), (1, ["--", "make", "--beside", "a-7"]))
            self.assertEqual(sent[:4], ours)
        self.assertIn("a-7 of lane early", self.refused(*ours, "--beside", "a-8", "--", "true"))
        for words in ["--beside", "any"], ["--beside", ""], ["--beside", "a-7", "--beside", "a-8"]:
            self.assertIn("--beside names one job", self.refused(*words, *ours, "--", "true"))
        self.status([runs(7, lane="early", timed="yes"), runs(9, lane="late", timed="yes")])
        self.assertIn("a-9 of lane late", self.refused(*ours, "--beside", "a-7", "--", "true"))
        # A status that says nothing, or something else.
        for said in "", "{}", "error: no daemon", json.dumps({"nodes": NODES, "running": [{}], "queued": []}):
            (self.root / "status").write_text(said)
            self.assertIn("potluck's status can't be read", self.refused(*ours, "--beside", "a-7", "--", "true"))
        (self.root / "status").unlink()
        self.assertIn("potluck's status can't be read", self.refused(*ours, "--", "true"))

    def test_a_job_has_some_of_the_cpus_of_a_machine_that_overheats(self):
        """A build that asked for 16 of 24 CPUs had all of them, as potluck's --cpu is a weight."""
        self.git("config", "--add", "land.cpus", "Plain 8")
        self.git("config", "--add", "land.cpus", "both 4")
        command = ["--", "make", "-j"]
        self.assertEqual(self.sent("--on", "node=plain", "--ram", "8", *command)[-6:],
                         ["--", "taskset", "-c", "8-15", "make", "-j"])
        self.assertEqual(self.sent("--on", "node=plain", "--gpu", "any", *command)[-6:],
                         ["--", "taskset", "-c", "0-7", "make", "-j"])
        # Beside the cover of a card that no job may touch.
        self.assertEqual(self.sent("--on", "node=both", "--gpu", "big", *command)[-5:],
                         ["taskset", "-c", "0-3", "make", "-j"])
        self.assertNotIn("taskset", self.sent("--on", "node=pair", "--gpu", "2080", *command))
        self.assertIn("give its command after --", self.refused("--on", "node=plain"))
        self.git("config", "--add", "land.cpus", "plain all")
        self.assertIn("land.cpus gives plain no number", self.refused("--on", "node=plain", *command))

    def on_owners(self, command, vm=None, degrees=50, hot="60"):
        """What a job of a machine whose owner runs VMs does there. The pids of /proc and the sensors are made up:
        VM is the cgroup of a VM there, and COMMAND may write either."""
        proc, sensor = self.root / "proc", self.root / "hwmon/hwmon3"
        shutil.rmtree(proc, ignore_errors=True)
        for pid, name, group in ((7, "qemu-system-x86", "0::/app.slice/potluck-a-7.service"), (9, "bash", "0::/session"),
                                 *([(8, "qemu-system-x86", vm)] if vm else [])):
            (proc / str(pid)).mkdir(parents=True)
            (proc / str(pid) / "comm").write_text(f"{name}\n")
            (proc / str(pid) / "cgroup").write_text(f"{group}\n")
        sensor.mkdir(parents=True, exist_ok=True)
        for name, said in ("name", "coretemp"), ("temp1_label", "Package id 0"), ("temp1_input", degrees * 1000):
            (sensor / name).write_text(f"{said}\n")
        sent = self.sent("--on", "node=plain", "--ram", "8", "--", "bash", "-c", command, "sh", "two words")
        ran = subprocess.run(sent[sent.index("--") + 1:], capture_output=True, text=True, timeout=60,
                             env={**self.env, "YIELD_PROC": str(proc), "YIELD_SENSORS": str(sensor.parent),
                                  "YIELD_EVERY": "1", "YIELD_HOT": hot, "SENSOR": str(sensor / "temp1_input")})
        return ran.returncode, ran.stdout

    @unittest.skipIf(sys.platform == "win32", "the machines are Linux ones")
    def test_a_job_gives_way_to_a_vm_of_the_machines_owner(self):
        self.git("config", "--add", "land.yield", "Plain 90")
        vm = "0::/user.slice/app.slice/app-kitty-1.scope"
        code, said = self.on_owners("echo begun", vm=vm)
        self.assertEqual((code, said), (75, "yield-job: NOT RUN: a VM of its owner's runs on this machine (pid 8)\n"))
        # One that starts later ends the job, and what the job started: the sleep would hold the output open.
        starts = f'mkdir "$YIELD_PROC/8"; echo "{vm}" > "$YIELD_PROC/8/cgroup"; echo qemu-system-x86 > "$YIELD_PROC/8/comm"'
        code, said = self.on_owners(f"echo begun; {starts}; sleep 100 & sleep 100; echo went on")
        self.assertEqual((code, said), (
            75, "begun\nyield-job: NOT RUN: a VM of its owner's started on this machine (pid 8)\n"))
        # A VM of a potluck job is none of the owner's, and a job that nothing disturbs ends as its command does.
        self.assertEqual(self.on_owners('echo "of=$1"; sleep 2; exit 3'), (3, "of=two words\n"))
        self.assertIn("give its command after --", self.refused("--on", "node=plain"))
        self.assertNotIn("yield-job.sh", self.sent("--on", "node=both", "--", "true"))
        self.git("config", "--add", "land.yield", "plain hot")
        self.assertIn("no number of degrees", self.refused("--on", "node=plain", "--", "true"))

    @unittest.skipIf(sys.platform == "win32", "the machines are Linux ones")
    def test_a_job_ends_where_it_keeps_the_machine_hot(self):
        self.git("config", "--add", "land.yield", "plain 90")
        code, said = self.on_owners("sleep 100", degrees=95, hot="3")
        self.assertEqual(code, 75, said)
        self.assertRegex(said, r"NOT RUN: the CPU was hotter than 90 C for \d s, now 95 C")
        # A peak is no reason, nor is the limit itself.
        self.assertEqual(self.on_owners('sleep 2; echo 90000 > "$SENSOR"; sleep 3', degrees=95, hot="4"), (0, ""))
        # Without a sensor to go by, nothing runs.
        shutil.rmtree(self.root / "hwmon")
        (self.root / "hwmon").mkdir()
        sent = self.sent("--on", "node=plain", "--", "echo", "begun")
        ran = subprocess.run(sent[sent.index("--") + 1:], capture_output=True, text=True,
                             env={**self.env, "YIELD_SENSORS": str(self.root / "hwmon"), "YIELD_PROC": str(self.root)})
        self.assertEqual(ran.returncode, 75)
        self.assertIn("NOT RUN: the temperature", ran.stdout)

    def test_a_machine_nobody_named_takes_any_number(self):
        self.has()
        self.sent("--on", "node=desk", "--ram", "8", "--", "true")

    def test_a_job_that_asks_for_no_card_finds_no_driver(self):
        for node, more in (("plain", {}), ("both", {"__EGL_VENDOR_LIBRARY_FILENAMES": NONE})):
            sent = self.sent("--on", f"node={node}", "--ram", "1", "--", "cargo", "test", "--gpu", "any")
            self.assertEqual(self.given(sent), {"VK_DRIVER_FILES": NONE, "VK_ICD_FILENAMES": NONE,
                                                "CUDA_VISIBLE_DEVICES": "-1", **more})
            self.assertEqual(sent[:4], ["--on", f"node={node}", "--ram", "1"])
            self.assertEqual(sent[-5:], ["--", "cargo", "test", "--gpu", "any"])

    def test_a_job_that_names_its_driver_keeps_it(self):
        for form in (["--env", "VK_DRIVER_FILES=/lvp.json"], ["--env=VK_DRIVER_FILES=/lvp.json"]):
            sent = self.sent("--on=node=plain", *form, "--", "true")
            self.assertEqual(sent, ["--on=node=plain", *form, "--env", "CUDA_VISIBLE_DEVICES=-1", "--", "true"])

    def test_a_job_is_told_its_card_and_sent_as_it_is(self):
        for asked in (["--gpu", "stuck"], ["--gpu=10de:1e87"], ["--exclusive"]):
            words = ["--on", "node=plain", *asked]
            self.assertEqual(self.sent(*words, "--", "true"),
                             [*words, "--env", "JOB_GPU=10de:1e87@0000:66:00.0", "--", "true"])

    def test_an_exclusive_job_is_told_the_card_it_named_not_the_first(self):
        """It holds every card, which POTLUCK_GPUS lists: boots on the first ran on the wrong one (12-27)."""
        for name in ("small", "1002:15bf", "1002:15BF@0000:C8:00.0"):
            for form in (["--gpu", name, "--exclusive"], ["--exclusive", f"--gpu={name}"]):
                sent = self.sent("--on", "node=pair", *form, "--", "true")
                self.assertEqual(self.given(sent), {"JOB_GPU": "1002:15bf@0000:c8:00.0"})
        sent = self.sent("--on", "node=pair", "--exclusive", "--gpu", "small", "--gpu", "nvidia", "--", "true")
        self.assertEqual(self.given(sent), {"JOB_GPU": "1002:15bf@0000:c8:00.0,10de:1e87@0000:66:00.0"})

    def test_an_exclusive_job_names_its_card_where_there_are_several(self):
        self.assertIn("big, small, 2080", self.refused("--on", "node=pair", "--exclusive", "--", "true"))
        for name in ("amd", "any", "1002"):
            self.assertIn("name the one", self.refused("--on", "node=pair", "--exclusive", "--gpu", name, "--", "true"))
        # Without the whole machine it holds one, which potluck picks.
        self.assertEqual(self.given(self.sent("--on", "node=pair", "--gpu", "amd", "--", "true")), {})
        # A card that no job may touch is none to choose from.
        self.assertEqual(self.given(self.sent("--on", "node=both", "--exclusive", "--", "true")),
                         {"JOB_GPU": "1002:744c@0000:03:00.0"})

    def test_a_card_that_no_job_may_touch_is_refused(self):
        for name in ("any", "nvidia", "stuck", "10de:2204", "10de:2204@0000:0a:00.0", "10DE:ffff"):
            for form in (["--gpu", name], [f"--gpu={name}"], ["--gpu", "big", "--gpu", name]):
                self.assertIn("land.never-gpu", self.refused("--on", "node=both", *form, "--", "true"))
        self.assertIn("after --", self.refused("--on", "node=both", "--gpu", "big", "recipe"))

    def covered(self, mount, *more):
        """What a job with the other card there does on a machine made up in files, where MOUNT stands in for
        mount, and unshare for one that only runs its command."""
        for name in ("etc", "usr", "egl", "dev/dri", "dev/nvidia-caps", "sys", "bin"):
            (self.root / name).mkdir(parents=True)
        for name in ("etc/nvidia_icd.json", "usr/nouveau_icd.x86_64.json", "usr/radeon_icd.x86_64.json",
                     "usr/lvp_icd.json", "usr/intel_icd.x86_64.json", "usr/intel_hasvk_icd.x86_64.json",
                     "egl/10_nvidia.json", "egl/50_mesa.json", "dev/nvidia0", "dev/nvidiactl",
                     "dev/nvidia-caps/nvidia-cap1", "dev/dri/card0"):
            (self.root / name).touch()
        for node, vendor in (("card1", "10de"), ("renderD128", "10de"), ("card2", "1002"), ("renderD129", "1002")):
            (self.root / f"dev/dri/{node}").write_text("a card")
            (self.root / f"sys/{node}/device").mkdir(parents=True)
            (self.root / f"sys/{node}/device/vendor").write_text(f"0x{vendor}\n")
        (self.root / "sys/card0/device").mkdir(parents=True)  # the firmware's framebuffer
        (self.root / "sys/card1-DP-1").mkdir()
        for name, text in (("mount", mount), ("unshare", 'while [ "${1#--}" != "$1" ]; do shift; done; exec "$@"')):
            (self.root / f"bin/{name}").write_text(f"#!/bin/sh\n{text}\n")
            (self.root / f"bin/{name}").chmod(0o755)
        sent = self.sent("--on", "node=both", *more, "--", "sh", "-c", 'env; echo "of=$1"', "sh", "two words")
        command = sent[sent.index("--") + 1:]
        for there, here in (("/sys/class/drm", "sys"), ("/dev/dri", "dev/dri"), ("/dev/nvidia", "dev/nvidia"),
                            ("/etc/vulkan/icd.d", "etc"), ("/usr/share/vulkan/icd.d", "usr"),
                            ("/usr/local/share/vulkan/icd.d", "none"), ("/usr/share/glvnd/egl_vendor.d", "egl"),
                            ("/etc/glvnd/egl_vendor.d", "none")):
            self.assertRegex(command[2], f"[ (=]{there}")
            command[2] = re.sub(f"([ (=]){there}", rf"\1{self.root}/{here}", command[2])
        ran = subprocess.run(command, capture_output=True, text=True,
                             env={**self.env, "PATH": f"{self.root}/bin:{self.env['PATH']}"})
        return ran, dict(line.split("=", 1) for line in ran.stdout.splitlines() if "=" in line)

    MOUNT = 'if [ "$1" = -t ]; then rm "$4"/*; else rm "$3" && ln -s "$2" "$3"; fi'

    def test_no_process_of_a_job_there_can_open_the_barred_card(self):
        ran, env = self.covered(self.MOUNT, "--gpu", "big")
        self.assertEqual((ran.returncode, ran.stderr, env["of"]), (0, "", "two words"))
        dev = self.root / "dev"
        for node in ("dri/card1", "dri/renderD128", "nvidia0", "nvidiactl"):
            self.assertTrue((dev / node).samefile("/dev/null"), node)
        self.assertEqual(list((dev / "nvidia-caps").iterdir()), [])
        for node in ("dri/card2", "dri/renderD129"):
            self.assertEqual((dev / node).read_text(), "a card")
        # Intel's Vulkan driver opens cards that are not Intel's.
        driver = f"{self.root}/usr/radeon_icd.x86_64.json"
        self.assertEqual((env["VK_DRIVER_FILES"], env["VK_ICD_FILENAMES"]), (driver, driver))
        self.assertEqual(env["__EGL_VENDOR_LIBRARY_FILENAMES"], f"{self.root}/egl/50_mesa.json")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")

    def test_a_job_with_the_machine_to_itself_is_covered_too(self):
        ran, _ = self.covered(self.MOUNT, "--exclusive")
        self.assertEqual(ran.returncode, 0)
        self.assertTrue((self.root / "dev/dri/renderD128").samefile("/dev/null"))

    def test_a_job_runs_nothing_where_the_card_stays_open(self):
        for mount in ("exit 1", "exit 0"):  # refused, or said to be done
            with self.subTest(mount):
                ran, env = self.covered(mount, "--gpu", "big")
                self.assertEqual((ran.returncode, env), (64, {}))
                self.assertIn("is not covered", ran.stderr)
            self.setUp()

    def on_windows(self, command, *hangs, before=(), log="", late="0"):
        """What a job with a card of a Windows machine does there, which COMMAND is, where Windows' reports and
        its System log are made up: BEFORE stands there as the job starts, and HANGS are a report each that the
        command itself has Windows make."""
        reports = self.root / "WER"
        for name in ("ReportArchive", "ReportQueue", *(f"ReportQueue/{name}" for name in before)):
            (reports / name).mkdir(parents=True, exist_ok=True)
        (self.root / "wevtutil.exe").write_text(f"#!/bin/sh\ncat <<'E'\n{log}\nE\n")
        (self.root / "wevtutil.exe").chmod(0o755)
        (self.root / "find").write_text("#!/bin/sh\necho 'FIND: Parameter format not correct' >&2\nexit 2\n")
        (self.root / "find").chmod(0o755)
        sent = self.sent("--on", "windows", "--gpu", "uhd", "--", "bash", "-c",
                         "".join(f'mkdir "$GPU_REPORTS/{name}"; ' for name in hangs) + command, "sh", "two words")
        self.assertEqual(sent[:6], ["--on", "windows", "--gpu", "uhd", "--env", "JOB_GPU=8086:3e9b@0000:00:02.0"])
        ran = subprocess.run(sent[sent.index("--") + 1:], capture_output=True, text=True, timeout=60,
                             env={**self.env, "GPU_REPORTS": str(reports), "GPU_LATE": late})
        return ran.returncode, ran.stdout

    def test_a_windows_job_with_a_card_ends_once_the_gpu_hung(self):
        """Runs hung the video engine once a round for half an hour, and their own check for a reset, which knew
        of event 4101 alone, let them go on (12-28)."""
        for name, event in (("ReportQueue/Kernel_141_d5a_1", "141"), ("ReportArchive/Kernel_117_9f0_2", "117")):
            with self.subTest(name):
                code, said = self.on_windows("echo begun; for i in {1..25}; do sleep 1; done; echo went on", name)
                self.assertEqual(code, 70, said)
                self.assertIn(f"THE GPU HUNG: a LiveKernelEvent {event} came", said)
                self.assertIn("begun", said)
                self.assertNotIn("went on", said)

    def test_a_windows_job_fails_for_a_hang_told_after_its_end(self):
        code, said = self.on_windows('(sleep 3; mkdir "$GPU_REPORTS/ReportQueue/Kernel_141_d5a_1") & exit 0', late="20")
        self.assertEqual(code, 70, said)
        self.assertIn("LiveKernelEvent 141", said)

    def test_a_windows_job_fails_for_a_reset_in_the_system_log(self):
        log = "Event[0]:\n  Log Name: System\n  Source: Display\n  Event ID: 4101\n  Level: Warning"
        code, said = self.on_windows("true", log=log)
        self.assertEqual(code, 70, said)
        self.assertIn("event 4101", said)

    def test_a_windows_job_without_a_hang_ends_as_its_command_does(self):
        # A hang of the job before it is told and is not this one's, nor is a report of something else.
        code, said = self.on_windows('echo "of=$1"; exit 3', "ReportQueue/Kernel_1cc_21d_1",
                                     before=["Kernel_141_d5a_1"])
        self.assertEqual(code, 3, said)
        self.assertIn("of=two words", said)
        if hasattr(os.stat(self.root), "st_birthtime"):  # find has no time of a file's making on every Linux
            self.assertIn("before this job (Kernel_141_d5a_1)", said)
        self.assertNotIn("THE GPU HUNG", said)

    def test_a_windows_job_is_watched_only_where_it_has_a_card(self):
        sent = self.sent("--on", "node=win", "--", "true")
        self.assertEqual(sent[-2:], ["--", "true"])
        self.assertIn("after --", self.refused("--on", "node=win", "--gpu", "uhd", "recipe"))


if __name__ == "__main__":
    unittest.main()
