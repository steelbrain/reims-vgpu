#!/usr/bin/env python3
"""dispatch.sh: which jobs it refuses, and the cards and drivers that a job it sends is shown. A stand-in for
potluck notes what it was given. xtask's tests run it."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
NONE = "/nonexistent/this-job-asked-for-no-gpu.json"
NODES = [{"facts": {"node": "both", "os": "linux", "gpus": [
    {"alias": "big", "id": "1002:744c@0000:03:00.0", "vendor": "1002"},
    {"alias": "stuck", "id": "10de:2204@0000:0a:00.0", "vendor": "10de"}]}},
    {"facts": {"node": "plain", "os": "linux", "gpus": [
        {"alias": "stuck", "id": "10de:1e87@0000:66:00.0", "vendor": "10de"}]}}]
POTLUCK = """#!/bin/sh
[ "$1" = nodes ] && { cat "$SAID/nodes"; exit; }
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
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"):
            self.env.pop(name, None)
        self.git("init", "-q")
        self.git("config", "--add", "land.never", "theirs")
        self.git("config", "--add", "land.never-gpu", "Both 10DE")

    def git(self, *words):
        subprocess.run(["git", *words], cwd=self.root, env=self.env, check=True)

    def call(self, *words):
        """(the exit code, the words potluck was given or None, what was said)."""
        sent = self.root / "sent"
        sent.unlink(missing_ok=True)
        ran = subprocess.run([HERE / "dispatch.sh", *words], cwd=self.root, env=self.env, capture_output=True, text=True)
        return ran.returncode, sent.read_text().split("\0")[:-1] if sent.exists() else None, ran.stderr

    def sent(self, *words):
        code, sent, said = self.call(*words)
        self.assertEqual((code, said), (0, ""))
        self.assertEqual(sent[0], "dispatch")
        return sent[1:]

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

    def test_a_job_with_a_card_is_sent_as_it_is(self):
        for asked in (["--gpu", "stuck"], ["--gpu=10de:1e87"], ["--exclusive"]):
            words = ["--on", "node=plain", *asked, "--", "true"]
            self.assertEqual(self.sent(*words), words)

    def test_a_card_that_no_job_may_touch_is_refused(self):
        for name in ("any", "nvidia", "stuck", "10de:2204", "10de:2204@0000:0a:00.0", "10DE:ffff"):
            for form in (["--gpu", name], [f"--gpu={name}"], ["--gpu", "big", "--gpu", name]):
                self.assertIn("land.never-gpu", self.refused("--on", "node=both", *form, "--", "true"))
        self.assertIn("after --", self.refused("--on", "node=both", "--gpu", "big", "recipe"))

    def test_the_other_card_there_shows_no_driver_of_it(self):
        for name in ("etc", "usr", "egl"):
            (self.root / name).mkdir()
        for name in ("etc/nvidia_icd.json", "usr/nouveau_icd.x86_64.json", "usr/radeon_icd.x86_64.json",
                     "usr/lvp_icd.json", "egl/10_nvidia.json", "egl/50_mesa.json"):
            (self.root / name).touch()
        for asked in (["--gpu", "big"], ["--gpu", "1002:744c"], ["--exclusive"]):
            sent = self.sent("--on", "node=both", *asked, "--", "sh", "-c", 'env; echo "of=$1"', "sh", "two words")
            command = sent[sent.index("--") + 1:]
            for there, here in (("/etc/vulkan/icd.d", "etc"), ("/usr/share/vulkan/icd.d", "usr"),
                                ("/usr/share/glvnd/egl_vendor.d", "egl"), ("/usr/local/share/vulkan/icd.d", "none"),
                                ("/etc/glvnd/egl_vendor.d", "none")):
                self.assertIn(f" {there}/", command[2].replace("$(shown ", "$(shown  "))
                command[2] = command[2].replace(f" {there}/", f" {self.root}/{here}/")
            env = dict(line.split("=", 1) for line in
                       subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines() if "=" in line)
            drivers = f"{self.root}/usr/lvp_icd.json:{self.root}/usr/radeon_icd.x86_64.json"
            self.assertEqual((env["VK_DRIVER_FILES"], env["VK_ICD_FILENAMES"]), (drivers, drivers))
            self.assertEqual(env["__EGL_VENDOR_LIBRARY_FILENAMES"], f"{self.root}/egl/50_mesa.json")
            self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["of"]), ("-1", "two words"))


if __name__ == "__main__":
    unittest.main()
