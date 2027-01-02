#!/usr/bin/env python3
"""Cancels potluck jobs of one lane, and refuses any other's.

  scripts/internal/cancel.py LANE JOB...
  scripts/internal/cancel.py LANE --sent FILE...    the jobs that the dispatches sent whose output the FILEs are

`potluck cancel` ends whatever job it is given, another lane's and another project's among them. This one looks up
each job in potluck's status first, and cancels it only where its label lane= is LANE or LANE-MORE, as dispatch.sh's
callers give it. LANE is the caller's own. JOB is a job's id, or the number it ends in where no other live job's does.

Take a job's id from potluck's own answer, the field "job" of `dispatch.sh --json`, never from other text: a refusal
of dispatch.sh's names the job of another lane that is in the way. --sent reads that field alone.

It exits with 0 once each job is cancelled or was over, with 1 where it refused one or potluck didn't cancel it, and
with 2, having cancelled none, where potluck's status can't be read."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path


def sent(text):
    """The ids of the jobs that potluck says in TEXT, dispatches' output, it took."""
    return list(dict.fromkeys(re.findall(r'"job": ?"([\w-]+)"', text)))


def lanes():
    """{the id of each job that runs or waits: its label lane=, or ""}; None where potluck doesn't say."""
    for wait in 1, 2, 0:  # its daemon may be starting again
        said = subprocess.run(["potluck", "status", "--json"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            status = json.loads(said.stdout)
            return {job["id"]: (job["spec"].get("labels") or {}).get("lane", "")
                    for job in status["running"] + status["queued"]}
        except (ValueError, KeyError, TypeError):
            time.sleep(wait)
    return None


def named(job, live):
    """The ids of the LIVE jobs that JOB names: its own, or, as a number, each that ends in it."""
    return [job] if job in live else [one for one in live if job.isdecimal() and one.endswith(f"-{job}")]


def main(lane, jobs):
    live, code = lanes(), 0
    if live is None:
        print("cancel: potluck's status can't be read: nothing is cancelled", file=sys.stderr)
        return 2
    for said in jobs:
        if len(ids := named(said, live)) > 1:
            print(f"cancel: refused: {said} is the number of {' and of '.join(ids)}", file=sys.stderr)
            code = 1
            continue
        if not ids:
            print(f"cancel: {said} neither runs nor waits")
            continue
        job, owner = ids[0], live[ids[0]]
        if owner != lane and not owner.startswith(f"{lane}-"):
            print(f"cancel: refused: {job} is {f'of lane {owner}' if owner else 'of no named lane'}, not of {lane}",
                  file=sys.stderr)
            code = 1
        elif (ran := subprocess.run(["potluck", "cancel", job], capture_output=True, text=True,
                                    stdin=subprocess.DEVNULL)).returncode:
            print(f"cancel: {job}: {(ran.stderr or ran.stdout).strip()}", file=sys.stderr)
            code = 1
        else:
            print(f"cancel: {job} is cancelled")
    return code


if __name__ == "__main__":
    words = sys.argv[1:]
    lane, jobs = (words[0], words[1:]) if words else ("", [])
    if jobs[:1] == ["--sent"] and jobs[1:] and re.fullmatch(r"\w[\w.-]*", lane):
        sys.exit(main(lane, [job for file in jobs[1:] for job in sent(Path(file).read_text(errors="replace"))]))
    if jobs and all(re.fullmatch(r"\w[\w.-]*", word) for word in words):
        sys.exit(main(lane, jobs))
    sys.exit(__doc__)
