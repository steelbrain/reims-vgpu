#!/usr/bin/env python3
"""Holds a machine for one lane's measurement, so that no other job of ours starts beside it.

  scripts/internal/hold.py MACHINE LANE 90m      from now on, for 3h at most; again, it moves that lane's end
  scripts/internal/hold.py --end MACHINE LANE
  scripts/internal/hold.py                       says which holds there are

A hold is a value of land.hold in git's configuration of the checkout that this script lies in, which its
worktrees share: the machine, the lane and when it ends. Until then dispatch.sh sends that machine only the lane's
jobs, those with the label lane=LANE or lane=LANE-MORE, and land.py takes another machine or waits. A hold that
has ended counts for nothing, so one forgotten lets the machine go by itself.

It stops no job that is there already: the jobs that run or wait there and are not the lane's are listed as the hold
is set. Those of a landing's that wait there land.py takes back itself. It binds the jobs of this repository alone,
and of another's that go through this checkout's dispatch.sh: other projects know nothing of it.

`hold.py --against MACHINE LANE`, for the scripts beside it, says who else holds the machine, or nothing. And
`hold.py --timed MACHINE LANE PRIORITY KEY BESIDE` says which timed job of another lane, of any project, a job of
LANE would run beside there or start before, or nothing."""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOST = timedelta(hours=3)


def git(*words, cwd=HERE, check=True):
    # A hook of git's that calls this has GIT_DIR set to its own.
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")}
    return subprocess.run(["git", *words], cwd=cwd, env=env, check=check, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL).stdout


def potluck():
    return json.loads(subprocess.run(["potluck", "status", "--json"], check=True, stdout=subprocess.PIPE).stdout)


def holds(cwd=HERE):
    """[(the value, its machine, lane and end)] of the holds of the checkout CWD that have not ended. ValueError where
    one can't be read."""
    now, found = datetime.now().astimezone(), []
    for value in git("config", "--get-all", "land.hold", cwd=cwd, check=False).splitlines():
        try:
            machine, lane, end = value.split()
            end = datetime.fromisoformat(end).astimezone()
        except ValueError:
            raise ValueError(f"land.hold {value!r} is no machine, lane and end") from None
        # One written by hand holds no longer than one set here.
        if end - now > MOST:
            raise ValueError(f"land.hold {value!r} ends more than 3 hours from now")
        if end > now:
            found.append((value, machine, lane, end))
    return found


def is_of(lane, holder):
    """Whether a job labelled lane=LANE is one of HOLDER's."""
    return lane == holder or lane.startswith(f"{holder}-")


def against(machine, lane, cwd=HERE):
    """Who else holds MACHINE than LANE, as a sentence's beginning; None where nobody does. The first of two counts."""
    for _, held, holder, end in holds(cwd):
        if held.lower() == machine.lower():
            return None if is_of(lane, holder) else f"{held} is held by lane {holder} until {end:%H:%M}"
    return None


def is_at(job, machine, systems):
    """Whether JOB of potluck's status runs on MACHINE, whose systems those are, or waits for it."""
    spec = job["spec"]
    at = job.get("node") or spec["on"].get("node") or (spec.get("workspace") or "").rpartition("-w")[0]
    return at.lower() == machine.lower() or not at and bool(systems & set(spec["on"]))


def timed(status, machine, lane, priority, beside=""):
    """The job that measures time on MACHINE for another lane than LANE, of any project, as a sentence's beginning:
    one with the label timed=yes that runs there, or that waits there ahead of a job of PRIORITY sent now. None
    where STATUS, potluck's, has none but the job BESIDE."""
    systems = {n["facts"]["os"] for n in status["nodes"] if n["facts"]["node"].lower() == machine.lower()}
    for state in "running", "queued":
        for job in status[state]:
            labels, owner = job["spec"]["labels"], job["spec"]["labels"].get("lane", "")
            if labels.get("timed") != "yes" or job["id"] == beside or not is_at(job, machine, systems):
                continue
            if owner and is_of(lane, owner) or state == "queued" and job["spec"]["priority"] < priority:
                continue
            # One that has its machine and hasn't begun yet, as while its files go there, has no start.
            at = job["started_at"] if state == "running" else None
            since = datetime.fromtimestamp((job["submitted_at"] if at is None else at) / 1000)
            return (f"{machine} has job {job['id']} of {f'lane {owner}' if owner else 'no named lane'}, which measures time "
                    f"and {'runs' if state == 'running' else 'waits'} there since {since:%H:%M}")
    return None


def there(machine, lane):
    """(whether potluck has a machine of that name, a line for each job that runs or waits there and is not LANE's)."""
    said = potluck()
    systems = {n["facts"]["os"] for n in said["nodes"] if n["facts"]["node"].lower() == machine.lower()}
    lines = []
    for state, does in ("running", "runs"), ("queued", "waits"):
        for job in said[state]:
            labels = job["spec"]["labels"]
            if is_at(job, machine, systems) and not is_of(labels.get("lane", ""), lane):
                labels = " ".join(f"{k}={v}" for k, v in labels.items() if k != "sent-by")
                lines.append(f"  {job['id']} {does} there already ({labels or 'no label'})")
    return bool(systems), lines


def drop(value):
    git("config", "--fixed-value", "--unset-all", "land.hold", value)


def tidy():
    """Removes the holds that have ended."""
    lasting = [value for value, *_ in holds()]
    for value in dict.fromkeys(git("config", "--get-all", "land.hold", check=False).splitlines()):
        if value not in lasting:
            drop(value)


def main(words):
    match words:
        case []:
            for _, machine, lane, end in holds():
                print(f"{machine} is held by lane {lane} until {end:%H:%M}")
        case ["--against", machine, lane]:
            print(against(machine, lane) or "", end="")
        case ["--timed", machine, lane, priority, key, beside]:
            status = potluck()
            # A call that joins the job of its key sends none.
            joins = key and any(job["spec"].get("key") == key for job in status["running"] + status["queued"])
            print("" if joins else timed(status, machine, lane, int(priority), beside) or "", end="")
        case ["--end", machine, lane]:
            ended = [value for value, held, holder, _ in holds() if (held.lower(), holder) == (machine.lower(), lane)]
            for value in ended:
                drop(value)
            if not ended:
                sys.exit(f"hold: lane {lane} holds no {machine}")
        case [machine, lane, time] if not machine.startswith("-"):
            asked = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?", time)
            time = timedelta(hours=int(asked[1] or 0), minutes=int(asked[2] or 0)) if asked else timedelta()
            if not timedelta() < time <= MOST:
                sys.exit("hold: a hold's time is like 45m or 1h30m, 3h at most")
            if not re.fullmatch(r"\S+", lane) or not re.fullmatch(r"\S+", machine):
                sys.exit("hold: a machine and a lane are one word each")
            tidy()
            known, others = there(machine, lane)
            if not known:
                sys.exit(f"hold: potluck has no machine {machine}")
            before = [value for value, held, holder, _ in holds() if (held.lower(), holder) == (machine.lower(), lane)]
            end = datetime.now().astimezone() + time
            value = f"{machine} {lane} {end.isoformat(timespec='seconds')}"
            git("config", "--add", "land.hold", value)
            for old in before:
                if old != value:
                    drop(old)
            # Read back, as another lane may have set one meanwhile: the first counts.
            if other := against(machine, lane):
                drop(value)
                sys.exit(f"hold: {other}")
            print(f"{machine} is held by lane {lane} until {end:%H:%M}. `hold.py --end {machine} {lane}` ends it before")
            print("\n".join(others) if others else "  no other job runs or waits there")
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except ValueError as bad:
        sys.exit(f"hold: {bad}")
