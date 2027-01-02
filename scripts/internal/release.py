#!/usr/bin/env python3
"""Ends the holds of potluck workspaces and removes them, but for the Windows machine's kept build.

  scripts/internal/release.py WORKSPACE...

Each Windows build starts from a copy of that one (mini-base.sh), which is a workspace like any other, held after a
run of windows-tests.sh that looks like any other too: removed, the next build there starts from nothing. That
script writes its name to land.windows-base in git's configuration, which the checkout's worktrees share, as a run
publishes one. potluck ends the hold by itself once another is published.

It exits with 0 once each workspace is released, and with 1 where it refused one or potluck didn't release it."""

import re
import subprocess
import sys
from pathlib import Path


def base():
    """The name of the kept build's workspace, or "" where none is known."""
    return subprocess.run(["git", "config", "--get", "land.windows-base"], cwd=Path(__file__).resolve().parent,
                          capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()


def main(workspaces):
    kept, code = base(), 0
    for workspace in workspaces:
        if workspace == kept:
            print(f"release: refused: {workspace} is the build that the Windows machine's next ones start from "
                  "(land.windows-base)", file=sys.stderr)
            code = 1
        elif (said := subprocess.run(["potluck", "release", workspace], capture_output=True, text=True,
                                     stdin=subprocess.DEVNULL)).returncode:
            print(f"release: {workspace}: {(said.stderr or said.stdout).strip()}", file=sys.stderr)
            code = 1
        else:
            print(f"release: {workspace} is released")
    return code


if __name__ == "__main__":
    words = sys.argv[1:]
    sys.exit(main(words) if words and all(re.fullmatch(r"\w[\w.-]*", word) for word in words) else __doc__)
