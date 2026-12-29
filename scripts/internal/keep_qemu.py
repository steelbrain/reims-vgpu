#!/usr/bin/env python3
"""Keeps the commits of QEMU that this repository's branches name and no one else has.

  scripts/internal/keep_qemu.py [--dry-run] [--all] [CLONE...]

A branch holds only the number of its commit of vendor/qemu. A lane commits to QEMU in a clone of its own, and once
that clone goes, a commit that was not pushed is lost, while the branch still names it. For each local branch of the
main checkout, this fetches the commit it names into the main checkout's vendor/qemu, from the worktree or CLONE that
has it, under refs/kept/COMMIT, so that git's cleanup leaves it. What QEMU's origin has needs none of this. It pushes
nothing, checks nothing out, and removes nothing.

tidy_disk.py runs it before it removes anything, after each push. Run it by hand before a clone with commits of its
own goes, with that clone as CLONE where it is in no worktree of this repository.

It ends with 1 where a branch of the last day names a commit that none of them has: whoever made it still
knows where it is. Older ones are counted.

  --dry-run     say what it would keep, and keep nothing
  --all         name the older branches too
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import land  # noqa: E402

QEMU = "vendor/qemu"
DAY = 24 * 3600


def named(main):
    """{commit of QEMU: [(when the branch's last commit was made, the branch)]} of the local branches."""
    listed = land.git("for-each-ref", "--format=%(objectname) %(committerdate:unix) %(refname:short)", "refs/heads",
                      cwd=main)
    branches = [line.split(" ", 2) for line in listed.splitlines()]
    tips = sorted({tip for tip, _, _ in branches})

    def link(tip):
        words = land.git("ls-tree", tip, "--", QEMU, cwd=main).split()
        return words[2] if words and words[1] == "commit" else None

    with ThreadPoolExecutor(8) as pool:
        links = dict(zip(tips, pool.map(link, tips)))
    found = {}
    for tip, when, branch in branches:
        if links[tip]:
            found.setdefault(links[tip], []).append((int(when), branch))
    return found


def absent(repo, commits):
    """Those of COMMITS that REPO does not have, None where it is no repository of its own."""
    if not (Path(repo) / ".git").exists() and not (Path(repo) / "HEAD").exists():
        return None
    r = subprocess.run(["git", "cat-file", "--batch-check"], cwd=repo, capture_output=True, text=True,
                       input="".join(f"{c}^{{commit}}\n" for c in commits))
    if r.returncode != 0:
        return None
    return {line[:40] for line in r.stdout.splitlines() if line.endswith(" missing")}


def private(repo, commits):
    """Those of COMMITS, all in REPO, that neither its origin has nor a ref of refs/kept holds."""
    if not commits:
        return set()
    r = subprocess.run(["git", "rev-list", "--stdin"], cwd=repo, capture_output=True, text=True, check=True,
                       input="".join(f"{c}\n" for c in commits) + "--not\n--remotes=origin\n--glob=refs/kept/*\n")
    return set(r.stdout.split()) & set(commits)


def keep(main, clones=(), dry=False, everything=False):
    """Keeps them. The branches of the last day whose commit is nowhere, as {commit: [branch]}."""
    here, wanted = Path(main) / QEMU, named(main)
    lost = absent(here, wanted)
    if lost is None:
        land.say(f"qemu: {here} is no clone of QEMU, so nothing is kept there")
        return {}
    trees = [line[len("worktree "):] for line in land.git("worktree", "list", "--porcelain", cwd=main).splitlines()
             if line.startswith("worktree ")]
    kept = 0
    for commit in sorted(private(here, set(wanted) - lost)):
        kept += dry or land.git("update-ref", f"refs/kept/{commit}", commit, cwd=here, check=False).returncode == 0
    for place in (*(Path(t) / QEMU for t in trees[1:]), *map(Path, clones)):
        if not lost:
            break
        without = absent(place, lost)
        for commit in sorted(lost - without if without is not None else ()):
            if not dry:
                r = land.git("fetch", "-q", "--no-tags", str(place.resolve()), f"{commit}:refs/kept/{commit}",
                             cwd=here, check=False)
                if r.returncode != 0:
                    land.say(f"qemu: {commit[:12]} is in {place} alone, and did not come from it: {r.stderr.strip()}")
                    continue
            lost.discard(commit)
            kept += 1
    if kept:
        land.say(f"qemu: {'would keep' if dry else 'kept'} {kept} commits that branches name and QEMU's origin lacks")
    since = 0 if everything else time.time() - DAY
    late = {c: [branch for when, branch in wanted[c] if when >= since] for c in sorted(lost)}
    late = {c: branches for c, branches in late.items() if branches}
    for commit, branches in late.items():
        land.say(f"QEMU: no clone has {commit[:12]}, which {', '.join(branches)} "
                 f"name{'s' if len(branches) == 1 else ''}: fetch it into {here} from where it was made")
    if len(lost) > len(late):
        land.say(f"qemu: {len(lost) - len(late)} commits that only older branches name are in no clone")
    return late


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("clones", nargs="*", metavar="CLONE")
    a = p.parse_args()
    top = land.checkout(land.git("rev-parse", "--show-toplevel"))
    return 1 if keep(top, a.clones, a.dry_run, a.all) else 0


if __name__ == "__main__":
    sys.exit(main())
