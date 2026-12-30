#!/usr/bin/env python3
"""Removes what landings and lanes leave on this machine's disk, and says what is left of ours.

  scripts/internal/tidy_disk.py [--dry-run]

land.py runs it after each push. First keep_qemu.py keeps the commits of QEMU that a branch names and only a
lane's clone has. Then it removes, each by a path it has shown to be ours:
1. cargo's checkouts of metal2vulkan, one for each commit ever built. It keeps those that
   origin/development, a worktree of this repository or one of our potluck workspaces names in its
   Cargo.toml, the three newest, those of the last hour, and those a process has open or builds with. Cargo
   makes one again from its database, which stays, when a build asks for it.
2. our potluck workspaces on this machine whose hold is over and in which no job runs or waits. potluck keeps
   those until all workspaces here pass its budget, and the newest of each repository for good. Ours are those
   whose commit descends from this repository's first.
3. the worktrees and branches of land.py's landings that were killed before they removed them. A landing runs
   for as long as its lock is held, and one that a file came to in the last hour is left too.
   land.py's rules say which are its own: one that is on another branch, at another commit or changed, or in
   which a process works, stays.
4. the logs of the landings that ended three days ago, but of one that owes the Windows host's tests. Only
   files of the names that land.py gives go.

Then it prints what is ours, in GiB: the main checkout's target/, the other worktrees on the same disk,
cargo's checkouts of metal2vulkan with its database, our workspaces, kache's store, and the lanes' folders in
the scratch directory, which git's configuration names (`git config land.scratch DIRECTORY`). The line starts
with "DISK" where the sum without kache and the scratch directory passes 60 GiB, where less than 150 GiB is
free, where somebody's worktree stands in target/land, or where kache has a second store. kache's own limit, which its configuration sets, is for the files of
its store, and it lets them pass it by a tenth, and by what build folders still hold, before it removes any.
What was not measured in time is given as "?". Clones share their blocks on some file systems, so the figures
are the most that the folders can hold.

  --dry-run     say what it would remove, and remove nothing
"""

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import keep_qemu  # noqa: E402
import land  # noqa: E402

GIB = 1 << 30
OURS_AT_MOST, FREE_AT_LEAST = 60 * GIB, 150 * GIB
HOUR = 3600
NEWEST = 3
LOGS = 72 * HOUR  # how long an ended landing's logs stay
MEASURE = 15  # seconds for all the measures, which run together
PIN = re.compile(r'^metal2vulkan(?:-runtime)? *=.*\brev *= *"([0-9a-f]{40})"', re.M)
BUILDERS = ("cargo", "rustc", "rustdoc", "clippy", "rust-analy", "kache")


def run(*words, cwd=None, seconds=30):
    """What WORDS print, None where they fail, are missing or take longer than SECONDS."""
    try:
        r = subprocess.run(words, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=seconds,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def size(path, seconds=MEASURE, but=()):
    """The bytes of disk under PATH, None where that takes longer than SECONDS. What it shares by hard links with
    the paths BUT is left out: du counts a file once, and those come first. A file that goes meanwhile makes du
    fail, and its figure is good all the same."""
    try:
        r = subprocess.run(["du", "-sk", *map(str, but), str(path)], capture_output=True, text=True,
                           timeout=max(seconds, 0.1), stdin=subprocess.DEVNULL)
        return int(r.stdout.splitlines()[-1].split()[0]) * 1024
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def gib(n):
    return "?" if n is None else f"{n / GIB:.1f}"


def directory(path):
    """Whether PATH is a directory itself, and no link to one."""
    return path.is_dir() and not path.is_symlink()


def pins(text):
    return set(PIN.findall(text or ""))


def worktrees(main):
    """{path: its branch's full name, or None} of the repository's worktrees."""
    found, path = {}, None
    for line in land.git("worktree", "list", "--porcelain", cwd=main).splitlines():
        word, _, rest = line.partition(" ")
        if word == "worktree":
            path = rest
            found[path] = None
        elif word == "branch":
            found[path] = rest
    return found


# --------------------------------------------------------------------------------------------
# potluck's workspaces.

def workspaces(main):
    """Our workspaces on this machine, each potluck's record with `over`: its hold is over and no job needs it."""
    status = run("potluck", "status", "--json")
    if status is None:
        return []
    status = json.loads(status)
    wanted = {name for job in (*status.get("running", []), *status.get("queued", []))
              for name in (job.get("workspace"), (job.get("spec") or {}).get("workspace")) if name}
    first = land.git("rev-list", "--max-parents=0", "HEAD", cwd=main).split()[-1]
    found = []
    for w in status.get("workspaces", []):
        path = Path(w["path"])
        # Another machine's path is not here, and a workspace's directory has its name.
        if path.name != w["id"] or path.parent.name != "workspaces" or not directory(path):
            continue
        if run("git", "merge-base", "--is-ancestor", first, "HEAD", cwd=path) is None:
            continue
        over = (w["state"] in ("held", "idle") and w.get("held_until") is not None
                and w["held_until"] <= time.time() * 1000 and w.get("pending") == 0 and w["id"] not in wanted)
        found.append({**w, "over": over})
    return found


def release(w):
    """Whether potluck removed workspace W. One that a job came to meanwhile stays: potluck looks again."""
    return run("potluck", "release", w["id"], seconds=120) is not None


# --------------------------------------------------------------------------------------------
# cargo's checkouts.

def cargo_home():
    return Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")


def checkouts():
    """cargo's checkouts of metal2vulkan: git/checkouts/metal2vulkan-HASH/COMMIT, where git/db has the same
    metal2vulkan-HASH, which makes them again. One a removal left half done has `.going` after its name."""
    root = cargo_home() / "git/checkouts"
    if not directory(root):
        return []
    return [at for repo in sorted(root.iterdir())
            if re.fullmatch(r"metal2vulkan-[0-9a-f]{16}", repo.name) and directory(repo)
            and (cargo_home() / "git/db" / repo.name).is_dir()
            for at in sorted(repo.iterdir()) if re.fullmatch(r"[0-9a-f]{7,40}(\.going)?", at.name) and directory(at)]


def database(checkout):
    """cargo's database of CHECKOUT, whose objects the checkout has by hard links."""
    return cargo_home() / "git/db" / checkout.parent.name


def made(path):
    """When PATH was made, or last changed where the system does not say."""
    s = path.stat()
    return max(getattr(s, "st_birthtime", 0), s.st_mtime)


def in_use():
    """(the files that this user's processes have open, the commits that running builds name); None where that is
    not to be known."""
    try:
        listed = subprocess.run(["lsof", "-n", "-P", "-w", "-u", str(os.getuid()), "-F", "cfn"], capture_output=True,
                                text=True, errors="replace", timeout=30, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    files, builds, command, kind = set(), set(), "", ""
    for line in listed.splitlines():
        field, rest = line[:1], line[1:]
        if field == "c":
            command = rest
        elif field == "f":
            kind = rest
        elif field == "n" and rest.startswith("/"):
            files.add(rest)
            if kind == "cwd" and command.startswith(BUILDERS):
                builds.add(rest)
    if not files:
        return None
    named = set()
    for at in builds:
        for up in (Path(at), *Path(at).parents):
            with contextlib.suppress(OSError):
                named |= pins((up / "Cargo.toml").read_text(errors="replace"))
    return files, named


def named_by(main, trees, ours):
    """The metal2vulkan commits that origin/development, the worktrees TREES and the workspaces OURS name."""
    named = pins(land.git("show", "origin/development:Cargo.toml", cwd=main))
    heads = land.git("worktree", "list", "--porcelain", cwd=main)
    for head in set(re.findall(r"^HEAD ([0-9a-f]{40})$", heads, re.M)):
        named |= pins(run("git", "show", f"{head}:Cargo.toml", cwd=main))
    for tree in (*trees, *(w["path"] for w in ours)):
        with contextlib.suppress(OSError):
            named |= pins((Path(tree) / "Cargo.toml").read_text(errors="replace"))
    return named


def unneeded(found, named, used, now):
    """Those of the checkouts FOUND that nothing names or uses."""
    if used is None:
        return []
    files, building = used
    whole = [c for c in found if not c.name.endswith(".going")]
    newest = sorted(whole, key=made, reverse=True)[:NEWEST]

    def goes(c):
        if any(f == str(c) or f.startswith(f"{c}/") for f in files):
            return False
        if c not in whole:
            return True
        return c not in newest and now - made(c) > HOUR and not any(r.startswith(c.name) for r in named | building)
    return [c for c in found if goes(c)]


def remove_checkout(path):
    """Removes PATH, which first takes a name cargo does not look for: a build that wants it makes it whole."""
    if not path.name.endswith(".going"):
        going = path.with_name(path.name + ".going")
        if going.exists():
            shutil.rmtree(going)
        path.rename(going)
        path = going
    shutil.rmtree(path)


# --------------------------------------------------------------------------------------------
# land.py's landings.

def ended(main, trees, now):
    """The directories of landings that left their worktree or branch behind and run no more."""
    root = Path(main) / "target/land"
    if not directory(root):
        return []
    branches = set(land.git("for-each-ref", "--format=%(refname)", "refs/heads/steelbrain/landing-*", cwd=main).split())
    found = []
    for out in sorted(root.iterdir()):
        branch, tree = f"refs/heads/steelbrain/landing-{out.name}", out / "tree"
        if not re.fullmatch(r"[0-9a-f]{12}", out.name) or not directory(out):
            continue
        if not (tree.exists() or branch in branches or (out / "frozen").exists()):
            continue
        # A tree that land.py did not make is on no such branch, or is no worktree of ours.
        if tree.exists() and trees.get(str(tree)) != branch:
            continue
        if now - touched(out) > HOUR:
            found.append(out)
    return found


def touched(out):
    """When a file last came to the landing's directory OUT, or changed there."""
    return max(p.lstat().st_mtime for p in (out, *out.iterdir()))


def read(main, now):
    """The directories of landings that hold only logs, and old ones."""
    root = Path(main) / "target/land"
    return [out for out in (sorted(root.iterdir()) if directory(root) else [])
            if re.fullmatch(r"[0-9a-f]{12}", out.name) and directory(out)
            and not any((out / name).exists() for name in ("tree", "frozen", *(f"{run}-owed" for run in land.BEHIND))) and now - touched(out) > LOGS]


# What land.py leaves in a landing's directory: each file and folder of a leg after the tip it ran on.
LEFT = re.compile(r"[0-9a-f]{10,12}-(every-leg|(ctl-|tests-|lints|rustdoc|boot|video-|build\b|test\b).*)|published\.git"
                  r"|windows-tests\.log|tests-at-rest(\.log)?|"
                  + "|".join(map(re.escape, (*(f"{run}-explained" for run in land.BEHIND), land.MENDS))))


def remove_logs(out):
    """Whether no landing held OUT and it is gone. Where somebody else put something there, that stays."""
    with open(out / "lock", "a") as lock:
        if not land.taken(lock):
            return False
        for path in out.iterdir():
            if LEFT.fullmatch(path.name):
                shutil.rmtree(path) if directory(path) else path.unlink()
        if [path.name for path in out.iterdir()] == ["lock"]:
            (out / "lock").unlink()
            out.rmdir()
    return not out.exists()


def strangers(main, trees):
    """Those of the worktrees TREES that stand in target/land and are not land.py's."""
    root = Path(main) / "target/land"
    return [tree for tree, branch in trees.items() if root in Path(tree).parents
            and not (Path(tree).parent.parent == root and branch == f"refs/heads/steelbrain/landing-{Path(tree).parent.name}")]


def remove_landing(main, out):
    """Whether the landing OUT held nothing and its worktree and branch are gone."""
    with open(out / "lock", "a") as lock:
        if not land.taken(lock):
            return False
        return land.remove(main, out)


# --------------------------------------------------------------------------------------------
# What is left.

def kache_stores():
    """(kache's store, those of other systems' places that are here too)."""
    stores = [Path.home() / "Library/Caches/kache", Path.home() / ".cache/kache"]
    own, other = stores if sys.platform == "darwin" else reversed(stores)
    return own, [other] if other.is_dir() else []


def indexed(store):
    """The bytes of the files kache keeps in STORE/store, by the sum it holds against its limit, in its index; None
    where that does not say. Nothing is written, and no daemon started: with no journal beside it, no one has the
    index open, and it is read as a file that does not change, since SQLite would make a journal."""
    index = store / "index.db"
    how = "mode=ro" if index.with_name("index.db-wal").exists() else "mode=ro&immutable=1"
    try:
        with contextlib.closing(sqlite3.connect(f"{index.as_uri()}?{how}", uri=True, timeout=5)) as db:
            return db.execute("SELECT COALESCE(SUM(size), 0) FROM blobs").fetchone()[0]
    except sqlite3.Error:
        return None


def kache_limit():
    """The bytes that the machine's configuration has kache keep its files to, None where it sets no such size."""
    with contextlib.suppress(OSError):
        text = (Path.home() / ".config/kache/config.toml").read_text(errors="replace")
        found = re.search(r'^\s*local_max_size\s*=\s*"\s*([\d.]+)\s*([KMGT])(i?)B?\s*"', text, re.M | re.I)
        if found:
            number, unit, binary = found.groups()
            return int(float(number) * (1024 if binary else 1000) ** ("KMGT".index(unit.upper()) + 1))
    return None


def kache_sizes(store, left):
    """The bytes of the parts of kache's STORE, None for one that takes longer than the LEFT() seconds. Its files,
    most of it, are too many to walk each time, and its index has their sum."""
    files = indexed(store)
    if files is None:
        return [size(store, left())]
    sizes = [files]
    # The probes last: they are many files and few bytes.
    for path in sorted(store.iterdir(), key=lambda p: p.name == "probes"):
        with contextlib.suppress(OSError):
            if directory(path):
                sizes += [size(path, left())] if path.name != "store" else []
            else:
                sizes.append(path.lstat().st_blocks * 512)
    return sizes


def measure(main, trees, ours):
    """The line about what is ours here and how much is free."""
    device = os.stat(main).st_dev
    inside = os.path.join(main, "target") + os.sep

    def local(tree):
        with contextlib.suppress(OSError):
            return tree != main and not tree.startswith(inside) and os.stat(tree).st_dev == device
        return False

    end = time.monotonic() + MEASURE
    own, others = kache_stores()
    scratch = land.git("config", "--get", "land.scratch", cwd=main, check=False).stdout.strip()
    lanes = []
    if scratch:
        with contextlib.suppress(OSError):
            lanes = sorted(p for p in Path(scratch).expanduser().iterdir() if directory(p))
    with ThreadPoolExecutor(32) as pool:
        def ask(paths, but=lambda p: ()):
            return [pool.submit(lambda p=p: size(p, end - time.monotonic(), but(p))) for p in paths if Path(p).is_dir()]

        cargos = checkouts()
        parts = {"target": ask([Path(main) / "target"]), "worktrees": ask(filter(local, trees)),
                 "cargo's metal2vulkan": ask({database(c) for c in cargos}) + ask(cargos, lambda c: [database(c)])}
        stores = [pool.submit(kache_sizes, p, lambda: end - time.monotonic()) for p in (own, *others) if p.is_dir()]
        scratches = ask(lanes)
        parts = {name: [f.result() for f in asked] for name, asked in parts.items()}
        stores, scratches = [n for f in stores for n in f.result()], [f.result() for f in scratches]
    # The limit is for the files alone, not for the index and the directories beside them.
    limit, files = kache_limit(), indexed(own)
    files = "" if files is None else f" (files {gib(files)} of {gib(limit) if limit else 'no set limit'})"
    parts["workspaces"] = [w.get("size_bytes") for w in ours]
    total = sum(n or 0 for sizes in parts.values() for n in sizes)
    free = shutil.disk_usage(main).free

    def shown(sizes):
        if sizes and not any(sizes) and None in sizes:
            return "?"
        return gib(sum(n or 0 for n in sizes)) + ("+?" if None in sizes else "")

    text = (f"{shown([n for sizes in parts.values() for n in sizes])} GiB of ours ("
            + ", ".join(f"{name} {shown(sizes)}" for name, sizes in parts.items())
            + f"), kache {shown(stores)}{files}, {gib(free)} free")
    if lanes:
        known = sorted(((n, p.name) for n, p in zip(scratches, lanes) if n is not None), reverse=True)
        big = [f"{name} {gib(n)}" for n, name in known if n >= GIB]
        big += [f"{p.name} ?" for n, p in zip(scratches, lanes) if n is None]
        text += f"; scratch: {', '.join(big) or 'no lane holds 1 GiB'}"
    loud = [f"ours passes {OURS_AT_MOST // GIB} GiB"] if total > OURS_AT_MOST else []
    loud += [f"less than {FREE_AT_LEAST // GIB} GiB is free"] if free < FREE_AT_LEAST else []
    loud += [f"{tree} is in target/land, which is land.py's alone: move it with git worktree move"
             for tree in strangers(main, trees)]
    loud += [f"kache has a second store, {p}: a job named it (docs/development.md, \"Building through kache\")"
             for p in others]
    return f"DISK: {'; '.join(loud)}: {text}" if loud else f"disk: {text}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    dry = p.parse_args().dry_run
    main_checkout = land.checkout(land.git("rev-parse", "--show-toplevel"))
    (Path(main_checkout) / "target/land").mkdir(parents=True, exist_ok=True)
    with open(Path(main_checkout) / "target/land/tidy.lock", "w") as turn:
        if not land.taken(turn):
            land.say("disk: another call is at it")
            return 0
        tidy(main_checkout, dry)
    return 0


def tidy(main_checkout, dry):
    now, freed = time.time(), 0

    def take(what, bytes_, act):
        nonlocal freed
        try:
            gone = dry or act()
        except OSError as e:
            land.say(f"disk: {what} stays: {e}")
            return
        if gone is False:
            land.say(f"disk: {what} stays: in use, or its removal was refused")
            return
        freed += bytes_ or 0
        land.say(f"disk: {'would remove' if dry else 'removed'} {what}, {gib(bytes_)} GiB")

    try:
        keep_qemu.keep(main_checkout, [Path(w["path"]) / keep_qemu.QEMU for w in workspaces(main_checkout)], dry)
    except (OSError, subprocess.SubprocessError, SystemExit) as e:
        land.say(f"disk: nothing goes, as keep_qemu.py failed: {e}")
        return
    for out in ended(main_checkout, worktrees(main_checkout), now):
        if (out / "tree").exists():
            take(f"landing {out.name}'s worktree", size(out / "tree"),
                 lambda out=out: remove_landing(main_checkout, out))
        elif not dry:  # its branch and its mark are left, which are no size to speak of
            remove_landing(main_checkout, out)
    logs = read(main_checkout, now)
    if logs:
        take(f"the logs of {len(logs)} landings", sum(size(out) or 0 for out in logs),
             lambda: all([remove_logs(out) for out in logs]))
    over = [w for w in workspaces(main_checkout) if w["over"]]
    with ThreadPoolExecutor(8) as pool:  # potluck answers once a workspace's files are gone
        gone = {w["id"]: pool.submit(release, w) for w in over if not dry}
        for w in over:
            take(f"workspace {w['id']}", w.get("size_bytes"), lambda w=w: gone[w["id"]].result())
    ours, trees = workspaces(main_checkout), worktrees(main_checkout)
    used = in_use()
    named = named_by(main_checkout, trees, ours)
    if used is None or not named:
        land.say("disk: cargo's checkouts stay: "
                 + ("no Cargo.toml names metal2vulkan's commit" if used else "lsof does not say what is open"))
        used = None
    for at in unneeded(checkouts(), named, used, now):
        take(f"cargo's {at.parent.name}/{at.name}", size(at, but=[database(at)]), lambda at=at: remove_checkout(at))
    if freed:
        land.say(f"disk: {'would free' if dry else 'freed'} {gib(freed)} GiB at most")
    land.say(measure(main_checkout, trees, ours))


if __name__ == "__main__":
    sys.exit(main())
