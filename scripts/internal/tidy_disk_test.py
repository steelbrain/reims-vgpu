#!/usr/bin/env python3
"""tidy_disk.py on a repository, a home, a potluck and an lsof of the test's own: what goes, what stays, that a
dry run removes nothing, and when the last line is a loud one. xtask's tests run it."""

import contextlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("tidy_disk", HERE / "tidy_disk.py")
tidy_disk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tidy_disk)
land = tidy_disk.land

DAY = 24 * 3600
CARGO = "metal2vulkan-0123456789abcdef"


def commit(n):
    """A commit of metal2vulkan, whose checkout is named by its first seven digits."""
    return f"{n:07x}" + "0" * 33


def pinned(n):
    return f'[workspace.dependencies]\nmetal2vulkan = {{ git = "https://example.invalid/m", rev = "{commit(n)}" }}\n'


class Disk(unittest.TestCase):
    """A repository whose origin/development names commit 1 of metal2vulkan."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.ages, self.listed = {}, []
        self.home, self.main, self.potluck = self.root / "home", self.root / "main", self.root / "workspaces"
        for path in (self.home, self.main, self.potluck, self.root / "bin"):
            path.mkdir()
        git = {f"GIT_{who}_{what}": "test@example.invalid"
               for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")}
        path = f"{self.root}/bin{os.pathsep}{os.environ['PATH']}"
        env = mock.patch.dict(os.environ, {**git, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
                                           "HOME": str(self.home), "CARGO_HOME": str(self.home / ".cargo"),
                                           "PATH": path})
        env.start()
        self.addCleanup(env.stop)
        self.free = 500 << 30  # and not what the machine has
        disk = mock.patch.object(tidy_disk.shutil, "disk_usage", lambda _: mock.Mock(free=self.free))
        disk.start()
        self.addCleanup(disk.stop)
        self.repository(self.main, pinned(1))
        self.git("remote", "add", "origin", "https://example.invalid/r")
        self.git("update-ref", "refs/remotes/origin/development", "HEAD")
        self.program("potluck", f'echo "$*" >> "{self.root}/asked"; [ "$1" != status ] || cat "{self.root}/status"; '
                                f'[ "$1" != release ] || rm -r "{self.potluck}/$2"')
        self.program("lsof", f'cat "{self.root}/open"')
        self.open(("bash", "txt", "/bin/bash"))
        self.status()

    def git(self, *words, cwd=None):
        return subprocess.run(["git", *words], cwd=cwd or self.main, check=True, capture_output=True,
                              text=True).stdout.strip()

    def repository(self, at, cargo):
        at.mkdir(exist_ok=True)
        self.git("init", "-q", "-b", "development", cwd=at)
        (at / "Cargo.toml").write_text(cargo)
        (at / ".gitignore").write_text("target\n")
        self.git("add", "Cargo.toml", ".gitignore", cwd=at)
        self.git("commit", "-q", "-m", f"the first of {at.name}", cwd=at)

    def program(self, name, text):
        (self.root / "bin" / name).write_text(f"#!/bin/sh\n{text}\n")
        (self.root / "bin" / name).chmod(0o755)

    def open(self, *files):
        """lsof's answer: (command, descriptor, file) of each."""
        (self.root / "open").write_text("".join(f"p1\nc{c}\nf{f}\nn{n}\n" for c, f, n in files))

    def checkout(self, n, age=DAY, repo=CARGO):
        """cargo's checkout of commit N, made AGE seconds ago."""
        (self.home / ".cargo/git/db" / repo).mkdir(parents=True, exist_ok=True)
        at = self.home / ".cargo/git/checkouts" / repo / commit(n)[:7]
        (at / "src").mkdir(parents=True)
        (at / "src/lib.rs").write_text("// code\n")
        self.ages[at] = time.time() - age
        return at

    def workspace(self, name, over=True, ours=True, cargo=pinned(1), **fields):
        at = self.potluck / name
        if ours:
            self.git("clone", "-q", str(self.main), str(at))
            (at / "Cargo.toml").write_text(cargo)
        else:
            self.repository(at, "")
        now = time.time() * 1000
        self.listed.append({"id": name, "path": str(at), "state": "idle", "pending": 0, "size_bytes": 1 << 30,
                            "held_until": now - 1000 if over else now + 10**6, **fields})
        self.status()
        return at

    def status(self, **jobs):
        (self.root / "status").write_text(json.dumps({"running": [], "queued": [], **jobs, "workspaces": self.listed}))

    def landing(self, name, age=DAY, branch=None):
        out = self.main / "target/land" / name
        out.mkdir(parents=True)
        self.git("worktree", "add", "-q", "-b", branch or f"steelbrain/landing-{name}", str(out / "tree"))
        (out / "frozen").write_text(f"{'0' * 40} {self.git('rev-parse', 'HEAD')}\n")
        (out / f"{name}-lints-1.log").write_text("")
        for path in (*out.iterdir(), out):
            os.utime(path, (time.time() - age,) * 2)
        return out

    def tidy(self, *words):
        """What it printed."""
        said, at = io.StringIO(), os.getcwd()
        os.chdir(self.main)
        try:
            with mock.patch.object(sys, "argv", ["tidy_disk.py", *words]), contextlib.redirect_stdout(said), \
                    mock.patch.object(tidy_disk, "made", lambda path: self.ages[path]):
                self.assertEqual(tidy_disk.main(), 0)
        finally:
            os.chdir(at)
        return said.getvalue()


class Checkouts(Disk):
    def old(self):
        """Three newer checkouts than those a test is about, as the three newest stay whatever they are."""
        for n in (91, 92, 93):
            self.checkout(n, 2 * 3600)

    def test_what_nothing_names_goes_and_the_three_newest_stay(self):
        kept = [self.checkout(1), *(self.checkout(n, n * 7200) for n in (2, 3, 4))]
        gone = self.checkout(5, 5 * 7200)
        said = self.tidy()
        self.assertEqual(([p.exists() for p in kept], gone.exists()), ([True] * 4, False), said)
        self.assertEqual([p.name for p in gone.parent.iterdir() if "going" in p.name], [])

    def test_one_of_the_last_hour_stays(self):
        kept = [self.checkout(n, n * 60) for n in (2, 3, 4, 5, 6)]
        self.tidy()
        self.assertTrue(all(p.exists() for p in kept))

    def test_what_a_worktree_or_its_commit_or_a_workspace_names_stays(self):
        self.old()
        self.git("worktree", "add", "-q", "-b", "lane", str(self.root / "lane"))
        (self.root / "lane/Cargo.toml").write_text(pinned(2))
        self.git("commit", "-q", "-am", "a pin", cwd=self.root / "lane")
        (self.root / "lane/Cargo.toml").write_text(pinned(3))
        self.workspace("w1", over=False, cargo=pinned(4))
        kept, gone = [self.checkout(n) for n in (2, 3, 4)], self.checkout(5)
        self.tidy()
        self.assertEqual(([p.exists() for p in kept], gone.exists()), ([True] * 3, False))

    def test_what_a_process_has_open_or_a_build_elsewhere_names_stays(self):
        self.old()
        clone = self.root / "clone"
        (clone / "crates/a").mkdir(parents=True)
        (clone / "Cargo.toml").write_text(pinned(3))
        read, built, gone = (self.checkout(n) for n in (2, 3, 4))
        self.open(("rustc", "4", f"{read}/src/lib.rs"), ("cargo", "cwd", f"{clone}/crates/a"))
        self.tidy()
        self.assertEqual([p.exists() for p in (read, built, gone)], [True, True, False])

    def test_none_goes_where_it_is_not_known_what_is_open_or_named(self):
        self.old()
        kept = self.checkout(2)
        self.program("lsof", "exit 1")
        self.assertIn("lsof does not say", self.tidy())
        self.open(("bash", "txt", "/bin/bash"))
        self.program("lsof", f'cat "{self.root}/open"')
        self.git("commit", "-q", "--allow-empty", "-am", "x")
        with mock.patch.object(tidy_disk, "PIN", tidy_disk.re.compile("(no such line)")):
            self.assertIn("no Cargo.toml names", self.tidy())
        self.assertTrue(kept.exists())

    def test_other_projects_a_link_and_one_that_cargo_cannot_make_again_stay(self):
        self.old()
        kept = [self.checkout(2, repo="other-0123456789abcdef"), self.checkout(3, repo="metal2vulkan-fork"),
                self.checkout(4, repo="metal2vulkan-00000000000000aa")]
        (self.home / ".cargo/git/db/metal2vulkan-00000000000000aa").rmdir()
        outside = self.root / "outside"
        outside.mkdir()
        link = kept[0].parents[1] / CARGO / commit(5)[:7]
        link.symlink_to(outside)
        self.tidy()
        self.assertTrue(all(p.exists() for p in (*kept, link, outside)))

    def test_a_checkouts_size_is_what_its_removal_frees(self):
        self.old()
        at = self.checkout(2)
        objects = self.home / ".cargo/git/db" / CARGO / "pack"
        objects.write_bytes(os.urandom(8 << 20))
        os.link(objects, at / "pack")
        (at / "src/big").write_bytes(os.urandom(2 << 20))
        freed = tidy_disk.size(at, but=[tidy_disk.database(at)])
        self.assertTrue(2 << 20 <= freed < 3 << 20, freed)

    def test_what_an_ended_removal_left_goes(self):
        going = self.checkout(2, 60)
        going.rename(going.with_name(going.name + ".going"))
        self.tidy()
        self.assertEqual(list(going.parent.iterdir()), [])


class Workspaces(Disk):
    def asked(self):
        lines = (self.root / "asked").read_text().splitlines()
        return [line.split()[1] for line in lines if line.startswith("release")]

    def test_only_ours_whose_hold_is_over_and_that_no_job_needs_go(self):
        self.workspace("w1")
        self.workspace("w2", over=False)
        self.workspace("w3", ours=False)
        self.workspace("w4", pending=1)
        self.workspace("w5", state="running")
        self.workspace("w6")
        self.workspace("w7")
        self.listed.append({**self.listed[0], "id": "w8", "path": "/nowhere/workspaces/w8"})
        self.listed.append({**self.listed[0], "id": "w9"})  # its path is another's
        self.status(running=[{"workspace": "w6", "spec": {}}], queued=[{"spec": {"workspace": "w7"}}])
        said = self.tidy()
        self.assertEqual(self.asked(), ["w1"])
        self.assertIn("removed workspace w1, 1.0 GiB", said)

    def test_one_that_potluck_keeps_is_said(self):
        self.workspace("w1")
        self.program("potluck", f'[ "$1" = status ] && cat "{self.root}/status"')
        said = self.tidy()
        self.assertIn("workspace w1 stays", said)
        self.assertNotIn("freed", said)


class Landings(Disk):
    def branches(self):
        return self.git("for-each-ref", "--format=%(refname:short)", "refs/heads/steelbrain").split()

    def test_one_that_ended_loses_its_worktree_and_branch_and_keeps_its_logs(self):
        out = self.landing("0123456789ab")
        self.tidy()
        self.assertEqual((sorted(p.name for p in out.iterdir()), self.branches()), (["0123456789ab-lints-1.log", "lock"], []))

    def test_one_that_is_held_or_new_stays(self):
        held, new = self.landing("0123456789ab"), self.landing("0123456789ac", age=1800)
        lock = held / "lock"
        lock.touch()
        os.utime(lock, (time.time() - DAY,) * 2)
        os.utime(held, (time.time() - DAY,) * 2)
        self.addCleanup(lambda: [f.close() for f in land.HELD] and land.HELD.clear())
        land.hold(held)
        said = self.tidy()
        self.assertEqual([(p / "tree").exists() for p in (held, new)], [True, True])
        self.assertIn("landing 0123456789ab's worktree stays", said)

    def test_logs_go_after_three_days_but_those_of_one_that_owes_a_run(self):
        old, owing, held = (self.landing(f"0123456789a{n}", age=4 * DAY) for n in "bcd")
        new = self.landing("0123456789ae", age=2 * DAY)
        land.owe(owing, "tip", land.AT_REST)
        (old / "tests-at-rest").mkdir()
        (old / "tests-at-rest/1-1002-1900.log").write_text("the card's\n")
        lock = open(held / "lock", "a")
        self.addCleanup(lock.close)
        land.fcntl.flock(lock, land.fcntl.LOCK_SH)
        for out in (old, owing, held, new):
            self.git("worktree", "remove", "--force", str(out / "tree"))
            self.git("branch", "-q", "-D", f"steelbrain/landing-{out.name}")
            (out / "frozen").unlink()
            age = 2 * DAY if out == new else 4 * DAY
            for path in (*out.iterdir(), out):
                os.utime(path, (time.time() - age,) * 2)
        note = self.landing("0123456789af", age=4 * DAY)
        self.git("worktree", "remove", "--force", str(note / "tree"))
        (note / "frozen").unlink()
        (note / "notes.txt").write_text("a lane's\n")
        for path in (*note.iterdir(), note):
            os.utime(path, (time.time() - 4 * DAY,) * 2)
        self.git("branch", "-q", "-D", "steelbrain/landing-0123456789af")
        self.tidy()
        self.assertEqual([p.exists() for p in (old, owing, held, new)], [False, True, True, True])
        self.assertEqual(sorted(p.name for p in note.iterdir()), ["lock", "notes.txt"])

    def test_one_that_somebody_works_in_stays(self):
        """On a branch of theirs or none, at a commit of theirs, with their changes, or with their shell in it."""
        branch, detached, ahead, changed, new, entered, own = outs = [
            self.landing(f"0123456789a{n}") for n in "0123456"]
        self.git("checkout", "-q", "-b", "steelbrain/lane", cwd=branch / "tree")
        self.git("checkout", "-q", "--detach", cwd=detached / "tree")
        self.git("commit", "-q", "--allow-empty", "-m", "theirs", cwd=ahead / "tree")
        (changed / "tree/Cargo.toml").write_text("theirs\n")
        (new / "tree/new").write_text("theirs\n")
        shell = subprocess.Popen(["sleep", "60"], cwd=entered / "tree")
        self.addCleanup(shell.wait)
        self.addCleanup(shell.kill)
        lsof = tidy_disk.shutil.which("lsof", path=os.pathsep.join(os.environ["PATH"].split(os.pathsep)[1:]))
        if lsof:
            self.program("lsof", f'exec {lsof} "$@"')
        said = self.tidy()
        self.assertEqual([(out / "tree").exists() for out in outs], [True] * 6 + [False], said)
        self.assertIn(f"a process works in it: {shell.pid}", said)
        self.assertEqual(self.git("rev-parse", "--abbrev-ref", "HEAD", cwd=ahead / "tree"),
                         "steelbrain/landing-0123456789a2")

    def test_a_lanes_worktree_in_target_land_stays_and_is_told(self):
        kept = self.main / "target/land/lane"
        self.git("worktree", "add", "-q", "-b", "steelbrain/lane", str(kept))
        self.landing("0123456789ab", age=60)
        said = self.tidy()
        self.assertTrue(kept.exists())
        self.assertRegex(said, rf"DISK: {kept} is in target/land")
        self.assertNotIn("0123456789ab", said)
        r = subprocess.run(["bash", str(HERE / "new-worktree.sh"), str(kept.parent / "b"), "steelbrain/b"], cwd=self.main,
                           capture_output=True, text=True)
        self.assertEqual((r.returncode, (kept.parent / "b").exists()), (1, False))
        self.assertIn("land.py's alone", r.stderr)

    def test_a_worktree_that_land_did_not_make_stays(self):
        kept = [self.landing("own"), self.landing("0123456789ad", branch="steelbrain/own-2")]
        self.tidy()
        self.assertTrue(all((p / "tree").exists() for p in kept))


class Said(Disk):
    def last(self, *words):
        return self.tidy(*words).splitlines()[-1]

    def test_a_dry_run_names_all_and_removes_nothing(self):
        out, at = self.landing("0123456789ab"), self.workspace("w1")
        for n in (91, 92, 93):
            self.checkout(n, 2 * 3600)
        old = self.checkout(2)
        said = self.tidy("--dry-run")
        self.assertTrue((out / "tree").exists() and at.exists() and old.exists())
        for what in ("landing 0123456789ab's worktree", "workspace w1", f"cargo's {CARGO}/{commit(2)[:7]}"):
            self.assertIn(f"would remove {what}", said)

    def test_the_line_is_loud_past_60_gib_of_ours_or_under_150_free(self):
        self.free = 150 << 30
        self.assertRegex(self.last(), r"^\S+ disk: .*, 150\.0 free$")
        self.workspace("w1", over=False, size_bytes=61 << 30)
        self.assertRegex(self.last(), r"^\S+ DISK: ours passes 60 GiB: 61\.\d GiB of ours")
        self.listed.clear()
        self.status()
        self.free = 149 << 30
        self.assertRegex(self.last(), r"^\S+ DISK: less than 150 GiB is free: ")

    def test_kaches_store_is_apart_and_a_second_one_is_loud(self):
        own, others = tidy_disk.kache_stores()
        self.assertEqual(others, [])
        own.mkdir(parents=True)
        with mock.patch.object(tidy_disk, "size", lambda path, *_: (70 << 30) if path == own else 0):
            self.assertRegex(self.last(), r"^\S+ disk: 0\.0 GiB of ours .*, kache 70\.0,")
        for place in (".cache/kache", "Library/Caches/kache"):
            (self.home / place).mkdir(parents=True, exist_ok=True)
        self.assertIn("DISK: kache has a second store, ", self.last())

    def index(self, sizes):
        """kache's store with an index of files of SIZES, and a journal, as while its daemon runs."""
        own, _ = tidy_disk.kache_stores()
        (own / "store").mkdir(parents=True)
        db = sqlite3.connect(own / "index.db")
        self.addCleanup(db.close)
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("CREATE TABLE blobs (hash TEXT PRIMARY KEY, size INTEGER NOT NULL)")
        db.executemany("INSERT INTO blobs VALUES (?, ?)", enumerate(sizes))
        db.commit()
        return own, db

    def test_kaches_files_are_summed_by_its_index_and_not_walked(self):
        own, _ = self.index([40 << 30, 45 << 30])
        for part in ("incremental-seeds", "probes"):
            (own / part).mkdir()
        walked = []

        def size(path, *_, **__):
            walked.append(Path(path))
            return {"incremental-seeds": 8 << 30, "probes": None}.get(Path(path).name, 0)

        with mock.patch.object(tidy_disk, "size", size):
            self.assertIn(", kache 93.0+? (files 85.0 of no set limit), ", self.last())
        self.assertEqual([p.name for p in walked if own in (p, *p.parents)], ["incremental-seeds", "probes"])

    def test_the_limit_of_kaches_files_is_beside_them(self):
        self.index([85 << 30])
        config = self.home / ".config/kache/config.toml"
        config.parent.mkdir(parents=True)
        for line, limit in (('local_max_size = "80GiB"', "80.0"), ('  local_max_size="1.5 TiB" # x', "1536.0"),
                            ('local_max_size = "100GB"', "93.1"), ('# local_max_size = "80GiB"', "no set limit"),
                            ('event_log_max_size = "1GiB"', "no set limit")):
            config.write_text(f"[cache]\n{line}\n")
            self.assertIn(f" (files 85.0 of {limit}), ", self.last())

    def test_the_index_is_left_as_it_is(self):
        own, db = self.index([3 << 30])
        self.assertEqual(tidy_disk.indexed(own), 3 << 30)

        def files():
            # Not the shared memory's time: a reader marks its place there.
            return {p.name: p.name.endswith("-shm") or (p.stat().st_mtime_ns, p.stat().st_size) for p in own.iterdir()}

        db.close()
        # As with no daemon. A close ends the journal, but macOS's own SQLite keeps the journal's files, so the index is
        # read with what the close left beside it, and then with nothing.
        for journal in ("index.db-wal", "index.db-shm"), ():
            before = files()
            self.assertEqual(tidy_disk.indexed(own), 3 << 30)
            self.assertEqual(files(), before)
            for name in journal:
                (own / name).unlink(missing_ok=True)
        self.assertEqual(sorted(before), ["index.db", "store"])

    def test_a_store_whose_index_does_not_say_is_walked(self):
        own, _ = tidy_disk.kache_stores()
        own.mkdir(parents=True)
        self.assertIsNone(tidy_disk.indexed(own))
        (own / "index.db").write_text("no database")
        with mock.patch.object(tidy_disk, "size", lambda path, *_, **__: (2 << 30) if path == own else 0):
            self.assertIn(", kache 2.0, ", self.last())

    def test_the_scratch_directorys_lanes_are_named_by_size(self):
        for lane in ("a", "b", "c"):
            (self.root / "scratch" / lane).mkdir(parents=True)
        self.git("config", "land.scratch", str(self.root / "scratch"))
        sizes = {"a": 3 << 30, "b": 1 << 20, "c": None}
        with mock.patch.object(tidy_disk, "size", lambda path, *_: sizes.get(Path(path).name, 0)):
            self.assertTrue(self.last().endswith("; scratch: a 3.0, c ?"))


if __name__ == "__main__":
    unittest.main()
