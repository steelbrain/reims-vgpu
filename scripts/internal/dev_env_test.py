#!/usr/bin/env python3
"""dev-env.sh's kache: the store and the configuration that a build finds where its job has a home or cache
directories of its own. xtask's tests run it."""

import os
import pwd
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path(pwd.getpwuid(os.getuid()).pw_dir) if sys.platform != "win32" else None
PLACE = {"darwin": "Library/Caches/kache", "linux": ".cache/kache"}.get(sys.platform)


@unittest.skipIf(PLACE is None or not HOME.is_dir(), "kache's store follows no home here")
class Store(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "bin").mkdir()
        (self.root / "bin/kache").write_text("#!/bin/sh\n")
        (self.root / "bin/kache").chmod(0o755)

    def sourced(self, after="", kache=True, **variables):
        """[the store, the configuration] of a build in a shell with VARIABLES that sources dev-env.sh and then
        runs AFTER."""
        path = f"{self.root}/bin:/usr/bin:/bin" if kache else "/usr/bin:/bin"
        out = subprocess.run(["bash", "-c", f'. "{HERE}/dev-env.sh"; {after}\n'
                              'echo "${KACHE_CACHE_DIR:-}"; echo "${KACHE_CONFIG:-}"; echo "${_home:-}${_store:-}"'],
                             env={"PATH": path, "HOME": str(HOME), **variables}, cwd=HERE, check=True,
                             capture_output=True, text=True).stdout.splitlines()
        self.assertEqual(out[2], "", "it leaves no variable of its own")
        return out[:2]

    def test_a_job_with_a_home_of_its_own_keeps_the_accounts_store(self):
        ours = self.sourced()
        self.assertEqual(ours[0], str(HOME / PLACE))
        own = str(self.root / "home")
        self.assertEqual(self.sourced(HOME=own), ours)
        self.assertEqual(self.sourced(HOME=own, XDG_CACHE_HOME=f"{own}/c", XDG_CONFIG_HOME=f"{own}/f"), ours)
        self.assertEqual(self.sourced(after=f"export HOME={own} XDG_CACHE_HOME={own}/c"), ours)

    def test_the_configuration_is_the_accounts_where_it_has_one(self):
        config = HOME / ".config/kache/config.toml"
        self.assertEqual(self.sourced(HOME=str(self.root))[1], str(config) if config.is_file() else "")

    def test_a_store_that_the_shell_names_is_taken(self):
        self.assertEqual(self.sourced(KACHE_CACHE_DIR="/elsewhere", KACHE_CONFIG="/a.toml"), ["/elsewhere", "/a.toml"])

    @unittest.skipIf(sys.platform == "darwin", "kache reads no XDG_CACHE_HOME on a Mac")
    def test_a_store_in_the_users_own_cache_directory_is_taken(self):
        (self.root / "cache/kache").mkdir(parents=True)
        self.assertEqual(self.sourced(XDG_CACHE_HOME=f"{self.root}/cache")[0], f"{self.root}/cache/kache")

    def test_no_directory_is_shared_where_cargo_only_checks(self):
        (self.root / "bin/cargo").write_text('#!/bin/sh\necho "${KACHE_BUILD_SCRIPT_HERMETIC:-none} $*"\n')
        (self.root / "bin/cargo").chmod(0o755)
        shares = {"clippy --workspace": "0", "+nightly clippy": "0", "-q check -p a": "0", "doc --no-deps": "0",
                  "nextest run -p check": "1", "build": "1", "xtask check": "1", "--version": "1"}
        run = "; ".join(f"cargo {words}" for words in shares)
        for kache, wanted in ((True, shares), (False, dict.fromkeys(shares, "none"))):
            if not kache:
                (self.root / "bin/kache").unlink()
            out = subprocess.run(["bash", "-euc", f'. "{HERE}/dev-env.sh"; {run}; echo "${{_word:-}}"'], cwd=HERE,
                                 env={"PATH": f"{self.root}/bin:/usr/bin:/bin", "HOME": str(HOME)}, check=True,
                                 capture_output=True, text=True).stdout.splitlines()
            self.assertEqual(out, [f"{shared} {words}" for words, shared in wanted.items()] + [""])

    def test_without_kache_nothing_is_named(self):
        if any(Path(p, "kache").exists() for p in ("/usr/bin", "/bin")):
            self.skipTest("kache is installed for every user")
        self.assertEqual(self.sourced(kache=False), ["", ""])


if __name__ == "__main__":
    unittest.main()
