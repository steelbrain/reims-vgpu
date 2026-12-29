#!/usr/bin/env python3
"""Moves the pin of Rootstock's release (crates/reims-ctl/src/rootstock.rs) to its newest one.

  scripts/internal/rootstock_pin.py [--again] [TAG]

It takes the newest release of https://github.com/steelbrain/rootstock, or that of TAG, checks its
archive against the SHA256SUMS beside it, and the version of what its monitor shares with QEMU against
the one of vendor/qemu at HEAD, and writes the archive's address, its SHA-256 and that version into the
one file that names them. It commits nothing.

A release is pinned once a day at most: it refuses where the last commit that changed the pin is of
today, but with --again.

Exit: 0 moved, or at the newest already; 1 refused, the file as it was.
"""

import datetime
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

RELEASES = "https://api.github.com/repos/steelbrain/rootstock/releases"
PIN = "crates/reims-ctl/src/rootstock.rs"
HEADER = "accel/rootstock/monitor_abi.h"


class Refused(Exception):
    pass


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as answer:
        return answer.read()


def newest(releases, tag=None):
    """The archive's name and address, and SHA256SUMS' address, of the newest of `releases`, or of `tag`."""
    out = [r for r in releases if not r["draft"] and tag in (None, r["tag_name"])]
    for r in sorted(out, key=lambda r: r["published_at"], reverse=True):
        urls = {a["name"]: a["browser_download_url"] for a in r["assets"]}
        names = [n for n in urls if re.fullmatch(r"rootstock-.*-x86_64\.tar\.gz", n)]
        if len(names) == 1 and "SHA256SUMS" in urls:
            return names[0], urls[names[0]], urls["SHA256SUMS"]
    raise Refused(f"no release{f' {tag}' if tag else ''} has an archive for x86_64 and its SHA256SUMS")


def version_in(header):
    found = re.search(r"^#define MONITOR_VERSION (\d+)$", header, re.M)
    if not found:
        raise Refused("no MONITOR_VERSION in monitor_abi.h")
    return int(found[1])


def checked(name, archive, sums, qemu):
    """The SHA-256 of `archive`, called `name`, and its version, which has to be that of the header `qemu`."""
    sum_ = hashlib.sha256(archive).hexdigest()
    listed = dict(reversed(line.split(maxsplit=1)) for line in sums.splitlines() if line.strip())
    if listed.get(name) != sum_:
        raise Refused(f"{name} has the SHA-256 {sum_}, and SHA256SUMS says {listed.get(name)}")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        files = {m.name.partition("/")[2]: m for m in tar if m.isfile()}
        for want in ("monitor/monitor.bin", "include/monitor_abi.h", "LICENSE", "THIRD-PARTY.txt"):
            if want not in files:
                raise Refused(f"{name} has no {want}")
        abi = version_in(tar.extractfile(files["include/monitor_abi.h"]).read().decode())
    if abi != version_in(qemu):
        raise Refused(f"its monitor speaks version {abi}, and vendor/qemu version {version_in(qemu)}")
    return sum_, abi


def moved(text, url, sum_, abi):
    """The pin's file `text` with these in it."""
    for name, value in (("URL: &str", f'"{url}"'), ("SHA256: &str", f'"{sum_}"'), ("ABI: u32", str(abi))):
        text, n = re.subn(rf"(?m)^pub const {name} = .*;$", lambda _: f"pub const {name} = {value};", text)
        if n != 1:
            raise Refused(f"{PIN} names {name.partition(':')[0]} {n} times")
    return text


def main(args):
    again = "--again" in args
    tags = [a for a in args if a != "--again"]
    root = Path(git("rev-parse", "--show-toplevel").stdout.strip())
    pin = root / PIN
    last = git("log", "-1", "--format=%cs", "-G", "^pub const (URL|SHA256)", "--", PIN, cwd=root).stdout.strip()
    if last == datetime.date.today().isoformat() and not again:
        raise Refused("the pin moved today already (--again moves it once more)")
    at = git("rev-parse", "HEAD:vendor/qemu", cwd=root).stdout.strip()
    header = git("show", f"{at}:{HEADER}", cwd=root / "vendor/qemu")
    if header.returncode:
        raise Refused(f"vendor/qemu at {at} has no {HEADER}, or isn't checked out here")
    name, url, sums = newest(json.loads(fetch(RELEASES)), tags[0] if tags else None)
    sum_, abi = checked(name, fetch(url), fetch(sums).decode(), header.stdout)
    text = pin.read_text()
    now = moved(text, url, sum_, abi)
    if now == text:
        print(f"{name} is pinned already")
        return
    pin.write_text(now)
    print(f"{PIN} names {name} now, {sum_}, version {abi}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (Refused, OSError) as e:
        sys.exit(f"rootstock_pin: {e}")
