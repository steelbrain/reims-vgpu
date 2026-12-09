#!/usr/bin/env python3
"""Tests os/check-boot.sh's stall check, `stalled()` in its waiter (the script's first python
heredoc), with no VM:

    python3 -I os/check-boot-test.py

Each case runs the waiter's definitions without their side effects: its functions, and each
top-level assignment that uses none of them (no socket, no QEMU), on a clock of the test's own,
with an empty socket buffer and a serial log in a new directory that the case writes as its
times pass. It prints a line for each case and exits 1 where one fails.
"""
import ast
import json
import os
import re
import socket
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))

# The serial console that a release's runner kept from a UEFI attempt that stalled in OVMF, all
# 290 bytes: OVMF's screen set-up, its lines for loading and starting the DVD's boot loader, and
# nothing after. OVMF wrote the two lines only once the check's last screendump woke the VM: it had
# stalled at the 73 bytes of its screen set-up (SET_UP), before them, as it did in the lab on the
# runner's QEMU and OVMF.
LOADING = (b"\x1b[2J\x1b[001;001H\x1b[=3h\x1b[2J\x1b[001;001H\x1b[2J\x1b[001;001H\x1b[8;042;160t"
           b"\x1b[2J\x1b[001;001H"
           b'BdsDxe: loading Boot0002 "UEFI QEMU DVD-ROM QM00005 " from PciRoot(0x0)/Pci(0x1F,0x2)'
           b"/Sata(0x2,0xFFFF,0x0)\r\n")
STARTING = (b'BdsDxe: starting Boot0002 "UEFI QEMU DVD-ROM QM00005 " from PciRoot(0x0)'
            b"/Pci(0x1F,0x2)/Sata(0x2,0xFFFF,0x0)\r\n")
STALLED = LOADING + STARTING
assert len(STALLED) == 290
SET_UP = LOADING[:LOADING.index(b"BdsDxe")]
assert len(SET_UP) == 73


class Clock:
    """time for the waiter: monotonic() is what the case set."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def waiter():
    text = open(os.path.join(HERE, "check-boot.sh")).read()
    return re.search(r"<<'PY'[^\n]*\n(.*?)\nPY\n", text, re.S).group(1)


def load(out, entry, restarts, clock):
    """The waiter's definitions, run in a namespace of their own, as entry ENTRY's waiter."""
    tree = ast.parse(waiter())
    skipped = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            body.append(node)
        elif isinstance(node, ast.Assign):
            used = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
            if used & skipped:
                # It calls one of the waiter's functions (a socket, QEMU), or uses what one gave.
                skipped |= {n.id for t in node.targets for n in ast.walk(t)
                            if isinstance(n, ast.Name)}
            else:
                body.append(node)
    argv = ["waiter", out, out, f"entry{entry}", str(entry), str(os.getpid()), str(restarts), "0"]
    ns = {"json": json, "os": os, "re": re, "socket": socket, "threading": threading,
          "sys": types.SimpleNamespace(argv=argv, exit=sys.exit), "time": clock}
    exec(compile(ast.Module(body=body, type_ignores=[]), "check-boot.sh's waiter", "exec"), ns)
    return ns


def answers(steps, entry=2, restarts=0):
    """stalled()'s answer at each step, (seconds from the waiter's start, bytes the VM wrote by
    then): the bytes go to QEMU's log of the serial console, and none to the waiter's socket."""
    with tempfile.TemporaryDirectory() as out:
        clock = Clock()
        start = clock.now
        log = os.path.join(out, f"entry{entry}.serial")
        open(log, "wb").close()
        ns = load(out, entry, restarts, clock)
        got = []
        for at, data in steps:
            clock.now = start + at
            with open(log, "ab") as f:
                f.write(data)
            got.append(bool(ns["stalled"]()))
        return got


CASES = [
    ("the log ends at OVMF's line for starting the boot loader, nothing for 60 s: a stall",
     dict(steps=[(1, STALLED), (30, b""), (60, b""), (62, b"")]), [False, False, False, True]),
    ("the log ends in OVMF's screen set-up, before any BdsDxe line, nothing for 60 s: a stall",
     dict(steps=[(1, SET_UP), (30, b""), (60, b""), (62, b"")]), [False, False, False, True]),
    ("the 60 s count from the log's last byte",
     dict(steps=[(1, LOADING), (30, STARTING), (61, b""), (91, b"")]), [False, False, False, True]),
    ("a byte after OVMF's line: no stall",
     dict(steps=[(1, STALLED + b"\r \r"), (120, b"")]), [False, False]),
    ("the entry's second attempt: no stall",
     dict(steps=[(1, STALLED), (120, b"")], restarts=1), [False, False]),
    ("the BIOS entry: no stall",
     dict(steps=[(1, STALLED), (120, b"")], entry=3), [False, False]),
]

failed = 0
for title, args, want in CASES:
    got = answers(**args)
    ok = got == want
    failed += not ok
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {title}"
          + ("" if ok else f" (stalled() answered {got}, not {want})"))
print(f"check-boot-test: {'FAIL' if failed else 'PASS'}"
      f" ({len(CASES) - failed} of {len(CASES)} cases)")
sys.exit(1 if failed else 0)
