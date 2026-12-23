#!/usr/bin/env python3
"""Tests os/check-boot.sh's waiter (the script's first python heredoc) with no VM: its stall
check, `stalled()`, its end, the guest's own power-off, `power_off()`, and what held one that
failed, `held_by()`:

    python3 -I os/check-boot-test.py

Each case runs the waiter's definitions without their side effects: its functions, and each
top-level assignment that uses none of them (no socket, no QEMU), on a clock of the test's own.
A stall case gives it an empty socket buffer and a serial log in a new directory that the case
writes as its times pass. A power-off case gives it the VM's serial console and QMP connection
as socket pairs, whose far ends the case's VM works at each of the waiter's sleeps. It prints a
line for each case and exits 1 where one fails.
"""
import ast
import json
import os
import re
import select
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
    """time for the waiter: monotonic() is what the case set, and sleep() moves it on, then lets
    the case's VM act (`then`)."""

    def __init__(self):
        self.now = 1000.0
        self.then = None

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.then:
            self.then(self.now)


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
    ns = {"json": json, "os": os, "re": re, "select": select, "socket": socket,
          "threading": threading, "sys": types.SimpleNamespace(argv=argv, exit=sys.exit),
          "time": clock}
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

POWEROFF = (b"exec sudo -n sh -c 'echo 1 > /proc/sys/kernel/sysrq; exec systemctl poweroff'\r")


class VM:
    """The VM's end of the waiter's serial console and QMP connection, worked at each of the
    waiter's sleeps. The guest's shell takes what the waiter types. QEMU sends an RTC_CHANGE event
    as the guest's shutdown starts, answers query-status with "running", and AFTER seconds after
    the guest's `systemctl poweroff` does what DOES says: "off", the guest's power-off (QMP's
    SHUTDOWN with the reason guest-shutdown, then QEMU's exit); "reboot", the guest's reboot,
    which -no-reboot turns into a SHUTDOWN with the reason guest-reset, then the exit; "ends",
    QEMU's exit with no event; "never", nothing, the guest running on; "sleeps", the guest's
    power-off, which QEMU's main loop sees only once a QMP command wakes it."""

    def __init__(self, does, after):
        self.serial, self.serial_vm = socket.socketpair()
        self.qmp, self.qmp_vm = socket.socketpair()
        self.serial_vm.setblocking(False)
        self.qmp_vm.setblocking(False)
        self.does, self.after = does, after
        self.typed, self.asked_at, self.ended = b"", None, False

    def recv(self, s):
        try:
            return s.recv(65536)
        except BlockingIOError:
            return b""

    def event(self, name, data=None):
        msg = {"timestamp": {"seconds": 0, "microseconds": 0}, "event": name}
        if data is not None:
            msg["data"] = data
        self.qmp_vm.sendall(json.dumps(msg).encode() + b"\r\n")

    def __call__(self, now):
        self.typed += self.recv(self.serial_vm)
        if self.ended:
            return
        for line in self.recv(self.qmp_vm).splitlines():
            if json.loads(line).get("execute") == "query-status":
                self.qmp_vm.sendall(b'{"return": {"status": "running", "running": true}}\r\n')
                if self.does == "sleeps":
                    self.does, self.after = "off", 0
        if self.asked_at is None and POWEROFF in self.typed:
            self.asked_at = now
            self.event("RTC_CHANGE", {"offset": 0, "qom-path": "/machine/unattached/device[0]"})
        if self.does in ("never", "sleeps") or self.asked_at is None:
            return
        if now - self.asked_at < self.after:
            return
        if self.does in ("off", "reboot"):
            self.event("SHUTDOWN", {"guest": True, "reason":
                                    "guest-shutdown" if self.does == "off" else "guest-reset"})
        self.qmp_vm.close()
        self.ended = True


def powers_off(does, after=9, entry=1):
    """power_off()'s answer, (passed, the words of its line), against a VM that DOES as VM says,
    AFTER seconds after the guest's shutdown; and whether the guest's shell got the shutdown."""
    with tempfile.TemporaryDirectory() as out:
        clock = Clock()
        vm = VM(does, after)
        clock.then = vm
        ns = load(out, entry, 0, clock)
        ns["serial"], ns["qmp_sock"] = vm.serial, vm.qmp
        got = ns["power_off"]()
        vm(clock.now)
        return got, POWEROFF in vm.typed


NEVER = "guest did not power off within 60 s of its shutdown (QMP status: running)"
POWEROFF_CASES = [
    ("the guest powers off 9 s after its shutdown: a pass",
     dict(does="off"), (True, "poweroff_s=9 shutdown=guest-shutdown")),
    ("the guest powers off 59 s after its shutdown: a pass",
     dict(does="off", after=59), (True, "poweroff_s=59 shutdown=guest-shutdown")),
    ("the guest never powers off: a failure naming the wait",
     dict(does="never"), (False, f"poweroff_s=none result=fail: {NEVER}; events: RTC_CHANGE")),
    ("the guest powers off 61 s after its shutdown: a failure naming the wait",
     dict(does="off", after=61),
     (False, f"poweroff_s=none result=fail: {NEVER}; events: RTC_CHANGE,"
             "SHUTDOWN 1 s after query-status")),
    ("the power-off shows only after a QMP command: a failure that says so",
     dict(does="sleeps"), (False, f"poweroff_s=none result=fail: {NEVER}; events: RTC_CHANGE,"
                                  "SHUTDOWN 0 s after query-status")),
    ("the guest reboots: a failure",
     dict(does="reboot"), (False, "poweroff_s=none result=fail: QEMU shut down 9 s after the"
                                  " guest's shutdown for guest-reset, not the guest's power-off")),
    ("QEMU ends with no SHUTDOWN: a failure",
     dict(does="ends"), (False, "poweroff_s=none result=fail: QEMU ended 9 s after the guest's"
                                " shutdown with no SHUTDOWN event")),
]

# SysRq t's lines as the live system's kernel, Linux 7.3, prints them: a program that waits, one that
# runs, a thread, the start of a stack, and a kernel thread, whose parent is process 2.
TASKS = """[  100.139011] sysrq: Show State
[  100.139102] task:kworker/0:1     state:I stack:0     pid:11    tgid:11    ppid:2      task_flags:0x4208060 flags:0x00080000
[  100.142789] task:bash            state:S stack:0     pid:1317  tgid:1317  ppid:1      task_flags:0x400000 flags:0x00080000
[  100.142791] Call Trace:
[  100.142964] task:plymouthd       state:R  running task     stack:0     pid:1347  tgid:1347  ppid:1      task_flags:0x400140 flags:0x00000000
[  100.143016] task:[pango] fontcon state:D stack:0     pid:1477  tgid:1347  ppid:1      task_flags:0x400040 flags:0x00080000
"""
HELD_CASES = [
    ("the kernel lists its tasks: the programs by state, no kernel thread",
     TASKS, "D [pango] fontcon(1477); R plymouthd(1347); S bash(1317)"),
    ("the kernel lists a task twice, for w and for t: named once",
     TASKS + TASKS, "D [pango] fontcon(1477); R plymouthd(1347); S bash(1317)"),
    ("the kernel answers nothing: said so", "\x1b[?2004h",
     "unknown: the guest's kernel answered no SysRq key"),
]


def held(text):
    with tempfile.TemporaryDirectory() as out:
        return load(out, 1, 0, Clock())["held_by"](text)


failed = 0
for title, args, want in CASES:
    got = answers(**args)
    ok = got == want
    failed += not ok
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {title}"
          + ("" if ok else f" (stalled() answered {got}, not {want})"))
for title, args, want in POWEROFF_CASES:
    try:
        got, typed = powers_off(**args)
    except Exception as e:  # noqa: BLE001 - a waiter without the power-off fails its cases
        got, typed = f"{type(e).__name__}: {e}", False
    ok = got == want and typed
    failed += not ok
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {title}"
          + ("" if ok else f" (power_off() answered {got!r}, not {want!r}"
                           f"{'' if typed else '; the guest got no shutdown'})"))
for title, text, want in HELD_CASES:
    got = held(text)
    failed += got != want
    print(f"check-boot-test: {'ok' if got == want else 'FAIL'}: {title}"
          + ("" if got == want else f" (held_by() answered {got!r}, not {want!r})"))
total = len(CASES) + len(POWEROFF_CASES) + len(HELD_CASES)
print(f"check-boot-test: {'FAIL' if failed else 'PASS'} ({total - failed} of {total} cases)")
sys.exit(1 if failed else 0)
