#!/usr/bin/env python3
"""Tests the end of firmware/ambrosia/check-boot.sh, the guest's own power-off, with no VM:

    python3 -I firmware/ambrosia/check-boot-test.py

Each case runs the script's `poweroff_guest` function in bash, as the script defines it, against
a QMP server of the test's own on a socket in a new directory, which acts as QEMU does for a guest
that powers off, reboots, never powers off, or whose QEMU ends. The guest's shutdown is a command
that marks a file, which the server reads as the guest's shutdown starting. It also checks that
the script's end runs the power-off before it stops QEMU. It prints a line for each case and exits
1 where one fails.
"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "check-boot.sh")
BASH = "/bin/bash"  # the script's own, bash 3.2 on macOS
BOUND = 2  # the cases' bound in seconds, in place of the script's 60 (300 under TCG)


def function(text):
    """poweroff_guest's definition in check-boot.sh, or None."""
    m = re.search(r"^poweroff_guest\(\) \{\n.*?^\}\n", text, re.S | re.M)
    return m.group(0) if m else None


class QEMU(threading.Thread):
    """QMP's server on PATH, for one connection: the greeting, an answer to qmp_capabilities and to
    query-status ("running"), and an RTC_CHANGE event as the guest's shutdown starts (the file
    ASKED appears). AFTER seconds after that it does what DOES says: "off", the guest's power-off
    (SHUTDOWN with the reason guest-shutdown, then QEMU's exit); "reboot", a RESET with the reason
    guest-reset, the guest running on; "ends", QEMU's exit with no event; "never", nothing. A
    connection made after the shutdown started finds QEMU gone, as the event would have gone to no
    client."""

    def __init__(self, path, asked, does, after):
        super().__init__(daemon=True)
        self.asked, self.does, self.after = asked, does, after
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(path)
        self.server.listen(1)
        self.negotiated = False

    def send(self, c, msg):
        c.sendall(json.dumps(msg).encode() + b"\r\n")

    def event(self, c, name, data):
        self.send(c, {"timestamp": {"seconds": 0, "microseconds": 0}, "event": name, "data": data})

    def run(self):
        c, _ = self.server.accept()
        if os.path.exists(self.asked):
            c.close()
            return
        c.settimeout(0.05)
        self.send(c, {"QMP": {"version": {}, "capabilities": ["oob"]}})
        got, asked_at, acted = b"", None, False
        while True:
            try:
                data = c.recv(65536)
                if not data:
                    return
                got += data
            except socket.timeout:
                pass
            except OSError:
                return
            while b"\n" in got:
                line, got = got.split(b"\n", 1)
                execute = json.loads(line).get("execute")
                if execute == "qmp_capabilities":
                    self.negotiated = True
                    self.send(c, {"return": {}})
                elif execute == "query-status":
                    self.send(c, {"return": {"status": "running", "running": True}})
            if asked_at is None and self.negotiated and os.path.exists(self.asked):
                asked_at = time.monotonic()
                self.event(c, "RTC_CHANGE", {"offset": 0, "qom-path": "/machine/rtc"})
            if acted or asked_at is None or self.does == "never":
                continue
            if time.monotonic() - asked_at < self.after:
                continue
            acted = True
            if self.does == "reboot":
                self.event(c, "RESET", {"guest": True, "reason": "guest-reset"})
                continue
            if self.does == "off":
                self.event(c, "SHUTDOWN", {"guest": True, "reason": "guest-shutdown"})
            c.close()
            return


def run(defined, does, after=0.3):
    """poweroff_guest's exit status and line, against a QEMU that DOES as QEMU says."""
    d = tempfile.mkdtemp(prefix="cbt.")
    path, asked = os.path.join(d, "q.sock"), os.path.join(d, "asked")
    qemu = QEMU(path, asked, does, after)
    qemu.start()
    script = (f"qmp_sock={path}\n{defined}"
              f"poweroff_guest {BOUND} touch {asked}\n")
    try:
        p = subprocess.run([BASH, "-c", script], capture_output=True, text=True, timeout=BOUND + 30)
    finally:
        for f in (path, asked):
            if os.path.exists(f):
                os.unlink(f)
        os.rmdir(d)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


NEVER = f"guest did not power off within {BOUND} s of its shutdown (QMP status: running)"
CASES = [
    ("the guest powers off 0.3 s after its shutdown: a pass", dict(does="off"),
     0, r"the guest powered off (0\.[3-9]|1\.[0-9]) s after its shutdown \(QMP's SHUTDOWN, reason"
        r" guest-shutdown; limit 2 s\)"),
    ("the guest never powers off: a failure naming the wait", dict(does="never"),
     1, re.escape(NEVER) + r"; events before it: RTC_CHANGE; its command exited 0"),
    ("the guest powers off 3 s after its shutdown: a failure naming the wait",
     dict(does="off", after=3),
     1, re.escape(NEVER) + r"; events before it: RTC_CHANGE; its command exited 0"),
    ("the guest reboots: a failure naming the wait", dict(does="reboot"),
     1, re.escape(NEVER) + r"; events before it: RTC_CHANGE, RESET; its command exited 0"),
    ("QEMU ends with no SHUTDOWN: a failure", dict(does="ends"),
     1, r"QEMU ended (0\.[3-9]|1\.[0-9]) s after the guest's shutdown with no SHUTDOWN event;"
        r" events before it: RTC_CHANGE; its command exited 0"),
]

text = open(SCRIPT).read()
defined = function(text)
failed = 0
for title, args, want_rc, want in CASES:
    if defined is None:
        ok, said = False, "no poweroff_guest() in check-boot.sh"
    else:
        rc, line, err = run(defined, **args)
        ok = rc == want_rc and re.fullmatch(want, line) is not None
        said = f"exit {rc}, {line!r}{f', stderr {err!r}' if err else ''}"
    failed += not ok
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {title}"
          + ("" if ok else f" ({said}; wanted exit {want_rc}, /{want}/)"))

# The script's end: the power-off, its verdict and only then stop_qemu; and the check is named.
end = text[text.index("# --- the checks"):text.index("# The screendump's colours")]
call = end.find('poweroff_guest "$poweroff_wait"')
stop = end.find("\nstop_qemu\n")
names = re.search(r"^names=\((.*?)\)", text, re.S | re.M)
ok = 0 <= call < stop and names is not None and "poweroff" in names.group(1).split()
failed += not ok
print(f"check-boot-test: {'ok' if ok else 'FAIL'}: the end powers the guest off before it stops"
      f" QEMU, and names the check" + ("" if ok else " (no poweroff_guest call before stop_qemu,"
                                                     " or no poweroff in names)"))

total = len(CASES) + 1
print(f"check-boot-test: {'FAIL' if failed else 'PASS'} ({total - failed} of {total} cases)")
sys.exit(1 if failed else 0)
