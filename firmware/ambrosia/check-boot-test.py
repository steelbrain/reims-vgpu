#!/usr/bin/env python3
"""Tests firmware/ambrosia/check-boot.sh's end, the guest's own power-off, its readings of logs and
of a picture's colours, and the bundle a script gives a restored VM, with no VM:

    python3 -I firmware/ambrosia/check-boot-test.py

Each reading, a function of the script's, is given lines it is to know and lines it is not, as a
check whose pattern matches nothing must not pass for that. The lines it knows are made from the
strings the library's and the kext's sources log, so a change of one of those fails here until the
script reads it.

Each case of the power-off runs the script's `poweroff_guest` function in bash, as the script
defines it, against a QMP server of the test's own on a socket in a new directory, which acts as
QEMU does for a guest that powers off, reboots, never powers off, or whose QEMU ends. The guest's
shutdown is a command that marks a file, which the server reads as the guest's shutdown starting. It
also checks that the script's end runs the power-off before it stops QEMU. It prints a line for each
case and exits 1 where one fails.
"""
import json
import os
import plistlib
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


def function(text, name="poweroff_guest"):
    """NAME's definition in check-boot.sh, or None."""
    m = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", text, re.S | re.M)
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
end = text[text.index("# --- the checks"):text.index("# What the host's log says of the display")]
call = end.find('poweroff_guest "$poweroff_wait"')
stop = end.find("\nstop_qemu\n")
names = re.search(r"^names=\((.*?)\)", text, re.S | re.M)
ok = 0 <= call < stop and names is not None and "poweroff" in names.group(1).split()
failed += not ok
print(f"check-boot-test: {'ok' if ok else 'FAIL'}: the end powers the guest off before it stops"
      f" QEMU, and names the check" + ("" if ok else " (no poweroff_guest call before stop_qemu,"
                                                     " or no poweroff in names)"))

total = len(CASES) + 1


def newc(members):
    """A "newc" archive of MEMBERS, each a name and its bytes, with its trailer."""
    out = b""
    for name, body in [*members, ("TRAILER!!!", b"")]:
        fields = [0] * 13
        fields[6], fields[11] = len(body), len(name) + 1
        out += b"070701" + b"".join(b"%08X" % f for f in fields) + name.encode() + b"\0"
        out += bytes(-len(out) % 4) + body
        out += bytes(-len(out) % 4)
    return out


def bundled(ours, vms):
    """tools/vm-bundle.py's exit status, what it says, and the bundle it writes from one whose
    config.plist is OURS and a VM's configuration whose is VMS."""
    kext = ("Kexts/A.kext/A", b"kext")
    with tempfile.TemporaryDirectory(prefix="cbt.") as d:
        paths = [os.path.join(d, n) for n in ("ours", "vms", "out")]
        for path, members in zip(paths, ([("config.plist", plistlib.dumps(ours)), kext],
                                         [("config.plist", plistlib.dumps(vms))])):
            with open(path, "wb") as f:
                f.write(newc(members))
        p = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "tools/vm-bundle.py"), *paths],
                           capture_output=True, text=True)
        out = open(paths[2], "rb").read() if os.path.exists(paths[2]) else None
    return p.returncode, p.stderr.strip(), out, kext


# A restored VM's own kernel patches follow the bundle's, once each, and the rest stays as it is; a
# configuration with anything else is refused.
P1, P2, P3 = ({"Identifier": "k", "Find": bytes([i]), "Replace": b"\0"} for i in (1, 2, 3))
rc, said, out, kext = bundled({"Kernel": {"Add": ["a"], "Patch": [P1, P2]}, "Graphics": {}},
                              {"Kernel": {"Patch": [P2, P3]}})
want = {"Kernel": {"Add": ["a"], "Patch": [P1, P2, P3]}, "Graphics": {}}
bundles = [("a restored VM's own kernel patches follow the bundle's",
            rc == 0 and out == newc([("config.plist", plistlib.dumps(want)), kext]), said)]
rc, said, out, _ = bundled({"Kernel": {"Patch": [P1]}}, {"Kernel": {"Patch": [P2]}, "BootArgs": "-v"})
bundles.append(("a VM's configuration with more than its patches is refused",
                rc != 0 and out is None and "holds more than Kernel > Patch" in said, said))
# Each script here that boots an arm64 VM gives it that bundle.
root = os.path.join(HERE, "../..")
boots = []
for top in ("firmware", "guest", "scripts"):
    for at, _, names in os.walk(os.path.join(root, top)):
        for path in (os.path.join(at, n) for n in names if n.endswith(".sh")):
            with open(path, encoding="utf-8") as f:
                script = f.read()
            if "vmapple-virtio-blk-pci" in script:
                boots.append((os.path.relpath(path, root), "/vm-bundle.py" in script))
bundles.append((f"the {len(boots)} scripts that boot an arm64 VM give it its own kernel patches",
                len(boots) >= 2 and all(ok for _, ok in boots),
                "not " + ", ".join(p for p, ok in boots if not ok)))
for title, ok, said in bundles:
    failed += not ok
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {title}" + ("" if ok else f" ({said})"))
total += len(bundles)


def logged(path, starts):
    """The string literal of the source PATH that starts with STARTS, as the source logs it: C's and
    Rust's pieces and line ends joined, each value in it 7 and each text "GPU"."""
    with open(os.path.join(HERE, "../..", path)) as f:
        source = f.read()
    at = source.index('"' + starts) + 1
    literal = re.match(r'(?:[^"\\]|\\.)*(?:"\s*"(?:[^"\\]|\\.)*)*', source[at:], re.S).group(0)
    literal = re.sub(r'"\s*"|\\\n\s*|\\n', "", literal)
    return re.sub(r"%s", "GPU", re.sub(r"\{\w*\}|%llu", "7", literal))


def reading(name, *args):
    """What the script's function NAME prints for ARGS and its exit status. An argument given as a
    list is a log of those lines, whose path the function takes."""
    with tempfile.TemporaryDirectory(prefix="cbt.") as d:
        log = os.path.join(d, "log")
        for i, a in enumerate(args):
            if isinstance(a, list):
                with open(log, "w") as f:
                    f.write("".join(line + "\n" for line in a))
                args = args[:i] + (log,) + args[i + 1:]
        p = subprocess.run([BASH, "-c", f'{function(text, name) or "false; "}\n{name} "$@"', name, *args],
                           capture_output=True, text=True, timeout=30)
    return p.stdout.strip() + p.stderr.strip(), p.returncode


def answer(accelerator):
    """What the script's qmp prints of QEMU's answer to query-accelerators."""
    return json.dumps({"return": {"enabled": accelerator, "present": ["qtest", "rootstock", "tcg"]}})


STAMP = "2026-01-02T03:04:05.678901Z reims-vgpu INFO reims_vgpu::graphics: "
budget = STAMP + logged("crates/reims-vgpu/src/graphics.rs", "IOSurface device caches: {} MiB at most")
made = STAMP + logged("crates/reims-vgpu/src/graphics/decode/mod.rs", "IOSurface device caches: {} made;")
old = (STAMP + "IOSurface device caches: 1206 made; 101 fills of 51 MiB; 1108 deferred (3 carrying pages), 2"
       " refused, 1 refused as they might lie in place, 250 named their pages (0 copied)")
broken = STAMP + "IOSurface device caches: 1206 made; 1108 put off, 2 refused"
copies = (STAMP + "copies so far: rt none; IOSurface device caches: 3 made, 0 fills of 0 bytes")
count = logged("guest/kext/src/RgfxAcceleratorLocks.cpp", "RgfxAccelerator: counting an IOSurface's")
counted, not_counted = (count.replace("usGPU: GPU,", f"us: {w},") for w in ("counted", "not counted"))
shown = logged("crates/reims-vgpu/src/graphics.rs", "the display shows IOSurface {id}")
fatal = logged("crates/reims-vgpu-vulkan/src/core/raise/death.rs", "reims-vgpu: fatal: {id}")
probe = "present_probe: OK mode=fullscreen presented=601 dropped={} unanswered={} seconds=10"
READINGS = [
    ("the host's count of its caches, as the source logs it", ("caches_count", [budget, made]), "7 7 7 7", 0),
    ("the host's count with its older words", ("caches_count", [budget, old]), "1206 1108 3 2", 0),
    ("the last of two counts", ("caches_count", [budget, old, made]), "7 7 7 7", 0),
    ("a count in another form", ("caches_count", [budget, broken]),
     "unknown: " + broken[len(STAMP) + 25:], 0),
    ("a count in another form before one that is known", ("caches_count", [broken, made]),
     "unknown: " + broken[len(STAMP) + 25:], 0),
    ("the budget alone, and a debug line of copies: no cache made", ("caches_count", [budget, copies]),
     "none", 0),
    ("a log that never names the caches", ("caches_count", [STAMP + "pool: 7 MiB"]),
     "unknown: no line on them", 0),
    ("the kext's counts, as the source logs them", ("kext_counts", f"{counted}\n{not_counted}\n{counted}"),
     "2 1 0", 0),
    ("a kext's count in another form", ("kext_counts", counted.replace("counted", "tallied")), "0 0 1", 0),
    ("the guest's log read, no line found", ("log_lines", "check-boot-read 1"), "", 0),
    ("the guest's log read, one line found", ("log_lines", "a denial\ncheck-boot-read 1"), "a denial", 0),
    ("the guest's log not read", ("log_lines", "check-boot-read 0"), "", 1),
    ("no answer from the guest", ("log_lines", ""), "", 1),
    ("a probe that dropped nothing", ("probe_passes", probe.format(0, 0), "0"), "", 0),
    ("a probe that dropped a fifth", ("probe_passes", probe.format(150, 0), "0"), "", 1),
    ("a probe that dropped a fifth under TCG", ("probe_passes", probe.format(150, 0), "1"), "", 0),
    ("a probe's line without its drops", ("probe_passes", probe.format(0, 0).replace("dropped", "lost"), "0"),
     "", 1),
    ("a log with the library's lines", ("library_lines", [budget, made]), "2", 0),
    ("a log with none of the library's lines", ("library_lines", ["qemu: no device", "reims-vgpu: x"]),
     "0", 1),
    ("QEMU on the accelerator asked for", ("accelerator_is", "rootstock", answer("rootstock")),
     "QEMU runs the guest on rootstock", 0),
    ("QEMU on TCG where Rootstock was asked for", ("accelerator_is", "rootstock", answer("tcg")),
     "QEMU runs the guest on tcg, and rootstock was asked for", 1),
    ("a QEMU that doesn't say its accelerator", ("accelerator_is", "tcg", '{"error": {"class": "CommandNotFound"}}'),
     "unread: QEMU does not say which accelerator it uses, and tcg was asked for", 1),
    ("a QEMU that ended first", ("accelerator_is", "tcg", ""),
     "unread: QEMU does not say which accelerator it uses, and tcg was asked for", 1),
    ("a desktop's picture", ("desktop_colours", "245310 0.0412"), "", 0),
    ("a picture before the Dock and the wallpaper", ("desktop_colours", "10211 0.9460"), "", 1),
    ("a picture before the wallpaper", ("desktop_colours", "20733 0.8700"), "", 1),
    ("a picture of few colours", ("desktop_colours", "1023 0.0412"), "", 1),
    ("a picture not read", ("desktop_colours", "unread: no pixels"), "", 1),
]
for title, call, want, want_rc in READINGS:
    said, rc = reading(*call)
    ok = (said, rc) == (want, want_rc)
    failed += not ok
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {title}"
          + ("" if ok else f" ({call[0]} printed {said!r}, exit {rc}; wanted {want!r}, exit {want_rc})"))
total += len(READINGS)

# The port the guest's SSH takes: free after a boot whose connections were closed at the host's end
# just before, which hold the port a while yet, and taken while something listens on it. It listens
# with SO_REUSEADDR as QEMU's forward does: Linux lets a new listener past the connections only of one
# that had it too.
listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", 0))
listener.listen(1)
port = listener.getsockname()[1]
listening = reading("port_free", str(port))[1]
client = socket.create_connection(("127.0.0.1", port))
served, _ = listener.accept()
listener.close()
served.close()
client.close()
for title, rc, want_rc in [("a port something listens on", listening, 1),
                           ("a port a closed boot's connections still hold",
                            reading("port_free", str(port))[1], 0)]:
    ok = rc == want_rc
    failed += not ok
    total += 1
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {title}"
          + ("" if ok else f" (port_free's exit {rc}; wanted {want_rc})"))

# The lines of the library's that the script counts in place, as the sources log them.
with open(os.path.join(HERE, "../../crates/reims-vgpu-vulkan/src/rt_platform/command.rs")) as f:
    command = f.read()
code = re.search(r'^const DEVICE_LOST: &str = "(.*)";$', command, re.M)
lost = f"({code.group(1)})" if code and "makes the device again ({DEVICE_LOST})" in command else "none"
for what, line, pattern in [("the display's flips", shown, "the display shows IOSurface [1-9]"),
                            ("a death", fatal, "reims-vgpu: fatal"),
                            ("the GPU's loss", lost, "(rt-device-lost)")]:
    ok = f"'{pattern}'" in text and (pattern in line or re.search(pattern, line) is not None)
    failed += not ok
    total += 1
    print(f"check-boot-test: {'ok' if ok else 'FAIL'}: {what}, as the source logs it"
          + ("" if ok else f" ({line!r} is not what the script counts, /{pattern}/)"))

print(f"check-boot-test: {'FAIL' if failed else 'PASS'} ({total - failed} of {total} cases)")
sys.exit(1 if failed else 0)
