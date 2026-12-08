#!/usr/bin/env bash
#
# Boots each UEFI entry of Reims OS's installer ISO once (twice where OVMF stalls, below), and its
# BIOS entry once, in a headless QEMU VM with KVM, and checks what the entry is for
# (docs/development.md, "Reims OS's boot menus"). It installs nothing and needs no GPU, and no
# network: the VM has none.
#
#   os/check-boot.sh ISO_DIR OUT_DIR
#
# ISO_DIR holds one reimsos-*.iso (os/build-iso.sh's out directory). OUT_DIR, new or empty, gets
# each boot's serial console log, what the checks read in the guest, a screendump of the session
# and summary.txt.
#
# Environment: QEMU, the qemu-system-x86_64 to run (default: reims-ctl's install's,
# ~/.local/share/reims-ctl/qemu/current/bin/qemu-system-x86_64); OVMF_CODE, the UEFI firmware
# (default: QEMU's install's share/qemu/edk2-x86_64-code.fd); OVMF_VARS, the template of its
# variables (default: none, an empty file of 528 KiB, which OVMF formats). The BIOS boot runs
# QEMU's default firmware, SeaBIOS. VM_MIB (default 4096) and VM_CPUS (default 4) size each VM.
# CHECK_BOOT_TEST_ONLY_STALL=ENTRY:N, for testing this script alone and never set by a release:
# the VM of UEFI entry ENTRY's first N attempts (N 1 or 2) is paused (QMP stop) as OVMF's line
# for starting the boot loader arrives, so that the attempt stalls there; unset, nothing changes.
#
# The UEFI boots' VM is the lab's (os/check-iso.sh): UEFI through OVMF, the ISO as a disc, and
# virtio-vga, which the guest's Mesa draws on with its CPU. Each boot, one at a time:
#   1. "Reims OS installer", systemd-boot's default, which it boots after its 5 s timeout;
#   2. "Reims OS installer (safe graphics)", chosen in systemd-boot's menu once it shows on the
#      serial console: key 2, which selects the menu's second entry, then Enter;
#   3. syslinux's one entry, "Reims OS installer", through SeaBIOS, with QEMU's standard VGA
#      (-vga std), whose video BIOS sets the entry's VESA mode: once syslinux's menu shows in a
#      screendump (its blue box), Tab opens the entry's command line, the keys type
#      ` modprobe.blacklist=bochs` after it, which keeps std VGA's own DRM driver out so that
#      only the firmware's framebuffer can give a DRM card, and Enter boots it.
# Once the live session reports sway up on the serial console (reimsos-live-installer's REIMSOS
# lines), it takes a screendump and logs liveuser in on the serial console's getty, which asks
# no password, to read the guest: its kernel command line, its GPU modules and the driver of each
# DRM card, a load of nouveau (which module_blacklist=nouveau makes the kernel refuse), sway's
# outputs, the system's state and the boot's journal errors. The checks:
#   1. the command line has module_blacklist=nouveau and no nomodeset; nouveau is not loaded,
#      and the kernel refuses to load it;
#   2. the command line has nomodeset and module_blacklist=nouveau; each DRM card is driven by
#      simpledrm (driver simple-framebuffer), the firmware's framebuffer;
#   3. the command line has vga=0x318 and module_blacklist=nouveau; nouveau is not loaded, and
#      the kernel refuses to load it; each DRM card is driven by simpledrm, on the mode the
#      video BIOS set;
#   each: the session reaches sway.
# A UEFI boot whose serial console ends at OVMF's line for starting the boot loader
# (`BdsDxe: starting Boot...`), with nothing at all after it for 60 s, is stopped and booted once
# more, with new UEFI variables: OVMF stalled there once on a release's runner, before
# systemd-boot drew its menu. The restart is printed, and the stalled attempt's serial log,
# QEMU's log and a screendump are kept as entryN-stall1.serial, entryN-stall1.qemu.log and
# entryN-stall1.ppm. A second stall is not restarted, and fails as a boot that misses the
# session does. Nothing else is restarted: once anything follows that line, a miss fails.
# Each boot prints one line, `REIMSOS-ISO-CHECK entry=N boot_s=S kernel_line=yes|no restarts=R
# result=pass|fail`, where S is the seconds from QEMU's start to the session's sway and R is 0,
# or 1 and its reason in parentheses, and a line for each check. It exits 1 where a check fails
# or a boot misses a step, and prints summary.txt either way.
set -euo pipefail

die() {
    echo "check-boot: $*" >&2
    exit 1
}

(($# == 2)) || die "usage: os/check-boot.sh ISO_DIR OUT_DIR"
src=$(cd "$1" && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
[[ -z $(ls -A "$out") ]] || die "$out is not empty"

qemu=${QEMU:-$HOME/.local/share/reims-ctl/qemu/current/bin/qemu-system-x86_64}
[[ -x $qemu ]] || die "no QEMU at $qemu (set QEMU)"
code=${OVMF_CODE:-$(dirname "$(dirname "$qemu")")/share/qemu/edk2-x86_64-code.fd}
[[ -f $code ]] || die "no UEFI firmware at $code (set OVMF_CODE)"
[[ -z ${OVMF_VARS:-} || -f $OVMF_VARS ]] || die "no UEFI variables template at $OVMF_VARS"
[[ -r /dev/kvm && -w /dev/kvm ]] || die "this host gives no KVM (/dev/kvm)"
command -v python3 > /dev/null || die "no python3"
mib=${VM_MIB:-4096}
cpus=${VM_CPUS:-4}
test_stall=${CHECK_BOOT_TEST_ONLY_STALL:-}
[[ -z $test_stall || $test_stall =~ ^[12]:[12]$ ]] ||
    die "CHECK_BOOT_TEST_ONLY_STALL is ENTRY:N, ENTRY 1 or 2 and N 1 or 2"

shopt -s nullglob
isos=("$src"/reimsos-*.iso)
((${#isos[@]} == 1)) || die "$src holds ${#isos[@]} reimsos-*.iso, not one"
iso=${isos[0]}

# The VMs' sockets, in a directory of their own: a socket's path has at most 107 bytes.
sock=$(mktemp -d "${TMPDIR:-/tmp}/check-boot.XXXXXX")
trap 'rm -rf "$sock"' EXIT

summary=$out/summary.txt
echo "iso $(basename "$iso") $(stat -c %s "$iso") bytes; VMs: $mib MiB, $cpus CPUs, KVM," \
    "virtio-vga (UEFI) or std VGA (BIOS) with no GPU, no network" | tee -a "$summary"
failed=0

# Boots entry $1 and checks it: boot ENTRY. A UEFI entry's first attempt that stalls in OVMF (the
# header says when; the waiter then exits 3) is stopped, and the entry booted once more.
boot() {
    local entry=$1 name=entry$1 restarts=0 pid fw rc pause
    while :; do
        # UEFI's entries through OVMF with virtio-vga, each attempt on new variables; BIOS's (3)
        # through SeaBIOS with std VGA.
        if ((entry == 3)); then
            fw=(-vga std)
        else
            if [[ -n ${OVMF_VARS:-} ]]; then
                cp "$OVMF_VARS" "$out/$name-vars.fd"
            else
                head -c 540672 /dev/zero > "$out/$name-vars.fd"
            fi
            fw=(-drive "if=pflash,format=raw,readonly=on,file=$code"
                -drive "if=pflash,format=raw,file=$out/$name-vars.fd" -device virtio-vga)
        fi
        pause=0
        if [[ $test_stall == "$entry":* ]] && ((restarts < ${test_stall#*:})); then
            pause=1
        fi
        "$qemu" -name "reimsos-check-boot-$name" \
            -machine q35,accel=kvm -cpu host -smp "$cpus" -m "$mib" "${fw[@]}" \
            -cdrom "$iso" -boot d -display none -nic none \
            -chardev "socket,id=serial0,path=$sock/$name.serial,server=on,wait=off,logfile=$out/$name.serial" \
            -serial chardev:serial0 \
            -qmp "unix:$sock/$name.qmp,server=on,wait=off" \
            -pidfile "$out/$name.pid" \
            -no-reboot > "$out/$name.qemu.log" 2>&1 &
        pid=$!
        rc=0
        python3 -I - "$out" "$sock" "$name" "$entry" "$pid" "$restarts" "$pause" <<'PY' | tee -a "$summary" || rc=$?
import json, os, re, socket, sys, threading, time

out, sock, name = sys.argv[1:4]
entry, qemu_pid = int(sys.argv[4]), int(sys.argv[5])
restarts, test_pause = int(sys.argv[6]), sys.argv[7] == "1"
start = time.monotonic()
SESSION_TIMEOUT = 240
LOGIN_TIMEOUT = 90
READ_TIMEOUT = 120
# A UEFI boot's first attempt whose serial log ends at OVMF's line for starting the boot loader,
# with nothing after it for STALL_TIMEOUT, exits 3, and is booted again (the header says why).
STALL_TIMEOUT = 60
STALL_REASON = f"firmware: no output after BdsDxe for {STALL_TIMEOUT} s"
RESTARTS = f"restarts=1 ({STALL_REASON})" if restarts else "restarts=0"
bds_start = rb"BdsDxe: starting Boot[^\r\n]*\r\n"


def elapsed():
    return time.monotonic() - start


def say(*words):
    print(f"REIMSOS-ISO-CHECK entry={entry}", *words, flush=True)


def qemu_alive():
    try:
        os.kill(qemu_pid, 0)
        return True
    except OSError:
        return False


def connect(path):
    while True:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(path)
            return s
        except OSError:
            if not qemu_alive() or elapsed() > 30:
                say(f"boot_s=none {RESTARTS} result=fail: QEMU"
                    f" {'ended' if not qemu_alive() else 'made no ' + path}")
                sys.exit(1)
            time.sleep(0.2)


serial = connect(os.path.join(sock, f"{name}.serial"))
buf = bytearray()
lock = threading.Lock()
last_data = start
bds_seen = threading.Event()


def reader():
    global last_data
    while True:
        try:
            data = serial.recv(65536)
        except OSError:
            return
        if not data:
            return
        with lock:
            buf.extend(data)
            last_data = time.monotonic()
            if test_pause and not bds_seen.is_set() and re.search(bds_start, buf):
                bds_seen.set()


threading.Thread(target=reader, daemon=True).start()

qmp_sock = connect(os.path.join(sock, f"{name}.qmp"))
qmp_file = qmp_sock.makefile("rw")


def qmp(execute, arguments=None):
    msg = {"execute": execute}
    if arguments is not None:
        msg["arguments"] = arguments
    qmp_file.write(json.dumps(msg) + "\n")
    qmp_file.flush()
    while True:
        line = qmp_file.readline()
        if not line:
            return None
        reply = json.loads(line)
        if "return" in reply or "error" in reply:
            return reply


try:
    qmp_file.readline()
    qmp("qmp_capabilities")
except OSError:
    say(f"boot_s=none {RESTARTS} result=fail: QEMU ended")
    sys.exit(1)

if test_pause:
    # TEST ONLY (CHECK_BOOT_TEST_ONLY_STALL, the header): the VM is paused as OVMF's line for
    # starting the boot loader arrives, so that this attempt stalls where OVMF stalled.
    paused = bds_seen.wait(30) and qmp("stop") is not None
    say(f"test_only_stall={'paused' if paused else 'missed'} at_s={elapsed():.0f}")


def find(pattern, since=0):
    with lock:
        return re.search(pattern, bytes(buf[since:]))


def stalled():
    # A UEFI boot's first attempt: its serial log ends at OVMF's first line for starting the boot
    # loader, and nothing has followed it for STALL_TIMEOUT.
    if entry == 3 or restarts:
        return False
    with lock:
        m = re.search(bds_start, buf)
        return (m is not None and m.end() == len(buf)
                and time.monotonic() - last_data >= STALL_TIMEOUT)


def wait(pattern, timeout, since=0):
    end = elapsed() + timeout
    while elapsed() < end:
        m = find(pattern, since)
        if m:
            return m
        if not qemu_alive():
            return None
        if stalled():
            qmp("screendump", {"filename": os.path.join(out, f"{name}-stall1.ppm")})
            say(f"restart at_s={elapsed():.0f}: {STALL_REASON}; booting it again with new UEFI"
                f" variables, and keeping {name}-stall1.serial, .qemu.log and .ppm")
            sys.exit(3)
        time.sleep(0.25)
    return None


def send(text):
    serial.sendall(text.encode())


kernel = rb"\[ *[0-9]+\.[0-9]{6}\] "
menu = rb"safe graphics"
if entry == 2:
    # In systemd-boot's menu, which OVMF also draws on the serial console, key 2 selects the
    # second entry and Enter boots it. Where the menu never shows, the default entry boots, and
    # the command line's check fails.
    seen = False
    while elapsed() < 30 and not find(kernel):
        if find(menu):
            seen = True
            qmp("send-key", {"keys": [{"type": "qcode", "data": "2"}]})
            time.sleep(0.5)
            qmp("send-key", {"keys": [{"type": "qcode", "data": "ret"}]})
            break
        time.sleep(0.25)
    say(f"menu_seen={'yes' if seen else 'no'} keys=2,ret at_s={elapsed():.0f}")
elif entry == 3:
    # syslinux draws its menu on the screen alone: a blue box (menu.c32's colours) in a
    # screendump. Tab opens the entry's command line, the keys type the words after it, Enter
    # boots it. Where the menu never shows, the entry boots as it is, and its checks fail.
    def blue(path):
        data = open(path, "rb").read()
        pix = data.split(b"\n", 3)[3]
        return sum(1 for i in range(0, len(pix) - 2, 3)
                   if pix[i + 2] > 128 and pix[i] < 64 and pix[i + 1] < 64)

    seen = False
    poll = os.path.join(sock, f"{name}-poll.ppm")
    while elapsed() < 30 and not find(kernel):
        qmp("screendump", {"filename": poll})
        try:
            seen = blue(poll) > 5000
        except (OSError, IndexError):
            seen = False
        if seen:
            break
        time.sleep(0.3)
    typed = " modprobe.blacklist=bochs"
    if seen:
        names = {" ": ["spc"], "=": ["equal"], ".": ["dot"], "_": ["shift", "minus"]}
        for keys in [["tab"]] + [names.get(c, [c]) for c in typed] + [["ret"]]:
            qmp("send-key", {"keys": [{"type": "qcode", "data": k} for k in keys]})
            time.sleep(0.8 if keys == ["tab"] else 0.06)
    say(f"menu_seen={'yes' if seen else 'no'} keys=tab,'{typed.strip()}',ret at_s={elapsed():.0f}")

up = wait(rb"REIMSOS session sway up", SESSION_TIMEOUT)
boot_s = elapsed()
k = find(kernel)
if up is None:
    say(f"boot_s=none {RESTARTS} result=fail: no 'REIMSOS session sway up' in {SESSION_TIMEOUT} s"
        f"{'' if qemu_alive() else ' (QEMU ended)'}")
    qmp("screendump", {"filename": os.path.join(out, f"{name}-end.ppm")})
    sys.exit(1)
qmp("screendump", {"filename": os.path.join(out, f"{name}-session.ppm")})

# liveuser on the serial console's getty, then the reads, each line prefixed with its tag.
mark = len(buf)
send("\r")
if not wait(rb"login: ", LOGIN_TIMEOUT, mark):
    say(f"boot_s={boot_s:.0f} {RESTARTS} result=fail: no login prompt on the serial console")
    sys.exit(1)
mark = len(buf)
send("liveuser\r")
m = wait(rb"(\$ |Password: )", 30, mark)
if m and m.group(1) == b"Password: ":
    mark = len(buf)
    send("\r")
    m = wait(rb"\$ ", 30, mark)
if not m:
    say(f"boot_s={boot_s:.0f} {RESTARTS} result=fail: no shell after the login")
    sys.exit(1)
# The prefix is built in the shell, so its echo never holds it.
reads = [
    ("cmdline", "cat /proc/cmdline"),
    ("lsmod", "lsmod | grep -E '^(nouveau|virtio_gpu|i915|xe|amdgpu|bochs) ' || echo none"),
    ("sysmodule", "ls -d /sys/module/nouveau"),
    ("drm", 'for c in /sys/class/drm/card*; do case ${c##*/} in *-*) continue ;; esac; '
            'echo "${c##*/} $(basename "$(readlink -f "$c/device/driver")")"; done'),
    ("modprobe-n", 'modprobe -n -v nouveau; echo "exit=$?"'),
    ("modprobe", 'sudo -n modprobe nouveau; echo "exit=$?"'),
    ("lsmod-after", "lsmod | grep -E '^nouveau ' || echo none"),
    ("dmesg", "sudo -n dmesg | grep -iE 'nouveau|blacklist|simpledrm|simple-framebuffer|virtio_gpu|"
              "virtio-gpu|efifb|fbcon' | tail -n 30"),
    ("sway", "pgrep -ax sway"),
    ("outputs", 'SWAYSOCK=$(ls /run/user/"$(id -u)"/sway-ipc.*.sock | head -n 1) '
                "swaymsg -p -t get_outputs | head -n 4"),
    ("state", "systemctl is-system-running; systemctl --failed --no-legend --plain"),
    ("errors", "sudo -n journalctl -b -p err --no-pager -o short-monotonic | tail -n 40"),
]
mark = len(buf)
send("stty -echo; P=RV; P=${P}G:\r")
time.sleep(1)
for tag, cmd in reads:
    send(f'{{ {cmd}; }} 2>&1 | sed "s/^/$P {tag} /"\r')
    time.sleep(0.3)
send('echo "$P end"\r')
if not wait(rb"RVG: end", READ_TIMEOUT, mark):
    say(f"boot_s={boot_s:.0f} {RESTARTS} result=fail: the reads did not end in {READ_TIMEOUT} s")
    sys.exit(1)
with lock:
    text = bytes(buf[mark:]).decode(errors="replace")
got = {tag: [] for tag, _ in reads}
with open(os.path.join(out, f"{name}-reads.txt"), "w") as f:
    for line in text.replace("\r", "").split("\n"):
        m = re.search(r"RVG: (\S+) ?(.*)$", line)
        if m and m.group(1) in got:
            got[m.group(1)].append(m.group(2))
            f.write(m.group(0) + "\n")
qmp("screendump", {"filename": os.path.join(out, f"{name}-end.ppm")})

args = " ".join(got["cmdline"]).split()
drivers = [line.split()[1] for line in got["drm"] if len(line.split()) == 2]
refused = (any(line.startswith("exit=") and line != "exit=0" for line in got["modprobe"])
           and got["lsmod-after"] == ["none"]
           and any(re.search(r"nouveau.*blacklisted", line, re.I) for line in got["dmesg"]))
checks = [("session reaches sway", True)]
if entry == 1:
    checks += [
        ("cmdline has module_blacklist=nouveau", "module_blacklist=nouveau" in args),
        ("cmdline has no nomodeset", "nomodeset" not in args),
        ("nouveau not loaded", not any(line.startswith("nouveau ") for line in got["lsmod"])
         and not any(line == "/sys/module/nouveau" for line in got["sysmodule"])),
        ("the kernel refuses nouveau", refused),
    ]
elif entry == 3:
    checks += [
        ("cmdline has vga=0x318", "vga=0x318" in args),
        ("cmdline has module_blacklist=nouveau", "module_blacklist=nouveau" in args),
        ("nouveau not loaded", not any(line.startswith("nouveau ") for line in got["lsmod"])
         and not any(line == "/sys/module/nouveau" for line in got["sysmodule"])),
        ("the kernel refuses nouveau", refused),
        ("each DRM card on simpledrm", bool(drivers) and all(d == "simple-framebuffer" for d in drivers)),
    ]
else:
    checks += [
        ("cmdline has nomodeset", "nomodeset" in args),
        ("cmdline has module_blacklist=nouveau", "module_blacklist=nouveau" in args),
        ("each DRM card on simpledrm", bool(drivers) and all(d == "simple-framebuffer" for d in drivers)),
    ]
ok = all(passed for _, passed in checks)
say(f"boot_s={boot_s:.0f} kernel_line={'yes' if k else 'no'} {RESTARTS}"
    f" result={'pass' if ok else 'fail'}")
for check, passed in checks:
    say(f"check={check.replace(' ', '_')} {'ok' if passed else 'FAIL'}")
say("cmdline=" + " ".join(args))
say("drm=" + (",".join(drivers) or "none"))
sys.exit(0 if ok else 1)
PY
        if ((rc != 0 && rc != 3)); then
            failed=1
            if [[ -s $out/$name.qemu.log ]]; then
                echo "check-boot: $name: QEMU's log: $(< "$out/$name.qemu.log")"
            fi
        fi
        python3 -I - "$sock/$name.qmp" <<'PY' 2> /dev/null || true
import json, socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(10)
s.connect(sys.argv[1])
f = s.makefile("rw")
f.readline()
for execute in ("qmp_capabilities", "quit"):
    f.write(json.dumps({"execute": execute}) + "\n")
    f.flush()
    f.readline()
PY
        for _ in $(seq 15); do
            kill -0 "$pid" 2> /dev/null || break
            sleep 1
        done
        kill "$pid" 2> /dev/null || true
        wait "$pid" 2> /dev/null || true
        rm -f "$sock/$name.serial" "$sock/$name.qmp" "$sock/$name-poll.ppm" "$out/$name-vars.fd"
        ((rc == 3)) || break
        # The stalled attempt's logs, beside its screendump, entryN-stall1.ppm.
        mv -f "$out/$name.serial" "$out/$name-stall1.serial"
        mv -f "$out/$name.qemu.log" "$out/$name-stall1.qemu.log"
        restarts=1
    done
}

boot 1
boot 2
boot 3

if ((failed == 0)); then
    echo "PASS" | tee -a "$summary"
else
    echo "FAIL" | tee -a "$summary"
fi
exit "$failed"
