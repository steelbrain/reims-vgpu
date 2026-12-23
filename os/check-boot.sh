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
# CHECK_BOOT_TEST_ONLY_STALL=ENTRY:N:DISK, for testing this script alone and never set by a
# release: the VM of UEFI entry ENTRY's first N attempts (N 1 or 2) also gets DISK, a raw disk
# image, as a virtio disk that OVMF boots before the ISO. A disk whose boot loader never returns
# and prints nothing (a UEFI application that loops forever) stalls the attempt right after
# OVMF's line for starting it, with the VM's CPU running; unset, nothing changes.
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
#   each: the session reaches sway; the installer's window shows within 120 s of that (its REIMSOS
#   line), and where it does not, the installer's last log lines are printed; and, once the reads
#   are done, the guest powers itself off.
# The power-off: liveuser's shell asks for it with `exec sudo ... systemctl poweroff`, and QMP's
# SHUTDOWN event with the reason guest-shutdown must come on the waiter's connection within 60 s,
# after which QEMU exits. The shell execs it so that no shell waits at the console's prompt while
# the guest shuts down: on a release's runner one was still there 60 s later, redrawing its prompt,
# and the guest had not powered off. What held it is not known. Where the power-off fails, a
# screendump is kept as entryN-poweroff.ppm, and the kernel's list of its tasks, by SysRq keys that
# QEMU sends, in entryN.serial; `poweroff_held_by=` names the programs that still ran. The same
# shell command lets every SysRq key through first, which the live system's kernel may not. Under
# -no-reboot a reboot is a SHUTDOWN with the reason guest-reset, which fails, as do QEMU's exit with
# no SHUTDOWN and no SHUTDOWN in the 60 s. A boot ended by QMP's quit alone would pass a guest that
# never powers off (docs/lessons.md). The 60 s are over 5 times the slowest power-off measured of
# our own guests, macOS's `shutdown -h now` in 6 to 11 s (docs/qemu.md, docs/lessons.md); the live
# session's own has not been measured. QEMU is quit through QMP only after that, or after a boot
# that missed a step, and its pid is killed 15 s later.
# A UEFI boot whose serial console holds nothing past OVMF's first line for starting a boot
# loader (`BdsDxe: starting Boot...`), that line or none, and has not grown for 60 s, is stopped
# and booted once more, with new UEFI variables: OVMF stalled on a release's runner, and on the
# same QEMU and OVMF in the lab, after its screen set-up and before that line, with a vCPU thread
# busy and QEMU's main thread, which runs its main loop, idle, until a QMP command released it.
# This is checked from the VM's start in QEMU's own log of the serial console, entryN.serial,
# which QEMU writes whether or not the waiter's socket is connected (the socket gets only what the
# VM writes while it is). The restart is printed with the seconds QEMU's process ran on the CPU
# in those quiet seconds (qemu_cpu_s, from /proc), and its main thread (main_loop_cpu_s) and each
# vCPU thread, by vCPU (vcpu_cpu_s); pattern=vcpu-busy-main-loop-idle where a vCPU thread ran for
# at least half the quiet seconds and the main thread for less than 2% of them, as in that stall,
# and pattern=other where not. The stalled attempt's serial log, QEMU's log and a screendump are
# kept as entryN-stall1.serial, entryN-stall1.qemu.log and entryN-stall1.ppm. A second stall is
# not restarted, and fails as a boot that misses the session does. Nothing else is restarted:
# once anything follows that line, a miss fails (os/check-boot-test.py tests the check).
# Each boot prints one line, `REIMSOS-ISO-CHECK entry=N boot_s=S kernel_line=yes|no restarts=R
# serial_bytes=socket:B,log:L result=pass|fail`, where S is the seconds from QEMU's start to the
# session's sway, R is 0, or 1 and its reason in parentheses, and B and L are the bytes of the
# serial console the waiter's socket got and QEMU's log holds; and a line for each check. Before
# it, a boot that read the guest prints its power-off: `poweroff_s=P shutdown=guest-shutdown`,
# where P is the seconds from the shutdown to QMP's SHUTDOWN, or `poweroff_s=none result=fail:
# guest did not power off within 60 s of its shutdown (QMP status: X)` (or what QEMU did instead);
# its check is `guest_powers_off`. It exits 1 where a check fails or a boot misses a step, and
# prints summary.txt either way. os/check-boot-test.py tests the stall check and the power-off.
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
[[ -z $test_stall || $test_stall =~ ^[12]:[12]:. ]] ||
    die "CHECK_BOOT_TEST_ONLY_STALL is ENTRY:N:DISK, ENTRY 1 or 2 and N 1 or 2"
test_entry=${test_stall%%:*}
test_n=${test_stall#*:}
test_n=${test_n%%:*}
test_disk=${test_stall#*:*:}
[[ -z $test_stall || -f $test_disk ]] || die "no disk at $test_disk (CHECK_BOOT_TEST_ONLY_STALL)"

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
    local entry=$1 name=entry$1 restarts=0 pid fw rc hang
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
        hang=()
        if [[ $entry == "$test_entry" ]] && ((restarts < test_n)); then
            hang=(-drive "if=none,id=testhang,format=raw,readonly=on,file=$test_disk"
                -device "virtio-blk-pci,drive=testhang,bootindex=0")
        fi
        "$qemu" -name "reimsos-check-boot-$name" \
            -machine q35,accel=kvm -cpu host -smp "$cpus" -m "$mib" "${fw[@]}" \
            ${hang[@]+"${hang[@]}"} -cdrom "$iso" -boot d -display none -nic none \
            -chardev "socket,id=serial0,path=$sock/$name.serial,server=on,wait=off,logfile=$out/$name.serial" \
            -serial chardev:serial0 \
            -qmp "unix:$sock/$name.qmp,server=on,wait=off" \
            -pidfile "$out/$name.pid" \
            -no-reboot > "$out/$name.qemu.log" 2>&1 &
        pid=$!
        rc=0
        python3 -I - "$out" "$sock" "$name" "$entry" "$pid" "$restarts" "${#hang[@]}" <<'PY' | tee -a "$summary" || rc=$?
import json, os, re, select, socket, sys, threading, time

out, sock, name = sys.argv[1:4]
entry, qemu_pid = int(sys.argv[4]), int(sys.argv[5])
restarts, test_disk = int(sys.argv[6]), sys.argv[7] != "0"
start = time.monotonic()
SESSION_TIMEOUT = 240
# The installer's window, after the session is up: reimsos-live-installer starts it at once.
INSTALLER_TIMEOUT = 120
LOGIN_TIMEOUT = 90
READ_TIMEOUT = 120
# A UEFI boot's first attempt whose serial log (QEMU's) holds nothing past OVMF's first line for
# starting a boot loader, that line or none, and has not grown for STALL_TIMEOUT, exits 3, and is
# booted again (the header says why).
STALL_TIMEOUT = 60
STALL_REASON = f"firmware: serial console quiet for {STALL_TIMEOUT} s in OVMF"
# Once the reads are done, the guest's own power-off: liveuser's shell runs `sudo -n systemctl
# poweroff`, and QMP's SHUTDOWN event with the reason guest-shutdown must come within
# POWEROFF_TIMEOUT (the header says why and what it is based on).
POWEROFF_TIMEOUT = 60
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


# The serial console: what the waiter's socket got, and QEMU's own log of it, which holds every
# byte the VM wrote.
buf = bytearray()
lock = threading.Lock()
log_path = os.path.join(out, f"{name}.serial")
# The log's size when last seen to change, when, and QEMU's CPU seconds then, its process's and
# each thread's.
log_seen = {"size": -1, "at": start, "cpu": None, "threads": None}


def tally():
    # The line's restarts and serial_bytes words.
    with lock:
        got = len(buf)
    try:
        logged = os.path.getsize(log_path)
    except OSError:
        logged = 0
    return f"{RESTARTS} serial_bytes=socket:{got},log:{logged}"


def qemu_cpu_s():
    # The user and system CPU seconds of QEMU's process, or None where /proc does not give them.
    try:
        with open(f"/proc/{qemu_pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return None


def qemu_threads_s():
    # Each of QEMU's threads, by thread id: its name and its user and system CPU seconds; None
    # where /proc does not give them.
    try:
        tids = os.listdir(f"/proc/{qemu_pid}/task")
    except OSError:
        return None
    got = {}
    for tid in tids:
        try:
            with open(f"/proc/{qemu_pid}/task/{tid}/stat") as f:
                head, tail = f.read().rsplit(")", 1)
            fields = tail.split()
            got[int(tid)] = (head.split("(", 1)[1],
                             (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"))
        except (OSError, IndexError, ValueError):
            pass
    return got


def threads_ran(was, now, quiet):
    # The restart's words for what QEMU's main thread (its id is the process's) and its vCPU
    # threads (named "CPU N/KVM") ran between two qemu_threads_s() readings, quiet seconds apart.
    if not was or not now or qemu_pid not in now:
        return "main_loop_cpu_s=unknown vcpu_cpu_s=unknown pattern=unknown"
    ran = {tid: s - was[tid][1] if tid in was else s for tid, (_, s) in now.items()}
    vcpus = sorted((int(m.group(1)), ran[tid]) for tid, (comm, _) in now.items()
                   if (m := re.fullmatch(r"CPU (\d+)/KVM", comm)))
    main = ran[qemu_pid]
    busy = vcpus and max(s for _, s in vcpus) >= quiet / 2 and main < quiet / 50
    return (f"main_loop_cpu_s={main:.2f}"
            f" vcpu_cpu_s={','.join(f'{s:.2f}' for _, s in vcpus) or 'unknown'}"
            f" pattern={'vcpu-busy-main-loop-idle' if busy else 'other'}")


def connect(path):
    while True:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(path)
            return s
        except OSError:
            if not qemu_alive() or elapsed() > 30:
                say(f"boot_s=none {tally()} result=fail: QEMU"
                    f" {'ended' if not qemu_alive() else 'made no ' + path}")
                sys.exit(1)
            time.sleep(0.2)


serial = connect(os.path.join(sock, f"{name}.serial"))


def reader():
    while True:
        try:
            data = serial.recv(65536)
        except OSError:
            return
        if not data:
            return
        with lock:
            buf.extend(data)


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
    say(f"boot_s=none {tally()} result=fail: QEMU ended")
    sys.exit(1)

if test_disk:
    # TEST ONLY (CHECK_BOOT_TEST_ONLY_STALL, the header): OVMF boots the disk that never returns.
    say("test_only_stall=disk")


def find(pattern, since=0):
    with lock:
        return re.search(pattern, bytes(buf[since:]))


def stalled():
    # A UEFI boot's first attempt: QEMU's serial log holds nothing past OVMF's first line for
    # starting a boot loader, that line or none, and has not grown for STALL_TIMEOUT. QEMU writes
    # the log whether or not the socket is connected, so the check holds from the VM's start.
    if entry == 3 or restarts:
        return False
    try:
        size = os.path.getsize(log_path)
    except OSError:
        return False
    now = time.monotonic()
    if size != log_seen["size"]:
        log_seen.update(size=size, at=now, cpu=qemu_cpu_s(), threads=qemu_threads_s())
        return False
    if now - log_seen["at"] < STALL_TIMEOUT:
        return False
    with open(log_path, "rb") as f:
        data = f.read()
    m = re.search(bds_start, data)
    return m is None or m.end() == len(data)


def check_stall():
    # Called from every loop that waits on the VM: a stalled attempt exits 3, to be booted again.
    if not stalled():
        return
    # Read before the screendump, whose QMP command can wake the VM.
    quiet = time.monotonic() - log_seen["at"]
    cpu, was = qemu_cpu_s(), log_seen["cpu"]
    ran = "unknown" if cpu is None or was is None else f"{cpu - was:.2f}"
    threads = threads_ran(log_seen["threads"], qemu_threads_s(), quiet)
    qmp("screendump", {"filename": os.path.join(out, f"{name}-stall1.ppm")})
    say(f"restart at_s={elapsed():.0f} {tally()} quiet_s={quiet:.0f} qemu_cpu_s={ran} {threads}:"
        f" {STALL_REASON}; booting it again with new UEFI variables, and keeping"
        f" {name}-stall1.serial, .qemu.log and .ppm")
    sys.exit(3)


def wait(pattern, timeout, since=0):
    end = elapsed() + timeout
    while elapsed() < end:
        m = find(pattern, since)
        if m:
            return m
        if not qemu_alive():
            return None
        check_stall()
        time.sleep(0.25)
    return None


def send(text):
    serial.sendall(text.encode())


def qmp_next(got, until):
    # QEMU's next message on the waiter's QMP connection by elapsed() UNTIL, read from its socket
    # (no command waits on the connection by then): a dict, None at the stream's end, or "late".
    # GOT keeps what was read past that message.
    while True:
        line, sep, rest = bytes(got).partition(b"\n")
        if sep:
            got[:] = rest
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                return msg
            continue
        if select.select([qmp_sock], [], [], 0)[0]:
            try:
                data = qmp_sock.recv(65536)
            except OSError:
                data = b""
            if not data:
                return None
            got.extend(data)
        elif elapsed() >= until:
            return "late"
        else:
            time.sleep(0.25)


def power_off():
    # The guest's own power-off: its shell runs the shutdown, and QEMU's SHUTDOWN event must come
    # with the reason guest-shutdown within POWEROFF_TIMEOUT. Under -no-reboot a reboot is a
    # SHUTDOWN too, with the reason guest-reset. Returns whether it passed, and its line's words.
    # The shell execs it, and lets every SysRq key through first (the header says why).
    send("exec sudo -n sh -c 'echo 1 > /proc/sys/kernel/sysrq; exec systemctl poweroff'\r")
    began, got, seen = elapsed(), bytearray(), []
    while True:
        msg = qmp_next(got, began + POWEROFF_TIMEOUT)
        at = elapsed() - began
        if msg == "late":
            qmp_sock.sendall(b'{"execute": "query-status"}\n')
            until = elapsed() + 10
            while (isinstance(msg := qmp_next(got, until), dict)
                   and "return" not in msg and "error" not in msg):
                pass
            status = (msg["return"].get("status", "unknown")
                      if isinstance(msg, dict) and isinstance(msg.get("return"), dict)
                      else "unread")
            # That was QEMU's first QMP command since the shutdown. A SHUTDOWN right after it,
            # with the kernel's `reboot: Power down` long on the console, is a power-off that
            # QEMU's main loop slept on, not a guest that was late.
            asked = elapsed()
            while isinstance(msg := qmp_next(got, asked + 5), dict):
                if msg.get("event") == "SHUTDOWN":
                    seen.append(f"SHUTDOWN {elapsed() - asked:.0f} s after query-status")
                    break
            return False, (f"poweroff_s=none result=fail: guest did not power off within"
                           f" {POWEROFF_TIMEOUT} s of its shutdown (QMP status: {status})"
                           + (f"; events: {','.join(seen)}" if seen else ""))
        if msg is None:
            return False, (f"poweroff_s=none result=fail: QEMU ended {at:.0f} s after the"
                           f" guest's shutdown with no SHUTDOWN event")
        if msg.get("event") == "SHUTDOWN":
            reason = (msg.get("data") or {}).get("reason", "unknown")
            if reason == "guest-shutdown":
                return True, f"poweroff_s={at:.0f} shutdown={reason}"
            return False, (f"poweroff_s=none result=fail: QEMU shut down {at:.0f} s after the"
                           f" guest's shutdown for {reason}, not the guest's power-off")
        if "event" in msg:
            seen.append(msg["event"])


def held_by(text):
    # The words for what the kernel printed at SysRq l, w and t: the programs that still ran, each
    # by its state (D, blocked in the kernel; S, waiting; R, running), kernel threads left out.
    if "sysrq:" not in text:
        return "unknown: the guest's kernel answered no SysRq key"
    tasks = {(state, f"{task}({pid})") for task, state, pid in re.findall(
        r"task:(\S.*?) +state:(\S+) .*?\bpid:(\d+) .*?\bppid:(?!2 )\d+", text)}
    return "; ".join(f"{state} {', '.join(sorted(t for s, t in tasks if s == state))}"
                     for state in sorted({s for s, _ in tasks})) or "no program"


def dump_tasks():
    # A guest that did not power off: its kernel's own answer to SysRq, on the serial console,
    # which entryN.serial keeps whole. 9 sends every kernel message there, l prints the running
    # CPUs' stacks, w the blocked tasks and t every task. Each has 20 s, and ends once the console
    # has been quiet for 2 s.
    mark = len(buf)
    for key in "9lwt":
        qmp("send-key", {"keys": [{"type": "qcode", "data": k} for k in ("alt", "sysrq", key)]})
        began, size, quiet = elapsed(), len(buf), elapsed()
        while elapsed() - quiet < 2 and elapsed() - began < 20:
            time.sleep(0.25)
            if len(buf) != size:
                size, quiet = len(buf), elapsed()
    with lock:
        text = bytes(buf[mark:]).decode(errors="replace").replace("\r", "")
    say(f"poweroff_held_by={held_by(text)}")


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
        check_stall()
        time.sleep(0.25)
    say(f"menu_seen={'yes' if seen else 'no'} keys={'2,ret' if seen else 'none'}"
        f" at_s={elapsed():.0f}")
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
        check_stall()
        time.sleep(0.3)
    typed = " modprobe.blacklist=bochs"
    if seen:
        names = {" ": ["spc"], "=": ["equal"], ".": ["dot"], "_": ["shift", "minus"]}
        for keys in [["tab"]] + [names.get(c, [c]) for c in typed] + [["ret"]]:
            qmp("send-key", {"keys": [{"type": "qcode", "data": k} for k in keys]})
            time.sleep(0.8 if keys == ["tab"] else 0.06)
    sent = f"tab,'{typed.strip()}',ret" if seen else "none"
    say(f"menu_seen={'yes' if seen else 'no'} keys={sent} at_s={elapsed():.0f}")

up = wait(rb"REIMSOS session sway up", SESSION_TIMEOUT)
boot_s = elapsed()
k = find(kernel)
if up is None:
    say(f"boot_s=none {tally()} result=fail: no 'REIMSOS session sway up' in {SESSION_TIMEOUT} s"
        f"{'' if qemu_alive() else ' (QEMU ended)'}")
    qmp("screendump", {"filename": os.path.join(out, f"{name}-end.ppm")})
    sys.exit(1)
installer = wait(rb"REIMSOS installer-window-shown", INSTALLER_TIMEOUT)
qmp("screendump", {"filename": os.path.join(out, f"{name}-session.ppm")})

# liveuser on the serial console's getty, then the reads, each line prefixed with its tag.
mark = len(buf)
send("\r")
if not wait(rb"login: ", LOGIN_TIMEOUT, mark):
    say(f"boot_s={boot_s:.0f} {tally()} result=fail: no login prompt on the serial console")
    sys.exit(1)
mark = len(buf)
send("liveuser\r")
m = wait(rb"(\$ |Password: )", 30, mark)
if m and m.group(1) == b"Password: ":
    mark = len(buf)
    send("\r")
    m = wait(rb"\$ ", 30, mark)
if not m:
    say(f"boot_s={boot_s:.0f} {tally()} result=fail: no shell after the login")
    sys.exit(1)
# The prefix is built in the shell, so its echo never holds it.
# The two module reads ("lsmod", "lsmod-after") read the kernel's own list, /proc/modules, whose
# lines start with the module's name as lsmod's do. lsmod walks each module's holders in /sys and
# prints an error for a module that comes or goes meanwhile ("could not open
# '/sys/module/xfs/holders'"), which the 2>&1 below added to a read that must be "none". A
# /proc/modules that can't be read still shows: grep's error joins the read.
reads = [
    ("cmdline", "cat /proc/cmdline"),
    ("lsmod", "grep -E '^(nouveau|virtio_gpu|i915|xe|amdgpu|bochs) ' /proc/modules || echo none"),
    ("sysmodule", "ls -d /sys/module/nouveau"),
    ("drm", 'for c in /sys/class/drm/card*; do case ${c##*/} in *-*) continue ;; esac; '
            'echo "${c##*/} $(basename "$(readlink -f "$c/device/driver")")"; done'),
    ("modprobe-n", 'modprobe -n -v nouveau; echo "exit=$?"'),
    ("modprobe", 'sudo -n modprobe nouveau; echo "exit=$?"'),
    ("lsmod-after", "grep -E '^nouveau ' /proc/modules || echo none"),
    ("dmesg", "sudo -n dmesg | grep -iE 'nouveau|blacklist|simpledrm|simple-framebuffer|virtio_gpu|"
              "virtio-gpu|efifb|fbcon' | tail -n 30"),
    ("sway", "pgrep -ax sway"),
    ("outputs", 'SWAYSOCK=$(ls /run/user/"$(id -u)"/sway-ipc.*.sock | head -n 1) '
                "swaymsg -p -t get_outputs | head -n 4"),
    ("installer", "pgrep -ax calamares || echo 'not running'; tail -n 5 /tmp/calamares.log"),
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
    say(f"boot_s={boot_s:.0f} {tally()} result=fail: the reads did not end in {READ_TIMEOUT} s")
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
powered_off, poweroff_words = power_off()
say(poweroff_words)
if not powered_off and qemu_alive():
    try:
        qmp("screendump", {"filename": os.path.join(out, f"{name}-poweroff.ppm")})
        dump_tasks()
    except OSError:
        say("poweroff_held_by=unknown: QEMU ended meanwhile")

args = " ".join(got["cmdline"]).split()
drivers = [line.split()[1] for line in got["drm"] if len(line.split()) == 2]
refused = (any(line.startswith("exit=") and line != "exit=0" for line in got["modprobe"])
           and got["lsmod-after"] == ["none"]
           and any(re.search(r"nouveau.*blacklisted", line, re.I) for line in got["dmesg"]))
checks = [("session reaches sway", True), ("the installer's window shows", installer is not None)]
if installer is None:
    for line in got["installer"]:
        say(f"installer: {line}")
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
checks.append(("guest powers off", powered_off))
ok = all(passed for _, passed in checks)
say(f"boot_s={boot_s:.0f} kernel_line={'yes' if k else 'no'} {tally()}"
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
        # QEMU's quit, which a boot whose guest powered off does not need, as QEMU exited then:
        # one that missed a step or whose guest did not power off has failed already.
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
