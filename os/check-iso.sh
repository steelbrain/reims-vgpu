#!/usr/bin/env bash
#
# The lab check of Reims OS's installer ISO, os/build-iso.sh's out directory, in headless QEMU
# VMs on a Linux host with KVM. It installs nothing and needs no GPU: the VMs' screen is
# virtio-vga, which the guest's Mesa draws on with its CPU (llvmpipe).
#
#   os/check-iso.sh ISO_DIR OUT_DIR
#
# ISO_DIR holds build-iso.sh's files: one reimsos-*.iso, vmlinuz-linux-cachyos,
# initramfs-linux-cachyos.img and iso-label.txt. OUT_DIR, new or empty, gets each run's serial
# console log, QEMU's log, the installer's screendump and summary.txt.
#
# Environment: QEMU, the qemu-system-x86_64 to run (default: reims-ctl's install's,
# ~/.local/share/reims-ctl/qemu/current/bin/qemu-system-x86_64); its install's
# share/qemu/edk2-x86_64-code.fd is the UEFI firmware. VM_MIB (default 4096) and VM_CPUS
# (default 4) size each VM.
#
# Runs, one at a time, each ended through QMP once its marker is in:
#   1. installer: the ISO booted as a disc through UEFI (OVMF), its default entry (the Hyprland
#      session), until the session reports the installer's window (REIMSOS
#      installer-window-shown) and the memory 60 s after. The firmware's variables start empty,
#      which OVMF formats (measured: it then boots the disc). QEMU refuses this firmware file as
#      a ROM (-bios), so there is no other route.
#   2. idle-hyprland, idle-sway: the ISO's kernel booted directly, with reimsos.measure=1, so
#      the session starts no installer and reports its memory 120 s after it starts.
# Each run takes a screendump of the VM's screen every 3 minutes and at its end
# (NAME-SECONDS.ppm), and prints a line a minute while it waits, with the time the kernel
# started once it has: its first line on the serial console. The kernel prints only its
# warnings there at its default console level, so that line is the first warning, such as
# `virt/tdx: TDX not supported`, a fraction of a second after it starts.
# The ISO must be under 2 GiB, the most a GitHub release takes in one file. It exits 1 where a
# run misses its marker or the ISO is too large, and prints summary.txt either way.
set -euo pipefail

die() {
    echo "check-iso: $*" >&2
    exit 1
}

(($# == 2)) || die "usage: os/check-iso.sh ISO_DIR OUT_DIR"
src=$(cd "$1" && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
[[ -z $(ls -A "$out") ]] || die "$out is not empty"

qemu=${QEMU:-$HOME/.local/share/reims-ctl/qemu/current/bin/qemu-system-x86_64}
[[ -x $qemu ]] || die "no QEMU at $qemu (set QEMU)"
code=$(dirname "$(dirname "$qemu")")/share/qemu/edk2-x86_64-code.fd
[[ -f $code ]] || die "no UEFI firmware at $code"
[[ -r /dev/kvm && -w /dev/kvm ]] || die "this host gives no KVM (/dev/kvm)"
mib=${VM_MIB:-4096}
cpus=${VM_CPUS:-4}

shopt -s nullglob
isos=("$src"/reimsos-*.iso)
((${#isos[@]} == 1)) || die "$src holds ${#isos[@]} reimsos-*.iso, not one"
iso=${isos[0]}
kernel=$src/vmlinuz-linux-cachyos
initrd=$src/initramfs-linux-cachyos.img
[[ -f $kernel && -f $initrd && -f $src/iso-label.txt ]] ||
    die "$src lacks the ISO's kernel, initramfs or iso-label.txt"
label=$(< "$src/iso-label.txt")

summary=$out/summary.txt
note() {
    echo "$*" | tee -a "$summary"
}
failed=0

size=$(stat -c %s "$iso")
note "iso $(basename "$iso") $size bytes ($((size / 1024 / 1024)) MiB), label $label"
if ((size >= 2 * 1024 * 1024 * 1024)); then
    note "FAIL the ISO is 2 GiB or more"
    failed=1
fi

# One QMP command to the VM at socket $1: qmp SOCKET COMMAND [JSON_ARGUMENTS].
qmp() {
    python3 -I - "$@" <<'PY'
import json, socket, sys
sock, command = sys.argv[1], sys.argv[2]
arguments = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(30)
s.connect(sock)
f = s.makefile("rw")
f.readline()
def ask(execute, args=None):
    msg = {"execute": execute}
    if args is not None:
        msg["arguments"] = args
    f.write(json.dumps(msg) + "\n")
    f.flush()
    while True:
        line = f.readline()
        if not line:
            return None
        reply = json.loads(line)
        if "return" in reply or "error" in reply:
            return reply
ask("qmp_capabilities")
reply = ask(command, arguments)
if reply is not None and "error" in reply:
    sys.exit(f"qmp {command}: {reply['error']}")
PY
}

# Runs one VM: run NAME TIMEOUT_S PATTERN QEMU_ARGUMENT... Waits until the serial console's log
# holds a line matching PATTERN (grep -E), at most TIMEOUT_S seconds, or until QEMU ends;
# returns 0 if the line came. Meanwhile it prints a line a minute and takes a screendump every
# 3 minutes. The VM stays up for the caller, which ends it with `stop NAME`.
run() {
    local name=$1 timeout=$2 pattern=$3
    shift 3
    local serial=$out/$name.serial kernel_at=""
    : > "$serial"
    "$qemu" -name "reimsos-check-$name" \
        -machine q35,accel=kvm -cpu host -smp "$cpus" -m "$mib" \
        -device virtio-vga -display none \
        -nic user,model=virtio-net-pci \
        -serial "file:$serial" \
        -qmp "unix:$out/$name.qmp,server=on,wait=off" \
        -pidfile "$out/$name.pid" \
        -no-reboot \
        "$@" > "$out/$name.qemu.log" 2>&1 &
    # QEMU's own pid, which `stop` also reads from the pidfile: one that fails as it starts
    # writes none.
    local qemu_pid=$! start=$SECONDS elapsed
    while :; do
        elapsed=$((SECONDS - start))
        if [[ -z $kernel_at ]] && grep -qaE '\[ *[0-9]+\.[0-9]{6}\] ' "$serial"; then
            kernel_at=$elapsed
            note "$name: the kernel started (serial console) by $kernel_at s"
        fi
        if grep -qaE "$pattern" "$serial"; then
            note "$name: marker after $elapsed s"
            shot "$name" "$elapsed"
            return 0
        fi
        if ! kill -0 "$qemu_pid" 2>/dev/null; then
            note "$name: QEMU ended after $elapsed s: $(tr '\n' ' ' < "$out/$name.qemu.log")"
            return 1
        fi
        if ((elapsed >= timeout)); then
            note "$name: no marker in $timeout s"
            shot "$name" "$elapsed"
            return 1
        fi
        if ((elapsed > 0 && elapsed % 60 < 2)); then
            echo "check-iso: $name: waiting, $elapsed s, serial $(wc -c < "$serial") bytes," \
                "last: $(grep -a '^REIMSOS ' "$serial" | tail -n 1)"
        fi
        if ((elapsed > 0 && elapsed % 180 < 2)); then
            shot "$name" "$elapsed"
        fi
        sleep 2
    done
}

# A screendump of VM NAME's screen at SECONDS into its run: NAME-SECONDS.ppm.
shot() {
    qmp "$out/$1.qmp" screendump "{\"filename\": \"$out/$1-$2.ppm\"}" 2>/dev/null ||
        echo "check-iso: $1: no screendump at $2 s"
}

# Ends the VM NAME: QMP's quit, then its pid (this script's own QEMU) after 15 s.
stop() {
    local name=$1 pid
    qmp "$out/$name.qmp" quit 2>/dev/null || true
    pid=$(cat "$out/$name.pid" 2>/dev/null || true)
    for _ in $(seq 15); do
        [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null || return 0
        sleep 1
    done
    kill "$pid" 2>/dev/null || true
}

# The lines the session wrote for a run, into the summary.
report() {
    grep -a '^REIMSOS ' "$out/$1.serial" | sed "s/^/$1: /" | tee -a "$summary" || true
}

# 1. The installer, through UEFI.
vars=$out/installer-vars.fd
head -c 540672 /dev/zero > "$vars"
run installer 900 '^REIMSOS (MEM session=[a-z]+ phase=installer|installer-window-missing|session .* ended)' \
    -drive "if=pflash,format=raw,readonly=on,file=$code" -drive "if=pflash,format=raw,file=$vars" \
    -cdrom "$iso" -boot d || true
stop installer
report installer
grep -qa '^REIMSOS installer-window-shown' "$out/installer.serial" || {
    note "FAIL installer: the installer's window did not show"
    failed=1
}

# 2. Each session's idle memory, with no installer.
for session in hyprland sway; do
    name=idle-$session
    run "$name" 420 "^REIMSOS (MEM session=$session phase=idle|session .* ended)" \
        -kernel "$kernel" -initrd "$initrd" -cdrom "$iso" \
        -append "archisobasedir=arch archisolabel=$label console=ttyS0,115200 console=tty0 reimsos.session=$session reimsos.measure=1" ||
        true
    stop "$name"
    report "$name"
    grep -qa "^REIMSOS MEM session=$session phase=idle" "$out/$name.serial" || {
        note "FAIL $name: no idle memory line"
        failed=1
    }
done

note "VMs: $mib MiB, $cpus CPUs, KVM, virtio-vga with no GPU"
if ((failed == 0)); then
    note "PASS"
else
    note "FAIL"
fi
exit "$failed"
