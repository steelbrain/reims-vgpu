#!/bin/bash
# hwsim.sh: AWDL's radio service on made-up Wi-Fi cards (mac80211_hwsim), in a throwaway KVM guest that runs tools/hwsim-guest.sh as root.
# The guest boots this machine's own kernel and sees its files read-only (9p, with this user's rights) under a layer in its own RAM, so it
# has the machine's own NetworkManager, systemd and iw. Nothing is installed, no root is used, and no radio of the machine's is touched.
#   QEMU=qemu-system-x86_64 BIN=target/debug tools/hwsim.sh
# BIN has reims-vgpu-awdl-radio and reims-vgpu-awdl-radio-try (cargo build -p reims-vgpu-awdl-radio --features testkit). TESTS, where given,
# is reims-vgpu-wireless's test program (cargo test -p reims-vgpu-wireless --lib --no-run), whose two guests then meet over the cards too.
# JUST=guard runs the cases of which cards are tried and which never again (15 to 17 and 22) and no others, and JUST=joins those of a network that is
# joined beside the link (18 to 21), JUST=joined 18 and 19 alone, JUST=ends a link that ends as a search of the computer's does (29) and one whose group owner another program takes down (31), JUST=downs 31 alone, JUST=unshown the same with a driver that was not shown to keep both (23), and JUST=roams
# a connected computer that goes to another access point, and an access point that goes to another channel (24 to 27). A run without it leaves them out.
# JUST=elsewhere runs the case of nodes that meet elsewhere than on a connection's channel 149 alone (28), which a run without it has too.
# Last line: RH_OK, RH_NOT_RUN: why, RH_FAILED: why.
set -uo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin LC_ALL=C
no() { echo "RH_NOT_RUN: $*"; exit 2; }
[ "$(id -u)" != 0 ] || no "this is root"
HERE=$(cd "$(dirname "$0")" && pwd) Q=${QEMU:-qemu-system-x86_64} BIN=${BIN:?} K=/usr/lib/modules/$(uname -r)
O=$(mktemp -d "${TMPDIR:-/var/tmp}/awdl-hwsim.XXXXXX") || no "no scratch directory"
trap 'rm -rf -- "$O"' EXIT
echo "RH kernel $(uname -r), $(. /etc/os-release; echo "$ID")"
[ -r "$K/vmlinuz" ] || no "no readable kernel"; [ -w /dev/kvm ] || no "no /dev/kvm"
"$Q" --version | head -1 || no "QEMU does not start"
mkdir -p "$O/share"
cp "$HERE/hwsim-guest.sh" "$HERE/hwsim-leaves.awk" "$HERE/hwsim-stopped.awk" "$HERE/hwsim-traced.awk" "$BIN/reims-vgpu-awdl-radio" "$BIN/reims-vgpu-awdl-radio-try" "$O/share/" || no "the programs"
[ -z "${TESTS:-}" ] || cp "$TESTS" "$O/share/wireless-tests" || no "the wireless tests"
strip "$O"/share/reims-vgpu-awdl-radio* "$O/share/wireless-tests" 2> /dev/null
[ -z "${JUST:-}" ] || : > "$O/share/just-$JUST"
cat > "$O/init" <<'I'
#!/bin/bash
export PATH=/bin
mount -t proc proc /proc; mount -t sysfs sysfs /sys; mount -t devtmpfs dev /dev
for m in $(cat /modules); do insmod "/m/$m.ko" || echo "init: insmod $m failed"; done
mount -t 9p -o trans=virtio,version=9p2000.L,ro,cache=loose,msize=262144 nodefs /ro || exec bash
mount -t tmpfs -o size=700m tmpfs /rw; mkdir /rw/u /rw/w
mount -t overlay -o lowerdir=/ro,upperdir=/rw/u,workdir=/rw/w overlay /new || exec bash
echo -n > /new/etc/fstab
# The node's own additions to every boot, gone from the guest's layer: they wait for the node's hardware.
rm -rf /new/etc/systemd/system/sockets.target.wants /new/etc/systemd/system/timers.target.wants /new/etc/systemd/system/basic.target.wants /new/etc/systemd/system/sysinit.target.wants
mkdir -p /new/rvg /new/etc/systemd/system /new/etc/systemd/journald.conf.d /new/etc/NetworkManager/conf.d /new/etc/rvg-nm
cp /share/* /new/rvg/
echo rvg-guest > /new/etc/hostname
printf '[Journal]\nStorage=volatile\nRateLimitBurst=0\n' > /new/etc/systemd/journald.conf.d/99-rvg.conf
printf '[keyfile]\npath=/etc/rvg-nm\n[device]\nwifi.scan-rand-mac-address=no\n' > /new/etc/NetworkManager/conf.d/99-rvg.conf
chmod 700 /new/etc/rvg-nm; chmod 600 /new/etc/NetworkManager/conf.d/99-rvg.conf
cat > /new/etc/systemd/system/rvg.target <<'U'
[Unit]
Requires=basic.target
Wants=NetworkManager.service rvg.service
After=basic.target
AllowIsolate=yes
U
cat > /new/etc/systemd/system/rvg.service <<'U'
[Unit]
After=NetworkManager.service dbus.socket basic.target
[Service]
ExecStart=/bin/bash /rvg/hwsim-guest.sh
ExecStopPost=/bin/bash -c "sleep 1; systemctl poweroff -ff"
StandardOutput=tty
StandardError=tty
TTYPath=/dev/ttyS1
U
umount /proc /sys
exec switch_root /new /usr/lib/systemd/systemd
I
cat > "$O/mk.py" <<'P'
import os, subprocess, sys
k, o = sys.argv[1:3]
deps = {a.strip(): b.split() for a, b in (l.split(':', 1) for l in open(k + '/modules.dep') if ':' in l)}
base = lambda m: os.path.basename(m).split('.ko')[0].replace('-', '_')
builtin = {base(l.strip()) for l in open(k + '/modules.builtin')}
order = []
def visit(m):
    if m not in order:
        for d in reversed(deps[m]):
            visit(d)
        order.append(m)
for want in ('virtio_pci', '9pnet_virtio', '9p', 'overlay', 'dummy'):
    hits = [m for m in deps if base(m) == want]
    if hits:
        visit(hits[0])
    elif want not in builtin:
        sys.exit('no module ' + want)
entries = [(d, 0o040755, b'', (0, 0)) for d in 'bin dev proc sys ro rw new m share'.split()]
entries.append(('dev/console', 0o020600, b'', (5, 1)))
have = {e[0] for e in entries}
def add(path, src, mode=0o100755):
    path = path.lstrip('/')
    if path in have:
        return
    d = ''
    for part in path.split('/')[:-1]:
        d = (d + '/' + part).lstrip('/')
        if d not in have:
            have.add(d); entries.append((d, 0o040755, b'', (0, 0)))
    have.add(path); entries.append((path, mode, src if isinstance(src, bytes) else open(os.path.realpath(src), 'rb').read(), (0, 0)))
for tool in 'bash mount umount insmod switch_root mkdir cp cat chmod rm'.split():
    real = '/usr/bin/' + tool
    add('bin/' + tool, real)
    for l in subprocess.run(['ldd', real], capture_output=True, text=True, check=True).stdout.splitlines():
        w = l.split()
        if 'vdso' in w[0]:
            continue
        if '=>' in w:
            add(w[2], w[2])
        if w[0].startswith('/'):
            add(w[0], w[0])
for m in order:
    src = k + '/' + m
    add('m/' + base(m) + '.ko', subprocess.run(['zstd', '-dcq', src], capture_output=True, check=True).stdout if m.endswith('.zst') else src, 0o100644)
add('modules', ''.join(base(m) + '\n' for m in order).encode(), 0o100644)
add('init', o + '/init')
for f in os.listdir(o + '/share'):
    add('share/' + f, o + '/share/' + f)
blob = bytearray()
pad = lambda n: b'\0' * (-n % 4)
for ino, (path, mode, data, (a, b)) in enumerate(entries + [('TRAILER!!!', 0, b'', (0, 0))], 1):
    name = path.encode() + b'\0'
    head = b'070701' + b''.join(b'%08x' % v for v in (ino, mode, 0, 0, 1, 0, len(data), 0, 0, a, b, len(name), 0))
    blob += head + name + pad(len(head) + len(name)) + data + pad(len(data))
open(o + '/initrd', 'wb').write(blob)
print('RH first files', len(entries), 'of', len(blob), 'bytes, modules', ' '.join(base(m) for m in order))
P
python3 -I "$O/mk.py" "$K" "$O" || no "the guest's first files"
echo "RH_GUEST"; : > "$O/result.log"
tail -n +1 -f "$O/result.log" 2> /dev/null | sed -u 's|\r||g' & TAIL=$!
timeout "${VMTIME:-860}" "$Q" -accel kvm -cpu host -smp 2 -m 1536 -M q35 -nodefaults -display none -no-reboot -nic none \
  -kernel "$K/vmlinuz" -initrd "$O/initrd" -append "console=ttyS0 panic=-1 systemd.unit=rvg.target systemd.mask=systemd-modules-load.service systemd.firstboot=off systemd.show_status=auto" \
  -fsdev local,id=n,path=/,security_model=none,readonly=on,multidevs=remap -device virtio-9p-pci,fsdev=n,mount_tag=nodefs \
  -chardev "file,id=c,path=$O/console.log" -serial chardev:c -chardev "file,id=r,path=$O/result.log" -serial chardev:r < /dev/null > "$O/qemu.log" 2>&1
r=$?; sleep 2; pkill -P $$ -x tail; wait "$TAIL"
echo "RH QEMU ended with $r"; cat "$O/qemu.log"
echo "RH_CONSOLE (its last lines)"; tr -d '\r' < "$O/console.log" | tail -60 | cut -c1-200
L=$(tr -d '\r' < "$O/result.log" | grep '^RH_DONE' | tail -1)
[ "$L" = RH_DONE_OK ] && { echo RH_OK; exit 0; }
[[ $L != RH_DONE_BUSY* ]] || no "nothing is red, but ${L#* } of its checks had no verdict: node too busy"
echo "RH_FAILED: ${L:-the guest did not finish}"; exit 1
