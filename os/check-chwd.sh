#!/usr/bin/env bash
#
# Checks what the installer's driver step gives an NVIDIA card. That step runs CachyOS's chwd
# (`chwd --autoconfigure` in the installed system, after pacstrap), and this check uses the ISO's
# own chwd and its profiles, read from the ISO's root file system, against the package
# repositories as they are on the build's day. It needs no GPU: the cards are fake.
#
#   os/check-chwd.sh ISO_DIR OUT_DIR
#
# ISO_DIR holds one reimsos-*.iso (os/build-iso.sh's out directory). OUT_DIR, new or empty, gets
# chwd's listing, the packages' closure, the module's modinfo and summary.txt.
#
# It runs as root in an Arch Linux container that may mount (docker's or podman's --privileged),
# as os/build-iso.sh does, after a `pacman -Syu`: it installs the tools it reads the ISO with
# and the libraries the ISO's chwd links, adds the ISO's CachyOS keyring to the container's
# pacman keyring, and mounts, in a mount namespace of its own, a fake PCI tree over
# /sys/bus/pci/devices. In CI that is the Reims OS job of .github/workflows/release.yml.
#
# The checks, each one line `REIMSOS-CHWD-CHECK ... result=pass|fail|named`:
#   1. chwd's profile for four fake NVIDIA cards, from `chwd --list` (the highest priority is
#      the profile --autoconfigure installs), with the chassis read as a desktop's: a Turing
#      card (10de:1e87) and a 50-series card (10de:2d05) get nvidia-open-dkms, NVIDIA's open
#      modules, or the check fails; a Pascal card (10de:1b80) and a Fermi card (10de:06c0) get
#      the profile chwd names, printed (CachyOS's choice: 580xx's closed driver, and nouveau);
#   2. nvidia-open-dkms's packages, with those its conditional_packages script names for the
#      kernels the installed system has when chwd runs (pacstrap's linux-cachyos and
#      linux-cachyos-lts; os/profile/airootfs/usr/local/bin/reimsos-kernels removes the LTS
#      kernel and its modules after chwd), resolve with their dependencies in the repositories
#      the live system's pacman.conf names (pacman -Sp);
#   3. the prebuilt module of the ISO's kernel, <pkgbase>-nvidia-open (linux-cachyos-nvidia-open),
#      downloaded alone: its nvidia.ko's vermagic names the kernel version the ISO's root file
#      system has (usr/lib/modules/<version>), so a kernel whose module is not yet built fails.
# It exits 1 where a check fails, and prints summary.txt either way.
#
# What it reaches: Arch Linux's mirrors and CachyOS's, as the live system's pacman.conf names
# them.
set -euo pipefail

die() {
    echo "check-chwd: $*" >&2
    exit 1
}

(($# == 2)) || die "usage: os/check-chwd.sh ISO_DIR OUT_DIR"
src=$(cd "$1" && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
[[ -z $(ls -A "$out") ]] || die "$out is not empty"
[[ $(id -u) == 0 ]] || die "run it as root, in an Arch Linux container that may mount (the header says how)"
[[ -f /etc/arch-release ]] || die "run it in an Arch Linux container: it reads the ISO with Arch Linux's pacman"

shopt -s nullglob
isos=("$src"/reimsos-*.iso)
((${#isos[@]} == 1)) || die "$src holds ${#isos[@]} reimsos-*.iso, not one"
iso=${isos[0]}

summary=$out/summary.txt
failed=0
# say WORDS...: a check's line, on the terminal and in summary.txt.
say() {
    echo "REIMSOS-CHWD-CHECK $*" | tee -a "$summary"
}
# fail WHY: a line saying why the check stops, then exits 1.
fail() {
    say "result=fail: $*"
    echo "FAIL" | tee -a "$summary"
    exit 1
}

# squashfs-tools and xorriso read the ISO; python reads the profiles; pciutils, libusb and lua
# are chwd's dependencies, as its package names them.
pacman -S --noconfirm --needed squashfs-tools libisoburn python pciutils libusb lua > /dev/null

work=$(mktemp -d "${TMPDIR:-/tmp}/check-chwd.XXXXXX")
trap 'rm -rf "$work"' EXIT

# The live system's root file system, read in place: airootfs.sfs starts at the ISO block
# xorriso reports for it.
sfs=/arch/x86_64/airootfs.sfs
lba=$(xorriso -indev "$iso" -find "$sfs" -exec report_lba -- 2> /dev/null |
    awk -F, '/^File data lba:/ {gsub(/ /, "", $2); print $2; exit}')
[[ $lba =~ ^[0-9]+$ ]] || fail "xorriso found no $sfs in $(basename "$iso")"
root=$work/root
unsq=(unsquashfs -offset "$((lba * 2048))" -no-xattrs -q)
"${unsq[@]}" -d "$root" "$iso" usr/bin/chwd var/lib/chwd var/lib/pacman/local etc/pacman.conf \
    etc/pacman.d usr/share/pacman/keyrings 'usr/lib/modules/*/pkgbase' > /dev/null ||
    fail "unsquashfs could not read $sfs at block $lba"
chwd=$root/usr/bin/chwd
profiles=$root/var/lib/chwd/db/pci/graphic_drivers/profiles.toml
[[ -x $chwd && -f $profiles ]] || fail "the ISO has no chwd or no graphic_drivers/profiles.toml"
missing=$(ldd "$chwd" | grep 'not found' || true)
[[ -z $missing ]] || fail "the ISO's chwd lacks libraries here: $missing"
chwd_pkg=$(find "$root/var/lib/pacman/local" -maxdepth 1 -name 'chwd-[0-9]*' -printf '%f\n')
say "chwd=$("$chwd" --version | awk '{print $2}') package=${chwd_pkg:-none}" \
    "profiles_sha256=$(sha256sum "$profiles" | cut -c1-16)"

# The ISO's kernel: the version directory holding vmlinuz, and its pkgbase.
kver=$("${unsq[@]}" -l "$iso" usr/lib/modules 2> /dev/null |
    sed -n 's|^squashfs-root/usr/lib/modules/\([^/]*\)/vmlinuz$|\1|p')
[[ -n $kver && $kver != *$'\n'* ]] || fail "the ISO's root file system has not one kernel: '${kver//$'\n'/ }'"
kbase=$(< "$root/usr/lib/modules/$kver/pkgbase")
say "iso_kernel=$kver pkgbase=$kbase"

# 1. chwd's profile for each fake card: a PCI tree of our own over /sys/bus/pci/devices, the
# ISO's profiles over /var/lib/chwd and, where the host has one, a desktop's chassis type (3)
# over its DMI chassis_type, which selects the laptops' .prime profiles: all in a mount
# namespace of this command alone.
pci=$work/pci
# card ADDRESS DEVICE: an NVIDIA VGA controller (class 030000) at ADDRESS, with its config space.
card() {
    local d=$pci/$1 lo=${2:2:2} hi=${2:0:2}
    mkdir -p "$d"
    printf '0x10de\n' > "$d/vendor"
    printf '0x%s\n' "$2" > "$d/device"
    printf '0x030000\n' > "$d/class"
    printf '0x10de\n' > "$d/subsystem_vendor"
    printf '0x0000\n' > "$d/subsystem_device"
    printf '0x00\n' > "$d/revision"
    printf '0\n' > "$d/irq"
    : > "$d/resource"
    { printf '%b' "\\xde\\x10\\x$lo\\x$hi"; head -c 7 /dev/zero; printf '\x03'; head -c 244 /dev/zero; } > "$d/config"
}
# address device generation assert
cards=(
    "0000:01:00.0 1e87 Turing nvidia-open-dkms"
    "0000:02:00.0 2d05 50-series nvidia-open-dkms"
    "0000:03:00.0 1b80 Pascal -"
    "0000:04:00.0 06c0 Fermi -"
)
for c in "${cards[@]}"; do
    read -r addr dev _ _ <<< "$c"
    card "$addr" "$dev"
done
chassis=$(readlink -f /sys/class/dmi/id/chassis_type 2> /dev/null || true)
[[ -f $chassis ]] || chassis=''
printf '3\n' > "$work/chassis_type"
mkdir -p /var/lib/chwd
rc=0
# shellcheck disable=SC2016 # the inner shell expands its own arguments
unshare --mount --propagation private bash -c '
    set -e
    mount --bind "$1" /sys/bus/pci/devices
    mount --bind "$2" /var/lib/chwd
    [[ -z $3 ]] || mount --bind "$4" "$3"
    echo "chassis_type $(cat /sys/class/dmi/id/chassis_type 2> /dev/null || echo none)"
    lspci -nn
    exec "$5" --list' _ "$pci" "$root/var/lib/chwd" "$chassis" "$work/chassis_type" "$chwd" \
    > "$out/chwd-list.txt" 2>&1 || rc=$?
((rc == 0)) || fail "chwd --list on the fake cards exited $rc (a container that may not mount?):" \
    "$(tail -n 3 "$out/chwd-list.txt" | tr '\n' ' ')"
# Each card's profiles, `ADDRESS NAME PRIORITY` a line, from chwd's tables.
python3 -I - "$out/chwd-list.txt" > "$work/choice.txt" << 'PY'
import re, sys
addr = None
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = re.match(r"^> (\S+) \(", line)
    if m:
        addr = m.group(1)
        continue
    m = re.match(r"^│ (\S+)\s+┆\s+(\d+)\s+│", line)
    if m and addr:
        print(addr, m.group(1), m.group(2))
PY
for c in "${cards[@]}"; do
    read -r addr dev gen want <<< "$c"
    best=$(awk -v a="$addr" '$1 == a {print $3, $2}' "$work/choice.txt" | sort -rn | head -n 1)
    all=$(awk -v a="$addr" '$1 == a {printf "%s%s:%s", (n++ ? "," : ""), $2, $3}' "$work/choice.txt")
    prof=${best#* }
    if [[ -z $best ]]; then
        say "pci=10de:$dev gen=$gen profile=none result=fail: chwd lists no profile"
        failed=1
    elif [[ $want == - ]]; then
        say "pci=10de:$dev gen=$gen profile=$prof listed=$all result=named"
    elif [[ $prof == "$want" ]]; then
        say "pci=10de:$dev gen=$gen profile=$prof listed=$all result=pass"
    else
        say "pci=10de:$dev gen=$gen profile=$prof listed=$all result=fail: not $want"
        failed=1
    fi
done
if [[ -n $chassis ]]; then
    say "chassis_type=$(< "$chassis") read_as=3"
else
    say "chassis_type=none"
fi

# 2. nvidia-open-dkms's packages, with its conditional_packages script's, run in a mount
# namespace whose /usr/lib/modules holds a pkgbase file for each kernel chwd meets at install.
python3 -I - "$profiles" "$work" << 'PY'
import sys, tomllib
p = tomllib.load(open(sys.argv[1], "rb"))["nvidia-open-dkms"]
open(sys.argv[2] + "/packages.txt", "w").write(p["packages"] + "\n")
open(sys.argv[2] + "/conditional.sh", "w").write(p.get("conditional_packages", ""))
PY
for k in linux-cachyos linux-cachyos-lts; do
    mkdir -p "$work/modules/$k"
    echo "$k" > "$work/modules/$k/pkgbase"
done
mkdir -p /usr/lib/modules
# shellcheck disable=SC2016 # the inner shell expands its own arguments
cond=$(unshare --mount --propagation private bash -c 'set -e
    mount --bind "$1" /usr/lib/modules
    bash "$2"' _ "$work/modules" "$work/conditional.sh") || fail "nvidia-open-dkms's conditional_packages failed"
read -ra extra <<< "$cond"
read -ra want < "$work/packages.txt"
want+=("${extra[@]}")
say "profile=nvidia-open-dkms conditional=$(IFS=,; echo "${extra[*]}") packages=${#want[@]}"

# The repositories the live system's pacman.conf names, but its own [reimsos], with its
# mirror lists, in a package database of this check's.
conf=$work/pacman.conf
sed -e '/^# Reims OS.s own packages/,$d' -e "s|^Include *= */etc/pacman.d/|Include = $root/etc/pacman.d/|" \
    "$root/etc/pacman.conf" > "$conf"
grep -q '^\[reimsos\]' "$conf" && fail "could not leave [reimsos] out of the live system's pacman.conf"
cp "$root"/usr/share/pacman/keyrings/cachyos* /usr/share/pacman/keyrings/
pacman-key --init > /dev/null 2>&1
pacman-key --populate archlinux cachyos > /dev/null 2>&1 || fail "could not add the ISO's CachyOS keyring"
P=(pacman --config "$conf" --dbpath "$work/db" --cachedir "$work/cache" --logfile "$work/pacman.log" --noconfirm)
mkdir -p "$work/db" "$work/cache"
"${P[@]}" -Sy > /dev/null || fail "could not read the repositories' databases"
if "${P[@]}" -Sp --print-format '%r %n %v' "${want[@]}" > "$out/closure.txt" 2>&1; then
    for n in "${want[@]}"; do
        line=$(awk -v n="$n" '$2 == n {print $1 "/" $2 " " $3}' "$out/closure.txt")
        echo "  ${line:-$n (provided by another)}" | tee -a "$summary"
    done
    say "profile=nvidia-open-dkms resolve=yes closure=$(grep -c . "$out/closure.txt") result=pass"
else
    sed 's/^/  /' "$out/closure.txt" | grep -E 'error|warning' | tee -a "$summary"
    say "profile=nvidia-open-dkms resolve=no result=fail: pacman -Sp's errors above"
    failed=1
fi

# 3. The ISO's kernel's prebuilt module, against the kernel's version.
mod=$kbase-nvidia-open
if "${P[@]}" -Swdd "$mod" > "$work/download.txt" 2>&1; then
    pkgs=("$work"/cache/"$mod"-[0-9]*.pkg.tar.zst)
    mkdir -p "$work/mod"
    bsdtar -xf "${pkgs[0]}" -C "$work/mod" usr/lib/modules
    kos=("$work"/mod/usr/lib/modules/*/*/nvidia.ko*)
    if ((${#kos[@]} == 1)); then
        modinfo "${kos[0]}" > "$out/modinfo.txt"
        vermagic=$(modinfo -F vermagic "${kos[0]}" | sed 's/ *$//')
        moddir=${kos[0]#"$work"/mod/usr/lib/modules/}
        echo "  ${pkgs[0]##*/}: ${moddir}" | tee -a "$summary"
        if [[ ${vermagic%% *} == "$kver" ]]; then
            say "module=$mod vermagic='$vermagic' iso_kernel=$kver result=pass"
        else
            say "module=$mod vermagic='$vermagic' iso_kernel=$kver result=fail: built for another kernel"
            failed=1
        fi
    else
        say "module=$mod result=fail: its package holds ${#kos[@]} nvidia.ko"
        failed=1
    fi
else
    sed 's/^/  /' "$work/download.txt" | tee -a "$summary"
    say "module=$mod result=fail: could not download it"
    failed=1
fi

if ((failed == 0)); then
    echo "PASS" | tee -a "$summary"
else
    echo "FAIL" | tee -a "$summary"
fi
exit "$failed"
