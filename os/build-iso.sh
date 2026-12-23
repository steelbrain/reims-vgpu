#!/usr/bin/env bash
#
# Builds Reims OS's installer ISO from os/profile with archiso's mkarchiso, on CachyOS's
# repositories and Arch Linux's.
#
#   os/build-iso.sh [--out DIR] [--work DIR] [--repo DIR] [--version VERSION]
#
# It runs as root in an Arch Linux container that may mount (docker's or podman's --privileged,
# as root): mkarchiso's pacstrap mounts proc, sysfs and devtmpfs in the tree it fills. In CI that
# is the Reims OS job of .github/workflows/release.yml, in archlinux:base-devel. By hand:
#
#   docker run --rm --privileged -v "$PWD:/src" archlinux:base-devel /src/os/build-iso.sh --out /src/out
#
# Steps:
#   1. trusts CachyOS's packaging key in the container's pacman keyring: received by its full
#      fingerprint, which gpg checks the key it receives against, and signed locally, so pacman
#      takes CachyOS's packages as it takes Arch Linux's;
#   2. installs archiso from Arch Linux's repositories, after a full upgrade of the container;
#   3. copies os/profile into the work directory and links the systemd units that
#      os/profile/units-enabled names into its root file system, and masks those
#      os/profile/units-masked names (the tree holds no links), and copies reimsos-settings'
#      plymouth theme, the boot splash, into it;
#   3a. checks that the repositories below have every package the installer's packages step
#      installs from them (airootfs/etc/calamares/modules/reimsos-packages-online.conf);
#   3b. where the repositories' cachyos-calamares, the installer, needs an older kpmcore than
#      theirs (Arch Linux moves to a new one before CachyOS builds the installer against it), puts
#      that one, which os/kpmcore-pins names, in a repository of the build's own, ahead of them;
#      then checks that the repositories have every package of the installer's first step,
#      CachyOS's pacstrap, as cachyos-calamares names them;
#   3c. with --repo, os/build-pkgs.sh's repository of Reims OS's own packages, carries them in
#      the live system at /usr/share/reimsos/repo, with the closure of their dependencies from
#      the repositories below, in a repository the live system's pacman.conf names as
#      [reimsos], for the installer, which installs reimsos from it alone, with no network, into
#      the installed system (airootfs/usr/local/bin/reimsos-install-packages); without it the
#      ISO carries none, and its installer stops at that step, saying so;
#   4. runs mkarchiso, which installs os/profile/packages.x86_64 from the repositories
#      os/profile/pacman.conf names, as they are on the build's day: the ISO is not
#      reproducible, and its package list, written beside it, records what it holds; then checks
#      in the live system's tree that the installer and each of its modules load, every library
#      they name found, and fails the build where one is not;
#   5. writes into the out directory the ISO, reimsos-<version>-x86_64.iso (<version> is
#      --version's, a release's version such as 2026-12-06.37a1d7a, else the build's day in UTC,
#      2026.12.06), its package list (.pkgs.txt: the live system's, then the repository's),
#      SHA256SUMS, and for os/check-iso.sh the ISO's kernel and initramfs and the ISO's volume
#      label (iso-label.txt), which its kernel finds the ISO by;
#   6. fails where the ISO is 2 GiB or more, the most a GitHub release takes in one file.
#
# What it reaches: Arch Linux's mirrors (the container's mirrorlist), CachyOS's mirror (the
# profile's pacman.conf), keyserver.ubuntu.com, for CachyOS's key, and archive.archlinux.org,
# where step 3b takes an older kpmcore.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
profile=$here/profile
out=$PWD/out
work=/tmp/reimsos-work
repo=''
version=''

die() {
    echo "build-iso: $*" >&2
    exit 1
}

while (($#)); do
    case $1 in
        --out) out=${2:?--out takes a directory}; shift 2 ;;
        --work) work=${2:?--work takes a directory}; shift 2 ;;
        --repo) repo=$(cd "${2:?--repo takes a directory}" && pwd -P); shift 2 ;;
        --version) version=${2:?--version takes a version}; shift 2 ;;
        -h | --help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d'; exit 0 ;;
        *) die "unknown argument $1 (--out DIR, --work DIR, --repo DIR, --version VERSION)" ;;
    esac
done
# The releases' form: the commit's day in UTC and the first 7 characters of its hash.
[[ -z $version || $version =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}\.[0-9a-f]{7}$ ]] ||
    die "--version $version is not a release's version, yyyy-mm-dd.sha7"

[[ $(id -u) == 0 ]] || die "run it as root, in an Arch Linux container (the header says how)"
[[ -f /etc/arch-release ]] || die "run it in an Arch Linux container: mkarchiso is Arch Linux's"

# CachyOS's packaging key: the one fingerprint cachyos-keyring's cachyos-trusted lists.
cachyos_key=882DCFE48E2051D48E2562ABF3B607488DB35A47
# The most bytes one file of a GitHub release takes: under 2 GiB.
release_file_limit=$((2 * 1024 * 1024 * 1024))

echo "build-iso: trusting CachyOS's packaging key $cachyos_key"
# --init makes the keyring's local secret key, which --lsign-key signs with, where it has none,
# and changes nothing where it has one. archlinux:base-devel ships a keyring with a trust
# database and no secret key, so it is the secret key, not the trust database, that says
# whether the keyring is made.
pacman-key --init
pacman-key --populate archlinux
pacman-key --recv-keys "$cachyos_key" --keyserver hkps://keyserver.ubuntu.com
pacman-key --lsign-key "$cachyos_key"

echo "build-iso: installing archiso"
pacman -Syu --noconfirm --needed archiso

echo "build-iso: assembling the profile in $work"
rm -rf "$work"
mkdir -p "$work"
cp -a "$profile" "$work/profile"
# Each unit os/profile/units-enabled names, linked as `systemctl enable` links it: into the
# wants directory of the target its line names.
while read -r unit target; do
    [[ -z $unit || $unit == \#* ]] && continue
    [[ -n $target ]] || die "units-enabled: $unit names no target"
    from=/usr/lib/systemd/system/$unit
    [[ -f $work/profile/airootfs/etc/systemd/system/$unit ]] && from=/etc/systemd/system/$unit
    mkdir -p "$work/profile/airootfs/etc/systemd/system/$target.wants"
    ln -sfn "$from" "$work/profile/airootfs/etc/systemd/system/$target.wants/$unit"
done < "$profile/units-enabled"
# The boot splash, reimsos-settings' plymouth theme, as the installed system has it: the live
# system's /etc/plymouth/plymouthd.conf names it, and mkinitcpio's plymouth hook puts it in the
# initramfs.
mkdir -p "$work/profile/airootfs/usr/share/plymouth/themes/reimsos"
cp "$here"/pkg/reimsos-settings/plymouth/* "$work/profile/airootfs/usr/share/plymouth/themes/reimsos/"
# Each unit os/profile/units-masked names, masked as `systemctl mask` masks it.
while read -r unit; do
    [[ -z $unit || $unit == \#* ]] && continue
    ln -sfn /dev/null "$work/profile/airootfs/etc/systemd/system/$unit"
done < "$profile/units-masked"

# The installed system's pacman.conf (the installer copies the live system's pacman-more.conf
# there) trusts nothing the live system's own repository has: no SigLevel = Never and no
# [reimsos] section of the image's. The [reimsos] it has once installed is the releases', which the
# installer's last steps add (reimsos-channel).
if grep -Eiq '^[[:space:]]*SigLevel[[:space:]]*=.*Never|reimsos|file://' \
    "$profile/airootfs/etc/pacman-more.conf"; then
    die "airootfs/etc/pacman-more.conf, the installed system's pacman.conf, names SigLevel = Never, reimsos or a file:// server"
fi

# Every package the installer's packages step installs from the repositories (packages@reimsos)
# is in them on the build's day: one renamed or dropped there would end every install at that step.
# Each is a line `      - NAME` of its configuration; firefox-i18n-$LOCALE, which the step names
# by the installed system's language, is left out.
online_conf=$profile/airootfs/etc/calamares/modules/reimsos-packages-online.conf
mapfile -t online < <(sed -n 's/^      - \([a-z0-9][a-z0-9@._+-]*\)$/\1/p' "$online_conf")
((${#online[@]} > 0)) || die "found no package in $online_conf"
online_db=$work/online-db
mkdir -p "$online_db"
pacman --config "$profile/pacman.conf" --dbpath "$online_db" -Sy > /dev/null
pacman --config "$profile/pacman.conf" --dbpath "$online_db" -Sp --print-format '%n' "${online[@]}" > /dev/null ||
    die "the repositories lack a package of $online_conf (pacman's error above)"
echo "build-iso: the repositories have the ${#online[@]} packages the installer's packages step names"

# The installer's partitioning library, kpmcore: cachyos-calamares is linked to one version of it,
# libkpmcore.so.N, and names only `kpmcore` as its dependency, so pacman installs the two together
# whether or not they fit, and an installer whose library is missing never starts. From Arch
# Linux's kpmcore 26.12.0 (libkpmcore.so.14, 2026-12-04) on, the installer needed .so.13.
fit=$work/kpmcore-fit
mkdir -p "$fit/packages" "$fit/calamares"
pacman --config "$profile/pacman.conf" --dbpath "$online_db" -Swdd --noconfirm \
    --cachedir "$fit/packages" cachyos-calamares kpmcore > /dev/null
bsdtar -xf "$fit"/packages/cachyos-calamares-*.pkg.tar.zst -C "$fit/calamares" \
    usr/bin usr/lib etc/calamares/modules/pacstrap.conf
needed=$({ find "$fit/calamares" -type f -exec readelf -d {} + 2> /dev/null || true; } |
    sed -n 's/.*(NEEDED).*\[\(libkpmcore\.so\.[0-9]*\)\].*/\1/p' | sort -u)
[[ $needed =~ ^libkpmcore\.so\.[0-9]+$ ]] ||
    die "cachyos-calamares needs one libkpmcore.so.N, and this one needs: ${needed:-none}"
if bsdtar -tf "$fit"/packages/kpmcore-*.pkg.tar.zst | grep -xF "usr/lib/$needed" > /dev/null; then
    echo "build-iso: the repositories' kpmcore has the installer's $needed"
else
    read -r _ package sum < <(grep "^$needed " "$here/kpmcore-pins") ||
        die "the installer needs $needed, which the repositories' kpmcore lacks and $here/kpmcore-pins does not name"
    echo "build-iso: the repositories' kpmcore lacks the installer's $needed: taking $package"
    older=$work/kpmcore-repo
    mkdir -p "$older"
    curl -fsSL --retry 3 -o "$older/$package" "https://archive.archlinux.org/packages/k/kpmcore/$package"
    echo "$sum  $older/$package" | sha256sum -c - > /dev/null || die "$package is not the file $here/kpmcore-pins names"
    (cd "$older" && repo-add -q kpmcore-fit.db.tar.zst "./$package")
    # Ahead of [cachyos]: pacman takes a package from the first repository that has it. SigLevel =
    # Never: the checksum above has checked the package.
    sed -i "0,/^\[cachyos\]/s||[kpmcore-fit]\nSigLevel = Never\nServer = file://$older\n\n[cachyos]|" \
        "$work/profile/pacman.conf"
fi

# Every package of the installer's first step, CachyOS's pacstrap, is in the repositories too: that
# step comes after the disk is erased. The names are its configuration's basePackages, and those
# its code adds for the kernels, the boot loader, the file system and the processor: every one a
# user of Reims OS's installer can get, so all but the handhelds' (deckify) and bcachefs's, which
# the installer offers nobody. With -w, pacman takes no two of them for a conflict: no user gets
# two boot loaders.
strap=$fit/calamares/usr/lib/calamares/modules/pacstrap/main.py
strap_conf=$fit/calamares/etc/calamares/modules/pacstrap.conf
mapfile -t base < <(sed -n '/^basePackages:/,/^[^ ]/s/^  - \([a-z0-9][a-z0-9@._+-]*\)$/\1/p' "$strap_conf")
mapfile -t added < <(tr '\n' ' ' < "$strap" |
    grep -oE 'base_packages(\.append\(| \+= *\[)[^])]*' | grep -oE '"[a-z0-9@._+-]+"' | tr -d '"' |
    grep -vE 'deckify|bcachefs' | sort -u)
((${#base[@]} > 0)) || die "found no package in cachyos-calamares' pacstrap.conf"
printf '%s\n' "${added[@]}" | grep -xF linux-cachyos > /dev/null ||
    die "found no kernel among the packages cachyos-calamares' pacstrap adds: ${added[*]:-none}"
pacman --config "$profile/pacman.conf" --dbpath "$online_db" -Swp --print-format '%n' \
    "${base[@]}" "${added[@]}" > /dev/null ||
    die "the repositories lack a package of the installer's first step (pacman's error above)"
echo "build-iso: the repositories have the $((${#base[@]} + ${#added[@]})) packages the installer's first step names"

# Reims OS's own packages, for the installer, where --repo gives them, with every package they
# depend on: the repository inside the live system's image, which its pacman.conf names. The
# installer installs reimsos from this repository alone, with no network
# (reimsos-install-packages), so it carries the whole closure of our packages' dependencies, as
# the repositories the ISO is built from have them on the build's day; the installed system's
# own packages meet those it already has. SigLevel = Never: the packages are in the same image as
# that pacman and its keyring, which the ISO's SHA256SUMS covers, so a key would add nothing;
# pacman still checks each package against its database's checksum.
carried=$work/profile/airootfs/usr/share/reimsos/repo
if [[ -n $repo ]]; then
    [[ -f $repo/reimsos.db ]] || die "$repo has no reimsos.db: give os/build-pkgs.sh's --out directory"
    echo "build-iso: carrying the repository $repo, with its packages' dependencies"
    mkdir -p "$carried"
    cp "$repo"/*.pkg.tar.zst "$carried/"
    # The closure, resolved and downloaded on an empty package database, so none counts as
    # installed.
    db=$work/deps-db
    mkdir -p "$db"
    pacman --config "$profile/pacman.conf" --dbpath "$db" -Sy > /dev/null
    mapfile -t deps < <(pacman --config "$profile/pacman.conf" --dbpath "$db" -Up \
        --print-format '%n' "$carried"/*.pkg.tar.zst | grep -vxE 'reimsos|reimsos-settings|reims-vgpu')
    ((${#deps[@]} > 0)) || die "found no dependencies of the packages in $repo"
    pacman --config "$profile/pacman.conf" --dbpath "$db" -Sw --noconfirm --cachedir "$carried" \
        "${deps[@]}" > /dev/null
    rm -f "$carried"/*.sig
    (cd "$carried" && repo-add -q reimsos.db.tar.zst ./*.pkg.tar.zst)
    echo "build-iso: the repository carries $(find "$carried" -name '*.pkg.tar.zst' | wc -l)" \
        "packages, $(du -sm "$carried" | cut -f1) MiB: ours and ${#deps[@]} dependencies"
    printf '%s\n' '' "# Reims OS's own packages, inside this image (os/build-iso.sh --repo)." \
        '[reimsos]' 'SigLevel = Never' 'Server = file:///usr/share/reimsos/repo' \
        >> "$work/profile/airootfs/etc/pacman.conf"
fi

echo "build-iso: running mkarchiso"
mkdir -p "$out"
mkarchiso -v -w "$work/mkarchiso" -o "$work/iso-out" "$work/profile"

# The installer loads: every library that it, its own libraries and its modules name is in the
# live system. A module that does not load ends the installer as it starts.
live=$work/mkarchiso/x86_64/airootfs
mapfile -t installer < <(cd "$live" && find usr/bin/calamares usr/lib/libcalamares*.so* \
    usr/lib/calamares -type f \( -name calamares -o -name '*.so*' \) | sort)
((${#installer[@]} > 1)) || die "found no installer in $live"
missing=$({ chroot "$live" ldd "${installer[@]/#//}" 2>&1 || true; } | awk '
    /^\/.*:$/ { file = $0 }
    /not found/ { print file $0 }')
[[ -z $missing ]] || die "the live system's installer does not load:
$missing"
echo "build-iso: the installer and its libraries and modules, ${#installer[@]} files, find every library"

shopt -s nullglob
isos=("$work"/iso-out/*.iso)
((${#isos[@]} == 1)) || die "mkarchiso wrote ${#isos[@]} ISOs, not one: ${isos[*]}"
iso=${isos[0]}
name=reimsos-${version:-$(date -u +%Y.%m.%d)}-x86_64
mv -f "$iso" "$out/$name.iso"
# The live system's packages, then the repository's, each `name version`.
{
    cat "$work/mkarchiso/iso/arch/pkglist.x86_64.txt"
    if [[ -n $repo ]]; then
        echo "# the repository /usr/share/reimsos/repo, for the installer"
        pacman -Qp "$carried"/*.pkg.tar.zst
    fi
} > "$out/$name.pkgs.txt"

# For os/check-iso.sh, which boots the ISO's kernel directly to measure each session.
boot=$work/mkarchiso/iso/arch/boot/x86_64
cp "$boot/vmlinuz-linux-cachyos" "$boot/initramfs-linux-cachyos.img" "$out/"
# profiledef.sh computes the label from the date; the ISO itself says which one it got.
label=$(xorriso -indev "$out/$name.iso" -pvd_info 2>/dev/null | sed -n 's/^Volume Id *: *//p')
[[ -n $label ]] || die "could not read the ISO's volume label"
echo "$label" > "$out/iso-label.txt"

(cd "$out" && sha256sum -- *.iso *.pkgs.txt vmlinuz-linux-cachyos initramfs-linux-cachyos.img > SHA256SUMS)

size=$(stat -c %s "$out/$name.iso")
echo "build-iso: $out/$name.iso: $size bytes ($((size / 1024 / 1024)) MiB), label $label"
echo "build-iso: $(grep -c '^[^#]' "$out/$name.pkgs.txt") packages"
((size < release_file_limit)) ||
    die "the ISO is $size bytes: a GitHub release takes files under 2 GiB ($release_file_limit bytes)"
