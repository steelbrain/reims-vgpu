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
#   3. copies os/profile into the work directory, and reimsos-settings' plymouth theme, the boot
#      splash, into it. The units the live system starts, and the one it never does, are links in
#      airootfs/etc/systemd/system, as systemctl enable and mask make them. systemd-firstboot is
#      masked because every boot of the live system is a first boot (no machine ID), and its
#      prompt for a time zone on the console held the boot there before the session (measured);
#      the installer sets up the installed system;
#   3a. checks that the repositories below have every package the installer's packages step
#      installs from them (airootfs/etc/calamares/modules/reimsos-packages-online.conf);
#   3b. where the repositories' cachyos-calamares, the installer, needs a library that they no
#      longer have (Arch Linux moves to a new version before CachyOS builds the installer against
#      it), takes the version it was built with from Arch Linux's archive, for the installer alone:
#      kpmcore as a package, from a repository of the build's own ahead of them, and of any other
#      package the missing library, beside the new version's; then checks that the repositories
#      have every package of the installer's first step, CachyOS's pacstrap, as cachyos-calamares
#      names them;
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
#      2026.12.06), its package list (.pkgs.txt: the live system's, then the repository's)
#      and SHA256SUMS;
#   6. fails where the ISO is 2 GiB or more, the most a GitHub release takes in one file.
#
# What it reaches: Arch Linux's mirrors (the container's mirrorlist), CachyOS's mirror (the
# profile's pacman.conf), keyserver.ubuntu.com, for CachyOS's key, and archive.archlinux.org,
# where step 3b takes an older library.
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
# The boot splash, reimsos-settings' plymouth theme, as the installed system has it: the live
# system's /etc/plymouth/plymouthd.conf names it, and mkinitcpio's plymouth hook puts it in the
# initramfs.
mkdir -p "$work/profile/airootfs/usr/share/plymouth/themes/reimsos"
cp "$here"/pkg/reimsos-settings/plymouth/* "$work/profile/airootfs/usr/share/plymouth/themes/reimsos/"

# The installed system's pacman.conf (the installer copies the live system's pacman-more.conf
# there) trusts nothing the live system's own repository has: no SigLevel = Never and no
# [reimsos] section of the image's. The [reimsos] it has once installed is the releases', which the
# installer's last steps add (reimsos-channel).
if grep -Eiq '^[[:space:]]*SigLevel[[:space:]]*=.*Never|reimsos|file://' \
    "$profile/airootfs/etc/pacman-more.conf"; then
    die "airootfs/etc/pacman-more.conf, the installed system's pacman.conf, names SigLevel = Never, reimsos or a file:// server"
fi
# The live system's is the same, with its own repository added below.
cp "$profile/airootfs/etc/pacman-more.conf" "$work/profile/airootfs/etc/pacman.conf"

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

# The libraries the installer needs: cachyos-calamares is linked to one version of each, such as
# libkpmcore.so.13 or libboost_python314.so.1.92.0, and names only the packages as its
# dependencies, so pacman installs it with whatever versions the repositories have, and an
# installer whose library is missing never starts. Arch Linux moved to the next kpmcore on
# 2026-12-04 and to the next boost-libs on 2026-12-24, each before CachyOS built the installer
# against it. So each library that the repositories lack comes from the packages Arch Linux had on
# the day the installer was built.
fit=$work/fit
mkdir -p "$fit/packages" "$fit/calamares" "$fit/taken"
pacman --config "$profile/pacman.conf" --dbpath "$online_db" -Swdd --noconfirm \
    --cachedir "$fit/packages" cachyos-calamares > /dev/null
bsdtar -xf "$fit"/packages/cachyos-calamares-*.pkg.tar.zst -C "$fit/calamares" \
    .PKGINFO usr/bin usr/lib etc/calamares/modules/pacstrap.conf
built=$(sed -n 's/^builddate = \([0-9]*\)$/\1/p' "$fit/calamares/.PKGINFO")
[[ -n $built ]] || die "cachyos-calamares names no day it was built on"

# thrice COMMAND...: runs it, up to three times: the archive is one server, with no mirror.
thrice() {
    local n
    for n in 1 2 3; do
        "$@" > /dev/null && return
        ((n == 3)) || sleep 20
    done
    die "Arch Linux's archive gave nothing that pacman takes (its error above)"
}

# from_archive LIBRARY: the package that had LIBRARY in Arch Linux's repositories on the day the
# installer was built, or on the last of the 14 days before it that had one: CachyOS builds on
# mirrors that can be behind. Sets `package`, its name, and `file`, the package's file, which
# pacman takes only with a good signature of Arch Linux's keyring, as any other of its packages.
from_archive() {
    local back day db
    for back in {0..14}; do
        day=$(date -u -d "@$((built - back * 86400))" +%Y/%m/%d)
        db=$fit/archive/${day//\//-}
        if [[ ! -d $db ]]; then
            mkdir -p "$db"
            printf '%s\n' '[options]' 'Architecture = x86_64' 'SigLevel = Required DatabaseOptional' \
                '[core]' "Server = https://archive.archlinux.org/repos/$day/\$repo/os/\$arch" \
                '[extra]' "Server = https://archive.archlinux.org/repos/$day/\$repo/os/\$arch" \
                > "$db/pacman.conf"
            thrice pacman --config "$db/pacman.conf" --dbpath "$db" -Sy
            thrice pacman --config "$db/pacman.conf" --dbpath "$db" -Fy
        fi
        package=$(pacman --config "$db/pacman.conf" --dbpath "$db" -Fq "usr/lib/$1" | head -n 1) || true
        [[ -n $package ]] || continue
        file=$(pacman --config "$db/pacman.conf" --dbpath "$db" -Spdd --print-format '%f' "$package")
        thrice pacman --config "$db/pacman.conf" --dbpath "$db" -Swdd --noconfirm \
            --cachedir "$fit/packages" "$package"
        package=${package##*/} file=$fit/packages/$file
        [[ -f $file ]] || die "pacman downloaded no $file"
        echo "build-iso: the repositories lack the installer's $1: taking it from ${file##*/} of $day"
        return
    done
    die "the installer needs $1, which neither the repositories nor Arch Linux's of its build day have"
}

# The libraries the repositories have, by name, then those the installer brings itself. That each is
# where the installer finds it, the check of the live system's tree below says.
pacman --config "$profile/pacman.conf" --dbpath "$online_db" -Fy > /dev/null
for db in "$online_db"/sync/*.files; do bsdtar -xOf "$db" '*/files'; done |
    sed -n 's|^usr/lib/\(.*/\)\{0,1\}\([^/]*\.so[^/]*\)$|\2|p' > "$fit/have"
grep -xF libc.so.6 "$fit/have" > /dev/null || die "found no library in the repositories' lists of files"
find "$fit/calamares/usr/lib" -name '*.so*' -printf '%f\n' >> "$fit/have"
# Each library the installer's files name, and those that what is taken for it names in turn.
taken=()
while true; do
    { find "$fit/calamares" "$fit/taken" -type f -exec readelf -d {} + 2> /dev/null || true; } |
        sed -n 's/.*(NEEDED).*\[\(.*\)\]$/\1/p' | sort -u > "$fit/needs"
    grep -xF libc.so.6 "$fit/needs" > /dev/null || die "found no library that cachyos-calamares names"
    lacks=$(grep -m 1 -vxFf "$fit/have" "$fit/needs") || break
    from_archive "$lacks"
    mkdir -p "$fit/of/$package"
    bsdtar -xf "$file" -C "$fit/of/$package" usr/lib
    case $package in
        kpmcore)
            # The whole package: the library, its plugin and its helper are one version's. Ahead
            # of [cachyos]: pacman takes a package from the first repository that has it. SigLevel =
            # Never: pacman has checked the package's signature above.
            mkdir -p "$fit/repo"
            cp "$file" "$fit/repo/"
            (cd "$fit/repo" && repo-add -q fit.db.tar.zst "./${file##*/}")
            sed -i "0,/^\[cachyos\]/s||[fit]\nSigLevel = Never\nServer = file://$fit/repo\n\n[cachyos]|" \
                "$work/profile/pacman.conf"
            mv "$fit/of/kpmcore" "$fit/taken/kpmcore"
            find "$fit/taken/kpmcore/usr/lib" -name '*.so*' -printf '%f\n' >> "$fit/have"
            ;;
        python)
            # Its library is nothing without its modules, which are at its version's own path.
            die "the installer needs $lacks, a Python the repositories no longer have: CachyOS has to build it anew"
            ;;
        *)
            # The library alone, under the name the installer asks for. That name is of its version,
            # so nothing else in the live system loads it, and the repositories' package stays as it
            # is. No package owns the file, and the installed system never has it.
            cp -L "$fit/of/$package/usr/lib/$lacks" "$fit/taken/$lacks"
            install -Dm644 "$fit/taken/$lacks" "$work/profile/airootfs/usr/lib/$lacks"
            echo "$lacks" >> "$fit/have"
            ;;
    esac
    taken+=("${file##*/}: $lacks")
done
((${#taken[@]} > 0)) || echo "build-iso: the repositories have every library the installer needs"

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
    if ((${#taken[@]} > 0)); then
        printf '%s\n' "# from Arch Linux's archive, for the installer alone:" "${taken[@]/#/#   }"
    fi
    if [[ -n $repo ]]; then
        echo "# the repository /usr/share/reimsos/repo, for the installer"
        pacman -Qp "$carried"/*.pkg.tar.zst
    fi
} > "$out/$name.pkgs.txt"

(cd "$out" && sha256sum -- *.iso *.pkgs.txt > SHA256SUMS)

size=$(stat -c %s "$out/$name.iso")
echo "build-iso: $out/$name.iso: $size bytes ($((size / 1024 / 1024)) MiB)"
echo "build-iso: $(grep -c '^[^#]' "$out/$name.pkgs.txt") packages"
((size < release_file_limit)) ||
    die "the ISO is $size bytes: a GitHub release takes files under 2 GiB ($release_file_limit bytes)"
