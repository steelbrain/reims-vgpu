#!/usr/bin/env bash
#
# Builds Reims OS's packages, os/pkg's, with makepkg into a pacman repository, reimsos.db, which
# os/build-iso.sh carries inside the ISO for the installer, and which each release carries too, for
# the installed systems' updates (.github/release.sh repository, os/pkg/reimsos-settings/
# reimsos-channel).
#
#   os/build-pkgs.sh [--out DIR] [--only NAME[,NAME...]] [--work DIR]
#
# It runs as root in an Arch Linux container, as build-iso.sh does (its header says how); makepkg
# itself runs as a user it adds, reimsos-build. --out is the repository's directory (default
# out/repo), which it empties first; --only builds the packages named, of reimsos-settings,
# reimsos and reims-vgpu (default all three); --work is where they build (default
# /tmp/reimsos-pkgs), emptied first.
#
# Every package gets one version from the commit the tree is at: REIMSOS_VERSION in the releases'
# form, its committer date in UTC and the first 7 characters of its hash (2026-12-05.c5bc54c), as
# .github/release.sh's `version`, which reimsos-version prints; and REIMSOS_PKGVER, pacman's
# version, its committer date and time in UTC then those 7 characters (20261205.191939.c5bc54c),
# which orders two builds of one day as their commits; both may come from the environment
# instead (REIMSOS_VERSION, REIMSOS_PKGVER). reims-vgpu's build takes a clone of the checkout's
# commit (REIMS_SRC), whose vendor/qemu scripts/install-ctl.sh fetches, so the checkout must be
# a git repository the container can read; the other two take only os/pkg's files.
#
# What it reaches: Arch Linux's mirrors (the container's mirrorlist), for makepkg's tools and
# reims-vgpu's dependencies, and what scripts/install-ctl.sh fetches for reims-vgpu's build.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
src=$(cd "$here/.." && pwd -P)
out=$PWD/out/repo
only=reimsos-settings,reimsos,reims-vgpu
work=/tmp/reimsos-pkgs

die() {
    echo "build-pkgs: $*" >&2
    exit 1
}

while (($#)); do
    case $1 in
        --out) out=${2:?--out takes a directory}; shift 2 ;;
        --only) only=${2:?--only takes package names}; shift 2 ;;
        --work) work=${2:?--work takes a directory}; shift 2 ;;
        -h | --help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument $1 (--out DIR, --only NAMES, --work DIR)" ;;
    esac
done

[[ $(id -u) == 0 ]] || die "run it as root, in an Arch Linux container (os/build-iso.sh's header says how)"
[[ -f /etc/arch-release ]] || die "run it in an Arch Linux container: makepkg is Arch Linux's"

IFS=, read -ra names <<< "$only"
for n in "${names[@]}"; do
    [[ -f $here/pkg/$n/PKGBUILD ]] || die "no package $n in $here/pkg"
done

# The keyring, with the local key archlinux-keyring's update signs with.
pacman-key --init
pacman-key --populate archlinux
pacman -Syu --noconfirm --needed base-devel git

# The commit's version, as .github/release.sh's `version` reads it, unless the environment
# gives both (a checkout whose .git is a worktree's link, which the container can't follow).
git config --global --add safe.directory "$src"
if [[ -z ${REIMSOS_VERSION:-} || -z ${REIMSOS_PKGVER:-} ]]; then
    read -r hash time < <(git -C "$src" show -s --no-show-signature --format='%H %ct' HEAD)
    REIMSOS_VERSION=$(date -u -d "@$time" +%Y-%m-%d).${hash:0:7}
    REIMSOS_PKGVER=$(date -u -d "@$time" +%Y%m%d.%H%M%S).${hash:0:7}
fi
export REIMSOS_VERSION REIMSOS_PKGVER REIMS_SRC=$src
echo "build-pkgs: version $REIMSOS_VERSION, pacman's $REIMSOS_PKGVER-1"

id reimsos-build > /dev/null 2>&1 || useradd --create-home --user-group reimsos-build
rm -rf "$work"
mkdir -p "$work/pkgs"
for n in "${names[@]}"; do
    cp -a "$here/pkg/$n" "$work/$n"
    if [[ $n == reims-vgpu ]]; then
        # Its build's tools and the libraries it links, which makepkg as a user can't install.
        # shellcheck disable=SC1091,SC2154 # the PKGBUILD, read for its arrays
        mapfile -t deps < <(cd "$work/$n" && source ./PKGBUILD &&
            printf '%s\n' "${makedepends[@]}" "${depends[@]}")
        pacman -S --noconfirm --needed "${deps[@]}"
        # The commit, cloned where the build's user may write: the build fetches vendor/qemu
        # into it and cargo may rewrite its Cargo.lock.
        git clone -q --depth 1 "file://$src" "$work/src"
        export REIMS_SRC=$work/src
    fi
done
chown -R reimsos-build: "$work"
for n in "${names[@]}"; do
    echo "build-pkgs: building $n"
    # Without RUNNER_TEMP: a release run's is root's, and .github/release.sh's `package`, which
    # reims-vgpu's build runs, makes its scratch directory there where it is set.
    (cd "$work/$n" && runuser -u reimsos-build -- env -u RUNNER_TEMP PKGDEST="$work/pkgs" \
        makepkg --nodeps --noconfirm) ||
        die "$n did not build"
done

rm -rf "$out"
mkdir -p "$out"
cp "$work"/pkgs/*.pkg.tar.zst "$out/"
(cd "$out" && repo-add -q reimsos.db.tar.zst ./*.pkg.tar.zst)
(cd "$out" && sha256sum -- *.pkg.tar.zst reimsos.db reimsos.files > SHA256SUMS)
echo "$REIMSOS_VERSION" > "$out/version.txt"
echo "build-pkgs: $out:"
ls -l "$out"
