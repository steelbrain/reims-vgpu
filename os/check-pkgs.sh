#!/usr/bin/env bash
#
# Checks Reims OS's packages (os/build-pkgs.sh's repositories) as an installed system meets them:
# a fresh install, a package whose bytes are not the repository's, and updates from reims-vgpu's
# releases. Each mode runs as root in its own new Arch Linux container, which it changes.
#
#   os/check-pkgs.sh fresh OUT REPO
#       Installs REPO's packages, with the container's own brought up to date.
#   os/check-pkgs.sh corrupt OUT REPO
#       Whether pacman refuses REPO's reimsos-settings with one byte changed, the repository's
#       database unchanged: SigLevel = Never, as the ISO's own repository has, leaves only the
#       database's checksum to refuse it.
#   os/check-pkgs.sh releases OUT REPO
#       How an installed system updates from the releases, on a server here that answers as
#       GitHub's release pages do (os/check-release-pages.py), with releases of REPO's packages
#       given later versions, on a system as the installer leaves it: a newest weekly with none of
#       our packages, then one with them, under a running QEMU, which must stay, a weekly without
#       again, a switch to the nightly releases, a nightly since deleted, a system library that
#       reims-vgpu has to wait for, and no server at all. Each is a line of OUT/releases.txt, and
#       the first that goes wrong ends the check.
#
# OUT, new or empty, gets: checks.txt, whether the SSH server is enabled, pacman -Qkk,
# reimsos-version and os-release, which must name Reims OS at that version; and vgpu.txt:
# reims-ctl's version, the QEMU and the releases doctor names, what update says with no network,
# and the libraries its programs link, each a check that fails the run. A repository is a directory
# with reimsos.db.
set -euo pipefail

ours=(reimsos reimsos-settings reims-vgpu)

die() {
    echo "check-pkgs: $*" >&2
    exit 1
}

new_out() {
    mkdir -p "$1"
    [[ -z $(ls -A "$1") ]] || die "$1 is not empty"
    cd "$1" && pwd -P
}

# The [reimsos] section of /etc/pacman.conf, at the end, naming the repository $1.
use_repo() {
    local repo
    repo=$(cd "$1" && pwd -P)
    [[ -f $repo/reimsos.db ]] || die "$repo has no reimsos.db"
    sed -i '/^# check-pkgs: begin/,/^# check-pkgs: end/d' /etc/pacman.conf
    printf '%s\n' '# check-pkgs: begin' '[reimsos]' 'SigLevel = Never' "Server = file://$repo" \
        '# check-pkgs: end' >> /etc/pacman.conf
    # Its database read again, whatever its time: a set built before the one in use is no
    # older for it.
    rm -f /var/lib/pacman/sync/reimsos.db
}

# The container's keyring, with the local key archlinux-keyring's update signs with.
init_pacman() {
    pacman-key --init > /dev/null 2>&1
    pacman-key --populate archlinux > /dev/null 2>&1
}

finish() {
    {
        pacman -Q "${ours[@]}"
        echo "is-enabled sshd.service: $(systemctl is-enabled sshd.service 2>&1 || true)"
        echo "reimsos-version: $(reimsos-version 2>&1 || true)"
        echo "os-release: $(grep -E '^(NAME|ID|VERSION_ID)=' /etc/os-release | paste -sd ' ' -)"
        echo "pacman -Qkk:"
        pacman -Qkk "${ours[@]}" 2>&1 || true
    } > "$out/checks.txt"
    # reimsos-settings' hook names the system Reims OS, at its version.
    if ! grep -qx 'ID=reimsos' /etc/os-release ||
        ! grep -qx "VERSION_ID=$(cat /usr/lib/reimsos/version)" /etc/os-release; then
        die "/etc/os-release does not name Reims OS at its version: $(paste -sd ' ' /etc/os-release)"
    fi
    vgpu_checks
}

# reims-vgpu as its package installed it, through /usr/bin/reims-ctl: its version, the QEMU
# beside it that doctor names, which is the one of its version (reims-vgpu.install), the releases it
# follows, update's end with exit 1 where GitHub is out of reach, and its three programs there, with
# every library they link found. Each line in OUT/vgpu.txt; exits 1 where one fails.
vgpu_checks() {
    local bad=0 qemu rc lib
    qemu=/opt/reims-vgpu/qemu-$(awk '{ print $2; exit }' /opt/reims-vgpu/VERSION)/bin/qemu-system-x86_64
    {
        echo "reims-ctl --version: $(reims-ctl --version 2>&1 | head -n 1)"
        echo "qemu --version: $("$qemu" --version 2>&1 | head -n 1)"
        echo "doctor's QEMU line: $(reims-ctl doctor 2>&1 | grep -E '^(ok  |FAIL) qemu: ' | head -n 1)"
        echo "doctor's release line: $(reims-ctl doctor 2>&1 | grep -E '^(ok  |FAIL) release: ' | head -n 1)"
        rc=0
        REIMS_CTL_RELEASES=http://127.0.0.1:9/releases reims-ctl update > /tmp/update.txt 2>&1 || rc=$?
        echo "reims-ctl update: exit $rc: $(head -n 1 /tmp/update.txt)"
        for lib in "$qemu" /opt/reims-vgpu/bin/reims-ctl /opt/reims-vgpu/bin/reims-util; do
            [[ -x $lib ]] || { echo "no program: $lib"; continue; }
            echo "ldd $lib: $(ldd "$lib" 2>&1 | grep -c 'not found') not found"
        done
    } > "$out/vgpu.txt"
    cat "$out/vgpu.txt"
    grep -q "^doctor's QEMU line: ok   qemu: $qemu " "$out/vgpu.txt" || { echo "check-pkgs: doctor names another QEMU"; bad=1; }
    grep -q "^doctor's release line: ok .* following the weekly releases" "$out/vgpu.txt" || { echo "check-pkgs: doctor names no releases"; bad=1; }
    grep -q "^reims-ctl update: exit 1: .*can't reach GitHub" "$out/vgpu.txt" || { echo "check-pkgs: update did not say that GitHub is out of reach"; bad=1; }
    grep '^no program: ' "$out/vgpu.txt" && { echo "check-pkgs: a program is missing"; bad=1; }
    grep -q '^ldd .*: [1-9][0-9]* not found' "$out/vgpu.txt" && { echo "check-pkgs: a library is missing"; bad=1; }
    ((bad == 0)) || exit 1
}

# REPO's packages ($1) as a release of version $2, pacman's $3, in the directory $4, with their
# database: the same files with the version changed where a package names it.
as_release() {
    local repo=$1 version=$2 pkgver=$3 to=$4 pkg d name old
    mkdir -p "$to"
    for pkg in "$repo"/*.pkg.tar.zst; do
        d=$(mktemp -d)
        bsdtar -xpf "$pkg" -C "$d"
        name=$(sed -n 's/^pkgname = //p' "$d/.PKGINFO")
        old=$(sed -n 's/^pkgver = \(.*\)-1$/\1/p' "$d/.PKGINFO")
        sed -i "s/$old/$pkgver/" "$d/.PKGINFO"
        rm -f "$d/.MTREE"
        [[ $name != reims-vgpu ]] || sed -i "1s/.*/reims-vgpu $version/" "$d/opt/reims-vgpu/VERSION"
        (
            cd "$d"
            shopt -s dotglob
            bsdtar -cf - -- * | zstd -q -T0 -3 > "$to/$name-$pkgver-1-$(sed -n 's/^arch = //p' .PKGINFO).pkg.tar.zst"
        )
        rm -rf "$d"
    done
    (cd "$to" && repo-add -q reimsos.db.tar.zst ./*.pkg.tar.zst)
}

# A line of OUT/releases.txt where the command after $1 succeeds, else the check's end with OUT's
# last log.
must() {
    local what=$1
    shift
    if "$@" > /dev/null 2>&1; then
        echo "ok: $what" | tee -a "$out/releases.txt"
    else
        echo "WRONG: $what" | tee -a "$out/releases.txt"
        tail -n 40 "$out/last.log" 2> /dev/null || true
        exit 1
    fi
}

# The rest of `releases`, once REPO's packages are installed.
releases() {
    local repo=$1 pages=$out/pages site=http://127.0.0.1:8137/releases server vm first
    first=/opt/reims-vgpu/qemu-$(cat /usr/lib/reimsos/version)
    # A weekly with no Reims OS packages.
    mkdir -p "$pages/2096-12-24.0000000"
    echo 2096-12-24.0000000 > "$pages/latest"
    python3 "$(dirname "$0")/check-release-pages.py" "$pages" 8137 > "$out/pages.log" 2>&1 &
    server=$!
    until curl -fs "$site.atom" > /dev/null; do sleep 0.2; done
    export REIMS_CTL_RELEASES=$site
    pacman() { command pacman "$@" 2>&1 | tee "$out/last.log"; return "${PIPESTATUS[0]}"; }
    version_is() { [[ $(command pacman -Q reims-vgpu) == "reims-vgpu $1-1" ]]; }
    # pacman's questions, answered as Enter answers them.
    ctl() { reims-ctl "$@" < <(yes '') > "$out/last.log" 2>&1; }
    # sudo keeps the server's address, which reimsos-channel writes.
    echo 'Defaults env_keep += "REIMS_CTL_RELEASES"' > /etc/sudoers.d/check-pkgs

    # The system as the installer leaves it, whose last step this is.
    /usr/lib/reimsos/reimsos-channel refresh
    must "the installer's last step puts [reimsos] into pacman.conf once" test "$(grep -c '^\[reimsos\]' /etc/pacman.conf)" = 1
    must "  before every other repository" test "$(grep -m 2 '^\[' /etc/pacman.conf | tail -n 1)" = '[reimsos]'
    must "  with its servers in a file of its own" grep -qx 'Include = /etc/pacman.d/reimsos-mirrorlist' /etc/pacman.conf
    must "  and follows the weekly releases" test "$(/usr/lib/reimsos/reimsos-channel show)" = stable
    must "with no weekly that has packages, pacman -Syu updates the system" pacman -Syu --noconfirm
    must "  and says that the weekly has none" grep -q "failed retrieving file 'reimsos.db'" "$out/last.log"
    must "  and the next pacman -Syu does as well" pacman -Syu --noconfirm
    must "  and reims-ctl update" ctl update
    must "  which says that it found no packages" grep -q 'pacman found no packages of the release 2096-12-24' "$out/last.log"
    must "  and pacman -S installs other packages" pacman -S --noconfirm --needed which

    # An update while the installed version's QEMU runs.
    must "the QEMU of the installed version is kept under its name" test -x "$first/bin/qemu-system-x86_64"
    "$first/bin/qemu-system-x86_64" -M none -display none -S < /dev/null > /dev/null 2>&1 &
    vm=$!
    as_release "$repo" 2097-01-01.aaaaaaa 20970101.000000.aaaaaaa "$pages/2097-01-01.aaaaaaa"
    echo 2097-01-01.aaaaaaa > "$pages/latest"
    must "pacman -Syu brings the first weekly that has packages" pacman -Syu --noconfirm
    must "  its version is installed" version_is 20970101.000000.aaaaaaa
    must "  pacman.conf has [reimsos] once" test "$(grep -c '^\[reimsos\]' /etc/pacman.conf)" = 1
    must "  the QEMU that runs is there still" test -x "$first/bin/reims-vgpu-compile"
    must "  beside the new version's" test -d /opt/reims-vgpu/qemu-2097-01-01.aaaaaaa

    mv "$pages/2097-01-01.aaaaaaa/reimsos.db" "$pages/held.db"
    must "a weekly without packages stops no update" pacman -Syu --noconfirm
    must "  and pacman says so" grep -q "failed retrieving file 'reimsos.db'" "$out/last.log"
    mv "$pages/held.db" "$pages/2097-01-01.aaaaaaa/reimsos.db"

    kill "$vm"
    wait "$vm" 2> /dev/null || true
    as_release "$repo" 2097-01-02.bbbbbbb 20970102.000000.bbbbbbb "$pages/nightly-2097-01-02.bbbbbbb"
    must "reims-ctl update --channel nightly takes the nightly" ctl update --channel nightly
    must "  its version is installed" version_is 20970102.000000.bbbbbbb
    must "  and it follows the nightly releases" test "$(/usr/lib/reimsos/reimsos-channel show)" = nightly
    must "  the first QEMU, which nothing runs, is gone" test ! -e "$first"
    mv "$pages/nightly-2097-01-02.bbbbbbb" "$out/deleted"
    must "a nightly deleted since stops no update" pacman -Syu --noconfirm
    must "  and nothing goes back to the older weekly" version_is 20970102.000000.bbbbbbb
    must "reims-ctl update --channel stable follows the weekly again" ctl update --channel stable
    must "  and the newer build stays" version_is 20970102.000000.bbbbbbb

    # A library of the system's that moved on: libslirp with another soname, in a repository of
    # its own ahead of the system's.
    mkdir -p "$out/later/pkg"
    printf '%s\n' 'pkgname = libslirp' 'pkgbase = libslirp' 'pkgver = 99.0-1' 'pkgdesc = a later libslirp' \
        'builddate = 1' 'size = 0' 'arch = any' 'provides = libslirp.so=99-64' > "$out/later/pkg/.PKGINFO"
    (cd "$out/later/pkg" && bsdtar -cf - .PKGINFO | zstd -q > ../libslirp-99.0-1-any.pkg.tar.zst)
    (cd "$out/later" && repo-add -q later.db.tar.zst ./libslirp-*.pkg.tar.zst)
    sed -i "0,/^\[reimsos\]/s||[later]\nSigLevel = Never\nServer = file://$out/later\n\n[reimsos]|" /etc/pacman.conf
    if ctl update; then rm -f "$out/last.log"; fi
    cp "$out/last.log" "$out/waits.log"
    must "reims-ctl update names the library's package that waits" \
        grep -q "nothing was changed. The system's new libslirp has to wait" "$out/last.log"
    must "  and changed nothing" test "$(command pacman -Q libslirp)" != 'libslirp 99.0-1'
    sed -i '/^\[later\]/,/^$/d' /etc/pacman.conf

    kill "$server"
    wait "$server" 2> /dev/null || true
    must "GitHub out of reach stops no update of the system" pacman -Syu --noconfirm
    if ctl update; then rm -f "$out/last.log"; fi
    must "reims-ctl update says that it is" grep -q "can't reach GitHub" "$out/last.log"
}

mode=${1:-}
shift || true
case $mode in
    fresh)
        (($# == 2)) || die "usage: os/check-pkgs.sh fresh OUT REPO"
        out=$(new_out "$1")
        init_pacman
        use_repo "$2"
        pacman -Syu --noconfirm "${ours[@]}" | tee "$out/install.log"
        finish
        ;;
    releases)
        (($# == 2)) || die "usage: os/check-pkgs.sh releases OUT REPO"
        out=$(new_out "$1")
        init_pacman
        use_repo "$2"
        pacman -Syu --noconfirm --needed reimsos python curl sudo > "$out/install.log"
        sed -i '/^# check-pkgs: begin/,/^# check-pkgs: end/d' /etc/pacman.conf
        rm -f /var/lib/pacman/sync/reimsos.db
        releases "$(cd "$2" && pwd -P)"
        ;;
    corrupt)
        (($# == 2)) || die "usage: os/check-pkgs.sh corrupt OUT REPO"
        out=$(new_out "$1")
        init_pacman
        mkdir -p "$out/repo" "$out/cache"
        cp -a "$2/." "$out/repo/"
        pkg=$(ls "$out"/repo/reimsos-settings-*.pkg.tar.zst)
        size=$(stat -c %s "$pkg")
        # One byte in the middle, its length unchanged.
        printf '\x5a' | dd of="$pkg" bs=1 seek=$((size / 2)) conv=notrunc status=none
        cmp -s "$pkg" "$2/$(basename "$pkg")" && die "the byte was the same; nothing changed"
        use_repo "$out/repo"
        pacman -Sy > /dev/null
        rc=0
        pacman -S --noconfirm --cachedir "$out/cache" reimsos-settings > "$out/corrupt.log" 2>&1 || rc=$?
        cat "$out/corrupt.log"
        if ((rc != 0)) && grep -q 'invalid or corrupted package' "$out/corrupt.log" &&
            ! pacman -Qq reimsos-settings > /dev/null 2>&1; then
            echo "check-pkgs: pacman refused the changed package by its checksum (exit $rc)"
        elif ((rc != 0)); then
            echo "check-pkgs: pacman stopped for another reason (exit $rc): no answer"
            exit 1
        else
            echo "check-pkgs: pacman INSTALLED the changed package (exit $rc)"
            exit 1
        fi
        ;;
    *)
        sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'
        exit 2
        ;;
esac
