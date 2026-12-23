#!/usr/bin/env bash
#
# Checks Reims OS's packages (os/build-pkgs.sh's repositories) as an installed system meets them:
# a fresh install, an update through a series of package sets with the migrations run as the
# next start runs them, a package whose bytes are not the repository's, and updates from
# reims-vgpu's releases. Each mode runs as root in its own new Arch Linux container, which it
# changes; `compare` runs anywhere.
#
#   os/check-pkgs.sh fresh OUT REPO
#       Installs REPO's packages, with the container's own brought up to date, and runs the
#       migrations as the first start does (where the pacman hook queued them).
#   os/check-pkgs.sh update OUT REPO1 REPO2...
#       Installs REPO1's packages, then updates to each next repository in turn. After the install
#       and after each update it runs the migrations twice, as two starts would: where a
#       migration fails, the second shows the retry.
#   os/check-pkgs.sh compare OUT_A OUT_B
#       Whether two runs' end states are equal: the files the packages own (OUT/manifest.txt) and
#       the migrations' record and queue (OUT/state.txt). Exits 1 where they differ.
#   os/check-pkgs.sh corrupt OUT REPO
#       Whether pacman refuses REPO's reimsos-settings with one byte changed, the repository's
#       database unchanged: SigLevel = Never, as the ISO's own repository has, leaves only the
#       database's checksum to refuse it.
#   os/check-pkgs.sh releases OUT REPO
#       How an installed system updates from the releases, on a server here that answers as
#       GitHub's release pages do (os/check-release-pages.py), with releases of REPO's packages
#       given later versions. First while the newest weekly has none of our packages, as before
#       the first that has: a system as the installer leaves it must update, and one from before
#       [reimsos] is brought over by the command docs/development.md gives, which with no nightly
#       to take must change nothing, under a running QEMU, which must stay. Then the first weekly
#       with packages, a weekly without, a switch to the nightly releases, a nightly since
#       deleted, a system library that reims-vgpu has to wait for, and no server at all. Each is a
#       line of OUT/releases.txt, and the first that goes wrong ends the check.
#
# OUT, new or empty, gets: steps.txt, each step's runner exit and state; manifest.txt, one line
# a path of each of our packages' files, `d|f|l MODE OWNER SHA256|TARGET PATH`, with every file
# in our directories that no package owns as `u PATH`, a gap a compare shows; state.txt, the
# record and the queue; checks.txt, the units' states, pacman -Qkk, reimsos-version and
# os-release, which must name Reims OS at that version; and where reims-vgpu is installed,
# vgpu.txt: reims-ctl's version, the QEMU and the releases doctor names, what update says with no
# network, and the libraries its programs link, each a check that fails the run. A repository is a
# directory with reimsos.db; where it has reimsos but no reims-vgpu, the install assumes reims-vgpu
# at reimsos's version (a check of the other two).
set -euo pipefail

ours=(reimsos reimsos-settings reims-vgpu)
# Our directories, where a file no package owns shows in the manifest, but the runner's record
# and queue, which state.txt compares, and the empty repository that reimsos-channel writes.
dirs=(/usr/lib/reimsos /var/lib/reimsos /opt/reims-vgpu /usr/share/licenses/reims-vgpu)
runner_files=(/var/lib/reimsos/migration /var/lib/reimsos/migrate-queued
    /var/lib/reimsos/no-repository/reimsos.db /var/lib/reimsos/no-repository/reimsos.files)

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

# The packages of ours the configured repository has, and the --assume-installed it needs.
targets() {
    local have p v
    have=$(pacman -Sl reimsos | awk '{print $2}')
    for p in "${ours[@]}"; do
        grep -qx "$p" <<< "$have" && echo "$p"
    done
    if grep -qx reimsos <<< "$have" && ! grep -qx reims-vgpu <<< "$have"; then
        v=$(pacman -Si reimsos/reimsos | awk -F': ' '/^Version/ {print $2}')
        echo "--assume-installed=reims-vgpu=$v"
    fi
}

state() {
    echo "record $(cat /var/lib/reimsos/migration 2> /dev/null || echo none)"
    [[ -e /var/lib/reimsos/migrate-queued ]] && echo "queued yes" || echo "queued no"
    echo "failed $(cat /run/reimsos/migration-failed 2> /dev/null || echo none)"
}

# The migrations, as reimsos-migrate.service runs them at a start: where the hook queued them.
start() {
    local rc=skipped
    if [[ -e /var/lib/reimsos/migrate-queued ]]; then
        rc=0
        /usr/lib/reimsos/reimsos-migrate || rc=$?
    fi
    echo "$1: runner $rc; $(state | paste -sd ';' -)" | tee -a "$out/steps.txt"
}

manifest() {
    local p path owned
    owned=$(mktemp)
    for p in "${ours[@]}"; do
        pacman -Qq "$p" > /dev/null 2>&1 || continue
        pacman -Qlq "$p"
    done | sed 's|/$||' | sort -u > "$owned"
    while read -r path; do
        if [[ -L $path ]]; then
            echo "l - - $(readlink "$path") $path"
        elif [[ -d $path ]]; then
            echo "d $(stat -c '%a %U:%G' "$path") - $path"
        elif [[ -f $path ]]; then
            echo "f $(stat -c '%a %U:%G' "$path") $(sha256sum < "$path" | cut -c1-64) $path"
        else
            echo "missing - - - $path"
        fi
    done < "$owned"
    printf '%s\n' "${runner_files[@]}" >> "$owned"
    for path in "${dirs[@]}"; do
        if [[ -d $path ]]; then
            find "$path" -xdev \( -type f -o -type l \)
        fi
    done | sort | while read -r path; do
        grep -qxF "$path" "$owned" || echo "u $path"
    done
    rm -f "$owned"
}

finish() {
    manifest > "$out/manifest.txt"
    state | grep -v '^failed' > "$out/state.txt"
    {
        pacman -Q "${ours[@]}" 2> /dev/null || true
        for u in reimsos-migrate.service sshd.service; do
            echo "is-enabled $u: $(systemctl is-enabled "$u" 2>&1 || true)"
        done
        echo "systemd-analyze verify reimsos-migrate.service:"
        systemd-analyze verify /usr/lib/systemd/system/reimsos-migrate.service 2>&1 || echo "(exit $?)"
        echo "reimsos-version: $(reimsos-version 2>&1 || true)"
        echo "os-release: $(grep -E '^(NAME|ID|VERSION_ID)=' /etc/os-release | paste -sd ' ' -)"
        echo "pacman -Qkk:"
        local p
        for p in "${ours[@]}"; do
            if pacman -Qq "$p" > /dev/null 2>&1; then
                pacman -Qkk "$p" 2>&1 || true
            fi
        done
    } > "$out/checks.txt"
    echo "check-pkgs: $(grep -c . "$out/manifest.txt") manifest lines, $(grep -c '^u ' "$out/manifest.txt" || true) unowned"
    # reimsos-settings' hook names the system Reims OS, at its version.
    if pacman -Qq reimsos-settings > /dev/null 2>&1; then
        if ! grep -qx 'ID=reimsos' /etc/os-release ||
            ! grep -qx "VERSION_ID=$(cat /usr/lib/reimsos/version)" /etc/os-release; then
            die "/etc/os-release does not name Reims OS at its version: $(paste -sd ' ' /etc/os-release)"
        fi
    fi
    if pacman -Qq reims-vgpu > /dev/null 2>&1; then
        vgpu_checks
    fi
}

# reims-vgpu as its package installed it, through /usr/bin/reims-ctl: its version, the QEMU
# beside it that doctor names, which is the one of its version (reims-vgpu.install), the releases it
# follows, update's end with exit 1 where GitHub is out of reach, its udev rules those `reims-ctl
# usb --help` shows, and its three programs there, with every library they link found. Each line in OUT/vgpu.txt; exits 1 where one fails.
vgpu_checks() {
    local bad=0 qemu rc lib shown rule
    qemu=/opt/reims-vgpu/qemu-$(awk '{ print $2; exit }' /opt/reims-vgpu/VERSION)/bin/qemu-system-x86_64
    {
        echo "reims-ctl --version: $(reims-ctl --version 2>&1 | head -n 1)"
        echo "qemu --version: $("$qemu" --version 2>&1 | head -n 1)"
        echo "doctor's QEMU line: $(reims-ctl doctor 2>&1 | grep -E '^(ok  |FAIL) qemu: ' | head -n 1)"
        echo "doctor's release line: $(reims-ctl doctor 2>&1 | grep -E '^(ok  |FAIL) release: ' | head -n 1)"
        rc=0
        REIMS_CTL_RELEASES=http://127.0.0.1:9/releases reims-ctl update > /tmp/update.txt 2>&1 || rc=$?
        echo "reims-ctl update: exit $rc: $(head -n 1 /tmp/update.txt)"
        # Each udev rule the package installed, and whether `reims-ctl usb --help` shows it, its
        # lines' wrapping aside.
        shown=$(reims-ctl usb --help | tr -s '[:space:]' ' ')
        echo "udev rules shown: $(grep -o 'SUBSYSTEM=="usb"' <<< "$shown" | grep -c .)"
        while IFS= read -r rule; do
            [[ $shown == *" $rule "* ]] && echo "udev rule, as shown: $rule" || echo "udev rule, not shown: $rule"
        done < <(grep -v '^#' /etc/udev/rules.d/70-reims-ctl-usb.rules)
        for lib in "$qemu" /opt/reims-vgpu/bin/reims-ctl /opt/reims-vgpu/bin/reims-util; do
            [[ -x $lib ]] || { echo "no program: $lib"; continue; }
            echo "ldd $lib: $(ldd "$lib" 2>&1 | grep -c 'not found') not found"
        done
    } > "$out/vgpu.txt"
    cat "$out/vgpu.txt"
    grep -q "^doctor's QEMU line: ok   qemu: $qemu " "$out/vgpu.txt" || { echo "check-pkgs: doctor names another QEMU"; bad=1; }
    grep -q "^doctor's release line: ok .* following the weekly releases" "$out/vgpu.txt" || { echo "check-pkgs: doctor names no releases"; bad=1; }
    grep -q "^reims-ctl update: exit 1: .*can't reach GitHub" "$out/vgpu.txt" || { echo "check-pkgs: update did not say that GitHub is out of reach"; bad=1; }
    if ! grep -q '^udev rules shown: [1-9]' "$out/vgpu.txt" || grep -q '^udev rule, not shown: ' "$out/vgpu.txt" ||
        [[ $(grep -c '^udev rule, as shown: ' "$out/vgpu.txt") != "$(sed -n 's/^udev rules shown: //p' "$out/vgpu.txt")" ]]; then
        echo "check-pkgs: the package's udev rules are not those reims-ctl shows"
        bad=1
    fi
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
    local repo=$1 pages=$out/pages site=http://127.0.0.1:8137/releases server vm first sh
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
    # The command docs/development.md gives for a system from before [reimsos], with this server's
    # address, in the shell $1: a user's is fish on CachyOS.
    bring_over() {
        local lines
        lines=$(
            cat << 'EOF'
bash -c '
r=https://github.com/steelbrain/reims-vgpu/releases c=$(mktemp)
n=$(curl -fsL $r.atom | grep -om1 "nightly-[0-9a-f.-]*")
(cat /etc/pacman.conf; printf "\n[reimsos]\nSigLevel = Never\nServer = $r/download/$n\n") > $c
sudo pacman -Syu --config $c'
EOF
        )
        "$1" -c "${lines/https:\/\/github.com\/steelbrain\/reims-vgpu\/releases/$site}" < <(yes '') > "$out/last.log" 2>&1
    }
    # sudo keeps the server's address, which reimsos-channel writes.
    echo 'Defaults env_keep += "REIMS_CTL_RELEASES"' > /etc/sudoers.d/check-pkgs

    # The system as the installer leaves it, whose last step this is.
    cp /etc/pacman.conf "$out/before.conf"
    /usr/lib/reimsos/reimsos-channel refresh
    must "with no weekly that has packages, pacman -Syu updates the system" pacman -Syu --noconfirm
    must "  and says that the weekly has none" grep -q "failed retrieving file 'reimsos.db'" "$out/last.log"
    must "  and the next pacman -Syu does as well" pacman -Syu --noconfirm
    must "  and reims-ctl update" ctl update
    must "  which says that it found no packages" grep -q 'pacman found no packages of the release 2096-12-24' "$out/last.log"
    must "  and pacman -S installs other packages" pacman -S --noconfirm --needed which

    # A system from before [reimsos], whose QEMU runs.
    cp "$out/before.conf" /etc/pacman.conf
    rm -f /etc/pacman.d/reimsos-mirrorlist /var/lib/pacman/sync/reimsos.db
    for sh in bash fish; do
        if bring_over $sh; then echo "WRONG: the command for an older system passes with no release to take"; exit 1; fi
        must "with no release that has packages, the command for an older system ends, in $sh" grep -q "failed retrieving file 'reimsos.db'" "$out/last.log"
    done
    must "  and leaves pacman.conf as it was" cmp "$out/before.conf" /etc/pacman.conf
    must "  and pacman -Syu updates the system" pacman -Syu --noconfirm
    as_release "$repo" 2096-12-31.ccccccc 20961231.000000.ccccccc "$pages/nightly-2096-12-31.ccccccc"
    must "the QEMU of the installed version is kept under its name" test -x "$first/bin/qemu-system-x86_64"
    "$first/bin/qemu-system-x86_64" -M none -display none -S < /dev/null > /dev/null 2>&1 &
    vm=$!
    must "with the first nightly that has packages, the command brings it over, in fish" bring_over fish
    must "  its version is installed" version_is 20961231.000000.ccccccc
    must "  pacman.conf has the section once" test "$(grep -c '^\[reimsos\]' /etc/pacman.conf)" = 1
    must "  before every other repository" test "$(grep -m 2 '^\[' /etc/pacman.conf | tail -n 1)" = '[reimsos]'
    must "  with its servers in a file of its own" grep -qx 'Include = /etc/pacman.d/reimsos-mirrorlist' /etc/pacman.conf
    must "  the QEMU that runs is there still" test -x "$first/bin/reims-vgpu-compile"
    must "  beside the new version's" test -d /opt/reims-vgpu/qemu-2096-12-31.ccccccc
    must "  it follows the weekly releases" test "$(/usr/lib/reimsos/reimsos-channel show)" = stable
    must "  and pacman -Syu updates the system" pacman -Syu --noconfirm
    as_release "$repo" 2097-01-01.aaaaaaa 20970101.000000.aaaaaaa "$pages/2097-01-01.aaaaaaa"
    echo 2097-01-01.aaaaaaa > "$pages/latest"
    must "pacman -Syu brings the first weekly that has packages" pacman -Syu --noconfirm
    must "  its version is installed" version_is 20970101.000000.aaaaaaa
    must "  the QEMU that runs is there still" test -x "$first/bin/reims-vgpu-compile"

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
        mapfile -t t < <(pacman -Sy > /dev/null && targets)
        pacman -Su --noconfirm "${t[@]}" | tee "$out/install.log"
        start "fresh install, start 1"
        finish
        ;;
    update)
        (($# >= 3)) || die "usage: os/check-pkgs.sh update OUT REPO1 REPO2..."
        out=$(new_out "$1")
        shift
        init_pacman
        use_repo "$1"
        mapfile -t t < <(pacman -Sy > /dev/null && targets)
        pacman -Su --noconfirm "${t[@]}" > "$out/install.log"
        start "install of $(basename "$1"), start 1"
        start "install of $(basename "$1"), start 2"
        shift
        for repo in "$@"; do
            use_repo "$repo"
            mapfile -t t < <(pacman -Sy > /dev/null && targets)
            # Only the --assume-installed lines: the update takes what is installed.
            mapfile -t assume < <(printf '%s\n' "${t[@]}" | grep '^--' || true)
            pacman -Su --noconfirm "${assume[@]}" >> "$out/install.log"
            start "update to $(basename "$repo"), start 1"
            start "update to $(basename "$repo"), start 2"
        done
        finish
        ;;
    compare)
        (($# == 2)) || die "usage: os/check-pkgs.sh compare OUT_A OUT_B"
        rc=0
        for f in manifest.txt state.txt; do
            if command diff -u "$1/$f" "$2/$f"; then
                echo "check-pkgs: $f equal ($(grep -c . "$1/$f") lines)"
            else
                echo "check-pkgs: $f DIFFERS"
                rc=1
            fi
        done
        if grep -q '^u ' "$1/manifest.txt" "$2/manifest.txt"; then
            echo "check-pkgs: files no package owns:"
            grep -h '^u ' "$1/manifest.txt" "$2/manifest.txt" | sort -u
            rc=1
        fi
        exit $rc
        ;;
    releases)
        (($# == 2)) || die "usage: os/check-pkgs.sh releases OUT REPO"
        out=$(new_out "$1")
        init_pacman
        use_repo "$2"
        pacman -Syu --noconfirm --needed reimsos python curl sudo fish > "$out/install.log"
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
