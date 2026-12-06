#!/usr/bin/env bash
#
# Checks Reims OS's packages (os/build-pkgs.sh's repositories) as an installed system meets them:
# a fresh install, an update through a series of package sets with the migrations run as the
# next start runs them, and a package whose bytes are not the repository's. Each mode runs as
# root in its own new Arch Linux container, which it changes; `compare` runs anywhere.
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
#
# OUT, new or empty, gets: steps.txt, each step's runner exit and state; manifest.txt, one line
# a path of each of our packages' files, `d|f|l MODE OWNER SHA256|TARGET PATH`, with every file
# in our directories that no package owns as `u PATH`, a gap a compare shows; state.txt, the
# record and the queue; checks.txt, the units' states, pacman -Qkk, reimsos-version and
# os-release, which must name Reims OS at that version; and where reims-vgpu is installed,
# vgpu.txt: reims-ctl's version, the QEMU doctor names, update's refusal, and the libraries its
# programs link, each a check that fails the run. A repository is a directory with reimsos.db;
# where it has reimsos but no reims-vgpu, the install assumes reims-vgpu at reimsos's version (a
# check of the other two).
set -euo pipefail

ours=(reimsos reimsos-settings reims-vgpu)
# Our directories, where a file no package owns shows in the manifest, but the runner's record
# and queue, which state.txt compares.
dirs=(/usr/lib/reimsos /var/lib/reimsos /opt/reims-vgpu /usr/share/licenses/reims-vgpu)
runner_files=(/var/lib/reimsos/migration /var/lib/reimsos/migrate-queued)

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
# beside it that doctor names, update's refusal with exit 1 (packaged.toml), and every library
# its programs link found. Each line in OUT/vgpu.txt; exits 1 where one fails.
vgpu_checks() {
    local bad=0 qemu=/opt/reims-vgpu/qemu/bin/qemu-system-x86_64 rc lib
    {
        echo "reims-ctl --version: $(reims-ctl --version 2>&1 | head -n 1)"
        echo "qemu --version: $("$qemu" --version 2>&1 | head -n 1)"
        echo "doctor's QEMU line: $(reims-ctl doctor 2>&1 | grep -E '^(ok  |FAIL) qemu: ' | head -n 1)"
        rc=0
        reims-ctl update > /tmp/update.txt 2>&1 || rc=$?
        echo "reims-ctl update: exit $rc: $(head -n 1 /tmp/update.txt)"
        for lib in "$qemu" /opt/reims-vgpu/bin/reims-ctl /opt/reims-vgpu/bin/reims-util; do
            echo "ldd $lib: $(ldd "$lib" 2>&1 | grep -c 'not found') not found"
        done
    } > "$out/vgpu.txt"
    cat "$out/vgpu.txt"
    grep -q "^doctor's QEMU line: ok   qemu: $qemu " "$out/vgpu.txt" || { echo "check-pkgs: doctor names another QEMU"; bad=1; }
    grep -q '^reims-ctl update: exit 1: .*sudo pacman -Syu' "$out/vgpu.txt" || { echo "check-pkgs: update did not defer to pacman"; bad=1; }
    grep -q '^ldd .*: [1-9][0-9]* not found' "$out/vgpu.txt" && { echo "check-pkgs: a library is missing"; bad=1; }
    ((bad == 0)) || exit 1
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
