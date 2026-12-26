#!/usr/bin/env bash
#
# Checks the session that a login to an installed Reims OS starts: sway with Arch Linux's
# configuration and reimsos-settings' (/etc/sway/config.d/60-reimsos.conf), on sway's headless
# backend, drawn on the CPU, with keys typed through a virtual keyboard (wtype); and the
# user and the system without passwords that the installer makes (its module reimsos-user, and
# reimsos-no-password).
#
#   os/check-session.sh OUT REPO
#
# It runs as root in a new Arch Linux container, which it changes, and which needs no more
# capabilities than Docker's default ones. REPO is os/build-pkgs.sh's repository, with
# reims-vgpu in it. OUT, new or empty, gets sway's log and a picture of each step (grim). A
# check that fails is printed and the rest still run; it then exits 1.
set -euo pipefail

die() {
    echo "check-session: $*" >&2
    exit 1
}

(($# == 2)) || die "usage: os/check-session.sh OUT REPO"
mkdir -p "$1"
[[ -z $(ls -A "$1") ]] || die "$1 is not empty"
out=$(cd "$1" && pwd -P)
repo=$(cd "$2" && pwd -P)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
[[ -f $repo/reimsos.db ]] || die "$repo has no reimsos.db"

pacman-key --init > /dev/null 2>&1
pacman-key --populate archlinux > /dev/null 2>&1
printf '%s\n' '[reimsos]' 'SigLevel = Never' "Server = file://$repo" >> /etc/pacman.conf
# The session's own, as the installer has them (packages@reimsos), then the check's.
pacman -Syu --noconfirm --needed reimsos-settings reims-vgpu sway swaybg waybar foot wofi ly openssh sudo noto-fonts \
    grim wtype jq python sshpass > "$out/install.log" 2>&1 || { tail -n 20 "$out/install.log"; die "pacman failed"; }

# Arch Linux's sway has the file capability cap_sys_nice. A container without it, as Docker's
# default is, may not execute such a file at all, where an installed system may. The session runs
# as well without it, so it is taken off this container's sway.
sway=$(readlink -f "$(command -v sway)")
[[ -z $(getcap "$sway") ]] || setcap -r "$sway"

# Beside the installer's user, which is 1000.
useradd --create-home --uid 2000 --shell /bin/bash check
run=/run/check-session
install -d -m 700 -o check -g check "$run"

# A command in the session, as its user.
as() {
    runuser -u check -- env -C /home/check HOME=/home/check SHELL=/bin/bash XDG_RUNTIME_DIR="$run" \
        SWAYSOCK="$(find "$run" -maxdepth 1 -name 'sway-ipc.*.sock' -print -quit)" \
        WAYLAND_DISPLAY=wayland-1 "$@"
}

bad=0
check() {
    local what=$1
    shift
    if "$@"; then
        echo "ok    $what"
    else
        echo "FAIL  $what"
        bad=1
    fi
}

# Waits up to 15 s for a command to succeed.
soon() {
    local _
    for _ in {1..75}; do
        "$@" && return 0
        sleep 0.2
    done
    return 1
}

tree() { as swaymsg -t get_tree; }
# The windows, one a line: app_id, focused, visible, width, height, title.
windows() {
    tree | jq -r '.. | objects | select(.pid? and .type == "con") |
        [.app_id, .focused, .visible, .rect.width, .rect.height, .name] | @tsv'
}
count() { [[ $(windows | grep -c .) == "$1" ]]; }
# How many reims-ctl windows there are.
guis() { [[ $(windows | cut -f 1 | grep -cx reims-ctl-gui) == "$1" ]]; }
exists() { [[ -e $1 ]]; }
quiet() { ! pgrep -u check -x swaynag > /dev/null; }
# Whether the window with app_id $1 has the focus, the whole width of the screen, and its height
# but for the bar and the tabs.
in_front() {
    windows | awk -F '\t' -v id="$1" -v w="$width" -v h="$height" \
        '$1 == id && $2 == "true" && $3 == "true" && $4 == w && $5 >= h - 60 { found = 1 }
         END { exit !found }'
}
# Keys, once sway and the window have taken the new keyboard: wtype makes one each time, and a
# key at once after can be lost.
keys() { as wtype -s 500 "$@"; }
picture() {
    sleep 1
    as grim "$run/picture.png" && cp "$run/picture.png" "$out/$1.png"
}

rc=0
as env WLR_BACKENDS=headless WLR_RENDERER=pixman sway -C > "$out/config.log" 2>&1 || rc=$?
check "sway takes the configuration" test "$rc" == 0
check "sway reports nothing in it" \
    bash -c "! grep -E 'Error|error on line|Warning on line|\[ERROR\]' '$out/config.log'"

# Each program that a key of sway's configuration runs is there: in the session as installed above,
# or, as this container goes without the reimsos package's drivers and network, named among the
# packages it brings.
brought=$(LC_ALL=C pacman -Si reimsos/reimsos | sed -n 's/^Depends On *: //p')
while read -r program; do
    # shellcheck disable=SC2016 # the inner shell's
    check "a key's $program is installed" \
        bash -c 'command -v "$1" > /dev/null || grep -qwF -- "$1" <<< "$2"' _ "$program" "$brought"
done < <(sed -nE "s/^[^#]*bindsym .* exec +(--no-startup-id +)?'?([^ '$]+).*/\\2/p" \
    /etc/sway/config /etc/sway/config.d/*.conf | sort -u)

# The keyboard as the installer sets it, and sway started as ly does, after /etc/profile.
install -d /etc/X11/xorg.conf.d
cat > /etc/X11/xorg.conf.d/00-keyboard.conf << 'EOF'
Section "InputClass"
        Identifier "system-keyboard"
        MatchIsKeyboard "on"
        Option "XkbLayout" "ch"
        Option "XkbModel" "pc105"
        Option "XkbVariant" "fr"
        Option "XkbOptions" "terminate:ctrl_alt_bksp"
EndSection
EOF
session() { as swaymsg -t get_version > /dev/null 2>&1; }
# Starts it, with its log in $out/$1.
start() {
    as env WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman \
        sh -c '. /etc/profile; exec sway -d' > "$out/$1" 2>&1 &
    soon session || { tail -n 20 "$out/$1"; die "sway did not start"; }
    as swaymsg output HEADLESS-1 resolution 1280x800 > /dev/null
}
start sway.log
read -r width height < <(as swaymsg -t get_outputs | jq -r '.[0].rect | "\(.width) \(.height)"')

# No keyboard but wtype's own is here, which brings its layout; libxkbcommon takes any other's
# from these where sway's configuration names none. Its user reads them: root needs a capability
# for that which Docker's default container is without.
check "sway has the installer's keyboard layout" test \
    "$(as cat "/proc/$(pgrep -u check -x sway)/environ" | tr '\0' '\n' | grep '^XKB_DEFAULT_' | sort | paste -sd ' ')" == \
    'XKB_DEFAULT_LAYOUT=ch XKB_DEFAULT_MODEL=pc105 XKB_DEFAULT_OPTIONS=terminate:ctrl_alt_bksp XKB_DEFAULT_VARIANT=fr'
check "and its configuration names no other" bash -c "! grep -rE '^[^#]*xkb_' /etc/sway"
check "the session starts in reims-ctl's window, which fills the screen and has the keyboard" \
    soon in_front reims-ctl-gui
check "it is the one window" count 1
check "and no bar asks anything over it" quiet
picture 1-start

as swaymsg reload > /dev/null
sleep 3
check "a reload of sway's configuration opens no second one" count 1

# A window as a VM's: its app_id, resizable.
as foot --app-id reims-vgpu --title 'A VM' sleep 1000 > /dev/null 2>&1 &
vm=$!
check "a VM's window opens in front at full size" soon in_front reims-vgpu
check "reims-ctl's is behind it" count 2
picture 2-vm
pkill -u check -f '^sleep 1000$' || true
wait "$vm" || true
check "once it closes reims-ctl's is in front" soon in_front reims-ctl-gui

# An idle window costs no CPU time: its process's, in hundredths of a second, over 20 s.
gui=$(pgrep -o -u check -x reims-ctl-gui)
cpu() { awk '{ print $14 + $15 }' "/proc/$gui/stat"; }
sleep 5
before=$(cpu)
sleep 20
used=$(($(cpu) - before))
echo "      reims-ctl-gui used $used hundredths of a second of CPU time in 20 s"
check "reims-ctl's window idles" test "$used" -le 2

# The bar's buttons, found by their background on a picture of the bar.
color=$(sed -n '/#custom-terminal {/,/}/s/^ *background: #\([0-9a-f]\{6\}\);$/\1/p' /usr/lib/reimsos/waybar.css)
bar() { python3 -I "$here/check-session-bar.py" "$@"; }
buttons() { as grim -t ppm -g "0,0 ${width}x30" - | bar buttons "$color"; }
shows() { [[ $(buttons | grep -c .) == "$1" ]]; }
# Clicks the button at place $1 from the left; no such button is a failure that says so.
press() {
    local x y
    read -r x y < <(buttons | sed -n "$1p") || { echo "      the bar shows no button $1"; return 1; }
    as python3 -I - click "$x" "$y" "$width" "$height" < "$here/check-session-bar.py"
}
check "the bar shows its reims-ctl and Terminal buttons" soon shows 2
check "a click on the second is made" press 2
check "it opens a terminal" soon in_front foot
picture 3-bar-terminal
check "a click on the first is made" press 1
check "it brings reims-ctl's window to the front" soon in_front reims-ctl-gui
check "and opens no second one" guis 1

keys -M logo -M shift -k q -m shift -m logo
check "Windows+Shift+Q closes reims-ctl's window" soon guis 0
check "the terminal is in front" soon in_front foot
check "another click on the first is made" press 1
check "it opens reims-ctl again" soon in_front reims-ctl-gui
keys -M logo -M shift -k q -m shift -m logo
check "which closes again" soon guis 0
keys 'touch shell-works' -k Return
check "the terminal has a shell" soon exists /home/check/shell-works
picture 4-shell
keys exit -k Return
check "whose end closes it" soon count 0
picture 4-background

keys -M logo -k Return -m logo
check "Windows+Enter opens a terminal" soon in_front foot

keys -M logo -k d -m logo
check "Windows+D opens the list of apps" soon pgrep -u check -x wofi
picture 5-apps
# wofi narrows its list a moment after the last letter.
keys reims-ctl -s 1000 -k Return
check "which has reims-ctl" soon in_front reims-ctl-gui
picture 5-apps-reims-ctl
keys -M logo -M shift -k q -m shift -m logo
check "and closes" soon count 1

keys -M logo -M shift -k q -m shift -m logo
check "Windows+Shift+Q closes the window" soon count 0

keys -M logo -M shift -k e -m shift -m logo
# Whether a bar at the top asks $1.
asks() { pgrep -u check -x -a swaynag | grep -qF -- "-m $1"; }
unasked() { pkill -u check -x swaynag || true; }
check "Windows+Shift+E asks how to end the session" soon asks 'Log out, restart or shut down?'
picture 6-end
unasked

# Its buttons, with a reims-ctl that lists VMs as the real one does, and a systemctl that says what
# the real one says where logind refuses, and turns nothing off.
install -d "$run/bin"
cat > "$run/bin/reims-ctl" << 'EOS'
#!/bin/bash
[[ $1 == list && -e ${0%/*}/vms ]] || exit 0
echo 'NAME                 STATE       CPUS  MEMORY GRAPHICS    DIR
tahoe                running        8   16 GB reims       ~/vms/tahoe
sonoma               stopped        8   16 GB reims       ~/vms/sonoma
sequoia              paused         8   16 GB reims       ~/vms/sequoia

sequoia is paused: it was asked to'
EOS
cat > "$run/bin/systemctl" << 'EOS'
#!/bin/bash
echo "$*" >> "${0%/*}/asked"
[[ $* == *-i* ]] || { echo 'Call to PowerOff failed: Access denied due to active block inhibitor' >&2; exit 1; }
EOS
install -m 666 /dev/null "$run/bin/asked"
chmod 755 "$run/bin/reims-ctl" "$run/bin/systemctl"
touch "$run/bin/vms"
leave() { as env PATH="$run/bin:$PATH" /usr/lib/reimsos/reimsos-leave "$@" > /dev/null 2>&1 & }
for how in logout reboot poweroff; do
    leave "$how"
    lost='What is not saved there is lost.'
    [[ $how != logout ]] || lost='It runs on after you log out, but its window does not come back.'
    check "a $how names the VMs macOS runs in and asks again" soon asks \
        "macOS is running in tahoe and sequoia. $lost -s Go back -Z"
    picture "7-end-$how"
    unasked
done
check "and none went on" test ! -s "$run/bin/asked"
rm "$run/bin/vms"
leave poweroff
check "a shutdown that does not come is said" soon asks \
    'The computer stays on: Call to PowerOff failed: Access denied due to active block inhibitor'
picture 8-end-refused
unasked
leave poweroff anyway
check "and the button beside it goes on past the refusal" soon grep -qx 'poweroff -i' "$run/bin/asked"
check "the session is still there" session

# The bar: waybar, still up, and the keys it names, which the checks above typed.
check "the bar is waybar" soon pgrep -u check -x waybar
line=$(jq -r '."custom/keys".format' /usr/lib/reimsos/waybar.json)
echo "      the bar: $line"
check "sway has one bar" test "$(as swaymsg -t get_bar_config | jq length)" == 1
for key in Windows+Enter Windows+D Windows+Shift+Q Windows+Shift+E; do
    check "the bar names $key" grep -qF "$key: " <<< "$line"
done

# On a screen narrower than its texts the hints give way, rather than run on over the clock and
# past the screen's end. A battery and a network's long name make a laptop's screen as narrow.
back=$(sed -n '/window#waybar {/,/}/s/^ *background: #\([0-9a-f]\{6\}\);$/\1/p' /usr/lib/reimsos/waybar.css)
ends_clean() {
    local w
    for w in 800 790 780; do
        as swaymsg output HEADLESS-1 resolution "${w}x600" > /dev/null
        sleep 2
        [[ $(as grim -t ppm -g "$((w - 4)),0 4x26" - | tail -c $((4 * 26 * 3)) |
            od -An -v -tx1 -w3 | tr -d ' ' | sort -u) == "$back" ]] || return 1
    done
}
check "the bar's texts end before a narrow screen does" ends_clean
picture 9-narrow

as swaymsg exit > /dev/null 2>&1 || true

# The user the installer makes (os/profile's module reimsos-user), with its commands run in this
# container and its files written under $root.
root=$run/root
mkdir "$root"
python3 -I - "$here/profile/airootfs/usr/lib/calamares/modules/reimsos-user/main.py" "$root" << 'EOF'
import runpy, subprocess, sys, types

stored = {"rootMountPoint": sys.argv[2]}
lib = types.ModuleType("libcalamares")
lib.globalstorage = types.SimpleNamespace(value=stored.get, insert=stored.__setitem__)
lib.utils = types.SimpleNamespace(target_env_call=subprocess.call)
sys.modules["libcalamares"] = lib
failed = runpy.run_path(sys.argv[1])["run"]()
if failed or (stored["username"], stored["hostname"]) != ("reims", "reims-os"):
    sys.exit("check-session: reimsos-user: {} {}".format(failed, stored))
EOF
sudo_asks() { ! runuser -u reims -- sudo -n true 2> /dev/null; }
check "the installer's user is reims, 1000, and in the kvm and wheel groups" \
    test "$(id -u reims) $(id -nG reims | tr ' ' '\n' | grep -cxE 'kvm|wheel')" == '1000 2'
check "root's account is locked" test "$(passwd --status root | cut -d ' ' -f 2)" == L
check "the computer is reims-os" grep -qx reims-os "$root/etc/hostname"
check "sudo takes the user's rule" visudo -cqf "$root/etc/sudoers.d/10-installer"

# Limine's menu where other systems start from the same EFI system partition: limine.conf as
# CachyOS's installer writes it over theirs, and the two steps of reimsos-boot-entries around it.
entries=$here/profile/airootfs/usr/local/bin/reimsos-boot-entries
boot=$root/boot
mkdir -p "$boot/EFI/limine" "$boot/EFI/BOOT" "$root/etc/default" /dev/disk/by-uuid
touch /dev/disk/by-uuid/aaaa
cat > "$boot/limine.conf" << 'EOF'
timeout: 5
wallpaper: boot():/theirs.png
${KERNELS}=boot():/theirs

comment: machine-id=11111111111111111111111111111111
/+CachyOS
  //linux-cachyos
  protocol: linux
  path: ${KERNELS}/vmlinuz
  cmdline: quiet rw root=UUID=aaaa

  //Snapshots
/+Reims OS
comment: machine-id=22222222222222222222222222222222
  //linux-cachyos
  cmdline: quiet root=UUID=aaaa
/+Replaced
  //linux
  cmdline: quiet root=UUID=bbbb
/+Other systems and bootloaders
//Windows
	protocol: efi_chainload
/EFI fallback
path: boot():/EFI/BOOT/BOOTX64.EFI
EOF
printf '%s\n' '/Arch Linux' '  protocol: linux' '  cmdline: root=/dev/mapper/root' > "$boot/EFI/limine/limine.conf"
"$entries" keep "$root"
printf '%s\n' 'timeout: 5' 'default_entry: 2' '' 'comment: machine-id=33333333333333333333333333333333' \
    '/+CachyOS' '/+Other systems and bootloaders' '//Windows' > "$boot/limine.conf"
echo 'ESP_PATH="/boot"' > "$root/etc/default/limine"
"$entries" "$root"
cp "$boot/limine.conf" "$out/limine.conf"
check "Limine's menu has Reims OS first, then the other systems, less one whose disk is gone" test \
    "$(grep -E '^/[^/]' "$boot/limine.conf" | paste -sd ,)" == \
    '/+Reims OS,/+Other systems and bootloaders,/+CachyOS,/+Reims OS (installed before),/EFI fallback,/Arch Linux'
check "Reims OS's machine-id is under its name" \
    grep -qx 'comment: machine-id=33333333333333333333333333333333' <(grep -A 1 -x '/+Reims OS' "$boot/limine.conf")
# shellcheck disable=SC2016 # a macro of limine.conf's
check "each with its machine-id and what is under it" test \
    "$(grep -A 5 '^/+CachyOS$' "$boot/limine.conf" | tr -s ' \n' ' ')" == \
    '/+CachyOS comment: machine-id=11111111111111111111111111111111 //linux-cachyos protocol: linux path: ${KERNELS}/vmlinuz cmdline: quiet rw root=UUID=aaaa '
check "with the macros they use, and none of their settings" test \
    "$(grep -cF "\${KERNELS}=boot():/theirs" "$boot/limine.conf") $(grep -c wallpaper "$boot/limine.conf")" == '1 0'
check "and no limine.conf is left that Limine reads before it" \
    test ! -e "$boot/EFI/limine/limine.conf"

# A system without passwords, as the installer's shellprocess@reimsos-no-password makes one, on
# ly's and the SSH server's own configurations. The package's install alone made none.
check "installed, the package leaves sudo asking" sudo_asks
sed -e 's/^auto_login_session = null$/auto_login_session = sway/' \
    -e 's/^auto_login_user = null$/auto_login_user = reims/' /etc/ly/config.ini > "$run/expected"
check "ly's configuration has its two settings, unset" \
    test "$(diff /etc/ly/config.ini "$run/expected" | grep -c '^>')" == 2
rc=0
/usr/lib/reimsos/reimsos-no-password reims || rc=$?
check "reimsos-no-password runs" test "$rc" == 0
check "ly logs the user in to sway, and nothing else of it changes" \
    cmp /etc/ly/config.ini "$run/expected"
check "the user's password is empty, not locked" \
    test "$(passwd --status reims | cut -d ' ' -f 2)" == NP
check "sudo asks for none" runuser -u reims -- sudo -n true
check "sudo takes its configuration" visudo -cq
ssh-keygen -A > /dev/null
/usr/bin/sshd -p 2222
# Whether the SSH server refuses the user with the password $1.
refused() {
    ! SSHPASS=$1 sshpass -e ssh -p 2222 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
        -o PreferredAuthentications=none,password,keyboard-interactive reims@127.0.0.1 true \
        2> "$run/ssh.log" && grep -q 'Permission denied' "$run/ssh.log"
}
check "the SSH server refuses an empty password" refused ''
check "and any other" refused anything
cat "$run/ssh.log"
# F1 at ly's screen while a VM runs: the shutdown is refused, and ly, which ended for it, comes back.
check "ly's unit is the one its drop-in names" test -f /usr/lib/systemd/system/ly@.service
check "ly's unit starts it again after a refused shutdown, however often" \
    test "$(grep -vE '^(#|$)' /usr/lib/systemd/system/ly@.service.d/10-reimsos-restart.conf |
        tr '\n' ' ')" == \
    '[Unit] StartLimitIntervalSec=0 [Service] Restart=on-failure RestartSec=5s '
check "sway is a session ly has" test -f /usr/share/wayland-sessions/sway.desktop

((bad == 0)) || die "a check failed"
echo "check-session: the session passes"
