#!/usr/bin/env bash
#
# Builds and installs reims-ctl, and the QEMU it runs, with reims-vgpu's own
# GPU device on this checkout's reims-vgpu.
#
#   scripts/install-ctl.sh [--yes] [--update] [--skip-qemu]
#   scripts/install-ctl.sh --remove-usb-rule [--yes]
#
# The library runs on Vulkan everywhere (on a Mac on Mesa's KosmicKrisp, which
# Homebrew's mesa has on macOS 26 and later), and VMs run on QEMU built on it:
# - Linux on x86-64 (Ubuntu or Debian, Fedora, Arch or CachyOS; other
#   distributions get the list of what to install): x86-64 VMs on KVM, and
#   arm64 VMs, emulated by TCG;
# - Windows on x86-64, in MSYS2's CLANG64 shell, whose clang builds the
#   library and QEMU (QEMU builds on Windows only with MinGW): x86-64 VMs on
#   the Windows Hypervisor Platform;
# - arm64 Macs: arm64 VMs on HVF;
# - Linux on arm64 (Ubuntu or Debian, Fedora, Arch): arm64 VMs on KVM.
# reims-ctl makes an arm64 VM by restoring macOS from an IPSW, and boots it
# with Ambrosia. This script:
#   1. checks the build's dependencies, and on Linux vulkan-tools, whose
#      vulkaninfo reims-ctl report runs, and offers to install those missing
#      (apt, pacman or dnf, through sudo; on Windows, MSYS2's pacman, in up to
#      three tries; on a Mac, Homebrew's, and Xcode's command line tools are
#      needed), and rustup through rustup.rs, beside any other cargo, whose
#      installer asks its own questions;
#   2. fetches vendor/qemu, QEMU's source, where it is empty or a fetch of it
#      was interrupted, or with --update, without QEMU's own submodules (its
#      build fetches what it needs), and says where vendor/qemu has another
#      commit checked out than the one this checkout names, as a git pull by
#      hand leaves it, which QEMU then builds from; cargo fetches metal2vulkan
#      itself, at the commit the library's Cargo.toml names;
#   3. builds the library (cargo xtask dist) on Vulkan and QEMU on it, in
#      ~/.cache/reims-ctl, and installs QEMU, with the library's stage helper,
#      and on Linux the Bluetooth sharing service's program, which only
#      reims-ctl bluetooth-sharing install sets up, beside its binaries, into
#      ~/.local/share/reims-ctl/qemu/<build>. A build never replaces another: a
#      running VM keeps the binary it started with;
#   4. installs reims-ctl with cargo install (into ~/.cargo/bin, or
#      CARGO_INSTALL_ROOT's bin), links qemu/current to the QEMU just built,
#      which matches it;
#   5. installs reims-util beside it, which makes a new x86-64 VM's OpenCore
#      image and downloads its macOS installer from Apple, where x86-64 VMs
#      run, and downloads Ambrosia, the arm64 VMs' firmware, where they run.
#      reims-ctl does (__record-install): reims-util at the commit it names
#      (crates/reims-ctl/src/reims_util.rs), replacing one from another commit
#      and leaving one at that commit as it is, and Ambrosia's release
#      (crates/reims-ctl/src/ambrosia.rs);
#   6. on Linux, writes reims-vgpu.desktop into ~/.local/share/applications
#      (XDG_DATA_HOME's applications), a hidden app entry for the VMs'
#      windows, whose app ID it names, so GNOME keeps the answer to its
#      question whether a window may take the shell's shortcuts; an entry
#      there an install did not write is left as it is.
#
# --yes       install what is missing without asking (rustup with -y too)
# --update    pull this checkout first (fast-forward only), putting back the
#             committed Cargo.lock the build rewrote; where the remote branch
#             was force-pushed, the checkout's commit is kept on a branch
#             BRANCH-before-update-DATE and the checkout moves to the remote's;
#             reims-ctl update runs this
# --skip-qemu install reims-ctl alone, keeping the installed QEMU, which it
#             needs; it warns where the QEMU or library this checkout builds
#             changed since that QEMU's build
# --remove-usb-rule
#             on Linux, remove the udev rule an install wrote for USB
#             passthrough, /etc/udev/rules.d/70-reims-ctl-usb.rules, with sudo,
#             reload udev's rules and apply them to the USB devices plugged in,
#             then remove your markers that keep usbmuxd off an iPhone or iPad
#             a running VM has; build and install nothing. A rule file holding
#             lines an install did not write is left as it is
#
# Environment: CARGO_TARGET_DIR, the library's build (default the checkout's
# target/); XDG_DATA_HOME and XDG_CACHE_HOME move the install, with reims-ctl's
# record of it, which reims-ctl update reads, and the build from ~/.local/share
# and ~/.cache.
#
# REIMS_INSTALL_SKIP_HOST_CHECKS=1 skips the checks of this host for the VMs
# it runs, with the changes they offer to make through sudo, and says once that
# it skipped them: on Linux, the kernel's version, KVM, /dev/udmabuf and its
# group, vm.max_map_count, MGLRU's min_ttl_ms, the udev rule for USB
# passthrough and the kvm group; on Windows, the Windows Hypervisor Platform. A
# Mac has none to skip: its one check for VMs, of its macOS release, decides
# whether mesa, a dependency, is installed. It never skips what the build needs
# or refuses: the host's OS and architecture, the CLANG64 shell, a path with a
# space, an apostrophe or a letter the build cannot read, the dependencies and
# their installs, rustup, vendor/qemu, and --skip-qemu's need of an installed
# QEMU. reims-ctl doctor checks the host whenever you run it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The PATH this ran with, which the user's shell has; the build's own puts rustup's first.
START_PATH="$PATH"
YES=0 UPDATE=0 SKIP_QEMU=0 REMOVE_USB_RULE=0
for arg in "$@"; do
  case "$arg" in
    --yes | -y) YES=1 ;;
    --update) UPDATE=1 ;;
    --skip-qemu) SKIP_QEMU=1 ;;
    --remove-usb-rule) REMOVE_USB_RULE=1 ;;
    -h | --help)
      sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "unknown option: $arg (see --help)" >&2
      exit 2
      ;;
  esac
done
# Unset, or anything but 1, the host's checks run.
SKIP_HOST_CHECKS=0
[[ ${REIMS_INSTALL_SKIP_HOST_CHECKS:-} == 1 ]] && SKIP_HOST_CHECKS=1

bold=$'\033[1m' red=$'\033[31m' yellow=$'\033[33m' green=$'\033[32m' off=$'\033[0m'
[[ -t 1 ]] || bold='' red='' yellow='' green='' off=''
say() { printf '%s==> %s%s\n' "$bold" "$*" "$off"; }
warn() { printf '%swarning:%s %s\n' "$yellow" "$off" "$*" >&2; }
die() {
  printf '%serror:%s %s\n' "$red" "$off" "$*" >&2
  exit 1
}
# ask QUESTION: yes with --yes; no without a terminal to ask on.
ask() {
  [[ $YES == 1 ]] && return 0
  [[ -t 0 ]] || return 1
  local a
  read -r -p "$1 [Y/n] " a
  [[ -z $a || $a == [yY]* ]]
}
# pacman_tries ARGS: pacman ARGS, MSYS2's install on Windows, in up to three
# tries, 5 seconds apart. A download from MSYS2's mirrors can stall, and pacman
# then fails the whole transaction, installing nothing (measured: the Release
# workflow's Windows build of 2026-12-06, "Operation too slow" from every
# mirror); the packages it did download stay in its cache for the next try.
# Each failed try says so on a line of its own, and the third one's exit status
# is the function's, which stops the script.
pacman_tries() {
  local try rc
  for try in 1 2 3; do
    rc=0
    pacman "$@" || rc=$?
    [[ $rc == 0 ]] && return 0
    if ((try == 3)); then
      printf '%serror:%s pacman failed (try 3 of 3, exit %s): stopping\n' "$red" "$off" "$rc" >&2
      return "$rc"
    fi
    warn "pacman failed (try $try of 3, exit $rc): trying again in 5 seconds"
    sleep 5
  done
}

OS="$(uname -s)" ARCH="$(uname -m)"
# The udev rule file USB passthrough takes on Linux, which the host's checks
# below write. Its first line lets QEMU, running as the user, open USB devices;
# its second keeps usbmuxd off an iPhone or iPad while a VM given it runs.
# reims-ctl's usb::UDEV_RULE_FILE, usb::UDEV_RULE and usb::UDEV_HOLD_RULE are
# the same, which its tests check.
usb_rule_file=/etc/udev/rules.d/70-reims-ctl-usb.rules
usb_rule='SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{bDeviceClass}!="09", GROUP="kvm", MODE="0664", TAG+="uaccess"'
usb_hold_rule='SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ENV{USBMUX_SUPPORTED}=="1", ATTR{serial}=="?*", TEST=="/run/user/*/reims-ctl/usb-hold/$attr{serial}", ENV{SYSTEMD_WANTS}="", ENV{USBMUX_SUPPORTED}=""'
usb_rule_header='# reims-ctl: USB devices for VMs (reims-ctl usb --help)'
# usb_rule_foreign FILE: the lines of FILE an install did not write, one a line;
# none where it holds only an install's: the header and the first line (an
# older install's), or the header and both.
usb_rule_foreign() {
  grep -vxF -e "$usb_rule_header" -e "$usb_rule" -e "$usb_hold_rule" "$1" || true
}
# --remove-usb-rule: the rule file goes, where it holds only an install's lines,
# and then the markers in the user's runtime directory, which reims-ctl writes
# while a VM given an iPhone or iPad runs (reims-ctl's usb::hold_ios); another
# user's do nothing once the file is gone, and go as their runtime directory
# does. Nothing is built or installed.
if [[ $REMOVE_USB_RULE == 1 ]]; then
  if [[ $OS != Linux ]]; then
    say "There's no udev rule to remove: an install writes one on Linux alone"
    exit 0
  fi
  if [[ -e $usb_rule_file ]]; then
    foreign="$(usb_rule_foreign "$usb_rule_file")"
    if [[ -n $foreign ]]; then
      warn "$usb_rule_file holds lines an install did not write, so it stays as it is: remove reims-ctl's own lines from it yourself, the comment that names reims-ctl and the lines that start SUBSYSTEM==\"usb\", ENV{DEVTYPE}==\"usb_device\". The other lines:"
      printf '%s\n' "$foreign" >&2
      exit 1
    fi
    if ! ask "Remove the udev rule $usb_rule_file, which lets VMs have this host's USB devices, with sudo?"; then
      say "Kept $usb_rule_file"
      exit 0
    fi
    sudo rm -f -- "$usb_rule_file"
    # Applied to the devices plugged in now, as the install's trigger applied the
    # rule.
    sudo udevadm control --reload && sudo udevadm trigger --subsystem-match=usb --action=change ||
      warn "udev did not apply its rules again: USB devices plugged in now keep the access the removed rule gave them until they're plugged in again, or until a restart"
    say "Removed $usb_rule_file"
  else
    say "There's no $usb_rule_file to remove"
  fi
  hold_dir="/run/user/$(id -u)/reims-ctl/usb-hold"
  if [[ -d $hold_dir ]]; then
    rm -rf -- "$hold_dir"
    say "Removed your markers in $hold_dir"
  fi
  exit 0
fi
# QEMU_TARGETS: QEMU's targets for this host's VMs, x86_64-softmmu for x86-64
# VMs and aarch64-softmmu for arm64 VMs, each built into a binary of its own,
# QEMU_BINARIES (qemu-system-x86_64 and qemu-system-aarch64, .exe on Windows),
# with QEMU_BINARY the first. A target is one entry here, so a host can build
# one without the other. gnutls, where arm64 VMs run, gives QEMU its ciphers:
# without a crypto library QEMU has no AES, which vmapple's AES engine needs (a
# macOS guest uses it as it mounts its root volume), and refuses to start an
# arm64 VM. It is enabled by name, so that configure stops where it is
# missing, as are libusb (usb-host, USB passthrough), SPICE (-spice, a
# display a SPICE client connects to) and, on Linux and Windows, zstd:
# configure leaves out an optional feature whose library it does not find,
# saying nothing, and a QEMU without zstd refuses to open a qcow2 whose
# header names zstd compression: a user's disk that create --disk takes can
# be one, and compact keeps an image's compression type. On Linux, the VNC
# server's JPEG encoding is disabled by name: Debian's GTK headers pull in
# libjpeg, whose library there, libjpeg.so.62, Ubuntu's main archive and Arch
# do not have (theirs is libjpeg.so.8), so a release archive built on Debian
# with it would not load on them. reims-ctl starts no VNC server.
case "$OS/$ARCH" in
  Linux/x86_64)
    PLATFORM=linux-x86_64
    QEMU_TARGETS=(x86_64-softmmu aarch64-softmmu)
    QEMU_CONFIGURE=(--enable-kvm --disable-sdl --enable-gtk
      --enable-slirp --enable-libusb --enable-spice --enable-gnutls
      --enable-zstd --disable-vnc-jpeg)
    ;;
  MINGW*/x86_64 | MSYS*/x86_64)
    [[ ${MSYSTEM:-} == CLANG64 ]] || die "on Windows, run this in MSYS2's CLANG64 shell (\"MSYS2 CLANG64\" in the Start menu), whose clang builds the library and QEMU; this is its ${MSYSTEM:-MSYS} shell"
    PLATFORM=windows-x86_64
    # x86-64 VMs on WHPX, the Windows Hypervisor Platform, in place of KVM, and
    # arm64 VMs under TCG, QEMU's emulation, as on x86-64 Linux; usbredir for
    # QEMU's usb-redir device, which connects a guest USB port to a usbredir
    # chardev, and which reims-ctl attaches no VM's device through yet; the
    # binaries in the prefix's bin, as reims-ctl runs them (qemu/current/bin);
    # SPICE's protocol headers, which build the qemu-vdagent chardev that carries
    # the guest's clipboard to the win32-clipboard object (the host's clipboard),
    # and the SPICE server (-spice, a display a SPICE client connects to), each
    # required by name; -Wno-pragma-pack, since MSYS2's SPICE headers open
    # #pragma pack(push,1) in start-packed.h and close it in end-packed.h, which
    # clang warns of in every file that includes spice.h; and no guest agent,
    # which reims-ctl does not use and whose Windows build needs windmc, which
    # none of the packages below provides.
    QEMU_TARGETS=(x86_64-softmmu aarch64-softmmu)
    QEMU_CONFIGURE=(--enable-whpx --enable-spice-protocol --enable-spice --disable-sdl --enable-gtk
      --enable-slirp --enable-libusb --enable-usb-redir --enable-gnutls --enable-zstd --disable-guest-agent
      --extra-cflags=-Wno-pragma-pack --bindir=bin)
    ;;
  Darwin/arm64)
    PLATFORM=macos-arm64
    # HVF, and no window of QEMU's own: the display's window is the library's.
    # The rest are QEMU's defaults, but for each optional library Homebrew can
    # supply that an arm64 VM on a Mac does not use, turned off by name, so
    # that a user's QEMU links none of them whatever else Homebrew holds:
    # displays and a keymap tool beside the library's window (SDL, GTK,
    # libepoxy, SPICE, VNC's JPEG and PNG, xkbcommon); sound backends, as an
    # arm64 VM under HVF has no sound device (JACK, sndio); USB passthrough,
    # which is for Linux and Windows hosts (libusb, usbredir); disks other
    # than the VM's own raw files (libssh, libnfs, libiscsi, zstd); lzfse,
    # which only reads a DMG's lzfse-compressed chunks (the dmg format and its
    # probe, which each start's check of the VM's disk uses, stay); migration's
    # and dumps' compression (lzo, snappy); the disassembler (capstone);
    # virtio-nsm's CBOR (libcbor); VDE networking (vde); and Linux's
    # interfaces (seccomp, cap-ng, attr, numa, libdw, libudev, FUSE,
    # keyutils). libfdt is QEMU's own copy, not Homebrew's dtc. What macOS
    # provides stays on, and so does every feature with no library: not
    # --without-default-features, which turns those off too, some with no
    # line in any record of the build (docs/lessons.md).
    QEMU_TARGETS=(aarch64-softmmu)
    QEMU_CONFIGURE=(--enable-hvf --enable-slirp --enable-gnutls --enable-pixman
      --enable-fdt=internal
      --disable-sdl --disable-gtk --disable-opengl --disable-spice-protocol
      --disable-spice --disable-vnc-jpeg --disable-png --disable-xkbcommon
      --disable-jack --disable-sndio --disable-libusb --disable-usb-redir
      --disable-libssh --disable-libnfs --disable-libiscsi --disable-lzfse
      --disable-zstd --disable-lzo --disable-snappy --disable-capstone
      --disable-libcbor --disable-vde --disable-seccomp --disable-cap-ng
      --disable-attr --disable-numa --disable-libdw --disable-libudev
      --disable-fuse --disable-libkeyutils)
    ;;
  Linux/aarch64)
    PLATFORM=linux-arm64
    QEMU_TARGETS=(aarch64-softmmu)
    QEMU_CONFIGURE=(--enable-kvm --disable-sdl --disable-gtk --enable-slirp
      --enable-libusb --enable-gnutls --enable-zstd --disable-vnc-jpeg)
    ;;
  *) die "reims-ctl runs x86-64 VMs on Linux and Windows x86-64 hosts, and arm64 VMs on arm64 Macs, arm64 Linux, and Linux and Windows on x86-64; this is $OS on $ARCH" ;;
esac
EXE=""
[[ $PLATFORM != windows-* ]] || EXE=.exe
QEMU_BINARIES=()
for t in "${QEMU_TARGETS[@]}"; do QEMU_BINARIES+=("qemu-system-${t%-softmmu}$EXE"); done
QEMU_CONFIGURE=(--target-list="$(IFS=,; echo "${QEMU_TARGETS[*]}")" "${QEMU_CONFIGURE[@]}")
QEMU_BINARY=${QEMU_BINARIES[0]}
# WINDOWS: in MSYS2 on Windows, whose own HOME is not the user's profile, where
# reims-ctl keeps its files (%USERPROFILE%, as rustup and cargo do).
WINDOWS=0 USER_HOME=$HOME
if [[ ${PLATFORM:-} == windows-* ]]; then
  WINDOWS=1 USER_HOME="$(cygpath -u "$USERPROFILE")"
fi
# shown PATH: PATH as the user names it, for a message: on Windows in Windows'
# own form (C:\Users\me\...), which PowerShell and cmd take, where MSYS2's
# (/c/Users/me/...) is this bash's alone; elsewhere as it is.
shown() {
  if [[ $WINDOWS == 1 ]]; then cygpath -w "$1"; else printf '%s' "$1"; fi
}
# This script as the messages that send the user back to it name it: on Windows
# scripts\install.ps1, which runs it in MSYS2's CLANG64 shell (as reims-ctl's
# messages name it there).
SELF=$0
[[ $WINDOWS == 1 ]] && SELF='scripts\install.ps1'

# The XDG directory VAR names, else ~/FALLBACK: ignored unless absolute (as
# reims-ctl does).
xdg() { # VAR FALLBACK
  local v="${!1:-}"
  [[ $WINDOWS == 1 && $v == [A-Za-z]:* ]] && v="$(cygpath -u "$v")"
  if [[ $v == /* ]]; then printf '%s' "$v"; else printf '%s' "$USER_HOME/$2"; fi
}
DATA="$(xdg XDG_DATA_HOME .local/share)/reims-ctl"
CACHE="$(xdg XDG_CACHE_HOME .cache)/reims-ctl"
mkdir -p "$DATA" "$CACHE"

# Every VM runs on QEMU: --skip-qemu keeps the installed one, and needs one.
if [[ $SKIP_QEMU == 1 && ! -x "$DATA/qemu/current/bin/$QEMU_BINARY" ]]; then
  die "--skip-qemu keeps the installed QEMU, and none is installed ($(shown "$DATA/qemu/current/bin/$QEMU_BINARY") is missing): run this without --skip-qemu, which builds it"
fi

# ------------------------------------------------------------------ git

# On Windows the update and the line ends' rewrite below run git before the
# dependencies' install, which installs the rest: MSYS2's git, a package of its
# own, since Git for Windows, which cloned the checkout, is not on the CLANG64
# shell's PATH (MSYS2's login shell starts from a PATH of its own, with only
# Windows' system directories).
if [[ $WINDOWS == 1 ]] && ! command -v git >/dev/null; then
  say "Missing package: git (MSYS2's own, which this runs before it installs the other packages)"
  ask "Install it with pacman?" || die "install it (pacman -S --needed git), then run this again"
  pacman_tries -S --needed --noconfirm git
fi

# ------------------------------------------------------------------ update

# published BEFORE: whether HEAD is a commit the remote branch once held, as
# BEFORE (its remote-tracking ref before the fetch) or an earlier value of that
# ref contains it. The ref's reflog holds each value, an update's old one as
# well as its new: a clone logs none, so the first fetch's old one is its only
# record of what the clone took. A HEAD the new remote branch lacks was then
# taken away by a force push; local commits never were the remote's.
published() {
  local c log
  log=$(git -C "$ROOT" rev-parse --git-path "logs/$upref")
  [[ $log == /* ]] || log=$ROOT/$log
  while read -r c; do
    git -C "$ROOT" merge-base --is-ancestor HEAD "$c" 2>/dev/null && return 0
  done < <(echo "$1"; [[ -f $log ]] && awk '{ print $1; print $2 }' "$log")
  return 1
}

if [[ $UPDATE == 1 ]]; then
  say "Pulling $(shown "$ROOT")"
  if upref=$(git -C "$ROOT" rev-parse --symbolic-full-name '@{u}' 2>/dev/null); then
    # The build writes Cargo.lock again (cargo adds the git sources the
    # committed lock leaves out), and a changed lock stops a pull that changes
    # it too: the committed one goes back first.
    git -C "$ROOT" checkout -q HEAD -- Cargo.lock
    start=$(git -C "$ROOT" rev-parse HEAD)
    branch=$(git -C "$ROOT" symbolic-ref --short HEAD)
    remote=$(git -C "$ROOT" config "branch.$branch.remote")
    before=$(git -C "$ROOT" rev-parse "$upref")
    if [[ $remote != . ]]; then
      # Forced (+), so a remote branch that was force-pushed still moves its
      # remote-tracking ref, where a plain fetch refuses it.
      merge=$(git -C "$ROOT" config "branch.$branch.merge")
      git -C "$ROOT" fetch -q "$remote" "+$merge:$upref" || die "git fetch from $remote failed"
    fi
    if git -C "$ROOT" merge-base --is-ancestor HEAD "$upref"; then
      git -C "$ROOT" merge -q --ff-only "$upref" || die "the checkout's local changes stop the update: commit or set them aside, then run $SELF"
    elif published "$before"; then
      # The checkout's commit is kept on a branch of its own, made once the
      # move has worked; --keep refuses to move over a local change the move
      # would overwrite.
      old=$(git -C "$ROOT" rev-parse HEAD)
      git -C "$ROOT" reset -q --keep "$upref" || die "the checkout's local changes stop the update: commit or set them aside, then run $SELF"
      backup="$branch-before-update-$(date +%Y%m%d-%H%M%S)"
      git -C "$ROOT" branch "$backup" "$old"
      warn "${upref#refs/remotes/} was force-pushed: the checkout's earlier commit stays on the branch $backup"
    else
      die "the checkout has commits of its own that ${upref#refs/remotes/} lacks: update it yourself, then run $SELF"
    fi
    # bash reads on from the file it opened, which the move replaced: where the
    # move changed this script, the new one runs the update instead, its pull
    # then a no-op, so its dependencies and QEMU options reach this update.
    if ! git -C "$ROOT" diff --quiet "$start" HEAD -- scripts/install-ctl.sh; then
      say "The update changed scripts/install-ctl.sh: running the new one"
      exec bash "$0" "$@"
    fi
  else
    warn "the checkout's branch tracks no remote branch: building it as it is"
  fi
fi

# ------------------------------------------------------------------ line ends

# rewrite_crlf: writes each text file of the checkout whose working copy differs
# from its commit only in CRLF line ends out again from the commit. Git for
# Windows' installer sets core.autocrlf=true, and a checkout it made before the
# repository had .gitattributes holds every text file so, while the build reads
# some of them byte for byte (.gitattributes). git keeps such a file as it is:
# .gitattributes has it compare the file as LF, so it finds nothing to write,
# and a pull leaves each file the pull does not change as it was (measured: a
# clone at core.autocrlf=true moved to the commit that added .gitattributes
# kept all 1730 text files CRLF). A file with changes of its own is kept.
rewrite_crlf() {
  local crlf own redo
  crlf="$(git -C "$ROOT" -c core.quotePath=false ls-files --eol |
    awk -F '\t' '$1 ~ /^i\/lf +w\/(crlf|mixed) / { print $2 }')"
  [[ -n $crlf ]] || return 0
  own="$(git -C "$ROOT" -c core.quotePath=false diff --name-only)"
  redo="$(grep -vxF -f <(printf '%s\n' "$own") <<<"$crlf" || true)"
  [[ -n $redo ]] || return 0
  say "Writing $(wc -l <<<"$redo" | tr -d ' ') text files out again with the LF line ends they were committed with"
  (cd "$ROOT" && tr '\n' '\0' <<<"$redo" | xargs -0 rm -f && git checkout-index -u --stdin <<<"$redo")
}
if [[ $WINDOWS == 1 ]]; then
  rewrite_crlf || die "could not write the checkout's CRLF text files out again from its commit"
fi

# ------------------------------------------------------------------ paths

# QEMU's configure refuses a source or build directory whose path holds a space
# ("main directory cannot contain spaces nor colons"), and sdl3-sys, which
# builds SDL3 under cargo's target directory and then reads SDL3's pkg-config
# file, finds no library where a space splits that file's -L path ("could not
# find native static library SDL3"). A user's folder can hold a space (on
# Windows C:\Users\First Last): the checkout and the target directory must be
# outside one, and QEMU builds beside the library in the target directory where
# the cache directory is in one (QEMU_BUILDS below). Measured on Windows 11 with
# a profile named "Test User", 2026-11-16: QEMU's configure stopped on the
# cache, and SDL3 on a checkout in the profile.
#
# On Windows a user's folder can also have a letter that Windows' code page
# lacks (the Ł of C:\Users\José-Łukasz where the page is 1252), and some
# programs of the build read their arguments in that page: gdbus-codegen.exe
# looked for the file it writes in QEMU's build in "José-Lukasz" (measured on
# Windows 11, 2026-12-23). So everything builds outside such a folder too, in
# the target directory (BUILDS below), and only the install is in it.
# letters_fit PATH: whether Windows' code page has PATH's letters, which then
# come back from it as they were; off Windows it does. PowerShell answers, for
# MSYS2 has no iconv of its own.
letters_fit() {
  [[ $WINDOWS == 0 || $1 != *[![:ascii:]]* ]] || FOLDER="$1" powershell.exe -NoProfile -Command '
    $page = [Text.Encoding]::GetEncoding([int](Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Nls\CodePage").ACP)
    exit [int]($page.GetString($page.GetBytes($env:FOLDER)) -cne $env:FOLDER)' </dev/null
}
# checkout_refused: why nothing builds in the checkout's path; none where it can.
checkout_refused() {
  local without="a folder without spaces or colons"
  if ! letters_fit "$ROOT"; then
    echo "the checkout's path, $(shown "$ROOT"), has a letter that Windows' code page lacks, which QEMU's build cannot read: clone the repository into another folder (install.ps1 -Checkout C:\\reims-vgpu), and run it there"
    return 0
  fi
  [[ $ROOT == *[[:space:]:]* ]] || return 0
  [[ $WINDOWS == 0 ]] || without="a folder without spaces (install.ps1 -Checkout C:\\reims-vgpu)"
  echo "the checkout's path, $(shown "$ROOT"), has a space or a colon, which QEMU's build and SDL3's refuse: clone the repository into $without, and run it there"
}
# On Windows no Rust program links with an apostrophe in a path of its build, as
# all have for a user's folder such as C:\Users\O'Brien: rustc gives clang the
# linker's arguments in a file there and escapes no apostrophe in it, so clang
# reads two paths as one. Rust's own libraries, in RUSTUP_HOME, are among them.
# apostrophe_refused: why nothing builds, naming the first such folder; none
# where it can.
apostrophe_refused() {
  local dir
  [[ $WINDOWS == 1 ]] || return 0
  for dir in "${RUSTUP_HOME:-$USER_HOME/.rustup}" "${CARGO_HOME:-$USER_HOME/.cargo}" "$CACHE" \
    "${CARGO_TARGET_DIR:-}" "$ROOT"; do
    [[ $dir == *\'* ]] || continue
    echo "$(shown "$dir") has an apostrophe in its path, and Rust can't build there on Windows: use a prebuilt archive, which needs no build (https://github.com/steelbrain/reims-vgpu/releases), or run this as a Windows user whose folder has no apostrophe"
    return 0
  done
}
refused="$(apostrophe_refused)"
[[ -z $refused ]] || die "$refused"
if [[ $SKIP_QEMU == 0 ]]; then
  refused="$(checkout_refused)"
  [[ -z $refused ]] || die "$refused"
  [[ ${CARGO_TARGET_DIR:-} != *[[:space:]]* ]] ||
    die "CARGO_TARGET_DIR, $(shown "$CARGO_TARGET_DIR"), has a space, which SDL3's build refuses: give it a folder without spaces, or unset it"
  letters_fit "${CARGO_TARGET_DIR:-}" ||
    die "CARGO_TARGET_DIR, $(shown "$CARGO_TARGET_DIR"), has a letter that Windows' code page lacks, which the build cannot read: give it another folder, or unset it"
fi

# ------------------------------------------------------------------ dependencies

missing=()

# A Mac's C compiler and linker, which Rust's builds use, and Homebrew's
# packages: QEMU's build tools and the libraries it links, the Vulkan loader,
# and mesa, whose KosmicKrisp is the Vulkan driver the library runs on
# (mac_vulkan_links, below). Homebrew's mesa builds KosmicKrisp on macOS 26
# and later only (its formula's vulkan-drivers are "kosmickrisp,swrast" from
# Tahoe on, "swrast" before), so on an older macOS mesa is left out, and the install goes on
# saying that VMs there do not start: with no GPU device the library can use,
# QEMU's reims-graphics-pci refuses its realize (mac_gpu_note). Nothing of
# ours loads MoltenVK: rt's floor refuses it
# (crates/reims-vgpu-vulkan/src/os/macos/rt_driver.rs), so it is not listed;
# Homebrew's mesa depends on molten-vk itself, for its zink driver.
MAC_GPU=1
# mac_gpu_note: where this Mac's macOS is too old for KosmicKrisp, says so.
mac_gpu_note() {
  [[ $MAC_GPU == 1 ]] ||
    warn "VMs on this Mac will not start: reims-vgpu runs on Mesa's KosmicKrisp Vulkan driver, which needs macOS 26 or later, and this Mac runs macOS $(sw_vers -productVersion 2>/dev/null). reims-ctl and QEMU install anyway."
}
if [[ $OS == Darwin ]]; then
  xcode-select -p >/dev/null 2>&1 || die "Xcode's command line tools are missing: run xcode-select --install, then this again"
  command -v brew >/dev/null 2>&1 || die "Homebrew is missing (https://brew.sh): install it, then run this again"
  mac_major="$(sw_vers -productVersion 2>/dev/null || true)"
  mac_major="${mac_major%%.*}"
  brews=(ninja pkgconf glib pixman libslirp gnutls vulkan-loader)
  if [[ $mac_major =~ ^[0-9]+$ ]] && ((mac_major < 26)); then
    MAC_GPU=0
  else
    brews+=(mesa)
  fi
  mac_gpu_note
  for f in "${brews[@]}"; do
    brew list --formula "$f" >/dev/null 2>&1 || missing+=("$f")
  done
  if ((${#missing[@]})); then
    say "Missing Homebrew packages: ${missing[*]}"
    ask "Install them with brew?" || die "install them (brew install ${missing[*]}), then run this again"
    brew install "${missing[@]}"
  fi
fi

distro_id="" distro_like=""
if [[ $OS == Linux && -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  distro_id="$(. /etc/os-release && echo "${ID:-}")"
  # shellcheck disable=SC1091
  distro_like="$(. /etc/os-release && echo "${ID_LIKE:-}")"
fi
# The library (cargo xtask dist: binutils's ld, nm, objcopy and ar for the
# archive it installs; CMake and the X11, Wayland, xkbcommon and EGL headers
# for SDL3's video, which it builds from source), and QEMU (glib, pixman, libslirp; GTK 3 for
# its own window, which a VM on VMware SVGA shows its display in; pipewire,
# pulse and ALSA for its audio backends; libusb for USB passthrough; the
# SPICE server for -spice; gnutls for the arm64 VMs' AES; zstd for qcow2's
# zstd compression; bzip2 unpacks its firmware); clang, which builds
# reims-ctl's driver module for Ambrosia, the arm64 VMs' firmware; and
# vulkan-tools, whose vulkaninfo reims-ctl report runs for a bug report's zip
# (the same name on Debian and Ubuntu, Fedora and Arch).
# A new x86-64 VM's OVMF comes from reims-util, with its OpenCore image.
apt_pkgs=(build-essential git curl ca-certificates pkg-config python3 python3-venv ninja-build
  flex bison bzip2 cmake binutils clang libglib2.0-dev libpixman-1-dev libslirp-dev
  zlib1g-dev libfdt-dev libpipewire-0.3-dev libpulse-dev libasound2-dev libusb-1.0-0-dev
  libspice-server-dev libgnutls28-dev libzstd-dev libvulkan1 vulkan-tools
  libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxi-dev libxfixes-dev libxss-dev
  libxtst-dev libxkbcommon-dev libwayland-dev libwayland-bin libdecor-0-dev
  libegl-dev libgl-dev libdrm-dev libgbm-dev libdbus-1-dev libudev-dev libgtk-3-dev)
pacman_pkgs=(base-devel git curl python ninja pkgconf flex bison bzip2 cmake clang
  glib2 pixman libslirp zlib dtc pipewire libpulse alsa-lib libusb spice gnutls zstd vulkan-icd-loader vulkan-tools
  libx11 libxext libxrandr libxcursor libxi libxfixes libxss libxtst libxkbcommon
  wayland libdecor mesa libdrm dbus systemd-libs gtk3)
# Fedora's names for the same, each checked as rpm -q --whatprovides finds it.
dnf_pkgs=(gcc gcc-c++ make git curl ca-certificates pkgconf-pkg-config python3 ninja-build
  flex bison bzip2 cmake binutils clang glib2-devel pixman-devel libslirp-devel
  zlib-devel libfdt-devel pipewire-devel pulseaudio-libs-devel alsa-lib-devel libusb1-devel
  spice-server-devel gnutls-devel libzstd-devel vulkan-loader vulkan-tools
  libX11-devel libXext-devel libXrandr-devel libXcursor-devel libXi-devel libXfixes-devel
  libXScrnSaver-devel libXtst-devel libxkbcommon-devel wayland-devel libdecor-devel
  libglvnd-devel libdrm-devel mesa-libgbm-devel dbus-devel systemd-devel gtk3-devel)
# Windows: MSYS2's own git and curl, make (the cmake crate, building SDL3, looks
# for it to choose CMake's generator, and stops without it), and CLANG64's clang
# and lld, which build the library (x86_64-pc-windows-gnullvm) and QEMU, QEMU's
# build tools and the libraries it links (usbredir for its usb-redir device, which
# reims-ctl attaches nothing through yet; gnutls and dtc for the arm64 VMs'
# target; spice-protocol for the qemu-vdagent chardev, the guest's clipboard,
# and spice, the SPICE server, for -spice); and libva and Mesa, whose VA-API driver on Direct3D 12 (vaon12)
# decodes the reims-graphics device's video.
msys2_pkgs=(git curl diffutils make
  mingw-w64-clang-x86_64-{clang,lld,pkgconf,meson,ninja,cmake,python,glib2,pixman,libslirp,gtk3,libusb,usbredir,gnutls,dtc,spice-protocol,spice,zstd,libva,mesa})
# not_installed NAME...: those of the packages NAME that pacman finds installed neither by name nor
# as what an installed package provides, one a line. One pacman answers for all of them: on
# Windows each start of a program is slow, and one pacman a package took 68 s with nothing said.
# Where pacman fails and names none, they are all given.
not_installed() {
  local errors names
  errors="$(LC_ALL=C pacman -Qq "$@" 2>&1 >/dev/null)" && return 0
  names="$(sed -n "s/^error: package '\(.*\)' was not found\$/\1/p" <<<"$errors")"
  if [[ -n $names ]]; then printf '%s\n' "$names"; else printf '%s\n' "$@"; fi
}
# offer_missing MANAGER INSTALL COMMAND...: where `missing` names packages, asks to install them
# with MANAGER and runs COMMAND with them; INSTALL is what a refusal says to run.
offer_missing() {
  ((${#missing[@]})) || return 0
  say "Missing packages: ${missing[*]}"
  ask "Install them with $1?" || die "install them ($2 ${missing[*]}), then run this again"
  "${@:3}" "${missing[@]}"
}
case "$OS $distro_id $distro_like " in
  Darwin*) ;;
  MINGW* | MSYS*)
    while read -r p; do missing+=("$p"); done < <(not_installed "${msys2_pkgs[@]}")
    offer_missing pacman "pacman -S --needed" pacman_tries -S --needed --noconfirm
    ;;
  *" debian "* | *" ubuntu "*)
    for p in "${apt_pkgs[@]}"; do
      dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed' || missing+=("$p")
    done
    offer_missing "sudo apt-get" "sudo apt-get install" \
      sudo sh -c 'apt-get update && apt-get install -y "$@"' sh
    ;;
  *" fedora "*)
    # --whatprovides: some are another package's (zlib-devel is zlib-ng-compat-devel's).
    for p in "${dnf_pkgs[@]}"; do
      rpm -q --whatprovides "$p" >/dev/null 2>&1 || missing+=("$p")
    done
    offer_missing "sudo dnf" "sudo dnf install" sudo dnf install -y
    ;;
  *" arch "* | *" cachyos "*)
    # -Qqg: base-devel was a group of packages before it was a package.
    while read -r p; do
      pacman -Qqg "$p" >/dev/null 2>&1 || missing+=("$p")
    done < <(not_installed "${pacman_pkgs[@]}")
    offer_missing "sudo pacman" "sudo pacman -S --needed" sudo pacman -S --needed --noconfirm
    ;;
  *)
    warn "$distro_id is neither Debian/Ubuntu, Fedora nor Arch/CachyOS: install the equivalents of these Ubuntu packages yourself if the build stops: ${apt_pkgs[*]}"
    ;;
esac
# The rest of the host's checks are for the VMs it runs, on Windows and Linux,
# and REIMS_INSTALL_SKIP_HOST_CHECKS=1 skips them all (Environment, above).
if [[ $SKIP_HOST_CHECKS == 1 ]]; then
  if [[ $WINDOWS == 1 ]]; then
    say "REIMS_INSTALL_SKIP_HOST_CHECKS=1: skipping this host's check for VMs, of the Windows Hypervisor Platform; reims-ctl doctor checks the host"
  elif [[ $OS == Linux ]]; then
    say "REIMS_INSTALL_SKIP_HOST_CHECKS=1: skipping this host's checks for VMs (the kernel's version, KVM, /dev/udmabuf and its group, vm.max_map_count, MGLRU's min_ttl_ms, the USB udev rule and the kvm group); reims-ctl doctor checks the host"
  fi
fi
# On Windows, VMs run on the Windows Hypervisor Platform, an optional feature of
# Windows: Win32_OptionalFeature's InstallState is 1 where it is on.
if [[ $WINDOWS == 1 && $SKIP_HOST_CHECKS == 0 ]]; then
  whp="$(powershell -NoProfile -Command "(Get-CimInstance Win32_OptionalFeature -Filter \"Name='HypervisorPlatform'\").InstallState" 2>/dev/null | tr -d '\r')"
  [[ $whp == 1 ]] || warn "the Windows Hypervisor Platform is off, and VMs run on it: turn it on in Windows Features (run optionalfeatures, tick Windows Hypervisor Platform), then restart Windows"
fi
# old_kernel_note RELEASE: where the running kernel, RELEASE as uname -r names it, is older than
# the 7.2 a VM on reims-vgpu's GPU needs (reims-ctl's runtime::MIN_LINUX), what that means, before
# a build that takes many minutes.
old_kernel_note() {
  if [[ $1 =~ ^([0-9]+)\.([0-9]+) ]] &&
    ((BASH_REMATCH[1] < 7 || (BASH_REMATCH[1] == 7 && BASH_REMATCH[2] < 2))); then
    echo "VMs on this host will not start: it runs Linux ${BASH_REMATCH[1]}.${BASH_REMATCH[2]}, and VMs on reims-vgpu's GPU need Linux 7.2 or later. Install a newer kernel before you start one; reims-ctl and QEMU install anyway."
  fi
}
# newer_kernel FILE: how the distribution FILE names, an /etc/os-release, gives a kernel of 7.2 or
# later, for one whose release has none by an ordinary update (reims-ctl's runtime::newer_kernel).
newer_kernel() {
  local id version arch=amd64
  [[ -r $1 ]] || return 0
  id="$(sed -n 's/^ID=//p' "$1" | tr -d "\"'")"
  version="$(sed -n 's/^VERSION_ID=//p' "$1" | tr -d "\"'")"
  [[ $(uname -m) != aarch64 && $(uname -m) != arm64 ]] || arch=arm64
  case $id:$version in
    debian:13) echo "Debian 13 has one in its backports: add trixie-backports to apt's sources (https://backports.debian.org/Instructions/), then sudo apt install -t trixie-backports linux-image-$arch, and restart" ;;
    ubuntu:?*) echo "Ubuntu has one from 26.10 on: upgrade to that release (sudo do-release-upgrade; on an LTS, first set Prompt=normal in /etc/update-manager/release-upgrades)" ;;
  esac
}
# Linux's checks are for the VMs it runs: the kernel, KVM, the library's GPU access to the
# guest's memory, and USB passthrough. KVM runs x86-64 VMs on x86-64 and arm64
# VMs on arm64; arm64 VMs on x86-64 are emulated by TCG.
if [[ $OS == Linux && $SKIP_HOST_CHECKS == 0 ]]; then
  # Said again as the last line, below: the build's own lines push it off the screen.
  kernel_note="$(old_kernel_note "$(uname -r)")"
  if [[ -n $kernel_note ]]; then
    way="$(newer_kernel /etc/os-release)"
    kernel_note="$kernel_note${way:+ $way.}"
    warn "$kernel_note"
  fi
  if [[ ! -r /dev/kvm || ! -w /dev/kvm ]]; then
    vms="VMs will not start"
    [[ $ARCH == x86_64 ]] && vms="x86-64 VMs will not start (arm64 VMs, which TCG emulates here, start without it)"
    warn "/dev/kvm is not usable by you: enable virtualization in the firmware and add yourself to the kvm group (sudo usermod -aG kvm \$USER; log in again), or $vms"
  fi
  # The guest's memory reaches the GPU through /dev/udmabuf, on every GPU: without
  # it the library's views of that memory take a kernel mapping per 4 KiB page,
  # past vm.max_map_count at 4K even at the guest's desktop (reims-ctl's
  # runtime::udmabuf_problem, docs/qemu.md "Linux hosts: vm.max_map_count").
  why="the guest's memory reaches the GPU through it, and without it the guest can crash at higher resolutions, at 4K even at its desktop"
  udmabuf=0
  if [[ ! -e /dev/udmabuf ]]; then
    warn "there's no /dev/udmabuf: $why. Load it with sudo modprobe udmabuf, and put udmabuf in a file in /etc/modules-load.d to keep it"
  else
    group="$(stat -c %G /dev/udmabuf)"
    if [[ -r /dev/udmabuf && -w /dev/udmabuf ]]; then
      udmabuf=1
      if [[ $group != root ]] && ! id -nG | tr ' ' '\n' | grep -qx "$group"; then
        say "You can open /dev/udmabuf in this session, but you're not in its $group group: over ssh, where a desktop session's access doesn't apply, add yourself to it (sudo usermod -aG $group \$USER) to start VMs there"
      fi
    elif [[ $group == root ]]; then
      warn "only root can open /dev/udmabuf: $why. Give it to the kvm group with a udev rule, a file in /etc/udev/rules.d holding KERNEL==\"udmabuf\", GROUP=\"kvm\", MODE=\"0660\", add yourself to kvm (sudo usermod -aG kvm \$USER), and restart"
    else
      say "You can't open /dev/udmabuf: $why. You need its $group group"
      if ask "Add you to the $group group with sudo usermod?"; then
        sudo usermod -aG "$group" "$USER"
        say "Added you to $group: log in again for it to take effect"
      else
        warn "add yourself to the $group group (sudo usermod -aG $group \$USER) and log in again, or the guest can crash at higher resolutions"
      fi
    fi
  fi
  # With udmabuf, vm.max_map_count is only a speed-up, on NVIDIA: a view of an
  # x86-64 guest's memory takes a mapping per 4 KiB page there, and past the
  # library's budget (the limit less 16,384 and 8,192) its buffers are copied,
  # which works and is slower (reims-ctl's runtime::max_map_count). A new VM
  # gets half the host's memory, 4 to 16 GiB.
  maps="$(cat /proc/sys/vm/max_map_count 2>/dev/null || echo 0)"
  vm_mib=$(($(awk '/^MemTotal:/ { print $2 }' /proc/meminfo) / 2 / 1048576 * 1024))
  vm_mib=$((vm_mib < 4096 ? 4096 : vm_mib > 16384 ? 16384 : vm_mib))
  want=$((vm_mib * 256 + 24576))
  if ((udmabuf && maps < want)) && grep -qsx 0x10de /sys/class/drm/*/device/vendor; then
    raise=1048576
    while ((raise < want)); do raise=$((raise * 2)); done
    uncopied=$((maps > 24576 ? (maps - 24576) / 256 : 0))
    say "vm.max_map_count is $maps: on an NVIDIA GPU, past about $uncopied MiB of a new VM's $((vm_mib / 1024)) GiB the GPU gets copies of its memory, which is slower; sudo sysctl -w vm.max_map_count=$raise, and a file in /etc/sysctl.d to keep it, avoids them"
  fi
  # MGLRU's thrashing guard (reims-ctl's runtime::MIN_TTL_FILE): above 0, the
  # kernel kills a process where it can't keep the pages used in the last that
  # many ms, even with RAM free, and a VM's QEMU can be the one. Measured on
  # CachyOS hosts at 100, its kernel's default there. Offered off on a terminal
  # only, and never required; the tmpfiles.d line keeps it off.
  min_ttl_file=/sys/kernel/mm/lru_gen/min_ttl_ms
  min_ttl_line='w /sys/kernel/mm/lru_gen/min_ttl_ms - - - - 0'
  min_ttl="$(cat "$min_ttl_file" 2>/dev/null || echo 0)"
  if [[ $min_ttl =~ ^[0-9]+$ ]] && ((min_ttl > 0)); then
    warn "$min_ttl_file is $min_ttl: where the kernel can't keep the pages used in the last $min_ttl ms in memory, it kills a process, which can be a VM's QEMU, even while RAM is free (measured on hosts at 100, killing builds with most RAM free); 0 turns this off"
    if [[ -t 0 ]] && ask "Write 0 to $min_ttl_file now with sudo?"; then
      echo 0 | sudo tee "$min_ttl_file" >/dev/null || warn "sudo didn't write it"
    fi
    keep="the line $min_ttl_line in a file in /etc/tmpfiles.d, such as /etc/tmpfiles.d/reims-ctl-min-ttl.conf"
    if [[ "$(cat "$min_ttl_file" 2>/dev/null)" == 0 ]]; then
      say "It's 0 now; $keep, keeps it at 0 after a restart"
    else
      say "echo 0 | sudo tee $min_ttl_file turns it off now, and $keep, keeps it at 0 after a restart"
    fi
  fi
  # USB passthrough (reims-ctl usb), which a Linux host's VMs take, x86-64 and arm64 alike: QEMU
  # opens a USB device's file in /dev/bus/usb, which only root may write unless a udev rule says
  # otherwise.
  # This one gives USB devices other than hubs to the kvm group, over SSH too,
  # and to the user at the host's screen (uaccess, which a file sorting before
  # systemd's 73-seat-late.rules sets), and its second keeps usbmuxd off an
  # iPhone or iPad while a VM given it runs (usb_rule_file, above). A file an
  # older install wrote, with the first line alone, is written again; one with
  # lines an install did not write is left as it is.
  if [[ -e $usb_rule_file && -n "$(usb_rule_foreign "$usb_rule_file")" ]]; then
    for line in "$usb_rule" "$usb_hold_rule"; do
      grep -qsxF "$line" "$usb_rule_file" ||
        warn "$usb_rule_file holds lines an install did not write, so it stays as it is: add this line to it yourself (reims-ctl usb --help says what it does): $line"
    done
  elif ! grep -qsxF "$usb_rule" "$usb_rule_file" || ! grep -qsxF "$usb_hold_rule" "$usb_rule_file"; then
    if grep -qsxF "$usb_rule" "$usb_rule_file"; then
      say "The udev rule $usb_rule_file is an older install's: its new line keeps usbmuxd off an iPhone or iPad while a VM given it runs, so the guest can use it"
      question="Write the udev rule $usb_rule_file again, with that line, with sudo?"
      without="without the rule's new line, usbmuxd takes an iPhone or iPad a VM is given, and the guest can't use it; reims-ctl usb --help shows it"
    else
      say "A VM can be given this host's USB devices once QEMU, running as you, may open them"
      question="Add the udev rule $usb_rule_file, giving USB devices other than hubs to the kvm group and to you at this host's screen, and keeping usbmuxd off an iPhone or iPad while a VM given it runs, with sudo?"
      without="without the rule, a VM can be given only the USB devices you may open; reims-ctl usb --help shows it"
    fi
    if ask "$question"; then
      printf '%s\n%s\n%s\n' "$usb_rule_header" "$usb_rule" "$usb_hold_rule" |
        sudo tee "$usb_rule_file" >/dev/null
      # Applied to the devices plugged in now, as to those plugged in later.
      sudo udevadm control --reload && sudo udevadm trigger --subsystem-match=usb ||
        warn "udev did not reload its rules: unplug a USB device and plug it in again, or restart, before giving it to a VM"
    else
      warn "$without"
    fi
  fi
  # Unless /dev/udmabuf's group, kvm, was the one named above.
  if [[ ${group:-} != kvm ]] && getent group kvm >/dev/null && ! id -nG | tr ' ' '\n' | grep -qx kvm; then
    say "You're not in the kvm group: over SSH, where a desktop session's access doesn't apply, add yourself to it (sudo usermod -aG kvm \$USER) to give VMs USB devices there"
  fi
fi

# The build runs the toolchain rust-toolchain.toml pins, through rustup's proxies in Cargo's
# home, so they come first on PATH here: a shell that sourced no Cargo env has none on it, and
# another cargo found first, a distribution's (Arch's rust, which its cargo-nextest pulls in),
# builds with its own release.
CARGO_BIN="${CARGO_HOME:-$USER_HOME/.cargo}/bin"
[[ $WINDOWS == 1 ]] && CARGO_BIN="$(cygpath -u "$CARGO_BIN")"
# On Windows, rustup's host is x86_64-pc-windows-gnullvm, whose builds link with
# CLANG64's clang, so the build needs no Visual Studio.
RUSTUP_ARGS=()
[[ $WINDOWS == 1 ]] && RUSTUP_ARGS=(--default-host x86_64-pc-windows-gnullvm)
if [[ -x "$CARGO_BIN/rustup" ]]; then
  export PATH="$CARGO_BIN:$PATH"
fi
if ! command -v rustup >/dev/null 2>&1; then
  if command -v cargo >/dev/null 2>&1; then
    say "$(shown "$(command -v cargo)") is a cargo without rustup: the build needs the toolchain rust-toolchain.toml pins, which rustup installs beside it"
  else
    say "Rust is not installed"
  fi
  ask "Install rustup from https://rustup.rs?" || die "install rustup (https://rustup.rs), then run this again"
  if [[ $YES == 1 ]]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y ${RUSTUP_ARGS[@]+"${RUSTUP_ARGS[@]}"}
  else
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- ${RUSTUP_ARGS[@]+"${RUSTUP_ARGS[@]}"}
  fi
  export PATH="$CARGO_BIN:$PATH"
fi
# On Windows the build runs rust-toolchain.toml's channel for the x86_64-pc-windows-gnullvm host
# whatever rustup's default host is, as a rustup this script installs has it: its builds link
# with CLANG64's clang and lld. One whose default host is x86_64-pc-windows-msvc would build
# xtask, the build scripts, reims-ctl and reims-util for it, which link only with Visual Studio's
# link.exe. RUSTUP_TOOLCHAIN reaches every cargo run below, reims-util's install among them.
if [[ $WINDOWS == 1 ]]; then
  CHANNEL="$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")"
  [[ -n $CHANNEL ]] || die "$(shown "$ROOT/rust-toolchain.toml") names no channel"
  export RUSTUP_TOOLCHAIN="$CHANNEL-x86_64-pc-windows-gnullvm"
  rustup toolchain install --profile minimal "$RUSTUP_TOOLCHAIN" ||
    die "rustup could not install $RUSTUP_TOOLCHAIN, the toolchain the build runs on Windows"
  # Every C and C++ build below runs CLANG64's clang and llvm-ar, whatever
  # compiler the environment names. A user's CC named Visual Studio's cl.exe:
  # cc-rs gave SDL3's CMake build (sdl3-sys, through the cmake crate) MSVC's C
  # flags, and CMake, which reads CC itself, took cl.exe, whose test compile
  # failed. cc-rs takes CC_<target> before HOST_CC and CC; CMake, QEMU's
  # configure and meson read CC, CXX and AR; the cmake crate takes
  # CMAKE_GENERATOR_<target> before CMAKE_GENERATOR, and chooses MSYS Makefiles
  # itself where neither is set. CLANG64's ar is llvm-ar.
  export CC=clang CXX=clang++ AR=llvm-ar CMAKE_GENERATOR="MSYS Makefiles"
  export CC_x86_64_pc_windows_gnullvm=clang CXX_x86_64_pc_windows_gnullvm=clang++ \
    AR_x86_64_pc_windows_gnullvm=llvm-ar CMAKE_GENERATOR_x86_64_pc_windows_gnullvm="MSYS Makefiles"
  # Python, which QEMU's configure, meson and QEMU's own build scripts run in,
  # writes to a pipe in Windows' code page, which the MSYS2 shell reads as
  # UTF-8, and the environment's paths can have a letter that page lacks:
  # configure stopped at one in the path of its venv ("'charmap' codec can't
  # encode character '\u0141'"; measured on Windows 11, 2026-12-23). In UTF-8
  # mode it writes, and reads, UTF-8.
  export PYTHONUTF8=1
fi

# ------------------------------------------------------------------ sources

# qemu_half_fetched: whether git was stopped, as by Ctrl-C, while it wrote
# vendor/qemu's files: it writes their index last, so there is none yet.
qemu_half_fetched() {
  local qemu="$ROOT/vendor/qemu"
  [[ -e "$qemu/.git" && ! -f "$(git -C "$qemu" rev-parse --absolute-git-dir)/index" ]]
}

# vendor/qemu at the commit this checkout names: shallow, else whole (a server
# that refuses a shallow fetch of a commit by its hash). Half fetched, git
# writes over the files that are there, which it refuses without --force.
fetch_qemu() {
  local force=""
  if qemu_half_fetched; then force=--force; fi
  git -C "$ROOT" submodule update --init $force --depth 1 vendor/qemu ||
    git -C "$ROOT" submodule update --init $force vendor/qemu ||
    die "could not fetch vendor/qemu's commit $(git -C "$ROOT" ls-tree HEAD vendor/qemu | awk '{print $3}') from $(git -C "$ROOT" config -f .gitmodules --get submodule.vendor/qemu.url): check that you can read that repository; a commit it does not have was not pushed to it"
}

# qemu_moved: a line saying that vendor/qemu has a commit checked out other
# than the one this checkout's commit names, which QEMU then builds from; none
# where they are one. A git pull or switch by hand moves the checkout and leaves
# vendor/qemu as it was, and only an empty vendor/qemu or --update fetches it.
qemu_moved() {
  local have want
  have="$(git -C "$ROOT/vendor/qemu" rev-parse HEAD 2>/dev/null)" || return 0
  want="$(git -C "$ROOT" rev-parse HEAD:vendor/qemu 2>/dev/null)" || return 0
  [[ $have == "$want" ]] ||
    echo "vendor/qemu has ${have:0:10} checked out, and this checkout names ${want:0:10}: QEMU builds from ${have:0:10} (git submodule update vendor/qemu checks out ${want:0:10})"
}

if [[ $SKIP_QEMU == 0 ]]; then
  # A linked worktree shares the main checkout's module repository: initialising
  # vendor/qemu here would rewrite that repository's core.worktree for every
  # worktree (docs/lessons.md).
  gitdir="$(git -C "$ROOT" rev-parse --absolute-git-dir)"
  commondir="$(cd "$ROOT" && cd "$(git rev-parse --git-common-dir)" && pwd)"
  if [[ ! -f "$ROOT/vendor/qemu/configure" ]] || qemu_half_fetched; then
    if [[ "$gitdir" != "$commondir" ]]; then
      die "this is a git worktree, and vendor/qemu is empty or half fetched: run $SELF in the main checkout, or clone vendor/qemu into this worktree yourself"
    fi
    say "Fetching QEMU's source (vendor/qemu, without its own submodules)"
    fetch_qemu
  elif [[ $UPDATE == 1 && "$gitdir" == "$commondir" ]]; then
    fetch_qemu
  fi
  moved="$(qemu_moved)"
  [[ -z $moved ]] || warn "$moved"
fi

# ------------------------------------------------------------------ the library and QEMU

# The files running processes execute, their links resolved, a line each:
# every process's /proc/PID/exe; on a Mac the txt files lsof lists of the
# processes whose name starts with qemu (QEMU, qemu-img). A QEMU's executable
# names the build it started from, where its command line, and ps, show only
# qemu/current, through which reims-ctl runs QEMU, and which a new build moves.
qemu_executables() {
  if [[ ${WINDOWS:-0} == 1 ]]; then
    # Windows' own list, as MSYS2 paths: there is no /proc/PID/exe for a Windows program. In
    # UTF-8, as cygpath reads it: PowerShell writes the console's code page, which makes other
    # letters of any outside ASCII in a user's folder.
    powershell -NoProfile -Command '[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false; (Get-CimInstance Win32_Process).ExecutablePath' 2>/dev/null |
      tr -d '\r' | grep . | cygpath -u -f - 2>/dev/null || true
    return 0
  fi
  if [[ ! -d /proc/self ]]; then
    lsof -nP -a -c qemu -d txt -Fn 2>/dev/null | sed -n 's/^n//p' || true
    return 0
  fi
  # One readlink a process: uutils' readlink, Ubuntu 26.04's, stops at the
  # first operand it cannot read, /proc/1/exe for a user, and so named no
  # running QEMU (the prune test on GitHub's ubuntu-26.04 runner, 2026-12-03);
  # GNU's goes on to the next.
  local exe
  for exe in /proc/[0-9]*/exe; do
    readlink "$exe" 2>/dev/null || true
  done
}

# prune_qemu DIR: removes the QEMU builds in DIR but the three newest and those
# a running process executes a file of.
prune_qemu() {
  local real in_use old
  real="$(cd "$1" && pwd -P)"
  in_use="$(qemu_executables)"
  # Windows names a running QEMU's executable by the path it started from,
  # qemu/current's, not the build behind it: while one runs from DIR, none goes.
  if [[ ${WINDOWS:-0} == 1 ]] && grep -qiF "$real/" <<<"$in_use"; then
    return 0
  fi
  ls -1d "$1/"[0-9]*/ 2>/dev/null | sort -r | tail -n +4 | while read -r old; do
    old="${old%/}"
    grep -qF "$real/${old##*/}/" <<<"$in_use" || rm -rf "$old"
  done
}

# link_qemu DIR ID: makes DIR/current, through which reims-ctl runs QEMU, DIR's build ID.
link_qemu() {
  if [[ $WINDOWS == 1 ]]; then
    # A junction, which needs no administrator, where MSYS2's ln -s copies.
    local current
    current="$(cygpath -w "$1/current")"
    [[ -e "$1/current" || -L "$1/current" ]] && cmd //c rmdir "$current"
    cmd //c mklink //J "$current" "$(cygpath -w "$1/$2")" >/dev/null
  else
    ln -sfn "$2" "$1/current"
  fi
}

# kept_qemu DIR: why the QEMU build DIR, which --skip-qemu keeps, is not the
# one this checkout builds, a line each. DIR's name ends in the commit it was
# built at. The build is QEMU's source and the library and option ROM it links
# (cargo xtask dist): all of the tree's crates but reims-ctl, which is its own
# workspace.
kept_qemu() {
  local built="${1##*/}"
  built="${built#*-*-}"
  if ! git -C "$ROOT" cat-file -e "$built^{commit}" 2>/dev/null; then
    echo "the installed QEMU was built at $built, which this checkout does not have: run this without --skip-qemu to build this checkout's"
  elif ! git -C "$ROOT" diff --quiet "$built" HEAD -- vendor/qemu crates firmware xtask \
    Cargo.toml Cargo.lock rust-toolchain.toml .cargo ':!crates/reims-ctl'; then
    echo "the installed QEMU was built at $built, and QEMU or the library it links changed since: run this without --skip-qemu to build this checkout's"
  fi
}

# mac_vulkan_links DIR: on a Mac, links in DIR, the lib directory beside QEMU's
# bin, to the Vulkan loader and to Mesa's KosmicKrisp driver, which the
# library's rt platform loads only from beside QEMU's binary or from ../lib
# (crates/reims-vgpu-vulkan/src/os/macos/rt_driver.rs). Each links to the file
# in its Homebrew formula's opt directory, which brew upgrade moves to the new
# version: the loader to vulkan-loader's, and KosmicKrisp to mesa's, which the
# dependencies above install on macOS 26 and later. Without KosmicKrisp the rt
# platform makes its own instance, over the system loader's drivers, which give
# it no device (rt's floor refuses MoltenVK), and a VM does not start: a mesa
# without it, as one poured for an older macOS, is said to stop VMs.
mac_vulkan_links() {
  local brew_prefix loader driver
  brew_prefix="$(brew --prefix)"
  loader="$brew_prefix/opt/vulkan-loader/lib/libvulkan.1.dylib"
  driver="$brew_prefix/opt/mesa/lib/libvulkan_kosmickrisp.dylib"
  [[ -f $loader ]] || die "Homebrew's vulkan-loader has no $loader"
  mkdir -p "$1"
  ln -sfn "$loader" "$1/libvulkan.1.dylib"
  if [[ -f $driver ]]; then
    ln -sfn "$driver" "$1/libvulkan_kosmickrisp.dylib"
  elif [[ $MAC_GPU == 1 ]]; then
    warn "Homebrew's mesa has no KosmicKrisp Vulkan driver ($driver), so VMs will not start: run brew reinstall mesa, then this again"
  fi
}

# drop_dead_build DIR: removes DIR, where QEMU builds, if a QEMU built in it no longer runs: a
# system update took a library it loads. ninja would keep that QEMU, where the package's new
# library is older than the build.
drop_dead_build() {
  local bin
  for bin in "$1"/qemu-system-*; do
    [[ ! -f $bin || ! -x $bin ]] || "$bin" --version >/dev/null 2>&1 || rm -rf "$1"
  done
}

COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)"
TARGET="${CARGO_TARGET_DIR:-$ROOT/target}"
DIST="$TARGET/dist-vulkan"
# The library's stage helper, which compiles a kernel past rt's stage bound in
# a process of its own: the library starts it from beside QEMU's binary
# (crates/reims-vgpu-vulkan/src/rt_platform/stage.rs), and the dist tree has it
# in its bin.
HELPER=reims-vgpu-compile
[[ $WINDOWS == 1 ]] && HELPER+=.exe
# Where reims-ctl and QEMU build: the cache directory, else, where its path has
# a letter the build cannot read (a user's folder: "paths" above), the target
# directory. QEMU builds and is staged there too where the cache's path holds a
# space. The build's temporary files are in MSYS2's own /tmp, as its login shell,
# which this runs in, has it.
BUILDS="$CACHE"
letters_fit "$CACHE" || BUILDS="$TARGET"
QEMU_BUILDS="$BUILDS"
[[ $CACHE == *[[:space:]:]* ]] && QEMU_BUILDS="$TARGET"

if [[ $SKIP_QEMU == 0 ]]; then
  say "Building the library (cargo xtask dist)"
  (cd "$ROOT" && CARGO_TARGET_DIR="$TARGET" cargo xtask dist)
  [[ -f "$DIST/lib/pkgconfig/reims-vgpu.pc" ]] || die "cargo xtask dist wrote no $(shown "$DIST/lib/pkgconfig/reims-vgpu.pc")"
  [[ -x "$DIST/bin/$HELPER" ]] || die "cargo xtask dist wrote no $(shown "$DIST/bin/$HELPER")"

  BUILD="$QEMU_BUILDS/qemu-build-$PLATFORM"
  PC="$DIST/lib/pkgconfig"
  # QEMU's install prefix: never used where it is, since QEMU finds its files
  # relative to its binary; the build is staged with DESTDIR and moved.
  PREFIX=/reims-ctl-qemu
  # QEMU of another commit builds in an empty directory. meson, configuring
  # or regenerating in place, deletes each file the directory's last build made
  # that the new build.ninja does not name (ninja -t cleandead), even one it
  # has just written at configure: QEMU of 2026-11-13 writes qemu-version.h
  # there where its source has no version tag, as this shallow fetch's has
  # none, where the QEMU before made it in the build, and the build then
  # stopped on the missing header (docs/lessons.md).
  QEMU_SOURCE=$(git -C "$ROOT/vendor/qemu" rev-parse HEAD) || die "could not read vendor/qemu's commit"
  [[ "$(cat "$BUILD/qemu-source" 2>/dev/null)" == "$QEMU_SOURCE" ]] || rm -rf "$BUILD"
  drop_dead_build "$BUILD"
  mkdir -p "$BUILD"
  # No docs and no test suite: users run QEMU, not its tests. No containers
  # either, which QEMU uses only to cross-build its TCG tests and, through
  # make, its firmware, and no probe for them: configure asks
  # tests/docker/docker.py for a container engine unless it is given one, and
  # the probe's last try is `sudo -n docker info`, a sudo on the user's host.
  # "no" is the answer the probe gives where it finds no engine.
  CONFIGURE=("$ROOT/vendor/qemu/configure" --prefix="$PREFIX" "${QEMU_CONFIGURE[@]}"
    --enable-reims-vgpu --disable-docs --disable-tests --disable-werror
    --disable-containers --container-command=no)
  CONFIGURED="PKG_CONFIG_PATH=$PC ${CONFIGURE[*]}"
  # Configure again when the source, the options, the package's directory, or
  # the package itself changed: meson keeps the package's flags from configure
  # (docs/lessons.md); and when ninja's dry run fails, as it does once a system
  # update removed a library file build.ninja names (/usr/lib/libfdt.so.1.8.1).
  if [[ ! -f "$BUILD/build.ninja" ]] ||
    [[ "$(cat "$BUILD/configured-with" 2>/dev/null)" != "$CONFIGURED" ]] ||
    ! cmp -s "$PC/reims-vgpu.pc" "$BUILD/reims-vgpu.pc.configured" ||
    ! ninja -C "$BUILD" -n >/dev/null 2>&1; then
    say "Configuring QEMU"
    (cd "$BUILD" && PKG_CONFIG_PATH="$PC${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" "${CONFIGURE[@]}")
    cp "$PC/reims-vgpu.pc" "$BUILD/reims-vgpu.pc.configured"
    printf '%s\n' "$CONFIGURED" >"$BUILD/configured-with"
    printf '%s\n' "$QEMU_SOURCE" >"$BUILD/qemu-source"
  fi
  say "Building QEMU"
  # A build that stops configures again on the next run: when ninja has meson
  # regenerate build.ninja, meson reuses the dependencies it found before, a
  # removed one too, which the dry run above does not catch.
  ninja -C "$BUILD" || { rm -f "$BUILD/configured-with"; die "QEMU's build stopped; the next run configures it again"; }
  STAGE="$QEMU_BUILDS/qemu-stage"
  rm -rf "$STAGE"
  if [[ $WINDOWS == 1 ]]; then
    # QEMU's meson, a Windows program, gets the prefix as MSYS2 hands it a path,
    # under MSYS2's own folder (C:/msys64/reims-ctl-qemu), which the stage holds
    # without its drive.
    DESTDIR="$(cygpath -w "$STAGE")" ninja -C "$BUILD" install >/dev/null
    staged="$(find "$STAGE" -path "*/bin/$QEMU_BINARY" -print -quit)"
    [[ -n $staged ]] || die "QEMU's install has no bin/$QEMU_BINARY"
    PREFIX="${staged%/bin/*}" PREFIX="${PREFIX#"$STAGE"}"
    cp "$DIST/bin/$HELPER" "$STAGE$PREFIX/bin/"
    # The CLANG64 DLLs QEMU, qemu-img and the stage helper load, copied beside
    # them: reims-ctl starts QEMU outside MSYS2, and an update of MSYS2's
    # packages then changes no build a VM runs. libva's and its vaon12 driver
    # too, with what they load, which the library opens by name when the
    # device's video starts (so ldd lists none of them): libva looks for the
    # driver beside itself.
    {
      for exe in "${QEMU_BINARIES[@]}" qemu-img.exe "$HELPER"; do
        ldd "$STAGE$PREFIX/bin/$exe" | awk '$3 ~ "^/clang64/" { print $3 }'
      done
      for dll in libva libva_win32 vaon12_drv_video; do
        echo "/clang64/bin/$dll.dll"
        ldd "/clang64/bin/$dll.dll" | awk '$3 ~ "^/clang64/" { print $3 }'
      done
    } | sort -u | while read -r dll; do cp "$dll" "$STAGE$PREFIX/bin/"; done
    # Run with the DLLs in the staged install, as QEMU starts outside MSYS2.
    if ! PATH= "$STAGE$PREFIX/bin/$QEMU_BINARY" -device help | grep -F '"usb-redir"' >/dev/null; then
      die "the staged Windows QEMU cannot load its usb-redir device"
    fi
  else
    DESTDIR="$STAGE" ninja -C "$BUILD" install >/dev/null
    cp "$DIST/bin/$HELPER" "$STAGE$PREFIX/bin/"
    # The Bluetooth sharing service's program, which nothing runs from there:
    # reims-ctl bluetooth-sharing install installs the service from it.
    [[ $OS != Linux ]] || cp "$DIST/bin/reims-vgpu-bt-arbiter" "$STAGE$PREFIX/bin/"
  fi
  if [[ $OS == Darwin ]]; then
    mac_vulkan_links "$STAGE$PREFIX/lib"
  fi
  for bin in "${QEMU_BINARIES[@]}"; do
    [[ -x "$STAGE$PREFIX/bin/$bin" ]] || die "QEMU's install has no bin/$bin"
    # A Mac's QEMU runs on HVF with the hypervisor entitlement, which QEMU's build signs it with.
    if [[ $OS == Darwin ]] && ! codesign -d --entitlements - "$STAGE$PREFIX/bin/$bin" 2>/dev/null | grep -q com.apple.security.hypervisor; then
      codesign -s - -f --entitlements "$ROOT/vendor/qemu/accel/hvf/entitlements.plist" "$STAGE$PREFIX/bin/$bin"
    fi
    "$STAGE$PREFIX/bin/$bin" -device help 2>/dev/null | grep -q '"reims-graphics-pci"' || die "QEMU's $bin has no reims-graphics-pci: was it configured with reims-vgpu?"
  done
  ID="$(date +%Y%m%d-%H%M%S)-$COMMIT"
  mkdir -p "$DATA/qemu"
  if [[ $WINDOWS == 1 ]]; then
    # Windows refuses to move a folder while a file in it is open, and just
    # after the stage was written something held one: the move failed with
    # "Permission denied", and the same move succeeded minutes later (measured
    # on Windows 11, jobs 36159 and 36188). Tried for a minute.
    for _ in $(seq 60); do mv "$STAGE$PREFIX" "$DATA/qemu/$ID" 2>/dev/null && break; sleep 1; done
    [[ -d $DATA/qemu/$ID ]] || mv "$STAGE$PREFIX" "$DATA/qemu/$ID"
  else
    mv "$STAGE$PREFIX" "$DATA/qemu/$ID"
  fi
  rm -rf "$STAGE"
  QEMU_DIR="$DATA/qemu/$ID"
else
  QEMU_DIR="$(cd "$DATA/qemu/current" && pwd -P)"
  kept_qemu "$QEMU_DIR" | while read -r why; do warn "$why"; done
fi

# ------------------------------------------------------------------ reims-ctl

# set_aside FILE: FILE renamed beside itself to FILE.old-N, the first N free, and copied back to
# FILE; prints FILE.old-N, and nothing where there is no FILE. For Windows, which on NTFS refuses
# to replace or delete a program's file while the program runs ("Access is denied", os error 5),
# and lets it be renamed: the processes running FILE keep running FILE.old-N, and FILE is a copy
# none of them runs, which cargo install can replace. reims-ctl update runs this script from the
# reims-ctl it replaces, and another reims-ctl or a reims-util may be running. FILE is never
# missing, so an install stopped part way leaves the program in its place. The name keeps FILE's
# .exe explicit, so MSYS2's mv adds none.
set_aside() {
  [[ -f $1 ]] || return 0
  local n=0
  while [[ -e $1.old-$n ]]; do n=$((n + 1)); done
  mv "$1" "$1.old-$n" || return 1
  if ! cp -p "$1.old-$n" "$1"; then
    rm -f "$1"
    mv "$1.old-$n" "$1"
    return 1
  fi
  printf '%s' "$1.old-$n"
}

# put_back FILE OLD: after FILE's install, OLD, the original set_aside kept, renamed back over FILE
# where the install left FILE as set_aside copied it (it failed, or kept the program). Where the
# install wrote a new FILE, OLD stays: reims-ctl removes it as it starts, once nothing runs it
# (crates/reims-ctl/src/update.rs, remove_set_aside).
put_back() {
  if [[ ! -e $1 ]] || cmp -s "$1" "$2"; then
    mv -f "$2" "$1" || true
  fi
}

# replacing FILE COMMAND...: runs COMMAND, which installs a new FILE, on Windows with FILE set aside;
# its status.
replacing() {
  local file=$1 old="" s=0
  shift
  if [[ $WINDOWS == 1 ]]; then
    old=$(set_aside "$file") || die "could not rename $(shown "$file") aside for the install, as Windows needs for a program that may be running"
  fi
  "$@" || s=$?
  [[ -z $old ]] || put_back "$file" "$old"
  return "$s"
}

say "Installing reims-ctl (cargo install)"
BIN="${CARGO_INSTALL_ROOT:-${CARGO_HOME:-$HOME/.cargo}}/bin/reims-ctl"
[[ $WINDOWS == 0 ]] || BIN="$(cygpath -u "${CARGO_INSTALL_ROOT:-${CARGO_HOME:-$USER_HOME/.cargo}}")/bin/reims-ctl.exe"
install_ctl() {
  (cd "$ROOT" && CARGO_TARGET_DIR="$BUILDS/ctl-target" cargo install --locked --force --quiet --path crates/reims-ctl)
}
replacing "$BIN" install_ctl
[[ -x "$BIN" ]] || die "cargo install left no $(shown "$BIN")"
# The QEMU built above is linked only now, a moment after the reims-ctl whose macOS drivers and
# option ROM match it: a VM started while that one compiled, for minutes, or after its build
# failed, runs the QEMU of the reims-ctl that starts it.
if [[ $SKIP_QEMU != 1 ]]; then
  link_qemu "$DATA/qemu" "$ID"
  prune_qemu "$DATA/qemu"
fi
# reims-ctl, on Windows a Windows program, takes Windows paths there; its update runs this script
# in this bash. It installs reims-util beside itself where its commit is not the one reims-ctl
# names, while another reims-ctl may be running one (making an OpenCore image, downloading an
# installer).
record=(--repo "$ROOT" --qemu "$QEMU_DIR")
[[ $WINDOWS == 0 ]] || record=(--repo "$(cygpath -w "$ROOT")" --qemu "$(cygpath -w "$QEMU_DIR")" --shell "$(cygpath -w "$BASH")")
# On Windows reims-ctl builds reims-util there, not in its cache.
[[ $WINDOWS == 0 ]] || letters_fit "$CACHE" || export CARGO_TARGET_DIR="$(cygpath -w "$BUILDS")"
replacing "$(dirname "$BIN")/reims-util$EXE" "$BIN" __record-install "${record[@]}" --commit "$COMMIT"

# ------------------------------------------------------------------ the windows' app entry

# desktop_exec PATH: PATH as a desktop entry's Exec runs it: as it is where it holds none of the
# characters the specification reserves, else in double quotes, a quote, backquote, dollar sign
# or backslash escaped with a backslash and that backslash doubled for the file's own string
# escapes, and a percent sign doubled, which would be a field code.
desktop_exec() {
  local p=$1
  if [[ $p =~ ^[A-Za-z0-9/._+-]+$ ]]; then
    printf '%s' "$p"
    return
  fi
  p=${p//\\/\\\\\\\\}
  p=${p//\"/\\\\\"}
  p=${p//\`/\\\\\`}
  p=${p//\$/\\\\\$}
  p=${p//%/%%}
  printf '"%s"' "$p"
}

# write_app_entry FILE BIN: FILE, the app entry GNOME finds reims-vgpu's windows by (their app ID,
# reims-vgpu: SDL_APP_ID, crates/reims-vgpu-window's sdl_thread/ui.rs), written over one an
# earlier install wrote, which its marker line tells apart; one without the line is someone
# else's and is left. Hidden from the menus (NoDisplay), it runs BIN, reims-ctl, in a terminal.
# GNOME keeps the person's answer to "Allow inhibiting shortcuts" for the app it names, where a
# window that maps to no app is asked at every focus.
APP_ENTRY_MARK="# Written by reims-ctl's install (scripts/install-ctl.sh), which rewrites it at each install and update."
write_app_entry() {
  local file=$1 bin=$2 tmp
  if [[ -e $file ]] && ! grep -qxF "$APP_ENTRY_MARK" "$file" 2>/dev/null; then
    warn "$file is not one reims-ctl's install wrote, so it is left as it is: GNOME takes it as the app of reims-vgpu's windows"
    return 0
  fi
  # Not the install's end: reims-ctl is installed by now, and works without the entry.
  if ! mkdir -p "$(dirname "$file")" || ! tmp="$(mktemp "$file.XXXXXX")"; then
    warn "could not write $file, so GNOME asks at each focus of a VM's window whether it may take the shell's shortcuts"
    return 0
  fi
  if ! cat > "$tmp" <<ENTRY || ! chmod 644 "$tmp" || ! mv -f "$tmp" "$file"; then
$APP_ENTRY_MARK
[Desktop Entry]
Type=Application
Name=reims-vgpu
Comment=The windows of reims-ctl's VMs
Exec=$(desktop_exec "$bin")
Terminal=true
NoDisplay=true
StartupWMClass=reims-vgpu
ENTRY
    rm -f "$tmp"
    warn "could not write $file, so GNOME asks at each focus of a VM's window whether it may take the shell's shortcuts"
    return 0
  fi
  APP_ENTRY=$file
}

APP_ENTRY=""
if [[ $OS == Linux ]]; then
  write_app_entry "$(xdg XDG_DATA_HOME .local/share)/applications/reims-vgpu.desktop" "$BIN"
fi

# check_note BIN: how to check this host with BIN, the reims-ctl just installed, and where the
# user's shell won't run BIN as reims-ctl, what puts its directory first on PATH. That directory
# is Cargo's home's bin, which rustup's env file there puts first and which a new terminal has,
# from the lines rustup added to the shell's profile (on Windows, from the user's PATH, where
# rustup put it); or, where CARGO_INSTALL_ROOT names another, that one's bin, which nothing of
# rustup's puts on PATH, so the user does.
check_note() {
  local dir home env
  dir="$(dirname "$1")"
  if [[ $WINDOWS == 1 ]]; then
    echo "Check this host, in a new PowerShell or Windows Terminal window:"
    if [[ -z ${CARGO_INSTALL_ROOT:-} ]]; then
      echo "  reims-ctl doctor"
    else
      echo "  & '$(shown "$1")' doctor"
      echo
      warn "$(shown "$dir"), CARGO_INSTALL_ROOT's bin, is on no PATH rustup set: add it to your PATH (Windows' \"Edit environment variables for your account\") to run reims-ctl by its name"
    fi
    return 0
  fi
  # By its full path, which works before PATH finds reims-ctl.
  echo "Check this host:"
  printf '  %q doctor\n' "$1"
  [[ "$(PATH="$START_PATH" command -v reims-ctl 2>/dev/null)" != "$1" ]] || return 0
  echo
  home="${CARGO_HOME:-$HOME/.cargo}"
  if [[ $dir == "$home/bin" ]]; then
    # As the user types it: their shell expands $HOME.
    # shellcheck disable=SC2016
    env='$HOME/.cargo/env'
    [[ -z ${CARGO_HOME:-} ]] || env="$CARGO_HOME/env"
    warn "$dir is not first on your PATH: open a new terminal, or run: . \"$env\""
  else
    warn "$dir, CARGO_INSTALL_ROOT's bin, is not first on your PATH, and a new terminal won't put it there: add it in your shell's profile, as with: export PATH=\"$dir:\$PATH\""
  fi
}

echo
printf '%sreims-ctl is installed.%s\n' "$green$bold" "$off"
echo "  reims-ctl            the interactive interface: create, start and stop VMs"
echo "  reims-ctl help       the same from a shell"
echo "  QEMU                 $(shown "$QEMU_DIR")"
[[ -z $APP_ENTRY ]] || echo "  app entry            $APP_ENTRY, which GNOME knows the VMs' windows by"
echo
[[ $WINDOWS == 1 ]] || mac_gpu_note
check_note "$BIN"
[[ -z ${kernel_note:-} ]] || warn "$kernel_note"
