#!/bin/sh
# Downloads the newest prebuilt release of reims-ctl, the QEMU it runs included, into a folder of
# yours, and opens it. On x86-64 and arm64 Linux, and on Apple silicon Macs:
#
#   curl -fsSL https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/get.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/get.sh | sh -s -- [OPTIONS]
#
#   --channel nightly   the newest nightly release, in place of the weekly one (stable, the
#                       default); reims-ctl update then follows the nightlies too
#   --dir DIR           the folder it goes in, in place of ~/reims-ctl
#
# It runs as you, never as root. The archive is checked against the
# release's SHA256SUMS before it is unpacked. What reims-ctl doctor finds missing on this computer
# is listed, with what installs it, and left to you; on a Mac with Homebrew it asks whether to have
# Homebrew install it. Where the folder holds a reims-ctl already, it
# runs that one's own update. Where ~/.local/bin is on your PATH, a file there starts it as
# reims-ctl; elsewhere the line that puts it on your PATH is shown. docs/uninstall.md says what to
# delete to uninstall.
#
# A Mac refuses to run a program its browser downloaded unless Apple notarized it, which these are
# not; curl marks no file as downloaded, so these run. An app can have macOS mark every file that is
# written in it, a shell's in it too: there this runs none of them and says what macOS will ask.
set -eu

# All in one function, called on the last line, so that a download cut short runs nothing.
get() {
  releases=${REIMS_CTL_RELEASES:-https://github.com/steelbrain/reims-vgpu/releases}
  channel=stable
  asked=''
  dir=$HOME/reims-ctl
  while [ $# -gt 0 ]; do
    case $1 in
      --channel) channel=${2:-}; asked=$channel; shift ;;
      --channel=*) channel=${1#*=}; asked=$channel ;;
      --dir) dir=${2:-}; shift ;;
      --dir=*) dir=${1#*=} ;;
      *) die "unknown option $1: --channel stable|nightly and --dir DIR are the ones it has" ;;
    esac
    [ $# -eq 0 ] || shift
  done
  case $channel in stable | nightly) ;; *) die "--channel is stable or nightly, not '$channel'" ;; esac
  case $dir in '') die "--dir needs a folder" ;; /*) ;; *) dir=$PWD/$dir ;; esac
  dir=${dir%/}
  command -v curl >/dev/null || die "curl isn't installed: install it, then run this again"

  case $(uname -s) in
    Linux)
      case $(uname -m) in
        x86_64) platform=linux-x86_64 ;;
        aarch64) platform=linux-arm64 ;;
        *) die "there is no release for a $(uname -m) Linux computer: x86-64 and arm64 have one" ;;
      esac
      ;;
    # A shell under Rosetta calls the Mac x86_64.
    Darwin)
      [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] ||
        die "reims-ctl runs on Macs with Apple silicon; this one has an Intel processor"
      platform=macos-arm64
      ;;
    *) die "there is no release for $(uname -s): on Windows, use scripts/get.ps1" ;;
  esac

  ctl=$dir/bin/reims-ctl
  if [ -x "$ctl" ] && [ -f "$dir/VERSION" ]; then
    say "reims-ctl is in $dir already: updating it"
    "$ctl" update ${asked:+--channel "$asked"}
    by_name
    return
  fi
  if [ -e "$dir" ] && ! rmdir "$dir" 2>/dev/null; then
    die "$dir is there already and is not this script's: choose another folder with --dir"
  fi

  take=$channel
  if [ "$channel" = stable ]; then
    tag=$(curl -fsSI -o /dev/null -w '%{redirect_url}' "$releases/latest") || unreachable
    tag=${tag##*/tag/} version=$tag
    # The weekly release of 2026-12-22 has no reims-ctl-gui, so where no channel is asked for, the
    # newest nightly comes in its place, and reims-ctl update goes on to the next weekly one. These
    # lines can go once a newer weekly release is out.
    case ${asked:-$tag} in 2026-12-22.*) take=nightly ;; esac
  fi
  if [ "$take" = nightly ]; then
    feed=$(curl -fsSL "$releases.atom") || unreachable
    # The latest day's, and of that day's the last published, as GitHub doesn't list two of one day
    # in the order they came out. An entry's first link is its own release's: its notes may name
    # another.
    tag=$(printf '%s\n' "$feed" | awk '
      match($0, /<updated>[^<]*/) { at = substr($0, RSTART + 9, RLENGTH - 9) }
      /<entry>/ && !/<updated>/ { at = "" }
      at != "" && match($0, /\/releases\/tag\/[^"<&]*/) {
        tag = substr($0, RSTART + 14, RLENGTH - 14)
        when = substr(tag, 9, 10) " " at
        if (tag ~ /^nightly-[0-9-]+\.[0-9a-f]+$/ && when > last) { last = when; newest = tag }
        at = ""
      }
      END { print newest }')
    version=${tag#nightly-}
  fi
  case $version in
    20[0-9][0-9]-[0-9][0-9]-[0-9][0-9].[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]) ;;
    *) die "GitHub named no $take release: try again later" ;;
  esac
  name=reims-vgpu-$version-$platform

  mkdir -p "$(dirname "$dir")"
  # Beside the folder, so that the move into place is one rename.
  work=$(mktemp -d "$dir.download-XXXXXX") || die "can't write beside $dir: choose another folder with --dir"
  trap 'rm -rf "$work"' EXIT
  trap 'exit 130' INT TERM HUP
  sums=$(curl -fsSL "$releases/download/$tag/SHA256SUMS") || unreachable
  sum=$(printf '%s\n' "$sums" | awk -v n="$name.tar.gz" '$2 == n { print $1 }')
  [ -n "$sum" ] || die "the release $tag has no archive for this computer ($name.tar.gz)"
  say "Downloading reims-ctl $version, the newest $take release"
  curl -fL --retry 3 --progress-bar -o "$work/archive" "$releases/download/$tag/$name.tar.gz" || unreachable
  if command -v sha256sum >/dev/null; then got=$(sha256sum "$work/archive"); else got=$(shasum -a 256 "$work/archive"); fi
  [ "${got%% *}" = "$sum" ] || die "the download isn't the release's file: its SHA-256 is ${got%% *}, and SHA256SUMS says $sum. Nothing was kept; run this again"

  say "Unpacking it into $dir"
  tar -C "$work" -xzf "$work/archive" || die "the archive did not unpack: is the disk full?"
  new=$work/$name
  marked=''
  if [ "$platform" = macos-arm64 ] && xattr -r "$new/bin" 2>/dev/null | grep -q com.apple.quarantine; then marked=1; fi
  # The archive says the glibc its programs need: on an older system reims-ctl itself can still run
  # where its QEMU doesn't.
  needs=$(sed -n 's/^- glibc \([0-9.]*\) or later.*/\1/p' "$new/THIRD-PARTY.txt" 2>/dev/null) || needs=''
  has=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed -n 's/^glibc //p') || has=''
  if [ -n "$needs" ] && [ -n "$has" ] && [ "$(printf '%s\n' "$needs" "$has" | sort -V | sed -n 1p)" != "$needs" ]; then
    too_old "it needs glibc $needs or later, and this system has $has"
  fi
  [ -n "$marked" ] || "$new/bin/reims-ctl" --version >/dev/null 2>"$work/why" || too_old "$(sed -n 1p "$work/why")"
  [ "$channel" = stable ] || echo "$channel" >"$new/update-channel"
  mv "$new" "$dir"

  # doctor fails where a check does, and says each in a line.
  lacks=''
  [ -n "$marked" ] || missing
  if [ "$platform" = macos-arm64 ] && [ -n "$lacks" ] && with_brew; then missing; fi
  by_name
  say "reims-ctl is in $dir. In a terminal, run $run; its update command updates it"
  if [ -n "$marked" ]; then
    say "macOS will say that Apple could not verify reims-ctl, as the app this shell is in marks what it downloads. Close that message, then choose Open Anyway in System Settings, under Privacy & Security. macOS can ask again for the other programs in the folder, QEMU among them"
  fi
  if [ -x "$dir/bin/reims-ctl-gui" ] && desktop; then
    case $lacks in
      *"  - window: "*) say "Its window needs the package named above. Once that is installed, this opens it: $(typed "$dir/bin/reims-ctl-gui")" ;;
      *)
        say "Opening it. It's among your apps from now on"
        # On a Mac the app that doctor's run put there, whose name and icon the Dock then has: the
        # program alone gets the Dock's picture of a command. Another install's app stays closed.
        app=$HOME/Applications/reims-ctl.app
        if [ "$platform" != macos-arm64 ] ||
          ! grep -qsF "$(quoted "$dir/bin/reims-ctl-gui")" "$app/Contents/MacOS/reims-ctl" ||
          ! open "$app"; then
          "$dir/bin/reims-ctl-gui" </dev/null >/dev/null 2>&1 &
        fi
        ;;
    esac
  fi
}

# Lists what doctor finds missing, in `lacks`.
missing() {
  lacks=$("$ctl" doctor 2>/dev/null | sed -n 's/^FAIL */  - /p') || true
  [ -n "$lacks" ] || return 0
  say "A VM needs this from your computer first:"
  printf '%s\n' "$lacks"
}

# Has Homebrew install the packages that `lacks` names, once the person agrees. This script is the
# shell's input where curl hands it over, so they are asked on the terminal itself; with none, and
# without Homebrew, nothing is asked.
with_brew() {
  packages=$(printf '%s\n' "$lacks" | sed -n 's/.*brew install \([a-z0-9@+._ -]*\).*/\1/p' | tr ' ' '\n' | sort -u | tr '\n' ' ')
  packages=$(echo $packages)
  brew=$(command -v brew) || brew=/opt/homebrew/bin/brew
  [ -n "$packages" ] && [ -x "$brew" ] && (: </dev/tty >/dev/tty) 2>/dev/null || return 1
  printf '==> Install them now with Homebrew (brew install %s)? [Y/n] ' "$packages" >/dev/tty
  read -r answer </dev/tty || return 1
  case $answer in '' | [yY]*) ;; *) return 1 ;; esac
  # One word a package. Homebrew asks the same again unless it is told not to.
  HOMEBREW_NO_ASK=1 "$brew" install $packages </dev/tty || say "Homebrew did not install them all: its own lines above say why"
}

# Has a terminal start the reims-ctl at $ctl by its name, or says how; `run` is what to type for it.
# Another reims-ctl keeps the name.
by_name() {
  run=$(typed "$ctl")
  found=$(command -v reims-ctl) || found=''
  # What the file in ~/.local/bin starts, where that is one of this script's: a file and no link, as
  # a program on a Mac looks for its own folder beside the link that started it.
  file=$HOME/.local/bin/reims-ctl
  starts=$(sed -n 's/^exec "\(.*\)" "$@" # written by get.sh$/\1/p' "$file" 2>/dev/null) || starts=''
  if [ "$found" = "$ctl" ] || { [ "$found" = "$file" ] && [ "$starts" = "$ctl" ]; }; then
    run=reims-ctl
    return
  fi
  if [ -n "$found" ] && { [ "$found" != "$file" ] || [ -z "$starts" ] || [ -x "$starts" ]; }; then
    say "You have another reims-ctl, $found, and the name reims-ctl still starts that one. Both have the same VMs"
    return
  fi
  case $dir in
    *[\"\'\$\`\\]*)
      say "To type reims-ctl alone, add $dir/bin to your PATH"
      return
      ;;
  esac
  case :$PATH: in
    *":$HOME/.local/bin:"*)
      if [ -n "$starts" ] || { [ ! -e "$file" ] && [ ! -L "$file" ]; }; then
        mkdir -p "$HOME/.local/bin"
        printf '#!/bin/sh\nexec "%s" "$@" # written by get.sh\n' "$ctl" >"$file"
        chmod +x "$file"
        run=reims-ctl
        say "reims-ctl starts it in a terminal now: $file does that"
        return
      fi
      ;;
  esac
  rc=.profile shell=${SHELL:-}
  case ${shell##*/} in
    zsh) rc=.zshrc ;;
    # A Mac's terminals are login shells, for which bash reads .profile only without .bash_profile.
    bash) if [ "$platform" != macos-arm64 ]; then rc=.bashrc; elif [ -e "$HOME/.bash_profile" ]; then rc=.bash_profile; fi ;;
    fish) rc='' ;;
  esac
  if [ -n "$rc" ] && grep -qsF "\"$dir/bin:" "$HOME/$rc"; then
    say "In a new terminal, reims-ctl starts it"
    return
  fi
  say "To type reims-ctl alone, run this line once, then open a new terminal:"
  if [ -n "$rc" ]; then
    echo "  echo 'export PATH=\"$dir/bin:\$PATH\"' >> ~/$rc"
  else
    echo "  fish_add_path \"$dir/bin\""
  fi
}

# $1 as a shell's word between apostrophes, whatever letters it has.
quoted() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

# $1 as a person types it in a shell: quoted where the shell would not take it as it is.
typed() {
  case $1 in
    *[!A-Za-z0-9/._+-]*) quoted "$1" ;;
    *) printf '%s' "$1" ;;
  esac
}

# Whether this shell can open a window: one over SSH can't.
desktop() {
  [ -z "${SSH_CONNECTION:-}" ] || return 1
  [ "$platform" = macos-arm64 ] || [ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ]
}

too_old() {
  die "reims-ctl $version doesn't run on this computer, and nothing was kept: $1
A release needs a system as new as Ubuntu 24.04, or macOS 26. On an older Linux, build it from its source: https://github.com/steelbrain/reims-vgpu"
}
say() { echo "==> $*"; }
die() {
  echo "get.sh: $*" >&2
  exit 1
}
unreachable() { die "the download from GitHub failed (curl's own line above says why): check this computer's connection, then run this again"; }

get "$@"
