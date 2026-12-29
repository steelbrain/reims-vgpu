#!/usr/bin/env bash
#
# Rootstock (https://github.com/steelbrain/rootstock) in the QEMU that
# scripts/install-ctl.sh builds on Linux on x86-64: an accelerator that runs
# arm64 VMs there in TCG's place. QEMU has the accelerator's half, and
# Rootstock's release the program that runs in the VM, its monitor.
#
#   scripts/rootstock.sh option SOURCE
#       QEMU's configure option for it, where QEMU's source SOURCE has it.
#   scripts/rootstock.sh monitor PIN SHARE
#       Puts the monitor of the release that PIN names
#       (crates/reims-ctl/src/rootstock.rs) into SHARE, a QEMU's share/qemu, as
#       rootstock.bin, where QEMU finds it, and the release's licence texts into
#       SHARE/rootstock. Where the release can't be had, or isn't the one PIN
#       names, it says so in a line and puts nothing there: arm64 VMs then run
#       on TCG.
set -euo pipefail

# pinned PIN NAME: the text of the constant NAME in PIN.
pinned() { sed -n "s/^pub const $2: &str = \"\\(.*\\)\";\$/\\1/p" "$1"; }

none() { echo "arm64 VMs will run on TCG, which is slower: $*" >&2; exit 0; }

monitor() {
  local pin=$1 share=$2 url sum at
  url=$(pinned "$pin" URL) sum=$(pinned "$pin" SHA256)
  at=${url#*/releases/download/v}
  echo "==> Downloading Rootstock ${at%%/*}, which runs arm64 VMs"
  # Beside where it goes, so that the last step is a rename: a file that a
  # suspended VM keeps by a link is never written to.
  dir=$(mktemp -d "$share/rootstock.XXXXXX")
  trap 'rm -rf "$dir"' EXIT
  curl --proto '=https,file' --tlsv1.2 -fsL --retry 3 --connect-timeout 20 -o "$dir/archive" "$url" ||
    none "Rootstock's release could not be downloaded from $url"
  [[ $(sha256sum <"$dir/archive") == "$sum  -" ]] ||
    none "what $url has is not the release that this version of reims-ctl names"
  mkdir "$dir/release"
  tar -xzf "$dir/archive" -C "$dir/release" --strip-components=1 --no-same-owner ||
    none "Rootstock's release could not be unpacked"
  [[ -f $dir/release/monitor/monitor.bin ]] || none "Rootstock's release has no monitor/monitor.bin"
  mkdir "$dir/texts"
  for at in LICENSE LICENSES README.txt THIRD-PARTY.txt VERSION spec third-party; do
    [[ ! -e $dir/release/$at ]] || mv "$dir/release/$at" "$dir/texts/"
  done
  chmod 644 "$dir/release/monitor/monitor.bin"
  rm -rf "$share/rootstock"
  mv "$dir/texts" "$share/rootstock"
  mv -f "$dir/release/monitor/monitor.bin" "$share/rootstock.bin"
}

case ${1:-} in
  option) ! grep -qs "^option('rootstock'" "$2/meson_options.txt" || echo --enable-rootstock ;;
  monitor) monitor "$2" "$3" ;;
  *) echo "usage: scripts/rootstock.sh option SOURCE | monitor PIN SHARE" >&2; exit 2 ;;
esac
