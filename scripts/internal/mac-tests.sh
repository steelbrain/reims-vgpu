#!/bin/bash
# The library's tests on a Mac's GPU, as the two jobs of a landing's leg (scripts/internal/land.py):
#
#   scripts/internal/mac-tests.sh build    builds the tests and runs those that make no GPU device
#   scripts/internal/mac-tests.sh device   runs, in the same workspace, those that make one
#
# The Mac is in use, so no test here opens a window: the window crate's and those that present are
# left out, and the second half names those. `cargo xtask check --tests` runs them all.
#
# The tests find Vulkan's loader and KosmicKrisp in ../lib of their own directory. The loader is
# Homebrew's. The driver is the one of a repository the job carries, where MAC_DRIVER names it as
# MIRROR@COMMIT (its install/lib/libvulkan_kosmickrisp.dylib, POTLUCK_MIRROR_<MIRROR>), else that of
# Homebrew's mesa.
set -u
half=${1:-}
cd "$(dirname "$0")/../.." || exit 1
. scripts/internal/dev-env.sh
ulimit -c 0
driver=libvulkan_kosmickrisp.dylib
loader=/opt/homebrew/opt/vulkan-loader/lib/libvulkan.1.dylib
presents='test(/swapchain|window|metal_layer/)'

case $half in
  build)
    lib=/opt/homebrew/opt/mesa/lib
    if [ -n "${MAC_DRIVER:-}" ]; then
      mirror=POTLUCK_MIRROR_${MAC_DRIVER%@*}
      mkdir -p target/driver &&
        git --git-dir="${!mirror}" archive "${MAC_DRIVER#*@}" install | tar -x -C target/driver || exit 1
      lib=$PWD/target/driver/install/lib
    fi
    for file in "$lib/$driver" "$loader"; do
      [ -f "$file" ] || { echo "error: no $file: the library has no Vulkan driver on this Mac" >&2; exit 1; }
    done
    cargo nextest list --workspace --list-type binaries-only --message-format json > target/binaries.json || exit 1
    python3 -I - "$lib/$driver" "$loader" <<'P' || exit 1
import json, os, sys
binaries = json.load(open("target/binaries.json"))["rust-binaries"].values()
for lib in {os.path.join(os.path.dirname(os.path.dirname(b["binary-path"])), "lib") for b in binaries}:
    os.makedirs(lib, exist_ok=True)
    for file in sys.argv[1:]:
        at = os.path.join(lib, os.path.basename(file))
        if os.path.lexists(at):
            os.remove(at)
        os.symlink(file, at)
P
    cargo nextest run --profile ci --workspace --no-fail-fast -E 'not package(reims-vgpu-window)'
    ;;
  device)
    echo "left out, as they present:"
    cargo nextest list --profile ci --workspace --ignore-default-filter -E "not default() and $presents"
    cargo nextest run --profile ci --workspace --no-fail-fast --ignore-default-filter -E "not default() and not $presents"
    ;;
  *) echo "usage: scripts/internal/mac-tests.sh build|device" >&2; exit 2 ;;
esac
