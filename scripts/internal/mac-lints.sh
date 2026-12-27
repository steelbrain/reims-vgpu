#!/usr/bin/env bash
# The lints of the code that only a Mac, Windows or an arm64 Linux builds, on Linux: clippy and rustdoc
# with no machine of that system, as nothing links. land.py's jobs run it.
#
#   scripts/internal/mac-lints.sh library   the library's workspace for the Mac
#   scripts/internal/mac-lints.sh ctl       make check-ctl-lints, for Linux on x86-64 and arm64,
#                                           Windows and the Mac
#
# The library's lints for an arm64 Linux are cargo xtask check's.
#
# A build script that compiles C for one of these gets an empty object from a compiler that makes
# nothing else, since no toolchain for them is here and only a link would read the object.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

mac=aarch64-apple-darwin
arm_linux=aarch64-unknown-linux-gnu
stubs=$PWD/target/no-link
mkdir -p "$stubs"
cat > "$stubs/cc" <<'STUB'
#!/bin/sh
out=
while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done
[ -z "$out" ] || : > "$out"
STUB
cat > "$stubs/ar" <<'STUB'
#!/bin/sh
for a in "$@"; do case $a in *.a) [ -e "$a" ] || printf '!<arch>\n' > "$a" ;; esac; done
STUB
chmod +x "$stubs/cc" "$stubs/ar"
printf '!<arch>\n' > "$stubs/libjemalloc.a"
export CC_aarch64_apple_darwin=$stubs/cc CXX_aarch64_apple_darwin=$stubs/cc AR_aarch64_apple_darwin=$stubs/ar
export CC_aarch64_unknown_linux_gnu=$stubs/cc CXX_aarch64_unknown_linux_gnu=$stubs/cc AR_aarch64_unknown_linux_gnu=$stubs/ar
export AARCH64_APPLE_DARWIN_JEMALLOC_OVERRIDE=$stubs/libjemalloc.a
# Each build script's output directory stays its own: kache refuses to compile a crate whose directory it
# shares between trees, where the crate itself is new to it (2.6.0).
export KACHE_BUILD_SCRIPT_HERMETIC=0
rustup target add "$mac"

case ${1:-} in
  library)
    bad=
    cargo clippy --workspace --all-targets --all-features --keep-going --target "$mac" -- -D warnings || bad=1
    RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --all-features --document-private-items \
      --keep-going --target "$mac" || bad=1
    [ -z "$bad" ]
    ;;
  ctl)
    # The names the Makefile looks for on the PATH, in a directory without the host's own `cc`, which links
    # the build scripts.
    mkdir -p "$stubs/mingw"
    ln -sf ../cc "$stubs/mingw/x86_64-w64-mingw32-gcc"
    ln -sf ../ar "$stubs/mingw/x86_64-w64-mingw32-ar"
    rustup target add "$arm_linux"
    PATH=$stubs/mingw:$PATH make check-ctl-lints CTL_TARGETS="host x86_64-pc-windows-gnullvm $mac $arm_linux"
    ;;
  *)
    echo "usage: scripts/internal/mac-lints.sh library|ctl" >&2
    exit 2
    ;;
esac
