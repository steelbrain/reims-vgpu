#!/bin/bash
# bundle_sync_check.sh BUNDLE SRC: that the bundle takes no lock on an object an app can
# reach. @synchronized(x) locks x's own lock in the Objective-C runtime (objc_sync_enter), which an
# app's @synchronized(x) takes too: an app that holds its command buffer's across the buffer's commit
# and waitUntilCompleted, as a 2D game on a common engine does, waits there for good if the bundle's
# completion takes the same lock. So the bundle keeps locks of its own (std::mutex), never an
# object's (tests/queue_tests.mm, AN APP'S LOCKS). Every route to the runtime's lock imports
# objc_sync_enter or objc_sync_exit, and BUNDLE may import neither. Part of `make test`, over the
# bundle of its ARCH: `make -C guest test` runs it for x86-64, and on an Apple-silicon Mac for arm64
# too. The grep of SRC finds a @synchronized in what neither build compiles.
set -euo pipefail
exe=$1
src=$2
[ -f "$exe" ] || exe=$exe/Contents/MacOS/reims-graphics
fails=0
calls=$(nm -u "$exe" | grep -E '^_objc_sync_(enter|exit)$' || true)
if [ -n "$calls" ]; then
	echo "bundle_sync_check: FAIL: $exe imports" $calls "(a @synchronized or a call of the runtime's object lock)"
	fails=1
fi
# Code lines only: a line that starts a // comment, or a /* */ comment's * line, is not code.
lines=$(grep -rnE '@synchronized|objc_sync_(enter|exit)' "$src" | grep -vE '^[^:]+:[0-9]+:[[:space:]]*(//|\*|/\*)' || true)
if [ -n "$lines" ]; then
	echo "bundle_sync_check: FAIL: the runtime's object lock in $src:"
	echo "$lines"
	fails=1
fi
[ $fails = 0 ] || exit 1
echo "bundle_sync_check: no objc_sync_enter or objc_sync_exit in $exe, and no @synchronized in $src"
