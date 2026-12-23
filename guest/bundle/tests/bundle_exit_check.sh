#!/bin/bash
# bundle_exit_check.sh BUNDLE [OBJECT...]: that the bundle destroys nothing as its process exits. A
# static or global object with a destructor is destroyed at the process's exit while the app's other
# threads may still run the bundle's code (a command buffer's completion, a decode, a log line) and
# use it: a std::mutex destroyed so fails its next lock with "mutex lock failed: Invalid argument",
# and the process aborts as it quits. So each such object of src/ is never destroyed
# (`static T &x = *new T()`, as src/RgfxLibraryStream.cpp's lock is). A destructor runs at exit only
# where the compiler registers it with __cxa_atexit, which the bundle, BUNDLE, then imports; the
# OBJECTs, which `make test` passes as the bundle's own objects, name where. Part of `make test`.
#
# grep reads the whole list: with -q it ends at the match, nm may then die of SIGPIPE, and pipefail
# makes the match a miss.
set -euo pipefail
exe=$1
shift
[ -f "$exe" ] || exe=$exe/Contents/MacOS/reims-graphics
if nm -u "$exe" | grep -x '___cxa_atexit' > /dev/null; then
	echo "bundle_exit_check: FAIL: $exe imports ___cxa_atexit: an object of src/ is destroyed at the process's exit"
	for obj in "$@"; do
		if nm -u "$obj" | grep -x '___cxa_atexit' > /dev/null; then
			echo "bundle_exit_check:   $obj"
		fi
	done
	echo "bundle_exit_check: make each such object never destroyed (static T &x = *new T())"
	exit 1
fi
echo "bundle_exit_check: $exe destroys nothing at the process's exit (no ___cxa_atexit)"
