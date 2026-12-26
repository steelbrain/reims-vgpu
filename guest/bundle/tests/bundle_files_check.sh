#!/bin/bash
# bundle_files_check.sh BUNDLE: that the bundle writes no file outside the app's own paths, and
# writes its files with no call an app's sandbox may kill it at. Every Metal process loads it,
# sandboxed ones too. A write outside the process's own paths is refused and reported to the
# kernel's log, so the bundle's executable names no temporary directory. A sandbox may also list
# the system calls the process may make, and WebKit's WebContent profile on macOS 11 and 12 kills
# the process at any other (src/RgfxFiles.hpp). So the bundle writes its files through its own
# plain POSIX calls (src/RgfxFiles.cpp), never through Foundation's, whose system calls are its
# release's to pick: the executable names no Foundation selector that writes, moves or removes a
# file, and imports none of the file calls below, open(2)'s family but open itself among them. What it
# writes is the app's own: a binary archive or a dynamic library at the app's URL, and the GL
# shader variants it lowered, in the app's own cache directory beside Metal's
# (src/RgfxGLStore.hpp); what it reports goes to os_log. Part of `make test`.
# macOS 11's list also leaves out the system calls that read a thread's CPU time, which the bundle
# does at each command buffer, so its sources name no clock that makes one: it asks thread_info
# (src/RgfxPieces.hpp). Which clock a call reads is an argument, not an import, so this reads the
# sources.
set -euo pipefail
exe=$1
[ -f "$exe" ] || exe=$1/Contents/MacOS/reims-graphics
fails=0
paths=$(strings -a "$exe" | grep -E '(^|[^[:alnum:]])/(private/)?(var/)?tmp(/|$)' || true)
if [ -n "$paths" ]; then
	echo "bundle_files_check: FAIL: a temporary path in $exe: $paths"
	fails=1
fi
# open(2)'s family but open itself, the calls that set a file's times or attributes, the calls
# that rename, remove, make, clone or copy at a directory's descriptor or by other routes, and the
# library calls that make the 30 system calls the test's sandbox cannot kill at (links, owners,
# flags, positioned writes, extended attributes, fsctl, ACL modes, snapshots): each is left out of
# some WebContent list (tests/files_tests.mm), or is a library call that makes one.
calls=$(nm -u "$exe" | grep -E '^_(openat|open_dprotected_np|openat_dprotected_np|guarded_open_np|guarded_open_dprotected_np|fopen|freopen|creat|mkstemp|mkstemps|mkostemp|mkostemps|mkdtemp|tmpfile|utimes|futimes|lutimes|utimensat|futimens|setattrlist|setattrlistat|fsetattrlist|renameat|renamex_np|renameatx_np|unlinkat|mkdirat|clonefile|clonefileat|fclonefileat|copyfile|fcopyfile|exchangedata|removefile|link|linkat|mknod|mknodat|chown|lchown|fchown|fchownat|chflags|lchflags|fchflags|chflagsat|pwrite|pwritev|undelete|searchfs|setxattr|removexattr|fremovexattr|fsctl|ffsctl|chmodx_np|fchmodx_np|fchmodat|fs_snapshot_[a-z_]+|writev\$NOCANCEL)(\$.*)?$' || true)
if [ -n "$calls" ]; then
	echo "bundle_files_check: FAIL: $exe imports" $calls
	fails=1
fi
selectors=$(strings -a "$exe" | grep -E '^(writeToFile:|writeToURL:|createDirectoryAtPath:|createDirectoryAtURL:|createFileAtPath:|removeItemAtPath:|removeItemAtURL:|trashItemAtURL:|moveItemAtPath:|moveItemAtURL:|copyItemAtPath:|copyItemAtURL:|linkItemAtPath:|linkItemAtURL:|replaceItemAtURL:|setAttributes:ofItemAtPath:|setResourceValue:|setResourceValues:|fileHandleForWritingAtPath:|fileHandleForWritingToURL:|fileHandleForUpdatingAtPath:|fileHandleForUpdatingURL:)' | sort -u || true)
if [ -n "$selectors" ]; then
	echo "bundle_files_check: FAIL: $exe names Foundation's file writes:" $selectors
	fails=1
fi
clocks=$(cd "$(dirname "$0")/../src" && grep -nE '^[^/]*(CLOCK_THREAD_CPUTIME_ID|thread_self(usage|counts))' -- *.cpp *.mm *.hpp *.h || true)
if [ -n "$clocks" ]; then
	echo "bundle_files_check: FAIL: the bundle's sources read a CPU time by a system call: $clocks"
	fails=1
fi
[ $fails = 0 ] || exit 1
echo "bundle_files_check: no temporary path, no Foundation file write, no file call or clock a WebContent list leaves out in $exe"
