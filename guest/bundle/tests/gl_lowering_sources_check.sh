#!/bin/bash
# The Makefile's list of the files that lower a GL shader variant (GL_LOWERING_SRCS), against the
# compiler's: an app keeps its lowered variants under a digest of the listed files, so a file the
# lowering reads that the list lacks would leave stale variants in use after it changed.
#   clang++ -MM LISTED.cpp... | gl_lowering_sources_check.sh LISTED...
# Fails on a file the compiler read that is not listed, on a listed one it did not read, and on a
# listed header whose own .cpp or .mm is there and not listed. A path from the root is the
# toolchain's, not ours (the SDK's SDKSettings.json, which clang names), and is left out.
set -euo pipefail
listed=$(printf '%s\n' "$@" | sort -u)
read=$(tr -d '\\' | tr -s ' ' '\n' | grep -v ':$' | grep -v '^/' | grep . | sort -u)
if [ "$listed" != "$read" ]; then
	echo "gl_lowering_sources_check: GL_LOWERING_SRCS is not what the lowering is built from (<: listed, >: read):"
	diff <(echo "$listed") <(echo "$read") || true
	exit 1
fi
for h in $(grep '\.hpp$' <<< "$listed"); do
	for s in "${h%.hpp}.cpp" "${h%.hpp}.mm"; do
		if [ -e "$s" ] && ! grep -qxF "$s" <<< "$listed"; then
			echo "gl_lowering_sources_check: $h is listed and $s is not"
			exit 1
		fi
	done
done
echo "gl_lowering_sources_check: the digest takes the $(wc -l <<< "$listed" | tr -d ' ') files the lowering is built from"
