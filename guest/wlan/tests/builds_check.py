#!/usr/bin/env python3
"""Check that reims-ctl knows the builds of macOS the kext starts on (`make test` runs it).

    python3 -I -B tests/builds_check.py RWLNBUILD_HPP WIRELESS_RS ONE_KERNEL_TXT

The kext's list is src/RwlnBuild.hpp, a kernel a line with its releases and builds in the comment,
the arm64 ones first. tests/one-kernel.txt has the x86-64 releases that share a kernel with one it
names. reims-ctl tells a user by a list of its own, in crates/reims-ctl/src/wireless.rs,
whether the VM's macOS has a driver for the Wi-Fi card. A build that only the kext has would work
while reims-ctl says it doesn't.
"""

import re
import sys

BUILD = re.compile(r"\"?([0-9]+(?:\.[0-9]+)+)\"?,? \(?\"?([0-9]+[A-Z][0-9]+)")


def kext(text):
    arm64, x86_64 = text.split("#elif RWLN_AWDL", 1)

    def of(part):
        lines = [line for line in part.splitlines() if line.strip().startswith('"xnu-')]
        said = [line.split("// macOS ", 1) for line in lines]
        bare = [line for line, parts in zip(lines, said) if len(parts) != 2]
        if bare or not lines:
            sys.exit(f"builds_check: no release in the comment of {bare or 'any kernel'}")
        return {build for _, comment in said for build in BUILD.findall(comment)}

    return {"arm64": of(arm64), "x86_64": of(x86_64)}


def reims_ctl(text):
    def of(name):
        found = re.search(rf"const {name}: [^=]*= \[(.*?)\];", text, re.S)
        if not found:
            sys.exit(f"builds_check: reims-ctl has no {name}")
        return set(BUILD.findall(found[1]))

    return {"arm64": of("ARM64_BUILDS"), "x86_64": of("X86_64_BUILDS")}


def add_shared(builds, text):
    for line in text.splitlines():
        if line and not line.startswith("#"):
            named, *others = BUILD.findall(line)
            if named not in builds or not others:
                sys.exit(f"builds_check: the kext does not name the first of: {line}")
            builds.update(others)


def main():
    with open(sys.argv[1], encoding="utf-8") as file:
        ours = kext(file.read())
    with open(sys.argv[2], encoding="utf-8") as file:
        theirs = reims_ctl(file.read())
    with open(sys.argv[3], encoding="utf-8") as file:
        add_shared(ours["x86_64"], file.read())
    bad = False
    for arch, builds in ours.items():
        for who, only in (
            ("the kext", builds - theirs[arch]),
            ("reims-ctl", theirs[arch] - builds),
        ):
            for release, build in sorted(only):
                bad = True
                print(f"builds_check: only {who} has macOS {release} ({build}) on {arch}")
    if bad:
        sys.exit(1)
    print(f"builds_check: OK ({sum(map(len, ours.values()))} builds)")


main()
