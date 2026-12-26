#!/usr/bin/env python3
"""Says whether a booted guest runs the kext set its boot was meant to check.

    ssh GUEST 'kextstat -l || kmutil showloaded --list-only' | loaded_set.py SET

SET is the set's directory (guest/prebuilt, guest/prebuilt-arm64e). Each kext of the set that the
guest's kernel lists must have the UUID of the set's own file, and ReimsGraphics and RgfxGate, which
installs the Metal bundle, must be listed. It prints each kext's answer, and exits with 1 where one
differs or a needed one is missing.

A boot needs it because the image it was started with is no proof: `reims-ctl start` replaces the
drivers of an OpenCore image that are other builds than its own (docs/qemu.md, "Booting a guest to
check a change").
"""

import re
import struct
import sys
import uuid
from pathlib import Path

NEEDED = ("ReimsGraphics", "RgfxGate")
LC_UUID = 0x1B


def slices(data):
    """The offsets of a Mach-O file's 64-bit images: one, or a universal file's several."""
    if data[:4] == b"\xca\xfe\xba\xbe":
        count = struct.unpack_from(">I", data, 4)[0]
        return [struct.unpack_from(">5I", data, 8 + 20 * n)[2] for n in range(count)]
    return [0]


def uuids(data):
    found = set()
    for start in slices(data):
        if data[start : start + 4] != b"\xcf\xfa\xed\xfe":
            raise ValueError("not a 64-bit Mach-O file")
        at = start + 32
        for _ in range(struct.unpack_from("<I", data, start + 16)[0]):
            kind, size = struct.unpack_from("<II", data, at)
            if kind == LC_UUID:
                found.add(str(uuid.UUID(bytes=data[at + 8 : at + 24])).upper())
            at += size
    return found


def check(directory, listed):
    """The lines to print, and whether the guest runs the set in `directory`."""
    ok, lines = True, []
    for name in sorted(p.name.removesuffix(".kext") for p in directory.glob("*.kext")):
        entry = re.search(rf"\.{re.escape(name)} \([^)]*\)[ \t]+([0-9A-Fa-f-]{{36}})", listed)
        if entry is None:
            if name in NEEDED:
                ok = False
                lines.append(f"{name}: WRONG, not in the guest's list")
            continue
        runs = entry.group(1).upper()
        have = uuids((directory / f"{name}.kext/Contents/MacOS/{name}").read_bytes())
        ok &= runs in have
        lines.append(f"{name}: {runs}, " + ("the set's" if runs in have else f"WRONG, the set has {' '.join(sorted(have))}"))
    if not any(directory.glob("*.kext")):
        return False, [f"{directory}: no kexts there"]
    return ok, lines


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    good, said = check(Path(sys.argv[1]), sys.stdin.read())
    print("\n".join(said))
    sys.exit(0 if good else 1)
