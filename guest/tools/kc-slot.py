#!/usr/bin/env python3
"""Check that a guest release's kernel collection keeps the scroll dispatch where the kext calls it.

    python3 -I -B guest/tools/kc-slot.py KC...

The kext hands macOS its scroll events by a call through a vtable, that of the event service macOS
made for the kext's mouse or scroller (guest/kext/src/RgfxPointerScroll.cpp), so that it imports no
name. Another function in that slot would be called instead, or refused by its signature on arm64, a
panic at the first notch. KC is an x86-64 guest's BootKernelExtensions.kc or an arm64 guest's
kernelcache (kc-imports.py, which decodes it, says where each is), only read. In it, the slot the
kext of that architecture calls (kRgfxScrollDispatchSlot, read from
guest/kext/src/RgfxPointerMotion.hpp) must hold
dispatchScrollWheelEventWithFixed(unsigned long long, int, int, int, unsigned int), IOHIDFamily's
own or a class's override of it, in the vtable of IOHIDEventService and in that of every class of
the collection derived from it: one whose vtable holds, in most of the slots where that of
IOHIDEventService holds a function of its own, not IOService's, the same function.

Prints one line for each collection; exits 1 where a slot holds anything else.
"""

import importlib.util
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("kc_imports", HERE / "kc-imports.py")
kc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kc)

LC_SEGMENT_64 = 0x19
BASE = "__ZTV17IOHIDEventService"
OWN = ("__ZN17IOHIDEventService", "__ZNK17IOHIDEventService")
WANT = "33dispatchScrollWheelEventWithFixedEyiiij"


# The signature a slot of the method has on arm64, by its name (RgfxPointerScroll.cpp's
# ptrauth_string_discriminator).
SIGNED = 0xE23B


def slot(arch):
    source = (HERE.parent / "kext/src/RgfxPointerMotion.hpp").read_text()
    found = re.search(r"kRgfxScrollDispatchSlot = RGFX_GUEST_ARM64 \? (\d+) : (\d+);", source)
    if not found:
        kc.fail("RgfxPointerMotion.hpp names no kRgfxScrollDispatchSlot")
    return int(found[1 if arch == "arm64e" else 2])


def read(path):
    """The collection's bytes, its architecture, its segments and its symbols by name."""
    data = Path(path).read_bytes()
    if data[:1] == b"\x30":
        data = kc.im4p_payload(data, path)
    magic, cputype, _, filetype = struct.unpack_from("<IiiI", data, 0)
    arch = kc.CPU.get(cputype)
    if magic != kc.MH_MAGIC_64 or filetype != kc.MH_FILESET or not arch:
        kc.fail(f"{path} is not a kernel collection")
    segments, symbols = [], {}
    for cmd, at in kc.load_commands(data):
        if cmd == LC_SEGMENT_64:
            segments.append(struct.unpack_from("<QQQQ", data, at + 24))
        if cmd != kc.LC_FILESET_ENTRY:
            continue
        entry = struct.unpack_from("<Q", data, at + 16)[0]
        for sub, sat in kc.load_commands(data, entry):
            if sub != kc.LC_SYMTAB:
                continue
            symoff, nsyms, stroff = struct.unpack_from("<III", data, sat + 8)
            for i in range(nsyms):
                strx, n_type, _, _, value = struct.unpack_from("<IBBHQ", data, symoff + 16 * i)
                if not n_type & 0xE0 and value:
                    symbols.setdefault(kc.cstr(data, stroff + strx), value)
    return data, arch, segments, symbols


def words(data, segments, address, count):
    """The first `count` slots of the vtable at `address`: chained pointers, each its target's
    distance from the collection's start in its low 30 bits (DYLD_CHAINED_PTR_64_KERNEL_CACHE and
    DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE)."""
    for vmaddr, _, fileoff, size in segments:
        if vmaddr <= address < vmaddr + size:
            return struct.unpack_from(f"<{count}Q", data, fileoff + address - vmaddr + 16)
    return kc.fail(f"no segment holds {address:#x}")


def vtable(data, segments, address, count):
    """The addresses in the first `count` slots of the vtable at `address`."""
    start = min(vmaddr for vmaddr, _, _, size in segments if size)
    return [start + (word & 0x3FFFFFFF) for word in words(data, segments, address, count)]


def check(path):
    data, arch, segments, symbols = read(path)
    index = slot(arch)
    version = re.search(rb"Darwin Kernel Version [^:\0]*", data)[0].decode()
    if BASE not in symbols:
        return f"{version}: no IOHIDEventService", False
    names = {}
    for name, value in symbols.items():
        names.setdefault(value, set()).add(name)
    want = {value for name, value in symbols.items() if name.endswith(WANT)}
    count = index + 1
    base = vtable(data, segments, symbols[BASE], count)
    at = [i for i, value in enumerate(vtable(data, segments, symbols[BASE], 512)) if value in want]
    own = [i for i in range(index) if any(name.startswith(OWN) for name in names.get(base[i], ()))]
    good, bad = [], []
    for name, value in sorted(symbols.items()):
        if not name.startswith("__ZTV"):
            continue
        try:
            held = vtable(data, segments, value, count)
        except struct.error:
            continue
        if sum(held[i] == base[i] for i in own) * 2 < len(own):
            continue
        label = re.sub(r"^__ZTV\d*", "", name)
        signed = words(data, segments, value, count)[index]
        if arch == "arm64e" and (not signed >> 63 or signed >> 32 & 0xFFFF != SIGNED):
            bad.append(f"{label}'s slot is signed {signed >> 32 & 0xFFFF:#x}")
        elif held[index] in want:
            good.append(label)
        else:
            bad.append(f"{label} holds {sorted(names.get(held[index], {hex(held[index])}))[0]}")
    line = (f"{version} {arch}: slot {index} (IOHIDEventService's is {at}, {len(own)} of its own before it): "
            f"{len(good)} classes hold it: {', '.join(good)}")
    return line + (f"; WRONG: {'; '.join(bad)}" if bad else ""), not bad and at == [index]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    status = 0
    for path in sys.argv[1:]:
        line, fine = check(path)
        print(f"kc-slot: {'ok' if fine else 'FAILED'}: {line}")
        status |= not fine
    raise SystemExit(status)


main()
