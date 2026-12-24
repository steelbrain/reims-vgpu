#!/usr/bin/env python3
"""Check that an arm64e kext signs its vtables' slots as a guest release's kernel calls them.

    python3 -I -B guest/tools/kc-signing.py TABLE KEXT
    python3 -I -B guest/tools/kc-signing.py --sizes TABLE KEXT > SIZES

On arm64e a vtable's slot holds a signed pointer. Its number, the discriminator, is a hash of
the method's mangled name in the class that declared it first, and a caller authenticates the slot
with that number. Graft fills the slots a class of ours inherits from the running parent, and
signs each with the number our build gave it, which comes from our own declaration of the parent.
Graft compares the methods' names and not the numbers, so a method that a header of ours declares
in the wrong class, with another parameter, or under a made-up name binds, and the guest panics at
its first call. This compares the numbers beforehand.

KEXT is a bound consumer's bundle or its executable, as Graft's SDK stages it (guest/graft/sdk):
each vtable its manifest names is compared, over all the slots of its parent, those it inherits
and those it overrides. A synthesized class is not: Graft signs it with the kernel's own numbers.
Nor are the calls the kext makes to objects of Apple's, whose numbers are in its code.

TABLE holds a kernel's numbers, words separated by single spaces, `#` starting a comment line:

    kernel VERSION_TEXT
    class NAME PARENT COUNT [BYTES]          PARENT is - for the root, BYTES an object's size
    slot INDEX KEY ADDRESS NUMBER METHOD     COUNT of them, from 0, the first virtual method's

KEY is ia, ib, da or db, or - for a slot that is not signed; ADDRESS is 1 where the slot's address
is part of the signature; NUMBER is the class's own number there, in four hex digits; METHOD is the
mangled name of what the slot holds, or -. Each parent of a class is in the table too: a class that
declares an inherited method pure again gives the slot a number no caller uses, so the number that
counts is that of the first class, from the root on, that has the slot.

Prints a line for each vtable, and below it each slot that differs or that one side lacks, with
the parent whose declaration of the method gives a number, where one is found. Exits 1 where there
is such a slot, or where a file cannot be compared.

With --sizes, prints a static_assert of the kernel's size for each class that a class of KEXT's
derives from, to be compiled behind the kext's own headers (make -C guest/wlan kernel-check does
both): a kext holds only its direct parents' sizes, and the compiler knows every one. A class whose
size the table does not give, as OSMetaClassBase has none, is a comment there.
"""

from dataclasses import dataclass, field
from pathlib import Path
import importlib.util
import plistlib
import re
import struct
import sys

spec = importlib.util.spec_from_file_location("kc_imports", Path(__file__).resolve().parent / "kc-imports.py")
kc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kc)

LC_SEGMENT_64 = 0x19
KEYS = ("ia", "ib", "da", "db")
UNSIGNED = ("-", 0, 0)
# Graft's manifest (guest/graft/sdk/include/graft/ManifestFormat.h): the size of a class record in
# each arm64e version, and where its tables of strings, classes and vtables are listed. The records'
# fields that are read here are the same in both.
MAGIC = 0x54465247
CLASS_SIZE = {5: 28, 7: 32}
STRINGS, CLASSES, VTABLES = 0, 5, 7
VTABLE = struct.Struct("<QIIIIII")


def fail(message):
    raise SystemExit(f"kc-signing: {message}")


def number(name):
    """The discriminator clang gives a method of this mangled name: SipHash-2-4 of the name without
    the leading underscore of Mach-O's symbols, under clang's fixed key, brought to 1 to 0xffff."""
    data, mask = name.removeprefix("_").encode(), (1 << 64) - 1
    k0, k1 = struct.unpack("<QQ", bytes.fromhex("b5d4c9eb79104a796fec8b1b428781d4"))
    a, b = k0 ^ 0x736F6D6570736575, k1 ^ 0x646F72616E646F6D
    c, d = k0 ^ 0x6C7967656E657261, k1 ^ 0x7465646279746573

    def turn(x, n):
        return (x << n | x >> 64 - n) & mask

    def rounds(n):
        nonlocal a, b, c, d
        for _ in range(n):
            a, c = (a + b) & mask, (c + d) & mask
            b, d = turn(b, 13) ^ a, turn(d, 16) ^ c
            a = turn(a, 32)
            a, c = (a + d) & mask, (c + b) & mask
            d, b = turn(d, 21) ^ a, turn(b, 17) ^ c
            c = turn(c, 32)

    for (word,) in struct.iter_unpack("<Q", data + bytes(-(len(data) + 1) % 8) + bytes([len(data) & 0xFF])):
        d ^= word
        rounds(2)
        a ^= word
    c ^= 0xFF
    rounds(4)
    return (a ^ b ^ c ^ d) % 0xFFFF + 1


@dataclass
class Table:
    """A class of the kernel: its parent's name or None, and each slot's signature and method."""
    parent: str | None
    count: int
    slots: list = field(default_factory=list)
    size: int | None = None


def read_table(path):
    """The kernel's version text and its classes by name, each table whole and of the form above."""
    version, classes, open_class = None, {}, None
    for at, line in enumerate(Path(path).read_text().splitlines(), 1):
        def bad(why):
            fail(f"{path}:{at}: {why}")
        if line.startswith("#"):
            continue
        kind, _, rest = line.partition(" ")
        words = rest.split(" ")
        if open_class and kind != "slot" and len(open_class.slots) != open_class.count:
            bad(f"the class before has {len(open_class.slots)} of its {open_class.count} slots")
        if version is None:
            if kind != "kernel" or not rest:
                bad("the first line names no kernel")
            version = rest
        elif kind == "class" and len(words) in (3, 4) and all(word.isdecimal() for word in words[2:]):
            name, parent, count, *size = words
            if name in classes:
                bad(f"{name} is here twice")
            open_class = classes[name] = Table(None if parent == "-" else parent, int(count))
            open_class.size = int(size[0]) if size else None
        elif kind == "slot" and len(words) == 5 and open_class:
            index, key, address, value, method = words
            if index != str(len(open_class.slots)) or len(open_class.slots) == open_class.count:
                bad(f"slot {index}, where slot {len(open_class.slots)} of {open_class.count} would be")
            if key not in (*KEYS, "-") or address not in ("0", "1") or not re.fullmatch("[0-9a-f]{4}", value):
                bad("no slot's key, address and number")
            signature = (key, int(address), int(value, 16))
            if key == "-" and signature != UNSIGNED:
                bad("a slot that is not signed has a number")
            open_class.slots.append((signature, method))
        else:
            bad("neither a class nor a slot of one")
    if open_class is None:
        fail(f"{path}: no class")
    if len(open_class.slots) != open_class.count:
        fail(f"{path}: ends after {len(open_class.slots)} of its last class's {open_class.count} slots")
    return version, classes


def chain(classes, name):
    """The class and its parents, the root first."""
    out = []
    while name is not None:
        if name not in classes:
            fail(f"the table has no {name}" + (f", a parent of {out[0]}" if out else ""))
        if name in out:
            fail(f"the table has {name} as a parent of its own")
        if out and classes[name].count > classes[out[0]].count:
            fail(f"the table gives {name} more slots than {out[0]}, which derives from it")
        out.insert(0, name)
        name = classes[name].parent
    return out


class Kext:
    """A staged kext's executable: its bytes by address, its symbols and its manifest's vtables."""

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            info = plistlib.loads((path / "Contents/Info.plist").read_bytes())
            path = path / "Contents/MacOS" / info["CFBundleExecutable"]
        self.name, data = path.name, path.read_bytes()
        base = kc.thin(data, "arm64e", path)
        if kc.CPU.get(struct.unpack_from("<I", data, base + 4)[0]) != "arm64e":
            fail(f"{path} is not an arm64e kext")
        self.segments, self.symbols, manifest = [], {}, None
        for cmd, at in kc.load_commands(data, base):
            if cmd == LC_SEGMENT_64:
                address, _, offset, size = struct.unpack_from("<QQQQ", data, at + 24)
                self.segments.append((address, data[base + offset:base + offset + size]))
                for i in range(struct.unpack_from("<I", data, at + 64)[0]):
                    section, _, start, length = struct.unpack_from("<16s16sQQ", data, at + 72 + 80 * i)
                    if section.rstrip(b"\0") == b"__graft":
                        manifest = start, length
            elif cmd == kc.LC_SYMTAB:
                symbols, count, strings = struct.unpack_from("<III", data, at + 8)
                for i in range(count):
                    name, kind, _, _, value = struct.unpack_from("<IBBHQ", data, base + symbols + 16 * i)
                    if not kind & 0xE0 and kind & 0x0E == 0x0E:
                        self.symbols.setdefault(value, set()).add(kc.cstr(data, base + strings + name))
        if manifest is None:
            fail(f"{path} has no manifest of Graft's, so it is no staged consumer")
        self.base = min(address for address, _ in self.segments)
        self.vtables = self.manifest(self.read(*manifest), path)

    def read(self, address, size):
        for start, held in self.segments:
            if start <= address and address + size <= start + len(held):
                return held[address - start:address - start + size]
        return fail(f"{self.name}: nothing at {address:#x}")

    def manifest(self, data, path):
        """For each vtable the manifest names, its class, its parent, how many of its slots are the
        parent's, and where they start."""
        magic, version = struct.unpack_from("<II", data)
        if magic != MAGIC or version not in CLASS_SIZE:
            fail(f"{path}: a manifest of version {version}, not one of {sorted(CLASS_SIZE)}")

        def table(which):
            return struct.unpack_from("<II", data, 16 + 8 * which)
        strings, (classes, _), (vtables, count) = table(STRINGS)[0], table(CLASSES), table(VTABLES)
        out = []
        for i in range(count):
            offset, parent, _, _, overrides, _, fills = VTABLE.unpack_from(data, vtables + VTABLE.size * i)
            name = struct.unpack_from("<I", data, classes + CLASS_SIZE[version] * parent)[0]
            address = self.base + offset
            symbol = next((n for n in self.symbols.get(address - 16, ()) if n.startswith("__ZTV")), None)
            if symbol is None:
                fail(f"{path}: no vtable's symbol 16 bytes before {address:#x}")
            out.append((re.sub(r"^__ZTV\d+", "", symbol), kc.cstr(data, strings + name), overrides + fills, address))
        if not out:
            fail(f"{path}: Graft binds no class of it")
        return out

    def slot(self, address):
        """A slot's signature, and the names of the kext's own method there. A pointer of the
        kext's chained fixups (DYLD_CHAINED_PTR_ARM64E_KERNEL) has its number in bits 32 to 47, its
        address bit at 48 and its key from 49, and bits 62 and 63 say a bind and a signed one."""
        raw = struct.unpack("<Q", self.read(address, 8))[0]
        if not raw >> 63:
            return UNSIGNED, set()
        own = set() if raw >> 62 & 1 else self.symbols.get(self.base + (raw & 0xFFFFFFFF), set())
        return (KEYS[raw >> 49 & 3], raw >> 48 & 1, raw >> 32 & 0xFFFF), own


def declarers(names, parents):
    """{number: class} of each method named here, as each of the parents would declare it."""
    out = {}
    for name in names:
        if m := re.match(r"__ZN([VK]*)(\d+)", name):
            # A parameter of the method's own class is spelled S_.
            end = m.end() + int(m[2])
            rest = name[end:].replace("S_", name[m.start(2):end])
            for parent in reversed(parents):
                spelled = f"{len(parent)}{parent}"
                out[number(f"__ZN{m[1]}{spelled}{rest.replace(spelled, 'S_')}")] = parent
    return out


def said(signature, declared):
    key, address, value = signature
    if key == "-":
        return "not signed"
    where = declared.get(value)
    return f"{value:04x}" + (f", as {where} declares it" if where else "") + (
        "" if (key, address) == ("ia", 1) else f" (key {key}, address {address})")


def compare(classes, kext, name, parent, count, address):
    """The slots of one vtable that differ, or that one side lacks, a line each."""
    parents = chain(classes, parent)
    lines = []
    for index in range(max(count, classes[parent].count)):
        if index >= count:
            lines.append(f"slot {index} {classes[parent].slots[index][1]}: the kext's declaration has no such slot")
            continue
        ours, own = kext.slot(address + 8 * index)
        if index >= classes[parent].count:
            lines.append(f"slot {index} {min(own, default='-')}: the kernel's {parent} has no such slot")
            continue
        first = next(p for p in parents if index < classes[p].count)
        theirs, method = classes[first].slots[index][0], classes[parent].slots[index][1]
        if ours != theirs:
            declared = declarers({method, *own}, parents)
            shown = method if re.match(r"__ZN", method) else min(own, default=method)
            lines.append(f"slot {index} {shown}: the kernel's {said(theirs, declared)}; the kext's {said(ours, declared)}")
    return lines


def sizes(classes, kext):
    """The lines of --sizes, each class once, a parent before its children."""
    names = dict.fromkeys(name for _, parent, _, _ in kext.vtables for name in chain(classes, parent))
    if all(classes[name].size is None for name in names):
        fail("the table gives no class's size")
    lines = []
    for name in names:
        size = classes[name].size
        lines.append(f"// {name}: no size in the table" if size is None else
                     f'static_assert(sizeof({name}) == {size}, "the kernel\'s {name} has another size");')
    return lines


def main(argv):
    want_sizes = argv[1:2] == ["--sizes"]
    if len(argv) != 3 + want_sizes:
        raise SystemExit(__doc__)
    version, classes = read_table(argv[-2])
    kext, status = Kext(argv[-1]), 0
    if want_sizes:
        print(f"// {version}", *sizes(classes, kext), sep="\n")
        return status
    print(f"kc-signing: {version}")
    for name, parent, count, address in kext.vtables:
        lines = compare(classes, kext, name, parent, count, address)
        status |= bool(lines)
        print(f"kc-signing: {'FAILED' if lines else 'ok'}: {name}, on {parent}'s {classes[parent].count} slots: "
              + (f"{len(lines)} not as the kernel calls them" if lines else "each signed as the kernel calls it"))
        for line in lines:
            print(f"  {line}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv))
