#!/usr/bin/env python3
"""Check that a guest release's kernel collection defines every name a kext set imports.

    python3 -I -B guest/tools/kc-imports.py KC SET

KC is a guest's kernel collection, only read: an x86-64 guest's
/System/Library/KernelCollections/BootKernelExtensions.kc, which OpenCore links the
x86-64 set into, or an arm64 guest's kernelcache, which Ambrosia links the arm64e set
against (the Preboot volume's boot/<hash>/System/Library/Caches/com.apple.kernelcaches/
kernelcache, an IMG4 whose LZFSE payload this decodes with macOS's compression_tool).
SET is a set directory with its set.toml (guest/prebuilt or guest/prebuilt-arm64e).

Each kext of the set, in set.toml's order, must find each name it imports defined by the
collection (any of its fileset entries) or exported by a kext before it in the set, as the
boot linker binds it. A name it lacks keeps the kext out of that release: Ambrosia refuses
to boot ("it imports X, which neither the kernel collection nor the other kexts define"),
and OpenCore leaves the name unbound. A kext whose MinKernel and MaxKernel leave the
collection's release out is not given to it, and is passed over; but Ambrosia gives an arm64 guest
each kext of the set, so there its imports are looked up on every release, and Graft may refuse it
on those the two leave out. An x86-64 kext imports
each external undefined name in its symbol table; an arm64e kext each name its chained
fixups bind. An import that Graft binds at run time (a consumer's) is in neither: those are
read from the manifest the kext carries for Graft (graft/sdk's ManifestFormat.h), which
names the kext of the collection that is to define each. Graft refuses the whole kext for
one it does not find there. The manifest also names, for each class of the collection's that
the kext derives from, the class's number of slots and the method in each: Graft refuses the
kext at the first slot that holds another, and this lists them all. A pure method has no name
of its own there, so it is looked up in the class the manifest gives as a sibling.

Prints the collection's kernel version and, for each kext, how many names it imports, how
many Graft binds and how many slots it checks, or what is wrong; exits 1 when anything is.
Nothing it reads is written.
"""

import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
MH_FILESET = 12
LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x2
LC_DYLD_CHAINED_FIXUPS = 0x80000034
LC_FILESET_ENTRY = 0x80000035
CPU = {0x01000007: "x86_64", 0x0100000C: "arm64e"}
DYLD_CHAINED_IMPORT = 1
DYLD_CHAINED_PTR_ARM64E_KERNEL = 7


def fail(message):
    raise SystemExit(f"kc-imports: {message}")


def der(data, at):
    """A DER element at `at`: its tag, where its contents start, and their length."""
    tag, length, at = data[at], data[at + 1], at + 2
    if length & 0x80:
        n = length & 0x7F
        length, at = int.from_bytes(data[at:at + n], "big"), at + n
    return tag, at, length


def der_children(data, start, length):
    out, at = [], start
    while at < start + length:
        tag, body, n = der(data, at)
        out.append((tag, body, n))
        at = body + n
    return out


def im4p_payload(data, path):
    """The Mach-O inside an IMG4 or IM4P: its payload, LZFSE-decoded where it is."""
    _, body, length = der(data, 0)
    kids = der_children(data, body, length)
    if data[kids[0][1]:kids[0][1] + kids[0][2]] == b"IMG4":
        _, body, length = kids[1]
        kids = der_children(data, body, length)
    if data[kids[0][1]:kids[0][1] + kids[0][2]] != b"IM4P" or len(kids) < 4:
        fail(f"{path} is neither a Mach-O nor an IMG4/IM4P")
    _, body, length = kids[3]
    payload = data[body:body + length]
    if payload[:4] != b"bvx2":
        fail(f"{path}: its payload is not LZFSE ({payload[:8]!r})")
    if not shutil.which("compression_tool"):
        fail(f"{path} is LZFSE-compressed: decode it on a Mac (compression_tool)")
    with tempfile.TemporaryDirectory(prefix="kc-imports.") as tmp:
        src, dst = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        Path(src).write_bytes(payload)
        subprocess.run(["compression_tool", "-decode", "-a", "lzfse", "-i", src, "-o", dst], check=True)
        return Path(dst).read_bytes()


def load_commands(data, base=0):
    ncmds = struct.unpack_from("<I", data, base + 16)[0]
    at = base + 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, at)
        yield cmd, at
        at += size


def cstr(data, at):
    return data[at:data.index(b"\0", at)].decode("utf-8", "replace")


class Collection:
    """A kernel collection: its architecture, its kernel version string and, by the ID of each
    of its fileset entries, the address of every name it defines (no debugging entry, a
    nonzero address: what Ambrosia binds against)."""

    def __init__(self, path):
        data = Path(path).read_bytes()
        if data[:1] == b"\x30":
            data = im4p_payload(data, path)
        magic, cputype, _, filetype = struct.unpack_from("<IiiI", data, 0)
        if magic != MH_MAGIC_64 or filetype != MH_FILESET:
            fail(f"{path} is not a kernel collection (MH_FILESET)")
        self.data, self.entries, self.segments = data, {}, []
        self.arch = CPU.get(cputype & 0xFFFFFFFF, hex(cputype))
        version = re.search(rb"Darwin Kernel Version [^:\0]*", data)
        self.version = version[0].decode() if version else "?"
        # What the chained pointers in the collection count from: its lowest segment.
        self.base = min(struct.unpack_from("<Q", data, at + 24)[0] or 2 ** 64
                        for cmd, at in load_commands(data) if cmd == LC_SEGMENT_64)
        for cmd, at in load_commands(data):
            if cmd == LC_FILESET_ENTRY:
                fileoff, entry = struct.unpack_from("<QI", data, at + 16)
                self._entry(fileoff, self.entries.setdefault(cstr(data, at + entry), {}))

    def _entry(self, fileoff, names):
        for cmd, at in load_commands(self.data, fileoff):
            if cmd == LC_SEGMENT_64:
                self.segments.append(struct.unpack_from("<QQQQ", self.data, at + 24))
            elif cmd == LC_SYMTAB:
                symoff, nsyms, stroff = struct.unpack_from("<III", self.data, at + 8)
                for i in range(nsyms):
                    strx, n_type, _, _, value = struct.unpack_from("<IBBHQ", self.data, symoff + 16 * i)
                    if not n_type & 0xE0 and value:
                        names[cstr(self.data, stroff + strx)] = value

    def slots(self, name, library=None):
        """The addresses a class's table holds, from its first method on, or None where the
        library, or any entry, has no such table. Two entries can have a class of one name.
        Each is a chained pointer, an offset from the base."""
        within = [self.entries.get(library, {})] if library else self.entries.values()
        table = f"__ZTV{len(name)}{name}"
        at = next((names[table] for names in within if table in names), None)
        segment = at and next((s for s in self.segments if s[0] <= at < s[0] + s[3]), None)
        if not segment:
            return None
        out, at = [], segment[2] + at - segment[0] + 16
        while raw := struct.unpack_from("<Q", self.data, at)[0]:
            out.append(self.base + (raw & 0x3FFFFFFF))
            at += 8
        return out


def thin(data, arch, path):
    """The offset of `arch`'s Mach-O in `data`, a thin or fat file."""
    if int.from_bytes(data[:4], "big") == FAT_MAGIC:
        for i in range(int.from_bytes(data[4:8], "big")):
            cputype, _, offset = struct.unpack_from(">iiI", data, 8 + 20 * i)
            if CPU.get(cputype & 0xFFFFFFFF) == arch:
                return offset
        fail(f"{path} has no {arch} slice")
    if struct.unpack_from("<I", data, 0)[0] != MH_MAGIC_64:
        fail(f"{path} is not a 64-bit Mach-O")
    return 0


def chained_binds(data, base, at, path):
    """The names an arm64e kext's chained fixups bind (DYLD_CHAINED_PTR_ARM64E_KERNEL with
    DYLD_CHAINED_IMPORT imports, as kexts are linked; any other form is refused)."""
    off = base + struct.unpack_from("<I", data, at + 8)[0]
    starts, imports_off, symbols_off, count, fmt, symfmt = struct.unpack_from("<IIIIII", data, off + 4)
    if count and (fmt != DYLD_CHAINED_IMPORT or symfmt != 0):
        fail(f"{path}: chained imports of format {fmt}, names of format {symfmt}")
    imports = [cstr(data, off + symbols_off + (struct.unpack_from("<I", data, off + imports_off + 4 * i)[0] >> 9))
               for i in range(count)]
    starts += off
    bound = set()
    for s in range(struct.unpack_from("<I", data, starts)[0]):
        seg = struct.unpack_from("<I", data, starts + 4 + 4 * s)[0]
        if not seg:
            continue
        seg += starts
        page_size, pointer_format, seg_offset = struct.unpack_from("<HHQ", data, seg + 4)
        if pointer_format != DYLD_CHAINED_PTR_ARM64E_KERNEL:
            fail(f"{path}: chained pointers of format {pointer_format}")
        page_count = struct.unpack_from("<H", data, seg + 20)[0]
        for p in range(page_count):
            start = struct.unpack_from("<H", data, seg + 22 + 2 * p)[0]
            if start == 0xFFFF:
                continue
            loc = base + seg_offset + p * page_size + start
            while True:
                raw = struct.unpack_from("<Q", data, loc)[0]
                if raw >> 62 & 1:
                    bound.add(imports[raw & 0xFFFF])
                step = raw >> 51 & 0x7FF
                if not step:
                    break
                loc += 4 * step
    return bound


def kext_symbols(path, arch):
    """The names the kext's boot linker binds, and the names it exports."""
    data = Path(path).read_bytes()
    base = thin(data, arch, path)
    undefined, defined, binds = set(), set(), None
    for cmd, at in load_commands(data, base):
        if cmd == LC_SYMTAB:
            symoff, nsyms, stroff = struct.unpack_from("<III", data, at + 8)
            for i in range(nsyms):
                strx, n_type = struct.unpack_from("<IB", data, base + symoff + 16 * i)
                if n_type & 0xE0 or not n_type & 0x01:  # a debugging entry, or not external
                    continue
                name = cstr(data, base + stroff + strx)
                if n_type & 0x0E == 0x00:
                    undefined.add(name)
                elif n_type & 0x0E == 0x0E:
                    defined.add(name)
        elif cmd == LC_DYLD_CHAINED_FIXUPS:
            binds = chained_binds(data, base, at, path)
    return (binds if arch == "arm64e" else undefined), defined


class Manifest:
    """What a kext tells Graft (graft/src/Manifest.h): the names it binds and the classes the
    kext derives from. `there` is false where the kext carries no manifest."""

    def __init__(self, path, arch):
        self.data = Path(path).read_bytes()
        self.there = False
        base = thin(self.data, arch, path)
        for cmd, at in load_commands(self.data, base):
            if cmd != LC_SEGMENT_64:
                continue
            for i in range(struct.unpack_from("<I", self.data, at + 64)[0]):
                section = at + 72 + 80 * i
                if self.data[section:section + 16].rstrip(b"\0") == b"__graft":
                    self._open(path, base + struct.unpack_from("<I", self.data, section + 48)[0])

    def _open(self, path, start):
        magic, self.version, _, size = struct.unpack_from("<4sIII", self.data, start)
        if magic != b"GRFT" or self.version not in (4, 5, 6, 7) or size != 136:
            fail(f"{path}: a manifest for Graft of version {self.version}, which this does not read")
        tables = struct.unpack_from("<28I", self.data, start + 16)
        self.start, self.there = start, True
        self.tables = dict(zip(("strings", "libraries", "imports", "candidates", "sites", "classes", "slots",
                                "vtables", "overrides", "segments", "fills", "selectors", "synth_overrides",
                                "synth_classes"), zip(tables[::2], tables[1::2])))

    def rows(self, table, fmt, first=0, count=None):
        at, there = self.tables[table]
        size = struct.calcsize(fmt)
        for i in range(first, first + (there if count is None else count)):
            yield struct.unpack_from(fmt, self.data, self.start + at + size * i)

    def name(self, offset):
        return cstr(self.data, self.start + self.tables["strings"][0] + offset)

    def libraries(self):
        return [self.name(row[0]) for row in self.rows("libraries", "<2I")]

    def imports(self):
        """Of each name Graft binds, the kext that is to define it and the names tried, in
        order. One with a stand-in of the kext's own, or a weak one, may be missing and is
        not listed, nor is one that no site refers to, which is not looked up."""
        libraries, imports = self.libraries(), list(self.rows("imports", "<IIIIQ"))
        for n in sorted({row[3] for row in self.rows("sites", "<QQqII")}):
            library, first, tried, flags, stand_in = imports[n]
            if not flags & 1 and stand_in == 2 ** 64 - 1:
                yield libraries[library], [self.name(row[0]) for row in
                                           self.rows("candidates", "<I", first, tried)]

    def classes(self):
        """Each class the kext derives from: its name, its library, its number of slots, the
        method each checked slot is to hold with the kext's own for a pure one, and the
        sibling's name. A class synthesized from the running one is not checked."""
        libraries = self.libraries()
        siblings = self.version >= 6  # an older manifest has neither siblings nor implementations
        synthesized = {row[2] for row in self.rows("synth_classes", "<Q8I")} if siblings else set()
        for row in self.rows("classes", "<8I" if siblings else "<7I"):
            if row[0] in synthesized:
                continue
            slots = [(each[0], self.name(each[1]), self.name(each[2]) if siblings and each[2] else None)
                     for each in self.rows("slots", "<3I" if siblings else "<2I", row[5], row[6])]
            yield self.name(row[0]), libraries[row[2]], row[4], slots, siblings and row[7] and self.name(row[7])


def method(name):
    """A method's name without its class, which an override in another class shares."""
    found = re.match(r"_?_ZN([KVrRO]*)(\d+)(.*)", name)
    return found and (found[1], found[3][int(found[2]):])


def wrong_slots(kc, manifest):
    """How many slots Graft checks for the kext, and a line for each that would refuse it."""
    where = [kc.entries.get(each, {}) for each in ["com.apple.kernel", *manifest.libraries()]]
    checked, wrong, everyone = 0, [], {}
    for name, library, length, slots, sibling in manifest.classes():
        holds = kc.slots(name, library)
        if holds is None or len(holds) != length:
            wrong.append(f"{name}: its table has {len(holds) if holds is not None else 'no'} slots, not {length}")
            continue
        beside = kc.slots(sibling) if sibling else None
        if sibling and beside is None:
            wrong.append(f"{name}: its sibling {sibling} is not there")
        if beside and not everyone:
            for names in kc.entries.values():
                for each, at in names.items():
                    everyone.setdefault(at, []).append(each)
        for index, wanted, own in slots:
            checked += 1
            if not any(names.get(wanted) == holds[index] for names in where):
                there = [each for names in where for each, at in names.items() if at == holds[index]]
                wrong.append(f"{name} slot {index}: {' '.join(demangle(there[:1])) or 'no name'}, "
                             f"not {demangle([wanted])[0]}")
            elif own and beside:
                there = everyone.get(beside[index], []) if index < len(beside) else []
                if method(own) not in [method(each) for each in there]:
                    wrong.append(f"{name} slot {index}: {sibling} has {' '.join(demangle(there[:1])) or 'no name'} "
                                 f"there, not {demangle([own])[0]}")
    return checked, wrong


def kexts(top):
    """(bundle, executable, MinKernel, MaxKernel) for each [[kext]] of SET's set.toml, in order."""
    manifest = top / "set.toml"
    if not manifest.is_file():
        fail(f"no set.toml in {top}")
    out, bundle, exe, since = [], None, None, None
    for line in manifest.read_text().splitlines():
        if m := re.match(r'BundlePath = "(.*)"$', line.strip()):
            bundle = m[1]
        elif (m := re.match(r'ExecutablePath = "(.*)"$', line.strip())) and bundle:
            exe = top / bundle / m[1]
        elif (m := re.match(r'MinKernel = "([\d.]*)"$', line.strip())) and exe:
            since = m[1]
        elif (m := re.match(r'MaxKernel = "([\d.]*)"$', line.strip())) and since is not None:
            out.append((bundle, exe, since, m[1]))
            bundle = exe = since = None
    return out


def numbers(version):
    return [int(n) for n in version.split(".") if n]


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True)
        return [f"{n}  ({d})" if d != n else n for n, d in zip(names, out.stdout.splitlines())]
    except (OSError, subprocess.CalledProcessError):
        return names


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    kc = Collection(argv[1])
    arch, version, entries = kc.arch, kc.version, kc.entries
    defined = set().union(*entries.values())
    print(f"kc-imports: {Path(argv[1]).name}: {arch}, {version}, {len(defined)} names")
    status = 0
    release = numbers(re.search(r"Version (\d+\.\d+\.\d+)", version)[1])
    for bundle, exe, since, until in kexts(Path(argv[2])):
        meant = numbers(since) <= release and not (until and numbers(until) < release)
        if not meant and arch != "arm64e":
            print(f"kc-imports: {bundle}: not given to this release, but from Darwin {since} "
                  + (f"to {until}" if until else "on"))
            continue
        imports, exports = kext_symbols(exe, arch)
        missing = sorted(imports - defined)
        if missing:
            status = 1
            print(f"kc-imports: {bundle}: {len(missing)} of its {len(imports)} imports neither the collection "
                  "nor a kext before it defines:", file=sys.stderr)
            for line in demangle(missing):
                print(f"  {line}", file=sys.stderr)
        else:
            print(f"kc-imports: {bundle}: all {len(imports)} imports resolve")
        manifest = Manifest(exe, arch)
        bound = list(manifest.imports()) if manifest.there else []
        elsewhere = {library for library, _ in bound} - set(entries)
        if elsewhere:  # an x86-64 guest's IOGraphics, for one, is in its System collection
            print(f"kc-imports: {bundle}: not looked up, as this collection lacks them: Graft's names in "
                  + ", ".join(sorted(elsewhere)))
            bound = [each for each in bound if each[0] not in elsewhere]
        lacking = {tried[0]: library for library, tried in bound
                   if not any(each in entries.get(library, ()) for each in tried)}
        if not meant and (lacking or wrong_slots(kc, manifest)[1]):
            print(f"kc-imports: {bundle}: Graft will keep it off this release, as it is for Darwin {since} "
                  + (f"to {until}" if until else "on"))
            defined |= exports
            continue
        if lacking:
            status = 1
            print(f"kc-imports: {bundle}: Graft will refuse it: {len(lacking)} of the {len(bound)} names it binds are "
                  "not where they are to be:", file=sys.stderr)
            for each, line in zip(sorted(lacking), demangle(sorted(lacking))):
                print(f"  {lacking[each]}: {line}", file=sys.stderr)
        elif bound:
            print(f"kc-imports: {bundle}: all {len(bound)} names Graft binds are there")
        # The classes of a kext that is not in this collection cannot be looked at.
        checked, wrong = wrong_slots(kc, manifest) if manifest.there and not elsewhere else (0, [])
        if wrong:
            status = 1
            print(f"kc-imports: {bundle}: Graft will refuse it: {len(wrong)} of the {checked} slots it checks:",
                  file=sys.stderr)
            for line in wrong:
                print(f"  {line}", file=sys.stderr)
        elif checked:
            print(f"kc-imports: {bundle}: all {checked} slots Graft checks hold their methods")
        defined |= exports
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv))
