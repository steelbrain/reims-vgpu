#!/usr/bin/env python3
"""Hold the names of macOS's that the bundle and the kexts use to the releases that have them.

    guest-names.py list SET...                   the bundles' names, for bundle/tools/names_probe.m
    guest-names.py kernel KC... -- SET...        the kexts' names that a guest's kernel collections
                                                 have (its Boot and its System one)
    guest-names.py record RECORD PRINTED... -- SET...
                                                 RECORD: PRINTED is what names_probe and `kernel`
                                                 printed for one release, in one file
    guest-names.py check RECORD SOURCES SET...   part of `make test`

SET is a set of kexts (prebuilt, prebuilt-arm64e), whose RgfxGate carries the bundle, or the
bundle's executable alone. The bundle's names are those it imports from macOS's libraries, but for
the weak ones, and the selectors it sends that no class of its own has. The SDK it is built with is the newest release's, and the bundle is loaded by macOS 11
too: an import that a release lacks keeps the whole bundle from loading there, and a selector that
it lacks ends the process that sends it. A kext's are those that OpenCore or Ambrosia binds as it
starts, and those that Graft does: a kernel that lacks one keeps the kext out. None of this shows
in a build, nor in a boot of another release.

RECORD has one line for each name, "sym NAME" or "sel NAME" of the bundle's, "kc NAME" of a
kext's, or "graft LIBRARY NAME" of those Graft binds (the names it tries joined by "|"), with the
releases that lack it after a "-", of those its "releases" line lists: a macOS version and its
Darwin one, "11.7.11/20.6.0", an arm64 one's after "arm64:". Those of its "kernels" line were asked
for the kexts' names alone. A binary is held to the releases of its own architecture, and a kext to
those between its MinKernel and MaxKernel. The check fails on a name that RECORD has not, which no
release was asked for, and on an import that a release lacks. A selector that one lacks is sent only once the receiver was asked for it: the check
fails where the bundle's sources, in SOURCES, ask no object with respondsToSelector: or
instancesRespondToSelector:, unless RECORD says after a "#" what else keeps it from being sent."""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MAGIC = b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"


def collections():
    """tools/kc-imports.py, which reads kernel collections and what a kext takes from them."""
    spec = importlib.util.spec_from_file_location("kc_imports", Path(__file__).with_name("kc-imports.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fail(message):
    raise SystemExit(f"guest-names: {message}")


def run(*args):
    done = subprocess.run(args, capture_output=True, text=True)
    if done.returncode:
        fail(f"{' '.join(args)}: {done.stderr.strip()}")
    return done.stdout.splitlines()


class Names:
    """What the bundle in `path` uses: its libraries and, by its architectures, its imports and
    selectors."""

    def __init__(self, path):
        data = Path(path).read_bytes()
        # Past a kext's own start, the first Mach-O is the bundle it carries.
        kext = data[12:16] == b"\x0b\0\0\0"
        with tempfile.TemporaryDirectory(prefix="guest-names.") as scratch:
            at = min((i for i in (data.find(m, 1) for m in MAGIC) if i > 0), default=0) if kext else 0
            if kext and not at:
                fail(f"{path} carries no bundle")
            binary = os.path.join(scratch, "bundle")
            Path(binary).write_bytes(data[at:])
            self.libraries, self.names = set(), {}
            for arch in run("lipo", "-archs", binary)[0].split():
                self._read(binary, arch, self.names.setdefault(arch.removesuffix("e"), set()))

    def _read(self, binary, arch, names):
        for line in run("otool", "-arch", arch, "-L", binary)[1:]:
            self.libraries.add(line.split()[0])
        for line in run("nm", "-arch", arch, "-m", "-u", binary):
            found = re.search(r"\(undefined\) external (\S+)", line)
            if found and found[1] != "dyld_stub_binder":  # dyld's own, bound by no lookup
                names.add(f"sym {found[1]}")
        own = set()
        for line in run("xcrun", "dyld_info", "-arch", arch, "-objc", binary):
            if found := re.search(r"[-+]\[\S+ (\S+)\]", line):
                own.add(found[1])
        listed = run("otool", "-arch", arch, "-v", "-s", "__TEXT", "__objc_methname", binary)
        text = {int(at, 16): name for at, _, name in (line.partition("  ") for line in listed[2:])}
        sent = 0
        for line in run("xcrun", "dyld_info", "-arch", arch, "-fixups", binary):
            if found := re.search(r"__objc_selrefs\s+\S+\s+rebase\s+0x(\w+)", line):
                sent += 1
                name = text[int(found[1], 16)]
                if name not in own:
                    names.add(f"sel {name}")
        if not sent:
            fail(f"no selector found of {arch}: dyld_info's listing is not the form this reads")


def bundle_of(top):
    """The file that has the bundle of `top`, a set, or the bundle itself."""
    return Path(top) / "RgfxGate.kext/Contents/MacOS/RgfxGate" if os.path.isdir(top) else Path(top)


def used(tops):
    """The libraries and the names, of every architecture, that the bundles of `tops` use."""
    each = [Names(bundle_of(top)) for top in tops]
    return (set().union(*(names.libraries for names in each)),
            set().union(*(names for one in each for names in one.names.values())))


class Kext:
    """A kext of the set `top`: the names it takes from the kernel, and the Darwin versions it is
    for."""

    def __init__(self, reader, arch, entry, before):
        bundle, exe, self.since, self.until = entry
        self.name, self.arch = f"{bundle} ({arch})", arch
        imports, self.exports = reader.kext_symbols(exe, arch)
        self.bound = {f"kc {name}" for name in imports - before}
        manifest = reader.Manifest(exe, arch)
        self.graft = {f"graft {library} {'|'.join(tried)}"
                      for library, tried in (manifest.imports() if manifest.there else [])}

    def takes(self, darwin):
        """The names it has to find on Darwin `darwin`. Ambrosia gives an arm64 guest every kext
        of the set, and Graft then refuses one that is not for its release."""
        version = [int(n) for n in darwin.split(".")]
        limits = [[int(n) for n in v.split(".") if n] for v in (self.since, self.until)]
        meant = limits[0] <= version and not (limits[1] and limits[1] < version)
        return (self.bound if meant or self.arch == "arm64e" else set()) | (self.graft if meant else set())


def kexts(top):
    if not os.path.isdir(top):
        return []
    reader, out, exports = collections(), [], set()
    entries = reader.kexts(Path(top))
    arch = "arm64e" if b"arm64" in reader_archs(entries[0][1]) else "x86_64"
    for entry in entries:
        out.append(Kext(reader, arch, entry, exports))
        exports |= out[-1].exports
    return out


def reader_archs(exe):
    return subprocess.run(["file", "-b", exe], capture_output=True).stdout


def kernel(paths, tops):
    """The names of the kexts of `tops` that the collections at `paths`, one release's, have."""
    reader, entries = collections(), {}
    for path in paths:
        for library, names in reader.Collection(path).entries.items():
            entries.setdefault(library, set()).update(names)
    everything = set().union(*entries.values())
    for name in sorted(set().union(*(kext.bound | kext.graft for top in tops for kext in kexts(top)))):
        kind, *of = name.split(" ")
        there = (of[0] in everything if kind == "kc" else
                 any(each in entries.get(of[0], ()) for each in of[1].split("|")))
        if there:
            print(name)


def read(path):
    """RECORD: its releases, those asked for the kexts' names alone, and by its name each line's
    releases without it and its reason."""
    releases, kernels, out = [], [], {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        line, _, why = line.partition(" # ")
        name, _, lacking = line.partition(" - ")
        if name.startswith("releases "):
            releases = name.split()[1:]
        elif name.startswith("kernels "):
            kernels = name.split()[1:]
        elif re.fullmatch(r"(sym|sel|kc|graft \S+) \S+", name) and set(lacking.split()) <= {*releases, *kernels}:
            out[name] = lacking.split(), why.strip()
        else:
            fail(f"{path}:{n}: {line!r} is not a line of this record")
    return releases, kernels, out


def order_of(release):
    return release.startswith("arm64:"), [int(n) for n in re.split(r"[./]", release.split(":")[-1])]


def record(path, printed, tops):
    head, known = [], {}
    if os.path.exists(path):
        known = read(path)[2]
        text = Path(path).read_text().splitlines()
        head = text[:next((i for i, line in enumerate(text) if not line.startswith("#")), len(text))]
    there = {}
    for each in printed:
        lines = Path(each).read_text().splitlines()
        if not lines or not lines[0].startswith("release "):
            fail(f"{each} is not what names_probe prints")
        there[lines[0].removeprefix("release ")] = set(lines[1:])
    order = sorted(there, key=order_of)
    kernels = [release for release in order if not any(n.startswith("sym ") for n in there[release])]
    out = [*head, " ".join(["releases", *(release for release in order if release not in kernels)])]
    if kernels:
        out.append(" ".join(["kernels", *kernels]))
    names = used(tops)[1].union(*(kext.bound | kext.graft for top in tops for kext in kexts(top)))
    for name in sorted(names):
        asked = [r for r in order if r not in kernels or name.startswith(("kc ", "graft "))]
        lacking = [release for release in asked if name not in there[release]]
        why = known.get(name, ((), ""))[1]
        out.append(name + (" - " + " ".join(lacking) if lacking else "") + (f" # {why}" if why else ""))
    Path(path).write_text("\n".join(out) + "\n")


def check(path, sources, tops):
    releases, kernels, known = read(path)
    text = "".join(p.read_text() for p in sorted(Path(sources).iterdir())
                   if p.suffix in (".h", ".mm") and p.name[:2] != "._")
    asked = {f"sel {name}" for name in re.findall(r"espond(?:s|)ToSelector:\s*@selector\(([\w:]+)\)", text)}
    wrong, held = [], 0

    def look(who, name, on, lacks, guarded=False):
        nonlocal held
        held += 1
        lacking, why = known.get(name, (None, ""))
        if lacking is None:
            wrong.append(f"{who}: {name}: not in {path}: no release was asked for it "
                         "(docs/development.md, \"The names of macOS's\")")
        elif lacking := [release for release in lacking if release in on]:
            if not (guarded or why and name.startswith("sel ")):
                wrong.append(f"{who}: {name}: {', '.join(lacking)} lacks it: {lacks}")

    for top in tops:
        for arch, names in Names(bundle_of(top)).names.items():
            on = [r for r in releases if r.startswith("arm64:") == (arch == "arm64")]
            for name in sorted(names):
                if name.startswith("sym "):
                    look(f"{top}'s bundle", name, on, "the bundle would not load there. Import it "
                         "weakly, and look before it is used")
                else:
                    look(f"{top}'s bundle", name, on, "ask the receiver for it first",
                         name in asked)
        for kext in kexts(top):
            for name in sorted(kext.bound | kext.graft):
                on = [r for r in releases + kernels if r.startswith("arm64:") == (kext.arch == "arm64e")
                      and name in kext.takes(r.split("/")[1])]
                look(f"{top}/{kext.name}", name, on, "that kernel would keep the kext out")
    for line in dict.fromkeys(wrong):
        print(f"guest-names: {line}", file=sys.stderr)
    if not wrong:
        print(f"guest-names: all {held} uses of macOS's names are held to {len(releases + kernels)} releases")
    return bool(wrong)


def main(argv):
    if len(argv) > 2 and argv[1] == "list":
        libraries, names = used(argv[2:])
        # What presents a drawable has loaded its class's framework, which the bundle does not link.
        libraries.add("/System/Library/Frameworks/QuartzCore.framework/QuartzCore")
        print("\n".join([f"lib {library}" for library in sorted(libraries)] + sorted(names)))
    elif len(argv) > 4 and argv[1] == "kernel" and "--" in argv:
        kernel(argv[2:argv.index("--")], argv[argv.index("--") + 1:])
    elif len(argv) > 5 and argv[1] == "record" and "--" in argv:
        printed = argv.index("--")
        record(argv[2], argv[3:printed], argv[printed + 1:])
    elif len(argv) > 4 and argv[1] == "check":
        return check(argv[2], argv[3], argv[4:])
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
