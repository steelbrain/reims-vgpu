#!/usr/bin/env python3
"""Stage/check the SDK-only Graft set and its source/output hashes.

    python3 -I -B guest/tools/prebuilt.py stage OUT WORK
    python3 -I -B guest/tools/prebuilt.py stage-arm64e OUT WORK
    python3 -I -B guest/tools/prebuilt.py record OUT
    python3 -I -B guest/tools/prebuilt.py check [DIR]

The x86-64 set (stage, guest/prebuilt) includes the vendored Graft build, dormant
ReimsGraphics, RgfxGate and the dormant builds of ReimsWlan, two a macOS release,
one of them with AWDL. The arm64e set (stage-arm64e,
guest/prebuilt-arm64e) is the vendored arm64e Graft build, dormant ReimsGraphics,
RgfxGate and four dormant builds of ReimsWlan, one of them with AWDL, for the arm64
guests Ambrosia boots.
No kernel-range gate, KDK, loader, shim or downloaded build input is used.
check also verifies guest/graft against the record Graft's tools/vendor.py
wrote beside it. stage and check both fail a set where a kext leaves one of our
own symbols undefined that no kext before it in the set defines on every
release it is given to, and an x86-64 set where a kext imports a name weakly.
"""

import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PREBUILT = ROOT / "guest/prebuilt"
RECORD = "sources.toml"
GRAFT = ROOT / "guest/graft"
GRAFT_RECORD = "source.toml"
MANIFEST = "set.toml"
FORMAT = 1
# The Darwin releases OpenCore injects the set on: those whose row of the x86-64 matrix
# passes in full, from macOS 11 (Darwin 20). Graft decides from what the running system has,
# never from a version; this bound keeps the set off releases where the display or Metal is
# not ready, and a release joins in its own commit once its row passes.
MIN_KERNEL, MAX_KERNEL = "20.0.0", ""
EVERY = (MIN_KERNEL, MAX_KERNEL)
# The Wi-Fi kexts each declare one macOS's Wi-Fi classes: 26's (Darwin 25), and those of the last
# versions of 15 to 11. So each release is given its own, and a second, with AWDL, right before the
# plain one: Graft binds them in this order, and where it refuses the one with AWDL the plain one
# takes the device. Of their releases they take the builds they know and leave any other as it is
# (guest/wlan/src/RwlnBuild.hpp).
WLAN_26, WLAN_15 = ("25.0.0", MAX_KERNEL), ("24.6.0", "24.99.99")
WLAN_14 = ("23.6.0", "23.99.99")
WLAN_13, WLAN_12 = ("22.6.0", "22.99.99"), ("21.6.0", "21.99.99")
WLAN_11 = ("20.6.0", "20.99.99")
# Each kext below the work directory, its comment, and the releases it is given to.
SET = (
    ("Graft.kext", "Binds and routes the owned guest kexts", EVERY),
    ("kext/ReimsGraphics.kext", "The reims-graphics display, accelerator and device control", EVERY),
    ("rgfxgate/RgfxGate.kext", "Installs the reims-graphics Metal bundle and admits it", EVERY),
    ("wlan/awdl/ReimsWlanAwdl.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, with AWDL", WLAN_26),
    ("wlan/ReimsWlan.kext", "The Wi-Fi adapter on QEMU's reims-wlan device", WLAN_26),
    ("wlan/15/awdl/ReimsWlan15Awdl.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 15, with AWDL", WLAN_15),
    ("wlan/15/ReimsWlan15.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 15", WLAN_15),
    ("wlan/14/awdl/ReimsWlan14Awdl.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 14, with AWDL", WLAN_14),
    ("wlan/14/ReimsWlan14.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 14", WLAN_14),
    ("wlan/13/awdl/ReimsWlan13Awdl.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 13, with AWDL", WLAN_13),
    ("wlan/13/ReimsWlan13.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 13", WLAN_13),
    ("wlan/12/awdl/ReimsWlan12Awdl.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 12, with AWDL", WLAN_12),
    ("wlan/12/ReimsWlan12.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 12", WLAN_12),
    ("wlan/11/awdl/ReimsWlan11Awdl.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 11, with AWDL", WLAN_11),
    ("wlan/11/ReimsWlan11.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 11", WLAN_11),
)
# The arm64e set, for the arm64 guests Ambrosia boots: from macOS 14 (Darwin 23). arm64 macOS 11
# to 13 are not supported for now: 13.6 offers the device no MSI, and the kexts have no INTx
# path. Ambrosia's config bundle places these kexts, each on every release: its Kernel > Add has no
# kernel bounds. So the releases of a kext here are those Graft is to take it on, and its imports must
# resolve on all (kc-imports.py checks both). ReimsWlan is for macOS 26.6 (Darwin 25.6.0),
# ReimsWlan27 for 27.3 (Darwin 27.3.0), ReimsWlan15 for 15.6 (Darwin 24.6.0) and ReimsWlan14 for 14.6
# (Darwin 23.6.0): others, 26.0 among them, have other Wi-Fi classes than they declare. 26.6 has a
# second with AWDL, right before the plain one, as on x86-64.
MIN_KERNEL_ARM64E = "23.0.0"
EVERY_ARM64E = (MIN_KERNEL_ARM64E, MAX_KERNEL)
WLAN_26_ARM64E, WLAN_15_ARM64E = ("25.6.0", "25.6.99"), ("24.6.0", "24.6.99")
WLAN_27_ARM64E, WLAN_14_ARM64E = ("27.3.0", "27.3.99"), ("23.6.0", "23.6.99")
SET_ARM64E = (
    ("Graft-arm64e.kext", "Binds and routes the owned guest kexts", EVERY_ARM64E),
    ("kext/ReimsGraphics.kext", "The reims-graphics display and accelerator", EVERY_ARM64E),
    ("rgfxgate/RgfxGate.kext", "Installs the reims-graphics Metal bundle and admits it", EVERY_ARM64E),
    ("wlan/awdl/ReimsWlanAwdl.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, with AWDL", WLAN_26_ARM64E),
    ("wlan/ReimsWlan.kext", "The Wi-Fi adapter on QEMU's reims-wlan device", WLAN_26_ARM64E),
    ("wlan/27/ReimsWlan27.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 27", WLAN_27_ARM64E),
    ("wlan/15/ReimsWlan15.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 15", WLAN_15_ARM64E),
    ("wlan/14/ReimsWlan14.kext", "The Wi-Fi adapter on QEMU's reims-wlan device, for macOS 14", WLAN_14_ARM64E),
)
# The kexts Graft binds, and the libraries of the System kernel collection each names in its
# sources, which staging takes out: OpenCore links a kext against the Boot collection alone.
WLAN_LIBRARIES = {"com.apple.iokit.IO80211Family", "com.apple.iokit.IOSkywalkFamily",
                  "com.apple.driver.corecapture", "com.apple.iokit.IONetworkingFamily"}
WLAN_OLDER_LIBRARIES = {"com.apple.iokit.IO80211FamilyLegacy", "com.apple.iokit.IONetworkingFamily"}
WLAN_11_LIBRARIES = {"com.apple.iokit.IO80211Family", "com.apple.iokit.IONetworkingFamily"}
DORMANT = {
    "ReimsGraphics.kext": {"com.apple.iokit.IOGraphicsFamily", "com.apple.AppleGraphicsDeviceControl"},
    "ReimsWlan.kext": WLAN_LIBRARIES,
    "ReimsWlanAwdl.kext": WLAN_LIBRARIES,
    "ReimsWlan27.kext": WLAN_LIBRARIES,
    "ReimsWlan15.kext": WLAN_LIBRARIES,
    "ReimsWlan15Awdl.kext": WLAN_LIBRARIES,
    "ReimsWlan14.kext": WLAN_LIBRARIES,
    "ReimsWlan14Awdl.kext": WLAN_LIBRARIES,
    "ReimsWlan13.kext": WLAN_OLDER_LIBRARIES,
    "ReimsWlan13Awdl.kext": WLAN_OLDER_LIBRARIES,
    "ReimsWlan12.kext": WLAN_OLDER_LIBRARIES,
    "ReimsWlan12Awdl.kext": WLAN_OLDER_LIBRARIES,
    "ReimsWlan11.kext": WLAN_11_LIBRARIES,
    "ReimsWlan11Awdl.kext": WLAN_11_LIBRARIES,
}
HEADER = (
    "# The kexts an x86-64 macOS guest's OpenCore image injects for the reims-graphics",
    "# device: one [[kext]] per Kernel > Add entry, in order, each the bundle",
)
HEADER_ARM64E = (
    "# The kexts an arm64 macOS guest's Ambrosia config places for the reims-graphics",
    "# device: one [[kext]] per Kernel > Add entry, in order, each the bundle",
)
# What a set is built from, below the repository's root: what each part's
# build reads (guest/kext, guest/bundle, guest/rgfxgate, guest/wlan, guest/graft and the
# wire headers), and the files that build and stage it. A part's tests.mk, the
# rules of its tests and tools, builds nothing of the set and is not among them.
INPUTS = (
    "crates/reims-vgpu-graphics/include",
    "guest/Makefile",
    "guest/tools/prebuilt.py",
    "guest/kext/Makefile", "guest/kext/src",
    "guest/bundle/Makefile", "guest/bundle/Info.plist", "guest/bundle/src",
    "guest/rgfxgate/Makefile", "guest/rgfxgate/Info.plist", "guest/rgfxgate/src",
    "guest/rgfxgate/tools",
    "crates/reims-vgpu-wireless/include", "guest/wlan/Makefile", "guest/wlan/src",
    "guest/graft",
)
IGNORED = (".DS_Store", "__pycache__")
# Our own names: a symbol with one of these in it is the set's own code, which a kext of the set
# defines, never the kernel or Apple's kexts. A boot linker (OpenCore's for an x86-64 guest,
# Ambrosia's for an arm64 one) resolves a kext's undefined symbols against the kernel and the
# kexts linked before it, so one of ours that no kext before it defines leaves the kext
# unlinkable and the guest unbootable: an arm64e ReimsGraphics that called a member compiled for
# x86-64 alone stopped Ambrosia before the kernel ("boot failed: NoSymbol").
OWN_NAMES = re.compile(r"ReimsGraphics|Rgfx|rgfx|RGFX|ReimsWlan|Rwln|rwln|Graft|graft")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plist(kext):
    return plistlib.loads((kext / "Contents/Info.plist").read_bytes())


def files_under(top):
    """Every file below `top`, relative to it, sorted; Finder's and Python's
    litter left out."""
    out = []
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED)
        for name in filenames:
            if name not in IGNORED:
                out.append(Path(dirpath, name).relative_to(top).as_posix())
    return sorted(out)


def sources():
    """{path: sha256} of the set's inputs' files that git tracks or would add (their
    contents in the work tree); every file below them where git cannot list
    them."""
    try:
        listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others",
                                 "--exclude-standard", "--", *INPUTS],
                                capture_output=True, check=True).stdout.decode().split("\0")
        paths = sorted(p for p in listed if p)
    except (OSError, subprocess.CalledProcessError):
        paths = []
        for top in INPUTS:
            if (ROOT / top).is_file():
                paths.append(top)
            else:
                paths += [f"{top}/{p}" for p in files_under(ROOT / top)]
        paths.sort()
    # A tracked file deleted in the work tree is gone.
    return {p: sha256(ROOT / p) for p in paths if (ROOT / p).is_file()}


def quote(text):
    if not re.fullmatch(r"[ -~]*", text):
        raise SystemExit(f"prebuilt: {text!r} is not printable ASCII")
    return json.dumps(text)


def stage(out, work, arch="x86_64"):
    arm64e = arch == "arm64e"
    members, header = (SET_ARM64E, HEADER_ARM64E) if arm64e else (SET, HEADER)
    min_kernel = MIN_KERNEL_ARM64E if arm64e else MIN_KERNEL
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    kexts = [(work / src, comment, given) for src, comment, given in members]
    infos = {}
    for kext, _, _ in kexts:
        info = plist(kext)
        exe = kext / "Contents/MacOS" / info["CFBundleExecutable"]
        if not exe.is_file():
            raise SystemExit(f"prebuilt: {kext} has no executable {exe.name}")
        infos[kext.name] = info
    # Graft's staging keeps the personalities, each gated on its provider by the property Graft
    # sets, once it has bound the kext, on each nub a personality's provider matching matches, so
    # none is even constructed before that.
    for name, libraries in DORMANT.items():
        if name not in infos:
            continue
        personalities = infos[name].get("IOKitPersonalities", {})
        gate = {f"{infos[name]['CFBundleIdentifier']}.graft-bound": True}
        if not personalities or any(p.get("IOPropertyMatch") != gate for p in personalities.values()):
            raise SystemExit(f"prebuilt: dormant {name} has a personality without Graft's gate")
        if libraries & set(infos[name].get("OSBundleLibraries", {})):
            raise SystemExit(f"prebuilt: dormant {name} still names System-KC dependencies")
    graft = "Graft-arm64e.kext" if arm64e else "Graft.kext"
    if sha256(work / graft / "Contents/MacOS/Graft") != sha256(GRAFT / graft / "Contents/MacOS/Graft"):
        raise SystemExit(f"prebuilt: {graft} differs from the vendored build")
    for kext, _, _ in kexts:
        exe = kext / "Contents/MacOS" / infos[kext.name]["CFBundleExecutable"]
        if arch not in tool("lipo", "-archs", str(exe)).split():
            raise SystemExit(f"prebuilt: {kext.name} has no {arch} slice")
    unlinkable = import_errors(
        [(k.name, k / "Contents/MacOS" / infos[k.name]["CFBundleExecutable"], given) for k, _, given in kexts],
        arch)
    if unlinkable:
        raise SystemExit("\n".join(f"prebuilt: {e}" for e in unlinkable))
    # Each kext after those of the set it names.
    ids = [infos[k.name]["CFBundleIdentifier"] for k, _, _ in kexts]
    for i, (kext, _, _) in enumerate(kexts):
        later = set(infos[kext.name].get("OSBundleLibraries", {})) & set(ids[i:])
        if later:
            raise SystemExit(f"prebuilt: {kext.name} names {sorted(later)}, which come at or after it")
    target = "prebuilt-arm64e" if arm64e else "prebuilt"
    lines = [
        *header,
        f"# beside this file named by BundlePath. Written by `make -C guest {target}`; do not edit.",
        f"# The keys are OpenCore's, but sha256, the SHA-256 of the entry's executable.",
        f"format = {FORMAT}",
        f"MinKernel = {quote(min_kernel)}",
        f"MaxKernel = {quote(MAX_KERNEL)}",
    ]
    for kext, comment, (since, until) in kexts:
        exe = infos[kext.name]["CFBundleExecutable"]
        shutil.copytree(kext, out / kext.name, ignore=shutil.ignore_patterns(*IGNORED))
        lines += [
            "",
            "[[kext]]",
            f"BundlePath = {quote(kext.name)}",
            f"ExecutablePath = {quote('Contents/MacOS/' + exe)}",
            f"PlistPath = {quote('Contents/Info.plist')}",
            f"Arch = {quote(arch)}",
            f"MinKernel = {quote(since)}",
            f"MaxKernel = {quote(until)}",
            f"Comment = {quote(comment)}",
            f"sha256 = {quote(sha256(kext / 'Contents/MacOS' / exe))}",
        ]
    (out / MANIFEST).write_text("\n".join(lines) + "\n")
    print(f"prebuilt: {out}: {', '.join(k.name for k, _, _ in kexts)}")


def macho_symbols(exe, arch):
    """The external symbols the Mach-O at `exe` (its `arch` slice, where it is fat) leaves
    undefined, those of them it references weakly, and those it defines: three sets of names,
    from its LC_SYMTAB."""
    data = Path(exe).read_bytes()
    base = 0
    if int.from_bytes(data[:4], "big") == 0xCAFEBABE:
        cputype = {"x86_64": 0x01000007, "arm64e": 0x0100000C}[arch]
        for i in range(int.from_bytes(data[4:8], "big")):
            entry = data[8 + 20 * i: 28 + 20 * i]
            if int.from_bytes(entry[:4], "big") == cputype:
                base = int.from_bytes(entry[8:12], "big")
                break
        else:
            raise SystemExit(f"prebuilt: {exe} has no {arch} slice")
    if int.from_bytes(data[base:base + 4], "little") != 0xFEEDFACF:
        raise SystemExit(f"prebuilt: {exe} is not a 64-bit Mach-O")
    ncmds = int.from_bytes(data[base + 16:base + 20], "little")
    at, undefined, weak, defined = base + 32, set(), set(), set()
    for _ in range(ncmds):
        cmd, size = (int.from_bytes(data[at + k:at + k + 4], "little") for k in (0, 4))
        if cmd == 0x2:  # LC_SYMTAB
            symoff, nsyms, stroff = (int.from_bytes(data[at + k:at + k + 4], "little")
                                     for k in (8, 12, 16))
            for i in range(nsyms):
                entry = base + symoff + 16 * i
                strx = int.from_bytes(data[entry:entry + 4], "little")
                n_type = data[entry + 4]
                start = base + stroff + strx
                name = data[start:data.index(b"\0", start)].decode()
                if n_type & 0xE0 or not n_type & 0x01:  # a debugging entry, or not external
                    continue
                if n_type & 0x0E == 0x00:  # N_UNDF
                    undefined.add(name)
                    if int.from_bytes(data[entry + 6:entry + 8], "little") & 0x40:  # N_WEAK_REF
                        weak.add(name)
                elif n_type & 0x0E == 0x0E:  # N_SECT
                    defined.add(name)
        at += size
    return undefined, weak, defined


def within(inner, outer):
    """Whether every release of the range `inner`, (MinKernel, MaxKernel), is one of `outer`'s."""
    def bounds(given):
        low, high = (tuple(int(n) for n in v.split(".") if n) for v in given)
        return low, high or (float("inf"),)
    (low, high), (outer_low, outer_high) = bounds(inner), bounds(outer)
    return outer_low <= low and high <= outer_high


def import_errors(kexts, arch):
    """Errors for the imports of `kexts`, (name, executable, the releases it is given to) in the
    set's order, that keep a guest from booting well: each of our own symbols (OWN_NAMES) a kext
    leaves undefined where no kext before it that is given to each of its releases defines it, and on
    x86-64 each name a kext imports weakly. Where the kernel lacks such a name OpenCore's linker
    binds it to 0, which the kernel then rebases by the collection's slide, so the kext reads a
    nonzero word it cannot tell from a definition and calls it (docs/lessons.md). A name some release
    lacks is bound through Graft (guest/kext/src/graft.json, `imports`), whose staging leaves no
    undefined symbol of it."""
    errors, before = [], []
    for name, exe, given in kexts:
        undefined, weak, exported = macho_symbols(exe, arch)
        defined = set().union(*(names for names, theirs in before if within(given, theirs)))
        errors += [f"{name} leaves {symbol} undefined, and no kext before it in the set defines it"
                   for symbol in sorted(undefined) if OWN_NAMES.search(symbol) and symbol not in defined]
        if arch == "x86_64":
            errors += [f"{name} imports {symbol} weakly, which OpenCore cannot bind absent"
                       for symbol in sorted(weak)]
        before.append((exported, given))
    return errors


def tool(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def record(out):
    lines = [
        "# What the kexts beside this file were built from: written by `make -C guest prebuilt`,",
        "# and checked by `make -C guest prebuilt-check` and `cargo xtask check`, which fail",
        "# when a source or an output differs from its SHA-256 here (guest/tools/prebuilt.py).",
        "# [built] records the local toolchain; every input is in the tree.",
        "[built]",
        f"xcode = {quote(' '.join(tool('xcodebuild', '-version').split()))}",
        f"sdk = {quote(Path(tool('xcrun', '--sdk', 'macosx', '--show-sdk-path')).name)}",
        f"clang = {quote(tool('xcrun', 'clang', '--version').splitlines()[0])}",
        "",
        "[sources]",
        *(f"{quote(p)} = {quote(h)}" for p, h in sources().items()),
        "",
        "[outputs]",
        *(f"{quote(p)} = {quote(sha256(out / p))}" for p in files_under(out) if p != RECORD),
    ]
    (out / RECORD).write_text("\n".join(lines) + "\n")
    print(f"prebuilt: {out / RECORD}")


def read_record(path, top_level=False):
    """A record's tables: {section: {key: value}}. Its own subset of TOML:
    `[section]` headers, and `key = "value"` lines whose key is bare or a
    string. With top_level, lines before the first header are table ""."""
    tables, section = {}, ({} if top_level else None)
    if top_level:
        tables[""] = section
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if m := re.fullmatch(r"\[(\w+)\]", line):
            section = tables.setdefault(m[1], {})
        elif (m := re.fullmatch(r'(\w+|"(?:[^"\\]|\\.)*") = ("(?:[^"\\]|\\.)*")', line)) and section is not None:
            section[json.loads(m[1]) if m[1].startswith('"') else m[1]] = json.loads(m[2])
        else:
            raise SystemExit(f"prebuilt: {path}:{n}: not a line of the record")
    return tables


def check_graft():
    """Errors where guest/graft differs from the record of the Graft commit
    it was copied from."""
    path = GRAFT / GRAFT_RECORD
    if not path.is_file():
        return [f"no guest/graft/{GRAFT_RECORD}: copy Graft with its tools/vendor.py"]
    tables = read_record(path, top_level=True)
    if not re.fullmatch(r"[0-9a-f]{40}", tables.get("", {}).get("commit", "")):
        return [f"guest/graft/{GRAFT_RECORD}: records no Graft commit"]
    want, present = tables.get("files", {}), set(files_under(GRAFT)) - {GRAFT_RECORD}
    errors = [f"guest/graft/{p}: missing" for p in sorted(want.keys() - present)]
    errors += [f"guest/graft/{p}: not the file Graft's record names" for p in sorted(want.keys() & present)
               if sha256(GRAFT / p) != want[p]]
    errors += [f"guest/graft/{p}: not in Graft's record" for p in sorted(present - want.keys())]
    if not want:
        errors.append(f"guest/graft/{GRAFT_RECORD}: records no files")
    return errors


def check(top):
    path = top / RECORD
    rel = top.relative_to(ROOT) if top.is_relative_to(ROOT) else top
    if not path.is_file():
        print(f"prebuilt: no {rel / RECORD}", file=sys.stderr)
        return 1
    tables = read_record(path)
    errors = check_graft()
    arm64e = top.name.endswith("arm64e")
    want, have = tables.get("sources", {}), sources()
    errors += [f"source changed since the set was built: {p}" for p in sorted(want.keys() & have.keys())
               if want[p] != have[p]]
    errors += [f"source added since the set was built: {p}" for p in sorted(have.keys() - want.keys())]
    errors += [f"source gone since the set was built: {p}" for p in sorted(want.keys() - have.keys())]
    outputs, present = tables.get("outputs", {}), set(files_under(top)) - {RECORD}
    for p in sorted(outputs):
        if p not in present:
            errors.append(f"{rel}/{p}: missing")
        elif sha256(top / p) != outputs[p]:
            errors.append(f"{rel}/{p}: not the file the set was built as")
    errors += [f"{rel}/{p}: not part of the built set" for p in sorted(present - outputs.keys())]
    kexts = []
    for src, _, given in SET_ARM64E if arm64e else SET:
        kext = top / Path(src).name
        if (kext / "Contents/Info.plist").is_file():
            exe = kext / "Contents/MacOS" / plist(kext)["CFBundleExecutable"]
            if exe.is_file():
                kexts.append((kext.name, exe, given))
    errors += import_errors(kexts, "arm64e" if arm64e else "x86_64")
    if not outputs:
        errors.append(f"{rel / RECORD}: records no outputs")
    for e in errors:
        print(f"prebuilt: {e}", file=sys.stderr)
    if errors:
        print(f"prebuilt: {rel} is stale: on a Mac, `make -C guest prebuilt` builds it again; commit {rel} with the change",
              file=sys.stderr)
        return 1
    print(f"prebuilt: {rel}: {len(outputs)} files, built from the tree's {len(have)} sources")
    return 0


def main(argv):
    args = argv[1:]
    if len(args) == 3 and args[0] == "stage":
        stage(Path(args[1]), Path(args[2]))
    elif len(args) == 3 and args[0] == "stage-arm64e":
        stage(Path(args[1]), Path(args[2]), "arm64e")
    elif len(args) == 2 and args[0] == "record":
        record(Path(args[1]))
    elif args == ["check"]:
        return check(PREBUILT)
    elif len(args) == 2 and args[0] == "check":
        return check(Path(args[1]).resolve())
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
