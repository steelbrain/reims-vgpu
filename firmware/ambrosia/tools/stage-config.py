#!/usr/bin/env python3
"""Stage our configuration's bundle for Ambrosia, which the Makefile's config-bundle target packs.

    stage-config.py [--patches PATCHES] OUT CONFIG MODULE GRAFT REIMS_GRAPHICS RGFXGATE [[WLAN_AWDL] WLAN WLAN27 WLAN15 WLAN14]
    stage-config.py --identifiers

OUT is written afresh: CONFIG, the config.plist that names the module, with a Kernel > Add entry
for each kext and the displays' nodes (Graphics > DisplayNode) as OUT/config.plist; MODULE as
OUT/Drivers/ReimsGraphics.elf; and each kext as OUT/Kexts/<its name>.kext. The entries list the
kexts in KEXTS' order, Graft before those that run on it, and the Wi-Fi card's drivers last where
they are given, for a guest with QEMU's card (reims-wlan). KEXTS' are Early, as reims-ctl has them:
the kernel registers them with its own, before user space, which Ambrosia 0.1.6 and later know.
With --patches, the Kernel > Patch of PATCHES, a property list of that alone (kvm.plist, for a guest
under KVM), is appended to CONFIG's.

Graphics > DisplayNode, the names in DISPLAY_NODES, has Ambrosia add /arm-io/<name> to the device
tree, a display-subsystem node, for each display the module says the device drives, in order and as
far as the names go (Ambrosia's interface revision 2; revision 1 gives display 0's alone):
IOMobileFramebuffer.framework counts such nodes once in a process, WindowServer before the kexts
load, and waits for as many framebuffer services as it counted. The nodes are given only with the
kexts, which publish a service for each display and use its node as it stands; a bundle of the
module alone gives none, so no process waits for a service that never comes.

Each kext must be a bundle whose Contents/Info.plist names the identifier KEXTS gives its role,
and whose executable has an arm64e slice, the architecture of an arm64 guest's kernel. Every kext
that is not given or not usable is named, with why, and nothing is written.

--identifiers prints the identifiers of KEXTS, one a line, for check-boot.sh's kexts check.
"""
import os
import plistlib
import shutil
import struct
import sys

# Each kext of our configuration, in Kernel > Add order: the make variable that gives its path,
# its bundle's name in the archive, and its CFBundleIdentifier.
KEXTS = [
    ("GRAFT", "Graft.kext", "ai.aneesiqbal.graft"),
    ("REIMS_GRAPHICS", "ReimsGraphics.kext", "ai.aneesiqbal.ReimsGraphics"),
    ("RGFXGATE", "RgfxGate.kext", "ai.aneesiqbal.RgfxGate"),
]
# The Wi-Fi card's drivers, for macOS 26, 27, 15 and 14, which only a guest that has the card is given. It
# is given them all, as nothing here knows its macOS: each starts on its own alone.
WLAN = [
    ("REIMS_WLAN", "ReimsWlan.kext", "ai.aneesiqbal.ReimsWlan"),
    ("REIMS_WLAN27", "ReimsWlan27.kext", "ai.aneesiqbal.ReimsWlan27"),
    ("REIMS_WLAN15", "ReimsWlan15.kext", "ai.aneesiqbal.ReimsWlan15"),
    ("REIMS_WLAN14", "ReimsWlan14.kext", "ai.aneesiqbal.ReimsWlan14"),
]
# The driver with AWDL, for macOS 26, which a guest whose card has that link is given right before
# those: it takes the card on the release it knows.
WLAN_AWDL = [("REIMS_WLAN_AWDL", "ReimsWlanAwdl.kext", "ai.aneesiqbal.ReimsWlanAwdl")]

# The names of the displays' nodes under /arm-io, display i's the i-th, the ones ReimsGraphics looks
# for (ReimsGraphicsMobile.cpp, attachMobileNode): one for each display a device can have
# (RGFX_DISPLAYS_MAX). Ambrosia adds as many as the device drives, so one bundle serves every count.
DISPLAY_NODES = [f"reims-display{i}" for i in range(4)]

CPU_TYPE_X86_64 = 0x01000007
CPU_TYPE_ARM64 = 0x0100000C
CPU_SUBTYPE_ARM64E = 2
CPU_SUBTYPE_MASK = 0xFF000000


def arch_name(cputype, subtype):
    if cputype == CPU_TYPE_ARM64:
        return "arm64e" if subtype & ~CPU_SUBTYPE_MASK == CPU_SUBTYPE_ARM64E else "arm64"
    if cputype == CPU_TYPE_X86_64:
        return "x86_64"
    return f"cputype {cputype:#x}"


def archs(path):
    """The architectures of the Mach-O file at path, thin or fat, or None where it is neither."""
    with open(path, "rb") as f:
        head = f.read(12)
    if len(head) < 12:
        return None
    if head[:4] == b"\xcf\xfa\xed\xfe":  # MH_MAGIC_64, little-endian: cputype, cpusubtype
        return [arch_name(*struct.unpack("<II", head[4:12]))]
    magic, count = struct.unpack(">II", head[:8])
    if magic not in (0xCAFEBABE, 0xCAFEBABF) or count > 64:  # FAT_MAGIC, FAT_MAGIC_64
        return None
    size = 20 if magic == 0xCAFEBABE else 32  # fat_arch, fat_arch_64: cputype, cpusubtype first
    with open(path, "rb") as f:
        f.seek(8)
        table = f.read(size * count)
    if len(table) < size * count:
        return None
    return [arch_name(*struct.unpack(">II", table[i * size:i * size + 8])) for i in range(count)]


def check(var, path, name, identifier):
    """Why the kext given as var=path can't be used, or None."""
    if not path:
        return f"{var} is not set: give its arm64e build, {var}=<dir>/{name}"
    where = f"{var}={path}"
    if not os.path.isdir(path):
        return f"{where}: no such directory"
    info_path = os.path.join(path, "Contents", "Info.plist")
    try:
        with open(info_path, "rb") as f:
            info = plistlib.load(f)
    except FileNotFoundError:
        return f"{where}: no Contents/Info.plist"
    except Exception as e:  # plistlib raises several types for a bad file
        return f"{where}: Contents/Info.plist is not a property list: {e}"
    if not isinstance(info, dict) or info.get("CFBundleIdentifier") != identifier:
        found = info.get("CFBundleIdentifier") if isinstance(info, dict) else None
        return f"{where}: its CFBundleIdentifier is {found!r}, not {identifier!r}"
    exe = info.get("CFBundleExecutable")
    if not isinstance(exe, str) or not exe:
        return f"{where}: its Info.plist names no CFBundleExecutable"
    exe_path = os.path.join(path, "Contents", "MacOS", exe)
    if not os.path.isfile(exe_path):
        return f"{where}: no Contents/MacOS/{exe}"
    found = archs(exe_path)
    if found is None:
        return f"{where}: Contents/MacOS/{exe} is not a Mach-O file"
    if "arm64e" not in found:
        return f"{where}: Contents/MacOS/{exe} has no arm64e slice, only {', '.join(found)}"
    return None


def main(argv):
    if argv[1:] == ["--identifiers"]:
        for _, _, identifier in KEXTS:
            print(identifier)
        return 0
    patches = None
    if argv[1:2] == ["--patches"] and len(argv) > 2:
        patches, argv = argv[2], argv[:1] + argv[3:]
    sets = [KEXTS, KEXTS + WLAN, KEXTS + WLAN_AWDL + WLAN]
    kexts = next((s for s in sets if len(argv) == 4 + len(s)), None)
    if kexts is None:
        print("usage: " + __doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    out, config, module = argv[1:4]
    paths = argv[4:]
    errors = [e for e in (check(var, path, name, identifier)
                          for (var, name, identifier), path in zip(kexts, paths)) if e]
    if errors:
        for e in errors:
            print(f"stage-config: {e}", file=sys.stderr)
        print(f"stage-config: no bundle written: {len(errors)} of {len(kexts)} kexts are missing "
              "or not usable", file=sys.stderr)
        return 1
    with open(config, "rb") as f:
        plist = plistlib.load(f)
    add = [{"BundlePath": f"Kexts/{name}"} for _, name, _ in kexts]
    for entry in add[:len(KEXTS)]:
        entry["Early"] = True
    plist.setdefault("Kernel", {})["Add"] = add
    plist.setdefault("Graphics", {})["DisplayNode"] = DISPLAY_NODES
    if patches:
        with open(patches, "rb") as f:
            extra = plistlib.load(f)
        if set(extra) != {"Kernel"} or set(extra["Kernel"]) != {"Patch"}:
            print(f"stage-config: {patches} holds more than Kernel > Patch", file=sys.stderr)
            return 1
        plist["Kernel"].setdefault("Patch", []).extend(extra["Kernel"]["Patch"])
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "Drivers"))
    with open(os.path.join(out, "config.plist"), "wb") as f:
        plistlib.dump(plist, f, fmt=plistlib.FMT_XML)
    shutil.copy(module, os.path.join(out, "Drivers", "ReimsGraphics.elf"))
    for (_, name, _), path in zip(kexts, paths):
        shutil.copytree(path, os.path.join(out, "Kexts", name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
