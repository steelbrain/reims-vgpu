#!/usr/bin/env python3
"""Make the configuration bundle a boot of an arm64 VM takes from ours and the VM's own.

    vm-bundle.py BUNDLE CONFIG OUT

Writes OUT, the bundle BUNDLE with the Kernel > Patch entries of the VM's own configuration, CONFIG
(the config.cpio beside its disk), after its own, but for those it has. A macOS that reims-ctl
restored starts again without end where the boot leaves them out. Fails, with why, where CONFIG
holds anything else, as reims-ctl does.
"""
import plistlib, sys
def config(path):
    data = open(path, "rb").read()
    if data[:6] != b"070701":
        sys.exit(f"{path} is not a configuration bundle")
    size, name_size = int(data[54:62], 16), int(data[94:102], 16)
    if data[110:110 + name_size] != b"config.plist\0":
        sys.exit(f"{path} does not start with config.plist")
    at = (110 + name_size + 3) & ~3
    return data, at, size, plistlib.loads(data[at:at + size])
data, at, size, ours = config(sys.argv[1])
vms = config(sys.argv[2])[3]
if set(vms) != {"Kernel"} or set(vms["Kernel"]) != {"Patch"}:
    sys.exit(f"{sys.argv[2]} holds more than Kernel > Patch, or no such entry")
patches = ours.setdefault("Kernel", {}).setdefault("Patch", [])
patches.extend([p for p in vms["Kernel"]["Patch"] if p not in patches])
new = plistlib.dumps(ours)
head = data[:54] + b"%08X" % len(new) + data[62:at]
pad = bytes(-(at + len(new)) % 4)
open(sys.argv[3], "wb").write(head + new + pad + data[(at + size + 3) & ~3:])
