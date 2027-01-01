"""Find the Metal bundle in RgfxGate, which also carries a signed launch agent."""

import struct


MH64 = b"\xcf\xfa\xed\xfe"
FAT = b"\xca\xfe\xba\xbe"


def macho_size(data, off):
    """The bytes of the Mach-O (thin 64-bit or fat) at `off` of `data`: its segments' and code
    signature's end, or 0 for none that reads whole."""
    try:
        if data[off:off + 4] == FAT:
            n = struct.unpack(">I", data[off + 4:off + 8])[0]
            if n == 0 or n > 8:
                return 0
            end = 0
            for i in range(n):
                _, _, offset, size, _ = struct.unpack(">IIIII", data[off + 8 + 20 * i:off + 28 + 20 * i])
                end = max(end, offset + size)
            return end
        if data[off:off + 4] == MH64:
            ncmds = struct.unpack("<I", data[off + 16:off + 20])[0]
            p, end = off + 32, 0
            for _ in range(ncmds):
                cmd, size = struct.unpack("<II", data[p:p + 8])
                if size < 8 or p + size > len(data):
                    return 0
                if cmd == 0x19:  # LC_SEGMENT_64
                    fileoff, filesize = struct.unpack("<QQ", data[p + 40:p + 56])
                    end = max(end, fileoff + filesize)
                elif cmd == 0x1d:  # LC_CODE_SIGNATURE
                    dataoff, datasize = struct.unpack("<II", data[p + 8:p + 16])
                    end = max(end, dataoff + datasize)
                p += size
            return end
    except struct.error:
        return 0
    return 0


def is_bundle(data, off):
    # MH_BUNDLE (8), as distinct from the agent's MH_EXECUTE (2). A universal
    # bundle has the file type in each architecture's own Mach-O header.
    if data[off:off + 4] == FAT:
        count = struct.unpack_from(">I", data, off + 4)[0]
        slices = (off + struct.unpack_from(">I", data, off + 16 + 20 * i)[0] for i in range(count))
    else:
        slices = [off]
    return all(data[p:p + 4] == MH64 and data[p + 12:p + 16] == b"\x08\0\0\0" for p in slices)


def bundles(data):
    """Yield complete thin or universal bundles after the kext's own header."""
    pos = 1
    while True:
        found = [i for i in (data.find(MH64, pos), data.find(FAT, pos)) if i >= 0]
        if not found:
            return
        off = min(found)
        size = macho_size(data, off)
        if size > 4096 and off + size <= len(data):
            if is_bundle(data, off):
                yield data[off:off + size]
            pos = off + size
        else:
            pos = off + 4
