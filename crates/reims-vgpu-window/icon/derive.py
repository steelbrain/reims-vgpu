#!/usr/bin/env python3
"""The window's icons, derived from their one source, reims-vgpu-icon-512.png beside this script:
reims-vgpu.com's icon, the mark on its navy plate, 512 pixels square, the plate filling it. A new
mark replaces that file, then this script runs again:

    python3 -I crates/reims-vgpu-window/icon/derive.py           writes the icons and their record
    python3 -I crates/reims-vgpu-window/icon/derive.py --check   derives them again in memory and
                                                                 fails where a pixel differs

It writes, beside itself (src/icon.rs says which OS takes which):
  reims-vgpu-256.png        the source halved (each pixel the mean of 2x2), the plate filling it
  reims-vgpu-macos-512.png  the source shrunk to 412 pixels (each pixel the area-weighted mean of
                            the source pixels it covers), centred in 512, where Apple's icon grid
                            puts an app icon's plate (824 of 1024)
  derived.sha256            the SHA-256 of the source, this script and each icon, which the
                            crate's test icon::the_icons_are_the_ones_their_record_names checks
Each icon's plate has the corners of the site's favicon, a radius of 112 of 512, the plate's
pixels' alpha their area inside it; outside the plate is transparent. Python's standard library
alone reads and writes the PNGs (8-bit RGB or RGBA, not interlaced).
"""
import hashlib
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = "reims-vgpu-icon-512.png"
RADIUS = 112 / 512  # the plate's corner radius, of its side
ICONS = {
    # name: (canvas side, plate side, plate offset), in pixels
    "reims-vgpu-256.png": (256, 256, 0),
    "reims-vgpu-macos-512.png": (512, 412, 50),
}
RECORD = "derived.sha256"


def read_png(path):
    """(side, channels, rows) of a square 8-bit RGB or RGBA PNG that is not interlaced."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        sys.exit(f"{path}: not a PNG")
    pos, idat = 8, b""
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if w != h or depth != 8 or ctype not in (2, 6) or interlace:
                sys.exit(f"{path}: not a square 8-bit RGB or RGBA PNG that is not interlaced")
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    ch = 3 if ctype == 2 else 4
    raw, stride = zlib.decompress(idat), w * ch
    rows, prev, i = [], bytearray(stride), 0
    for _ in range(h):
        kind, line = raw[i], bytearray(raw[i + 1 : i + 1 + stride])
        i += 1 + stride
        for x in range(stride):
            a = line[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if kind == 1:
                line[x] = (line[x] + a) & 255
            elif kind == 2:
                line[x] = (line[x] + b) & 255
            elif kind == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(bytes(line))
        prev = line
    return w, ch, rows


def png_bytes(rows, side):
    """An RGBA PNG of `rows`, marked sRGB, each row filtered Sub or Up, whichever sums smaller."""

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    def cost(line):
        return sum(v if v < 128 else 256 - v for v in line)

    raw, prev = bytearray(), bytes(side * 4)
    for row in rows:
        sub = bytes((row[i] - (row[i - 4] if i >= 4 else 0)) & 255 for i in range(len(row)))
        up = bytes((row[i] - prev[i]) & 255 for i in range(len(row)))
        raw += b"\x01" + sub if cost(sub) <= cost(up) else b"\x02" + up
        prev = row
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 6, 0, 0, 0))
        + chunk(b"sRGB", b"\x00")
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def weights(n_in, n_out):
    """For each output index, the (input index, weight) pairs of its area-weighted mean."""
    scale = n_in / n_out
    out = []
    for i in range(n_out):
        lo, hi = i * scale, (i + 1) * scale
        pairs = []
        for j in range(int(lo), min(n_in, int(-(-hi // 1)))):
            overlap = min(hi, j + 1) - max(lo, j)
            if overlap > 0:
                pairs.append((j, overlap / scale))
        out.append(pairs)
    return out


def shrink(src, ch, n_in, n_out):
    """The source's RGB shrunk to n_out pixels square, as floats: [row][x] = (r, g, b)."""
    w = weights(n_in, n_out)
    across = [[tuple(sum(row[j * ch + c] * k for j, k in w[x]) for c in range(3)) for x in range(n_out)] for row in src]
    return [
        [tuple(sum(across[j][x][c] * k for j, k in w[y]) for c in range(3)) for x in range(n_out)]
        for y in range(n_out)
    ]


def inside(px, py, side, r):
    """Whether (px, py) is inside the plate, a square of `side` at the origin, corners of radius r."""
    if px < 0 or py < 0 or px > side or py > side:
        return False
    cx, cy = min(max(px, r), side - r), min(max(py, r), side - r)
    return (px - cx) ** 2 + (py - cy) ** 2 <= r * r


def coverage(x, y, side, r):
    """The area of plate pixel (x, y) inside the plate, from 16x16 samples where its corners and
    centre are not all on one side of the edge."""
    probes = {inside(x + fx, y + fy, side, r) for fx in (0, 0.5, 1) for fy in (0, 0.5, 1)}
    if len(probes) == 1:
        return 1.0 if probes.pop() else 0.0
    hits = sum(inside(x + (i + 0.5) / 16, y + (j + 0.5) / 16, side, r) for i in range(16) for j in range(16))
    return hits / 256


def derive(name, src, ch, n_in):
    """The RGBA rows of icon `name`."""
    canvas, plate, off = ICONS[name]
    rgb = shrink(src, ch, n_in, plate)
    r = RADIUS * plate
    rows = []
    for y in range(canvas):
        row = bytearray(canvas * 4)
        py = y - off
        if 0 <= py < plate:
            for px in range(plate):
                a = coverage(px, py, plate, r)
                if a > 0:
                    x = (px + off) * 4
                    row[x : x + 3] = bytes(min(255, int(v + 0.5)) for v in rgb[py][px])
                    row[x + 3] = int(a * 255 + 0.5)
        rows.append(bytes(row))
    return rows


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    check = sys.argv[1:] == ["--check"]
    if sys.argv[1:] not in ([], ["--check"]):
        sys.exit(__doc__)
    n_in, ch, src = read_png(os.path.join(HERE, SOURCE))
    bad = 0
    for name in ICONS:
        rows = derive(name, src, ch, n_in)
        path = os.path.join(HERE, name)
        if check:
            side, kept_ch, kept = read_png(path)
            if side != ICONS[name][0] or kept_ch != 4 or kept != rows:
                print(f"{name}: not the icon {SOURCE} derives: run {os.path.relpath(__file__)}")
                bad += 1
        else:
            with open(path, "wb") as f:
                f.write(png_bytes(rows, ICONS[name][0]))
    files = [SOURCE, os.path.basename(__file__), *ICONS]
    record = "".join(f"{sha256(os.path.join(HERE, f))}  {f}\n" for f in files)
    if check:
        with open(os.path.join(HERE, RECORD)) as f:
            if f.read() != record:
                print(f"{RECORD}: not the files' hashes: run {os.path.relpath(__file__)}")
                bad += 1
        sys.exit(1 if bad else 0)
    with open(os.path.join(HERE, RECORD), "w") as f:
        f.write(record)


if __name__ == "__main__":
    main()
