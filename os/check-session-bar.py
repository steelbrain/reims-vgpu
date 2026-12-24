#!/usr/bin/env python3
"""The bar's buttons, for os/check-session.sh.

  check-session-bar.py buttons RRGGBB < PICTURE
      Where each button is on PICTURE, a PPM of the bar that grim took: the middle of each run of
      that colour, the buttons' background, along the bar's upper part, above their text. A line
      each, "X Y", from the left; none where the bar shows no button.
  check-session-bar.py click X Y WIDTH HEIGHT
      Clicks there on a screen of that size, as a mouse does. A headless sway has no pointer
      device, so it offers its clients no pointer, and none of them gets what `swaymsg seat -
      cursor press` does. This makes one, by wlr-virtual-pointer-unstable-v1, for as long as it
      runs. It speaks Wayland's wire protocol itself, so the check installs nothing for it.
"""
import os
import socket
import struct
import sys
import time

# The row that is read, inside each button's upper padding.
ROW = 6
# The least a button is wide.
LEAST = 24
BTN_LEFT = 0x110


def buttons(color):
    data = sys.stdin.buffer.read()
    magic, size, depth, pixels = data.split(b"\n", 3)
    if magic != b"P6" or depth != b"255":
        sys.exit("check-session-bar: the picture is no 8-bit PPM")
    width = int(size.split()[0])
    line = pixels[ROW * width * 3 : (ROW + 1) * width * 3]
    start = None
    for x in range(width + 1):
        if x < width and line[x * 3 : x * 3 + 3] == color:
            start = x if start is None else start
        elif start is not None:
            if x - start >= LEAST:
                print((start + x) // 2, ROW * 2)
            start = None


class Wayland:
    """A connection to the compositor that WAYLAND_DISPLAY names."""

    def __init__(self):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.connect(os.path.join(os.environ["XDG_RUNTIME_DIR"], os.environ["WAYLAND_DISPLAY"]))
        self.last = 1
        self.globals = {}
        self.data = b""

    def new(self):
        self.last += 1
        return self.last

    def send(self, thing, request, *args):
        body = b""
        for a in args:
            if isinstance(a, str):
                text = a.encode() + b"\0"
                body += struct.pack("=I", len(text)) + text + b"\0" * (-len(text) % 4)
            else:
                body += struct.pack("=I", a)
        self.socket.sendall(struct.pack("=II", thing, (len(body) + 8) << 16 | request) + body)

    def sync(self):
        """Returns once the compositor did all that was sent, or ends at an error it tells."""
        done = self.new()
        self.send(1, 0, done)
        while True:
            while len(self.data) < 8 or len(self.data) < struct.unpack("=I", self.data[4:8])[0] >> 16:
                more = self.socket.recv(65536)
                if not more:
                    sys.exit("check-session-bar: the compositor closed the connection")
                self.data += more
            thing, head = struct.unpack("=II", self.data[:8])
            body, self.data = self.data[8 : head >> 16], self.data[head >> 16 :]
            if thing == done:
                return
            if thing == 1 and head & 0xFFFF == 0:
                sys.exit(f"check-session-bar: the compositor says {body[12:].rstrip(bytes(1)).decode()}")
            if thing == 2 and head & 0xFFFF == 0:
                name, length = struct.unpack("=II", body[:8])
                self.globals[body[8 : 7 + length].decode()] = name


def click(x, y, width, height):
    w = Wayland()
    w.send(1, 1, w.new())
    w.sync()
    interface = "zwlr_virtual_pointer_manager_v1"
    if interface not in w.globals:
        sys.exit(f"check-session-bar: the compositor has no {interface}")
    manager = w.new()
    w.send(2, 0, w.globals[interface], interface, 1, manager)
    pointer = w.new()
    w.send(manager, 0, 0, pointer)
    w.sync()
    # The clients take the pointer that the seat has now.
    time.sleep(0.5)
    now = lambda: int(time.monotonic() * 1000) & 0xFFFFFFFF
    # From beside it, as a mouse comes to it.
    for at in (x + 2, x):
        w.send(pointer, 1, now(), at, y, width, height)
        w.send(pointer, 4)
        w.sync()
        time.sleep(0.1)
    for state in (1, 0):
        w.send(pointer, 2, now(), BTN_LEFT, state)
        w.send(pointer, 4)
        w.sync()
        time.sleep(0.1)
    # Away from the bar, whose button has another colour under the pointer.
    w.send(pointer, 1, now(), width // 2, height // 2, width, height)
    w.send(pointer, 4)
    w.sync()
    time.sleep(0.3)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["buttons", color]:
            buttons(bytes.fromhex(color))
        case ["click", *at] if len(at) == 4:
            click(*map(int, at))
        case _:
            sys.exit(__doc__)
