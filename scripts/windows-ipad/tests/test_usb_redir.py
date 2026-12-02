"""Exercise the same wire protocol as QEMU's usb-redir device."""

import importlib.util
from pathlib import Path
import socket
import struct
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HEADER = struct.Struct("<IIQ")
HELLO = struct.pack("<III64sI", 0, 68, 0, b"QEMU test", 0x72)
CTRL = struct.Struct("<BBBBHHH")
BULK = struct.Struct("<BBHIH")


def exact(peer, length):
    buf = bytearray()
    while len(buf) < length:
        chunk = peer.recv(length - len(buf))
        if not chunk:
            raise EOFError
        buf.extend(chunk)
    return bytes(buf)


def packet(peer):
    op, length, seq = HEADER.unpack(exact(peer, 16))
    return op, seq, exact(peer, length)


class Tablet:
    descriptor = bytes.fromhex("12 01 00 02 00 00 00 40 ac 05 ab 12 11 07 01 02 03 05")
    speed = 2
    config = 5
    alternates = {}

    def __init__(self):
        self.reading = threading.Event()
        self.cancelled = threading.Event()

    def layout(self):
        return [(2, 2, 13, 0)], [(0x81, 2, 0, 2, 512), (0x02, 2, 0, 2, 512)]

    def control(self, setup, outgoing):
        if setup == (0xa1, 0x80, 0, 2, 28):
            return bytes(range(28))
        if setup == (0, 9, 5, 0, 0):
            return 0
        raise OSError("stalled")

    def transfer(self, address, length, data, flags, cancel):
        if address == 0x81:
            self.reading.set()
            if not cancel.wait(2):
                raise OSError("read did not get cancelled")
            self.cancelled.set()
            return b""
        return len(data)


class RedirectionTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("usb_redir"), "usbredir exporter is missing")
        from usb_redir import serve
        self.tablet = Tablet()
        self.client, server = socket.socketpair()
        self.client.settimeout(3)
        def run():
            with server:
                serve(server, self.tablet, lambda: False)
        self.thread = threading.Thread(target=run)
        self.thread.start()
        self.client.sendall(HELLO)
        hello = exact(self.client, 80)
        self.assertEqual(struct.unpack_from("<III", hello), (0, 68, 0))
        ep, intf, connected = (packet(self.client) for _ in range(3))
        self.assertEqual([ep[0], intf[0], connected[0]], [5, 4, 1])
        self.assertEqual(ep[2][17], 2)
        self.assertEqual(intf[2][:5], bytes((1, 0, 0, 0, 2)))
        self.assertEqual(connected[2], bytes.fromhex("02 00 00 00 ac 05 ab 12 11 07"))

    def tearDown(self):
        if hasattr(self, "client"):
            self.client.close()
            self.thread.join(3)
            self.assertFalse(self.thread.is_alive())

    def send(self, op, seq, data):
        self.client.sendall(HEADER.pack(op, len(data), seq) + data)

    def test_ncm_control_data_and_configuration(self):
        self.send(6, 1, b"\x05")
        self.assertEqual([packet(self.client)[0] for _ in range(2)], [5, 4])
        self.assertEqual(packet(self.client), (8, 1, b"\x00\x05"))
        ctrl = CTRL.pack(0x80, 0x80, 0xa1, 0, 0, 2, 28)
        self.send(100, 2, ctrl)
        self.assertEqual(packet(self.client), (100, 2, ctrl + bytes(range(28))))

    def test_pending_read_does_not_block_write_or_cancel(self):
        self.send(101, 7, BULK.pack(0x81, 0, 512, 0, 0))
        self.assertTrue(self.tablet.reading.wait(2))
        out = BULK.pack(2, 0, 3, 0, 0)
        self.send(101, 8, out + b"abc")
        self.assertEqual(packet(self.client), (101, 8, out))
        self.send(21, 7, b"")
        self.assertEqual(packet(self.client), (101, 7, BULK.pack(0x81, 1, 0, 0, 0)))
        self.assertTrue(self.tablet.cancelled.is_set())
