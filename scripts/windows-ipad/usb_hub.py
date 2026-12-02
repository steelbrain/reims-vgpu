"""Read the connection and descriptors of a selected port through its Windows hub."""

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
import struct
from uuid import UUID


@dataclass(frozen=True)
class Connection:
    descriptor: bytes
    config: int
    speed: int
    address: int

    @property
    def ids(self):
        return struct.unpack_from("<HH", self.descriptor, 8)

    @property
    def count(self):
        return self.descriptor[17]

    @classmethod
    def decode(cls, data):
        # USB_NODE_CONNECTION_INFORMATION_EX (usbioctl.h). Windows speed starts
        # at zero for low speed. USB/IP starts at one.
        if len(data) < 35:
            raise ValueError("short USB hub connection record")
        if struct.unpack_from("<I", data, 31)[0] != 1:
            return None
        if data[4:6] != b"\x12\x01":
            raise ValueError("invalid device descriptor")
        return cls(bytes(data[4:22]), data[22], data[23] + 1, struct.unpack_from("<H", data, 25)[0])


class Hub:
    def __init__(self, instance, port):
        self.port = port
        cm = ct.WinDLL("CfgMgr32", use_last_error=True)
        self.kernel = ct.WinDLL("Kernel32", use_last_error=True)
        guid = (ct.c_byte * 16).from_buffer_copy(UUID("f18a0e88-c30c-11d0-8815-00a0c906bed8").bytes_le)
        cm.CM_Get_Device_Interface_List_SizeW.argtypes = (ct.POINTER(wt.ULONG), ct.c_void_p, wt.LPCWSTR, wt.ULONG)
        cm.CM_Get_Device_Interface_ListW.argtypes = (ct.c_void_p, wt.LPCWSTR, wt.LPWSTR, wt.ULONG, wt.ULONG)
        length = wt.ULONG()
        if cm.CM_Get_Device_Interface_List_SizeW(ct.byref(length), ct.byref(guid), instance, 0) or length.value < 2:
            raise OSError("cannot locate the selected iPad's USB hub")
        paths = ct.create_unicode_buffer(length.value)
        if cm.CM_Get_Device_Interface_ListW(ct.byref(guid), instance, paths, length.value, 0) or not paths.value:
            raise OSError("cannot open the selected iPad's USB hub interface")
        self.kernel.CreateFileW.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE)
        self.kernel.CreateFileW.restype = wt.HANDLE
        self.kernel.DeviceIoControl.argtypes = (wt.HANDLE, wt.DWORD, ct.c_void_p, wt.DWORD, ct.c_void_p,
                                                 wt.DWORD, ct.POINTER(wt.DWORD), ct.c_void_p)
        self.kernel.CloseHandle.argtypes = (wt.HANDLE,)
        self.handle = self.kernel.CreateFileW(paths.value, 0, 3, None, 3, 0, None)
        if self.handle == ct.c_void_p(-1).value:
            raise ct.WinError(ct.get_last_error())

    def close(self):
        self.kernel.CloseHandle(self.handle)

    def query(self, function, prefix, size):
        buffer = ct.create_string_buffer(size)
        ct.memmove(buffer, prefix, len(prefix))
        received = wt.DWORD()
        code = (0x22 << 16) | (function << 2)
        if not self.kernel.DeviceIoControl(self.handle, code, buffer, size, buffer, size, ct.byref(received), None):
            raise ct.WinError(ct.get_last_error())
        return buffer.raw[:received.value]

    def connection(self):
        data = self.query(274, struct.pack("<I", self.port), 4096)
        return Connection.decode(data)

    def configuration(self, index):
        def read(length):
            request = struct.pack("<IBBHHH", self.port, 0x80, 6, 0x0200 | index, 0, length)
            return self.query(260, request, len(request) + length)[len(request):]
        header = read(9)
        if len(header) != 9 or header[:2] != b"\x09\x02":
            raise ValueError("invalid USB configuration header")
        size = struct.unpack_from("<H", header, 2)[0]
        if size < 9:
            raise ValueError("incomplete USB configuration")
        return read(size)
