"""Request normal Windows elevation for the driver worker and supervise its pipe."""

from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import struct
import subprocess
import time


def peer_is_qemu(peer, expected_pid):
    """Match the reverse (client) half of the accepted loopback connection."""
    table = ct.WinDLL("iphlpapi").GetExtendedTcpTable
    table.argtypes = (ct.c_void_p, ct.POINTER(wt.DWORD), wt.BOOL, wt.ULONG, wt.DWORD, wt.ULONG)
    size = wt.DWORD()
    data = None
    for _ in range(4):
        status = table(data, ct.byref(size), False, socket.AF_INET, 4, 0)
        if status == 0 and data is not None:
            break
        if status != 122:
            raise OSError(f"could not inspect the QEMU TCP connection ({status})")
        data = ct.create_string_buffer(size.value)
    else:
        raise OSError("Windows TCP table kept changing")
    client_ip, client_port = peer.getpeername()
    server_ip, server_port = peer.getsockname()
    rows = struct.unpack_from("<I", data)[0]
    for state, local, sport, remote, dport, owner in struct.iter_unpack("<I4sI4sII", data.raw[4:4 + rows * 24]):
        if (owner == expected_pid and state == 5 and local == socket.inet_aton(client_ip)
                and remote == socket.inet_aton(server_ip) and socket.ntohs(sport & 0xffff) == client_port
                and socket.ntohs(dport & 0xffff) == server_port):
            return True
    return False


class ShellExecuteInfo(ct.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD), ("fMask", wt.ULONG), ("hwnd", wt.HWND), ("lpVerb", wt.LPCWSTR),
        ("lpFile", wt.LPCWSTR), ("lpParameters", wt.LPCWSTR), ("lpDirectory", wt.LPCWSTR),
        ("nShow", ct.c_int), ("hInstApp", wt.HINSTANCE), ("lpIDList", ct.c_void_p),
        ("lpClass", wt.LPCWSTR), ("hkeyClass", wt.HKEY), ("dwHotKey", wt.DWORD),
        ("hIcon", wt.HANDLE), ("hProcess", wt.HANDLE),
    ]


class Driver:
    def __init__(self, directory):
        self.api = ct.WinDLL("kernel32", use_last_error=True)
        self.api.GetProcessId.argtypes = (wt.HANDLE,)
        self.api.GetProcessId.restype = wt.DWORD
        self.api.GetNamedPipeServerProcessId.argtypes = (wt.HANDLE, ct.POINTER(wt.ULONG))
        self.api.PeekNamedPipe.argtypes = (wt.HANDLE, ct.c_void_p, wt.DWORD, ct.c_void_p,
                                           ct.POINTER(wt.DWORD), ct.c_void_p)
        self.api.GetExitCodeProcess.argtypes = (wt.HANDLE, ct.POINTER(wt.DWORD))
        self.api.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
        self.api.WaitForSingleObject.restype = wt.DWORD
        self.api.CloseHandle.argtypes = (wt.HANDLE,)
        self.api.CreateFileW.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p, wt.DWORD,
                                         wt.DWORD, wt.HANDLE)
        self.api.CreateFileW.restype = wt.HANDLE
        shell = ct.WinDLL("shell32", use_last_error=True)
        shell.ShellExecuteExW.argtypes = (ct.POINTER(ShellExecuteInfo),)
        if shell.IsUserAnAdmin():
            raise PermissionError("start reims-ctl from an unelevated terminal")
        token = secrets.token_hex(16)
        self.name = r"\\.\pipe\reims-ipad-" + token
        self.stream = None
        self.buffer = bytearray()
        pwsh = shutil.which("pwsh.exe")
        if not pwsh:
            raise FileNotFoundError("PowerShell 7 (pwsh.exe) is required")
        args = ["-NoProfile", "-NonInteractive", "-File", str(Path(__file__).with_name("driver-session.ps1")),
                "-DriverDir", str(directory), "-OwnerPid", str(os.getpid()), "-Token", token]
        # The OS displays the UAC consent dialog. Only the driver supervisor is elevated.
        sei = ShellExecuteInfo(cbSize=ct.sizeof(ShellExecuteInfo), fMask=0x40 | 0x100,
                               lpVerb="runas", lpFile=pwsh, lpParameters=subprocess.list2cmdline(args), nShow=0)
        if not shell.ShellExecuteExW(ct.byref(sei)):
            raise ct.WinError(ct.get_last_error())
        self.process = sei.hProcess

    def exited(self):
        return self.api.WaitForSingleObject(self.process, 0) == 0

    def connect(self):
        import msvcrt

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            # SECURITY_IDENTIFICATION prevents another pipe server from impersonating this client.
            handle = self.api.CreateFileW(self.name, 0xc0000000, 0, None, 3, 0x110000, None)
            if handle != ct.c_void_p(-1).value:
                pid = wt.ULONG()
                if (not self.api.GetNamedPipeServerProcessId(handle, ct.byref(pid))
                        or pid.value != self.api.GetProcessId(self.process)):
                    self.api.CloseHandle(handle)
                    raise OSError("the driver pipe belongs to another process")
                self.stream = os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY), "r+b", buffering=0)
                self.handle = handle
                return
            if ct.get_last_error() not in (2, 231) or self.exited():
                raise OSError("the driver worker exited before connecting")
            time.sleep(0.1)
        raise TimeoutError("timed out waiting for the driver worker")

    def message(self, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            end = self.buffer.find(b"\n")
            if end >= 0:
                line = self.buffer[:end]
                del self.buffer[:end + 1]
                msg = json.loads(line.decode("utf-8-sig"))
                if not isinstance(msg, dict) or not isinstance(msg.get("state"), str):
                    raise ValueError("unexpected driver response")
                return msg
            if len(self.buffer) > 8192:
                raise ValueError("driver response is too long")
            available = wt.DWORD()
            if not self.api.PeekNamedPipe(self.handle, None, 0, None, ct.byref(available), None):
                raise OSError("the driver worker closed its connection")
            if available.value:
                self.buffer.extend(self.stream.read(min(available.value, 8192)))
            elif self.exited():
                raise OSError("the driver worker exited before reporting its state")
            else:
                time.sleep(0.05)
        raise TimeoutError("the driver worker did not respond")

    def expect(self, state):
        message = self.message()
        if message["state"] != state:
            raise OSError(message.get("message") or "unexpected driver state: " + message["state"])
        return message

    def release(self):
        # If a busy stage has just finished, drain that status as well.
        error = None
        if self.stream:
            try:
                try:
                    self.stream.write(b"R")
                except BrokenPipeError:
                    pass  # An unplug can complete restoration before we request it.
                while True:
                    msg = self.message(55)
                    if msg["state"] == "restored":
                        break
                    if msg["state"] == "error":
                        error = msg.get("message", "driver worker failed")
            except OSError as exc:
                error = error or str(exc)
            finally:
                self.stream.close()
        if self.api.WaitForSingleObject(self.process, 65000) != 0:
            raise TimeoutError("the elevated driver worker is still restoring the iPad")
        status = wt.DWORD()
        if not self.api.GetExitCodeProcess(self.process, ct.byref(status)):
            raise ct.WinError(ct.get_last_error())
        if error or status.value:
            raise OSError(error or f"driver worker failed with exit code {status.value}")


@contextmanager
def driver_session(directory):
    driver = Driver(directory)
    try:
        driver.connect()
        yield driver
    finally:
        try:
            driver.release()
        finally:
            driver.api.CloseHandle(driver.process)
