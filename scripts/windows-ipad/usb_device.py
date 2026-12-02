"""Switch the tested iPad into NCM mode and pass transfers to its signed filter."""

from array import array
from contextlib import contextmanager
import hashlib
from pathlib import Path
import struct
import sys
from threading import Lock
import time

import usb.backend.libusb0
import usb.core
import usb.util


IPAD = (0x05ac, 0x12ab)
# User-mode library in libusb-win32-bin-1.4.0.2/bin/amd64.
DLL_SHA256 = "0cd18719d5701e9cc642fc93a83f13830931d6f29f664fedbdf212bcb7c349bd"


def backend_from(directory):
    path = directory / "libusb0.dll"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DLL_SHA256:
        raise ValueError("select the amd64 directory from libusb-win32 1.4.0.2")
    backend = usb.backend.libusb0.get_backend(find_library=lambda _: str(path))
    if backend is None:
        raise OSError("could not load libusb0.dll with this Python interpreter")
    return backend


def ncm_interfaces(configuration):
    if len(configuration) < 9 or struct.unpack_from("<H", configuration, 2)[0] != len(configuration):
        raise ValueError("incomplete configuration descriptor")
    offset = 0
    interfaces = set()
    while offset < len(configuration):
        size = configuration[offset]
        if size < 2 or offset + size > len(configuration):
            raise ValueError("invalid USB descriptor size")
        desc = configuration[offset:offset + size]
        if size >= 9 and desc[1] == 4 and desc[5:7] == b"\x02\x0d":
            interfaces.add(desc[2])
        offset += size
    return interfaces


def active_configuration(hub, info):
    for index in range(info.count):
        descriptor = hub.configuration(index)
        if descriptor[5] == info.config:
            return descriptor
    raise ValueError("active USB configuration was not advertised")


def wait_for_device(backend, count, timeout=15):
    deadline = time.monotonic() + timeout
    observed = 0
    while time.monotonic() < deadline:
        # Keep the backend's device object for per-interface handles. The
        # Windows 0.1 driver tracks one claimed interface per open handle.
        matches = []
        for raw in backend.enumerate_devices():
            desc = backend.get_device_descriptor(raw)
            if (desc.idVendor, desc.idProduct) == IPAD:
                matches.append((desc.bNumConfigurations, raw))
        if len(matches) > 1:
            raise OSError("more than one filtered iPad is present")
        if matches:
            observed = matches[0][0]
        if matches and matches[0][0] >= count:
            raw = matches[0][1]
            return raw, usb.core.Device(raw, backend)
        time.sleep(0.2)
    raise TimeoutError(f"expected at least {count} iPad USB configurations on the filter, observed {observed}")


def probe_mode(backend, switch=False):
    _, device = wait_for_device(backend, 1)
    try:
        device.ctrl_transfer(0xc0, 0x45, 0, 0, 4, timeout=2000)
        if switch and device.bNumConfigurations < 5:
            try:
                device.ctrl_transfer(0xc0, 0x52, 0, 3, 1, timeout=2500)
            except usb.core.USBError:
                # Re-enumeration may close this handle before the answer. The
                # caller checks the real hub configuration and NCM descriptors.
                pass
    finally:
        usb.util.dispose_resources(device)


def wait_for_ncm(hub):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            info = hub.connection()
            if info and info.ids == IPAD and info.config == 5:
                cfg = active_configuration(hub, info)
                if ncm_interfaces(cfg):
                    return info
        except (OSError, ValueError):
            pass  # The hub briefly has no device while it is re-enumerating.
        time.sleep(0.15)
    raise TimeoutError("the selected port did not report iPad configuration 5 with CDC-NCM")


class Ipad:
    def __init__(self, backend, info):
        self.backend = backend
        self.raw, self.dev = wait_for_device(backend, info.count)
        self.descriptor = info.descriptor
        self.speed = info.speed - 1  # usbredir uses Windows' zero-based speed values
        self.config = info.config
        self.lock = Lock()
        self.handles = {}
        self.alternates = {}
        self.in_flight = 0
        self.control_handle = backend.open_device(self.raw)
        try:
            backend.set_configuration(self.control_handle, self.config)
        except BaseException:
            backend.close_device(self.control_handle)
            raise

    def layout(self):
        interfaces, endpoints = [], []
        config = usb.util.find_descriptor(self.dev, bConfigurationValue=self.config)
        if config is not None:
            for intf in config:
                index = intf.bInterfaceNumber
                if intf.bAlternateSetting != self.alternates.get(index, 0):
                    continue
                interfaces.append((index, intf.bInterfaceClass, intf.bInterfaceSubClass, intf.bInterfaceProtocol))
                for ep in intf:
                    endpoints.append((ep.bEndpointAddress, ep.bmAttributes & 3, ep.bInterval,
                                      index, ep.wMaxPacketSize & 0x7ff))
        return interfaces, endpoints

    def handle(self, interface):
        if interface not in self.handles:
            handle = self.backend.open_device(self.raw)
            try:
                self.backend.set_configuration(handle, self.config)
                self.backend.claim_interface(handle, interface)
            except BaseException:
                self.backend.close_device(handle)
                raise
            self.handles[interface] = handle
        return self.handles[interface]

    def release_interfaces(self):
        handles, self.handles = self.handles, {}
        self.alternates.clear()
        error = None
        for handle in handles.values():
            try:
                self.backend.close_device(handle)
            except OSError as exc:
                error = exc
        if error:
            raise error

    def close(self):
        try:
            self.release_interfaces()
        finally:
            self.backend.close_device(self.control_handle)

    def control(self, setup, data):
        kind, request, value, index, length = setup
        if (kind, request) == (0, 9):
            with self.lock:
                if value != self.config:
                    if self.in_flight:
                        raise OSError("configuration changed with transfers in flight")
                    self.release_interfaces()
                    self.backend.set_configuration(self.control_handle, value)
                    self.config = value
            return 0
        if (kind, request) == (1, 11):
            with self.lock:
                self.backend.set_interface_altsetting(self.handle(index), index, value)
                self.alternates[index] = value
            return 0
        buf = usb.util.create_buffer(length) if kind & 0x80 else array("B", data)
        size = self.backend.ctrl_transfer(self.control_handle, kind, request, value, index, buf, 1500)
        return buf[:size].tobytes() if kind & 0x80 else size

    @contextmanager
    def endpoint(self, address):
        with self.lock:
            cfg = usb.util.find_descriptor(self.dev, bConfigurationValue=self.config)
            if cfg is None:
                raise OSError("the iPad has no active USB configuration")
            for interface in cfg:
                index = interface.bInterfaceNumber
                if interface.bAlternateSetting != self.alternates.get(index, 0):
                    continue
                ep = usb.util.find_descriptor(interface, bEndpointAddress=address)
                if ep is not None:
                    handle = self.handle(index)
                    break
            else:
                raise OSError("endpoint is not active")
            self.in_flight += 1
        try:
            yield handle, index, ep
        finally:
            with self.lock:
                self.in_flight -= 1

    def transfer(self, address, length, outgoing, flags, cancelled):
        with self.endpoint(address) as (handle, interface, ep):
            kind = ep.bmAttributes & 3
            if kind not in (2, 3):
                raise NotImplementedError("only bulk and interrupt endpoints are supported")
            if address & 0x80:
                read = self.backend.bulk_read if kind == 2 else self.backend.intr_read
                data = usb.util.create_buffer(length)
                while not cancelled.is_set():
                    try:
                        got = read(handle, address, interface, data, 350)
                        return data[:got].tobytes()
                    except usb.core.USBError as exc:
                        if (getattr(exc, "backend_error_code", None) not in (-110, -116)
                                and not isinstance(exc, usb.core.USBTimeoutError)):
                            raise
                return b""
            write = self.backend.bulk_write if kind == 2 else self.backend.intr_write
            got = write(handle, address, interface, array("B", outgoing), 1000)
            packet = ep.wMaxPacketSize & 0x7ff
            if flags & 0x40 and packet and got == length and got and got % packet == 0:
                write(handle, address, interface, array("B"), 1000)
            return got


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Probe the iPad before it re-enumerates.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    try:
        probe_mode(backend_from(args.directory), switch=args.switch)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
