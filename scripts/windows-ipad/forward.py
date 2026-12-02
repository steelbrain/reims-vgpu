"""Foreground helper for reims-ctl usb. Stdin EOF releases the device."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event, Thread
import time

from driver_pipe import driver_session, peer_is_qemu
from usb_device import IPAD, Ipad, backend_from, wait_for_ncm
from usb_hub import Hub
import usb_redir


def export_device(listener, qemu_pid, device, stop, present):
    """End on owner exit, QEMU close or physical unplug, including during a read."""
    listener.settimeout(0.25)
    deadline = time.monotonic() + 45
    while not stop.is_set() and present():
        if time.monotonic() >= deadline:
            raise TimeoutError("QEMU did not connect to the iPad")
        try:
            peer, _ = listener.accept()
        except TimeoutError:
            continue
        with peer:
            if not peer_is_qemu(peer, qemu_pid):
                continue
            peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            peer.settimeout(0.5)
            next_check = 0.0

            def stopped():
                nonlocal next_check
                if stop.is_set():
                    return True
                now = time.monotonic()
                if now >= next_check:
                    next_check = now + 0.25
                    return not present()
                return False

            usb_redir.serve(peer, device, stopped)
            return


def run(directory, qemu_pid, stop):
    backend = backend_from(directory)
    with driver_session(directory) as driver:
        selected = driver.expect("selected")
        with closing(Hub(selected["hub_instance"], int(selected["hub_port"]))) as hub:
            initial = hub.connection()
            if initial is None or initial.ids != IPAD:
                raise OSError("the selected iPad has been disconnected")
            if stop.is_set():
                return
            driver.stream.write(b"B")
            driver.expect("probe")
            # libusb-win32 caches descriptors by Windows device name. The iPad can
            # keep that name when it reconnects with a different set of interfaces.
            # Keep pre-switch enumeration out of the forwarding process's cache.
            probe = [sys.executable, str(Path(__file__).with_name("usb_device.py")), str(directory)]
            # Only watch_parent may read the CLI's pipe. A Windows Python launcher
            # can block at startup if it inherits a pipe with an outstanding read.
            subprocess.run(probe, stdin=subprocess.DEVNULL, check=True, timeout=25)
            if stop.is_set():
                return
            driver.stream.write(b"P")
            driver.expect("switch")
            subprocess.run([*probe, "--switch"], stdin=subprocess.DEVNULL, check=True, timeout=25)
            info = wait_for_ncm(hub)
            if stop.is_set():
                return

            def present():
                if driver.exited():
                    return False
                try:
                    current = hub.connection()
                    return current is not None and current.ids == IPAD and current.address == info.address
                except (OSError, ValueError):
                    return False

            with closing(Ipad(backend, info)) as device, socket.socket() as listener:
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                print(json.dumps({"port": listener.getsockname()[1]}), flush=True)
                export_device(listener, qemu_pid, device, stop, present)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver-dir", required=True, type=Path)
    parser.add_argument("--qemu-pid", required=True, type=int)
    args = parser.parse_args()
    stop = Event()

    def watch_parent():
        while os.read(sys.stdin.fileno(), 1):
            pass
        stop.set()
    Thread(target=watch_parent, daemon=True).start()
    try:
        run(args.driver_dir.resolve(strict=True), args.qemu_pid, stop)
    except (subprocess.SubprocessError, OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"iPad USB session: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
