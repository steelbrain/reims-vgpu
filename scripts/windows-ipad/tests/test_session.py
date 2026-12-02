import os
from pathlib import Path
import socket
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_usb_redir import Tablet, HELLO, exact, packet


class SessionTest(unittest.TestCase):
    def test_closed_parent_releases_a_waiting_listener(self):
        from forward import export_device
        stop = threading.Event()
        stop.set()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            export_device(listener, os.getpid(), object(), stop, lambda: True)

    @unittest.skipUnless(os.name == "nt", "Windows TCP process table")
    def test_only_expected_qemu_process_may_take_the_usb_session(self):
        from driver_pipe import peer_is_qemu
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            with socket.create_connection(listener.getsockname()) as client, listener.accept()[0] as accepted:
                self.assertTrue(peer_is_qemu(accepted, os.getpid()))
                self.assertFalse(peer_is_qemu(accepted, 0))
                self.assertEqual(client.getsockname(), accepted.getpeername())

    @unittest.skipUnless(os.name == "nt", "Windows TCP process table")
    def test_unplug_ends_a_session_with_a_pending_socket_read(self):
        from forward import export_device
        present = threading.Event()
        present.set()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            result = []
            def run():
                export_device(listener, os.getpid(), Tablet(), threading.Event(), present.is_set)
                result.append(True)
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            with socket.create_connection(listener.getsockname(), timeout=2) as peer:
                peer.sendall(HELLO)
                exact(peer, 80)
                self.assertEqual([packet(peer)[0] for _ in range(3)], [5, 4, 1])
                present.clear()
                thread.join(3)
                self.assertEqual(result, [True])
                self.assertEqual(peer.recv(1), b"")
