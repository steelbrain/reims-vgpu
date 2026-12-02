import os
from pathlib import Path
import socket
import sys
import threading
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_usb_redir import Tablet, HELLO, exact, packet


class SessionTest(unittest.TestCase):
    def test_pre_switch_probes_cannot_inherit_the_owners_stdin(self):
        import subprocess
        import forward
        directory = Path("driver")
        worker = MagicMock()
        worker.expect.return_value = {"hub_instance": "hub", "hub_port": 1}
        hub = MagicMock()
        hub.connection.return_value.ids = forward.IPAD
        # Stop immediately after both child probes, before opening a USB endpoint.
        stop = MagicMock()
        stop.is_set.side_effect = [False, False, True]
        with patch.object(forward, "driver_session") as session, patch.object(forward, "Hub", return_value=hub), \
                patch.object(forward, "backend_from"), patch.object(forward, "wait_for_ncm"), \
                patch.object(subprocess, "run") as launch:
            session.return_value.__enter__.return_value = worker
            forward.run(directory, 1, stop)
        self.assertEqual(launch.call_count, 2)
        self.assertFalse("--switch" in launch.call_args_list[0].args[0])
        self.assertIn("--switch", launch.call_args_list[1].args[0])
        for call in launch.call_args_list:
            self.assertEqual(call.kwargs["stdin"], subprocess.DEVNULL)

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
