import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class DeviceTest(unittest.TestCase):
    def test_hub_reads_the_real_usb_address_speed_and_configuration(self):
        self.assertIsNotNone(importlib.util.find_spec("usb_hub"), "hub reader is missing")
        from usb_hub import Connection

        raw = bytearray(35)
        raw[4:22] = bytes.fromhex("12 01 00 02 00 00 00 40 ac 05 ab 12 11 07 01 02 03 05")
        raw[22:27] = bytes((5, 2, 0, 43, 0))
        raw[31] = 1
        info = Connection.decode(raw)
        self.assertEqual((info.ids, info.address, info.speed, info.config, info.count),
                         ((0x05ac, 0x12ab), 43, 3, 5, 5))
        raw[31] = 0
        self.assertIsNone(Connection.decode(raw))

    def test_only_network_control_model_interfaces_in_the_active_configuration(self):
        self.assertIsNotNone(importlib.util.find_spec("usb_device"), "iPad device bridge is missing")
        from usb_device import ncm_interfaces

        raw = bytes.fromhex("09 02 24 00 03 05 00 80 32 "
                            "09 04 02 00 00 02 0d 00 00 "
                            "09 04 03 00 00 0a 00 00 00 "
                            "09 04 04 00 00 02 0d 00 00")
        self.assertEqual(ncm_interfaces(raw), {2, 4})
        with self.assertRaises(ValueError):
            ncm_interfaces(raw[:-2])
