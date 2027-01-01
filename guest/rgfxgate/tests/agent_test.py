"""The signed executable and the launch job must reach the guest byte for byte."""

from pathlib import Path
import plistlib
import re
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
PACK = runpy.run_path(str(ROOT / "tools/pack-agent.py"))["payload"]
JOB = (ROOT.parent / "integration/org.reims.ReimsIntegrationAgent.plist").read_bytes()
BUNDLES = runpy.run_path(str(ROOT.parent / "tools/embedded_bundle.py"))["bundles"]


class AgentPayload(unittest.TestCase):
    def test_bundle_checks_skip_executables_in_either_order(self):
        def bundle(directory):
            path = ROOT.parent / directory / "RgfxGate.kext/Contents/MacOS/RgfxGate"
            only, = BUNDLES(path.read_bytes())
            return only

        thin = bundle("prebuilt")
        universal = bundle("prebuilt-arm64e")
        # Change only the file type in a copy of the thin header in memory.
        executable = thin[:12] + (2).to_bytes(4, "little") + thin[16:]
        for payload in (thin, universal):
            for contents in (executable + payload, payload + executable):
                self.assertEqual(list(BUNDLES(b"prefix" + contents)), [payload])

    def test_bytes(self):
        data = bytes(range(256)) + b"\0"
        header = PACK(data, JOB)
        arrays = re.findall(rb"uint8_t (\w+)\[\] = \{([^}]*)\}", header)
        decoded = {name: bytes(map(int, re.findall(rb"\d+", body))) for name, body in arrays}
        self.assertEqual(decoded, {b"kAgent": data, b"kAgentJob": JOB})

    def test_refuse_incomplete_or_wrong_job(self):
        self.assertRaises(ValueError, PACK, b"", JOB)
        job = plistlib.loads(JOB)
        job["ProgramArguments"] = ["/bin/false"]
        self.assertRaises(ValueError, PACK, b"data", plistlib.dumps(job))


if __name__ == "__main__":
    unittest.main()
