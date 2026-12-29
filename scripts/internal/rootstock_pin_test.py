#!/usr/bin/env python3
"""rootstock_pin.py's tests: python3 scripts/internal/rootstock_pin_test.py"""

import hashlib
import io
import sys
import tarfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rootstock_pin as pin  # noqa: E402

NAME = "rootstock-1.0-x86_64.tar.gz"


def archive(version, leave_out=None):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, text in {
            "monitor/monitor.bin": "monitor",
            "include/monitor_abi.h": f"#define MONITOR_VERSION {version}\n",
            "LICENSE": "a licence",
            "THIRD-PARTY.txt": "a list",
        }.items():
            if name != leave_out:
                member = tarfile.TarInfo(f"rootstock-1.0-x86_64/{name}")
                member.size = len(text)
                tar.addfile(member, io.BytesIO(text.encode()))
    return out.getvalue()


def release(tag, day, names, draft=False):
    assets = [{"name": n, "browser_download_url": f"https://x/{tag}/{n}"} for n in names]
    return {"tag_name": tag, "published_at": day, "draft": draft, "assets": assets}


class Pin(unittest.TestCase):
    def test_the_newest_whole_release_is_taken(self):
        of = [
            release("v1", "2026-01-01", [NAME, "SHA256SUMS"]),
            release("v3", "2026-01-03", [NAME]),
            release("v4", "2026-01-04", [NAME, "SHA256SUMS"], draft=True),
            release("v2", "2026-01-02", [NAME, "SHA256SUMS"]),
        ]
        self.assertEqual(pin.newest(of), (NAME, f"https://x/v2/{NAME}", "https://x/v2/SHA256SUMS"))
        self.assertIn("/v1/", pin.newest(of, "v1")[1])
        with self.assertRaises(pin.Refused):
            pin.newest(of, "v3")

    def test_a_wrong_sum_version_or_archive_is_refused(self):
        good = archive(8)
        sum_ = hashlib.sha256(good).hexdigest()
        header = "#define MONITOR_VERSION 8\n"
        self.assertEqual(pin.checked(NAME, good, f"{sum_}  {NAME}\n", header), (sum_, 8))
        for bytes_, listed, qemu in (
            (good, "0" * 64, header),
            (good, sum_, "#define MONITOR_VERSION 9\n"),
            (archive(8, "LICENSE"), None, header),
        ):
            listed = listed or hashlib.sha256(bytes_).hexdigest()
            with self.assertRaises(pin.Refused):
                pin.checked(NAME, bytes_, f"{listed}  {NAME}\n", qemu)

    def test_only_the_three_constants_change(self):
        text = '//! A\npub const URL: &str = "a";\n/// B\npub const SHA256: &str = "b";\npub const ABI: u32 = 1;\nfn f() {}\n'
        want = '//! A\npub const URL: &str = "u";\n/// B\npub const SHA256: &str = "s";\npub const ABI: u32 = 2;\nfn f() {}\n'
        self.assertEqual(pin.moved(text, "u", "s", 2), want)
        with self.assertRaises(pin.Refused):
            pin.moved("", "u", "s", 2)


if __name__ == "__main__":
    unittest.main()
