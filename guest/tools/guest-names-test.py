#!/usr/bin/env python3
"""guest-names-test.py RECORD SOURCES SET: that guest-names.py's check finds what it is for, in
RECORD with one line of each kind changed. Part of `make test`."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

TOOL = Path(__file__).with_name("guest-names.py")


def check(text, sources, top):
    with tempfile.TemporaryDirectory(prefix="guest-names-test.") as scratch:
        record = os.path.join(scratch, "names.txt")
        Path(record).write_text(text)
        done = subprocess.run([sys.executable, "-I", "-B", TOOL, "check", record, sources, top],
                              capture_output=True, text=True)
        return done.returncode, done.stderr


def main(record, sources, top):
    text = Path(record).read_text()
    release = re.search(r"^releases (\S+)", text, re.M)[1]

    def lacking(name):
        found, count = re.subn(rf"^{re.escape(name)}\b.*$", lambda m: f"{name} - {release}", text, flags=re.M)
        assert count == 1, f"{name} is not a line of {record}"
        return found

    # Each is used by the bundle or by ReimsGraphics; the first selector is never asked for.
    for said, changed, wrong in [
            ("", text, False),
            ("sym _CFRetain: not in", re.sub(r"^sym _CFRetain\b.*\n", "", text, flags=re.M), True),
            ("sym _CFRetain:", lacking("sym _CFRetain"), True),
            ("sel UTF8String:", lacking("sel UTF8String"), True),
            ("sel UTF8String:", lacking("sel UTF8String") + f"\nsel nothing - {release} # a reason", True),
            ("", lacking("sel UTF8String").replace(f"sel UTF8String - {release}",
                                                   f"sel UTF8String - {release} # a reason"), False),
            ("", lacking("sel reductionMode"), False),
            ("kc _IODelay:", lacking("kc _IODelay"), True)]:
        status, err = check(changed, sources, top)
        assert (status != 0) == wrong and said in err, f"{said!r}: {status}, {err}"
    print("guest-names-test: ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
