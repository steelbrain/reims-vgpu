"""Embed the signed user agent and its Aqua job as ordinary files."""

from pathlib import Path
import plistlib
import sys


def payload(executable, plist):
    job = plistlib.loads(plist)
    if (job.get("Label") != "org.reims.ReimsIntegrationAgent"
            or job.get("ProgramArguments") != ["/Library/Application Support/Reims/ReimsIntegrationAgent"]
            or job.get("LimitLoadToSessionType") != "Aqua"
            or job.get("KeepAlive") is not True):
        raise ValueError("unexpected ReimsIntegrationAgent job")
    if not executable or len(executable) > 4 * 1024 * 1024 or len(plist) > 65536:
        raise ValueError("invalid integration payload size")
    lines = ["namespace rgfxgate {"]
    for name, data in (("kAgent", executable), ("kAgentJob", plist)):
        lines.append(f"static const uint8_t {name}[] = {{")
        for offset in range(0, len(data), 32):
            lines.append(",".join(map(str, data[offset:offset + 32])) + ",")
        lines.append("};")
    lines.append("}")
    return ("\n".join(lines) + "\n").encode()


if __name__ == "__main__":
    binary, job, output = map(Path, sys.argv[1:])
    data = payload(binary.read_bytes(), job.read_bytes())
    if not output.exists() or output.read_bytes() != data:
        output.write_bytes(data)
