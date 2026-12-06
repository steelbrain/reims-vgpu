// RgfxGate's launchd job of the device's stop request (RgfxGateStop.cpp,
// rgfx_stop_daemon.h): kept in /Library/LaunchDaemons on the Data volume, so
// that where the host asks the guest to shut down, macOS's own
// /sbin/shutdown -h now runs, which Setup Assistant does not hold up.
#pragma once

namespace rgfxgate {

// Run on the install thread once the Data volume is up, every boot: writes the
// job where its file is missing or holds other bytes. No-op in the installer
// and Recovery, and on arm64, whose kext takes no stop request.
void keepStopDaemon();

} // namespace rgfxgate
