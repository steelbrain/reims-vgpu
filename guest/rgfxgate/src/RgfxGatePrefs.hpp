// RgfxGate's AppleGVA preference (RgfxGatePrefs.cpp): gvaForceAMDKE kept true
// in /Library/Preferences/com.apple.AppleGVA.plist and, on x86-64, in the global
// domain's /Library/Preferences/.GlobalPreferences.plist, so VideoToolbox's
// hardware sessions reach our bundle's video driver in every process, a
// sandboxed one's too. And the keyboard's type (rgfx_keyboard.h), saved where
// macOS has none, so that it doesn't ask for it at the first login.
#pragma once

namespace rgfxgate {

// Run on the install thread once the Data volume is up, every boot: sets the
// key where a file lacks it (rgfx_gva_pref.h). No-op in the installer/Recovery.
void keepVideoPreference();

// Run on the install thread after it: saves the type of the VM's keyboard, for
// which it waits up to 20 s, where /Library/Preferences has none saved. No-op in
// the installer/Recovery.
void keepKeyboardType();

} // namespace rgfxgate
