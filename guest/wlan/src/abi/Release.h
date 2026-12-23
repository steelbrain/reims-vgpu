// The macOS release whose Wi-Fi classes a build declares: 26, or 15, whose classes have other sizes
// and slots. A class's size and slots are fixed where a class derived from it is compiled, so
// there is a kext for each (../../Makefile), and RWLN_MACOS says which one this is.

#pragma once

#if !defined(RWLN_MACOS) || (RWLN_MACOS != 15 && RWLN_MACOS != 26)
#error "RWLN_MACOS is not a release whose Wi-Fi classes are declared here"
#endif
