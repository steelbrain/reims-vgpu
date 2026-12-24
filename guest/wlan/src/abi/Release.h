// The macOS release whose Wi-Fi classes a build declares: 26, 15 or 14, whose classes have other
// sizes and slots. A class's size and slots are fixed where a class derived from it is compiled, so
// there is a kext for each (../../Makefile), and RWLN_MACOS says which one this is.
//
// On 15 and 26 the family has a Wi-Fi core of its own (WCL), which keeps what a scan heard, picks
// the access point of a join and holds the link. On 14 the driver does that itself. On 13, 12 and
// 11 it does too, and is another kind of driver: a network driver as IOKit has them, with frames in
// mbufs, whose requests come by number (macos13). RWLN_SKYWALK says which kind it is.

#pragma once

#if !defined(RWLN_MACOS) ||                                                                     \
    (RWLN_MACOS != 11 && RWLN_MACOS != 12 && RWLN_MACOS != 13 && RWLN_MACOS != 14 && \
     RWLN_MACOS != 15 && RWLN_MACOS != 26)
#error "RWLN_MACOS is not a release whose Wi-Fi classes are declared here"
#endif

#define RWLN_SKYWALK (RWLN_MACOS >= 14)

// Whether the kext has AWDL, the link between nearby Apple devices that AirDrop uses: its interface's
// class is declared for macOS 26 on x86-64 alone.
#if RWLN_MACOS >= 26 && !defined(__arm64e__) && !defined(RWLN_TEST_ARM64E)
#define RWLN_AWDL 1
#else
#define RWLN_AWDL 0
#endif
