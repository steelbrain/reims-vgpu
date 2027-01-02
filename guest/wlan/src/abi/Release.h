// The macOS release whose Wi-Fi classes a build declares: 27, 26, 15 or 14, whose classes have other
// sizes or slots, 27's for arm64 alone. A class's size and slots are fixed where a class derived from
// it is compiled, so there is a kext for each (../../Makefile), and RWLN_MACOS says which one this is.
// What is declared for 27 alone is read of its arm64 kernel: names, sizes and slots.
//
// From 15 on the family has a Wi-Fi core of its own (WCL), which keeps what a scan heard, picks
// the access point of a join and holds the link. On 14 the driver does that itself. On 13, 12 and
// 11 it does too, and is another kind of driver: a network driver as IOKit has them, with frames in
// mbufs, whose requests come by number (macos13). RWLN_SKYWALK says which kind it is.

#pragma once

#if !defined(RWLN_MACOS) ||                                                                     \
    (RWLN_MACOS != 11 && RWLN_MACOS != 12 && RWLN_MACOS != 13 && RWLN_MACOS != 14 && \
     RWLN_MACOS != 15 && RWLN_MACOS != 26 && RWLN_MACOS != 27)
#error "RWLN_MACOS is not a release whose Wi-Fi classes are declared here"
#endif

#define RWLN_SKYWALK (RWLN_MACOS >= 14)

// Whether the kext has AWDL, the link between nearby Apple devices that AirDrop uses, which the
// Makefile says: its interface's class is declared for macOS 26 and 15 to 11 on x86-64, and for 26 on
// arm64, whose classes have x86-64's sizes and methods, six slots on. The kext that has it is one
// beside the kext that has not, as Graft binds a kext as a whole: where macOS has AWDL's classes
// otherwise, only this one is left out. A kernel takes no two classes of one name, so its own have
// others.
#ifndef RWLN_AWDL
#define RWLN_AWDL 0
#elif RWLN_AWDL && (RWLN_MACOS >= 27 || ((defined(__arm64e__) || defined(RWLN_TEST_ARM64E)) && RWLN_MACOS < 26))
#error "AWDL's classes are not declared for this release"
#endif
// Whether the kext, on a macOS build it does not know, looks whether Apple's Wi-Fi is built of the
// types of one it knows (../RwlnTypes.hpp): the kext without AWDL, for the releases that still get
// updates, on x86-64. It then says so to the host, and starts no more than without it.
#if RWLN_SKYWALK && !RWLN_AWDL && !defined(__arm64e__) && !defined(RWLN_TEST_ARM64E)
#define RWLN_TYPES 1
#else
#define RWLN_TYPES 0
#endif

// Whether the kext with AWDL tells the family the channel of each link and each move
// (../RwlnLink.hpp, saysChannel), which macOS 14 and older need for AWDL to have it.
#if RWLN_MACOS < 15 && RWLN_AWDL
#define RWLN_SAYS_CHANNEL 1
#else
#define RWLN_SAYS_CHANNEL 0
#endif

// Whether another Mac may show its screen in the guest over AWDL (../RwlnPayloads.hpp,
// rwlnPutCapabilities): in macOS 26 on x86-64. No arm64 guest has been tried with it.
#if RWLN_MACOS >= 26 && !defined(__arm64e__) && !defined(RWLN_TEST_ARM64E)
#define RWLN_AWDL_AIRPLAY 1
#else
#define RWLN_AWDL_AIRPLAY 0
#endif

// Whether macOS waits for an answer of the driver's to a request about a peer (../RwlnAwdl.hpp).
#define RWLN_AWDL_TELLS_PEERS (!RWLN_SKYWALK || RWLN_AWDL_AIRPLAY)

// Whether macOS is told only of the windows that its own plan has (../RwlnAwdl.hpp, told): macOS 14
// and newer on x86-64, where that has run.
#if RWLN_MACOS >= 14 && !defined(__arm64e__) && !defined(RWLN_TEST_ARM64E)
#define RWLN_AWDL_KEEPS_PLAN 1
#else
#define RWLN_AWDL_KEEPS_PLAN 0
#endif

// Whether macOS is told of each frame that goes to one peer (../ReimsWlanAwdl.cpp, countSent). What
// the method for it does was read in macOS 26, 15 and 14 on x86-64, and not on arm64. The family of
// macOS 13 and older counts the frames itself, as the driver takes them from its queues.
#if RWLN_AWDL && RWLN_SKYWALK && !defined(__arm64e__) && !defined(RWLN_TEST_ARM64E)
#define RWLN_AWDL_COUNTS_SENT 1
#else
#define RWLN_AWDL_COUNTS_SENT 0
#endif

#if RWLN_AWDL
#define ReimsWlan ReimsWlanDirect
#define ReimsWlanInterface ReimsWlanDirectInterface
#endif
