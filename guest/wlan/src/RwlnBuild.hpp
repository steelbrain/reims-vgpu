/*
 * The kernels whose Wi-Fi classes the declarations in abi/ describe, for the macOS release this
 * kext is built for (abi/Release.h).
 *
 * Graft holds the running classes' sizes and slot counts to the compiled ones before it lets the
 * kext in, and the order of the requests they leave unanswered to that of Apple's own Wi-Fi driver,
 * whose classes graft.json names as their siblings. It cannot check what a request's data looks
 * like, nor the order in which the family takes an adapter's messages. So the kext starts on the
 * kernels it knows alone, and on any other macOS boots on without it.
 */

#pragma once

#include <stddef.h>

#include "abi/Release.h"

// A kernel joins the list once a guest has run on it, which also shows what no declaration says:
// the order in which the family takes an adapter's messages, and where it panics. One that lies
// between two of these needs no run where its Wi-Fi is the same as theirs in all that the kext uses:
// the classes, their slots, the types, and the code of what it answers and sends.
// An arm64 kernel has the version text of the x86-64 one of its build, up to the architecture's
// name, so each architecture has a list of its own, and so has the kext with AWDL.
// The comments are what reims-ctl tells its users by, which reads them as it is built
// (crates/reims-ctl/src/wlan_builds.rs): the releases with that kernel that a guest has run, and
// after a semicolon those with it that none has. "compared alone" ends one that no guest has run.
static constexpr const char *kRwlnKernels[] = {
#if RWLN_MACOS >= 27 // on arm64 alone
    "xnu-13432.61.2~6", // macOS 27.3 (26C62), 27.3.1 (26C91)
#elif (defined(__arm64e__) || defined(RWLN_TEST_ARM64E)) && RWLN_MACOS >= 26
    "xnu-12377.161.14~5", // macOS 26.6.2 (25G83)
#elif (defined(__arm64e__) || defined(RWLN_TEST_ARM64E)) && RWLN_MACOS >= 15
    "xnu-11417.140.69~1", // macOS 15.6.1 (24G90)
#elif defined(__arm64e__) || defined(RWLN_TEST_ARM64E)
    "xnu-10063.141.2~1", // macOS 14.6.1 (23G93)
#elif RWLN_AWDL && RWLN_MACOS >= 26
    "xnu-12377.161.14~5",        // macOS 26.6.2 (25G83)
    "xnu-12377.161.15.700.19~2", // macOS 26.7 (25G229), 26.7.1 (25G241), compared alone
    "xnu-12377.161.15.701.48~2", // macOS 26.7.2 (25G332); 26.7.3 (25G342) too
#elif RWLN_AWDL && RWLN_MACOS >= 15
    "xnu-11417.140.69.713.47~2", // macOS 15.8.2 (24H232); 15.8.3 (24H241) too
    "xnu-11417.140.69.714.21~3", // macOS 15.8.5 (24H350); 15.8.4 (24H326) too
#elif RWLN_MACOS >= 26
    "xnu-12377.161.13~4",        // macOS 26.6.1 (25G76)
    "xnu-12377.161.14~5",        // macOS 26.6.2 (25G83)
    "xnu-12377.161.15.700.19~2", // macOS 26.7 (25G229), 26.7.1 (25G241), compared alone
    "xnu-12377.161.15.701.48~2", // macOS 26.7.2 (25G332); 26.7.3 (25G342) too
    "xnu-12377.161.15.702.20~3", // macOS 26.7.5 (25G450); 26.7.4 (25G429) too
#elif RWLN_MACOS >= 15
    "xnu-11417.140.69.711.44~1", // macOS 15.7.9 (24G830)
    "xnu-11417.140.69.712.69~1", // macOS 15.8 (24H23), 15.8.1 (24H32), compared alone
    "xnu-11417.140.69.713.47~2", // macOS 15.8.2 (24H232); 15.8.3 (24H241) too
    "xnu-11417.140.69.714.21~3", // macOS 15.8.5 (24H350); 15.8.4 (24H326) too
#elif RWLN_MACOS >= 14 // this and the older ones with AWDL too
    "xnu-10063.141.1.713.39~1", // macOS 14.8.9 (23J631), 14.8.10 (23J643)
#elif RWLN_MACOS >= 13
    "xnu-8796.141.3.713.2~2", // macOS 13.7.8 (22H730)
#elif RWLN_MACOS >= 12
    "xnu-8020.240.18.709.2~1", // macOS 12.7.6 (21H1320)
#else
    "xnu-7195.141.49.702.12~1", // macOS 11.7.11 (20G1443); 11.7.10 (20G1427) too
#endif
};

// Whether `version`, the kernel's own version text, names one of them.
inline bool rwlnKernelKnown(const char *version)
{
	for (const char *known : kRwlnKernels) {
		for (const char *at = version; *at; at++) {
			size_t n = 0;
			while (known[n] && at[n] == known[n])
				n++;
			// "~1" is not "~12".
			if (!known[n] && !(at[n] >= '0' && at[n] <= '9'))
				return true;
		}
	}
	return false;
}

#if RWLN_TYPES
#include "RwlnTypes.hpp"

// The types of Apple's two Wi-Fi kexts in the builds above, where we have compared them. All builds
// of one release that we have looked at have the same. A build that is not in the list and has them
// is one its driver needs nothing new for, as far as they tell; the kext says so, and starts none
// the more.
struct RwlnKnownTypes {
	const char *macos;
	RwlnTypes family, skywalk; // IO80211Family's, IOSkywalkFamily's
};
static constexpr RwlnKnownTypes kRwlnKnownTypes[] = {
#if RWLN_MACOS >= 26
    {"26.6.2 to 26.7.5", {0x17c, 0xa6e98addad684e76}, {0x40, 0x6ed60174b8272bf9}},
#elif RWLN_MACOS >= 15
    {"15.7.9 to 15.8.5", {0x179, 0x224ebbb51dd55c5d}, {0x40, 0x48fe4631410af1c0}},
#else
    {"14.8.9 and 14.8.10", {0x109, 0xd6514f3b8af8b0a9}, {0x3b, 0x54ae27d8733382cd}},
#endif
};

inline const RwlnKnownTypes *rwlnTypesKnown(const RwlnTypes &family, const RwlnTypes &skywalk)
{
	for (const RwlnKnownTypes &known : kRwlnKnownTypes)
		if (known.family == family && known.skywalk == skywalk)
			return &known;
	return nullptr;
}
#endif
