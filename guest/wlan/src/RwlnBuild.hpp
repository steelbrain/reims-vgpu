/*
 * The kernels whose Wi-Fi classes the declarations in abi/ describe.
 *
 * Graft holds the running classes' sizes and slot counts to the compiled ones before it lets the
 * kext in. It cannot check the order of the requests a Wi-Fi interface answers, since no kernel
 * names a slot that its class leaves unanswered: a release that only reordered them would hand one
 * request to another's handler. So the kext starts on the kernels it knows alone, and on any other
 * macOS boots on without it.
 */

#pragma once

#include <stddef.h>

// macOS 26.7.1 (25G241), 26.7.2 (25G332) and 26.7.3 (25G416), whose declarations are the same.
static constexpr const char *kRwlnKernels[] = {
    "xnu-12377.161.15.700.19~2",
    "xnu-12377.161.15.701.48~2",
    "xnu-12377.161.15.702.13~1",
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
