/*
 * The adapter's three captures at macOS's CoreCapture, in the order they start. Nothing here needs
 * the kernel, so the native tests run it (tests/capture_test.cpp).
 */

#pragma once

#include <stdint.h>

enum RwlnCapture : uint32_t { kRwlnLogPipe = 1, kRwlnFaultPipe = 2, kRwlnFaultStream = 4 };
constexpr uint32_t kRwlnCaptures = kRwlnLogPipe | kRwlnFaultPipe | kRwlnFaultStream;

// Starts each by `start`, and answers those that did. The faults' are not the log's to stop: without
// them the kernel panics at the first fault macOS reports. A stream needs its pipe.
template <typename Start> uint32_t rwlnStartCaptures(Start start)
{
	uint32_t started = start(kRwlnLogPipe) ? kRwlnLogPipe : 0;
	if (start(kRwlnFaultPipe))
		started |= kRwlnFaultPipe | (start(kRwlnFaultStream) ? kRwlnFaultStream : 0);
	return started;
}
