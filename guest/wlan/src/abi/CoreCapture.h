// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// The factories of corecapture's pipes, streams and fault reporters, and of IO80211Family's fault
// reporter, that IO80211Controller's start needs objects of. The kext only makes, starts, retains
// and releases them, so the classes stay empty here.
//
// Each option block starts as zeros; the kext writes the fields named below, by offset, and no
// other.

#pragma once

#include <IOKit/IOService.h>
#include <IOKit/IOWorkLoop.h>
#include <stdint.h>

// A pipe's options.
static constexpr size_t kCCPipeOptionsSize = 0x350;
static constexpr size_t kCCPipeType = 0x000;        // u32: 0 a log's, 1 a data pipe's
static constexpr size_t kCCPipeLogType = 0x004;     // u32
static constexpr size_t kCCPipeDataType = 0x008;    // u64
static constexpr size_t kCCPipeSize = 0x010;        // u64: its buffer's size
static constexpr size_t kCCPipeNotifySize = 0x018;  // u64: how full it tells its reader at
static constexpr size_t kCCPipeNotifyTime = 0x020;  // u32: how long it waits before it tells it
static constexpr size_t kCCPipeFileName = 0x024;    // char[0x100]
static constexpr size_t kCCPipeIdentifier = 0x124;  // char[0x100]
static constexpr size_t kCCPipeFileSize = 0x224;    // u32
static constexpr size_t kCCPipeFiles = 0x228;       // u32: how many files
static constexpr size_t kCCPipeOwner = 0x230;       // the owner's pointer, a data pipe's
static constexpr size_t kCCPipeDirectory = 0x244;   // char[0x100]

// A stream's options.
static constexpr size_t kCCStreamOptionsSize = 0x358;
static constexpr size_t kCCStreamType = 0x000;   // u32: as its pipe's
static constexpr size_t kCCStreamLevels = 0x008; // u32[2]: the levels it keeps, ~0 the default
static constexpr size_t kCCStreamName = 0x058;   // char[0xf0]

struct CCPipeOptions;
struct CCStreamOptions;

class CCPipe {
public:
	static CCPipe *withOwnerNameCapacity(IOService *owner, const char *ownerId, const char *name,
	                                     const CCPipeOptions *options);
};

class CCStream {
public:
	static CCStream *withPipeAndName(CCPipe *pipe, const char *name,
	                                 const CCStreamOptions *options);
};

class CCDataStream;

class CCFaultReporter {
public:
	static CCFaultReporter *withStreamWorkloop(CCDataStream *stream, IOWorkLoop *workLoop);
};

// macOS 14 has none, and takes the reporter below it.
class IO80211FaultReporter {
public:
	static IO80211FaultReporter *allocWithParams(CCFaultReporter *reporter);
};
