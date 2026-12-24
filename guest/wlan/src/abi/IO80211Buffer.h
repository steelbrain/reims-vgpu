// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2026 thanhnndev and contributors. The notice and licence text are in NOTICE, beside
// this file, which says where this one is from.
//
// The family's buffer for one received management frame, and the pool that makes them (macOS 26.7
// and 15.8, x86-64): the exported methods the kext calls, none of them virtual here. Both are held
// by pointer, so nothing here gives their size. The parameters have the types of the exported names.

#pragma once

#include "Release.h"

#if RWLN_AWDL

class IO80211Buffer {
public:
	void writeBytes(unsigned long offset, const void *data, unsigned long length);
	void setLength(unsigned long length);
	void returnBuffer();
};

struct IO80211BufferPoolOptions {
	unsigned long buffers;
	unsigned long size; // of each, in bytes
	unsigned long field_10;
	const char *name;
	unsigned long field_20[4];
};
static_assert(sizeof(IO80211BufferPoolOptions) == 0x40, "IO80211BufferPoolOptions has another size");

// Its buffers go back to it by themselves once the family is done with them.
class IO80211DynamicBufferPool {
public:
	static IO80211DynamicBufferPool *withOptions(IO80211BufferPoolOptions *options);
	IO80211Buffer *getBuffer();
};

#endif
