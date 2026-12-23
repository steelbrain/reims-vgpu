// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IO80211WorkQueue, a class of Apple's on macOS 15.8 and 26.7 (x86-64): its size, its virtual
// methods in their slots' order and the methods it exports. A number is a slot, counted from the
// vtable's first word. A return type is not in a method's exported name, so those of methods we
// neither call nor override are a guess.

#pragma once

#include <IOKit/IOWorkLoop.h>
#include <stdint.h>

struct ether_addr;
struct __mbuf;

class IO80211WorkQueue : public IOWorkLoop {
	OSDeclareDefaultStructors(IO80211WorkQueue)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	IOThread getThread() const override; // 39
	void enableAllInterrupts() const override; // 46
	void disableAllInterrupts() const override; // 47
	// 54
	IOReturn runAction(int (*a1)(OSObject*, void*, void*, void*, void*), OSObject *a2, void *a3,
	        void *a4, void *a5, void *a6) override;

	// Its own, slots 65 to 66.
	virtual IOReturn commandSleep(void *a1, uint64_t a2); // 65
	virtual IOReturn commandWakeup(void *a1); // 66

	static IO80211WorkQueue *workQueue();

protected:
	uint8_t opaqueIO80211WorkQueue[0x50 - sizeof(IOWorkLoop)];
};

static_assert(sizeof(IO80211WorkQueue) == 0x50, "IO80211WorkQueue has another size");
