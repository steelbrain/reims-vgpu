// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IOSkywalkInterface, a class of Apple's on macOS 15.8 and 26.7 (x86-64): its size, its virtual
// methods in their slots' order and the methods it exports. A number is a slot, counted from the
// vtable's first word. A return type is not in a method's exported name, so those of methods we
// neither call nor override are a guess.

#pragma once

#include <IOKit/IOService.h>
#include <stdint.h>

struct ether_addr;
struct __mbuf;

class IOSkywalkInterface : public IOService {
	OSDeclareAbstractStructors(IOSkywalkInterface)

public:
	// Apple overrides these, so a qualified call must name this class's own.
	void free() override; // 20
	bool init(OSDictionary *a1) override; // 75
	bool willTerminate(IOService *a1, uint32_t a2) override; // 130
	bool didTerminate(IOService *a1, uint32_t a2, bool *a3) override; // 131
	bool handleOpen(IOService *a1, uint32_t a2, void *a3) override; // 191
	void handleClose(IOService *a1, uint32_t a2) override; // 192
	bool handleIsOpen(IOService const *a1) const override; // 193

	// Its own, slots 268 to 283.
	virtual IOReturn enable(uint32_t a1) = 0; // 268
	virtual IOReturn disable(uint32_t a1) = 0; // 269
	virtual IOReturn clientConnectWithTask(task *a1, IOService *a2, uint32_t a3); // 270
	virtual IOReturn clientDisconnect(IOService *a1, uint32_t a2); // 271
	virtual bool isTerminating(); // 272
	virtual void _RESERVEDIOSkywalkInterface0();
	virtual void _RESERVEDIOSkywalkInterface1();
	virtual void _RESERVEDIOSkywalkInterface2();
	virtual void _RESERVEDIOSkywalkInterface3();
	virtual void _RESERVEDIOSkywalkInterface4();
	virtual void _RESERVEDIOSkywalkInterface5();
	virtual void _RESERVEDIOSkywalkInterface6();
	virtual void _RESERVEDIOSkywalkInterface7();
	virtual void _RESERVEDIOSkywalkInterface8();
	virtual void _RESERVEDIOSkywalkInterface9();
	virtual void _RESERVEDIOSkywalkInterface10();

protected:
	uint8_t opaqueIOSkywalkInterface[0xb0 - sizeof(IOService)];
};

static_assert(sizeof(IOSkywalkInterface) == 0xb0, "IOSkywalkInterface has another size");
