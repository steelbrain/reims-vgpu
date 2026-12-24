// SPDX-License-Identifier: ISC AND BSD-3-Clause-Clear
// Copyright (C) 2026 watchthelight. Portions Copyright (c) 2026 thanhnndev and contributors. The
// notices and licence texts are in NOTICE, beside this file, which says where this one is from.
//
// IOSkywalkFamily's packets, their pool and its four kinds of queue: the exported methods the
// kext calls, none of them virtual here. The pool and the queues are made by their factories and
// held by pointer, so nothing here gives their size.

#pragma once

#include <IOKit/IOEventSource.h>
#include <IOKit/IOService.h>
#include <stdint.h>

class IOSkywalkPacketQueue;

class IOSkywalkPacket : public OSObject {
public:
	uint32_t getDataLength() const;
	uint32_t getBufferSize() const;
	uint32_t getPacketBufferCount() const;
	uint16_t getDataOffset() const;
	void *getDataVirtualAddress() const;
	IOReturn prepareWithQueue(IOSkywalkPacketQueue *queue, uint32_t direction, uint32_t options);
	IOReturn setDataOffsetAndLength(uint16_t offset, uint32_t length);
};

// A pool of packet type 1 makes these. setIsLinkBroadcast and setIsLinkMulticast set the flag
// whatever their argument, so they are called only to set it.
class IOSkywalkNetworkPacket : public IOSkywalkPacket {
public:
	IOReturn setHeadroom(uint8_t bytes);
	IOReturn setLinkHeaderLength(uint8_t bytes);
	IOReturn setIsLinkBroadcast(bool set);
	IOReturn setIsLinkMulticast(bool set);
	IOReturn setRxChecksumInfo(uint32_t flags, uint16_t value);
};

class IOSkywalkPacketBufferPool : public OSObject {
public:
	struct PoolOptions {
		uint32_t packets;    // 0x00
		uint32_t field_04;   // the same count
		uint32_t bufferSize; // 0x08
		uint32_t field_0c;   // 1
		uint32_t field_10;   // 0
		uint32_t field_14;   // 1
		uint8_t field_18[0x30 - 0x18];
	};
	static IOSkywalkPacketBufferPool *withName(const char *name, OSObject *owner,
	                                           uint32_t packetType, const PoolOptions *options);
	IOReturn allocatePacket(uint32_t type, IOSkywalkPacket **packet, uint32_t options);
	void deallocatePacket(IOSkywalkPacket *packet);
};

static_assert(sizeof(IOSkywalkPacketBufferPool::PoolOptions) == 0x30,
              "PoolOptions has another size");

class IOSkywalkPacketQueue : public IOEventSource {};

// A queue's action: the packets it takes (submission) or gives (completion), at most `count` of
// them, on the work loop the queue is on; it answers how many.
class IOSkywalkTxSubmissionQueue : public IOSkywalkPacketQueue {
public:
	typedef uint32_t (*Action)(OSObject *owner, IOSkywalkTxSubmissionQueue *queue,
	                           IOSkywalkPacket *const *packets, uint32_t count, void *context);
	static IOSkywalkTxSubmissionQueue *withPool(
	    IOSkywalkPacketBufferPool *pool, uint32_t capacity, uint32_t id, OSObject *owner,
	    uint32_t (*action)(OSObject *, IOSkywalkTxSubmissionQueue *, IOSkywalkPacket *const *,
	                       uint32_t, void *),
	    void *context, uint32_t options);
	// The same with a class of service, and an action told of packets that wait, or none.
	static IOSkywalkTxSubmissionQueue *withPool(
	    IOSkywalkPacketBufferPool *pool, uint32_t capacity, uint32_t id, OSObject *owner,
	    uint32_t (*notify)(OSObject *, IOSkywalkTxSubmissionQueue *, uint32_t *),
	    uint32_t (*action)(OSObject *, IOSkywalkTxSubmissionQueue *, IOSkywalkPacket *const *,
	                       uint32_t, void *),
	    void *context, uint32_t options, uint32_t serviceClass);
	IOReturn requestDequeue(void *context, uint32_t options);
};

class IOSkywalkRxSubmissionQueue : public IOSkywalkPacketQueue {
public:
	static IOSkywalkRxSubmissionQueue *withPool(
	    IOSkywalkPacketBufferPool *pool, uint32_t capacity, uint32_t id, uint32_t serviceClass,
	    OSObject *owner,
	    uint32_t (*action)(OSObject *, IOSkywalkRxSubmissionQueue *, IOSkywalkPacket *const *,
	                       uint32_t, void *),
	    void *context, uint32_t options);
};

class IOSkywalkTxCompletionQueue : public IOSkywalkPacketQueue {
public:
	static IOSkywalkTxCompletionQueue *withPool(
	    IOSkywalkPacketBufferPool *pool, uint32_t capacity, uint32_t id, OSObject *owner,
	    uint32_t (*action)(OSObject *, IOSkywalkTxCompletionQueue *, IOSkywalkPacket **, uint32_t,
	                       void *),
	    void *context, uint32_t options);
	IOReturn enqueuePackets(IOSkywalkPacket *const *packets, uint32_t count, uint32_t options);
};

class IOSkywalkRxCompletionQueue : public IOSkywalkPacketQueue {
public:
	static IOSkywalkRxCompletionQueue *withPool(
	    IOSkywalkPacketBufferPool *pool, uint32_t capacity, uint32_t id, OSObject *owner,
	    uint32_t (*action)(OSObject *, IOSkywalkRxCompletionQueue *, IOSkywalkPacket **, uint32_t,
	                       void *),
	    void *context, uint32_t options);
	IOReturn enqueuePackets(IOSkywalkPacket *const *packets, uint32_t count, uint32_t options);
};
