/*
 * The reims-wlan device as the kext drives it: its registers, and the memory it reads and writes,
 * which is a run of its own for the description and the four rings, and the slots' buffers behind
 * them. The rings' ends (RwlnRing.hpp) and the buffers are used under the work queue's gate alone.
 */

#pragma once

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/pci/IOPCIDevice.h>

#include "RwlnRing.hpp"

// Memory the device reads and writes, and its addresses as the device sees them.
class RwlnMemory {
public:
	bool make(IOPCIDevice *pci, vm_size_t size, bool contiguous);
	void drop();
	uint8_t *bytes() const { return base; }
	// The address of the byte at `offset`, and how many follow it in one run; 0 where there is
	// none.
	uint64_t address(uint64_t offset, uint64_t &run) const;

private:
	IOBufferMemoryDescriptor *buffer = nullptr;
	IODMACommand *command = nullptr;
	uint8_t *base = nullptr;
	bool prepared = false;
};

class RwlnDevice {
public:
	// Each answers what went wrong, or null.
	const char *open(IOPCIDevice *provider);
	const char *start();
	void stop();
	void close();

	bool running() const { return started; }
	uint32_t status() const { return started ? read(RWL_REG_STATUS) : RWL_STATUS_STOPPED; }
	const uint8_t *address() const { return station; }
	IOPCIDevice *pci() const { return device; }
	// The device's interrupt's index at its provider.
	int interrupt() const { return vector; }

	// Wakes the device for the rings of the mask (`1 << RWL_RING_*`).
	void ring(uint32_t rings)
	{
		if (rings && started)
			write(RWL_REG_DOORBELL, rings);
	}

	// Says whether macOS has the link, by its own account: where it has not, the guest needs its
	// wired card.
	void link(bool up)
	{
		if (started && linked != up)
			write(RWL_REG_LINK, up ? 1 : 0);
		linked = started && up;
	}

	RwlnProducer transmit, request;
	RwlnConsumer receive, event;
	uint8_t *transmitBuffer(uint32_t slot) const { return buffers(RWL_RING_TRANSMIT, slot); }
	uint8_t *requestBuffer(uint32_t slot) const { return buffers(RWL_RING_REQUEST, slot); }
	const uint8_t *receiveBuffer(uint32_t slot) const { return buffers(RWL_RING_RECEIVE, slot); }
	const uint8_t *eventBuffer(uint32_t slot) const { return buffers(RWL_RING_EVENT, slot); }

private:
	uint32_t read(uint32_t at) const
	{
		return *reinterpret_cast<volatile uint32_t *>(registers + at);
	}
	void write(uint32_t at, uint32_t value)
	{
		*reinterpret_cast<volatile uint32_t *>(registers + at) = value;
	}
	uint8_t *buffers(uint32_t ring, uint32_t slot) const;

	IOPCIDevice *device = nullptr;
	IOMemoryMap *map = nullptr;
	uint8_t *registers = nullptr;
	int vector = -1;
	uint8_t station[6] = {};
	RwlnMemory control, data;
	bool started = false;
	bool linked = false; // as the device was last told
};
