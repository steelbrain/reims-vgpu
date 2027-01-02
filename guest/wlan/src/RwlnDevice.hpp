/*
 * The reims-wlan device as the kext drives it: its registers, and the memory it reads and writes.
 * The device has two sides, the Wi-Fi's and AWDL's, which start and stop apart. Each has a
 * description and four rings in a run of memory of their own, and the slots' buffers behind them.
 * The rings' ends (RwlnRing.hpp) and the buffers are used under the work queue's gate alone.
 */

#pragma once

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/pci/IOPCIDevice.h>

#include "RwlnRing.hpp"
#include "abi/Release.h"
#if RWLN_AWDL
#include "RwlnPayloads.hpp"
#endif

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

// Says once a boot to the device how the kext stands with the running macOS (RWL_DRIVER_*), where
// the kext does not start and the device is not open. A device that does not know the register
// drops the word.
void rwlnTell(IOPCIDevice *device, uint32_t word);

// One side of the device: its description, its four rings with their buffers, and its registers.
class RwlnSide {
public:
	// A ring's slots and the size of each one's buffer, by RWL_RING_*.
	struct Shape {
		uint32_t slots;
		uint32_t size;
	};
	// Where the side's registers are.
	struct Registers {
		uint32_t configLo, configHi, control, status, doorbell;
	};

	// The description, the rings and their buffers, for the device whose registers these are; false
	// where there is no memory for them. `shapes` stays the caller's.
	bool make(IOPCIDevice *pci, uint8_t *registers, const Registers &at, const Shape *shapes);
	void drop();
	// What went wrong, or null.
	const char *start();
	void stop();

	bool running() const { return started; }
	uint32_t status() const { return started ? read(at.status) : RWL_STATUS_STOPPED; }

	// Wakes the device for the rings of the mask (`1 << RWL_RING_*`).
	void ring(uint32_t rings)
	{
		if (rings && started)
			write(at.doorbell, rings);
	}

	RwlnProducer transmit, request;
	RwlnConsumer receive, event;
	uint8_t *transmitBuffer(uint32_t slot) const { return buffers(RWL_RING_TRANSMIT, slot); }
	uint8_t *requestBuffer(uint32_t slot) const { return buffers(RWL_RING_REQUEST, slot); }
	const uint8_t *receiveBuffer(uint32_t slot) const { return buffers(RWL_RING_RECEIVE, slot); }
	const uint8_t *eventBuffer(uint32_t slot) const { return buffers(RWL_RING_EVENT, slot); }

protected:
	uint32_t read(uint32_t offset) const
	{
		return *reinterpret_cast<volatile uint32_t *>(registers + offset);
	}
	void write(uint32_t offset, uint32_t value)
	{
		*reinterpret_cast<volatile uint32_t *>(registers + offset) = value;
	}

	uint8_t *registers = nullptr;
	bool started = false;

private:
	uint8_t *buffers(uint32_t ring, uint32_t slot) const;

	Registers at = {};
	const Shape *shapes = nullptr;
	RwlnMemory control, data;
};

// The device, which is its Wi-Fi's side.
class RwlnDevice : public RwlnSide {
public:
	// Each answers what went wrong, or null.
	const char *open(IOPCIDevice *provider);
	const char *start();
	void stop();
	void close();

	// The station's address, as macOS is given it, and the one the host gave.
	const uint8_t *address() const { return station; }
#if RWLN_MACOS >= 27 // there they can differ (RwlnAddress.hpp)
	const uint8_t *hostAddress() const { return given; }
#else
	const uint8_t *hostAddress() const { return station; }
#endif
	IOPCIDevice *pci() const { return device; }
	// The device's interrupt's index at its provider, of both sides.
	int interrupt() const { return vector; }

	// Says to the open device that the kext knows the running macOS and has started.
	void tellStarted() { write(RWL_REG_DRIVER, RWL_DRIVER_STARTS); }

	// Says whether macOS has the link, by its own account: where it has not, the guest needs its
	// wired card.
	void link(bool up)
	{
		if (started && linked != up)
			write(RWL_REG_LINK, up ? 1 : 0);
		linked = started && up;
	}

#if RWLN_AWDL
	// Whether the host's radio can do AWDL.
	bool awdlOffered() const { return registers && (read(RWL_REG_FEATURES) & RWL_FEATURE_AWDL); }
	// Where it may, beside channel 6 (RWL_AWDL_CHANNEL_*).
	uint32_t awdlChannels() const { return awdlOffered() ? read(RWL_REG_AWDL_CHANNELS) : 0; }
	// What its link does, as the frames of AWDL tell it.
	RwlnAbilities awdlAbilities() const
	{
		RwlnAbilities can = {};
		if (!awdlOffered())
			return can;
		for (uint32_t i = 0; i < kRwlnHtWords; i++)
			can.words[i] = read(RWL_REG_AWDL_HT + 4 * i);
		for (uint32_t i = 0; i < kRwlnVhtWords; i++)
			can.words[kRwlnHtWords + i] = read(RWL_REG_AWDL_VHT + 4 * i);
		return can;
	}
	// Its side, with its memory once there is an interface for it.
	bool makeAwdl();
	RwlnSide awdl;
#endif

private:
	IOPCIDevice *device = nullptr;
	IOMemoryMap *map = nullptr;
	int vector = -1;
	uint8_t station[6] = {};
#if RWLN_MACOS >= 27
	uint8_t given[6] = {};
#endif
	bool linked = false; // as the device was last told
};
