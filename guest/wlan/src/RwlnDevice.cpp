#include "RwlnDevice.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/IOMapper.h>
#include <string.h>

namespace {

// Each ring's slots and their size, by RWL_RING_*. A frame's buffer is half a page and an event's
// a whole one, so that each lies in one run of memory.
struct Shape {
	uint32_t slots;
	uint32_t size;
};
constexpr Shape kShapes[RWL_RINGS] = {{1024, 2048}, {1024, 2048}, {32, 128}, {64, 4096}};

constexpr uint64_t ringBytes(uint32_t slots)
{
	return sizeof(RwlRingState) + static_cast<uint64_t>(slots) * sizeof(RwlSlot);
}
// Where a ring lies in the control memory, behind the description, and its buffers in the data.
constexpr uint64_t ringAt(uint32_t ring)
{
	uint64_t at = (sizeof(RwlConfig) + RWL_RING_ALIGN - 1) / RWL_RING_ALIGN * RWL_RING_ALIGN;
	for (uint32_t r = 0; r < ring; r++)
		at += (ringBytes(kShapes[r].slots) + RWL_RING_ALIGN - 1) / RWL_RING_ALIGN * RWL_RING_ALIGN;
	return at;
}
constexpr uint64_t buffersAt(uint32_t ring)
{
	uint64_t at = 0;
	for (uint32_t r = 0; r < ring; r++)
		at += static_cast<uint64_t>(kShapes[r].slots) * kShapes[r].size;
	return at;
}
constexpr uint64_t kControlSize = ringAt(RWL_RINGS);
constexpr uint64_t kDataSize = buffersAt(RWL_RINGS);

// The smaller of the guests' pages: an arm64 guest's have 16 KiB, which its headers give no
// constant for.
constexpr uint32_t kPage = 4096;

// Lets the device read and write the machine's memory. macOS 11 has only the older method, which later
// SDKs deprecate for its new name.
void masterBus(IOPCIDevice *device, bool on)
{
#if RWLN_MACOS >= 12
	device->setBusLeadEnable(on);
#else
	device->setBusMasterEnable(on);
#endif
}

constexpr bool fits(uint32_t ring, uint32_t most)
{
	return kShapes[ring].size >= most && kShapes[ring].size <= kPage &&
	       buffersAt(ring) % kShapes[ring].size == 0;
}
static_assert(fits(RWL_RING_TRANSMIT, RWL_FRAME_MAX) && fits(RWL_RING_RECEIVE, RWL_FRAME_MAX) &&
                  fits(RWL_RING_REQUEST, RWL_REQUEST_MAX) && fits(RWL_RING_EVENT, RWL_EVENT_MAX),
              "a slot is too small, or crosses a page");

} // namespace

bool RwlnMemory::make(IOPCIDevice *pci, vm_size_t size, bool contiguous)
{
	buffer = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
	    kernel_task, kIODirectionInOut | (contiguous ? kIOMemoryPhysicallyContiguous : 0), size,
	    ~static_cast<mach_vm_address_t>(PAGE_MASK_64));
	if (!buffer || buffer->prepare() != kIOReturnSuccess)
		return false;
	prepared = true;
	base = static_cast<uint8_t *>(buffer->getBytesNoCopy());
	bzero(base, size);
	IOMapper *mapper = IOMapper::copyMapperForDevice(pci);
	command = IODMACommand::withSpecification(kIODMACommandOutputHost64, 64, 0,
	                                          IODMACommand::kMapped, 0, 1, mapper);
	OSSafeReleaseNULL(mapper);
	return command && command->setMemoryDescriptor(buffer) == kIOReturnSuccess;
}

void RwlnMemory::drop()
{
	if (command)
		command->clearMemoryDescriptor();
	OSSafeReleaseNULL(command);
	if (prepared)
		buffer->complete();
	prepared = false;
	base = nullptr;
	OSSafeReleaseNULL(buffer);
}

uint64_t RwlnMemory::address(uint64_t offset, uint64_t &run) const
{
	IODMACommand::Segment64 segment = {};
	UInt32 count = 1;
	UInt64 at = offset;
	run = 0;
	if (command->genIOVMSegments(&at, &segment, &count) != kIOReturnSuccess || count != 1)
		return 0;
	run = segment.fLength;
	return segment.fIOVMAddr;
}

uint8_t *RwlnDevice::buffers(uint32_t ring, uint32_t slot) const
{
	return data.bytes() + buffersAt(ring) + static_cast<uint64_t>(slot) * kShapes[ring].size;
}

const char *RwlnDevice::open(IOPCIDevice *provider)
{
	device = provider;
	device->retain();
	device->setMemoryEnable(true);
	masterBus(device, true);
	map = device->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0);
	if (!map || map->getLength() < RWL_BAR_SIZE)
		return "its registers are not mapped";
	registers = reinterpret_cast<uint8_t *>(map->getVirtualAddress());
	if (read(RWL_REG_MAGIC) != RWL_MAGIC)
		return "it is another device";
	if (read(RWL_REG_VERSION) != RWL_VERSION)
		return "the host speaks another version of the wire: the kext and the host must come from "
		       "one build";
	const uint32_t low = read(RWL_REG_ADDRESS_LO), high = read(RWL_REG_ADDRESS_HI);
	memcpy(station, &low, 4);
	memcpy(station + 4, &high, 2);
	if ((station[0] & 1) != 0 || (low | (high & 0xffff)) == 0)
		return "its address is no station's";
	for (int i = 0; vector < 0; i++) {
		int type = 0;
		if (device->getInterruptType(i, &type) != kIOReturnSuccess)
			return "it has no message-signalled interrupt";
		if (type & (kIOInterruptTypePCIMessaged | kIOInterruptTypePCIMessagedX))
			vector = i;
	}
	if (!control.make(device, kControlSize, true) || !data.make(device, kDataSize, false))
		return "there is no memory for its rings";
	return nullptr;
}

const char *RwlnDevice::start()
{
	stop();
	uint64_t run = 0;
	const uint64_t at = control.address(0, run);
	if (run < kControlSize)
		return "its rings do not lie in one run of memory";
	bzero(control.bytes(), kControlSize);
	auto *config = reinterpret_cast<RwlConfig *>(control.bytes());
	config->version = RWL_VERSION;
	config->rings = RWL_RINGS;
	uint64_t from = 0, address = 0;
	run = 0;
	for (uint32_t r = 0; r < RWL_RINGS; r++) {
		config->ring[r].address = at + ringAt(r);
		config->ring[r].slots = kShapes[r].slots;
		config->ring[r].slot_size = kShapes[r].size;
		auto *state = reinterpret_cast<RwlRingState *>(control.bytes() + ringAt(r));
		auto *slots = reinterpret_cast<RwlSlot *>(state + 1);
		for (uint32_t i = 0; i < kShapes[r].slots; i++) {
			const uint64_t offset = buffersAt(r) + static_cast<uint64_t>(i) * kShapes[r].size;
			if (offset >= from + run) {
				from = offset;
				address = data.address(offset, run);
			}
			if (offset + kShapes[r].size > from + run)
				return "a slot's buffer does not lie in one run of memory";
			slots[i].address = address + (offset - from);
		}
		// Neither side waits yet: both indices a ring's end waits past are behind it.
		state->space_at = state->wake_at = ~0u;
		if (r == RWL_RING_TRANSMIT)
			transmit.begin(state, slots, kShapes[r].slots);
		else if (r == RWL_RING_REQUEST)
			request.begin(state, slots, kShapes[r].slots);
		else if (r == RWL_RING_RECEIVE)
			receive.begin(state, slots, kShapes[r].slots, kShapes[r].size);
		else
			event.begin(state, slots, kShapes[r].slots, kShapes[r].size);
	}
	write(RWL_REG_CONFIG_LO, static_cast<uint32_t>(at));
	write(RWL_REG_CONFIG_HI, static_cast<uint32_t>(at >> 32));
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	write(RWL_REG_CONTROL, RWL_CONTROL_START);
	started = read(RWL_REG_STATUS) == RWL_STATUS_RUNNING;
	return started ? nullptr : "it refused its rings";
}

void RwlnDevice::stop()
{
	if (!registers)
		return;
	// Also a device a boot before this one left running.
	write(RWL_REG_CONTROL, RWL_CONTROL_STOP);
	(void)read(RWL_REG_STATUS); // the stop is done before the memory is anything else's
	started = linked = false;
}

void RwlnDevice::close()
{
	if (registers)
		stop();
	registers = nullptr;
	OSSafeReleaseNULL(map);
	control.drop();
	data.drop();
	if (device)
		masterBus(device, false);
	OSSafeReleaseNULL(device);
	vector = -1;
}
