#include "RwlnDevice.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/IOMapper.h>
#include <string.h>

#if RWLN_MACOS >= 27
#include <IOKit/IODeviceTreeSupport.h>

#include "RwlnAddress.hpp"
#endif

namespace {

// The Wi-Fi's rings. A frame's buffer is half a page and an event's a whole one, so that each lies in
// one run of memory.
constexpr RwlnSide::Shape kShapes[RWL_RINGS] = {{1024, 2048}, {1024, 2048}, {32, 128}, {64, 4096}};
constexpr RwlnSide::Registers kRegisters = {RWL_REG_CONFIG_LO, RWL_REG_CONFIG_HI, RWL_REG_CONTROL,
                                            RWL_REG_STATUS, RWL_REG_DOORBELL};
#if RWLN_AWDL
// AWDL's, whose requests carry a frame's records.
constexpr RwlnSide::Shape kAwdlShapes[RWL_RINGS] = {{256, 2048}, {256, 2048}, {16, 2048}, {64, 4096}};
constexpr RwlnSide::Registers kAwdlRegisters = {RWL_REG_AWDL_CONFIG_LO, RWL_REG_AWDL_CONFIG_HI,
                                                RWL_REG_AWDL_CONTROL, RWL_REG_AWDL_STATUS,
                                                RWL_REG_AWDL_DOORBELL};
#endif

#if RWLN_MACOS >= 27
// The address the device tree has for the station in place of the host's (RwlnAddress.hpp).
void pickAddress(uint8_t station[6])
{
	IORegistryEntry *const chosen = IORegistryEntry::fromPath("/chosen", gIODTPlane);
	if (!chosen)
		return;
	OSObject *held[2] = {chosen->copyProperty(RGFX_WIFI_ADDRESS_PROPERTY),
	                     chosen->copyProperty(RGFX_ECID_PROPERTY)};
	const OSData *const named = OSDynamicCast(OSData, held[0]), *const ecid = OSDynamicCast(OSData, held[1]);
	rwlnPickAddress(named ? named->getBytesNoCopy() : nullptr, named ? named->getLength() : 0,
	                ecid ? ecid->getBytesNoCopy() : nullptr, ecid ? ecid->getLength() : 0, station);
	OSSafeReleaseNULL(held[0]);
	OSSafeReleaseNULL(held[1]);
	chosen->release();
}
#endif

constexpr uint64_t ringBytes(uint32_t slots)
{
	return sizeof(RwlRingState) + static_cast<uint64_t>(slots) * sizeof(RwlSlot);
}
// Where a ring lies in the control memory, behind the description, and its buffers in the data; for
// RWL_RINGS, how much there is of each.
constexpr uint64_t ringAt(const RwlnSide::Shape *shapes, uint32_t ring)
{
	uint64_t at = (sizeof(RwlConfig) + RWL_RING_ALIGN - 1) / RWL_RING_ALIGN * RWL_RING_ALIGN;
	for (uint32_t r = 0; r < ring; r++)
		at += (ringBytes(shapes[r].slots) + RWL_RING_ALIGN - 1) / RWL_RING_ALIGN * RWL_RING_ALIGN;
	return at;
}
constexpr uint64_t buffersAt(const RwlnSide::Shape *shapes, uint32_t ring)
{
	uint64_t at = 0;
	for (uint32_t r = 0; r < ring; r++)
		at += static_cast<uint64_t>(shapes[r].slots) * shapes[r].size;
	return at;
}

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

constexpr bool fits(const RwlnSide::Shape *shapes, uint32_t ring, uint32_t most)
{
	// Not 0: `shapes[ring].size`, asked before; and a constant, worked out as this is built.
	return shapes[ring].size >= most && shapes[ring].size <= kPage &&
	       buffersAt(shapes, ring) % shapes[ring].size == 0;
}
constexpr bool fit(const RwlnSide::Shape *shapes, uint32_t request, uint32_t event)
{
	return fits(shapes, RWL_RING_TRANSMIT, RWL_FRAME_MAX) &&
	       fits(shapes, RWL_RING_RECEIVE, RWL_FRAME_MAX) && fits(shapes, RWL_RING_REQUEST, request) &&
	       fits(shapes, RWL_RING_EVENT, event);
}
static_assert(fit(kShapes, RWL_REQUEST_MAX, RWL_EVENT_MAX), "a slot is too small, or crosses a page");
#if RWLN_AWDL
static_assert(fit(kAwdlShapes, RWL_AWDL_REQUEST_MAX, RWL_AWDL_EVENT_MAX),
              "a slot of AWDL's is too small, or crosses a page");
#endif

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

uint8_t *RwlnSide::buffers(uint32_t ring, uint32_t slot) const
{
	return data.bytes() + buffersAt(shapes, ring) + static_cast<uint64_t>(slot) * shapes[ring].size;
}

bool RwlnSide::make(IOPCIDevice *pci, uint8_t *deviceRegisters, const Registers &side,
                    const Shape *ringShapes)
{
	registers = deviceRegisters;
	at = side;
	shapes = ringShapes;
	return control.make(pci, ringAt(shapes, RWL_RINGS), true) &&
	       data.make(pci, buffersAt(shapes, RWL_RINGS), false);
}

void RwlnSide::drop()
{
	stop();
	registers = nullptr;
	shapes = nullptr;
	control.drop();
	data.drop();
}

const char *RwlnSide::start()
{
	stop();
	if (!shapes)
		return "it has no rings";
	const uint64_t size = ringAt(shapes, RWL_RINGS);
	uint64_t run = 0;
	const uint64_t base = control.address(0, run);
	if (run < size)
		return "its rings do not lie in one run of memory";
	bzero(control.bytes(), size);
	auto *config = reinterpret_cast<RwlConfig *>(control.bytes());
	config->version = RWL_VERSION;
	config->rings = RWL_RINGS;
	uint64_t from = 0, address = 0;
	run = 0;
	for (uint32_t r = 0; r < RWL_RINGS; r++) {
		const Shape shape = shapes[r];
		config->ring[r].address = base + ringAt(shapes, r);
		config->ring[r].slots = shape.slots;
		config->ring[r].slot_size = shape.size;
		auto *state = reinterpret_cast<RwlRingState *>(control.bytes() + ringAt(shapes, r));
		auto *slots = reinterpret_cast<RwlSlot *>(state + 1);
		for (uint32_t i = 0; i < shape.slots; i++) {
			const uint64_t offset = buffersAt(shapes, r) + static_cast<uint64_t>(i) * shape.size;
			if (offset >= from + run) {
				from = offset;
				address = data.address(offset, run);
			}
			if (offset + shape.size > from + run)
				return "a slot's buffer does not lie in one run of memory";
			slots[i].address = address + (offset - from);
		}
		// Neither side waits yet: both indices a ring's end waits past are behind it.
		state->space_at = state->wake_at = ~0u;
		if (r == RWL_RING_TRANSMIT)
			transmit.begin(state, slots, shape.slots);
		else if (r == RWL_RING_REQUEST)
			request.begin(state, slots, shape.slots);
		else if (r == RWL_RING_RECEIVE)
			receive.begin(state, slots, shape.slots, shape.size);
		else
			event.begin(state, slots, shape.slots, shape.size);
	}
	write(at.configLo, static_cast<uint32_t>(base));
	write(at.configHi, static_cast<uint32_t>(base >> 32));
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	write(at.control, RWL_CONTROL_START);
	started = read(at.status) == RWL_STATUS_RUNNING;
	return started ? nullptr : "it refused its rings";
}

void RwlnSide::stop()
{
	if (!registers || !shapes)
		return;
	// Also a device a boot before this one left running.
	write(at.control, RWL_CONTROL_STOP);
	(void)read(at.status); // the stop is done before the memory is anything else's
	started = false;
}

void rwlnTell(IOPCIDevice *device, uint32_t word)
{
	const bool enabled = device->setMemoryEnable(true);
	if (IOMemoryMap *map = device->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0)) {
		auto *registers = reinterpret_cast<volatile uint32_t *>(map->getVirtualAddress());
		if (map->getLength() >= RWL_BAR_SIZE && registers[RWL_REG_MAGIC / 4] == RWL_MAGIC &&
		    registers[RWL_REG_VERSION / 4] == RWL_VERSION)
			registers[RWL_REG_DRIVER / 4] = word;
		map->release();
	}
	device->setMemoryEnable(enabled);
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
#if RWLN_MACOS >= 27
	memcpy(given, station, 6);
	pickAddress(station);
#endif
	for (int i = 0; vector < 0; i++) {
		int type = 0;
		if (device->getInterruptType(i, &type) != kIOReturnSuccess)
			return "it has no message-signalled interrupt";
		if (type & (kIOInterruptTypePCIMessaged | kIOInterruptTypePCIMessagedX))
			vector = i;
	}
#if RWLN_AWDL
	if (awdlOffered())
		write(RWL_REG_AWDL_CONTROL, RWL_CONTROL_STOP); // also one a boot before this one left running
#endif
	if (!make(device, registers, kRegisters, kShapes))
		return "there is no memory for its rings";
	return nullptr;
}

#if RWLN_AWDL
bool RwlnDevice::makeAwdl()
{
	if (awdlOffered() && awdl.make(device, registers, kAwdlRegisters, kAwdlShapes))
		return true;
	awdl.drop();
	return false;
}
#endif

const char *RwlnDevice::start()
{
	linked = false;
	return RwlnSide::start();
}

void RwlnDevice::stop()
{
	RwlnSide::stop();
	linked = false;
}

void RwlnDevice::close()
{
#if RWLN_AWDL
	awdl.drop();
#endif
	drop();
	linked = false;
	OSSafeReleaseNULL(map);
	if (device)
		masterBus(device, false);
	OSSafeReleaseNULL(device);
	vector = -1;
}
