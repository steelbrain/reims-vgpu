// The native test of RgfxDeviceBars.hpp, over a device of the test's own (tests/iokit). A device that
// says nothing of a mailbox, as QEMU's, has its registers read and written themselves, and nothing of
// the mailbox's runs: neither its page's protocol nor its port read, which a guest of another
// hypervisor than VMware's must never make. One that says its BAR 0 is the mailbox page is reached
// through that alone. The kext's sources reach the registers and the mailbox nowhere else.
#include "RgfxRegisterMailbox.hpp"
#include "check.hpp"
#include "kext_source.hpp"

#include <IOKit/pci/IOPCIDevice.h>

#include <filesystem>
#include <regex>
#include <string>

namespace {
// The mailbox's accesses, and the register each was of.
int mailboxCalls = 0;
uint32_t mailboxValues[1024];
} // namespace

// In the place of the kext's, which ask a host.
static uint32_t rgfxMailboxRead(volatile uint8_t *, uint32_t offset)
{
	mailboxCalls++;
	return mailboxValues[offset / 4];
}

static void rgfxMailboxWrite(volatile uint8_t *, uint32_t offset, uint32_t value)
{
	mailboxCalls++;
	mailboxValues[offset / 4] = value;
}

#include "RgfxDeviceBars.hpp"

namespace {
constexpr UInt64 kRegion = 1ull << 30;

void fill(uint32_t *registers)
{
	registers[RGFX_REG_MAGIC / 4] = RGFX_MAGIC;
	registers[RGFX_REG_VERSION / 4] = RGFX_VERSION;
	registers[RGFX_REG_REGION_SIZE_LO / 4] = static_cast<uint32_t>(kRegion);
	registers[RGFX_REG_REGION_SIZE_HI / 4] = static_cast<uint32_t>(kRegion >> 32);
}

// Starts on `pci` as both drivers do, then writes and reads a register: whether all of it went well,
// and in `*mailbox` what the start found.
bool drives(IOPCIDevice &pci, bool *mailbox)
{
	IOMemoryMap *map = nullptr;
	volatile UInt8 *registers = nullptr;
	IODeviceMemory *region = nullptr;
	UInt64 size = 0;
	if (!rgfxMapRegisters(&pci, "test", &map, &registers, mailbox) ||
	    !rgfxFindRegion(&pci, "test", registers, *mailbox, 4096, &region, &size) || size != kRegion)
		return false;
	rgfxDeviceWrite32(registers, RGFX_REG_STATUS, 7, *mailbox);
	return rgfxDeviceRead32(registers, RGFX_REG_STATUS, *mailbox) == 7;
}

void checkRegisters()
{
	for (const char *property : {static_cast<const char *>(nullptr), "AnotherProperty"}) {
		uint32_t registers[1024] = {};
		fill(registers);
		IOPCIDevice pci;
		pci.bar0.address = reinterpret_cast<uintptr_t>(registers);
		pci.bar2.length = kRegion;
		pci.property = property;
		bool mailbox = true;
		check(drives(pci, &mailbox), "a device without the property starts");
		check(!mailbox, "it has no mailbox");
		check(mailboxCalls == 0, "nothing of the mailbox's runs on it");
		check(registers[RGFX_REG_STATUS / 4] == 7, "its register is written itself");
		check(pci.asked == 1, "it is asked for its properties once");
	}
}

void checkMailbox()
{
	// A page of RAM whose first word is the mailbox's magic, not the device's.
	uint32_t page[1024] = {};
	page[0] = RGFX_MAILBOX_MAGIC;
	fill(mailboxValues);
	IOPCIDevice pci;
	pci.bar0.address = reinterpret_cast<uintptr_t>(page);
	pci.bar2.length = kRegion;
	pci.property = kRgfxMailboxProperty;
	bool mailbox = false;
	check(drives(pci, &mailbox) && mailbox, "a device with the property starts, on its mailbox");
	check(mailboxCalls == 6, "each of its accesses is the mailbox's");
	check(page[RGFX_REG_STATUS / 4] == 0, "and none is the page's own");
}

// The sources that call what `pattern` names.
std::string callers(const char *pattern)
{
	std::string out;
	const std::regex call(pattern);
	for (const auto &entry : std::filesystem::directory_iterator(RGFX_KEXT_SRC)) {
		const std::string name = entry.path().filename().string();
		const std::string suffix = entry.path().extension().string();
		if (name[0] != '.' && (suffix == ".cpp" || suffix == ".hpp") &&
		    std::regex_search(source(name.c_str()), call))
			out += name + " ";
	}
	return out;
}

void checkCallers()
{
	check(callers(R"(\brgfxMailbox(Read|Write)\s*\((?!volatile))") == "RgfxDeviceBars.hpp ",
	      "the mailbox is reached in RgfxDeviceBars.hpp alone");
	check(callers(R"(\b(rgfxBackdoor\w*|rgfxMailboxAccess|rgfxMailboxSlotAccess)\s*\()") ==
	          "RgfxRegisterMailbox.hpp ",
	      "its page and its port in RgfxRegisterMailbox.hpp alone");
	check(callers(R"(\brgfxRegisterRead32\s*\((?!const))") == "RgfxDeviceBars.hpp ",
	      "the registers are read in RgfxDeviceBars.hpp alone");
}
} // namespace

int main()
{
	checkRegisters();
	checkMailbox();
	checkCallers();
	std::printf("device_bars_test: OK (%d checks)\n", checks);
	return 0;
}
