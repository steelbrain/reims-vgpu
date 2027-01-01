// The native test of RgfxRegisterMailbox.hpp's slots. With a host that takes them, several threads'
// accesses each get the answer of their own, and a thread's read sees the write it made before.
// With none, an access answers all ones once it is late, and leaves its slot free. One the host has
// taken is waited for however late. One whose host goes (its magic), or whose slot a host that
// starts over the page clears, answers all ones at once.
#include "RgfxRegisterMailbox.hpp"
#include "check.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
struct Page {
	alignas(64) uint32_t words[1024] = {};

	Page() { __atomic_store_n(&words[0], RGFX_MAILBOX_MAGIC, __ATOMIC_RELEASE); }

	volatile uint8_t *bytes() { return reinterpret_cast<volatile uint8_t *>(words); }
	uint32_t *slot(uint32_t i)
	{
		return &words[(RGFX_MAILBOX_SLOTS_OFFSET + i * RGFX_MAILBOX_SLOT_SIZE) / 4];
	}
	uint32_t state(uint32_t i) { return __atomic_load_n(slot(i), __ATOMIC_ACQUIRE); }
	void set(uint32_t i, uint32_t state) { __atomic_store_n(slot(i), state, __ATOMIC_RELEASE); }

	bool allFree()
	{
		for (uint32_t i = 0; i < RGFX_MAILBOX_SLOTS; i++)
			if (state(i) != kRgfxSlotFree)
				return false;
		return true;
	}
	// Whether the host took slot `i`, posted.
	bool take(uint32_t i)
	{
		uint32_t posted = kRgfxSlotPosted;
		return __atomic_compare_exchange_n(slot(i), &posted, kRgfxSlotBusy, false,
		                                   __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
	}
};

bool never()
{
	return false;
}

bool always()
{
	return true;
}

void checkThreads()
{
	Page page;
	uint32_t registers[8] = {};
	std::atomic<bool> stop{false};
	std::thread host([&] {
		while (!stop.load()) {
			for (uint32_t i = 0; i < RGFX_MAILBOX_SLOTS; i++) {
				if (!page.take(i))
					continue;
				uint32_t *slot = page.slot(i);
				uint32_t &reg = registers[slot[2] / 4];
				if (slot[1] == kRgfxMailboxWrite)
					reg = slot[3];
				else
					slot[3] = reg;
				page.set(i, kRgfxSlotDone);
			}
		}
	});
	std::atomic<uint32_t> wrong{0};
	std::vector<std::thread> guests;
	for (uint32_t t = 0; t < 8; t++)
		guests.emplace_back([&, t] {
			for (uint32_t n = 1; n <= 2000; n++) {
				const uint32_t value = (t << 24) | n;
				rgfxMailboxSlotAccess(page.bytes(), kRgfxMailboxWrite, t * 4, value, never);
				wrong += rgfxMailboxSlotAccess(page.bytes(), kRgfxMailboxRead, t * 4, 0, never) != value;
			}
		});
	for (std::thread &t : guests)
		t.join();
	stop.store(true);
	host.join();
	check(wrong == 0, "each thread reads back what it wrote before");
	check(page.allFree(), "every slot is free again");
}

void checkNoHost()
{
	Page page;
	check(rgfxMailboxSlotAccess(page.bytes(), kRgfxMailboxRead, 0, 0, always) == 0xffffffffu,
	      "an access nothing takes answers all ones once it is late");
	check(page.allFree(), "and leaves its slot free");
	for (uint32_t i = 0; i < RGFX_MAILBOX_SLOTS; i++)
		page.set(i, kRgfxSlotBusy);
	check(rgfxMailboxSlotAccess(page.bytes(), kRgfxMailboxRead, 0, 0, always) == 0xffffffffu,
	      "so does one that finds no free slot");
}

// The answer to a read whose slot `act` changes once the guest's `asks`th look finds it posted: the
// guest asks `late` once a look.
template <typename Act>
uint32_t readAs(Page &page, bool late, Act act)
{
	uint32_t looks = 0;
	return rgfxMailboxSlotAccess(page.bytes(), kRgfxMailboxRead, 0, 0, [&] {
		if (++looks == 3)
			act();
		return late && looks >= 3;
	});
}

void checkHostGoes()
{
	Page page;
	check(readAs(page, false, [&] { __atomic_store_n(&page.words[0], 0u, __ATOMIC_RELEASE); }) ==
	          0xffffffffu,
	      "an access whose host's magic goes answers all ones");
	check(page.allFree(), "and leaves its slot free");
	Page cleared;
	check(readAs(cleared, false, [&] { cleared.set(0, kRgfxSlotFree); }) == 0xffffffffu,
	      "so does one whose slot a new host clears");
}

void checkBusy()
{
	Page page;
	std::thread host;
	// The host takes the slot as the access grows late, and answers it later.
	const uint32_t answer = readAs(page, true, [&] {
		check(page.take(0), "the access is posted");
		host = std::thread([&] {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
			page.slot(0)[3] = 42;
			page.set(0, kRgfxSlotDone);
		});
	});
	host.join();
	check(answer == 42, "an access the host took is waited for, however late");
	check(page.allFree(), "and leaves its slot free");
}
} // namespace

int main()
{
	checkThreads();
	checkNoHost();
	checkHostGoes();
	checkBusy();
	std::printf("register_mailbox_test: %d checks passed\n", checks);
	return 0;
}
