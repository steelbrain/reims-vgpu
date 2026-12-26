// The native test of RgfxKickGate.hpp: a kick signals the work loop's source only while the source
// is on the work loop, however the kicks and the close fall.
#include "RgfxKickGate.hpp"
#include "check.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

int main()
{
	// Shut as it is made (a start that fails before the source is on the work loop), and shut again
	// once closed (IOFramebuffer::stop's unregistrations, after the quiesce).
	RgfxKickGate gate = {};
	check(!rgfxKickBegin(gate), "no kick signals before the source is on the work loop");
	rgfxKickEnd(gate);
	rgfxKickOpen(gate);
	check(rgfxKickBegin(gate), "a kick signals while the source is on it");
	check(rgfxKickBegin(gate), "two kicks at once");
	// The close waits for both, and for nothing once they have ended.
	int pauses = 0;
	rgfxKickClose(gate, [&] {
		check(!rgfxKickBegin(gate), "none begins once the close has");
		rgfxKickEnd(gate);
		if (++pauses <= 2)
			rgfxKickEnd(gate);
	});
	check(pauses == 2, "the close returns as the last kick in flight ends");
	check(!rgfxKickBegin(gate), "none signals after the close");
	rgfxKickEnd(gate);
	rgfxKickClose(gate, [] { check(false, "a second close waits for nothing"); });

	// Kicks from several threads as the source is taken off, many times over: each that may signal
	// finds the source there until it ends.
	constexpr int kKickers = 3, kRounds = 20000;
	RgfxKickGate raced = {};
	std::atomic<bool> on{false}, over{false};
	std::atomic<unsigned> missed{0}, signalled{0};
	std::vector<std::thread> kickers;
	for (int i = 0; i < kKickers; i++)
		kickers.emplace_back([&] {
			while (!over.load(std::memory_order_relaxed)) {
				if (rgfxKickBegin(raced)) {
					signalled.fetch_add(1, std::memory_order_relaxed);
					if (!on.load(std::memory_order_relaxed))
						missed.fetch_add(1, std::memory_order_relaxed);
				}
				rgfxKickEnd(raced);
			}
		});
	for (int i = 0; i < kRounds; i++) {
		on.store(true, std::memory_order_relaxed);
		rgfxKickOpen(raced);
		for (unsigned from = signalled.load(); i % 64 == 0 && signalled.load() == from;)
			std::this_thread::yield();
		rgfxKickClose(raced, [] { std::this_thread::yield(); });
		on.store(false, std::memory_order_relaxed);
	}
	over = true;
	for (std::thread &t : kickers)
		t.join();
	check(signalled.load() != 0, "kicks signalled as the rounds ran");
	check(missed.load() == 0, "no kick signalled a source that was off the work loop");

	std::printf("kick_gate_test: %d checks\n", checks);
	return 0;
}
