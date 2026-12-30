/*
 * heap_home_tests: where a Shared heap's bytes lie (RgfxHeapHome.hpp), over a heap of the test's
 * own with two places for its bytes, part of the serialiser check (serializer_tests.cpp calls
 * rgfxHeapHomeTests; guest/bundle/Makefile `test`). No Metal: tools/heap_cases.m is the same rules
 * seen by an app in a guest.
 */

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "RgfxHeapHome.hpp"
#include "rgfx_test_ring.hpp" // CHECK, g_checks

void rgfxHeapHomeTests();

namespace {

constexpr uint8_t kPoison = 0xee; // what stands where the heap is not

// A heap of 4 words that has a place in the pool and one in the GPU's memory, and says which it is
// in. Each move leaves poison behind, so that who goes on at the old place is seen. A move waits
// at the gate while that is shut.
using Place = RgfxHeapHome::Place;

struct Heap : RgfxHeapHome::Moves {
	static constexpr size_t kWords = 4;
	std::atomic<uint32_t> pool[kWords], gpu[kWords];
	std::atomic<bool> onGpu{false};
	std::atomic<int> toGpus{0}, toShareds{0}, running{0};
	std::atomic<bool> refuses{false}, ended{false};
	std::atomic<bool> moving{false};
	std::mutex gateLock;
	std::condition_variable gateMoved;
	bool shut = false;
	int waiting = 0;
	std::shared_ptr<RgfxHeapHome> home = std::make_shared<RgfxHeapHome>(*this);

	Heap()
	{
		for (size_t i = 0; i < kWords; i++) {
			pool[i] = 0;
			gpu[i] = kPoison;
		}
	}
	void gate()
	{
		std::unique_lock<std::mutex> hold(gateLock);
		waiting++;
		gateMoved.notify_all();
		gateMoved.wait(hold, [this] { return !shut; });
		waiting--;
	}
	void setShut(bool now)
	{
		std::lock_guard<std::mutex> hold(gateLock);
		shut = now;
		gateMoved.notify_all();
	}
	void awaitWaiter()
	{
		std::unique_lock<std::mutex> hold(gateLock);
		gateMoved.wait(hold, [this] { return waiting != 0; });
	}
	bool toGpu(bool written) override
	{
		CHECK(!moving.exchange(true));
		CHECK(!onGpu && running == 0);
		gate();
		toGpus++;
		if (!refuses) {
			for (size_t i = 0; i < kWords; i++) {
				CHECK(written || pool[i] == 0); // said to be unwritten, it is zeroed and not copied
				gpu[i] = written ? pool[i].load() : 0;
				pool[i] = kPoison;
			}
			onGpu = true;
		}
		moving = false;
		return !refuses;
	}
	void toShared() override
	{
		CHECK(!moving.exchange(true));
		CHECK(onGpu);
		CHECK(running == 0 || ended); // no command buffer that names it still runs
		gate();
		toShareds++;
		for (size_t i = 0; i < kWords; i++) {
			pool[i] = gpu[i].load();
			gpu[i] = kPoison;
		}
		onGpu = false;
		moving = false;
	}
	bool waitsEnded() const override { return ended; }

	/// The GPU's work of a command buffer that runs with the heap at `place`: it adds one to a word at
	/// the place it was given at its commit.
	void add(Place place, size_t word)
	{
		CHECK(onGpu == (place == Place::gpu));
		(place == Place::gpu ? gpu : pool)[word]++;
	}
	/// A commit, up to where the host has it.
	Place commit(bool mayWait = false)
	{
		const Place place = home->enter(mayWait);
		if (place != Place::settled)
			running++;
		CHECK(!mayWait || place != Place::gpu);
		return place;
	}
	/// The host is done with it: `rgfxHostDone:` before any handler of the app's.
	void done(Place place)
	{
		if (place == Place::settled)
			return;
		running--;
		home->leave();
	}
};

// `act` on a thread of its own, and whether it has returned.
struct Aside {
	std::atomic<bool> over{false};
	std::thread thread;
	explicit Aside(std::function<void()> act)
	    : thread([this, act = std::move(act)] {
		      act();
		      over = true;
	      })
	{
	}
	~Aside() { join(); }
	void join()
	{
		if (thread.joinable())
			thread.join();
	}
	/// It has not returned, though it had the time to: false is a failure for certain, true is none
	/// seen.
	bool waits() const
	{
		std::this_thread::sleep_for(std::chrono::milliseconds(30));
		return !over;
	}
};

/// The heap goes at the first commit, stays for the next ones, and comes back once, at the first
/// ask, with its bytes, for good.
void test_home_goes_once_and_comes_back_once()
{
	Heap h;
	CHECK(!h.home->settled());
	for (int i = 0; i < 3; i++) {
		const Place entered = h.commit();
		CHECK(entered == Place::gpu && h.onGpu && h.toGpus == 1);
		h.add(entered, 1);
		h.done(entered);
	}
	h.home->settle();
	CHECK(h.home->settled() && !h.onGpu && h.toShareds == 1 && h.pool[1] == 3);
	for (int i = 0; i < 3; i++) {
		const Place entered = h.commit();
		CHECK(entered == Place::settled);
		h.add(entered, 1);
		h.done(entered);
		h.home->settle();
	}
	CHECK(h.toGpus == 1 && h.toShareds == 1 && h.pool[1] == 6);
}

/// One asked for its bytes before its first commit never moves, nor one that only command buffers name
/// that may wait for the app, though one that wrote it ended, nor one whose app lets it go.
void test_home_that_never_moves()
{
	Heap asked, waits, gone;
	asked.home->settle();
	CHECK(asked.commit() == Place::settled);
	for (int i = 0; i < 2; i++) {
		const Place held = waits.commit(true);
		CHECK(held == Place::pool && !waits.home->settled());
		waits.add(held, 0);
		waits.done(held);
	}
	waits.home->settle();
	CHECK(waits.pool[0] == 2);
	gone.home->drop();
	CHECK(gone.commit() == Place::settled);
	for (const Heap *h : {&asked, &waits, &gone})
		CHECK(h->home->settled() && h->toGpus == 0 && h->toShareds == 0);
}

/// One the GPU has no room for stays in the pool, and is not tried again.
void test_home_refused_by_the_gpu()
{
	Heap h;
	h.refuses = true;
	CHECK(h.commit() == Place::settled && h.home->settled() && h.toGpus == 1);
	h.refuses = false;
	CHECK(h.commit() == Place::settled && h.toGpus == 1);
	h.home->settle();
	CHECK(h.toShareds == 0);
}

/// An ask waits for every command buffer in flight that names the heap, and no more: the last one
/// to leave lets it go on, whichever of them it is.
void test_ask_waits_for_what_runs()
{
	Heap h;
	const Place a = h.commit(), b = h.commit();
	CHECK(a == Place::gpu && b == Place::gpu);
	Aside ask([&] {
		h.home->settle();
		CHECK(h.pool[0] == 1 && h.pool[1] == 1);
	});
	CHECK(ask.waits());
	h.add(b, 1);
	h.done(b);
	CHECK(ask.waits() && h.toShareds == 0);
	h.add(a, 0);
	h.done(a);
}

/// The last command buffer that leaves wakes the ask, which doesn't find out by itself a second later:
/// one of a few asks ends well before that, whatever else the computer does.
void test_ask_is_woken()
{
	bool soon = false;
	for (int tries = 0; tries < 8 && !soon; tries++) {
		Heap h;
		const Place runs = h.commit();
		Aside ask([&] { h.home->settle(); });
		CHECK(ask.waits());
		const auto left = std::chrono::steady_clock::now();
		h.done(runs);
		ask.join();
		soon = std::chrono::steady_clock::now() - left < std::chrono::milliseconds(300);
	}
	CHECK(soon);
}

/// A commit made while an ask waits for the ones before it goes after the move, in the pool.
void test_commit_behind_an_ask()
{
	Heap h;
	const Place first = h.commit();
	h.setShut(true);
	Aside ask([&] { h.home->settle(); });
	CHECK(ask.waits());
	Aside commit([&] {
		const Place entered = h.commit();
		CHECK(entered == Place::settled);
		h.add(entered, 2);
		h.done(entered);
	});
	CHECK(commit.waits());
	h.add(first, 2);
	h.done(first);
	h.awaitWaiter(); // in the move
	CHECK(commit.waits() && ask.waits());
	h.setShut(false);
	ask.join();
	commit.join();
	CHECK(h.pool[2] == 2 && h.toShareds == 1);
}

/// A commit that may wait for the app brings the heap back before the host can see it, once what
/// runs has ended; so no ask ever waits for one that waits for the app.
void test_commit_that_may_wait()
{
	Heap h;
	const Place runs = h.commit();
	std::atomic<bool> held{false};
	Aside commit([&] {
		CHECK(h.commit(true) == Place::settled);
		held = true;
	});
	CHECK(commit.waits() && !held);
	h.add(runs, 0);
	h.done(runs);
	while (!held)
		std::this_thread::yield();
	h.home->settle(); // at once, though that one still stands
	CHECK(h.pool[0] == 1 && h.toShareds == 1);
}

/// A heap that a command buffer kept in the pool, as that might wait for the app, goes to the GPU's
/// memory with its bytes at the first commit once none that names it is in flight, and no sooner; and an
/// ask while one still stands is answered at once, the heap in the pool for good.
void test_goes_once_nothing_waits()
{
	Heap h, asked;
	const Place held = h.commit(true), behind = h.commit();
	CHECK(held == Place::pool && behind == Place::pool && h.toGpus == 0);
	h.add(held, 0);
	h.done(held);
	const Place still = h.commit();
	CHECK(still == Place::pool);
	h.add(behind, 1);
	h.done(behind);
	h.add(still, 1);
	h.done(still);
	const Place goes = h.commit();
	CHECK(goes == Place::gpu && h.toGpus == 1);
	h.add(goes, 2);
	h.done(goes);
	h.home->settle();
	CHECK(h.pool[0] == 1 && h.pool[1] == 2 && h.pool[2] == 1 && h.toShareds == 1);

	const Place stands = asked.commit(true);
	asked.home->settle();
	CHECK(asked.commit() == Place::settled);
	asked.add(stands, 0);
	asked.done(stands);
	CHECK(asked.commit() == Place::settled && asked.toGpus == 0 && asked.pool[0] == 1);
}

/// Asks from many threads end after one move, and see its bytes.
void test_asks_from_many_threads()
{
	Heap h;
	const Place runs = h.commit();
	h.setShut(true);
	std::deque<Aside> asks;
	for (int i = 0; i < 8; i++)
		asks.emplace_back([&] {
			h.home->settle();
			CHECK(h.pool[3] == 1 && !h.onGpu);
		});
	h.add(runs, 3);
	h.done(runs);
	h.awaitWaiter();
	for (const Aside &ask : asks)
		CHECK(!ask.over);
	h.setShut(false);
	asks.clear();
	CHECK(h.toShareds == 1);
}

/// An ask that comes while the heap goes waits for that, then brings it back.
void test_ask_while_it_goes()
{
	Heap h;
	h.setShut(true);
	std::atomic<bool> entered{false};
	Aside commit([&] {
		const Place in = h.commit();
		CHECK(in == Place::gpu);
		entered = true;
		std::this_thread::sleep_for(std::chrono::milliseconds(30));
		h.add(in, 0);
		h.done(in);
	});
	h.awaitWaiter();
	Aside ask([&] {
		h.home->settle();
		// The commit entered first, or found the heap in the pool: either way no byte is lost.
		CHECK(!h.onGpu && h.home->settled());
	});
	CHECK(ask.waits() && !entered);
	h.setShut(false);
}

/// A completion handler that asks: its own command buffer has left, and those behind it, which run
/// on, end without the handlers' thread, on the ring's reader.
void test_handler_asks_while_later_ones_run()
{
	Heap h;
	const Place a = h.commit(), b = h.commit();
	std::atomic<bool> handler{false};
	std::thread reader([&] {
		h.add(a, 0);
		h.done(a);
		handler = true; // the handler's thread starts its handler, and this one reads on
		std::this_thread::sleep_for(std::chrono::milliseconds(30));
		h.add(b, 1);
		h.done(b);
	});
	while (!handler)
		std::this_thread::yield();
	h.home->settle();
	CHECK(h.pool[0] == 1 && h.pool[1] == 1);
	reader.join();
}

/// Where nobody takes completions any more, as the process exits, an ask ends all the same.
void test_ask_after_the_waits_end()
{
	Heap h;
	CHECK(h.commit() == Place::gpu);
	h.ended = true;
	h.home->settle();
	CHECK(h.home->settled() && h.toShareds == 1);
}

/// A buffer is made in the heap where that is, never in the middle of a move.
void test_place_while_it_moves()
{
	Heap h;
	CHECK(!h.home->place([](bool onGpu) { return onGpu; }));
	h.done(h.commit());
	CHECK(h.home->place([](bool onGpu) { return onGpu; }));
	h.setShut(true);
	Aside ask([&] { h.home->settle(); });
	h.awaitWaiter();
	Aside make([&] { CHECK(!h.home->place([](bool onGpu) { return onGpu; })); });
	CHECK(make.waits());
	bool freed = false; // a buffer's going waits for no move
	h.home->locked([&] { freed = true; });
	CHECK(freed && !make.over);
	h.setShut(false);
}

/// Command buffers that name two heaps, entered in the order of their serials, with asks for either:
/// none waits for good, no word is lost, and nothing is done where the heap is not.
void test_homes_under_load()
{
	std::mt19937 seeds(1);
	for (int round = 0; round < 60; round++) {
		Heap first, second;
		CHECK(first.home->serial() < second.home->serial());
		Heap *const heaps[] = {&first, &second};
		constexpr int kThreads = 4, kCommits = 24;
		std::atomic<uint32_t> want[2] = {0, 0}, pooled[2] = {0, 0}; // commits, and those in the pool

		// The host: one thread that runs what was committed, in order, and never waits for an app.
		struct Work {
			bool names[2];
			Place entered[2];
			size_t word;
		};
		std::mutex lock;
		std::condition_variable moved;
		std::deque<Work> ring;
		bool over = false;
		std::thread host([&] {
			for (;;) {
				std::unique_lock<std::mutex> hold(lock);
				moved.wait(hold, [&] { return over || !ring.empty(); });
				if (ring.empty())
					return;
				const Work w = ring.front();
				ring.pop_front();
				hold.unlock();
				for (int i = 0; i < 2; i++)
					if (w.names[i] && w.entered[i] != Place::settled)
						heaps[i]->add(w.entered[i], w.word);
				for (int i = 0; i < 2; i++)
					if (w.names[i])
						heaps[i]->done(w.entered[i]);
			}
		});
		std::vector<std::thread> apps;
		for (int t = 0; t < kThreads; t++)
			apps.emplace_back([&, t, seed = seeds()] {
				std::mt19937 dice(seed);
				for (int n = 0; n < kCommits; n++) {
					const unsigned which = 1 + dice() % 3; // the first, the second or both
					const bool mayWait = dice() % 40 == 0;
					Work w{{(which & 1) != 0, (which & 2) != 0}, {Place::settled, Place::settled}, size_t(t)};
					for (int i = 0; i < 2; i++)
						if (w.names[i]) {
							w.entered[i] = heaps[i]->commit(mayWait);
							want[i]++;
							if (w.entered[i] == Place::pool)
								pooled[i]++;
							// In the pool the CPU's bytes are the GPU's: its work is seen at once.
							if (w.entered[i] == Place::settled)
								heaps[i]->add(Place::settled, w.word);
						}
					{
						std::lock_guard<std::mutex> hold(lock);
						ring.push_back(w);
					}
					moved.notify_one();
					if (dice() % 30 == 0) {
						Heap &h = *heaps[dice() % 2];
						h.home->settle();
						CHECK(!h.onGpu && h.pool[t] != kPoison);
					}
				}
			});
		for (std::thread &app : apps)
			app.join();
		{
			std::lock_guard<std::mutex> hold(lock);
			over = true;
		}
		moved.notify_one();
		// The bytes in the pool, and where they are too few, how it came.
		const auto counted = [&](int i, uint32_t least, const char *when) {
			uint32_t got = 0;
			for (const std::atomic<uint32_t> &word : heaps[i]->pool)
				got += word;
			if (got < least || got > want[i])
				std::fprintf(stderr,
				             "heap %d of round %d, %s: %u of %u commits counted, at least %u wanted, "
				             "%u ran in the pool; moves %d out, %d back\n",
				             i, round, when, got, want[i].load(), least, pooled[i].load(),
				             heaps[i]->toGpus.load(), heaps[i]->toShareds.load());
			return got >= least && got <= want[i];
		};
		// An ask waits for what runs with the heap in the GPU's memory. A command buffer that entered
		// it in the pool, as one that may wait was there first, may still run: it is seen at its end.
		for (int i = 0; i < 2; i++) {
			heaps[i]->home->settle();
			CHECK(counted(i, want[i] - pooled[i], "asked for"));
		}
		host.join();
		for (int i = 0; i < 2; i++) {
			CHECK(counted(i, want[i], "all done"));
			CHECK(heaps[i]->toGpus <= 1 && heaps[i]->toShareds <= 1);
		}
	}
}

} // namespace

void rgfxHeapHomeTests()
{
	test_home_goes_once_and_comes_back_once();
	test_home_that_never_moves();
	test_home_refused_by_the_gpu();
	test_ask_waits_for_what_runs();
	test_ask_is_woken();
	test_commit_behind_an_ask();
	test_commit_that_may_wait();
	test_goes_once_nothing_waits();
	test_asks_from_many_threads();
	test_ask_while_it_goes();
	test_handler_asks_while_later_ones_run();
	test_ask_after_the_waits_end();
	test_place_while_it_moves();
	test_homes_under_load();
}
