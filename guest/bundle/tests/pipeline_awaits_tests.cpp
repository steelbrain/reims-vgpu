/*
 * pipeline_awaits_tests: the calls an asynchronous pipeline create's handler waits for
 * (RgfxPipelineAwaits.hpp), against a kext of the test's own: each runs once and after its answer,
 * whichever thread takes the answer; hundreds at once keep one thread waiting and no more of the
 * kext's slots than they may; and each still runs where the kext has no slot or refuses the wait, the
 * device stops or the context's slots are dropped.
 * Part of the serialiser check (serializer_tests.cpp calls rgfxPipelineAwaitsTests). No Metal.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "RgfxPipelineAwaits.hpp"
#include "rgfx_test_ring.hpp" // CHECK, g_checks

void rgfxPipelineAwaitsTests();

namespace {

// The kext's deferred answers for one context, and the threads the awaits asked for.
struct Kext {
	std::mutex lock;
	std::condition_variable changed;
	std::mutex takeLock;
	std::set<uint64_t> waiting, ready;
	std::vector<uint64_t> asked; // the pipelines, in the order posted
	uint64_t seqno = 100;
	size_t slots = 64;
	size_t mostHeld = 0;
	int sleepers = 0, mostSleepers = 0, waits = 0;
	bool stopped = false;
	// Does not take the wait for any answer.
	bool refuses = false;
	// Answers each post, and has another thread take the answer, before the post returns.
	bool early = false;
	RgfxPipelineAwaits awaits;
	std::vector<std::thread> threads;

	Kext() : awaits(RgfxAwaitRoute{&post, &wait, &take, this}) {}
	~Kext() { join(); }

	static RgfxAwaitPost post(void *context, uint64_t obj_id, uint64_t *out_seqno)
	{
		Kext *k = static_cast<Kext *>(context);
		bool early = false;
		{
			std::lock_guard<std::mutex> hold(k->lock);
			if (k->stopped)
				return RgfxAwaitPost::kRefused;
			const size_t held = k->waiting.size() + k->ready.size();
			if (held >= k->slots)
				return RgfxAwaitPost::kFull;
			*out_seqno = ++k->seqno;
			k->asked.push_back(obj_id);
			early = k->early;
			(early ? k->ready : k->waiting).insert(*out_seqno);
			k->mostHeld = std::max(k->mostHeld, held + 1);
		}
		if (early)
			std::thread([k] { take(k); }).join();
		return RgfxAwaitPost::kPosted;
	}

	static RgfxAwaitWait wait(void *context)
	{
		Kext *k = static_cast<Kext *>(context);
		std::unique_lock<std::mutex> hold(k->lock);
		k->waits++;
		if (k->refuses)
			return RgfxAwaitWait::kRefused;
		k->mostSleepers = std::max(k->mostSleepers, ++k->sleepers);
		k->changed.wait(hold, [k] { return k->stopped || !k->ready.empty() || k->waiting.empty(); });
		k->sleepers--;
		return k->stopped          ? RgfxAwaitWait::kEnded
		       : !k->ready.empty() ? RgfxAwaitWait::kAnswered
		                           : RgfxAwaitWait::kNone;
	}

	static void take(void *context)
	{
		Kext *k = static_cast<Kext *>(context);
		std::lock_guard<std::mutex> one(k->takeLock);
		std::set<uint64_t> taken;
		{
			std::lock_guard<std::mutex> hold(k->lock);
			taken.swap(k->ready);
		}
		for (uint64_t seqno : taken)
			k->awaits.answered(seqno);
	}

	// The device answers its oldest post, or every one it has.
	void answer(bool all = false)
	{
		std::lock_guard<std::mutex> hold(lock);
		while (!waiting.empty()) {
			ready.insert(*waiting.begin());
			waiting.erase(waiting.begin());
			if (!all)
				break;
		}
		changed.notify_all();
	}

	void stop()
	{
		std::lock_guard<std::mutex> hold(lock);
		stopped = true;
		changed.notify_all();
	}

	// The context's slots, gone unanswered.
	void drop()
	{
		std::lock_guard<std::mutex> hold(lock);
		waiting.clear();
		changed.notify_all();
	}

	size_t held()
	{
		std::lock_guard<std::mutex> hold(lock);
		return waiting.size() + ready.size();
	}

	RgfxPipelineAwaits::Spawn spawn()
	{
		return [this](RgfxPipelineAwaits::Run run) {
			std::lock_guard<std::mutex> hold(lock);
			threads.emplace_back(run);
		};
	}

	// Waits for every thread asked for, those they ask for among them.
	void join()
	{
		for (;;) {
			std::vector<std::thread> some;
			{
				std::lock_guard<std::mutex> hold(lock);
				some.swap(threads);
			}
			if (some.empty())
				return;
			for (std::thread &t : some)
				t.join();
		}
	}
};

bool soon(const std::function<bool()> &done)
{
	for (int i = 0; i < 10000; i++) {
		if (done())
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	return done();
}

void test_a_call_runs_once_after_its_answer()
{
	Kext k;
	std::atomic<int> ran{0};
	k.awaits.await(7, [&] { ran++; }, k.spawn());
	CHECK(k.asked == std::vector<uint64_t>{7} && k.awaits.pending() == 1);
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	CHECK(ran == 0);
	k.answer();
	CHECK(soon([&] { return ran == 1; }));
	k.join();
	CHECK(ran == 1 && k.awaits.pending() == 0 && k.sleepers == 0);
	// The thread went with the last one open: the next has its own.
	k.awaits.await(8, [&] { ran++; }, k.spawn());
	k.answer();
	k.join();
	CHECK(ran == 2);
}

void test_hundreds_keep_one_thread_and_their_share_of_the_slots()
{
	constexpr int kMany = 400;
	Kext k;
	std::vector<std::atomic<int>> ran(kMany);
	for (int i = 0; i < kMany; i++)
		k.awaits.await(1000 + i, [&ran, i] { ran[i]++; }, k.spawn());
	CHECK(k.held() == RgfxPipelineAwaits::kOpen && k.awaits.pending() == kMany);
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	{
		std::lock_guard<std::mutex> hold(k.lock);
		CHECK(k.threads.size() == 1 && k.sleepers == 1);
	}
	CHECK(soon([&] {
		k.answer();
		return k.awaits.pending() == 0;
	}));
	k.join();
	for (const std::atomic<int> &one : ran)
		CHECK(one == 1);
	CHECK(k.mostHeld == RgfxPipelineAwaits::kOpen && k.mostSleepers == 1);
	// Each pipeline asked for once, those first open in their order.
	CHECK(k.asked.size() == static_cast<size_t>(kMany));
	for (size_t i = 0; i < RgfxPipelineAwaits::kOpen; i++)
		CHECK(k.asked[i] == 1000 + i);
	CHECK(std::set<uint64_t>(k.asked.begin(), k.asked.end()).size() == k.asked.size());
}

// Many threads ask at once, as many creates do, while the device answers.
void test_threads_ask_as_answers_come()
{
	Kext k;
	std::atomic<int> ran{0};
	std::atomic<bool> asking{true};
	std::thread device([&] {
		while (asking || k.awaits.pending() != 0)
			k.answer();
	});
	std::vector<std::thread> askers;
	for (int t = 0; t < 8; t++)
		askers.emplace_back([&] {
			for (int i = 0; i < 100; i++)
				k.awaits.await(1, [&] { ran++; }, k.spawn());
		});
	for (std::thread &t : askers)
		t.join();
	asking = false;
	device.join();
	k.join();
	CHECK(ran == 800 && k.mostSleepers == 1);
	CHECK(k.mostHeld <= RgfxPipelineAwaits::kOpen);
}

void test_an_answer_taken_before_its_post_returns()
{
	Kext k;
	k.early = true;
	int ran = 0;
	k.awaits.await(7, [&] { ran++; }, k.spawn());
	CHECK(ran == 1 && k.awaits.pending() == 0 && k.waits == 0);
}

void test_an_answer_another_thread_takes()
{
	Kext k;
	std::atomic<int> ran{0};
	k.awaits.await(7, [&] { ran++; }, k.spawn());
	{
		// Before the waiting thread looks, as a create's ask takes every answer.
		std::lock_guard<std::mutex> hold(k.lock);
		k.ready.swap(k.waiting);
	}
	Kext::take(&k);
	CHECK(ran == 1);
	k.answer();
	k.join();
	CHECK(ran == 1 && k.awaits.pending() == 0);
}

void test_no_slot_runs_the_call_or_waits_for_one()
{
	// Every slot another holds: the call runs as without the await.
	Kext none;
	none.slots = 0;
	int now = 0;
	none.awaits.await(7, [&] { now++; }, none.spawn());
	CHECK(now == 1 && none.awaits.pending() == 0);
	// Fewer slots than may be open: the rest wait for one, and none is lost.
	Kext few;
	few.slots = 3;
	std::atomic<int> ran{0};
	for (int i = 0; i < 40; i++)
		few.awaits.await(i, [&] { ran++; }, few.spawn());
	CHECK(few.held() == 3 && ran == 0);
	CHECK(soon([&] {
		few.answer();
		return few.awaits.pending() == 0;
	}));
	few.join();
	CHECK(ran == 40 && few.mostHeld == 3);
}

void test_the_device_s_stop_and_the_context_s_close_run_every_call()
{
	for (bool stop : {true, false}) {
		Kext k;
		std::atomic<int> ran{0};
		for (int i = 0; i < 40; i++)
			k.awaits.await(i, [&] { ran++; }, k.spawn());
		CHECK(ran == 0);
		if (stop) {
			k.stop();
		} else {
			// Each drop ends what is open; what was kept back is then posted, and dropped too.
			CHECK(soon([&] {
				k.drop();
				return k.awaits.pending() == 0;
			}));
		}
		k.join();
		CHECK(ran == 40 && k.awaits.pending() == 0);
	}
	Kext gone;
	gone.stop();
	int ran = 0;
	gone.awaits.await(7, [&] { ran++; }, gone.spawn());
	CHECK(ran == 1);
}

// A kext that refuses the wait is told from one whose context closed: the calls run all the same, and
// the refusal is counted.
void test_a_refused_wait_runs_every_call_and_is_counted()
{
	CHECK(rgfxAwaitWaitOf(kIOReturnSuccess) == RgfxAwaitWait::kAnswered);
	CHECK(rgfxAwaitWaitOf(kIOReturnNotFound) == RgfxAwaitWait::kNone);
	CHECK(rgfxAwaitWaitOf(kIOReturnNotOpen) == RgfxAwaitWait::kEnded);
	CHECK(rgfxAwaitWaitOf(kIOReturnNotReady) == RgfxAwaitWait::kEnded);
	CHECK(rgfxAwaitWaitOf(kIOReturnBadArgument) == RgfxAwaitWait::kRefused);
	CHECK(rgfxAwaitWaitOf(kIOReturnUnsupported) == RgfxAwaitWait::kRefused);
	Kext k;
	k.refuses = true;
	std::atomic<int> ran{0};
	for (int i = 0; i < 40; i++)
		k.awaits.await(i, [&] { ran++; }, k.spawn());
	CHECK(soon([&] { return k.awaits.pending() == 0; }));
	k.join();
	CHECK(ran == 40 && k.awaits.refusals() != 0);
	Kext stopped;
	stopped.awaits.await(7, [&] { ran++; }, stopped.spawn());
	stopped.stop();
	stopped.join();
	CHECK(ran == 41 && stopped.awaits.refusals() == 0);
}

} // namespace

void rgfxPipelineAwaitsTests()
{
	test_a_call_runs_once_after_its_answer();
	test_hundreds_keep_one_thread_and_their_share_of_the_slots();
	test_threads_ask_as_answers_come();
	test_an_answer_taken_before_its_post_returns();
	test_an_answer_another_thread_takes();
	test_no_slot_runs_the_call_or_waits_for_one();
	test_the_device_s_stop_and_the_context_s_close_run_every_call();
	test_a_refused_wait_runs_every_call_and_is_counted();
}
