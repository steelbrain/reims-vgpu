/*
 * RgfxPipelineAwaits: an asynchronous pipeline create's handler called once the device has compiled
 * the pipeline, as Metal calls it. The create's own answer comes before the driver's last step
 * (docs/graphics-kext/design.md, "When an asynchronous create's handler is called"), so once the
 * pipeline's state is made the bundle asks the device with a PIPELINE_AWAIT, and calls the handler at
 * its answer.
 *
 * NO THREAD PER AWAIT. An app may create hundreds of pipelines at once, and a cold compile may take a
 * minute. The kext keeps each await's answer in a slot of the process's deferred answers
 * (RgfxDeferredAnswers.hpp), so an open await holds none of its waiters and no thread. While any is
 * open, one thread of the process sleeps in the kext until the device has answered one of them (the
 * route's `wait`), takes the answers (`take`), and goes once none is open.
 *
 * AT MOST kOpen AT ONCE, so the slots stay for the process's known creates too. The rest are kept
 * here in their order, and go as answers come. The device compiles a process's pipelines in the
 * order of their creates, so one kept back is seldom compiled before one that is open; the device
 * answers an await of a pipeline it has compiled at once.
 *
 * EVERY AWAIT ENDS. Its `then` runs once: at its answer, or at once where the kext takes no await
 * (the slots are all held by others, or the device stopped), or where the wait ends because the
 * device stopped, the kext dropped the process's context or refused the wait. The handler is then
 * called as it is on a host without the await. A refusal is a fault of ours, counted apart
 * (`refusals`) and logged, since nothing else shows that the handlers come early.
 *
 * THREADING. Any thread may ask, and any may bring an answer (`answered`), before the thread that
 * posted its await has its seqno back. No lock is held across the route's calls or a `then`.
 * `answered` posts nothing, as its caller may be inside the control ring's writer: the next awaits
 * go on a thread of their own.
 *
 * Our own C++; it names no Metal object, so its test (tests/pipeline_awaits_tests.cpp) runs it over a
 * route of its own.
 */

#ifndef RGFX_PIPELINE_AWAITS_HPP_
#define RGFX_PIPELINE_AWAITS_HPP_

#include <IOKit/IOReturn.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

/// How the kext took an await's post.
enum class RgfxAwaitPost {
	/// Posted: its answer is kept for the process.
	kPosted,
	/// Not posted: it keeps as many answers as it can.
	kFull,
	/// Not posted: the device or the context is gone.
	kRefused,
};

/// How a wait for any answer ended.
enum class RgfxAwaitWait {
	/// The device answered one that is not taken.
	kAnswered,
	/// The kext keeps none of the process's, answered or not.
	kNone,
	/// The device stopped, or the context is closed: no answer comes any more.
	kEnded,
	/// The kext does not take the call, though its feature word offers it. The handlers are then
	/// called as without the await, before their pipelines are compiled.
	kRefused,
};

/// How a wait for any answer ended whose call to the kext returned `r`; an aborted one
/// (kIOReturnAborted) is asked again and is none of these.
inline RgfxAwaitWait rgfxAwaitWaitOf(IOReturn r)
{
	switch (r) {
	case kIOReturnSuccess:
		return RgfxAwaitWait::kAnswered;
	case kIOReturnNotFound:
		return RgfxAwaitWait::kNone;
	case kIOReturnBadArgument:
	case kIOReturnUnsupported:
		return RgfxAwaitWait::kRefused;
	default:
		return RgfxAwaitWait::kEnded;
	}
}

/// The process's way to the kext, each called with `context`.
struct RgfxAwaitRoute {
	/// Posts a PIPELINE_AWAIT of pipeline `obj_id`: `*out_seqno` its seqno where it was posted.
	RgfxAwaitPost (*post)(void *context, uint64_t obj_id, uint64_t *out_seqno);
	/// Waits until the device has answered any of the process's posts, taking none.
	RgfxAwaitWait (*wait)(void *context);
	/// Takes the answers the kext keeps for the process, and hands each await's on (answered).
	/// Once it returns, every answer another thread took before has been handed on too.
	void (*take)(void *context);
	void *context;
};

class RgfxPipelineAwaits {
public:
	typedef std::function<void()> Run;
	/// Runs its argument on another thread, soon, keeping what this object is part of alive until it
	/// has run.
	typedef std::function<void(Run)> Spawn;

	/// The awaits open at once.
	static constexpr size_t kOpen = 16;

	explicit RgfxPipelineAwaits(const RgfxAwaitRoute &route) : m_route(route) {}
	RgfxPipelineAwaits(const RgfxPipelineAwaits &) = delete;
	RgfxPipelineAwaits &operator=(const RgfxPipelineAwaits &) = delete;

	/// Calls `then` once, once the device has compiled pipeline `obj_id`, whose create is posted. It
	/// runs on the thread that brings the answer, or on this one where no await is posted, so it
	/// waits for nothing and calls nothing of this object's.
	void await(uint64_t obj_id, Run then, Spawn spawn)
	{
		{
			std::lock_guard<std::mutex> hold(m_lock);
			m_kept.push_back({obj_id, std::move(then), std::move(spawn)});
		}
		post();
	}

	/// The device's answer to the message at `seqno` was taken: an await's, whose `then` runs, or
	/// none of this object's.
	void answered(uint64_t seqno)
	{
		Run then;
		Spawn more;
		{
			std::lock_guard<std::mutex> hold(m_lock);
			const auto it = m_open.find(seqno);
			if (it != m_open.end()) {
				then = std::move(it->second);
				m_open.erase(it);
			} else if (m_posting != 0) {
				// Before the thread that posted it has its seqno.
				m_early.insert(seqno);
			}
			if (!m_kept.empty())
				more = m_kept.front().spawn;
		}
		if (then)
			then();
		if (more)
			more([this] { post(); });
	}

	/// The awaits posted and not answered, and those kept back.
	size_t pending()
	{
		std::lock_guard<std::mutex> hold(m_lock);
		return m_open.size() + m_kept.size() + m_posting;
	}

	/// The waits the kext refused.
	uint64_t refusals()
	{
		std::lock_guard<std::mutex> hold(m_lock);
		return m_refusals;
	}

private:
	struct Kept {
		uint64_t obj_id;
		Run then;
		Spawn spawn;
	};

	// Posts the awaits kept back, in their order, while fewer than kOpen are open.
	void post()
	{
		for (;;) {
			Kept next;
			{
				std::lock_guard<std::mutex> hold(m_lock);
				if (m_kept.empty() || m_open.size() + m_posting >= kOpen)
					return;
				next = std::move(m_kept.front());
				m_kept.pop_front();
				m_posting++;
			}
			uint64_t seqno = 0;
			const RgfxAwaitPost end = m_route.post(m_route.context, next.obj_id, &seqno);
			bool run = false, watch = false, full = false;
			{
				std::lock_guard<std::mutex> hold(m_lock);
				m_posting--;
				if (end == RgfxAwaitPost::kPosted) {
					run = m_early.erase(seqno) != 0;
					if (!run) {
						m_open.emplace(seqno, std::move(next.then));
						watch = !m_watched;
						m_watched = true;
					}
				} else if (end == RgfxAwaitPost::kFull && m_open.size() + m_posting != 0) {
					// Again at the next answer, or by the thread that is posting now.
					full = true;
					m_kept.push_front(next);
				} else {
					run = true;
				}
				if (m_posting == 0)
					m_early.clear();
			}
			if (watch)
				next.spawn([this] { this->watch(); });
			if (run)
				next.then();
			if (full)
				return;
		}
	}

	// The one thread that waits for the open awaits' answers, until none is open.
	void watch()
	{
		for (;;) {
			std::vector<uint64_t> open;
			{
				std::lock_guard<std::mutex> hold(m_lock);
				if (m_open.empty()) {
					m_watched = false;
					return;
				}
				open.reserve(m_open.size());
				for (const auto &one : m_open)
					open.push_back(one.first);
			}
			const RgfxAwaitWait end = m_route.wait(m_route.context);
			m_route.take(m_route.context);
			// Open since before the wait, and neither kept by the kext nor handed on by any take:
			// no answer of theirs comes.
			if (end != RgfxAwaitWait::kAnswered)
				drop(open, end);
		}
	}

	// Ends the awaits at `seqnos` that are still open after a wait that ended at `end`, and those
	// kept back too where no later wait would have an answer either.
	void drop(const std::vector<uint64_t> &seqnos, RgfxAwaitWait end)
	{
		const bool all = end != RgfxAwaitWait::kNone;
		std::vector<Run> ended;
		{
			std::lock_guard<std::mutex> hold(m_lock);
			m_refusals += end == RgfxAwaitWait::kRefused;
			for (uint64_t seqno : seqnos) {
				const auto it = m_open.find(seqno);
				if (it == m_open.end())
					continue;
				ended.push_back(std::move(it->second));
				m_open.erase(it);
			}
			for (; all && !m_kept.empty(); m_kept.pop_front())
				ended.push_back(std::move(m_kept.front().then));
		}
		for (const Run &then : ended)
			then();
		if (!all)
			post();
	}

	const RgfxAwaitRoute m_route;
	std::mutex m_lock;
	// In the order asked.
	std::deque<Kept> m_kept;
	// By the await's seqno.
	std::unordered_map<uint64_t, Run> m_open;
	// Answers taken while an await's post had not returned, any of which may be its.
	std::unordered_set<uint64_t> m_early;
	// The posts under way.
	size_t m_posting = 0;
	uint64_t m_refusals = 0;
	// Whether a thread waits, or is about to.
	bool m_watched = false;
};

#endif // RGFX_PIPELINE_AWAITS_HPP_
