/*
 * RgfxCompletionThread: the process's completion thread (RgfxCompletionThread.hpp).
 */

#include "RgfxCompletionThread.hpp"

#include <atomic>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <vector>

#include "RgfxReplyReader.hpp"

namespace {
thread_local bool t_onCompletionThread = false;
} // namespace

// What the thread shares with its owner: it outlives the owner while the thread sleeps in
// the kext.
struct RgfxCompletionThread::Shared {
	WaitFn wait;
	void *context;
	WaitFn waiterWait;
	// The wake count the thread sleeps in the kext with, stored after its pass and before the
	// wait; kAwake from the wait's return (RgfxCompletionThread.hpp).
	std::atomic<uint64_t> asleepAt{kAwake};
	std::mutex lock; // the readers
	std::vector<std::weak_ptr<RgfxReplyReader>> readers;
	std::atomic<bool> running{false};
	std::atomic<bool> stopping{false};
	// The wait answered kStop: the readers are stopped (RgfxReplyReader::stop).
	std::atomic<bool> stopped{false};

	// The live readers, the gone ones dropped; marks each driven or not.
	std::vector<std::shared_ptr<RgfxReplyReader>> live(bool driven)
	{
		std::vector<std::shared_ptr<RgfxReplyReader>> out;
		std::lock_guard<std::mutex> hold(lock);
		size_t kept = 0;
		for (auto &weak : readers) {
			if (std::shared_ptr<RgfxReplyReader> reader = weak.lock()) {
				reader->setDriven(driven);
				out.push_back(std::move(reader));
				readers[kept++] = weak;
			}
		}
		readers.resize(kept);
		return out;
	}
};

RgfxCompletionThread::RgfxCompletionThread(WaitFn wait, void *context, WaitFn waiterWait)
    : m_shared(std::make_shared<Shared>())
{
	m_shared->wait = wait;
	m_shared->context = context;
	m_shared->waiterWait = waiterWait != nullptr ? waiterWait : wait;
}

RgfxCompletionThread::~RgfxCompletionThread()
{
	m_shared->stopping.store(true, std::memory_order_release);
	m_shared->live(false);
}

bool RgfxCompletionThread::start()
{
	if (m_shared->wait == nullptr || m_shared->running.load(std::memory_order_acquire))
		return false;
	m_shared->running.store(true, std::memory_order_release);
	m_shared->live(true);
	try {
		std::thread(&RgfxCompletionThread::run, m_shared).detach();
	} catch (...) {
		m_shared->running.store(false, std::memory_order_release);
		m_shared->live(false);
		return false;
	}
	return true;
}

void RgfxCompletionThread::add(const std::shared_ptr<RgfxReplyReader> &reader)
{
	if (reader == nullptr)
		return;
	// The waiters' wait, before the reader is marked driven, which a waiter reads first.
	reader->setKextWait(RgfxReplyReader::KextWait{
	    m_shared->waiterWait, m_shared->context,
	    std::shared_ptr<const std::atomic<uint64_t>>(m_shared, &m_shared->asleepAt)});
	{
		std::lock_guard<std::mutex> hold(m_shared->lock);
		m_shared->readers.push_back(reader);
	}
	// Added after the device stopped: no record comes on its ring either. Read after the push,
	// so a reader the thread's stop did not find among its own is stopped here.
	if (m_shared->stopped.load(std::memory_order_acquire)) {
		reader->stop();
		return;
	}
	// A new ring holds nothing yet: armed, the host's first completion on it raises the
	// vector, and the kext wakes this thread for it.
	reader->armAndCheck();
	reader->setDriven(m_shared->running.load(std::memory_order_acquire) &&
	                  !m_shared->stopping.load(std::memory_order_acquire));
}

bool RgfxCompletionThread::onCurrentThread()
{
	return t_onCompletionThread;
}

bool RgfxCompletionThread::running() const
{
	return m_shared->running.load(std::memory_order_acquire);
}

void RgfxCompletionThread::run(std::shared_ptr<Shared> shared)
{
	t_onCompletionThread = true;
#if defined(__APPLE__)
	// As Metal's own notification queue: below the threads that wait on it, a busy guest would
	// hold every completion back (RgfxCompletionThread.hpp).
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
	uint64_t seen = 0;
	for (;;) {
		// Every ring drained, then armed and looked at again: a record published before the
		// arm is taken here, and one after it raises the vector.
		for (const std::shared_ptr<RgfxReplyReader> &reader : shared->live(true)) {
			do {
				reader->pump();
			} while (reader->armAndCheck());
		}
		if (shared->stopping.load(std::memory_order_acquire))
			break;
		uint64_t now = seen;
		// Every ring armed and drained: a waiter may sleep beside the thread at `seen` from here.
		// A wait a signal broke (kRetry) is the one return that wakes this thread alone: the
		// count did not move, so no ring has a record the vector did not raise for, and the
		// thread waits again at the same count with no pass, still asleep there for the waiters.
		// So it takes records only after a move of the count, which wakes every waiter at it.
		shared->asleepAt.store(seen, std::memory_order_seq_cst);
		WaitResult r;
		do {
			r = shared->wait(shared->context, seen, &now);
		} while (r == kRetry && !shared->stopping.load(std::memory_order_acquire));
		shared->asleepAt.store(kAwake, std::memory_order_seq_cst);
		if (r == kStop) {
			// The kext closed the process's completions: none comes on any ring, which may be gone
			// from the process already, so no ring is read again. Every reader stops, failing the
			// command buffers it awaits, while still driven, so their records run where a
			// completion's do. Set before the readers are listed: a reader added since is stopped
			// by add.
			shared->stopped.store(true, std::memory_order_seq_cst);
			for (const std::shared_ptr<RgfxReplyReader> &reader : shared->live(true))
				reader->stop();
			break;
		}
		if (shared->stopping.load(std::memory_order_acquire))
			break;
		if (r == kWoke)
			seen = now;
	}
	shared->running.store(false, std::memory_order_release);
	// Undriven from now on: a waiter pumps its ring itself.
	shared->live(false);
}
