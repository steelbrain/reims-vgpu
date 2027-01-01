// RgfxAnswerLook: how a thread that waits for its lifecycle message's answer looks for it itself
// before it sleeps (ReimsGraphics::postLifecycle). The device answers most such messages within
// tens of microseconds of the post: a heap texture's size, a library's lookup, a surface's pages
// (60 to 110 us from the post on the RTX 3090 host, measured in a Vision request). The answer then
// waits for the interrupt, the work loop's wake and the waiter's own, about 25 us more (measured
// alike). So the waiter looks for it for at most kRgfxAnswerLookNs: where the completion ring
// holds a record the work loop has not taken, it takes the ring itself, in the work loop's gate,
// as the work loop would once woken; else it pauses the CPU and looks again. It never waits for
// the gate: where another thread holds it, the work loop most likely, which takes the record
// itself, the waiter pauses and looks again, so a holder that waits for something the waiter
// holds waits at most kRgfxAnswerLookNs for the look, then the waiter sleeps as before; the asks
// that wait with no deadline (RgfxAnswerWait.hpp) are posted holding no lock the work loop takes.
// It looks only while its own call waits
// for an answer, and only that long: an answer that comes later wakes it as before. A surface's
// download looks for less where its waiter's last ones took longer (rgfxAnswerLookNs).
//
// Header-only and free of the kernel's headers, so its native test (tests/answer_look_test.cpp)
// builds it as the kext does.
//
// Our own code.
#ifndef RGFX_ANSWER_LOOK_HPP_
#define RGFX_ANSWER_LOOK_HPP_

#include <stdint.h>

// The longest a waiter looks for its answer before it sleeps: 150 us, past a surface's pages'
// answer (above), so a pipeline create, whose compile takes longer, spends no more of its
// thread's CPU than that.
constexpr uint64_t kRgfxAnswerLookNs = 150 * 1000;

// A download's answer may wait for the GPU, and a program that reads surface after surface would
// then spend the whole look's CPU at each, and sleep all the same. So once two answers in a row
// took a waiter's downloads longer than the whole look, its next ones look for
// kRgfxDownloadShortNs alone, an answer on its way already, and each eighth looks for the whole
// again. An answer that came within the whole look's time of its post, its thread asleep or not,
// has the next one look for the whole at once: the sleep costs such an answer the interrupt and
// the two wakes above, so of a run of quick answers behind slow ones the first alone pays them.
// Only one that came within the look and woke its thread past it waits for the eighth's look. Each
// waiter counts its own downloads, whichever thread took it; every other command that waits,
// SURFACE_PAGES among them, which takes the same waiters, looks for the whole.
constexpr uint64_t kRgfxDownloadShortNs = 10 * 1000;
constexpr uint8_t kRgfxDownloadProbe = 8;

// How long a waiter looks, `misses` its downloads' count (rgfxDownloadMisses).
constexpr uint64_t rgfxAnswerLookNs(bool download, uint8_t misses)
{
	return download && misses >= 2 ? kRgfxDownloadShortNs : kRgfxAnswerLookNs;
}

// A waiter's count after a download answered `tookNs` after its post, from its count before: 0
// where the whole look would have met the answer. A missed whole look begins another short run.
constexpr uint8_t rgfxDownloadMisses(uint8_t misses, uint64_t tookNs)
{
	if (tookNs <= kRgfxAnswerLookNs)
		return 0;
	return misses == kRgfxDownloadProbe ? 1 : static_cast<uint8_t>(misses + 1);
}

// A pause in a look: the CPU's spin-wait hint.
inline void rgfxAnswerLookPause()
{
#if defined(__x86_64__)
	__builtin_ia32_pause();
#elif defined(__arm64__) || defined(__aarch64__)
	__asm__ volatile("yield");
#endif
}

// Looks for an answer until `answered()`, or until `now()` reaches `deadline`: where `pending()`
// says the completion ring holds a record not yet taken, `take()` takes the ring where the work
// loop's gate is free, false where another holds it; where it holds none or the take did not
// run, `pause()`. Whether the answer came.
template <typename Now, typename Answered, typename Pending, typename Take, typename Pause>
bool rgfxLookForAnswer(uint64_t deadline, Now now, Answered answered, Pending pending, Take take,
                       Pause pause)
{
	while (!answered()) {
		if (now() >= deadline)
			return false;
		if (!pending() || !take())
			pause();
	}
	return true;
}

#endif // RGFX_ANSWER_LOOK_HPP_
