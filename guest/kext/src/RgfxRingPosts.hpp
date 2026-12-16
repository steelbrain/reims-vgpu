// RgfxRingPosts: ring 0's posts and doorbells counted by kind, for the kext's count line, which the
// framebuffer's work loop logs (ReimsGraphics's noteRingPosts): each message the kext writes on
// the control ring (writeLocked, from tryPost and postRun's look), each publish of what it wrote
// (publishLocked), and each publish that rings the doorbell, as the host's consumer sleeps. A
// doorbell counts against the kind of the last message its publish made visible: a run of
// postRun's rings once for all of its messages. A kind is a message's type, with SET_VBLANK's
// split by its `enabled`, so the line tells the vblank's stops from its starts.
//
// The counts are written under ring 0's submitLock, one writer at a time, and read by the work
// loop as they move: each is a relaxed atomic, and a kind's slot is claimed with a release store
// of its key, so the line reads no slot before its kind.
//
// Header-only and free of the kernel's headers, so its native test (tests/ring_posts_test.cpp)
// builds it as the kext does.
//
// Our own code.
#ifndef RGFX_RING_POSTS_HPP_
#define RGFX_RING_POSTS_HPP_

#ifdef KERNEL
#include <libkern/libkern.h>
#else
#include <stdio.h>
#endif
#include <stddef.h>
#include <stdint.h>

#include "reims_graphics_wire.h"

// The kind of a SET_VBLANK whose `enabled` is 0: its type with this bit.
constexpr uint32_t kRgfxRingKindOff = 1u << 31;
// The kinds the table holds; the posts and doorbells of a kind past them count as others'.
constexpr uint32_t kRgfxRingKinds = 64;
// The kinds the line names, most posts first; the rest are summed as others.
constexpr uint32_t kRgfxRingLineKinds = 16;

struct RgfxRingKindCount {
	// The kind plus 1; 0 is a free slot.
	uint32_t key;
	uint64_t posts;
	uint64_t bells;
};

struct RgfxRingPosts {
	uint64_t posts;
	uint64_t publishes;
	uint64_t bells;
	// The posts and doorbells of kinds past the table.
	uint64_t otherPosts;
	uint64_t otherBells;
	RgfxRingKindCount kinds[kRgfxRingKinds];
	// The kind of the last message written, under submitLock, for its publish's doorbell.
	uint32_t lastKind;
	// The work loop's: when it last logged the line, in ns (0: never), and the posts it counted.
	uint64_t loggedAtNs;
	uint64_t loggedPosts;
};

// The kind of the message `type` of `size` bytes at `message`.
inline uint32_t rgfxRingKind(uint32_t type, const void *message, uint32_t size)
{
	if (type != RGFX_CMD_SET_VBLANK || message == nullptr || size < sizeof(RgfxSetVblank))
		return type;
	uint32_t enabled = 0;
	__builtin_memcpy(&enabled,
	                 static_cast<const uint8_t *>(message) + offsetof(RgfxSetVblank, enabled),
	                 sizeof(enabled));
	return enabled ? type : type | kRgfxRingKindOff;
}

inline void rgfxRingAdd(uint64_t &count)
{
	__atomic_fetch_add(&count, 1, __ATOMIC_RELAXED);
}

inline uint64_t rgfxRingRead(const uint64_t &count)
{
	return __atomic_load_n(&count, __ATOMIC_RELAXED);
}

// The slot of `kind`, claimed where it has none: null where the table is full, and for the one
// kind with no key of its own, 0xFFFFFFFF, whose key would be a free slot's 0 (it would count
// into a free slot without claiming it, and the kind that claims it next would inherit them).
// One writer at a time (submitLock).
inline RgfxRingKindCount *rgfxRingSlot(RgfxRingPosts &p, uint32_t kind)
{
	const uint32_t key = kind + 1;
	if (key == 0)
		return nullptr;
	const uint32_t from = (kind ^ (kind >> 16)) % kRgfxRingKinds;
	for (uint32_t i = 0; i < kRgfxRingKinds; i++) {
		RgfxRingKindCount &slot = p.kinds[(from + i) % kRgfxRingKinds];
		const uint32_t seen = __atomic_load_n(&slot.key, __ATOMIC_RELAXED);
		if (seen == key)
			return &slot;
		if (seen == 0) {
			__atomic_store_n(&slot.key, key, __ATOMIC_RELEASE);
			return &slot;
		}
	}
	return nullptr;
}

// A message of `kind` written on the ring.
inline void rgfxRingPostNote(RgfxRingPosts &p, uint32_t kind)
{
	rgfxRingAdd(p.posts);
	p.lastKind = kind;
	RgfxRingKindCount *slot = rgfxRingSlot(p, kind);
	rgfxRingAdd(slot ? slot->posts : p.otherPosts);
}

// A publish of what was written since the last, and whether it rings the doorbell.
inline void rgfxRingPublishNote(RgfxRingPosts &p, bool bell)
{
	rgfxRingAdd(p.publishes);
	if (!bell)
		return;
	rgfxRingAdd(p.bells);
	RgfxRingKindCount *slot = rgfxRingSlot(p, p.lastKind);
	rgfxRingAdd(slot ? slot->bells : p.otherBells);
}

// Whether the line is due at `nowNs`: a post came since the last line, and the last is `everyNs`
// old or there was none. Taken as logged where it is. The work loop's alone.
inline bool rgfxRingPostsDue(RgfxRingPosts &p, uint64_t nowNs, uint64_t everyNs)
{
	const uint64_t posts = rgfxRingRead(p.posts);
	if (posts == p.loggedPosts)
		return false;
	if (p.loggedAtNs != 0 && nowNs < p.loggedAtNs + everyNs)
		return false;
	p.loggedAtNs = nowNs ? nowNs : 1;
	p.loggedPosts = posts;
	return true;
}

// Writes the line's counts at `out`, of `size` bytes with its NUL: the totals, then the kinds with
// the most posts, at most kRgfxRingLineKinds, each as "TYPE POSTS/DOORBELLS" (SET_VBLANK's as
// "5 on" and "5 off"), and the rest summed as others'. Returns the length it wrote, cut to fit.
inline size_t rgfxRingPostsLine(const RgfxRingPosts &p, char *out, size_t size)
{
	if (size == 0)
		return 0;
	size_t at = 0;
	auto put = [&](int n) {
		if (n > 0)
			at += static_cast<size_t>(n);
		if (at >= size)
			at = size - 1;
	};
	put(snprintf(out, size, "%llu posts in %llu publishes, %llu doorbells; by kind, posts/doorbells:",
	             static_cast<unsigned long long>(rgfxRingRead(p.posts)),
	             static_cast<unsigned long long>(rgfxRingRead(p.publishes)),
	             static_cast<unsigned long long>(rgfxRingRead(p.bells))));
	bool named[kRgfxRingKinds] = {};
	uint64_t restPosts = rgfxRingRead(p.otherPosts);
	uint64_t restBells = rgfxRingRead(p.otherBells);
	for (uint32_t n = 0;; n++) {
		uint32_t best = kRgfxRingKinds;
		uint64_t bestPosts = 0;
		for (uint32_t i = 0; i < kRgfxRingKinds; i++) {
			if (named[i] || __atomic_load_n(&p.kinds[i].key, __ATOMIC_ACQUIRE) == 0)
				continue;
			const uint64_t posts = rgfxRingRead(p.kinds[i].posts);
			if (best == kRgfxRingKinds || posts > bestPosts) {
				best = i;
				bestPosts = posts;
			}
		}
		if (best == kRgfxRingKinds)
			break;
		named[best] = true;
		const RgfxRingKindCount &c = p.kinds[best];
		if (n >= kRgfxRingLineKinds) {
			restPosts += bestPosts;
			restBells += rgfxRingRead(c.bells);
			continue;
		}
		const uint32_t kind = __atomic_load_n(&c.key, __ATOMIC_ACQUIRE) - 1;
		const uint32_t type = kind & ~kRgfxRingKindOff;
		const char *suffix = type != RGFX_CMD_SET_VBLANK ? ""
		                     : (kind & kRgfxRingKindOff) ? " off"
		                                                  : " on";
		put(snprintf(out + at, size - at, " %u%s %llu/%llu,", type, suffix,
		             static_cast<unsigned long long>(bestPosts),
		             static_cast<unsigned long long>(rgfxRingRead(c.bells))));
	}
	put(snprintf(out + at, size - at, " others %llu/%llu", static_cast<unsigned long long>(restPosts),
	             static_cast<unsigned long long>(restBells)));
	return at;
}

#endif // RGFX_RING_POSTS_HPP_
