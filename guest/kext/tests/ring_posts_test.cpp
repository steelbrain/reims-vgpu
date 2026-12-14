// The native test of RgfxRingPosts.hpp: ring 0's posts, publishes and doorbells count by kind, a
// doorbell against its publish's last message, SET_VBLANK's stops apart from its starts, the kind
// with no key of its own (0xFFFFFFFF) as others'; the line names the kinds with the most posts
// first, sums the rest, and is due at most once a minute and only after a post.
#include "RgfxRingPosts.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "ring_posts_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

RgfxRingPosts &fresh()
{
	static RgfxRingPosts p;
	p = {};
	return p;
}

const RgfxRingKindCount *find(const RgfxRingPosts &p, uint32_t kind)
{
	for (const RgfxRingKindCount &c : p.kinds) {
		if (c.key == kind + 1)
			return &c;
	}
	return nullptr;
}

uint32_t vblank(uint32_t enabled)
{
	RgfxSetVblank v = {};
	v.display = 0;
	v.enabled = enabled;
	return rgfxRingKind(RGFX_CMD_SET_VBLANK, &v, sizeof(v));
}

// A post of `kind` as tryPost makes it: one message, then its publish.
void tryPost(RgfxRingPosts &p, uint32_t kind, bool bell)
{
	rgfxRingPostNote(p, kind);
	rgfxRingPublishNote(p, bell);
}

constexpr uint64_t kMinute = 60ull * 1000000000ull;
} // namespace

int main()
{
	// Kinds: a type is its own, but SET_VBLANK's stops are apart from its starts.
	check(vblank(1) == RGFX_CMD_SET_VBLANK, "a vblank start is SET_VBLANK's kind");
	check(vblank(0) == (RGFX_CMD_SET_VBLANK | kRgfxRingKindOff), "a vblank stop is its own kind");
	check(vblank(0) != vblank(1), "a vblank stop and start differ");
	RgfxBlockRelease release = {};
	check(rgfxRingKind(RGFX_CMD_BLOCK_RELEASE, &release, sizeof(release)) == RGFX_CMD_BLOCK_RELEASE,
	      "a release is its type");
	RgfxSetVblank cut = {};
	check(rgfxRingKind(RGFX_CMD_SET_VBLANK, &cut, sizeof(RgfxMsgHeader)) == RGFX_CMD_SET_VBLANK,
	      "a SET_VBLANK too short for its field is its type");

	// tryPost: one message a publish, its doorbell against it.
	{
		RgfxRingPosts &p = fresh();
		tryPost(p, vblank(0), true);
		tryPost(p, vblank(0), false);
		tryPost(p, vblank(1), true);
		tryPost(p, RGFX_CMD_MOVE_CURSOR, false);
		check(p.posts == 4 && p.publishes == 4 && p.bells == 2, "tryPost's totals");
		const RgfxRingKindCount *off = find(p, vblank(0));
		const RgfxRingKindCount *on = find(p, vblank(1));
		const RgfxRingKindCount *cursor = find(p, RGFX_CMD_MOVE_CURSOR);
		check(off && off->posts == 2 && off->bells == 1, "the stops' posts and doorbell");
		check(on && on->posts == 1 && on->bells == 1, "the start's post and doorbell");
		check(cursor && cursor->posts == 1 && cursor->bells == 0, "a cursor move with no doorbell");
	}

	// postRun's look: a run of messages, one publish, one doorbell against its last message.
	{
		RgfxRingPosts &p = fresh();
		for (int i = 0; i < 5; i++)
			rgfxRingPostNote(p, RGFX_CMD_BLOCK_RELEASE);
		rgfxRingPublishNote(p, true);
		rgfxRingPostNote(p, RGFX_CMD_BLOCK_RELEASE);
		rgfxRingPostNote(p, RGFX_CMD_OBJECT_DESTROY);
		rgfxRingPublishNote(p, true);
		rgfxRingPostNote(p, RGFX_CMD_OBJECT_DESTROY);
		rgfxRingPublishNote(p, false);
		check(p.posts == 8 && p.publishes == 3 && p.bells == 2, "the runs' totals");
		const RgfxRingKindCount *releases = find(p, RGFX_CMD_BLOCK_RELEASE);
		const RgfxRingKindCount *destroys = find(p, RGFX_CMD_OBJECT_DESTROY);
		check(releases && releases->posts == 6 && releases->bells == 1,
		      "a run's doorbell counts once, against its last message's kind");
		check(destroys && destroys->posts == 2 && destroys->bells == 1,
		      "a mixed run's doorbell goes to its last message's kind");
	}

	// Kinds past the table count as others'.
	{
		RgfxRingPosts &p = fresh();
		for (uint32_t k = 0; k < kRgfxRingKinds + 6; k++)
			tryPost(p, 1000 + k, true);
		check(p.posts == kRgfxRingKinds + 6 && p.bells == kRgfxRingKinds + 6, "every post counts");
		check(p.otherPosts == 6 && p.otherBells == 6, "the kinds past the table are others'");
		uint32_t used = 0;
		for (const RgfxRingKindCount &c : p.kinds)
			used += c.key != 0;
		check(used == kRgfxRingKinds, "the table fills");
		tryPost(p, 1000, false);
		check(find(p, 1000)->posts == 2 && p.otherPosts == 6, "a kind in the table keeps its slot");
	}

	// The kind 0xFFFFFFFF, whose key would be a free slot's, counts as others' and claims nothing,
	// so a kind that hashes to the same first slot (64, as 0xFFFFFFFF does: slot 0) starts at 0.
	{
		RgfxRingPosts &p = fresh();
		tryPost(p, 0xFFFFFFFFu, true);
		uint32_t used = 0;
		for (const RgfxRingKindCount &c : p.kinds)
			used += c.key != 0 || c.posts != 0 || c.bells != 0;
		check(used == 0 && p.otherPosts == 1 && p.otherBells == 1, "0xFFFFFFFF counts as others'");
		tryPost(p, 64, false);
		check(find(p, 64)->posts == 1 && find(p, 64)->bells == 0, "the next kind inherits nothing");
	}

	// The line: totals, then the kinds with the most posts first, then the others.
	{
		RgfxRingPosts &p = fresh();
		for (int i = 0; i < 3; i++)
			tryPost(p, vblank(0), true);
		tryPost(p, vblank(1), true);
		for (int i = 0; i < 5; i++)
			rgfxRingPostNote(p, RGFX_CMD_BLOCK_RELEASE);
		rgfxRingPublishNote(p, true);
		char line[512];
		const size_t n = rgfxRingPostsLine(p, line, sizeof(line));
		const char *want = "9 posts in 5 publishes, 5 doorbells; by kind, posts/doorbells: 754 5/1, "
		                   "5 off 3/3, 5 on 1/1, others 0/0";
		check(n == std::strlen(line), "the line's length is what it wrote");
		check(std::strcmp(line, want) == 0, "the line names the kinds, most posts first");
		char small[24];
		const size_t m = rgfxRingPostsLine(p, small, sizeof(small));
		check(m == sizeof(small) - 1 && std::strlen(small) == m, "a short buffer is cut, NUL-ended");
	}
	{
		RgfxRingPosts &p = fresh();
		for (uint32_t k = 0; k < kRgfxRingLineKinds + 2; k++) {
			for (uint32_t i = 0; i <= k; i++)
				tryPost(p, 600 + k, i == 0);
		}
		char line[1024];
		rgfxRingPostsLine(p, line, sizeof(line));
		check(std::strstr(line, " 617 18/1, ") != nullptr, "the most posted kind is named");
		check(std::strstr(line, " 602 3/1, ") != nullptr, "the 16th is named");
		check(std::strstr(line, " 601 ") == nullptr && std::strstr(line, " 600 ") == nullptr,
		      "the kinds past the 16th are not named");
		check(std::strstr(line, " others 3/2") != nullptr, "the rest are summed as others'");
	}

	// Due: after a post, at most once a minute.
	{
		RgfxRingPosts &p = fresh();
		check(!rgfxRingPostsDue(p, 5, kMinute), "no line before a post");
		tryPost(p, RGFX_CMD_MOVE_CURSOR, false);
		check(rgfxRingPostsDue(p, 10, kMinute), "the first post's line");
		tryPost(p, RGFX_CMD_MOVE_CURSOR, false);
		check(!rgfxRingPostsDue(p, 10 + kMinute - 1, kMinute), "no line within the minute");
		check(rgfxRingPostsDue(p, 10 + kMinute, kMinute), "a line a minute on, with a post since");
		check(!rgfxRingPostsDue(p, 10 + 3 * kMinute, kMinute), "no line without a post since");
		tryPost(p, RGFX_CMD_MOVE_CURSOR, false);
		check(rgfxRingPostsDue(p, 10 + 3 * kMinute, kMinute), "a line once a post comes");
		RgfxRingPosts &q = fresh();
		tryPost(q, RGFX_CMD_MOVE_CURSOR, false);
		check(rgfxRingPostsDue(q, 0, kMinute), "a line at the clock's 0");
		tryPost(q, RGFX_CMD_MOVE_CURSOR, false);
		check(!rgfxRingPostsDue(q, 1, kMinute), "taken as logged at the clock's 0");
	}

	std::printf("ring_posts_test: %d checks passed\n", checks);
	return 0;
}
