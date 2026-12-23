// The native test of RgfxKeptPosts.hpp: a post that finds ring 0 full is kept, the newest of its
// kind alone, and posted by a later pass once there is room, and a pass that finds none asks the
// host for word of it and looks once more.
#include "RgfxKeptPosts.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "kept_posts_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

// A ring of `room` messages, and what the host was posted.
struct Ring {
	uint32_t room;
	std::vector<int> posted;
	bool post(int message)
	{
		if (room == 0)
			return false;
		room--;
		posted.push_back(message);
		return true;
	}
};

constexpr uint32_t kDid = 1, kNoRoom = 2;
} // namespace

int main()
{
	// Room: posted at once, nothing kept for a pass.
	{
		Ring ring = {2, {}};
		RgfxKeptPost<int> k = {};
		const auto post = [&ring](int m) { return ring.post(m); };
		check(rgfxPostOrKeep(k, 1, post) && !k.held, "a post that fits is posted");
		check(rgfxPostKept(k, post) == RgfxKeptAgain::Nothing && ring.posted.size() == 1,
		      "a pass posts it no second time");
	}

	// No room: the last frame before the screen goes still is posted once there is some.
	{
		Ring ring = {0, {}};
		RgfxKeptPost<int> k = {};
		const auto post = [&ring](int m) { return ring.post(m); };
		check(!rgfxPostOrKeep(k, 1, post) && k.held, "a post that finds no room is kept");
		check(rgfxPostKept(k, post) == RgfxKeptAgain::NoRoom && k.held,
		      "a pass that finds none keeps it on");
		ring.room = 2;
		check(rgfxPostKept(k, post) == RgfxKeptAgain::Posted && !k.held &&
		          ring.posted == std::vector<int>{1},
		      "a pass that finds room posts it");
		check(rgfxPostKept(k, post) == RgfxKeptAgain::Nothing && ring.posted.size() == 1, "once");
	}

	// A newer one takes its place, kept or posted: the host never meets an older one after it.
	{
		Ring ring = {0, {}};
		RgfxKeptPost<int> k = {};
		const auto post = [&ring](int m) { return ring.post(m); };
		check(!rgfxPostOrKeep(k, 1, post) && !rgfxPostOrKeep(k, 2, post), "two find no room");
		ring.room = 1;
		check(rgfxPostKept(k, post) == RgfxKeptAgain::Posted && ring.posted == std::vector<int>{2},
		      "the newer alone is posted");
		check(!rgfxPostOrKeep(k, 3, post), "a third finds no room");
		ring.room = 4;
		check(rgfxPostOrKeep(k, 4, post) &&
		          rgfxPostKept(k, post) == RgfxKeptAgain::Nothing &&
		          ring.posted == std::vector<int>({2, 4}),
		      "one posted at once ends the older one's keeping");
	}

	// A pass's posts: tried once where there is room; where there is none, the host is asked and
	// they are tried once more, no further, and not at all where it cannot be asked.
	{
		uint32_t tries = 0, asks = 0, last = 0;
		const auto full = [&tries] {
			tries++;
			return kDid | kNoRoom;
		};
		check(rgfxPassPosts(
		          kNoRoom, [&tries] { return tries++, kDid; }, [&asks] { return asks++, true; },
		          &last) == kDid &&
		          last == kDid && tries == 1 && asks == 0,
		      "room: one try, nothing asked");
		tries = 0;
		check(rgfxPassPosts(kNoRoom, full, [&asks] { return asks++, true; }, &last) ==
		              (kDid | kNoRoom) &&
		          (last & kNoRoom) && tries == 2 && asks == 1,
		      "no room: asked, tried once more, and left for a later pass");
		tries = asks = 0;
		check(rgfxPassPosts(kNoRoom, full, [&asks] { return asks++, false; }, &last) ==
		              (kDid | kNoRoom) &&
		          tries == 1 && asks == 1,
		      "a host that gives no word of room: one try");
		// The host made room between the try and the ask, which it then says nothing of.
		tries = 0;
		check(rgfxPassPosts(
		          kNoRoom,
		          [&tries]() -> uint32_t { return tries++ == 0 ? kDid | kNoRoom : kDid; },
		          [] { return true; }, &last) == (kDid | kNoRoom) &&
		          last == kDid && tries == 2,
		      "room made before the ask is found by the second try");
	}

	std::printf("kept_posts_test: OK (%d checks)\n", checks);
	return 0;
}
