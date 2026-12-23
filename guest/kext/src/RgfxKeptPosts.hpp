// RgfxKeptPosts: a post of ring 0's that may not wait and must not be lost where the ring is full
// (ReimsGraphics::presentOrKeep and postCursor). Header-only and free of the kernel's headers, so its native test
// (tests/kept_posts_test.cpp) builds it as the kext does.
//
// Ring 0 carries every process's creates, so a burst of them can leave it full as a display's state
// is posted. The poster of such state often holds what the ring's drain needs, or may be on the
// drain's own thread (a display class's gate, a cursor lock), so it cannot wait for room as
// ReimsGraphics::post does. State is not a request, though: only the newest counts. So a post that
// finds no room is kept, one a display and kind, a newer one of the kind taking its place whether
// it is posted or kept, and the work loop's pass posts what is kept, asking the host to say once
// there is room (SUBMIT_ROOM) where it still finds none. Nothing sleeps.
//
// The caller holds one lock around every call on a RgfxKeptPost, across the post itself, so that
// no older message is posted behind a newer one.
//
// Our own code.
#ifndef RGFX_KEPT_POSTS_HPP_
#define RGFX_KEPT_POSTS_HPP_

#include <stdint.h>

// The one message of a kind that waits for room, while `held`.
template <class Message>
struct RgfxKeptPost {
	Message message;
	bool held;
};

// What a pass did of a kept message.
enum class RgfxKeptAgain : uint32_t {
	// None was kept.
	Nothing,
	// Posted, and kept no more.
	Posted,
	// The ring has no room yet: kept on.
	NoRoom,
};

// Posts `message` by `post(message)`, which answers whether it is on the ring, or keeps it: whether
// it is on the ring. One kept before, older, goes either way.
template <class Message, class Post>
inline bool rgfxPostOrKeep(RgfxKeptPost<Message> &k, const Message &message, Post post)
{
	k.held = !post(message);
	if (k.held)
		k.message = message;
	return !k.held;
}

// The work loop's pass posts the message kept, where one is.
template <class Message, class Post>
inline RgfxKeptAgain rgfxPostKept(RgfxKeptPost<Message> &k, Post post)
{
	if (!k.held)
		return RgfxKeptAgain::Nothing;
	k.held = !post(k.message);
	return k.held ? RgfxKeptAgain::NoRoom : RgfxKeptAgain::Posted;
}

// The pass's own posts: `postAll()` tries each and answers what it did, `noRoom` among its bits
// where one found no room. There `ask()` asks the host to say once there is room, false where it
// cannot, and they are tried once more, since the host may have made the room before it was asked
// and then says nothing: as ReimsGraphics::post asks and looks again. What the last try answered
// goes into `*last`; what they did between them is returned.
template <class PostAll, class Ask>
inline uint32_t rgfxPassPosts(uint32_t noRoom, PostAll postAll, Ask ask, uint32_t *last)
{
	uint32_t did = *last = postAll();
	if ((*last & noRoom) != 0 && ask())
		did |= *last = postAll();
	return did;
}

#endif // RGFX_KEPT_POSTS_HPP_
