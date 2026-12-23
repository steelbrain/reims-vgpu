// The native test of RgfxScanoutOwner.hpp: only the task that holds the framebuffer's server
// connection owns the scanout, a new connection's task replaces the old one, a closed connection
// owns nothing, the VRAM range goes to the owner on its connection alone (never to IOFramebuffer's
// own setup, inside the open or for a new mode), the scanout's room never reaches the
// accelerator's blocks, and a task that is not the room's last owner first reads it zero, where
// the room may hold what an owner drew (RgfxRoomWrites).
#include "RgfxScanoutOwner.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "scanout_owner_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

// Tasks and connections are opaque pointers to the rule: any distinct addresses do.
int windowServer, app, nextWindowServer, kernel;
int connection, nextConnection;

// The scanout's room, as a process reads it through any of its mappings.
unsigned char room[256];

// A server connection's open as ReimsGraphics::newUserClient makes it: where the record asks, the
// room is zeroed before the connection is made.
bool open(RgfxScanoutOwner &o, const void *who, bool active, bool *cleared)
{
	const bool marked = o.beginOpen(who, active, cleared);
	if (*cleared)
		std::memset(room, 0, sizeof(room));
	return marked;
}

bool roomReads(unsigned char value)
{
	for (unsigned char b : room) {
		if (b != value)
			return false;
	}
	return true;
}
} // namespace

int main()
{
	const void *ws = &windowServer, *other = &app, *ws2 = &nextWindowServer, *k = &kernel;
	const void *oldTask = &app, *oldClient = &app;
	bool cleared = false;
	RgfxScanoutOwner o;

	// Before any server connection, no task owns the scanout.
	check(!o.holdsConnection(ws, false) && !o.holdsConnection(other, false),
	      "no owner before the server connection");
	check(!o.holdsConnection(nullptr, true), "no task is no owner");

	// The server connection's open: its task owns the scanout once it is made.
	bool marked = open(o, ws, false, &cleared);
	check(marked, "the first open is marked");
	check(!cleared, "the first owner's open zeroes nothing: the room holds the boot screen");
	check(!o.holdsConnection(ws, false), "the opening task owns nothing during its open");
	o.endOpen(ws, &connection, marked, &oldTask, &oldClient);
	check(!oldTask && !oldClient, "the first connection replaces nothing");
	check(o.holdsConnection(ws, true), "the connection's task owns the scanout while it is open");
	check(!o.holdsConnection(other, true), "another task does not");
	check(o.opening == nullptr, "the open is over");

	// A second open while the connection is held is refused by IOFramebuffer: it marks nothing,
	// makes nothing and changes no owner.
	marked = open(o, other, true, &cleared);
	check(!marked && !cleared, "an open while the connection is held is not marked");
	o.endOpen(other, nullptr, marked, &oldTask, &oldClient);
	check(!oldTask && !oldClient && o.holdsConnection(ws, true) && !o.holdsConnection(other, true),
	      "a refused open changes nothing");

	// Its connection closed (the client terminated), the task owns nothing.
	check(!o.holdsConnection(ws, false), "a closed connection owns nothing");

	// A failed open after the close: the room its task would have read is zeroed.
	std::memset(room, 0xab, sizeof(room));
	marked = open(o, other, false, &cleared);
	check(marked && cleared, "another task's open zeroes the room");
	check(roomReads(0), "its first read of the room is zero, not the last owner's frame");
	o.endOpen(other, nullptr, marked, &oldTask, &oldClient);
	check(!o.holdsConnection(other, true) && !oldTask && !oldClient && o.opening == nullptr,
	      "it owns nothing after it failed, and its open is over");

	// The next WindowServer's connection replaces the last: the caller lets the old task and
	// connection go.
	// Its open zeroes the room again: the record's last owner is still `ws`, the failed open's
	// task never owned it.
	std::memset(room, 0xcd, sizeof(room));
	marked = open(o, ws2, false, &cleared);
	check(cleared && roomReads(0), "the next WindowServer's first read is zero");
	o.endOpen(ws2, &nextConnection, marked, &oldTask, &oldClient);
	check(oldTask == ws && oldClient == &connection, "the replaced task and connection go back");
	check(o.holdsConnection(ws2, true) && !o.holdsConnection(ws, true),
	      "the new connection's task is the only owner");

	// An open whose mark another open took (two at once, the second waiting on IOFramebuffer's
	// gate) still records the connection it made, and clears no one else's mark.
	RgfxScanoutOwner racing;
	bool first = open(racing, ws, false, &cleared);
	bool second = open(racing, other, false, &cleared);
	check(first && !second, "one open in flight is marked at a time");
	racing.endOpen(other, &connection, second, &oldTask, &oldClient);
	check(racing.opening == ws, "the unmarked open leaves the other's mark");
	check(racing.holdsConnection(other, true), "and its connection is recorded");
	racing.endOpen(ws, nullptr, first, &oldTask, &oldClient);
	check(racing.opening == nullptr && racing.holdsConnection(other, true) &&
	          !racing.holdsConnection(ws, true),
	      "the marked open, refused, clears its mark");

	// The same WindowServer opening again, its connection closed, keeps its bytes: the room is
	// its own still.
	std::memset(room, 0x5a, sizeof(room));
	marked = open(o, ws2, false, &cleared);
	check(marked && !cleared && roomReads(0x5a), "the last owner's open again keeps its bytes");
	o.endOpen(ws2, nullptr, marked, &oldTask, &oldClient);
	check(!oldTask && !oldClient && o.opening == nullptr, "a failed reopen replaces nothing");

	// The record's end hands back what it held.
	o.clear(&oldTask, &oldClient);
	check(oldTask == ws2 && oldClient == &nextConnection, "the record's end hands back its own");
	check(!o.holdsConnection(ws2, true), "and owns nothing after");

	// The VRAM range: the owner on the connection it holds, and no one else: not the kernel, not
	// a task whose open is in flight.
	check(!rgfxMayMapVram(k, k, false, false) && !rgfxMayMapVram(k, k, true, false),
	      "the kernel does not map the VRAM range");
	check(rgfxMayMapVram(ws, k, true, false), "the owner on its connection does");
	check(!rgfxMayMapVram(other, k, false, false), "no other task does");
	check(!rgfxMayMapVram(nullptr, k, true, false), "a null task does not");
	// Nor IOFramebuffer's setup for a new mode, which runs on the thread of the owner that set
	// it: the range it gets there is the memory size it publishes, which it then never does.
	RgfxScanoutOwner setting;
	const void *wsThread = &windowServer, *otherThread = &app;
	check(!setting.inSetup(wsThread) && !setting.inSetup(nullptr), "no setup before one begins");
	const void *outer = setting.beginSetup(wsThread);
	check(outer == nullptr, "the first setup runs inside none");
	check(setting.inSetup(wsThread) && !setting.inSetup(otherThread),
	      "the setup's thread is marked, and no other");
	check(!rgfxMayMapVram(ws, k, true, setting.inSetup(wsThread)),
	      "the owner's setup for a new mode does not map the VRAM range");
	check(rgfxMayMapVram(ws, k, true, setting.inSetup(otherThread)),
	      "the owner's other threads on its connection do, meanwhile");
	const void *inner = setting.beginSetup(otherThread);
	check(inner == wsThread && setting.inSetup(otherThread), "a setup inside it is marked");
	setting.endSetup(inner);
	check(setting.inSetup(wsThread), "and its end puts the outer one back");
	setting.endSetup(outer);
	check(!setting.inSetup(wsThread) && setting.settingUp == nullptr, "no setup after it ends");
	check(rgfxMayMapVram(ws, k, true, setting.inSetup(wsThread)),
	      "and the owner maps the range on its connection again");
	// The scanout's room: the span, inside the region, never past the accelerator's blocks.
	const uint64_t cursor = 256 * 256 * 4;
	check(rgfxScanoutRoom(0x40000000, cursor) == RGFX_SCANOUT_SPAN, "the 1 GiB region's room");
	check(RGFX_ALLOCATIONS_OFFSET + rgfxScanoutRoom(0x40000000, cursor) ==
	          RGFX_CONTEXT_ALLOCATIONS_OFFSET,
	      "the room ends where the accelerator's blocks start");
	check(rgfxScanoutRoom(0x1000000, cursor) == 0x1000000 - RGFX_ALLOCATIONS_OFFSET - cursor,
	      "a region smaller than the span: what it holds before the cursor");
	check(rgfxScanoutRoom(RGFX_ALLOCATIONS_OFFSET + cursor, cursor) == 0,
	      "a region with no room past its head");
	// An 8K frame fits the room; a 16K-wide one, which the old room let through, does not.
	check(30720ull * 4320 <= rgfxScanoutRoom(0x40000000, cursor), "an 8K frame fits");
	check(65536ull * 4320 > rgfxScanoutRoom(0x40000000, cursor), "a 16K-wide one does not");

	// A room of a device whose displays are plugged in and out: zeroed for a new owner only where
	// its display was plugged in since its last zeros; without DISPLAY_CONNECT, always.
	RgfxRoomWrites never;
	never.listed(false);
	check(!never.zeroes(true, true), "a room never plugged in is not zeroed for a new owner");
	check(never.zeroes(true, false), "without DISPLAY_CONNECT a new owner's room is zeroed");
	check(!never.zeroes(false, false) && !never.zeroes(false, true),
	      "nor any room where the open asks for no zeros");
	never.ownerMoved(false);
	check(!never.zeroes(true, true), "nor after the owner moves with it still unplugged");
	RgfxRoomWrites plugged;
	plugged.listed(true);
	plugged.listed(false);
	check(plugged.zeroes(true, true), "a room plugged in, then unplugged, is zeroed for the next owner");
	plugged.ownerMoved(false);
	check(!plugged.zeroes(true, true), "and not again while its display stays unplugged");
	plugged.listed(true);
	plugged.ownerMoved(true);
	check(plugged.zeroes(true, true), "a room still plugged in when the owner moves is zeroed at the next move");
	RgfxRoomWrites always;
	always.listed(true);
	check(always.zeroes(true, true), "display 0, always plugged in, is zeroed as before");

	std::printf("scanout_owner_test: OK (%d checks)\n", checks);
	return 0;
}
