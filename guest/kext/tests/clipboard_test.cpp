// The rules shared with the kext. No device and no pasteboard needed.
#include "RgfxClipboard.hpp"
#include "check.hpp"

int main()
{
	RgfxClipboard push = {};
	push.version = RGFX_CLIPBOARD_VERSION;
	push.operation = RGFX_CLIPBOARD_PUSH;
	push.session = 7;
	push.transfer = 1;
	push.total = RGFX_CLIPBOARD_ITEM_MAX;
	push.length = RGFX_CLIPBOARD_CHUNK;
	auto valid = [](const RgfxClipboard &c) { return rgfxClipboardSend(c, sizeof(c) + c.length); };
	check(valid(push), "a full chunk of the largest item");
	check(!rgfxClipboardSend(push, sizeof(push) + push.length - 1), "short input");
	RgfxClipboard bad = push;
	bad.length++;
	check(!valid(bad), "larger than the staging area");
	bad = push;
	bad.total++;
	check(!valid(bad), "too much aggregate data and framing");
	bad = push;
	bad.offset = UINT32_MAX;
	check(!valid(bad), "wrapping end");
	bad.offset = bad.total - bad.length;
	check(valid(bad), "exact end");
	bad.offset++;
	check(!valid(bad), "one byte too far");
	bad = push;
	bad.header.seqno = 1;
	check(!valid(bad), "the kext owns the ring header");
	bad = push;
	bad.sequence = 1;
	check(!valid(bad), "only the host supplies a staging sequence");
	bad = push;
	bad.transfer = 0;
	check(!valid(bad), "no transfer zero");
	bad = {};
	bad.version = RGFX_CLIPBOARD_VERSION;
	bad.operation = RGFX_CLIPBOARD_READY;
	check(!valid(bad), "READY belongs to the connection");
	bad.operation = RGFX_CLIPBOARD_CLOSED;
	check(!valid(bad), "CLOSED belongs to the connection");

	RgfxClipboardMailbox box;
	RgfxClipboard event = {};
	check(!box.take(event) && !box.accepts(push), "idle before ACTIVE");
	RgfxClipboard active = {};
	active.version = RGFX_CLIPBOARD_VERSION;
	active.operation = RGFX_CLIPBOARD_ACTIVE;
	active.session = 7;
	active.active = 1;
	RgfxClipboard set = push;
	set.operation = RGFX_CLIPBOARD_SET;
	set.set_epoch = 3;
	set.transfer = 3;
	set.sequence = 14;
	set.total = set.length + 4;
	check(!box.receive(set), "SET without ACTIVE");
	check(box.receive(active) && box.accepts(push), "a new client's ACTIVE");
	check(box.receive(set) && !box.accepts(push), "a host change supersedes a guest copy");
	check(box.take(event) && event.operation == RGFX_CLIPBOARD_ACTIVE && event.set_epoch == 0,
	      "deliver ACTIVE first");
	check(!box.readable(set), "only a delivered SET can be read");
	check(box.take(event) && box.readable(event) && !box.take(event), "one SET");
	bad = set;
	bad.length--;
	check(!box.readable(bad), "no change of the delivered length");
	RgfxClipboard ack = {};
	ack.version = RGFX_CLIPBOARD_VERSION;
	ack.operation = RGFX_CLIPBOARD_ACK;
	ack.session = set.session;
	ack.set_epoch = set.set_epoch;
	ack.transfer = set.transfer;
	ack.offset = set.length;
	check(valid(ack) && box.accepts(ack), "ACK up to the end of the chunk");
	bad = ack;
	bad.offset--;
	check(!box.accepts(bad), "wrong ACK end");
	bad = ack;
	bad.total = set.total;
	check(!valid(bad), "an ACK has no total");
	RgfxClipboardMailbox waiting = box;
	waiting.sent(ack);
	check(!waiting.accepts(ack) && !waiting.readable(set) && !waiting.accepts(push),
	      "no second ACK, read or guest transfer between chunks");
	RgfxClipboard last = set;
	last.offset = set.length;
	last.length = 4;
	last.sequence++;
	check(box.receive(last), "the next chunk beats the ACK's COMPLETE");
	box.sent(ack);
	check(!box.readable(set) && !box.accepts(ack), "the old chunk has gone");
	check(box.take(event) && box.readable(last), "the next chunk stays");
	ack.offset = last.total;
	check(box.accepts(ack), "ACK the last chunk");
	box.sent(ack);
	check(!box.readable(last) && !box.accepts(ack) && !box.accepts(push),
	      "the last ACK retires the chunk and changes the epoch");
	push.set_epoch = ack.set_epoch;
	check(box.accepts(push), "guest echoes the new host stamp");
	active.set_epoch = push.set_epoch;
	active.active = 0;
	check(box.receive(active) && box.accepts(push), "the final copy on focus loss");
	active.session++;
	check(box.receive(active) && !box.accepts(push), "disable cancels the last copy");
	push.session++;
	check(!box.accepts(push), "no final copy from a never active session");
	active.active = 1;
	active.session++;
	check(box.receive(active) && !box.receive(set), "old session cannot replace a newer one");
	set.session = active.session;
	set.set_epoch++;
	check(box.receive(set) && box.take(event) && box.take(event) && box.readable(set),
	      "another SET");
	box.clear();
	check(!box.readable(set) && !box.take(event), "close and resume discard unread data");

	uint64_t sequence = 12;
	unsigned copies = 0;
	check(!rgfxClipboardCopy(&sequence, 11, [&] { copies++; }) && copies == 0,
	      "a cancelled staging area is left alone");
	check(!rgfxClipboardCopy(&sequence, 12, [&] { sequence = 0; }) &&
	          !rgfxClipboardCopy(&sequence, 0, [&] { copies++; }) && copies == 0,
	      "invalidate while copying and never copy from sequence zero");
	sequence = 13;
	check(!rgfxClipboardCopy(&sequence, 13, [&] { sequence = 14; }),
	      "staging reused before the copy ended");
	check(rgfxClipboardCopy(&sequence, 14, [&] { copies++; }) && copies == 1,
	      "staging unchanged through the copy");
	std::printf("clipboard_test: OK (%d checks)\n", checks);
	return 0;
}
