// Exercise the agent with an in-memory user client, on hosts without AppKit too.
#include "Clipboard.hpp"
#include "RgfxClipboard.hpp"

#include <cassert>

using namespace clipboard;

namespace {

void representations()
{
	auto accept = [](uint32_t, const uint8_t *, size_t) { return true; };
	Item item;
	assert(item.empty() && item.encoded() == Bytes(4));
	assert(decode(item.encoded(), accept));
	assert(item.add(RGFX_CLIPBOARD_TEXT, "a", 1));
	assert(!item.add(RGFX_CLIPBOARD_TEXT, nullptr, 0));
	assert(item.add(RGFX_CLIPBOARD_HTML, "<b>", 3));
	assert(item.add(RGFX_CLIPBOARD_RTF, nullptr, 0));
	const Bytes &bytes = item.encoded();
	assert(bytes == Bytes({3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 'a',
	                       3, 0, 0, 0, 3, 0, 0, 0, '<', 'b', '>',
	                       4, 0, 0, 0, 0, 0, 0, 0}));
	assert(decode(bytes, accept));
	for (size_t end = 0; end < bytes.size(); ++end)
		assert(!decode(Bytes(bytes.begin(), bytes.begin() + end), accept));
	Bytes bad = bytes;
	bad[13] = RGFX_CLIPBOARD_TEXT;
	assert(!decode(bad, accept));
	bad[13] = 0xff;
	assert(!decode(bad, accept));
	bad = bytes;
	bad.push_back(0);
	assert(!decode(bad, accept));
	assert(!item.add(RGFX_CLIPBOARD_PNG, nullptr, RGFX_CLIPBOARD_MAX - 3));
	assert(item.room() == RGFX_CLIPBOARD_MAX - 4);
	Bytes image(item.room());
	assert(item.add(RGFX_CLIPBOARD_PNG, image.data(), image.size()));
	assert(decode(item.encoded(), accept));
	assert(!item.add(RGFX_CLIPBOARD_URL, "a", 1));
}

struct Port {
	const Bytes &host;
	Bytes guest;
	std::vector<RgfxClipboard> sent;
	Result status = Result::done;

	Result read(const RgfxClipboard &event, uint8_t *out)
	{
		assert(event.total == host.size());
		memcpy(out, host.data() + event.offset, event.length);
		return status;
	}

	Result send(const RgfxClipboard &message, const uint8_t *data)
	{
		assert(message.version == RGFX_CLIPBOARD_VERSION);
		assert(!message.sequence && !message.active);
		if (message.operation == RGFX_CLIPBOARD_ACK) {
			assert(!data && !message.length && !message.total);
		} else {
			assert(message.operation == RGFX_CLIPBOARD_PUSH);
			assert(data && message.length && message.length <= RGFX_CLIPBOARD_CHUNK);
			if (!message.offset)
				guest.clear();
			assert(message.offset == guest.size());
			guest.insert(guest.end(), data, data + message.length);
		}
		sent.push_back(message);
		return status;
	}
};

void transfers()
{
	Session session;
	RgfxClipboard active = {};
	active.version = RGFX_CLIPBOARD_VERSION;
	active.operation = RGFX_CLIPBOARD_ACTIVE;
	active.session = 1;
	active.active = 1;
	assert(!session.activate(active, 10));
	assert(!session.changed(10));

	Item item;
	Bytes image(RGFX_CLIPBOARD_CHUNK, 0x7f);
	assert(item.add(RGFX_CLIPBOARD_PNG, image.data(), image.size()));
	Port port{item.encoded(), {}, {}};
	unsigned published = 0;
	auto publish = [&](const Bytes &bytes, int64_t &count) {
		assert(bytes == port.host && port.sent.size() == 1);
		++published;
		count = 11;
		return true;
	};
	RgfxClipboard first = {};
	first.version = RGFX_CLIPBOARD_VERSION;
	first.operation = RGFX_CLIPBOARD_SET;
	first.session = active.session;
	first.set_epoch = 2;
	first.transfer = 9;
	first.sequence = 3;
	first.total = static_cast<uint32_t>(item.encoded().size());
	first.length = RGFX_CLIPBOARD_CHUNK;
	assert(session.receive(first, port, publish) == Result::done);
	assert(!session.changed(11) && !published);
	assert(port.sent.size() == 1 && port.sent[0].offset == first.length);
	auto last = first;
	last.sequence++;
	last.offset = first.length;
	last.length = first.total - last.offset;
	assert(session.receive(last, port, publish) == Result::done);
	assert(published == 1 && !session.changed(11));
	assert(port.sent.size() == 2 && port.sent[1].offset == first.total);
	assert(port.sent[1].transfer == first.transfer);

	assert(session.changed(12));
	assert(session.push(item, 12, port) == Result::done);
	assert(!session.changed(12) && port.guest == item.encoded());
	assert(port.sent.size() == 4 && port.sent.back().transfer == 1);
	assert(port.sent[2].offset == 0 && port.sent[3].offset == first.length);
	assert(port.sent[2].session == 1 && port.sent[3].set_epoch == 2);

	// Copy and switch before the next poll. One last observation, then none.
	active.active = 0;
	active.set_epoch = first.set_epoch;
	assert(session.activate(active, 13) && session.changed(13));
	assert(session.push(Item(), 13, port) == Result::done);
	assert(port.sent.back().transfer == 2 && port.guest == Bytes(4));
	// Replay the commands against the kext's mailbox. Only a matching ACK
	// releases the last SET, and only the current stamp may push on focus loss.
	RgfxClipboardMailbox mailbox;
	RgfxClipboard event = {};
	auto initial = active;
	initial.active = 1;
	initial.set_epoch = 0;
	assert(mailbox.receive(initial) && mailbox.take(event));
	for (size_t i = 0; i < port.sent.size(); ++i) {
		if (i < 2) {
			assert(mailbox.receive(i ? last : first) && mailbox.take(event));
			assert(mailbox.readable(event));
		}
		if (i == 4)
			assert(mailbox.receive(active) && mailbox.take(event));
		const RgfxClipboard &message = port.sent[i];
		assert(rgfxClipboardSend(message, sizeof(message) + message.length));
		assert(mailbox.accepts(message));
		mailbox.sent(message);
	}
	assert(!session.activate(active, 14));
	active.active = 1;
	++active.session;
	assert(!session.activate(active, 14) && !session.changed(14));
	assert(session.receive(first, port, publish) == Result::cancelled);
	first.session = active.session;
	port.status = Result::cancelled;
	assert(session.receive(first, port, publish) == Result::cancelled);
	assert(session.push(item, 15, port) == Result::cancelled && session.changed(15));
	port.status = Result::done;
	assert(session.receive(first, port, publish) == Result::done);
	last.session = first.session;
	++last.transfer;
	assert(session.receive(last, port, publish) == Result::reconnect);
	assert(published == 1);
	// Disabling changes the session and drops a partially received copy.
	active.active = 0;
	++active.session;
	assert(!session.activate(active, 15));
	assert(session.receive(last, port, publish) == Result::cancelled);
	assert(mailbox.receive(active) && !mailbox.accepts(port.sent.back()));
}

} // namespace

int main()
{
	representations();
	transfers();
}
