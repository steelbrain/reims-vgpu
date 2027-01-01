// One connection, used serially. Only Wait may run beside these operations.
#pragma once

#include "RgfxClipboardABI.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace clipboard {

using Bytes = std::vector<uint8_t>;

// Both guest architectures are little-endian. The next word after a representation
// need not be aligned. Only representation bytes count towards the limit.
class Item {
public:
	bool add(uint32_t format, const void *data, size_t size)
	{
		if (format < RGFX_CLIPBOARD_TEXT || format > RGFX_CLIPBOARD_PNG ||
		    size > remaining || (seen & (1u << format)))
			return false;
		size_t start = bytes.size();
		bytes.resize(start + 8 + size);
		uint32_t length = static_cast<uint32_t>(size);
		memcpy(bytes.data() + start, &format, 4);
		memcpy(bytes.data() + start + 4, &length, 4);
		if (size)
			memcpy(bytes.data() + start + 8, data, size);
		++bytes[0];
		seen |= 1u << format;
		remaining -= size;
		return true;
	}

	const Bytes &encoded() const { return bytes; }
	bool empty() const { return !seen; }
	size_t room() const { return remaining; }

private:
	Bytes bytes = Bytes(4); // A count of zero is an explicit clear.
	size_t remaining = RGFX_CLIPBOARD_MAX;
	uint32_t seen = 0;
};

// The sink prepares a private pasteboard item. It may publish only on success.
template <class Sink> bool decode(const Bytes &bytes, Sink sink)
{
	if (bytes.size() < 4 || bytes.size() > RGFX_CLIPBOARD_ITEM_MAX)
		return false;
	uint32_t count, seen = 0;
	memcpy(&count, bytes.data(), 4);
	size_t offset = 4, room = RGFX_CLIPBOARD_MAX;
	for (uint32_t i = 0; i < count; ++i) {
		if (bytes.size() - offset < 8)
			return false;
		uint32_t format, length;
		memcpy(&format, bytes.data() + offset, 4);
		memcpy(&length, bytes.data() + offset + 4, 4);
		offset += 8;
		if (format < RGFX_CLIPBOARD_TEXT || format > RGFX_CLIPBOARD_PNG ||
		    (seen & (1u << format)) || length > room || length > bytes.size() - offset ||
		    !sink(format, bytes.data() + offset, length))
			return false;
		seen |= 1u << format;
		room -= length;
		offset += length;
	}
	return offset == bytes.size();
}

enum class Result { done, cancelled, reconnect };

class Session {
public:
	bool active = false;
	int64_t generation = 0;

	// Losing focus keeps the session for one last copy. A disable or reset changes
	// it. On activation ignore changes made while the guest was not being watched.
	bool activate(const RgfxClipboard &event, int64_t current)
	{
		bool final = active && !event.active && event.session == session;
		if (event.active && (!active || event.session != session || event.set_epoch != epoch))
			generation = current;
		cancel();
		active = event.active;
		session = event.session;
		epoch = event.set_epoch;
		return final;
	}

	bool changed(int64_t current) const { return incoming.empty() && generation != current; }

	template <class Port, class Publish>
	Result receive(const RgfxClipboard &event, Port &port, Publish publish)
	{
		if (!active || event.session != session || event.set_epoch < epoch)
			return Result::cancelled;
		if (!event.transfer || !event.sequence || event.total < 4 ||
		    event.total > RGFX_CLIPBOARD_ITEM_MAX || !event.length ||
		    event.length > RGFX_CLIPBOARD_CHUNK || event.offset >= event.total ||
		    event.length > event.total - event.offset)
			return Result::reconnect;
		if (!event.offset) {
			cancel();
			epoch = event.set_epoch;
			transfer = event.transfer;
			incoming.reserve(event.total);
			total = event.total;
		}
		if (event.offset != incoming.size() || event.transfer != transfer ||
		    event.set_epoch != epoch || event.total != total)
			return Result::reconnect;
		incoming.resize(event.offset + event.length);
		Result result = port.read(event, incoming.data() + event.offset);
		if (result != Result::done) {
			cancel();
			return result;
		}
		auto ack = command(RGFX_CLIPBOARD_ACK, transfer);
		ack.offset = static_cast<uint32_t>(incoming.size());
		if (ack.offset == total) {
			bool ok = publish(incoming, generation);
			cancel();
			if (!ok)
				return Result::reconnect;
		}
		result = port.send(ack, nullptr);
		if (result != Result::done)
			cancel();
		return result;
	}

	template <class Port> Result push(const Item &item, int64_t current, Port &port)
	{
		const Bytes &bytes = item.encoded();
		auto push = command(RGFX_CLIPBOARD_PUSH, ++lastPush);
		push.total = static_cast<uint32_t>(bytes.size());
		while (push.offset < push.total) {
			push.length = std::min<uint32_t>(RGFX_CLIPBOARD_CHUNK, push.total - push.offset);
			Result result = port.send(push, bytes.data() + push.offset);
			if (result != Result::done)
				return result;
			push.offset += push.length;
		}
		generation = current;
		return Result::done;
	}

private:
	RgfxClipboard command(uint32_t operation, uint64_t id) const
	{
		RgfxClipboard out = {};
		out.version = RGFX_CLIPBOARD_VERSION;
		out.operation = operation;
		out.session = session;
		out.set_epoch = epoch;
		out.transfer = id;
		return out;
	}

	void cancel() { Bytes().swap(incoming); }

	Bytes incoming;
	uint32_t total = 0;
	uint64_t session = 0, epoch = 0, transfer = 0, lastPush = 0;
};

} // namespace clipboard
