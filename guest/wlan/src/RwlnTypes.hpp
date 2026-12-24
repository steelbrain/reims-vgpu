/*
 * What Apple's Wi-Fi kexts are built of, as the running kernel has it: for each type they allocate,
 * a record with the type's name, its size and its signature, a digit for every eight bytes that
 * says whether a pointer lies there (xnu's kalloc_type_view, in the section __kalloc_type). Between
 * the macOS builds of one line that we have compared they are all the same, and between two macOS
 * versions dozens differ. So on a build the kext does not know they tell whether Apple changed the
 * types it was built against (RwlnBuild.hpp).
 *
 * They cannot tell everything. Most of the small blocks a request brings have no record, and those
 * that have one have no signature: a field moved inside one of the same size is not seen.
 *
 * It only reads, and follows no address that is outside the kext's own segments. Nothing here needs
 * the kernel, so the native tests run it (tests/types_test.cpp).
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// The types of one kext: how many, and a sum over them that no order changes.
struct RwlnTypes {
	uint32_t count;
	uint64_t sum;

	bool operator==(const RwlnTypes &other) const { return count == other.count && sum == other.sum; }
};

class IOService;
// In the kext: whether the running macOS, which it does not know, has the types of one it knows, as
// a word for RWL_REG_DRIVER. The types go on `device` in the registry, as numbers.
uint32_t rwlnCompareTypes(IOService *device);

// A kext's header in the kernel's memory, and what its load commands say of its segments and records.
class RwlnKext {
public:
	static constexpr uint32_t kSegmentsMax = 16;
	static constexpr uint32_t kCommandsMax = 0x10000;
	static constexpr uint32_t kRecordSize = 64;
	static constexpr uint32_t kRecordsMax = 4096;
	static constexpr size_t kNameMax = 256, kSignatureMax = 4096;

	// False where the header is not one of a 64-bit kext, or says something that does not add up.
	// `header` has to be readable; everything after it is read only as far as its first segment goes.
	bool open(const void *header)
	{
		const auto *at = static_cast<const uint8_t *>(header);
		count = 0;
		records = nullptr;
		recordsSize = 0;
		if (!at || get<uint32_t>(at, 0) != kMagic || get<uint32_t>(at, 12) != kKextBundle)
			return false;
		const uint32_t commands = get<uint32_t>(at, 16), size = get<uint32_t>(at, 20);
		// The commands lie in the page of the header or the pages behind it, all of the segment that
		// has the header, which is told of first.
		if (size > kCommandsMax || size < 72 || get<uint32_t>(at, 32) != kSegment)
			return false;
		if (get<uint64_t>(at, 32 + 32) < 32ull + size)
			return false;
		// How far the kernel has moved the kext from the addresses its commands give.
		moved = reinterpret_cast<uint64_t>(at) - get<uint64_t>(at, 32 + 24);
		uint32_t offset = 32;
		const uint32_t end = 32 + size;
		for (uint32_t i = 0; i < commands; i++) {
			if (end - offset < 8)
				return false;
			const uint32_t kind = get<uint32_t>(at, offset), length = get<uint32_t>(at, offset + 4);
			if (length < 8 || length % 8 != 0 || length > end - offset)
				return false;
			if (kind == kSegment && !segment(at + offset, length))
				return false;
			offset += length;
		}
		return records && recordsSize % kRecordSize == 0 && recordsSize / kRecordSize <= kRecordsMax &&
		       has(records, recordsSize);
	}

	// Whether the `size` bytes at `at` lie in one of its segments.
	bool has(const void *at, uint64_t size) const
	{
		return size != 0 && behind(reinterpret_cast<uint64_t>(at)) >= size;
	}

	// Its types; false where a record does not add up. `room` is for kRecordsMax numbers.
	bool types(uint64_t *room, RwlnTypes &out) const
	{
		uint32_t found = 0;
		for (size_t at = 0; at < recordsSize; at += kRecordSize) {
			const uint8_t *record = records + at;
			uint64_t hash = kHashStart;
			if (!text(get<uint64_t>(record, 0x10), kNameMax, false, hash) ||
			    !text(get<uint64_t>(record, 0x20), kSignatureMax, true, hash))
				return false;
			// The kernel puts an index of its own into the top byte as it starts.
			const uint32_t size = get<uint32_t>(record, 0x2c) & 0xffffff;
			for (int i = 0; i < 3; i++)
				hash = mix(hash, static_cast<uint8_t>(size >> 8 * i));
			// A type has a record for each place that allocates it, and counts once.
			uint32_t low = 0, high = found;
			while (low < high) {
				const uint32_t middle = (low + high) / 2;
				if (room[middle] < hash)
					low = middle + 1;
				else
					high = middle;
			}
			if (low < found && room[low] == hash)
				continue;
			memmove(room + low + 1, room + low, (found - low) * sizeof(*room));
			room[low] = hash;
			found++;
		}
		out = {found, 0};
		for (uint32_t i = 0; i < found; i++)
			out.sum += room[i];
		return found != 0;
	}

private:
	static constexpr uint32_t kMagic = 0xfeedfacf, kKextBundle = 0xb, kSegment = 0x19;
	static constexpr uint64_t kHashStart = 0xcbf29ce484222325, kHashStep = 0x100000001b3; // FNV-1a

	template <typename T> static T get(const uint8_t *at, size_t offset)
	{
		T value;
		memcpy(&value, at + offset, sizeof(value));
		return value;
	}
	static uint64_t mix(uint64_t hash, uint8_t byte) { return (hash ^ byte) * kHashStep; }
	static bool named(const uint8_t *field, const char *name)
	{
		return strncmp(reinterpret_cast<const char *>(field), name, 16) == 0;
	}

	bool segment(const uint8_t *command, uint32_t length)
	{
		if (length < 72)
			return false;
		const uint32_t sections = get<uint32_t>(command, 64);
		if (sections > (length - 72) / 80)
			return false;
		const uint64_t start = get<uint64_t>(command, 24) + moved, size = get<uint64_t>(command, 32);
		// The symbols' segment may be gone once macOS runs.
		if (size == 0 || named(command + 8, "__LINKEDIT"))
			return true;
		if (count == kSegmentsMax || start + size < start)
			return false;
		segments[count++] = {start, size};
		for (uint32_t i = 0; i < sections; i++) {
			const uint8_t *section = command + 72 + 80 * i;
			if (!named(section, "__kalloc_type"))
				continue;
			if (records)
				return false;
			records = reinterpret_cast<const uint8_t *>(get<uint64_t>(section, 32) + moved);
			recordsSize = get<uint64_t>(section, 40);
		}
		return true;
	}

	// How many bytes there are from `address` to the end of the segment it lies in.
	uint64_t behind(uint64_t address) const
	{
		for (uint32_t i = 0; i < count; i++)
			if (address >= segments[i].start && address - segments[i].start < segments[i].size)
				return segments[i].size - (address - segments[i].start);
		return 0;
	}

	// Takes the text at `address`, with its end, into `hash`.
	bool text(uint64_t address, size_t most, bool mayBeNone, uint64_t &hash) const
	{
		if (address == 0 && mayBeNone) {
			hash = mix(hash, 0);
			return true;
		}
		const uint64_t room = behind(address);
		const auto *at = reinterpret_cast<const uint8_t *>(address);
		for (size_t i = 0; i < most && i < room; i++) {
			hash = mix(hash, at[i]);
			if (at[i] == 0)
				return i != 0 || mayBeNone;
		}
		return false;
	}

	struct {
		uint64_t start, size;
	} segments[kSegmentsMax];
	uint32_t count = 0;
	uint64_t moved = 0;
	const uint8_t *records = nullptr;
	uint64_t recordsSize = 0;
};
