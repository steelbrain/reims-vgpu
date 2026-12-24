// The types Apple's Wi-Fi kexts are built of, read from a made-up kext (RwlnTypes.hpp).
#include "RwlnTypes.hpp"
#include "check.hpp"

#include <string>
#include <vector>

namespace {

struct Type {
	std::string name, signature;
	uint32_t size;
	uint32_t index = 0; // what the kernel puts into the size's top byte
};

// A kext in memory: its header and texts in one segment, its records in another, and a third whose
// memory is gone. Its commands give addresses `away` bytes from where it is.
struct Kext {
	static constexpr size_t kText = 0x4000, kData = 0x4000;
	alignas(16) uint8_t memory[kText + kData] = {};
	uint64_t away;
	size_t recordsAt = kText + 0x40;
	size_t commands = 0, used = 32, texts = 0x1000;

	template <typename T> void put(size_t at, T value) { memcpy(memory + at, &value, sizeof(value)); }
	uint64_t address(size_t at) const { return reinterpret_cast<uint64_t>(memory + at); }

	void segment(const char *name, uint64_t start, uint64_t size, size_t section = 0, uint64_t length = 0)
	{
		const size_t at = used;
		put<uint32_t>(at, 0x19);
		put<uint32_t>(at + 4, section ? 152 : 72);
		memcpy(memory + at + 8, name, strlen(name));
		put<uint64_t>(at + 24, start - away);
		put<uint64_t>(at + 32, size);
		if (section) {
			put<uint32_t>(at + 64, 1);
			memcpy(memory + at + 72, "__kalloc_type", 13);
			memcpy(memory + at + 88, name, strlen(name));
			put<uint64_t>(at + 72 + 32, address(section) - away);
			put<uint64_t>(at + 72 + 40, length);
		}
		used += section ? 152 : 72;
		commands++;
	}
	uint64_t text(const std::string &said)
	{
		memcpy(memory + texts, said.c_str(), said.size() + 1);
		texts += said.size() + 1;
		return address(texts - said.size() - 1);
	}
	Kext(const std::vector<Type> &types, uint64_t away = 0) : away(away)
	{
		put<uint32_t>(0, 0xfeedfacf);
		put<uint32_t>(12, 0xb);
		segment("__TEXT", address(0), kText);
		segment("__DATA_CONST", address(kText), kData, recordsAt, types.size() * 64);
		segment("__LINKEDIT", 0x1000, 0x1000);
		put<uint32_t>(16, static_cast<uint32_t>(commands));
		put<uint32_t>(20, static_cast<uint32_t>(used - 32));
		size_t at = recordsAt;
		for (const Type &type : types) {
			memset(memory + at, 0xa5, 64); // the kernel's own, in what is not read
			put<uint64_t>(at + 0x10, text(type.name));
			put<uint64_t>(at + 0x20, text(type.signature));
			put<uint32_t>(at + 0x2c, type.size | type.index << 24);
			at += 64;
		}
	}
};

uint64_t room[RwlnKext::kRecordsMax];

bool read(const Kext &kext, RwlnTypes &types)
{
	RwlnKext opened;
	return opened.open(kext.memory) && opened.types(room, types);
}
RwlnTypes of(const std::vector<Type> &types, uint64_t away = 0)
{
	RwlnTypes read_ = {};
	check(read(Kext(types, away), read_), "a kext that adds up is read");
	return read_;
}

const std::vector<Type> kTypes = {
    {"Controller_IVars", "1122", 0x20}, {"scan_data", "", 0x1598}, {"Peer", "12", 0x10}};

} // namespace

int main()
{
	check(of({{"site.T", "12", 0x10}}) == RwlnTypes{1, 0x330ea7262d10d857}, "one type, as another program sums it");
	const RwlnTypes known = of(kTypes);
	check(known.count == 3, "each type counts");
	check(of({kTypes[2], kTypes[0], kTypes[1]}) == known, "in any order");
	check(of({kTypes[0], kTypes[1], kTypes[2], kTypes[0]}) == known, "once, for all its places");
	check(of(kTypes, 0x12340000) == known, "wherever the kernel has put it");
	auto with = [](size_t at, Type type) {
		std::vector<Type> types = kTypes;
		types[at] = type;
		return types;
	};
	check(of(with(0, {"Controller_IVars", "1122", 0x20, 0x7f})) == known, "the kernel's index is not the size");
	check(!(of(with(1, {"scan_data", "", 0x1590})) == known), "another size");
	check(!(of(with(0, {"Controller_IVars", "1212", 0x20})) == known), "a field moved");
	check(!(of(with(2, {"Peers", "12", 0x10})) == known), "another name");
	check(!(of({kTypes[0], kTypes[1]}) == known), "a type gone");
	std::vector<Type> more = kTypes;
	more.push_back({"New", "2", 8});
	check(!(of(more) == known), "a new type");

	// Whatever does not add up is no answer, and nothing outside the segments is read.
	RwlnTypes none = {};
	auto bad = [&](const char *what, auto change) {
		Kext kext(kTypes);
		change(kext);
		check(!read(kext, none), what);
	};
	const size_t text = 32, data = 32 + 72;
	bad("no header", [](Kext &k) { k.put<uint32_t>(0, 0); });
	bad("not a kext", [](Kext &k) { k.put<uint32_t>(12, 2); });
	bad("commands past their segment", [&](Kext &k) { k.put<uint64_t>(text + 32, 0x40); });
	bad("a command past the commands", [&](Kext &k) { k.put<uint32_t>(data + 4, 0x1000); });
	bad("a command with no length", [&](Kext &k) { k.put<uint32_t>(data + 4, 0); });
	bad("more commands than there are", [](Kext &k) { k.put<uint32_t>(16, 99); });
	bad("more sections than there are", [&](Kext &k) { k.put<uint32_t>(data + 64, 2); });
	bad("a segment past the address space", [&](Kext &k) { k.put<uint64_t>(data + 32, ~0ull); });
	bad("no records", [&](Kext &k) { k.put<uint8_t>(data + 72, 'x'); });
	bad("half a record", [&](Kext &k) { k.put<uint64_t>(data + 72 + 40, 96); });
	bad("records past their segment", [&](Kext &k) { k.put<uint64_t>(data + 72 + 40, Kext::kData); });
	bad("too many records", [&](Kext &k) { k.put<uint64_t>(data + 72 + 40, 64ull * 5000); });
	bad("a name outside", [](Kext &k) { k.put<uint64_t>(k.recordsAt + 0x10, 0x1000); });
	bad("a name in the segment that is gone", [](Kext &k) { k.put<uint64_t>(k.recordsAt + 0x10, 0x1800); });
	bad("no name", [](Kext &k) { k.put<uint64_t>(k.recordsAt + 0x10, 0); });
	bad("a name without an end", [](Kext &k) {
		memset(k.memory + Kext::kText - 8, 'x', 8);
		k.put<uint64_t>(k.recordsAt + 0x10, k.address(Kext::kText - 8));
	});
	RwlnKext nothing;
	check(!nothing.open(nullptr), "no kext");
	{
		Kext kext(kTypes);
		kext.put<uint64_t>(kext.recordsAt + 64 + 0x20, 0);
		check(read(kext, none) && none == known, "no signature is an empty one");
	}
	std::printf("types_test: OK (%d checks)\n", checks);
	return 0;
}
