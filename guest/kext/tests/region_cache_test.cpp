// The native test of the cache modes the kext's mappings ask for, read from its sources. A mapping
// asks its memory's one VM object for a cache mode, and one that differs from the object's makes
// the kernel wait there for every fault in flight on it, holding the lock those faults need: the
// guest froze where IOFramebuffer mapped the aperture, a sub-range of the region then, at a mode
// change while a process touched a block of it (ReimsGraphics::roomMemory). So each descriptor
// that processes' mappings share is asked for one cache mode everywhere, and every range the
// framebuffer hands to IOFramebuffer, which picks a mode of its own, is a descriptor of its own. A
// new mapping fails here until its descriptor and its mode are listed below.
#include "check.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

namespace {
// A source's text with its comments and its runs of spaces gone.
std::string source(const std::filesystem::path &path)
{
	std::ifstream in(path);
	std::string out, line;
	while (std::getline(in, line)) {
		const size_t comment = line.find("//");
		std::stringstream words(comment == std::string::npos ? line : line.substr(0, comment));
		std::string word;
		while (words >> word)
			out += word + " ";
	}
	return out;
}

size_t count(const std::string &text, const std::string &what)
{
	size_t n = 0;
	for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1))
		n++;
	return n;
}

// The text from the "(" at `open` to its ")".
std::string call(const std::string &text, size_t open)
{
	int depth = 0;
	for (size_t at = open; at < text.size(); at++) {
		depth += text[at] == '(' ? 1 : text[at] == ')' ? -1 : 0;
		if (depth == 0)
			return text.substr(open, at + 1 - open);
	}
	return text.substr(open);
}

// The definition of ReimsGraphics' method `name`, to the next method's.
std::string method(const std::string &text, const std::string &name)
{
	const size_t from = text.find("ReimsGraphics::" + name + "(");
	check(from != std::string::npos, "ReimsGraphics::" + name + " is there");
	return text.substr(from, text.find("ReimsGraphics::", from + 16) - from);
}

const char kWriteBack[] = "kIOMapCopybackCache";
const char kCombined[] = "kIOMapWriteCombineCache";
const char kInhibit[] = "kIOMapInhibitCache";
// Asks for no mode: the object keeps the one it has.
const char kNone[] = "";
// `cache`, write-combined from the region's write-combined descriptor and write-back from the
// region's own.
const char kChosen[] = "cache";

// Every descriptor the kext maps, by the source and the name it has there, with the cache mode
// each mapping of it asks for and how many mappings there are.
struct Mapped {
	const char *file, *of, *mode;
	size_t calls;
};
const Mapped kMapped[] = {
    // The device's region and BAR 5, which the processes' windows map: write-back.
    {"ReimsGraphics.cpp", "region", kWriteBack, 3},
    {"ReimsGraphics.cpp", "of", kWriteBack, 1},
    {"RgfxAccelerator.cpp", "region", kWriteBack, 2},
    {"RgfxAcceleratorContexts.cpp", "region", kWriteBack, 3},
    // The region's and its write-combined descriptor, each with its own mode.
    {"RgfxAcceleratorContexts.cpp", "from", kChosen, 2},
    {"RgfxAcceleratorUserClientWindow.cpp", "region", kChosen, 1},
    // Ring 0's submit data, a descriptor of its own.
    {"ReimsGraphics.cpp", "span", kCombined, 1},
    // The Shared pool's and its write-combined descriptor, each with its own mode.
    {"RgfxAcceleratorContexts.cpp", "poolFrom", kChosen, 1},
    // The doorbell pages, whose BAR is uncached from the start.
    {"RgfxAcceleratorContexts.cpp", "state.doorbells", kInhibit, 1},
    // Memory of the guest's own: surfaces, chunks, the windows' memory and the video's messages.
    {"ReimsGraphicsMobile.cpp", "memory", kNone, 1},
    {"RgfxAcceleratorContexts.cpp", "md", kNone, 1},
    {"RgfxAcceleratorLocks.cpp", "md", kNone, 1},
    {"RgfxAcceleratorLocks.cpp", "memory", kNone, 1},
    {"RgfxAcceleratorUserClientWindow.cpp", "memory", kNone, 1},
    {"RgfxAcceleratorUserClientWindow.cpp", "windowMemory", kNone, 1},
    {"RgfxVtService.cpp", "memory", kNone, 1},
    {"RgfxVtService.cpp", "made", kNone, 1},
};
} // namespace

int main()
{
	size_t seen[std::size(kMapped)] = {};
	const std::string make = "createMappingInTask";
	std::vector<std::filesystem::path> paths;
	for (const auto &entry : std::filesystem::directory_iterator(RGFX_KEXT_SRC))
		if (entry.path().extension() == ".cpp" || entry.path().extension() == ".hpp")
			paths.push_back(entry.path());
	std::sort(paths.begin(), paths.end());
	size_t chosen = 0;
	for (const auto &path : paths) {
		const std::string file = path.filename().string();
		const std::string text = source(path);
		for (size_t at = text.find(make); at != std::string::npos; at = text.find(make, at + 1)) {
			check(at >= 2 && text.compare(at - 2, 2, "->") == 0 && text[at + make.size()] == '(',
			      file + ": a mapping's call reads as descriptor->createMappingInTask(");
			size_t from = at - 2;
			while (from > 0 && (std::isalnum(static_cast<unsigned char>(text[from - 1])) ||
			                    text[from - 1] == '_' || text[from - 1] == '.'))
				from--;
			const std::string of = text.substr(from, at - 2 - from);
			const std::string asks = call(text, at + make.size());
			const Mapped *mapped = nullptr;
			for (const Mapped &m : kMapped)
				if (file == m.file && of == m.of) {
					mapped = &m;
					seen[&m - kMapped]++;
				}
			check(mapped, file + ": a mapping of " + of +
			                  " is not listed here with its cache mode: " + asks);
			for (const char *mode : {kWriteBack, kCombined, kInhibit})
				check((asks.find(mode) != std::string::npos) == (std::string(mapped->mode) == mode),
				      file + ": a mapping of " + of + " asks for its one cache mode: " + asks);
			check((asks.find("| cache,") != std::string::npos) ==
			          (std::string(mapped->mode) == kChosen),
			      file + ": a mapping of " + of + " asks for its descriptor's mode: " + asks);
			// No other mode, by any name.
			std::string rest = asks;
			for (const char *known : {kWriteBack, kCombined, kInhibit})
				for (size_t k = rest.find(known); k != std::string::npos; k = rest.find(known))
					rest.erase(k, std::string(known).size());
			check(rest.find("Cache") == std::string::npos,
			      file + ": a mapping asks for a mode this test does not know: " + asks);
		}
		// The two modes of `cache`, each with its descriptor.
		chosen += count(text, "const IOOptionBits cache = combined ? kIOMapWriteCombineCache : "
		                      "kIOMapCopybackCache;");
		check(count(text, "IOOptionBits cache = ") ==
		          count(text, "const IOOptionBits cache = combined ? kIOMapWriteCombineCache : "
		                      "kIOMapCopybackCache;"),
		      file + ": `cache` is the descriptor's mode");
		// A sub-range's mappings are its parent's object's, so none is made.
		check(count(text, "withSubRange") == 0, file + ": no sub-range of a descriptor is made");
	}
	for (size_t i = 0; i < std::size(kMapped); i++)
		check(seen[i] == kMapped[i].calls, std::string(kMapped[i].file) + ": the mappings of " +
		                                       kMapped[i].of + " are the ones listed here");
	check(chosen == 4, "the four places that choose between two descriptors of one range");

	const std::filesystem::path src = RGFX_KEXT_SRC;
	const std::string contexts = source(src / "RgfxAcceleratorContexts.cpp");
	check(contexts.find("IODeviceMemory *from = combined ? state.combinedRegion : region;") !=
	              std::string::npos &&
	          contexts.find("IODeviceMemory *from = combined ? combined : region;") !=
	              std::string::npos,
	      "write-combined zeros go through the write-combined descriptor");
	check(count(contexts, "IODeviceMemory::withRange(region->getPhysicalSegment(") == 1,
	      "the write-combined descriptor is one of its own");
	check(contexts.find("IODeviceMemory *poolFrom = combined ? combined : pool;") != std::string::npos &&
	          count(contexts, "IODeviceMemory::withRange(pool->getPhysicalSegment(") == 1,
	      "a pool block's write-combined mapping comes from a descriptor of its own");
	check(source(src / "RgfxAcceleratorUserClientWindow.cpp")
	              .find("region = owner->copyWriteCombinedRegion(); const bool combined = !tail && "
	                    "region != nullptr;") != std::string::npos,
	      "a window's write-combined span comes from the write-combined descriptor");

	// What IOFramebuffer is handed: a descriptor made for the ask.
	const std::string fb = source(src / "ReimsGraphics.cpp");
	const std::string room = method(fb, "roomMemory");
	check(count(room, "return ") == 2 && count(room, "return nullptr;") == 1 &&
	          count(room, "return IODeviceMemory::withRange(") == 1,
	      "a range of the scanout's room is a descriptor of its own");
	for (const char *range : {"getApertureRange", "getVRAMRange"}) {
		const std::string body = method(fb, range);
		check(count(body, "return ") ==
		              count(body, "return nullptr;") + count(body, "return roomMemory(") &&
		          count(body, "return roomMemory(") == 1,
		      std::string(range) + " hands out a descriptor of its own");
	}
	std::printf("region_cache_test: ok\n");
	return 0;
}
