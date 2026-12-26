// RgfxGate starts before the platform expert does, which waits for RgfxGate in some starts. So
// nothing in its sources may wait for what the platform expert, or a driver after it, brings:
//  - IOKit's memory descriptors wait until it is known whether the machine has a system mapper,
//    unless they are asked for with kIOMemoryMapperNone. Without it macOS 26.7.5 stood still at
//    the Apple logo in some starts (docs/lessons.md);
//  - the calls in `never` wait for a service, a mapper or for matching to end.

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

// `text` without its comments. The sources have no // or /* in a string that would matter here.
std::string code(const std::string &text) {
	std::string out;
	for (size_t i = 0; i < text.size();) {
		if (text.compare(i, 2, "//") == 0) {
			i = text.find('\n', i);
		} else if (text.compare(i, 2, "/*") == 0) {
			i = text.find("*/", i);
			i = i == std::string::npos ? i : i + 2;
		} else {
			out += text[i++];
			continue;
		}
		if (i == std::string::npos)
			break;
	}
	return out;
}

const std::vector<std::string> never = {
    "waitQuiet",           "waitForMatchingService", "waitForService",
    "waitForSystemMapper", "checkForSystemMapper",   "copyMapperForDevice",
    "waitForState",        "IOMallocContiguous",     "IODMACommand",
};
const std::vector<std::string> descriptors = {
    "IOBufferMemoryDescriptor::in", "IOBufferMemoryDescriptor::with", "IOMemoryDescriptor::with",
    "IOMultiMemoryDescriptor::with", "IOSubMemoryDescriptor::with",
};

// What in `text` can wait, or nothing.
std::string waits(const std::string &text) {
	const std::string c = code(text);
	for (const std::string &name : never)
		if (c.find(name) != std::string::npos)
			return name;
	for (const std::string &name : descriptors)
		for (size_t at = c.find(name); at != std::string::npos; at = c.find(name, at + 1)) {
			const std::string call = c.substr(at, c.find(';', at) - at);
			if (call.find("kIOMemoryMapperNone") == std::string::npos)
				return name + " without kIOMemoryMapperNone";
		}
	return "";
}

} // namespace

int main() {
	assert(waits("m = IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, kIODirectionIn, n, n);") !=
	       "");
	assert(waits("m = IOBufferMemoryDescriptor::inTaskWithOptions(\n kernel_task, kIODirectionIn |\n "
	             "kIOMemoryMapperNone, n, n);") == "");
	assert(waits("m = IOBufferMemoryDescriptor::withCapacity(n, kIODirectionIn); // "
	             "kIOMemoryMapperNone") != "");
	assert(waits("service->waitQuiet();") == "waitQuiet");
	assert(waits("// waitQuiet\n/* waitQuiet */ int a;") == "");

	int files = 0, bad = 0;
	for (const auto &entry : std::filesystem::directory_iterator(RGFX_GATE_SRC)) {
		const std::string kind = entry.path().extension();
		if (kind != ".cpp" && kind != ".hpp" && kind != ".h")
			continue;
		std::ifstream in(entry.path());
		const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
		const std::string why = waits(text);
		if (!why.empty()) {
			printf("early_start_test: %s: %s\n", entry.path().filename().c_str(), why.c_str());
			bad++;
		}
		files++;
	}
	assert(files > 5);
	if (bad)
		return 1;
	printf("early_start_test: ok\n");
}
