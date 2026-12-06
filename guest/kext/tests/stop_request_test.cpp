// The native test of RgfxStopRequest.hpp: a STOP_REQUEST event publishes the service only where
// the kext took the bit, at the first request of a boot, and never at the kext's start, so no
// boot starts with one for launchd's job to match; the class the kext defines is the one the
// header names, which RgfxGate's job matches (its own test holds the job to the header); and no
// class of the kext is named as a type of the wire header.
#include "RgfxStopRequest.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

namespace {
void check(bool ok, const char *what)
{
	if (!ok) {
		std::fprintf(stderr, "stop_request_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

std::string source(const char *file)
{
	std::ifstream in(std::string(RGFX_KEXT_SRC) + "/" + file);
	std::stringstream text;
	text << in.rdbuf();
	return text.str();
}
} // namespace

int main()
{
	// Taken by the x86-64 kext alone.
	check(kRgfxStopRequestTaken == RGFX_FEATURE_EXT_STOP_REQUEST, "the x86-64 kext takes bit 5");
	// Published where taken, once a boot.
	check(rgfxStopRequestPublishes(RGFX_FEATURE_EXT_STOP_REQUEST, false), "the first request");
	check(!rgfxStopRequestPublishes(RGFX_FEATURE_EXT_STOP_REQUEST, true), "once a boot");
	check(!rgfxStopRequestPublishes(0, false), "not taken: nothing published");
	check(!rgfxStopRequestPublishes(RGFX_FEATURE_EXT_DISPLAY_RATE, false),
	      "another bit taken: nothing published");

	// The kext defines the class the header names, publishes it only from the event's handler,
	// and starts each boot with none published.
	const std::string cpp = source("ReimsGraphics.cpp");
	const std::string hpp = source("ReimsGraphics.hpp");
	check(cpp.find("OSDefineMetaClassAndStructors(" RGFX_STOP_REQUEST_CLASS ", IOService);") !=
	          std::string::npos,
	      "the kext defines the class the header names");
	check(hpp.find("class " RGFX_STOP_REQUEST_CLASS " : public IOService {") != std::string::npos,
	      "the kext declares the class the header names");
	size_t allocs = 0;
	for (size_t at = cpp.find("OSTypeAlloc(" RGFX_STOP_REQUEST_CLASS ")"); at != std::string::npos;
	     at = cpp.find("OSTypeAlloc(" RGFX_STOP_REQUEST_CLASS ")", at + 1))
		allocs++;
	const size_t handler = cpp.find("void ReimsGraphics::stopRequested()");
	const size_t alloc = cpp.find("OSTypeAlloc(" RGFX_STOP_REQUEST_CLASS ")");
	check(allocs == 1 && handler != std::string::npos && alloc > handler,
	      "the one make of the service is in the request's handler");
	check(cpp.find("stopRequestPublished = false;") != std::string::npos,
	      "each start begins with none published");
	check(cpp.find("case RGFX_EVT_STOP_REQUEST:") != std::string::npos,
	      "the event's handler is called for STOP_REQUEST");
	// No class the kext defines is named as a type of the wire header, which every kext source
	// includes and whose structs are named for their events and messages (RgfxStopRequest): the
	// kext's build refuses a class of a typedef's name, and no native test compiles the kext.
	const std::string wire =
	    source("../../../crates/reims-vgpu-graphics/include/reims_graphics_wire.h");
	check(wire.find("} RgfxStopRequest;") != std::string::npos, "the wire header reads");
	size_t classes = 0;
	for (const auto &entry : std::filesystem::directory_iterator(RGFX_KEXT_SRC)) {
		if (entry.path().extension() != ".cpp")
			continue;
		const std::string text = source(entry.path().filename().c_str());
		const std::string define = "OSDefineMetaClassAndStructors(";
		for (size_t at = text.find(define); at != std::string::npos;
		     at = text.find(define, at + 1)) {
			const size_t from = at + define.size();
			const std::string name = text.substr(from, text.find(',', from) - from);
			classes++;
			if (wire.find("} " + name + ";") != std::string::npos ||
			    wire.find("struct " + name + " ") != std::string::npos) {
				std::fprintf(stderr, "stop_request_test: the kext's class %s is a wire type\n",
				             name.c_str());
				check(false, "no class of the kext is named as a type of the wire header");
			}
		}
	}
	check(classes > 1, "the kext's classes read");
	std::puts("stop_request_test: OK");
	return 0;
}
