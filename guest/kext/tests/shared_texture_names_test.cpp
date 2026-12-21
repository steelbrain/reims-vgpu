// The native test of RgfxSharedTextureNames.hpp: a token names one texture, its name is taken by
// an import only once the device took it, the table refuses an export past its stated maximum and
// counts it, a token's name goes once nothing but the kext holds it and never while a client or a
// port does, a token whose client went before its export ended is looked at all the same, and the
// messages the kext builds are the wire's.
#include "RgfxSharedTextureNames.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "shared_texture_names_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

uint64_t obj(uint64_t context, uint64_t n)
{
	return context << RGFX_CONTEXT_OBJ_ID_SHIFT | n;
}

RgfxShtexEntry entries[kRgfxSharedTextureNamesMax + 1];
} // namespace

int main()
{
	// The rule: a token nothing but the kext holds (its entry's reference and its device cache's)
	// goes; a client, or one reference more (a mach port or an XPC object carrying it), keeps it.
	check(rgfxShtexUnheld(0, kRgfxShtexKextRefs), "a token only the kext holds goes");
	check(!rgfxShtexUnheld(0, kRgfxShtexKextRefs + 1), "a port carrying it keeps it");
	check(!rgfxShtexUnheld(1, kRgfxShtexKextRefs), "a client keeps it");
	check(kRgfxShtexKextRefs == 2, "the entry's reference and the device cache's");

	// The kext's word: the export and import only where the device offers the names. A host
	// that reads 0 at FEATURES_EXT, one built before it among them, gives the bundle neither.
	check(rgfxShtexKextWord(kRgfxKextFeaturePagesBlock, RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES) ==
	          (kRgfxKextFeaturePagesBlock | kRgfxKextFeatureSharedTextures),
	      "offered: the bit");
	check(rgfxShtexKextWord(kRgfxKextFeaturePagesBlock, 0) == kRgfxKextFeaturePagesBlock,
	      "FEATURES_EXT reads 0: no bit");
	check(rgfxShtexKextWord(kRgfxKextFeatureSharedTextures, ~RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES) ==
	          0,
	      "other offers: no bit");

	check(rgfxShtexIdInContext(3, obj(3, 20)), "an id of the context");
	check(!rgfxShtexIdInContext(3, obj(4, 20)), "an id of another context");
	check(!rgfxShtexIdInContext(3, obj(3, 0)), "the context's base");
	check(!rgfxShtexIdInContext(0, obj(0, 20)), "context 0 is no process's");

	RgfxShtexTable t = {entries, 0, kRgfxSharedTextureNamesMax + 1, 0};
	int surfaceA = 0, surfaceB = 0, cacheA = 0;
	// An export begins once per token: a second, under way or named, is refused.
	check(rgfxShtexBegin(t, 7, &surfaceA) == kRgfxShtexBegun, "the first export begins");
	check(rgfxShtexBegin(t, 7, &surfaceA) == kRgfxShtexTaken, "a second while one is under way");
	check(rgfxShtexNameOf(t, 7) == 0, "no name while the device has not taken it");
	RgfxShtexEntry gone;
	check(rgfxShtexEnd(t, 7, 41, &cacheA, &gone) && gone.surface == nullptr, "the export ends");
	check(rgfxShtexNameOf(t, 7) == 41, "an import opens the name the device took");
	check(rgfxShtexBegin(t, 7, &surfaceA) == kRgfxShtexTaken, "a named token names no other");
	check(rgfxShtexNameOf(t, 8) == 0, "a token never exported names nothing");
	// An export the device refused, or whose cache was not made, leaves nothing named.
	check(rgfxShtexBegin(t, 8, &surfaceB) == kRgfxShtexBegun, "another token's export begins");
	check(rgfxShtexEnd(t, 8, 0, nullptr, &gone) && gone.surface == &surfaceB,
	      "a refused export's entry goes, its reference handed back");
	check(rgfxShtexNameOf(t, 8) == 0 && t.count == 1, "nothing named of it");
	check(rgfxShtexBegin(t, 8, &surfaceB) == kRgfxShtexBegun, "and it may be exported again");
	check(rgfxShtexEnd(t, 8, 42, nullptr, &gone) && gone.surface == &surfaceB,
	      "a name with no cache to watch the token by is not kept");

	// A client's going: the token is looked at only once no client is left.
	check(!rgfxShtexClientGone(t, &cacheA, 1), "a client left: no look");
	check(!rgfxShtexClientGone(t, &surfaceB, 0), "a cache of no entry");
	check(rgfxShtexClientGone(t, &cacheA, 0), "the last client gone: a look");
	// A port still carrying it: kept, and looked at again.
	check(!rgfxShtexLook(t, 0, 0, kRgfxShtexKextRefs + 1, &gone), "a port keeps it");
	check(t.entries[0].look, "and the next look looks again");
	// A process looked it up from the port: a client again, so no more looks until it goes.
	check(!rgfxShtexLook(t, 0, 1, kRgfxShtexKextRefs + 1, &gone) && !t.entries[0].look,
	      "a client again");
	check(!rgfxShtexLook(t, 0, 0, kRgfxShtexKextRefs, &gone),
	      "an entry not marked is not taken, whatever its counts");
	check(rgfxShtexClientGone(t, &cacheA, 0), "that client gone");
	check(rgfxShtexLook(t, 0, 0, kRgfxShtexKextRefs, &gone) && gone.name == 41 &&
	          gone.surface == &surfaceA && gone.cache == &cacheA,
	      "nothing but the kext holds it: its name goes with its references");
	check(t.count == 0 && rgfxShtexNameOf(t, 7) == 0, "an import finds no name of it");

	// An export whose task's client went before its device cache was there to hear of it: the
	// export's end, reading no client once the entry is in the table, marks it as op 5 would
	// (RgfxSharedTextures.cpp, endExport), and the sweep lets it go once nothing but the kext holds
	// it; a client still there leaves it unmarked, for its own going's op 5.
	check(rgfxShtexBegin(t, 9, &surfaceB) == kRgfxShtexBegun, "an export begins");
	check(rgfxShtexEnd(t, 9, 43, &cacheA, &gone) && gone.surface == nullptr, "and is named");
	check(!rgfxShtexClientGone(t, &cacheA, 1) && !t.entries[0].look,
	      "the end reads a client: not marked");
	check(rgfxShtexClientGone(t, &cacheA, 0) && t.entries[0].look,
	      "the end reads no client: marked");
	check(rgfxShtexLook(t, 0, 0, kRgfxShtexKextRefs, &gone) && gone.name == 43 &&
	          gone.surface == &surfaceB && gone.cache == &cacheA,
	      "the sweep lets its name go");
	check(t.count == 0, "nothing left of it");

	// The stated maximum: the next export past it is refused and counted.
	for (uint32_t i = 0; i < kRgfxSharedTextureNamesMax; i++)
		check(rgfxShtexBegin(t, 100 + i, &surfaceA) == kRgfxShtexBegun, "room for each");
	check(rgfxShtexBegin(t, 99, &surfaceA) == kRgfxShtexFull, "one past the maximum is refused");
	check(t.refusedFull == 1, "and counted");
	check(rgfxShtexBegin(t, 99, &surfaceA) == kRgfxShtexFull && t.refusedFull == 2,
	      "each refusal counted");
	check(rgfxShtexEnd(t, 100, 0, nullptr, &gone), "one export refused by the device");
	check(rgfxShtexBegin(t, 99, &surfaceA) == kRgfxShtexBegun, "its room is free again");
	RgfxShtexTable small = {entries, 0, 1, 0};
	check(rgfxShtexBegin(small, 1, &surfaceA) == kRgfxShtexBegun &&
	          rgfxShtexBegin(small, 2, &surfaceA) == kRgfxShtexFull && small.refusedFull == 1,
	      "a table of less room than the maximum refuses at its room");

	const RgfxSharedTextureName name = rgfxSharedTextureNameMessage(obj(3, 20), 41);
	check(name.header.type == RGFX_CMD_SHARED_TEXTURE_NAME && name.obj_id == obj(3, 20) &&
	          name.name == 41,
	      "the name message");
	const RgfxSharedTextureImport import = rgfxSharedTextureImportMessage(obj(4, 21), 41, 70);
	check(import.header.type == RGFX_CMD_SHARED_TEXTURE_IMPORT && import.obj_id == obj(4, 21) &&
	          import.name == 41 && import.resource_id == 70,
	      "the import message");
	const RgfxSharedTextureUnname unname = rgfxSharedTextureUnnameMessage(41);
	check(unname.header.type == RGFX_CMD_SHARED_TEXTURE_UNNAME && unname.name == 41 &&
	          unname.reserved_10 == 0,
	      "the unname message, of context 0");

	std::printf("shared_texture_names_test: OK (%d checks)\n", checks);
	return 0;
}
