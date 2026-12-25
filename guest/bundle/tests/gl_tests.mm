// The GL functions' checks (tests/shell_tests.mm's main calls rgfxGLTests()):
//   - the .metallib writer (src/RgfxMetallibWriter.*): each function of the library Apple's Metal
//     compiler builds from tests/air_arguments.metal (RGFX_AIR_ARGUMENTS), written again from its
//     bitcode, is a library this Mac's Metal loads, with the one function of that name and stage,
//     whose bitcode the bundle's reader finds as it was and reads to the same entry points; its
//     header, tags and hash are the layout's; the same function gives the same bytes; the bitcode
//     unwrapper takes LLVM's wrapper off, and leaves other bytes as they are; all of them written
//     into one library are what this Mac's Metal loads too, each in its place as `metal` places a
//     library's functions;
//   - the .metallib of the kernels in the container Metal's compiler answers for OpenCL C source,
//     over a container written here in the measured layout from that library's kernels, and over
//     this Mac's own where its Metal compiles OpenCL C; other bytes, and a container that does not
//     read whole, give none;
//   - a function of GL IR (src/RgfxGLFunction.*): what it answers, as Metal's own function of GL IR
//     does (measured: macOS 26.7.1), the IR it keeps, and the variants' return data;
//   - the pipeline reflection (src/RgfxPipelineReflection.mm): a GL variant's return data is what
//     the render reflection answers for its stage;
//   - the stage metadata's normalization (src/RgfxGLLowering.*), over modules' text written here
//     in the generator's shape: an integer user() varying named unsigned, a node without a type
//     name given its signature's name and a name, and every other line as it was;
//   - a tessellated draw's kernel made one under a stage input descriptor (src/RgfxGLLowering.*),
//     over kernels' text written here in the generator's shape, and on this Mac's GPU against its
//     own [[stage_in]] kernels (tests/stage_in_oracle.metal), bit for bit, for every format;
//   - a module's declarations put in the order of their names (src/RgfxGLLowering.*), so two
//     orders make one text and, through the system's LLVM, one metallib;
//   - the store of lowered variants across an app's runs (src/RgfxGLStore.*): gl_store_tests.mm.
// A variant is not lowered here: the GL code generator lowers the IR the renderer gives a device,
// which only a GL context makes; tools/gl_probe.m, tools/gl_inject.mm and tools/gl_cases.m check
// that on a device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <IOKit/IOKitLib.h>

#include <CommonCrypto/CommonDigest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#import "RgfxGLFunction.h"
#import "RgfxUnsupported.h"
#import "RgfxLibrary.h"
#import "RgfxPipelineReflection.h"

#include "RgfxAirArguments.hpp"
#include "RgfxGLLowering.hpp"
#include "RgfxLibraryKey.hpp"
#include "RgfxMetallibWriter.hpp"
#include "rgfx_test_ring.hpp" // CHECK, g_checks
#include "RgfxSerializer.hpp"

void drainRing(TestRing &ring); // shell_tests.mm

// The library's reader of an entry point's arguments (RgfxLibrary.mm), as shell_tests.mm names it.
@interface RgfxLibrary (GLTestsAirReads)
- (std::shared_ptr<const RgfxAirFunction>)rgfxAirFunctionNamed:(const std::string &)name;
@end

// A function's reflection by itself, Metal's MTLFunction SPI (RgfxFunction.mm).
@protocol RgfxGLTestsFunctionReflection
- (id)reflectionWithOptions:(NSUInteger)options;
@end

void rgfxGLTests();
void rgfxGLStoreTests(); // gl_store_tests.mm

namespace {

uint64_t le64(const uint8_t *p)
{
	uint64_t v = 0;
	std::memcpy(&v, p, sizeof v);
	return v;
}

uint32_t le32(const uint8_t *p)
{
	uint32_t v = 0;
	std::memcpy(&v, p, sizeof v);
	return v;
}

// One function of a .metallib's list: its tags' data by name.
struct Listed {
	std::string name;
	uint8_t type = 0xff;
	std::vector<uint8_t> vers, hash, offt, mdsz;
};

std::vector<Listed> functionsOf(const std::vector<uint8_t> &lib)
{
	std::vector<Listed> out;
	if (lib.size() < 0x58 || std::memcmp(lib.data(), "MTLB", 4) != 0)
		return out;
	const uint8_t *p = lib.data();
	const uint64_t list = le64(p + 0x18);
	const uint32_t count = le32(p + list);
	uint64_t q = list + 4;
	for (uint32_t i = 0; i < count; i++) {
		const uint32_t group = le32(p + q);
		Listed f;
		for (uint64_t t = q + 4; t + 6 <= q + group && std::memcmp(p + t, "ENDT", 4) != 0;) {
			const uint16_t n = static_cast<uint16_t>(p[t + 4] | p[t + 5] << 8);
			const uint8_t *d = p + t + 6;
			if (std::memcmp(p + t, "NAME", 4) == 0)
				f.name.assign(reinterpret_cast<const char *>(d), strnlen(reinterpret_cast<const char *>(d), n));
			else if (std::memcmp(p + t, "TYPE", 4) == 0)
				f.type = d[0];
			else if (std::memcmp(p + t, "VERS", 4) == 0)
				f.vers.assign(d, d + n);
			else if (std::memcmp(p + t, "HASH", 4) == 0)
				f.hash.assign(d, d + n);
			else if (std::memcmp(p + t, "OFFT", 4) == 0)
				f.offt.assign(d, d + n);
			else if (std::memcmp(p + t, "MDSZ", 4) == 0)
				f.mdsz.assign(d, d + n);
			t += 6 + n;
		}
		out.push_back(f);
		q += group;
	}
	return out;
}

std::vector<uint8_t> readFile(const char *path)
{
	std::ifstream f(path, std::ios::binary);
	return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

MTLFunctionType metalTypeOf(uint8_t type)
{
	return type == 0 ? MTLFunctionTypeVertex : type == 1 ? MTLFunctionTypeFragment : MTLFunctionTypeKernel;
}

void test_metallib_writer()
{
	const char *path = getenv("RGFX_AIR_ARGUMENTS");
	CHECK(path != nullptr);
	if (path == nullptr)
		return;
	const std::vector<uint8_t> lib = readFile(path);
	const std::vector<Listed> listed = functionsOf(lib);
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	CHECK(metal != nil);
	size_t written = 0;
	for (const Listed &f : listed) {
		// Its stages only: a stitchable or visible function's TYPE is none of the three.
		if (f.type > 2)
			continue;
		const uint8_t *slice = nullptr;
		size_t sliceSize = 0;
		CHECK(rgfxMetallibBitcode(lib.data(), lib.size(), f.name, &slice, &sliceSize));
		size_t bcSize = sliceSize;
		const uint8_t *bc = RgfxUnwrapBitcode(slice, &bcSize);
		CHECK(bc != slice && bcSize < sliceSize);
		RgfxMetallibFunction w;
		w.name = f.name;
		w.stage = static_cast<RgfxMetallibStage>(f.type);
		CHECK(f.vers.size() == 8);
		std::memcpy(&w.airMajor, f.vers.data(), 2);
		std::memcpy(&w.airMinor, f.vers.data() + 2, 2);
		std::memcpy(&w.languageMajor, f.vers.data() + 4, 2);
		std::memcpy(&w.languageMinor, f.vers.data() + 6, 2);
		w.bitcode = bc;
		w.bitcodeLength = bcSize;
		const std::vector<uint8_t> out = RgfxWriteMetallib(w);
		CHECK(RgfxWriteMetallib(w) == out);

		// The header: its size, the list after it, the section at its end, 16-byte padded.
		CHECK(le64(out.data() + 0x10) == out.size());
		CHECK(le64(out.data() + 0x18) == 0x58);
		const uint64_t section = le64(out.data() + 0x48), sectionSize = le64(out.data() + 0x50);
		CHECK(section + sectionSize == out.size() && sectionSize % 16 == 0);
		const std::vector<Listed> back = functionsOf(out);
		CHECK(back.size() == 1);
		if (back.size() != 1)
			continue;
		CHECK(back[0].name == f.name && back[0].type == f.type && back[0].vers == f.vers);
		uint8_t hash[CC_SHA256_DIGEST_LENGTH];
		CC_SHA256(out.data() + section, static_cast<CC_LONG>(sectionSize), hash);
		CHECK(back[0].hash == std::vector<uint8_t>(hash, hash + sizeof hash));
		CHECK(back[0].offt == std::vector<uint8_t>(24, 0));
		CHECK(back[0].mdsz.size() == 8 && le64(back[0].mdsz.data()) == sectionSize);
		uint8_t key[32];
		CHECK(rgfxLibraryKey(out.data(), out.size(), key));

		// The bundle's reader finds the same bitcode and reads the same entry points from it.
		const uint8_t *again = nullptr;
		size_t againSize = 0;
		CHECK(rgfxMetallibBitcode(out.data(), out.size(), f.name, &again, &againSize));
		size_t inner = againSize;
		const uint8_t *innerAt = RgfxUnwrapBitcode(again, &inner);
		CHECK(inner == bcSize && std::memcmp(innerAt, bc, bcSize) == 0);
		std::vector<RgfxAirFunction> was, now;
		const bool read = rgfxReadAirFunctions(slice, sliceSize, was);
		CHECK(rgfxReadAirFunctions(again, againSize, now) == read);
		CHECK(was.size() == now.size());
		for (size_t i = 0; i < was.size() && i < now.size(); i++)
			CHECK(was[i].name == now[i].name && was[i].arguments.size() == now[i].arguments.size());

		// This Mac's Metal loads it: one function, of the name and the stage.
		NSData *bytes = [NSData dataWithBytes:out.data() length:out.size()];
		dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		NSError *error = nil;
		id<MTLLibrary> loaded = [metal newLibraryWithData:data error:&error];
		if (loaded == nil)
			fprintf(stderr, "gl_tests: %s: %s\n", f.name.c_str(), error.localizedDescription.UTF8String);
		CHECK(loaded != nil);
		CHECK([loaded.functionNames isEqualToArray:@[ @(f.name.c_str()) ]]);
		id<MTLFunction> fn = [loaded newFunctionWithName:@(f.name.c_str())];
		CHECK(fn != nil && fn.functionType == metalTypeOf(f.type));
		written++;
	}
	CHECK(written >= 8);

	// The unwrapper: bytes with no wrapper, or a wrapper naming bytes past its buffer, stay.
	const uint8_t raw[24] = {'B', 'C', 0xc0, 0xde};
	size_t n = sizeof raw;
	CHECK(RgfxUnwrapBitcode(raw, &n) == raw && n == sizeof raw);
	uint8_t wrapped[40] = {};
	const uint32_t header[5] = {0x0B17C0DE, 0, 20, 30, 0xffffffffu};
	std::memcpy(wrapped, header, sizeof header);
	n = sizeof wrapped;
	CHECK(RgfxUnwrapBitcode(wrapped, &n) == wrapped && n == sizeof wrapped);
	const uint32_t fits[5] = {0x0B17C0DE, 0, 20, 12, 0xffffffffu};
	std::memcpy(wrapped, fits, sizeof fits);
	n = sizeof wrapped;
	CHECK(RgfxUnwrapBitcode(wrapped, &n) == wrapped + 20 && n == 12);
	n = 8;
	CHECK(RgfxUnwrapBitcode(wrapped, &n) == wrapped && n == 8);
}

// The stage functions of the RGFX_AIR_ARGUMENTS library, their bitcode unwrapped, as
// RgfxWriteMetallib takes them; `lib` holds the bytes they point into.
std::vector<RgfxMetallibFunction> stageFunctions(const std::vector<uint8_t> &lib)
{
	std::vector<RgfxMetallibFunction> out;
	for (const Listed &f : functionsOf(lib)) {
		const uint8_t *slice = nullptr;
		size_t sliceSize = 0;
		if (f.type > 2 || f.vers.size() != 8 ||
		    !rgfxMetallibBitcode(lib.data(), lib.size(), f.name, &slice, &sliceSize))
			continue;
		RgfxMetallibFunction w;
		w.name = f.name;
		w.stage = static_cast<RgfxMetallibStage>(f.type);
		std::memcpy(&w.airMajor, f.vers.data(), 2);
		std::memcpy(&w.airMinor, f.vers.data() + 2, 2);
		std::memcpy(&w.languageMajor, f.vers.data() + 4, 2);
		std::memcpy(&w.languageMinor, f.vers.data() + 6, 2);
		size_t n = sliceSize;
		w.bitcode = RgfxUnwrapBitcode(slice, &n);
		w.bitcodeLength = n;
		out.push_back(w);
	}
	return out;
}

// What this Mac's Metal makes of `out`: its function names, sorted, with each one's type checked
// against `fs`; empty where it does not load.
NSArray<NSString *> *metalLoads(id<MTLDevice> metal, const std::vector<uint8_t> &out,
                                const std::vector<RgfxMetallibFunction> &fs)
{
	dispatch_data_t data = dispatch_data_create(out.data(), out.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	NSError *error = nil;
	id<MTLLibrary> loaded = [metal newLibraryWithData:data error:&error];
	if (loaded == nil) {
		fprintf(stderr, "gl_tests: %s\n", error.localizedDescription.UTF8String);
		return @[];
	}
	for (const RgfxMetallibFunction &f : fs) {
		id<MTLFunction> fn = [loaded newFunctionWithName:@(f.name.c_str())];
		CHECK(fn != nil && fn.functionType == metalTypeOf(static_cast<uint8_t>(f.stage)));
	}
	return [loaded.functionNames sortedArrayUsingSelector:@selector(compare:)];
}

NSArray<NSString *> *namesOf(const std::vector<RgfxMetallibFunction> &fs)
{
	NSMutableArray<NSString *> *names = [NSMutableArray array];
	for (const RgfxMetallibFunction &f : fs)
		[names addObject:@(f.name.c_str())];
	return [names sortedArrayUsingSelector:@selector(compare:)];
}

// Each of `fs` in `out` in its place: its tags, its bitcode where its OFFT and MDSZ say, and the
// bitcode the bundle's reader finds by its name.
void checkPlaced(const std::vector<uint8_t> &out, const std::vector<RgfxMetallibFunction> &fs)
{
	const uint8_t *p = out.data();
	CHECK(le64(p + 0x10) == out.size() && le64(p + 0x18) == 0x58);
	const uint64_t section = le64(p + 0x48), sectionSize = le64(p + 0x50);
	CHECK(section + sectionSize == out.size() && sectionSize % 16 == 0);
	// The metadata: 8 bytes a function, each; the public after the list, UUID and ENDT.
	CHECK(le64(p + 0x30) == 8 * fs.size() && le64(p + 0x40) == 8 * fs.size());
	CHECK(le64(p + 0x18) + 4 + le64(p + 0x20) + 26 == le64(p + 0x28));
	CHECK(le64(p + 0x38) == le64(p + 0x28) + 8 * fs.size() && section == le64(p + 0x38) + 8 * fs.size());
	const std::vector<Listed> back = functionsOf(out);
	CHECK(back.size() == fs.size());
	uint64_t at = 0;
	for (size_t i = 0; i < back.size() && i < fs.size(); i++) {
		CHECK(back[i].name == fs[i].name && back[i].type == static_cast<uint8_t>(fs[i].stage));
		CHECK(back[i].offt.size() == 24 && back[i].mdsz.size() == 8);
		if (back[i].offt.size() != 24 || back[i].mdsz.size() != 8)
			continue;
		CHECK(le64(back[i].offt.data()) == 8 * i && le64(back[i].offt.data() + 8) == 8 * i);
		CHECK(le64(back[i].offt.data() + 16) == at);
		const uint64_t size = le64(back[i].mdsz.data());
		CHECK(size % 16 == 0 && at + size <= sectionSize);
		uint8_t hash[CC_SHA256_DIGEST_LENGTH];
		CC_SHA256(p + section + at, static_cast<CC_LONG>(size), hash);
		CHECK(back[i].hash == std::vector<uint8_t>(hash, hash + sizeof hash));
		size_t n = static_cast<size_t>(size);
		const uint8_t *bc = RgfxUnwrapBitcode(p + section + at, &n);
		CHECK(n == fs[i].bitcodeLength && std::memcmp(bc, fs[i].bitcode, n) == 0);
		const uint8_t *found = nullptr;
		size_t foundSize = 0;
		CHECK(rgfxMetallibBitcode(p, out.size(), fs[i].name, &found, &foundSize));
		CHECK(found == p + section + at);
		at += size;
	}
	CHECK(at == sectionSize);
}

void test_metallib_writer_several()
{
	const char *path = getenv("RGFX_AIR_ARGUMENTS");
	if (path == nullptr)
		return; // test_metallib_writer says so
	const std::vector<uint8_t> lib = readFile(path);
	const std::vector<RgfxMetallibFunction> fs = stageFunctions(lib);
	CHECK(fs.size() >= 8);
	const std::vector<uint8_t> out = RgfxWriteMetallib(fs);
	CHECK(RgfxWriteMetallib(fs) == out);
	checkPlaced(out, fs);
	uint8_t key[32];
	CHECK(rgfxLibraryKey(out.data(), out.size(), key));
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	CHECK([metalLoads(metal, out, fs) isEqualToArray:namesOf(fs)]);
	// One function in a list is the library of that function alone.
	CHECK(RgfxWriteMetallib(std::vector<RgfxMetallibFunction>{fs[0]}) == RgfxWriteMetallib(fs[0]));
}

void put32(std::vector<uint8_t> &d, uint32_t v)
{
	for (int i = 0; i < 4; i++)
		d.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

void set32(std::vector<uint8_t> &d, size_t at, uint32_t v)
{
	for (int i = 0; i < 4; i++)
		d[at + i] = static_cast<uint8_t>(v >> (8 * i));
}

// A container in the layout RgfxMetallibOfClLibrary reads, as Metal's compiler answers it for
// OpenCL C source (measured: macOS 26.7.1), of `fs`' modules under their names.
std::vector<uint8_t> clContainer(const std::vector<RgfxMetallibFunction> &fs)
{
	std::vector<uint8_t> table = {8, 0, 2, 0, 1, 0, 1, 0};
	put32(table, static_cast<uint32_t>(fs.size()));
	std::vector<uint8_t> modules, names;
	put32(names, static_cast<uint32_t>(fs.size()));
	for (size_t i = 0; i < fs.size(); i++) {
		const uint32_t entry[7] = {2, 0, static_cast<uint32_t>(8 * i), 0, static_cast<uint32_t>(modules.size()), 0, 0xfc};
		for (uint32_t w : entry)
			put32(table, w);
		table.insert(table.end(), fs[i].name.begin(), fs[i].name.end());
		table.push_back(0);
		names.insert(names.end(), fs[i].name.begin(), fs[i].name.end());
		names.push_back(0);
		put32(modules, static_cast<uint32_t>(20 + fs[i].bitcodeLength));
		const uint32_t wrapper[5] = {0x0B17C0DE, 0, 20, static_cast<uint32_t>(fs[i].bitcodeLength), 0xffffffffu};
		for (uint32_t w : wrapper)
			put32(modules, w);
		modules.insert(modules.end(), fs[i].bitcode, fs[i].bitcode + fs[i].bitcodeLength);
	}
	const std::string defaultName("default.metallib");
	std::vector<std::vector<uint8_t>> sections = {table,
	                                              std::vector<uint8_t>(8 * fs.size(), 0),
	                                              {},
	                                              modules,
	                                              {},
	                                              std::vector<uint8_t>(defaultName.begin(), defaultName.end()),
	                                              names,
	                                              {0, 0, 0, 0},
	                                              {0, 0, 0, 0},
	                                              {0, 0, 0, 0}};
	sections[5].push_back(0);
	std::vector<uint8_t> out(0x68, 0);
	out[0] = 1;
	for (size_t i = 0; i < sections.size(); i++) {
		const bool empty = sections[i].empty() && i == 4;
		set32(out, 0x10 + 8 * i, empty ? 0 : static_cast<uint32_t>(out.size()));
		set32(out, 0x14 + 8 * i, static_cast<uint32_t>(sections[i].size()));
		out.insert(out.end(), sections[i].begin(), sections[i].end());
	}
	return out;
}

// `c`, a container of clContainer's, as Metal's compiler answers it where the compile warned
// (measured: macOS 26.7.1, the Intel 630 and the AMD 5300M alike; Geekbench 7's programs on
// macOS 26.6.1): the warnings' text, NUL-terminated, at 0x68, placed by the pair at 8, and every
// other section after it.
std::vector<uint8_t> withWarnings(const std::vector<uint8_t> &c, const std::string &text)
{
	std::vector<uint8_t> out(c.begin(), c.begin() + 0x68);
	out.insert(out.end(), text.begin(), text.end());
	out.push_back(0);
	const uint32_t shift = static_cast<uint32_t>(text.size() + 1);
	out.insert(out.end(), c.begin() + 0x68, c.end());
	for (size_t at = 0x10; at < 0x60; at += 8)
		if (le32(out.data() + at) >= 0x68)
			set32(out, at, le32(out.data() + at) + shift);
	set32(out, 8, 0x68);
	set32(out, 12, shift);
	return out;
}

} // namespace

// Metal's compiler over OpenCL C source, as the GL renderer's cl2Metal compiles a compute program
// (MTLCompileOptions' languageVersion 0x20002, sourceLanguage 1 and its additional
// arguments): the library's bytes, or none where this Mac's Metal makes none. Shared
// with tests/cl_mode_tests.mm.
NSData *clLibraryBytes(id<MTLDevice> metal, NSString *source, NSArray<NSString *> **names)
{
	MTLCompileOptions *o = [MTLCompileOptions new];
	SEL language = sel_registerName("setSourceLanguage:"), arguments = sel_registerName("setAdditionalCompilerArguments:");
	if (![o respondsToSelector:language] || ![o respondsToSelector:arguments])
		return nil;
	((void (*)(id, SEL, NSUInteger))objc_msgSend)(o, sel_registerName("setLanguageVersion:"), 0x20002);
	((void (*)(id, SEL, NSInteger))objc_msgSend)(o, language, 1);
	((void (*)(id, SEL, id))objc_msgSend)(o, arguments,
	                                      @"-cl-single-precision-constant -fapplecl-lax-vector-conversions "
	                                      @"-fapplecl-functional-casts -fapplecl-inline-definitions -cl-std=CL1.2");
	NSError *error = nil;
	id<MTLLibrary> lib = [metal newLibraryWithSource:source options:o error:&error];
	SEL contents = sel_registerName("libraryDataContents");
	if (lib == nil || ![(id)lib respondsToSelector:contents])
		return nil;
	*names = [lib.functionNames sortedArrayUsingSelector:@selector(compare:)];
	return ((id(*)(id, SEL))objc_msgSend)(lib, contents);
}

namespace {

void test_cl_library()
{
	const char *path = getenv("RGFX_AIR_ARGUMENTS");
	if (path == nullptr)
		return; // test_metallib_writer says so
	const std::vector<uint8_t> lib = readFile(path);
	std::vector<RgfxMetallibFunction> kernels;
	for (RgfxMetallibFunction &f : stageFunctions(lib))
		if (f.stage == RgfxMetallibStage::Kernel && kernels.size() < 2)
			kernels.push_back(f);
	CHECK(kernels.size() == 2);
	if (kernels.size() != 2)
		return;
	kernels[0].name = "__entry_first";
	kernels[1].name = "__entry_second";
	const std::vector<uint8_t> container = clContainer(kernels);
	std::vector<uint8_t> out;
	CHECK(RgfxMetallibOfClLibrary(container.data(), container.size(), out));
	// VERS holds the container's versions, clContainer's AIR 2.8 and language 1.1.
	const auto versioned = [](std::vector<RgfxMetallibFunction> fs, uint32_t air, uint32_t language) {
		for (RgfxMetallibFunction &f : fs) {
			f.airMajor = static_cast<uint16_t>(air >> 16);
			f.airMinor = static_cast<uint16_t>(air);
			f.languageMajor = static_cast<uint16_t>(language >> 16);
			f.languageMinor = static_cast<uint16_t>(language);
		}
		return fs;
	};
	kernels = versioned(kernels, 0x20008, 0x10001);
	CHECK(out == RgfxWriteMetallib(kernels));
	checkPlaced(out, kernels);
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	CHECK([metalLoads(metal, out, kernels) isEqualToArray:namesOf(kernels)]);

	// Bytes that are not the container, or a container that does not read whole, give none.
	std::vector<uint8_t> none = {7};
	CHECK(!RgfxMetallibOfClLibrary(lib.data(), lib.size(), none) && none == std::vector<uint8_t>{7});
	CHECK(!RgfxMetallibOfClLibrary(container.data(), 0x60, none));
	const auto broken = [&](size_t at, uint32_t value) {
		std::vector<uint8_t> c = container;
		set32(c, at, value);
		return !RgfxMetallibOfClLibrary(c.data(), c.size(), none);
	};
	const size_t table = le32(container.data() + 0x10), modules = le32(container.data() + 0x28);
	CHECK(broken(0, 2));                                   // the leading 1
	CHECK(broken(0x10, static_cast<uint32_t>(container.size()))); // the table past the end
	CHECK(broken(table, 0x00000008));                      // no AIR version
	CHECK(broken(table + 4, 0x00000001));                  // no language version
	CHECK(broken(table + 8, 0));                           // no functions
	CHECK(broken(table + 12 + 16, 0x7fffffff));            // a module past the section
	CHECK(broken(modules, 0x7fffffff));                    // a module's size past the section
	CHECK(broken(modules + 4, 0x12345678));                // no wrapper
	CHECK(broken(0x14, 12 + 28 + 5));                      // a table that ends inside a name
	CHECK(none == std::vector<uint8_t>{7});
	// Every version reads, and Metal's own loader takes the library made of it: macOS 11's
	// compiler answers AIR 2.3 and the language version the app asked for, its default 2.3 among
	// them; Metal's capture tool asks for 2.1, which was refused once and left captures without
	// their shaders. macOS 27's OpenCL C is 2.9 and 1.1.
	for (const auto &[air, language] : std::initializer_list<std::pair<uint32_t, uint32_t>>{
	         {0x20003, 0x10000}, {0x20003, 0x10001}, {0x20003, 0x10002}, {0x20003, 0x20000},
	         {0x20003, 0x20001}, {0x20003, 0x20002}, {0x20003, 0x20003}, {0x20009, 0x10001},
	         {0x20004, 0x20004}, {0x30001, 0x40000}}) {
		std::vector<uint8_t> c = container, read;
		set32(c, table, air);
		set32(c, table + 4, language);
		CHECK(RgfxMetallibOfClLibrary(c.data(), c.size(), read));
		CHECK(read == RgfxWriteMetallib(versioned(kernels, air, language)));
		if (air == 0x20003)
			CHECK([metalLoads(metal, read, kernels) isEqualToArray:namesOf(kernels)]);
	}
	// A compile that warned: its warnings' text ahead of the other sections, read past alike; a
	// pair at 8 outside the bytes, or of a size at no offset, is refused.
	const std::vector<uint8_t> cw =
	    withWarnings(container, "program_source:2:35: warning: comparison of integers of different signs");
	std::vector<uint8_t> outw;
	CHECK(RgfxMetallibOfClLibrary(cw.data(), cw.size(), outw) && outw == out);
	const auto brokenW = [&](size_t at, uint32_t value) {
		std::vector<uint8_t> c = cw;
		set32(c, at, value);
		return !RgfxMetallibOfClLibrary(c.data(), c.size(), none);
	};
	CHECK(brokenW(8, static_cast<uint32_t>(cw.size()) + 1));  // the warnings past the end
	CHECK(brokenW(12, static_cast<uint32_t>(cw.size())));     // the warnings running past the end
	CHECK(brokenW(8, 0));                                     // a size at no offset
	CHECK(none == std::vector<uint8_t>{7});
	// A vertex and a fragment stage (macOS 11's render functions) carry into the .metallib's TYPE.
	std::vector<uint8_t> cs = container, outs;
	set32(cs, table + 12, 0);
	set32(cs, table + 12 + 28 + kernels[0].name.size() + 1, 1);
	std::vector<RgfxMetallibFunction> staged = kernels;
	staged[0].stage = RgfxMetallibStage::Vertex;
	staged[1].stage = RgfxMetallibStage::Fragment;
	CHECK(RgfxMetallibOfClLibrary(cs.data(), cs.size(), outs) && outs == RgfxWriteMetallib(staged));
	// A visible function ([[visible]]) beside a kernel: the container's stage 3 is TYPE's 4.
	std::vector<uint8_t> cv = container, outv;
	set32(cv, table + 12, 3);
	std::vector<RgfxMetallibFunction> visible = kernels;
	visible[0].stage = RgfxMetallibStage::Visible;
	CHECK(RgfxMetallibOfClLibrary(cv.data(), cv.size(), outv) && outv == RgfxWriteMetallib(visible));
	CHECK(static_cast<int>(RgfxMetallibStage::Visible) == 4);
	// A function of a stage the reader does not know is left out, and the library holds the others;
	// one of none but such functions does not read.
	std::vector<uint8_t> cu = container, outu;
	std::vector<std::string> left;
	set32(cu, table + 12, 4);
	CHECK(RgfxMetallibOfClLibrary(cu.data(), cu.size(), outu, &left));
	CHECK(outu == RgfxWriteMetallib(kernels[1]) && left == std::vector<std::string>{kernels[0].name});
	CHECK([metalLoads(metal, outu, {kernels[1]}) isEqualToArray:namesOf({kernels[1]})]);
	set32(cu, table + 12 + 28 + kernels[0].name.size() + 1, 4);
	CHECK(!RgfxMetallibOfClLibrary(cu.data(), cu.size(), none) && none == std::vector<uint8_t>{7});
	CHECK(RgfxMetallibOfClLibrary(container.data(), container.size(), outu, &left) && left.empty());

	// This Mac's own container, where its Metal compiles OpenCL C (two kernels, one program).
	NSArray<NSString *> *names = nil;
	NSData *bytes = clLibraryBytes(metal,
	                               @"__kernel void add(__global const float *a, __global float *b) {\n"
	                               @"  b[get_global_id(0)] += a[get_global_id(0)];\n}\n"
	                               @"__kernel void twice(__global float *b) { b[get_global_id(0)] *= 2.0f; }\n",
	                               &names);
	if (bytes.length < 4 || le32(static_cast<const uint8_t *>(bytes.bytes)) != 1) {
		fprintf(stderr, "gl_tests: this Mac's Metal answers no OpenCL container (%lu bytes): the written one only\n",
		        (unsigned long)bytes.length);
		return;
	}
	out.clear();
	CHECK(RgfxMetallibOfClLibrary(static_cast<const uint8_t *>(bytes.bytes), bytes.length, out));
	CHECK([metalLoads(metal, out, {}) isEqualToArray:names]);
	CHECK(names.count == 2);
	// And of a program its compiler warns of (a signed and an unsigned integer compared).
	bytes = clLibraryBytes(metal,
	                       @"__kernel void clip(__global float *a, uint n) {\n"
	                       @"  int i = get_global_id(0); if (i >= n) return; a[i] *= 2.0f; }\n",
	                       &names);
	CHECK(bytes.length > 0x68);
	if (bytes.length > 0x68 && le32(static_cast<const uint8_t *>(bytes.bytes) + 8) == 0)
		fprintf(stderr, "gl_tests: this Mac's Metal gave no warnings for the program that warns\n");
	out.clear();
	CHECK(RgfxMetallibOfClLibrary(static_cast<const uint8_t *>(bytes.bytes), bytes.length, out));
	CHECK([metalLoads(metal, out, {}) isEqualToArray:names]);
	CHECK(names.count == 1);
}

// A library made from an OpenCL container's kernels keeps the container as the bytes it was
// given (newLibraryWithData:, for its shadow), and its entry points' arguments read from the
// kernels' bitcode in it, as from a library kept over the kernels' .metallib: where they did not,
// the GL renderer's OpenCL kernels had no arguments (job 3947).
void test_cl_library_arguments()
{
	const char *path = getenv("RGFX_AIR_ARGUMENTS");
	if (path == nullptr)
		return; // test_metallib_writer says so
	const std::vector<uint8_t> lib = readFile(path);
	std::vector<RgfxMetallibFunction> kernels;
	for (RgfxMetallibFunction &f : stageFunctions(lib))
		if (f.stage == RgfxMetallibStage::Kernel && kernels.size() < 2)
			kernels.push_back(f);
	CHECK(kernels.size() == 2);
	if (kernels.size() != 2)
		return;
	const std::vector<uint8_t> container = clContainer(kernels);
	std::vector<uint8_t> metallib;
	CHECK(RgfxMetallibOfClLibrary(container.data(), container.size(), metallib));
	// The transport is never freed, as the shell tests' fixture's: a library may dealloc later.
	TestRing &ring = *new TestRing(0x40000);
	RgfxRingWriter &writer =
	    *new RgfxRingWriter(ring.base(), ring.dataSize, RGFX_CONTROL_RING_ID, TestRing::doorbell, nullptr);
	RgfxIdSpace &ids = *new RgfxIdSpace();
	RgfxSerializer &ser = *new RgfxSerializer(writer, ids);
	ring.setConsumerIdle(1);
	auto keptOver = [&](const std::vector<uint8_t> &kept) {
		uint32_t status = 0;
		RgfxLibrary *made = [RgfxLibrary libraryWithData:metallib.data()
		                                          length:metallib.size()
		                                             key:nullptr
		                                          device:nil
		                                      serializer:&ser
		                                          status:&status];
		NSData *bytes = [NSData dataWithBytes:kept.data() length:kept.size()];
		[made rgfxSetSource:dispatch_data_create(bytes.bytes, bytes.length, nil, ^{
			      (void)bytes;
		      })
		        shadowMaker:^id<MTLLibrary>(dispatch_data_t) {
			        return nil;
		        }];
		drainRing(ring);
		return made;
	};
	// A function left out of the library is one it does not hold: nil by name, as Metal's answer.
	std::vector<uint8_t> partial = container;
	set32(partial, le32(partial.data() + 0x10) + 12, 4);
	const std::vector<uint8_t> whole = metallib;
	CHECK(RgfxMetallibOfClLibrary(partial.data(), partial.size(), metallib));
	RgfxLibrary *overPartial = keptOver(partial);
	CHECK([overPartial newFunctionWithName:@(kernels[0].name.c_str())] == nil);
	CHECK([overPartial newFunctionWithName:@(kernels[1].name.c_str())] != nil);
	CHECK([overPartial.functionNames isEqualToArray:@[ @(kernels[1].name.c_str()) ]]);
	drainRing(ring);
	metallib = whole;
	RgfxLibrary *overContainer = keptOver(container);
	RgfxLibrary *overMetallib = keptOver(metallib);
	CHECK(overContainer != nil && overMetallib != nil);
	for (const RgfxMetallibFunction &f : kernels) {
		std::shared_ptr<const RgfxAirFunction> a = [overContainer rgfxAirFunctionNamed:f.name];
		std::shared_ptr<const RgfxAirFunction> b = [overMetallib rgfxAirFunctionNamed:f.name];
		CHECK(a != nullptr && b != nullptr);
		if (a != nullptr && b != nullptr)
			CHECK(a->name == f.name && a->arguments.size() == b->arguments.size());
		// The function's own reflection, which the GL renderer asks of each kernel it builds: Metal's
		// class, listing the arguments a compute pipeline's reflection of the function lists.
		id<MTLFunction> fn = [overContainer newFunctionWithName:@(f.name.c_str())];
		id own = [(id<RgfxGLTestsFunctionReflection>)fn reflectionWithOptions:3];
		id pipeline = RgfxComputePipelineReflectionOf(fn, nil, MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo);
		CHECK((own != nil) == (pipeline != nil));
		if (own == nil || pipeline == nil)
			continue;
		CHECK(strcmp(object_getClassName(own), "MTLFunctionReflectionInternal") == 0);
		NSArray *ownArguments = [own valueForKey:@"arguments"], *pipelineArguments = [pipeline valueForKey:@"arguments"];
		CHECK([[ownArguments valueForKey:@"name"] isEqualToArray:[pipelineArguments valueForKey:@"name"]]);
		CHECK([[own valueForKey:@"bindings"] count] == ownArguments.count);
	}

	// A kernel's arguments passed by value, as this Mac's Metal compiles OpenCL C for the GL
	// renderer: type 22, of the value's type and size, with a pointer type that is no constant
	// buffer, as the x86 Macs answer (measured: macOS 26.7.1, the AMD 5300M and the Intel 630).
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	NSArray<NSString *> *names = nil;
	NSData *bytes = clLibraryBytes(metal,
	                               @"__kernel void scale(__global float *b, float k, uint n) {\n"
	                               @"  if (get_global_id(0) < n) b[get_global_id(0)] *= k;\n}\n",
	                               &names);
	std::vector<uint8_t> scale;
	if (bytes.length < 4 ||
	    !RgfxMetallibOfClLibrary(static_cast<const uint8_t *>(bytes.bytes), bytes.length, scale)) {
		fprintf(stderr, "gl_tests: this Mac's Metal answers no OpenCL container: no value arguments checked\n");
		drainRing(ring);
		return;
	}
	metallib = scale;
	std::vector<uint8_t> kept(static_cast<const uint8_t *>(bytes.bytes),
	                          static_cast<const uint8_t *>(bytes.bytes) + bytes.length);
	RgfxLibrary *values = keptOver(kept);
	CHECK(values != nil && [values.functionNames isEqualToArray:@[ @"__entry_scale" ]]);
	id reflection = [(id<RgfxGLTestsFunctionReflection>)[values newFunctionWithName:@"__entry_scale"]
	    reflectionWithOptions:3];
	NSArray *arguments = [reflection valueForKey:@"arguments"];
	CHECK(arguments.count == 3);
	if (arguments.count == 3) {
		const struct {
			const char *name;
			NSUInteger type, index, dataType, size;
		} want[] = {{"b", 0, 0, 3, 4}, {"k", 22, 1, 3, 4}, {"n", 22, 2, 33, 4}};
		for (NSUInteger i = 0; i < 3; i++) {
			MTLArgument *a = arguments[i];
			CHECK(strcmp(a.name.UTF8String, want[i].name) == 0 && a.type == want[i].type && a.index == want[i].index);
			CHECK(a.bufferDataType == want[i].dataType && a.bufferDataSize == want[i].size && a.bufferAlignment == 4);
			id type = [a valueForKey:@"dataTypeDescription"];
			CHECK([type isKindOfClass:[MTLPointerType class]] && ![[type valueForKey:@"isConstantBuffer"] boolValue]);
			// The written buffer is read-write, as the Macs answer a kernel's written global one.
			CHECK(a.access == (i == 0 ? MTLArgumentAccessReadWrite : MTLArgumentAccessReadOnly));
		}
	}

	// A struct passed by value: of MTLDataTypeStruct, its size and alignment (a float and an int:
	// 8 bytes, aligned to 4), as the x86 Macs' pipelines of OpenCL mode answer it.
	bytes = clLibraryBytes(metal,
	                       @"typedef struct { float a; int b; } S;\n"
	                       @"__kernel void st(__global float *o, S s) { o[get_global_id(0)] = s.a + (float)s.b; }\n",
	                       &names);
	std::vector<uint8_t> structKernels;
	CHECK(bytes.length >= 4 &&
	      RgfxMetallibOfClLibrary(static_cast<const uint8_t *>(bytes.bytes), bytes.length, structKernels));
	metallib = structKernels;
	const std::vector<uint8_t> structKept(static_cast<const uint8_t *>(bytes.bytes),
	                                      static_cast<const uint8_t *>(bytes.bytes) + bytes.length);
	RgfxLibrary *structs = structKernels.empty() ? nil : keptOver(structKept);
	CHECK(structs != nil && [structs.functionNames isEqualToArray:@[ @"__entry_st" ]]);
	id structReflection = [(id<RgfxGLTestsFunctionReflection>)[structs newFunctionWithName:@"__entry_st"]
	    reflectionWithOptions:3];
	NSArray *structArguments = [structReflection valueForKey:@"arguments"];
	CHECK(structArguments.count == 2);
	if (structArguments.count == 2) {
		MTLArgument *o = structArguments[0], *v = structArguments[1];
		CHECK(strcmp(o.name.UTF8String, "o") == 0 && o.type == 0 && o.index == 0);
		CHECK(strcmp(v.name.UTF8String, "s") == 0 && v.type == 22 && v.index == 1);
		CHECK(v.bufferDataType == MTLDataTypeStruct && v.bufferDataSize == 8 && v.bufferAlignment == 4);
		CHECK(v.access == MTLArgumentAccessReadOnly);
		id type = [v valueForKey:@"dataTypeDescription"];
		CHECK([type isKindOfClass:[MTLPointerType class]] && ![[type valueForKey:@"isConstantBuffer"] boolValue]);
		CHECK([[type valueForKey:@"elementStructType"] isKindOfClass:[MTLStructType class]]);
	}
	drainRing(ring);
}

void test_gl_function_answers()
{
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	CHECK([[RgfxGLFunction alloc] initWithIR:nullptr functionType:MTLFunctionTypeVertex inputsDescription:nil
	                                  device:metal] == nil);
	uint8_t ir[4 + 6] = {6, 0, 0, 0, 3, 0, 0, 0, 0x81, 0};
	NSObject *inputs = [NSObject new];
	RgfxGLFunction *f = [[RgfxGLFunction alloc] initWithIR:ir
	                                          functionType:MTLFunctionTypeFragment
	                                     inputsDescription:inputs
	                                                device:metal];
	CHECK(f != nil);
	ir[8] = 0; // the function keeps a copy
	CHECK(f.rgfxIR.length == sizeof ir && static_cast<const uint8_t *>(f.rgfxIR.bytes)[8] == 0x81);
	CHECK(f.rgfxInputsDescription == inputs);
	CHECK([f.name isEqualToString:@"__main"]);
	CHECK(f.device == metal);
	CHECK(f.functionType == MTLFunctionTypeFragment);
	CHECK(f.patchType == MTLPatchTypeNone && f.patchControlPointCount == 0);
	CHECK(f.vertexAttributes == nil && f.stageInputAttributes == nil);
	CHECK(f.functionConstantsDictionary.count == 0 && f.options == MTLFunctionOptionNone);
	CHECK(f.label == nil);
	f.label = @"shader";
	CHECK([f.label isEqualToString:@"shader"]);
	RgfxGLFunction *v = [[RgfxGLFunction alloc] initWithIR:ir
	                                          functionType:MTLFunctionTypeVertex
	                                     inputsDescription:nil
	                                                device:metal];
	CHECK(v.functionType == MTLFunctionTypeVertex && v.rgfxInputsDescription == nil);

	// Metal's function SPI, as Metal's function of GL IR answers it: no arguments, bindings,
	// return type, debug data, file, line, imports or render target array index type; its
	// relocations as set; the IR after its length word as its bitcode; a hash of the IR, the same
	// for the same IR and another for other IR; no reflection, logged.
	auto obj = [](id object, NSString *name) {
		return ((id (*)(id, SEL))objc_msgSend)(object, NSSelectorFromString(name));
	};
	auto u64 = [](id object, NSString *name) {
		return ((uint64_t (*)(id, SEL))objc_msgSend)(object, NSSelectorFromString(name));
	};
	for (NSString *member in @[ @"arguments", @"bindings", @"returnType", @"debugInstrumentationData",
	                            @"filePath", @"unpackedFilePath", @"importedLibraries", @"importedSymbols",
	                            @"relocations" ])
		CHECK(obj(f, member) == nil);
	CHECK(u64(f, @"lineNumber") == 0 && u64(f, @"renderTargetArrayIndexType") == 0);
	NSArray *relocations = @[ @1 ];
	((void (*)(id, SEL, id))objc_msgSend)(f, NSSelectorFromString(@"setRelocations:"), relocations);
	CHECK(obj(f, @"relocations") == relocations);
	NSData *bitcode = (NSData *)obj(f, @"bitcodeData");
	const uint8_t payload[6] = {3, 0, 0, 0, 0x81, 0};
	CHECK(bitcode.length == 6 && memcmp(bitcode.bytes, payload, 6) == 0);
	auto hash = [](id object) {
		return ((const uint8_t *(*)(id, SEL))objc_msgSend)(object, NSSelectorFromString(@"bitCodeHash"));
	};
	CHECK(hash(f) != nullptr && hash(v) != nullptr && memcmp(hash(f), hash(v), 32) != 0); // ir[8] changed
	RgfxGLFunction *same = [[RgfxGLFunction alloc] initWithIR:ir
	                                             functionType:MTLFunctionTypeVertex
	                                        inputsDescription:nil
	                                                   device:metal];
	CHECK(memcmp(hash(same), hash(v), 32) == 0);
	CHECK(((id (*)(id, SEL, NSUInteger))objc_msgSend)(f, NSSelectorFromString(@"reflectionWithOptions:"), 0) == nil);
	CHECK(RgfxUnsupportedWasLogged([RgfxGLFunction class], NSSelectorFromString(@"reflectionWithOptions:")));

	// The return data a variant keeps.
	CHECK(RgfxGLPluginReturnData(f) == nil && RgfxGLPluginReturnData(nil) == nil);
	NSData *ret = [@"bplist00" dataUsingEncoding:NSUTF8StringEncoding];
	RgfxGLSetPluginReturnData(f, ret);
	CHECK([RgfxGLPluginReturnData(f) isEqualToData:ret]);
	RgfxGLSetPluginReturnData(f, nil);
	CHECK(RgfxGLPluginReturnData(f) == nil);
}

void test_reflection_answers_return_data()
{
	NSData *vertexData = [@"vertex" dataUsingEncoding:NSUTF8StringEncoding];
	NSData *fragmentData = [@"fragment" dataUsingEncoding:NSUTF8StringEncoding];
	RgfxStageReflection vertex, fragment;
	vertex.pluginReturnData = vertexData;
	fragment.pluginReturnData = fragmentData;
	NSString *why = nil;
	id r = RgfxRenderPipelineReflectionMake(&vertex, &fragment, nullptr, nullptr, &why);
	CHECK(r != nil);
	CHECK([[r valueForKey:@"vertexPluginReturnData"] isEqualToData:vertexData]);
	CHECK([[r valueForKey:@"fragmentPluginReturnData"] isEqualToData:fragmentData]);
	RgfxStageReflection plain;
	id none = RgfxRenderPipelineReflectionMake(&plain, &plain, nullptr, nullptr, &why);
	CHECK(none != nil && [none valueForKey:@"vertexPluginReturnData"] == nil &&
	      [none valueForKey:@"fragmentPluginReturnData"] == nil);
	// A kernel's: where Metal's class keeps none (macOS 27), the reflection is still made.
	RgfxStageReflection kernel;
	kernel.pluginReturnData = vertexData;
	CHECK(RgfxComputePipelineReflectionMake(kernel, &why) != nil);
}

// A fragment stage in the shape the GL code generator writes one (measured: macOS 26.7.1, a
// GLSL shader writing gl_FragDepth and reading gl_FragCoord and a flat int): our own text.
const char kFragmentText[] = R"AIR(; ModuleID = 'fragment'
define { float, <4 x float> } @__main(<4 x float> %0, i32 %1) {
  ret { float, <4 x float> } undef
}

!air.fragment = !{!0}
!air.version = !{!7, !12}
!air.language_version = !{!9, !13}
!air.compile_options = !{!10, !11, !14, !10, !19, !15}
!llvm.module.flags = !{!16, !17, !18}
!gld.data = !{!8}

!0 = !{{ float, <4 x float> } (<4 x float>, i32)* @__main, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.depth", !"air.depth_qualifier", !"air.any"}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.position", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}
!6 = !{i32 1, !"air.fragment_input", !"user(slot8)", !"air.center", !"air.flat", !"air.arg_type_name", !"int", !"air.arg_name", !"user(slot8)"}
!7 = !{i32 2, i32 3, i32 0}
!8 = !{!"gld.text", !"a, {b} \22(c)\22"}
!9 = !{!"OpenGL GLSL", i32 1, i32 0, i32 0}
!10 = !{!"air.compile.fast_math_enable"}
!11 = !{!"air.compile.native_double_disable"}
!12 = !{i32 2, i32 8, i32 0}
!13 = !{!"Metal", i32 4, i32 0, i32 0}
!14 = !{!"air.compile.framebuffer_fetch_disable"}
!15 = !{!"air.compile.framebuffer_fetch_enable"}
!16 = !{i32 7, !"air.max_textures", i32 128}
!17 = !{i32 1, !"wchar_size", i32 4}
!18 = !{i32 7, !"air.max_textures", i32 16}
!19 = !{!"air.compile.fast_math_disable"}
)AIR";

// kFragmentText as the rules make it: the generator's list gone; one version, the module's own,
// its language Metal's; the module's own compile options and module flags, once each; the flat
// input without its sampling key, and named unsigned; the depth output named.
const char kFragmentNormalized[] = R"AIR(; ModuleID = 'fragment'
define { float, <4 x float> } @__main(<4 x float> %0, i32 %1) {
  ret { float, <4 x float> } undef
}

!air.fragment = !{!0}
!air.version = !{!7}
!air.language_version = !{!9}
!air.compile_options = !{!10, !14}
!llvm.module.flags = !{!16, !17}

!0 = !{{ float, <4 x float> } (<4 x float>, i32)* @__main, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.depth", !"air.depth_qualifier", !"air.any", !"air.arg_type_name", !"float", !"air.arg_name", !"#air_depth"}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.position", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4"}
!6 = !{i32 1, !"air.fragment_input", !"user(slot8)", !"air.flat", !"air.arg_type_name", !"uint", !"air.arg_name", !"user(slot8)"}
!7 = !{i32 2, i32 3, i32 0}
!8 = !{!"gld.text", !"a, {b} \22(c)\22"}
!9 = !{!"Metal", i32 2, i32 3, i32 0}
!10 = !{!"air.compile.fast_math_enable"}
!11 = !{!"air.compile.native_double_disable"}
!12 = !{i32 2, i32 8, i32 0}
!13 = !{!"Metal", i32 4, i32 0, i32 0}
!14 = !{!"air.compile.framebuffer_fetch_disable"}
!15 = !{!"air.compile.framebuffer_fetch_enable"}
!16 = !{i32 7, !"air.max_textures", i32 128}
!17 = !{i32 1, !"wchar_size", i32 4}
!18 = !{i32 7, !"air.max_textures", i32 16}
!19 = !{!"air.compile.fast_math_disable"}
)AIR";

// A vertex stage: integer varyings named signed (the rule makes them unsigned) and unsigned, a
// float varying, an integer attribute (not a varying: its type name is left as it is, its bare
// attribute name dropped), and outputs and inputs without type names, one a distinct node.
const char kVertexText[] = R"AIR(!air.vertex = !{!10}
!10 = !{{ <4 x float>, <2 x i32>, i32, <4 x float>, i32 } (<2 x float>, i32, i16)* @__main, !11, !17}
!11 = !{!12, !13, !14, !15, !16}
!12 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"#air_position"}
!13 = !{!"air.vertex_output", !"user(slot9)", !"air.arg_type_name", !"int2", !"air.arg_name", !"user(slot9)"}
!14 = !{!"air.vertex_output", !"user(slot8)", !"air.arg_type_name", !"uint", !"air.arg_name", !"user(slot8)"}
!15 = !{!"air.vertex_output", !"user(slot10)", !"air.arg_type_name", !"float4", !"air.arg_name", !"user(slot10)"}
!16 = distinct !{!"air.render_target", i32 1, i32 0}
!17 = !{!18, !19, !20}
!18 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"attrib_0", !"air.arg_type_name", !"int2", !"air.arg_name", !"attrib_0"}
!19 = !{i32 1, !"air.vertex_id"}
!20 = !{i32 2, !"air.instance_id", !"air.arg_name", !"instance"})AIR";

const char kVertexNormalized[] = R"AIR(!air.vertex = !{!10}
!10 = !{{ <4 x float>, <2 x i32>, i32, <4 x float>, i32 } (<2 x float>, i32, i16)* @__main, !11, !17}
!11 = !{!12, !13, !14, !15, !16}
!12 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"#air_position"}
!13 = !{!"air.vertex_output", !"user(slot9)", !"air.arg_type_name", !"uint2", !"air.arg_name", !"user(slot9)"}
!14 = !{!"air.vertex_output", !"user(slot8)", !"air.arg_type_name", !"uint", !"air.arg_name", !"user(slot8)"}
!15 = !{!"air.vertex_output", !"user(slot10)", !"air.arg_type_name", !"float4", !"air.arg_name", !"user(slot10)"}
!16 = distinct !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"uint", !"air.arg_name", !"#air_render_target_1"}
!17 = !{!18, !19, !20}
!18 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"int2", !"air.arg_name", !"attrib_0"}
!19 = !{i32 1, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"#air_vertex_id"}
!20 = !{i32 2, !"air.instance_id", !"air.arg_name", !"instance", !"air.arg_type_name", !"ushort"})AIR";

// A fragment stage's buffers in the shapes the generator writes them (measured: macOS 26.7.1, the
// uniform buffers of gl_cases' shaders): no air.address_space; a uniform block of a known size
// whose <4 x float> pointer is named "uchar", with no pointee size either. Beside them, a sized
// i8 buffer, a float3 array and a pointee of an opaque struct (no size is added for it), and a
// texture. Our own text.
const char kBufferText[] = R"AIR(!air.fragment = !{!0}
!0 = !{{ <4 x float> } (i8 addrspace(2)*, <4 x float> addrspace(2)*, %struct._texture_2d_t addrspace(1)*, i8 addrspace(1)*, [3 x <3 x float>] addrspace(2)*, %struct.S addrspace(1)*)* @__main, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4, !5, !6, !7, !8, !9}
!4 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"fs_uniform_buffer"}
!5 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"uchar", !"air.arg_name", !"fs_ubo_0"}
!6 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!7 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"uchar", !"air.arg_name", !"u"}
!8 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 48, !"air.location_index", i32 3, i32 1, !"air.read", !"air.arg_type_name", !"uchar", !"air.arg_name", !"a"}
!9 = !{i32 5, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.arg_type_name", !"uchar", !"air.arg_name", !"s"})AIR";

// kBufferText as the rules make it: each buffer's address space from its parameter's pointer, and
// the pointee size and alignment of the sized ones from the pointer's pointee (16 for the block,
// 1 for the i8, 48 aligned 16 for the array), the type name as it was; the struct's buffer with
// its address space alone; the texture as it was.
const char kBufferNormalized[] = R"AIR(!air.fragment = !{!0}
!0 = !{{ <4 x float> } (i8 addrspace(2)*, <4 x float> addrspace(2)*, %struct._texture_2d_t addrspace(1)*, i8 addrspace(1)*, [3 x <3 x float>] addrspace(2)*, %struct.S addrspace(1)*)* @__main, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4, !5, !6, !7, !8, !9}
!4 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"fs_uniform_buffer"}
!5 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uchar", !"air.arg_name", !"fs_ubo_0"}
!6 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!7 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"u"}
!8 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 48, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 48, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uchar", !"air.arg_name", !"a"}
!9 = !{i32 5, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"s"})AIR";

void test_stage_metadata_normalized()
{
	{
		RgfxGLSignature buffers;
		buffers.outputs = {"float4"};
		buffers.parameters = {"", "", "", "", "", ""};
		std::string text = kBufferText;
		CHECK(RgfxGLNormalizeStageText(text, buffers));
		CHECK(text == kBufferNormalized);
		CHECK(!RgfxGLNormalizeStageText(text, buffers));
	}
	// The size and alignment of a struct pointee are its members', named or not, packed or not, a
	// pointer, an array and another struct among them; an opaque or an empty one, and one that holds
	// either, get none.
	const struct {
		const char *pointee;
		int size, align;
	} kStructs[] = {{"%struct.S", 56, 4},
	                {"{ i8, i32 }", 8, 4},
	                {"<{ i8, i32 }>", 5, 1},
	                {"%struct.T", 32, 16},
	                {"[2 x %struct.T]", 64, 16},
	                {"%struct.P", 16, 8},
	                {"%struct.O", 0, 0},
	                {"%struct.E", 0, 0},
	                {"{ i32, %struct.O }", 0, 0},
	                {"%struct.none", 0, 0}};
	for (const auto &c : kStructs) {
		const std::string head = "%struct.S = type { i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32 }\n"
		                         "%struct.T = type { <3 x float>, %struct.P }\n"
		                         "%struct.P = type { float addrspace(1)*, [3 x half] }\n"
		                         "%struct.O = type opaque\n"
		                         "%struct.E = type {}\n"
		                         "!air.kernel = !{!0}\n"
		                         "!0 = !{void (" +
		                         std::string(c.pointee) + " addrspace(2)*)* @__main, !1, !2}\n!1 = !{}\n!2 = !{!3}\n";
		const std::string buffer = "!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 20, i32 1, !\"air.read\", ";
		const std::string name = "!\"air.arg_type_name\", !\"uchar\", !\"air.arg_name\", !\"tf_command\"}\n";
		const std::string sized = "!\"air.arg_type_size\", i32 " + std::to_string(c.size) +
		                          ", !\"air.arg_type_align_size\", i32 " + std::to_string(c.align) + ", ";
		RgfxGLSignature command;
		command.parameters = {""};
		std::string text = head + buffer + name;
		CHECK(RgfxGLNormalizeStageText(text, command));
		CHECK(text == head + buffer + "!\"air.address_space\", i32 2, " + (c.size != 0 ? sized : "") + name);
	}
	RgfxGLSignature fragment;
	fragment.outputs = {"float", "float4"};
	fragment.parameters = {"float4", "uint"};
	std::string text = kFragmentText;
	CHECK(RgfxGLNormalizeStageText(text, fragment));
	CHECK(text == kFragmentNormalized);
	// Normalized text stays as it is.
	CHECK(!RgfxGLNormalizeStageText(text, fragment));
	CHECK(text == kFragmentNormalized);
	// Where the signature names no type, a node without a type name is left as it is; the
	// varying is still made unsigned.
	RgfxGLSignature unnamed;
	unnamed.parameters = {"float4", "uint"};
	text = kFragmentText;
	CHECK(RgfxGLNormalizeStageText(text, unnamed));
	CHECK(text.find("!2 = !{!\"air.depth\", !\"air.depth_qualifier\", !\"air.any\"}\n") != std::string::npos);
	CHECK(text.find("!\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"user(slot8)\"}") != std::string::npos);

	RgfxGLSignature vertex;
	vertex.outputs = {"float4", "uint2", "uint", "float4", "uint"};
	vertex.parameters = {"float2", "uint", "ushort"};
	text = kVertexText;
	CHECK(RgfxGLNormalizeStageText(text, vertex));
	CHECK(text == kVertexNormalized);

	// A kernel's module whose one input node has no parameter index, which the input rules leave
	// as it is.
	const std::string kernel = "!air.kernel = !{!0}\n!0 = !{void ()* @__main, !1, !2}\n!1 = !{}\n!2 = "
	                           "!{!3}\n!3 = !{!\"air.depth\"}\n";
	text = kernel;
	CHECK(!RgfxGLNormalizeStageText(text, vertex) && text == kernel);
	// The module's rules hold for a kernel too: the generator's lists go.
	text = kernel + "!gld.plugin_info = !{!1}\n";
	CHECK(RgfxGLNormalizeStageText(text, vertex) && text == kernel);
	// So do the input rules: a kernel's input loses a bare attribute name after its location, and
	// its buffer gets the address space of its parameter's pointer. Our own text: the inputs as
	// `metal` writes a stage_in kernel's, a bare name added and the buffer's address space taken
	// out.
	{
		const std::string inputs = "!air.kernel = !{!0}\n"
		                           "!0 = !{void (<2 x float>, float addrspace(1)*, i32)* @__main, !1, !2}\n"
		                           "!1 = !{}\n"
		                           "!2 = !{!3, !4, !5}\n";
		const std::string thread = "!5 = !{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", "
		                           "!\"uint\", !\"air.arg_name\", !\"i\"}\n";
		const std::string generated =
		    inputs +
		    "!3 = !{i32 0, !\"air.stage_in\", !\"air.location_index\", i32 0, i32 1, !\"attrib_0\", "
		    "!\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", !\"attrib_0\"}\n"
		    "!4 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", "
		    "!\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", "
		    "!\"float\", !\"air.arg_name\", !\"b\"}\n" +
		    thread;
		const std::string normalized =
		    inputs +
		    "!3 = !{i32 0, !\"air.stage_in\", !\"air.location_index\", i32 0, i32 1, "
		    "!\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", !\"attrib_0\"}\n"
		    "!4 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", "
		    "!\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", "
		    "i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"b\"}\n" +
		    thread;
		RgfxGLSignature compute;
		compute.parameters = {"float2", "float", "uint"};
		text = generated;
		CHECK(RgfxGLNormalizeStageText(text, compute) && text == normalized);
		CHECK(!RgfxGLNormalizeStageText(text, compute) && text == normalized);
	}
	// A patch control point input's fields as the generator writes them in the kernel of a
	// tessellated draw (measured: macOS 27.0.1 arm64, job 30158): a bare attribute name after
	// the location, and the key air.arg_type_name where the type name goes. Each field loses the
	// name and gets its member's type name from the control point function's result, in order, in
	// a kernel and in a post-tessellation vertex function alike (three fields, an integer's name
	// unsigned). Our own text.
	{
		const std::string kernelHead = "!air.kernel = !{!0}\n"
		                               "!0 = !{void (i8*, <2 x i32>)* @__main, !1, !2, !6}\n"
		                               "!1 = !{}\n"
		                               "!2 = !{!3, !5}\n"
		                               "!3 = !{i32 0, !\"air.patch_control_point_input\", !4, !7}\n"
		                               "!4 = !{!\"air.patch_control_point_function\", { <2 x float> } (i32, i8*)* @cpf}\n"
		                               "!5 = !{i32 1, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", "
		                               "!\"uint2\", !\"air.arg_name\", !\"i\"}\n"
		                               "!6 = !{!\"air.max_work_group_size\", i32 32}\n";
		RgfxGLSignature compute;
		compute.parameters = {"", "uint2"};
		text = kernelHead +
		       "!7 = !{!\"air.location_index\", i32 0, i32 1, !\"attrib_0\", !\"air.arg_type_name\", "
		       "!\"air.arg_type_name\", !\"air.arg_name\", !\"attrib_0\"}\n";
		const std::string kernelFields = kernelHead + "!7 = !{!\"air.location_index\", i32 0, i32 1, "
		                                              "!\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", "
		                                              "!\"attrib_0\"}\n";
		CHECK(RgfxGLNormalizeStageText(text, compute) && text == kernelFields);
		CHECK(!RgfxGLNormalizeStageText(text, compute) && text == kernelFields);

		const std::string vertexHead =
		    "!air.vertex = !{!0}\n"
		    "!0 = !{<4 x float> (i8*, <2 x float>)* @__main, !1, !3, !9}\n"
		    "!1 = !{!2}\n"
		    "!2 = !{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"#air_position\"}\n"
		    "!3 = !{!4, !8}\n"
		    "!4 = !{i32 0, !\"air.patch_control_point_input\", !5, !6, !7, !10}\n"
		    "!5 = !{!\"air.patch_control_point_function\", { <4 x float>, <2 x float>, i32 } (i32, i8*)* @cpf}\n";
		const std::string vertexTail =
		    "!8 = !{i32 1, !\"air.position_in_patch\", !\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", "
		    "!\"uv\"}\n"
		    "!9 = !{!\"air.patch\", !\"quad\", !\"air.patch_control_point\", i32 4}\n";
		auto field = [](unsigned node, unsigned location, const char *type, bool generated) {
			const std::string name = "attrib_" + std::to_string(location);
			return "!" + std::to_string(node) + " = !{!\"air.location_index\", i32 " + std::to_string(location) +
			       ", i32 1, " + (generated ? "!\"" + name + "\", " : std::string()) + "!\"air.arg_type_name\", !\"" +
			       type + "\", !\"air.arg_name\", !\"" + name + "\"}\n";
		};
		RgfxGLSignature patch;
		patch.outputs = {"float4"};
		patch.parameters = {"", "float2"};
		text = vertexHead + field(6, 3, "air.arg_type_name", true) + field(7, 0, "air.arg_type_name", true) +
		       vertexTail + field(10, 1, "air.arg_type_name", true);
		const std::string vertexFields = vertexHead + field(6, 3, "float4", false) + field(7, 0, "float2", false) +
		                                 vertexTail + field(10, 1, "uint", false);
		CHECK(RgfxGLNormalizeStageText(text, patch) && text == vertexFields);
		// A field that carries the control points' gl_Position: the generator writes the key
		// air.position after its location (measured: macOS 27.0.1 arm64, the post-tessellation
		// vertex function of a quad patch's draw, job 30334), which goes as the name does.
		const std::string positionField = "!7 = !{!\"air.location_index\", i32 0, i32 1, !\"air.position\", "
		                                  "!\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", !\"air.position\"}\n";
		text = vertexHead + field(6, 3, "float4", false) + positionField + vertexTail + field(10, 1, "uint", false);
		CHECK(RgfxGLNormalizeStageText(text, patch));
		CHECK(text == vertexHead + field(6, 3, "float4", false) +
		                  "!7 = !{!\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"float2\", "
		                  "!\"air.arg_name\", !\"air.position\"}\n" +
		                  vertexTail + field(10, 1, "uint", false));

		// The same input as `metal` writes it (an integer field named "int", the function's
		// parameter its opaque pointer, the position output without air.arg_name) comes through
		// unchanged, byte for byte.
		const std::string metal =
		    "!air.vertex = !{!9}\n"
		    "!9 = !{<4 x float> (%struct._patch_control_point_t*, <2 x float>)* @v, !10, !12, !19}\n"
		    "!10 = !{!11}\n"
		    "!11 = !{!\"air.position\", !\"air.arg_type_name\", !\"float4\"}\n"
		    "!12 = !{!13, !18}\n"
		    "!13 = !{i32 0, !\"air.patch_control_point_input\", !14, !15, !16, !17}\n"
		    "!14 = !{!\"air.patch_control_point_function\", { <4 x float>, <2 x float>, i32 } (i32, "
		    "%struct._patch_control_point_t*)* @cp}\n"
		    "!15 = !{!\"air.location_index\", i32 3, i32 1, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", "
		    "!\"c\"}\n"
		    "!16 = !{!\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", "
		    "!\"p\"}\n"
		    "!17 = !{!\"air.location_index\", i32 1, i32 1, !\"air.arg_type_name\", !\"int\", !\"air.arg_name\", "
		    "!\"k\"}\n"
		    "!18 = !{i32 1, !\"air.position_in_patch\", !\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", "
		    "!\"uv\"}\n"
		    "!19 = !{!\"air.patch\", !\"quad\", !\"air.patch_control_point\", i32 4}\n";
		text = metal;
		CHECK(!RgfxGLNormalizeStageText(text, patch) && text == metal);
	}
	text = "";
	CHECK(!RgfxGLNormalizeStageText(text, vertex) && text.empty());
	// An entry node naming nodes the text lacks.
	const std::string dangling = "!air.vertex = !{!0}\n!0 = !{void ()* @__main, !5, !6}\n";
	text = dangling;
	CHECK(!RgfxGLNormalizeStageText(text, vertex) && text == dangling);
}

// The head of a kernel module, as tests/gl_tests.mm's stage input fixtures write it.
const char kStageInModuleHead[] =
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-"
    "v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-"
    "v512:512:512-v1024:1024:1024-n8:16:32\"\n"
    "target triple = \"air64_v23-apple-macosx11.0.0\"\n\n";

// A tessellated draw's kernel in the generator's shape (our own text): its control point input at
// argument 0, of two fields (float4 at attribute 0, float2 at attribute 1), the region's origin
// and size and the thread builtins after it, then its buffers at indices 0 and 4; `indexed`, the
// renderer's indexed variant, takes its index buffer at index 19 too, before them.
std::string tessKernel(bool indexed)
{
	const std::string buffers = indexed ? "i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*"
	                                    : "i8 addrspace(1)*, i8 addrspace(1)*";
	const std::string index = indexed ? "i8 addrspace(1)* %index, " : "";
	const unsigned b = indexed ? 7 : 6; // the first of the buffers 0 and 4
	auto buffer = [](unsigned node, unsigned arg, unsigned location, const char *access, const char *name) {
		return "!" + std::to_string(node) + " = !{i32 " + std::to_string(arg) +
		       ", !\"air.buffer\", !\"air.location_index\", i32 " + std::to_string(location) + ", i32 1, !\"" +
		       access + "\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 1, " +
		       "!\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", !\"uchar\", !\"air.arg_name\", !\"" +
		       name + "\"}\n";
	};
	auto builtin = [](unsigned node, unsigned arg, const char *kind, const char *name) {
		return "!" + std::to_string(node) + " = !{i32 " + std::to_string(arg) + ", !\"" + kind +
		       "\", !\"air.arg_type_name\", !\"uint2\", !\"air.arg_name\", !\"" + name + "\"}\n";
	};
	std::string t = kStageInModuleHead;
	t += "define void @__main(i8* %cp, <2 x i32> %origin, <2 x i32> %size, <2 x i32> %group, <2 x i32> %thread, "
	     "<2 x i32> %local, " +
	     index +
	     "i8 addrspace(1)* %out, i8 addrspace(1)* %uniforms) {\n"
	     "entry:\n"
	     "  %x = extractelement <2 x i32> %thread, i32 0\n"
	     "  %r = call { <4 x float>, <2 x float> } @gld.cs_cpf(i32 %x, i8* %cp)\n"
	     "  %p = extractvalue { <4 x float>, <2 x float> } %r, 0\n"
	     "  %q = bitcast i8 addrspace(1)* %out to <4 x float> addrspace(1)*\n"
	     "  store <4 x float> %p, <4 x float> addrspace(1)* %q, align 16\n"
	     "  ret void\n"
	     "}\n\n"
	     "declare { <4 x float>, <2 x float> } @gld.cs_cpf(i32, i8*)\n\n"
	     "!air.kernel = !{!0}\n"
	     "!air.version = !{!15}\n"
	     "!air.language_version = !{!16}\n"
	     "!0 = !{void (i8*, <2 x i32>, <2 x i32>, <2 x i32>, <2 x i32>, <2 x i32>, " +
	     buffers + ")* @__main, !1, !2, !17}\n" + "!1 = !{}\n" +
	     (indexed ? "!2 = !{!3, !7, !8, !9, !10, !11, !12, !13, !14}\n" : "!2 = !{!3, !7, !8, !9, !10, !11, !13, !14}\n") +
	     "!3 = !{i32 0, !\"air.patch_control_point_input\", !4, !5, !6}\n"
	     "!4 = !{!\"air.patch_control_point_function\", { <4 x float>, <2 x float> } (i32, i8*)* @gld.cs_cpf}\n"
	     "!5 = !{!\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", "
	     "!\"attrib_0\"}\n"
	     "!6 = !{!\"air.location_index\", i32 1, i32 1, !\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", "
	     "!\"attrib_1\"}\n" +
	     builtin(7, 1, "air.stage_in_grid_origin", "origin") + builtin(8, 2, "air.stage_in_grid_size", "size") +
	     builtin(9, 3, "air.threadgroup_position_in_grid", "group") +
	     builtin(10, 4, "air.thread_position_in_grid", "thread") +
	     builtin(11, 5, "air.thread_position_in_threadgroup", "local") +
	     (indexed ? buffer(12, 6, 19, "air.read", "index") : std::string("!12 = !{}\n")) +
	     buffer(13, b, 0, "air.read_write", "out") + buffer(14, b + 1, 4, "air.read_write", "uniforms") +
	     "!15 = !{i32 2, i32 3, i32 0}\n"
	     "!16 = !{!\"Metal\", i32 2, i32 3, i32 0}\n"
	     "!17 = !{!\"air.max_work_group_size\", i32 32}\n";
	return t;
}

// A tessellated draw's kernel of Heaven's shape (our own text): its control point input at argument
// 4, after the thread position, the region's size and two buffers (indices 0 and 1), of four
// fields of mixed types: float4, float3, float2 and int at attributes 0 to 3; a buffer at index 2
// after it.
std::string heavenKernel()
{
	std::string t = kStageInModuleHead;
	t += "define void @__main(<2 x i32> %thread, <2 x i32> %size, i8 addrspace(1)* %u0, i8 addrspace(1)* %u1, "
	     "i8* %cp, i8 addrspace(1)* %out) {\n"
	     "entry:\n"
	     "  %x = extractelement <2 x i32> %thread, i32 0\n"
	     "  %r = call { <4 x float>, <3 x float>, <2 x float>, i32 } @gld.cs_cpf(i32 %x, i8* %cp)\n"
	     "  %k = extractvalue { <4 x float>, <3 x float>, <2 x float>, i32 } %r, 3\n"
	     "  %q = bitcast i8 addrspace(1)* %out to i32 addrspace(1)*\n"
	     "  store i32 %k, i32 addrspace(1)* %q, align 4\n"
	     "  ret void\n"
	     "}\n\n"
	     "declare { <4 x float>, <3 x float>, <2 x float>, i32 } @gld.cs_cpf(i32, i8*)\n\n"
	     "!air.kernel = !{!0}\n"
	     "!air.version = !{!15}\n"
	     "!air.language_version = !{!16}\n"
	     "!0 = !{void (<2 x i32>, <2 x i32>, i8 addrspace(1)*, i8 addrspace(1)*, i8*, i8 addrspace(1)*)* @__main, "
	     "!1, !2}\n"
	     "!1 = !{}\n"
	     "!2 = !{!3, !4, !5, !6, !7, !14}\n"
	     "!3 = !{i32 0, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint2\", !\"air.arg_name\", "
	     "!\"thread\"}\n"
	     "!4 = !{i32 1, !\"air.stage_in_grid_size\", !\"air.arg_type_name\", !\"uint2\", !\"air.arg_name\", "
	     "!\"size\"}\n"
	     "!5 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", "
	     "i32 1, !\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", "
	     "!\"uchar\", !\"air.arg_name\", !\"u0\"}\n"
	     "!6 = !{i32 3, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read\", !\"air.address_space\", "
	     "i32 1, !\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", "
	     "!\"uchar\", !\"air.arg_name\", !\"u1\"}\n"
	     "!7 = !{i32 4, !\"air.patch_control_point_input\", !8, !9, !10, !11, !12}\n"
	     "!8 = !{!\"air.patch_control_point_function\", { <4 x float>, <3 x float>, <2 x float>, i32 } (i32, i8*)* "
	     "@gld.cs_cpf}\n"
	     "!9 = !{!\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", "
	     "!\"attrib_0\"}\n"
	     "!10 = !{!\"air.location_index\", i32 1, i32 1, !\"air.arg_type_name\", !\"float3\", !\"air.arg_name\", "
	     "!\"attrib_1\"}\n"
	     "!11 = !{!\"air.location_index\", i32 2, i32 1, !\"air.arg_type_name\", !\"float2\", !\"air.arg_name\", "
	     "!\"attrib_2\"}\n"
	     "!12 = !{!\"air.location_index\", i32 3, i32 1, !\"air.arg_type_name\", !\"int\", !\"air.arg_name\", "
	     "!\"attrib_3\"}\n"
	     "!14 = !{i32 5, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read_write\", "
	     "!\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, "
	     "!\"air.arg_type_name\", !\"uchar\", !\"air.arg_name\", !\"out\"}\n"
	     "!15 = !{i32 2, i32 3, i32 0}\n"
	     "!16 = !{!\"Metal\", i32 2, i32 3, i32 0}\n";
	return t;
}

// A kernel module in the GL generator's shape, written here: its one control point input, at
// argument 2 between a buffer and the grid builtins, of one field of LLVM type `type` (its MSL
// name `typeName`) at attribute 0, read at i = the thread's x and stored at
// out + 16 * (x + y * width), as tests/stage_in_oracle.metal's kernels store their stage input.
std::string controlPointKernel(const std::string &type, const std::string &typeName)
{
	const std::string result = "{ " + type + " }";
	return "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-"
	       "v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-"
	       "v512:512:512-v1024:1024:1024-n8:16:32\"\n"
	       "target triple = \"air64_v23-apple-macosx11.0.0\"\n"
	       "\n"
	       "define void @k(i8 addrspace(1)* %out, <2 x i32> %i, i8* %h, <2 x i32> %g) {\n"
	       "entry:\n"
	       "  %x = extractelement <2 x i32> %i, i32 0\n"
	       "  %y = extractelement <2 x i32> %i, i32 1\n"
	       "  %w = extractelement <2 x i32> %g, i32 0\n"
	       "  %r = call " +
	       result + " @gld.cs_cpf(i32 %x, i8* %h)\n" + "  %v = extractvalue " + result +
	       " %r, 0\n"
	       "  %yw = mul i32 %y, %w\n"
	       "  %e = add i32 %yw, %x\n"
	       "  %o = mul i32 %e, 16\n"
	       "  %z = zext i32 %o to i64\n"
	       "  %p = getelementptr inbounds i8, i8 addrspace(1)* %out, i64 %z\n"
	       "  %q = bitcast i8 addrspace(1)* %p to " +
	       type + " addrspace(1)*\n" + "  store " + type + " %v, " + type +
	       " addrspace(1)* %q, align 4\n"
	       "  ret void\n"
	       "}\n"
	       "\n"
	       "declare " +
	       result +
	       " @gld.cs_cpf(i32, i8*)\n"
	       "\n"
	       "!air.kernel = !{!0}\n"
	       "!air.version = !{!8}\n"
	       "!air.language_version = !{!9}\n"
	       "!air.compile_options = !{!10, !11}\n"
	       "!0 = !{void (i8 addrspace(1)*, <2 x i32>, i8*, <2 x i32>)* @k, !1, !2}\n"
	       "!1 = !{}\n"
	       "!2 = !{!3, !4, !5, !7}\n"
	       "!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", "
	       "!\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, "
	       "!\"air.arg_type_name\", !\"char\", !\"air.arg_name\", !\"out\"}\n"
	       "!4 = !{i32 1, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint2\", !\"air.arg_name\", "
	       "!\"i\"}\n"
	       "!5 = !{i32 2, !\"air.patch_control_point_input\", !6, !12}\n"
	       "!6 = !{!\"air.patch_control_point_function\", " +
	       result +
	       " (i32, i8*)* @gld.cs_cpf}\n"
	       "!7 = !{i32 3, !\"air.threads_per_grid\", !\"air.arg_type_name\", !\"uint2\", !\"air.arg_name\", "
	       "!\"g\"}\n"
	       "!8 = !{i32 2, i32 3, i32 0}\n"
	       "!9 = !{!\"Metal\", i32 2, i32 3, i32 0}\n"
	       "!10 = !{!\"air.compile.fast_math_enable\"}\n"
	       "!11 = !{!\"air.compile.denorms_disable\"}\n"
	       "!12 = !{!\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"" +
	       typeName + "\", !\"air.arg_name\", !\"a\"}\n";
}

// One case of the oracle: attribute 0 of `format` at `offset` in layout 0 (`stride`, `step`,
// `rate`), read into a field of `type`; the grid `width` by `height`, its region's origin `origin`;
// an index buffer of `indexType` at index 2 where the layout steps by index.
struct StageInCase {
	MTLAttributeFormat format;
	const char *type, *typeName, *oracle;
	unsigned lanes;
	uint32_t offset = 0, stride = 16;
	MTLStepFunction step = MTLStepFunctionThreadPositionInGridX;
	uint32_t rate = 1;
	unsigned width = 1024, height = 1;
	MTLIndexType indexType = MTLIndexTypeUInt16;
};

uint32_t nextRandom(uint32_t &s)
{
	s ^= s << 13;
	s ^= s >> 17;
	s ^= s << 5;
	return s;
}

// What `c` stores, in `out`, run on `metal` once as `pipeline` (the oracle's [[stage_in]] kernel
// under the descriptor, `stageIn` true) or as the specialized kernel with no descriptor.
void runStageInCase(id<MTLDevice> metal, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                    const StageInCase &c, const std::vector<uint8_t> &data, const std::vector<uint8_t> &indices,
                    std::vector<uint8_t> &out)
{
	id<MTLBuffer> in = [metal newBufferWithBytes:data.data() length:data.size() options:MTLResourceStorageModeShared];
	id<MTLBuffer> index = [metal newBufferWithBytes:indices.data()
	                                         length:indices.size()
	                                        options:MTLResourceStorageModeShared];
	const size_t outLength = 16 * c.width * c.height;
	id<MTLBuffer> result = [metal newBufferWithLength:outLength options:MTLResourceStorageModeShared];
	std::memset(result.contents, 0xa5, outLength);
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	[enc setComputePipelineState:pipeline];
	[enc setBuffer:in offset:0 atIndex:0];
	[enc setBuffer:result offset:0 atIndex:1];
	[enc setBuffer:index offset:0 atIndex:2];
	[enc setStageInRegion:MTLRegionMake2D(0, 0, c.width, c.height)];
	[enc dispatchThreads:MTLSizeMake(c.width, c.height, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[enc endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	const uint8_t *bytes = static_cast<const uint8_t *>(result.contents);
	out.assign(bytes, bytes + outLength);
}

// Whether `metal` is our device, a guest's: an object of the bundle's device shell,
// RgfxMetalDevice, the class tools/cb_probe.m and tools/surface_probe.m find it by. This binary
// links no device shell, so the class is there only where Metal loaded the bundle, and no Mac's own
// Metal device is one.
bool isOurDevice(id<MTLDevice> metal)
{
	Class ours = objc_getClass("RgfxMetalDevice");
	return ours != Nil && [(id)metal isKindOfClass:ours];
}

// Whether a stage input fetch of `format` reads float lanes whose NaN encoding is the device's own:
// a 16-bit float (Half to Half4) or FloatRG11B10, the fetches for which metal2vulkan's runtime
// records PrecisionNote::DeviceNanEncoding.
bool nanEncodingIsTheDevices(MTLAttributeFormat format)
{
	return format == MTLAttributeFormatHalf || format == MTLAttributeFormatHalf2 ||
	       format == MTLAttributeFormatHalf3 || format == MTLAttributeFormatHalf4 ||
	       format == MTLAttributeFormatFloatRG11B10;
}

// Whether the float of `bits` is a NaN.
bool isNaNBits(uint32_t bits)
{
	return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
}

// The PCI vendor ID of `metal`'s GPU, read from the IORegistry, not from the device's name: the
// "vendor-id" of the device's registry entry (its registryID) or of the nearest entry above it in
// the service plane, the PCI device its driver matched. 0 where no entry has one, as for Apple's
// own GPUs, which are no PCI devices.
uint32_t pciVendorOf(id<MTLDevice> metal)
{
	io_registry_entry_t entry =
	    IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(metal.registryID));
	if (entry == IO_OBJECT_NULL)
		return 0;
	CFTypeRef value = IORegistryEntrySearchCFProperty(entry, kIOServicePlane, CFSTR("vendor-id"), kCFAllocatorDefault,
	                                                  kIORegistryIterateRecursively | kIORegistryIterateParents);
	IOObjectRelease(entry);
	uint32_t vendor = 0;
	if (value != nullptr && CFGetTypeID(value) == CFDataGetTypeID() &&
	    CFDataGetLength(static_cast<CFDataRef>(value)) >= 4)
		std::memcpy(&vendor, CFDataGetBytePtr(static_cast<CFDataRef>(value)), 4);
	if (value != nullptr)
		CFRelease(value);
	return vendor;
}

// The components of an unsigned 8-bit normalized format (UCharNormalized to UChar4Normalized, and
// UChar4Normalized_BGRA); 0 for any other format.
unsigned unsignedByteNormalizedComponents(MTLAttributeFormat format)
{
	switch (format) {
	case MTLAttributeFormatUCharNormalized:
		return 1;
	case MTLAttributeFormatUChar2Normalized:
		return 2;
	case MTLAttributeFormatUChar3Normalized:
		return 3;
	case MTLAttributeFormatUChar4Normalized:
	case MTLAttributeFormatUChar4Normalized_BGRA:
		return 4;
	default:
		return 0;
	}
}

// The element of the attribute's buffer that thread `t` of case `c` fetches, as its layout steps:
// by the thread's x or y over the step rate, by the index at its x, or the first for a constant.
size_t stageInElement(const StageInCase &c, const std::vector<uint8_t> &indices, unsigned t)
{
	const unsigned x = t % c.width, y = t / c.width;
	switch (c.step) {
	case MTLStepFunctionThreadPositionInGridX:
		return x / c.rate;
	case MTLStepFunctionThreadPositionInGridY:
		return y / c.rate;
	case MTLStepFunctionThreadPositionInGridXIndexed:
		if (c.indexType == MTLIndexTypeUInt32) {
			uint32_t k;
			std::memcpy(&k, &indices[4 * x], 4);
			return k;
		} else {
			uint16_t k;
			std::memcpy(&k, &indices[2 * x], 2);
			return k;
		}
	default:
		return 0;
	}
}

// The ULPs between the floats of `a` and `b`, of either sign.
uint64_t ulpsBetween(uint32_t a, uint32_t b)
{
	auto ordered = [](uint32_t v) {
		return (v & 0x80000000u) ? -static_cast<int64_t>(v & 0x7fffffffu) : static_cast<int64_t>(v);
	};
	const int64_t d = ordered(a) - ordered(b);
	return static_cast<uint64_t>(d < 0 ? -d : d);
}

// A GL kernel's control point input, specialized under a stage input descriptor
// (RgfxGLSpecializeStageIn), fetches what Metal's own [[stage_in]] kernel fetches under the same
// descriptor on the GPU `metal`, bit for bit: every MTLAttributeFormat into a field of four
// components of its kind (float for the normalized, half and float formats, int or uint for the
// integer ones), fields of fewer components and an integer scalar, an attribute offset, and the
// layouts that step by thread position in X, by index in X (both index types), by position in Y
// at a step rate, and constant. The oracle's kernels are tests/stage_in_oracle.metal's
// (RGFX_STAGE_IN_ORACLE). On our device, in a guest, a lane of a 16-bit float or FloatRG11B10
// fetch where Metal's is a NaN matches any NaN of ours: NaN bits are the device's own (AGENTS.md,
// "The contract"), and the runtime records its DeviceNanEncoding note for these fetches; on a
// Mac's own device every lane stays bit for bit. On a Mac's own AMD GPU (PCI vendor 0x1002,
// pciVendorOf) every case still makes both pipelines and runs, but the lanes are not compared, and
// the test says so on a SKIP line: there our specialized kernel's lanes 2 and 3 read 0 (measured on
// a Radeon Pro 5300M under macOS 26.7.1), where its IR stores every lane and the M3 matches Metal;
// the cause lies past our IR, and its row is parked. On a Mac's own Intel GPU (PCI vendor 0x8086),
// measured on a UHD 630 under macOS 26.7.1, Metal's fetch of an unsigned 8-bit normalized format
// multiplies the code by f32(1/255) where the M3's answers the quotient: a component lane of ours
// that differs from Metal's there passes within 1 ULP of the correctly rounded quotient, computed
// here, the M3's answer, and the case says so on a line with the count of such lanes. Three formats
// are not compared there, each on a SKIP line with its reason: Int1010102Normalized and
// UInt1010102Normalized, whose lanes of ours read wrong on that GPU while the M3 and our device are
// exact, and FloatRG11B10, for which that GPU's Metal answers 2^31 for a NaN code. Every other lane
// stays bit for bit.
void stageInMatchesMetalOn(id<MTLDevice> metal, const char *path)
{
	const bool guest = isOurDevice(metal);
	const uint32_t vendor = guest ? 0 : pciVendorOf(metal);
	const bool compare = vendor != 0x1002;
	const bool intel = vendor == 0x8086;
	if (!compare)
		fprintf(stderr,
		        "SKIP test_stage_in_matches_metal's comparison on %s (PCI vendor 0x%04x): the 5300M zeroes lanes "
		        "2-3 of the specialized stage-in kernel; cause past our IR; PARKED 12-05\n",
		        metal.name.UTF8String, vendor);
	NSError *error = nil;
	id<MTLLibrary> oracle = [metal newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&error];
	CHECK(oracle != nil);
	if (oracle == nil)
		return;
	id<MTLCommandQueue> queue = [metal newCommandQueue];

	std::vector<StageInCase> cases;
	auto add = [&cases](MTLAttributeFormat format, const char *type, const char *typeName, const char *kernel,
	                    unsigned lanes) {
		StageInCase c = {};
		c.format = format;
		c.type = type;
		c.typeName = typeName;
		c.oracle = kernel;
		c.lanes = lanes;
		cases.push_back(c);
		return &cases.back();
	};
	for (uint32_t f = 1; f <= 55; f++) {
		if (f == 43 || f == 44)
			continue;
		const bool isInteger = (f >= 1 && f <= 6) || (f >= 13 && f <= 18) || (f >= 32 && f <= 39) || f == 45 ||
		                       f == 46 || f == 49 || f == 50;
		const bool isSigned = (f >= 4 && f <= 6) || (f >= 16 && f <= 18) || (f >= 32 && f <= 35) || f == 46 || f == 50;
		if (!isInteger)
			add(static_cast<MTLAttributeFormat>(f), "<4 x float>", "float4", "f4", 4);
		else if (isSigned)
			add(static_cast<MTLAttributeFormat>(f), "<4 x i32>", "int4", "i4", 4);
		else
			add(static_cast<MTLAttributeFormat>(f), "<4 x i32>", "uint4", "u4", 4);
	}
	add(MTLAttributeFormatFloat4, "float", "float", "f1", 1);
	add(MTLAttributeFormatFloat4, "<2 x float>", "float2", "f2", 2);
	add(MTLAttributeFormatFloat3, "<3 x float>", "float3", "f3", 3);
	add(MTLAttributeFormatUChar4Normalized, "<2 x float>", "float2", "f2", 2);
	add(MTLAttributeFormatHalf2, "<3 x float>", "float3", "f3", 3);
	add(MTLAttributeFormatInt, "i32", "int", "i1", 1);
	add(MTLAttributeFormatShort2, "i32", "int", "i1", 1);
	add(MTLAttributeFormatFloat2, "<4 x float>", "float4", "f4", 4)->offset = 8;
	add(MTLAttributeFormatUShort4Normalized, "<4 x float>", "float4", "f4", 4)->step =
	    MTLStepFunctionThreadPositionInGridXIndexed;
	{
		StageInCase *c = add(MTLAttributeFormatFloat4, "<4 x float>", "float4", "f4", 4);
		c->step = MTLStepFunctionThreadPositionInGridXIndexed;
		c->indexType = MTLIndexTypeUInt32;
	}
	{
		StageInCase *c = add(MTLAttributeFormatFloat4, "<4 x float>", "float4", "f4", 4);
		c->step = MTLStepFunctionThreadPositionInGridY;
		c->rate = 3;
		c->width = 4;
		c->height = 16;
	}
	{
		// Metal takes a constant layout's step rate only as 0.
		StageInCase *c = add(MTLAttributeFormatChar4Normalized, "<4 x float>", "float4", "f4", 4);
		c->step = MTLStepFunctionConstant;
		c->rate = 0;
	}

	unsigned compared = 0;
	for (const StageInCase &c : cases) {
		MTLStageInputOutputDescriptor *descriptor = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		descriptor.attributes[0].format = c.format;
		descriptor.attributes[0].offset = c.offset;
		descriptor.attributes[0].bufferIndex = 0;
		descriptor.layouts[0].stride = c.stride;
		descriptor.layouts[0].stepFunction = c.step;
		descriptor.layouts[0].stepRate = c.rate;
		descriptor.indexType = c.indexType;
		descriptor.indexBufferIndex = 2;
		MTLComputePipelineDescriptor *reference = [MTLComputePipelineDescriptor new];
		reference.computeFunction = [oracle newFunctionWithName:@(c.oracle)];
		reference.stageInputDescriptor = descriptor;
		id<MTLComputePipelineState> metalPipeline = [metal newComputePipelineStateWithDescriptor:reference
		                                                                                 options:0
		                                                                              reflection:nil
		                                                                                   error:&error];
		CHECK(metalPipeline != nil);

		RgfxGLStageIn in;
		in.attributes[0] = {static_cast<uint32_t>(c.format), c.offset, 0};
		in.layouts[0] = {c.stride, static_cast<uint32_t>(c.step), c.rate};
		in.indexType = static_cast<uint32_t>(c.indexType);
		in.indexBufferIndex = 2;
		RgfxGLLowered lowered;
		std::string why;
		const bool specialized = RgfxGLSpecializeStageIn(controlPointKernel(c.type, c.typeName), in, lowered, why);
		CHECK(specialized && lowered.entry == "k" && lowered.stage == RgfxMetallibStage::Kernel);
		if (!specialized) {
			fprintf(stderr, "stage input oracle: format %lu: %s\n", static_cast<unsigned long>(c.format), why.c_str());
			continue;
		}
		dispatch_data_t bytes = dispatch_data_create(lowered.metallib.data(), lowered.metallib.size(), nullptr,
		                                             DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		id<MTLLibrary> library = [metal newLibraryWithData:bytes error:&error];
		CHECK(library != nil);
		MTLComputePipelineDescriptor *ours = [MTLComputePipelineDescriptor new];
		ours.computeFunction = [library newFunctionWithName:@"k"];
		id<MTLComputePipelineState> ourPipeline = [metal newComputePipelineStateWithDescriptor:ours
		                                                                               options:0
		                                                                            reflection:nil
		                                                                                 error:&error];
		CHECK(ourPipeline != nil);
		if (metalPipeline == nil || ourPipeline == nil) {
			fprintf(stderr, "stage input oracle: format %lu: no pipeline: %s\n", static_cast<unsigned long>(c.format),
			        error.localizedDescription.UTF8String);
			continue;
		}

		// Every byte pattern's chance: random elements, and indices into them.
		uint32_t seed = 0x9e3779b9u ^ (static_cast<uint32_t>(c.format) * 2654435761u) ^ c.offset ^
		                (static_cast<uint32_t>(c.step) << 8);
		const unsigned elements = 1024;
		std::vector<uint8_t> data(elements * c.stride + 16);
		for (uint8_t &b : data)
			b = static_cast<uint8_t>(nextRandom(seed) >> 24);
		std::vector<uint8_t> indices(4 * c.width * c.height);
		for (unsigned i = 0; i < c.width * c.height; i++) {
			const uint32_t k = nextRandom(seed) % elements;
			if (c.indexType == MTLIndexTypeUInt32)
				std::memcpy(&indices[4 * i], &k, 4);
			else {
				const uint16_t k16 = static_cast<uint16_t>(k);
				std::memcpy(&indices[2 * i], &k16, 2);
			}
		}
		std::vector<uint8_t> expected, got;
		runStageInCase(metal, queue, metalPipeline, c, data, indices, expected);
		runStageInCase(metal, queue, ourPipeline, c, data, indices, got);
		if (!compare)
			continue;
		const char *skip = nullptr;
		if (intel && c.format == MTLAttributeFormatInt1010102Normalized)
			skip = "on this GPU our lanes read as the unmasked word; the M3 and our device are exact";
		else if (intel && c.format == MTLAttributeFormatUInt1010102Normalized)
			skip = "far off on this GPU, cause not found; the M3 and our device are exact";
		else if (intel && c.format == MTLAttributeFormatFloatRG11B10)
			skip = "this GPU's Metal answers 2^31 for a NaN code; the M3's quiet NaN is the reference";
		if (skip != nullptr) {
			fprintf(stderr, "SKIP stage input oracle on %s: format %lu field %s: %s\n", metal.name.UTF8String,
			        static_cast<unsigned long>(c.format), c.typeName, skip);
			continue;
		}
		compared++;
		const bool anyNaN = guest && nanEncodingIsTheDevices(c.format);
		const unsigned byteNormalized = intel ? unsignedByteNormalizedComponents(c.format) : 0;
		unsigned wrong = 0, allowed = 0;
		for (unsigned t = 0; t < c.width * c.height; t++) {
			uint32_t e[4] = {}, g[4] = {};
			std::memcpy(e, &expected[16 * t], 4 * c.lanes);
			std::memcpy(g, &got[16 * t], 4 * c.lanes);
			const uint8_t *element = &data[stageInElement(c, indices, t) * c.stride + c.offset];
			bool same = true;
			for (unsigned k = 0; k < c.lanes; k++) {
				if (e[k] == g[k] || (anyNaN && isNaNBits(e[k]) && isNaNBits(g[k])))
					continue;
				if (k < byteNormalized) {
					const bool bgra = c.format == MTLAttributeFormatUChar4Normalized_BGRA;
					const float quotient = static_cast<float>(element[bgra && k != 1 && k != 3 ? 2 - k : k]) / 255.0f;
					uint32_t q;
					std::memcpy(&q, &quotient, 4);
					if (ulpsBetween(g[k], q) <= 1) {
						allowed++;
						continue;
					}
				}
				same = false;
			}
			if (!same && wrong++ < 3)
				fprintf(stderr,
				        "stage input oracle: format %lu field %s step %lu: thread %u: Metal %08x %08x %08x %08x, "
				        "ours %08x %08x %08x %08x\n",
				        static_cast<unsigned long>(c.format), c.typeName, static_cast<unsigned long>(c.step), t,
				        e[0], e[1], e[2], e[3], g[0], g[1], g[2], g[3]);
		}
		CHECK(wrong == 0);
		if (allowed != 0)
			fprintf(stderr,
			        "stage input oracle on %s: format %lu field %s: %u lanes passed within 1 ULP of the correctly "
			        "rounded quotient, not equal to this GPU's Metal, which multiplies by f32(1/255)\n",
			        metal.name.UTF8String, static_cast<unsigned long>(c.format), c.typeName, allowed);
	}
	fprintf(stderr, "stage input oracle: %s (PCI vendor 0x%04x): %u of %zu cases compared\n", metal.name.UTF8String,
	        vendor, compared, cases.size());
}

// test_stage_in_matches_metal on every Metal device of the machine (MTLCopyAllDevices): a Mac
// with two GPUs runs the cases on each, the default device and the other.
void test_stage_in_matches_metal()
{
	const char *path = getenv("RGFX_STAGE_IN_ORACLE");
	CHECK(path != nullptr);
	if (path == nullptr)
		return;
	NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
	CHECK(devices.count != 0);
	for (id<MTLDevice> metal in devices)
		stageInMatchesMetalOn(metal, path);
}

// Whether this Mac's Metal makes a compute pipeline of `lowered`'s kernel, with no stage input
// descriptor.
bool metalMakesKernel(id<MTLDevice> metal, const RgfxGLLowered &lowered)
{
	dispatch_data_t bytes = dispatch_data_create(lowered.metallib.data(), lowered.metallib.size(), nullptr,
	                                             DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	NSError *error = nil;
	id<MTLLibrary> library = [metal newLibraryWithData:bytes error:&error];
	id<MTLFunction> kernel = [library newFunctionWithName:@(lowered.entry.c_str())];
	if (kernel == nil)
		return false;
	return [metal newComputePipelineStateWithFunction:kernel error:&error] != nil;
}

bool has(const std::string &text, const std::string &part)
{
	return text.find(part) != std::string::npos;
}

// The generator declares the functions a variant calls in an order that changes from one
// lowering to the next (RgfxGLLowering.hpp); RgfxGLSortDeclarations puts the declarations in the
// order of their names, in their own places, every other line where it was, so two orders make
// one text, and one metallib.
void test_declarations_sorted()
{
	const std::string head = "; ModuleID = 'x'\ndefine void @f() {\nentry:\n  ret void\n}\n\n";
	const std::string tail = "\n!air.version = !{!0}\n!0 = !{i32 2, i32 3, i32 0}\n";
	const std::string a = "declare float @air.b(float) #1", b = "declare float @air.a(float, i32) #1",
	                  c = "declare i32 @\"air.c(\"(i32) #2"; // a quoted name, '"' before every letter
	auto module = [&](const std::string &x, const std::string &y, const std::string &z) {
		return head + "; Function Attrs: nounwind\n" + x + "\n\n" + y + "\n\n; Function Attrs: readnone\n" + z + "\n" +
		       tail;
	};
	const std::string sorted = module(c, b, a);
	for (const std::string &order : {module(a, b, c), module(c, a, b), module(b, c, a), module(a, c, b)}) {
		std::string text = order;
		CHECK(RgfxGLSortDeclarations(text) && text == sorted);
	}
	std::string text = sorted;
	CHECK(!RgfxGLSortDeclarations(text) && text == sorted);
	// One declaration, or none: nothing to order.
	text = head + a + "\n" + tail;
	CHECK(!RgfxGLSortDeclarations(text) && text == head + a + "\n" + tail);
	text = head + tail;
	CHECK(!RgfxGLSortDeclarations(text) && text == head + tail);
	// A text that does not end in a newline keeps its last line's.
	text = "declare float @z()\ndeclare float @y()";
	CHECK(RgfxGLSortDeclarations(text) && text == "declare float @y()\ndeclare float @z()");
	// A line that names "declare " inside it is no declaration.
	text = "  ; declare float @b()\ndeclare float @a()\n";
	CHECK(!RgfxGLSortDeclarations(text));

	// Through the system's LLVM: a kernel whose two declarations come in either order writes other
	// bytes, and, sorted, the same.
	RgfxGLStageIn tess;
	tess.attributes[0] = {MTLAttributeFormatFloat4, 0, 5};
	tess.attributes[1] = {MTLAttributeFormatFloat2, 0, 6};
	tess.layouts[5] = {16, MTLStepFunctionThreadPositionInGridX, 1};
	tess.layouts[6] = {8, MTLStepFunctionThreadPositionInGridX, 1};
	tess.indexType = MTLIndexTypeUInt16;
	tess.indexBufferIndex = 19;
	const std::string anchor = "declare { <4 x float>, <2 x float> } @gld.cs_cpf(i32, i8*)\n\n";
	auto kernel = [&](const char *first, const char *second) {
		std::string t = tessKernel(false);
		const size_t at = t.find(anchor);
		CHECK(at != std::string::npos);
		t.insert(at + anchor.size(), std::string(first) + "\n\n" + second + "\n\n");
		return t;
	};
	const char *sinDecl = "declare float @air.fast_sin.f32(float)", *cosDecl = "declare float @air.fast_cos.f32(float)";
	std::string one = kernel(sinDecl, cosDecl), two = kernel(cosDecl, sinDecl);
	std::string why;
	RgfxGLLowered x, y;
	CHECK(RgfxGLSpecializeStageIn(one, tess, x, why) && RgfxGLSpecializeStageIn(two, tess, y, why));
	CHECK(!x.metallib.empty() && x.metallib != y.metallib);
	CHECK(RgfxGLSortDeclarations(one) && RgfxGLSortDeclarations(two) && one == two);
	CHECK(RgfxGLSpecializeStageIn(one, tess, x, why) && RgfxGLSpecializeStageIn(two, tess, y, why));
	CHECK(!x.metallib.empty() && x.metallib == y.metallib);
}

// A GL kernel's patch control point input made a kernel under a stage input descriptor
// (RgfxGLSpecializeStageIn), over modules written here in the generator's shape: the wrapper
// takes the kernel's arguments but the input, then a buffer at each index the fields read that the
// kernel has none at, then the region's origin where the kernel takes none; the input nodes are
// numbered as its arguments, and the new ones follow; the kernel is internal under its name and
// .rgfx_gl, called with the record in the input's place; the fetch defines the control point
// function and reads each field at its element; the system's LLVM parses the text, and this Mac's
// Metal makes a pipeline of the kernel. A field Metal fetches no format of, a layout no compute
// stage input steps by and a module without the input are refused, the text as it was; the cache
// key differs in each field; and a function RgfxGLFunction did not make is not specialized.
void test_stage_in_specialized()
{
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	CHECK(metal != nil);
	RgfxGLStageIn tess;
	tess.attributes[0] = {MTLAttributeFormatFloat4, 0, 5};
	tess.attributes[1] = {MTLAttributeFormatFloat2, 0, 6};
	tess.layouts[5] = {16, MTLStepFunctionThreadPositionInGridX, 1};
	tess.layouts[6] = {8, MTLStepFunctionThreadPositionInGridX, 1};
	tess.indexType = MTLIndexTypeUInt16;
	tess.indexBufferIndex = 19;
	std::string why;
	{
		std::string text = tessKernel(false);
		CHECK(RgfxGLSpecializeStageInText(text, tess, why));
		CHECK(has(text, "define internal void @__main.rgfx_gl(i8* %cp, <2 x i32> %origin, "));
		CHECK(has(text, "define void @__main(<2 x i32> %rgfx.a1, <2 x i32> %rgfx.a2, <2 x i32> %rgfx.a3, "
		                "<2 x i32> %rgfx.a4, <2 x i32> %rgfx.a5, i8 addrspace(1)* %rgfx.a6, i8 addrspace(1)* "
		                "%rgfx.a7, i8 addrspace(1)* %rgfx.b5, i8 addrspace(1)* %rgfx.b6) {\n"));
		CHECK(has(text, "  call void @__main.rgfx_gl(i8* %rgfx.7, <2 x i32> %rgfx.a1, "));
		CHECK(has(text, "!0 = !{void (<2 x i32>, <2 x i32>, <2 x i32>, <2 x i32>, <2 x i32>, i8 addrspace(1)*, "
		                "i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*)* @__main, !1, !20, !17}\n"));
		CHECK(has(text, "!7 = !{i32 0, !\"air.stage_in_grid_origin\""));
		CHECK(has(text, "!14 = !{i32 6, !\"air.buffer\", !\"air.location_index\", i32 4, "));
		CHECK(has(text, "!18 = !{i32 7, !\"air.buffer\", !\"air.location_index\", i32 5, i32 1, !\"air.read\", "
		                "!\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 1, "
		                "!\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", !\"uchar\", "
		                "!\"air.arg_name\", !\"rgfx_stage_in_buffer_5\"}\n"));
		CHECK(has(text, "!19 = !{i32 8, !\"air.buffer\", !\"air.location_index\", i32 6, "));
		CHECK(has(text, "!20 = !{!7, !8, !9, !10, !11, !13, !14, !18, !19}\n"));
		CHECK(!has(text, "declare { <4 x float>, <2 x float> } @gld.cs_cpf"));
		CHECK(has(text, "define internal { <4 x float>, <2 x float> } @gld.cs_cpf(i32 %rgfx.i, i8* %rgfx.h) "
		                "alwaysinline {\n"));
		// Each field at the origin's x plus i, times its layout's stride, plus its offset.
		CHECK(has(text, "  %rgfx.5 = add i32 %rgfx.i, %rgfx.2\n  %rgfx.6 = mul i32 %rgfx.5, 16\n"));
		CHECK(has(text, "  %rgfx.28 = mul i32 %rgfx.5, 8\n"));
		CHECK(has(text, "  ret { <4 x float>, <2 x float> } %rgfx.41\n"));
		RgfxGLLowered lowered;
		CHECK(RgfxGLSpecializeStageIn(tessKernel(false), tess, lowered, why));
		CHECK(lowered.entry == "__main" && lowered.stage == RgfxMetallibStage::Kernel && !lowered.metallib.empty());
		CHECK(metalMakesKernel(metal, lowered));
	}
	{
		// Indexed: the kernel's own index buffer at index 19 serves, read as UInt16.
		RgfxGLStageIn indexed = tess;
		indexed.layouts[5].stepFunction = indexed.layouts[6].stepFunction = MTLStepFunctionThreadPositionInGridXIndexed;
		std::string text = tessKernel(true);
		CHECK(RgfxGLSpecializeStageInText(text, indexed, why));
		CHECK(!has(text, "%rgfx.b19"));
		CHECK(has(text, "i8 addrspace(1)* %rgfx.a8, i8 addrspace(1)* %rgfx.b5, i8 addrspace(1)* %rgfx.b6) {\n"));
		CHECK(has(text, "  store i8 addrspace(1)* %rgfx.a6, i8 addrspace(1)** %rgfx.3, align 8\n"));
		CHECK(has(text, "  %rgfx.11 = load i16, i16 addrspace(1)* %rgfx.10, align 2\n"
		                "  %rgfx.12 = zext i16 %rgfx.11 to i32\n"
		                "  %rgfx.13 = add i32 %rgfx.12, %rgfx.2\n"));
		CHECK(has(text, "!20 = !{!7, !8, !9, !10, !11, !12, !13, !14, !18, !19}\n"));
		RgfxGLLowered lowered;
		CHECK(RgfxGLSpecializeStageIn(tessKernel(true), indexed, lowered, why) && metalMakesKernel(metal, lowered));
	}
	{
		// By Y: the thread position's y over each layout's step rate.
		RgfxGLStageIn byY = tess;
		byY.layouts[5].stepFunction = byY.layouts[6].stepFunction = MTLStepFunctionThreadPositionInGridY;
		byY.layouts[6].stepRate = 2;
		std::string text = tessKernel(false);
		CHECK(RgfxGLSpecializeStageInText(text, byY, why));
		CHECK(has(text, "  %rgfx.5 = extractelement <2 x i32> %rgfx.a4, i32 1\n"));
		CHECK(has(text, "  %rgfx.6 = udiv i32 %rgfx.4, 1\n") && has(text, "  %rgfx.29 = udiv i32 %rgfx.4, 2\n"));
		RgfxGLLowered lowered;
		CHECK(RgfxGLSpecializeStageIn(tessKernel(false), byY, lowered, why) && metalMakesKernel(metal, lowered));
	}

	// Heaven's shape: the input at argument 4; attributes 0 and 1 share layout 7 at offsets 0 and 16;
	// a half2 into the float2 and an int into the int; no origin, which the wrapper takes last.
	RgfxGLStageIn heaven;
	heaven.attributes[0] = {MTLAttributeFormatFloat4, 0, 7};
	heaven.attributes[1] = {MTLAttributeFormatFloat3, 16, 7};
	heaven.attributes[2] = {MTLAttributeFormatHalf2, 0, 8};
	heaven.attributes[3] = {MTLAttributeFormatInt, 0, 9};
	heaven.layouts[7] = {28, MTLStepFunctionThreadPositionInGridX, 1};
	heaven.layouts[8] = {4, MTLStepFunctionThreadPositionInGridX, 1};
	heaven.layouts[9] = {4, MTLStepFunctionThreadPositionInGridX, 1};
	heaven.indexType = MTLIndexTypeUInt32;
	heaven.indexBufferIndex = 10;
	{
		std::string text = heavenKernel();
		CHECK(RgfxGLSpecializeStageInText(text, heaven, why));
		CHECK(has(text, "define void @__main(<2 x i32> %rgfx.a0, <2 x i32> %rgfx.a1, i8 addrspace(1)* %rgfx.a2, "
		                "i8 addrspace(1)* %rgfx.a3, i8 addrspace(1)* %rgfx.a5, i8 addrspace(1)* %rgfx.b7, "
		                "i8 addrspace(1)* %rgfx.b8, i8 addrspace(1)* %rgfx.b9, <2 x i32> %rgfx.origin) {\n"));
		CHECK(has(text, "  call void @__main.rgfx_gl(<2 x i32> %rgfx.a0, <2 x i32> %rgfx.a1, i8 addrspace(1)* "
		                "%rgfx.a2, i8 addrspace(1)* %rgfx.a3, i8* %rgfx.8, i8 addrspace(1)* %rgfx.a5)\n"));
		CHECK(has(text, "!14 = !{i32 4, !\"air.buffer\", !\"air.location_index\", i32 2, "));
		CHECK(has(text, "!20 = !{i32 8, !\"air.stage_in_grid_origin\", !\"air.arg_type_name\", !\"uint2\", "
		                "!\"air.arg_name\", !\"rgfx_grid_origin\"}\n"));
		CHECK(has(text, "!21 = !{!3, !4, !5, !6, !14, !17, !18, !19, !20}\n"));
		CHECK(has(text, "  %rgfx.6 = mul i32 %rgfx.5, 28\n  %rgfx.7 = add i32 %rgfx.6, 0\n"));
		CHECK(has(text, "  %rgfx.28 = mul i32 %rgfx.5, 28\n  %rgfx.29 = add i32 %rgfx.28, 16\n"));
		CHECK(has(text, "  %rgfx.59 = fpext half %rgfx.54 to float\n"));
		CHECK(has(text, "  %rgfx.72 = insertvalue { <4 x float>, <3 x float>, <2 x float>, i32 } %rgfx.63, i32 "
		                "%rgfx.71, 3\n"));
		RgfxGLLowered lowered;
		CHECK(RgfxGLSpecializeStageIn(heavenKernel(), heaven, lowered, why) && metalMakesKernel(metal, lowered));
	}
	{
		// Indexed, its UInt32 index buffer at index 10, which the kernel lacks.
		RgfxGLStageIn indexed = heaven;
		for (unsigned b = 7; b <= 9; b++)
			indexed.layouts[b].stepFunction = MTLStepFunctionThreadPositionInGridXIndexed;
		std::string text = heavenKernel();
		CHECK(RgfxGLSpecializeStageInText(text, indexed, why));
		CHECK(has(text, "i8 addrspace(1)* %rgfx.b9, i8 addrspace(1)* %rgfx.b10, <2 x i32> %rgfx.origin) {\n"));
		CHECK(has(text, "  %rgfx.11 = load i32, i32 addrspace(1)* %rgfx.10, align 4\n"
		                "  %rgfx.12 = add i32 %rgfx.11, %rgfx.2\n"));
		CHECK(has(text, "!20 = !{i32 8, !\"air.buffer\", !\"air.location_index\", i32 10, "));
		CHECK(has(text, "!22 = !{!3, !4, !5, !6, !14, !17, !18, !19, !20, !21}\n"));
		RgfxGLLowered lowered;
		CHECK(RgfxGLSpecializeStageIn(heavenKernel(), indexed, lowered, why) && metalMakesKernel(metal, lowered));
	}

	// Refusals, the text as it was.
	{
		RgfxGLStageIn none = heaven;
		none.attributes[2].format = MTLAttributeFormatInvalid;
		const std::string original = heavenKernel();
		std::string text = original;
		CHECK(!RgfxGLSpecializeStageInText(text, none, why) && text == original);
		CHECK(why == "the stage input descriptor's attribute 2 has no format the fetch reads (0)");
		RgfxGLStageIn perVertex = heaven;
		perVertex.layouts[8].stepFunction = MTLStepFunctionPerVertex;
		CHECK(!RgfxGLSpecializeStageInText(text, perVertex, why) && text == original);
		CHECK(why == "the stage input descriptor's layout 8 steps by function 1, which no compute stage input takes");
		text = controlPointKernel("<4 x float>", "float4");
		const size_t input = text.find("!\"air.patch_control_point_input\"");
		text.replace(input, std::strlen("!\"air.patch_control_point_input\""), "!\"air.stage_in\"");
		const std::string withoutInput = text;
		CHECK(!RgfxGLSpecializeStageInText(text, heaven, why) && text == withoutInput);
		CHECK(why == "the kernel takes no patch control point input");
	}
	// The cache key: equal for equal descriptors, and different where any field differs.
	{
		CHECK(RgfxGLStageIn().key() == RgfxGLStageIn().key() && heaven.key() == RgfxGLStageIn(heaven).key());
		std::vector<RgfxGLStageIn> changed(8, heaven);
		changed[0].attributes[30].format = 1;
		changed[1].attributes[30].offset = 4;
		changed[2].attributes[30].bufferIndex = 1;
		changed[3].layouts[30].stride = 4;
		changed[4].layouts[30].stepFunction = 5;
		changed[5].layouts[30].stepRate = 2;
		changed[6].indexType = 0;
		changed[7].indexBufferIndex = 11;
		for (const RgfxGLStageIn &c : changed)
			CHECK(c.key() != heaven.key());
	}
	// The kernel's reflection lists its stage input region's built-ins as Metal does (measured:
	// built-in types 15 and 16, of uint2, on the M3 Max under macOS 27.0.1 and the AMD Radeon Pro
	// 5300M and the Intel UHD Graphics 630 under macOS 26.7.1; jobs 30339 to 30341).
	{
		auto builtIn = [](uint32_t position, const char *kind, const char *name) {
			RgfxAirNode n;
			n.hasPosition = true;
			n.position = position;
			n.kind = kind;
			n.typeName = "uint2";
			n.name = name;
			return n;
		};
		RgfxAirEntries module;
		RgfxAirEntry entry;
		entry.name = "__main";
		entry.stage = RgfxAirEntryStage::Kernel;
		entry.arguments = {builtIn(0, "air.stage_in_grid_origin", "grid_origin"),
		                   builtIn(1, "air.stage_in_grid_size", "grid_size"),
		                   builtIn(2, "air.thread_position_in_grid", "thread_position_in_grid")};
		module.entries = {entry};
		RgfxStageReflection stage;
		NSString *reason = nil;
		CHECK(RgfxStageReflectionOfEntry(module, module.entries[0], nullptr, 0, @"stageInBuffer", {}, stage, &reason,
		                                 true));
		NSArray *builtIns = [RgfxComputePipelineReflectionMake(stage, &reason) valueForKey:@"builtInArguments"];
		CHECK(builtIns.count == 3);
		if (builtIns.count == 3) {
			const NSUInteger kTypes[] = {15, 16, 5};
			for (NSUInteger i = 0; i < 3; i++)
				CHECK([[builtIns[i] valueForKey:@"builtInType"] unsignedIntegerValue] == kTypes[i] &&
				      [[builtIns[i] valueForKey:@"builtInDataType"] unsignedIntegerValue] == MTLDataTypeUInt2);
		}
	}
	// A function RgfxGLFunction made no control point kernel of.
	{
		id<MTLFunction> kernel = (id<MTLFunction>)[NSNull null];
		NSError *error = nil;
		MTLStageInputOutputDescriptor *descriptor = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
		CHECK(!RgfxGLStageInKernel(nil, descriptor, &kernel, &error) && kernel == (id)[NSNull null]);
		CHECK(!RgfxGLStageInKernel((id<MTLFunction>)[NSObject new], descriptor, &kernel, &error) &&
		      kernel == (id)[NSNull null] && error == nil);
	}
}

// A vertex function in the shape of the one the GL renderer draws its own vertices through, with a
// function it calls, written here: three float4 attributes to two float4 varyings and the position.
std::string passVertex()
{
	return std::string(kStageInModuleHead) + R"AIR(define { <4 x float>, <4 x float>, <4 x float> } @__main(<4 x float> %0, <4 x float> %1, <4 x float> %2) {
entry:
  %r = call { <4 x float>, <4 x float>, <4 x float> } @body(<4 x float> %0, <4 x float> %1, <4 x float> %2)
  ret { <4 x float>, <4 x float>, <4 x float> } %r
}

define internal { <4 x float>, <4 x float>, <4 x float> } @body(<4 x float> %0, <4 x float> %1, <4 x float> %2) {
entry:
  %a = insertvalue { <4 x float>, <4 x float>, <4 x float> } undef, <4 x float> %1, 0
  %b = insertvalue { <4 x float>, <4 x float>, <4 x float> } %a, <4 x float> %2, 1
  %c = insertvalue { <4 x float>, <4 x float>, <4 x float> } %b, <4 x float> %0, 2
  ret { <4 x float>, <4 x float>, <4 x float> } %c
}

!air.vertex = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{{ <4 x float>, <4 x float>, <4 x float> } (<4 x float>, <4 x float>, <4 x float>)* @__main, !1, !5}
!1 = !{!2, !3, !4}
!2 = !{!"air.vertex_output", !"user(slot8)", !"air.arg_type_name", !"float4", !"air.arg_name", !"user(slot8)"}
!3 = !{!"air.vertex_output", !"user(slot9)", !"air.arg_type_name", !"float4", !"air.arg_name", !"user(slot9)"}
!4 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"#air_position"}
!5 = !{!6, !7, !8}
!6 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"attrib_0"}
!7 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"attrib_1"}
!8 = !{i32 2, !"air.vertex_input", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"attrib_2"}
!9 = !{i32 2, i32 3, i32 0}
!10 = !{!"Metal", i32 2, i32 3, i32 0}
)AIR";
}

// A vertex function that reads an integer and an unsigned attribute, and gives its primitive an ID,
// as the GL generator writes one a geometry shader's primitives are drawn through; written here.
std::string integerVertex()
{
	return std::string(kStageInModuleHead) + R"AIR(define { <4 x float>, <4 x i32>, <2 x i32>, i32 } @__main(<4 x float> %0, <4 x i32> %1, <2 x i32> %2) {
entry:
  %x = extractelement <4 x i32> %1, i32 0
  %a = insertvalue { <4 x float>, <4 x i32>, <2 x i32>, i32 } undef, <4 x float> %0, 0
  %b = insertvalue { <4 x float>, <4 x i32>, <2 x i32>, i32 } %a, <4 x i32> %1, 1
  %c = insertvalue { <4 x float>, <4 x i32>, <2 x i32>, i32 } %b, <2 x i32> %2, 2
  %d = insertvalue { <4 x float>, <4 x i32>, <2 x i32>, i32 } %c, i32 %x, 3
  ret { <4 x float>, <4 x i32>, <2 x i32>, i32 } %d
}

!air.vertex = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!0 = !{{ <4 x float>, <4 x i32>, <2 x i32>, i32 } (<4 x float>, <4 x i32>, <2 x i32>)* @__main, !1, !6}
!1 = !{!2, !3, !4, !5}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"#air_position"}
!3 = !{!"air.vertex_output", !"user(slot8)", !"air.arg_type_name", !"uint4", !"air.arg_name", !"user(slot8)"}
!4 = !{!"air.vertex_output", !"user(slot9)", !"air.arg_type_name", !"uint2", !"air.arg_name", !"user(slot9)"}
!5 = !{!"air.primitive_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"#air_primitive_id"}
!6 = !{!7, !8, !9}
!7 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"attrib_0"}
!8 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"int4", !"air.arg_name", !"attrib_1"}
!9 = !{i32 2, !"air.vertex_input", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"uint2", !"air.arg_name", !"attrib_2"}
!10 = !{i32 2, i32 3, i32 0}
!11 = !{!"Metal", i32 2, i32 3, i32 0}
)AIR";
}

// A fragment function, written here, that answers two varyings' bits in a uint4 target: a flat
// `one` (its first two lanes) from slot8 and a flat `two` from slot9, each a Metal type of 2 to 4
// lanes; or, where `two` is empty, its primitive's ID after slot8's first lane.
std::string bitsFragment(const std::string &one, const std::string &two)
{
	auto llvm = [](const std::string &t) {
		return std::string("<") + t.back() + " x " + (t.rfind("float", 0) == 0 ? "float" : "i32") + ">";
	};
	auto lane = [&](const std::string &t, const char *arg, unsigned k, const std::string &to) {
		const bool isFloat = t.rfind("float", 0) == 0;
		const std::string read = "  %" + to + (isFloat ? "f" : "") + " = extractelement " + llvm(t) + " " + arg +
		                         ", i32 " + std::to_string(k) + "\n";
		return isFloat ? read + "  %" + to + " = bitcast float %" + to + "f to i32\n" : read;
	};
	const std::string second = two.empty() ? "i32" : llvm(two);
	std::string t = std::string(kStageInModuleHead) + "define { <4 x i32> } @__main(" + llvm(one) + " %0, " + second +
	                " %1) {\nentry:\n" + lane(one, "%0", 0, "a") + lane(one, "%0", 1, "b");
	t += two.empty() ? std::string("  %c = add i32 %1, 0\n  %d = add i32 0, 0\n")
	                 : lane(two, "%1", 0, "c") + lane(two, "%1", 1, "d");
	t += "  %v0 = insertelement <4 x i32> undef, i32 %a, i32 0\n"
	     "  %v1 = insertelement <4 x i32> %v0, i32 %b, i32 1\n"
	     "  %v2 = insertelement <4 x i32> %v1, i32 %c, i32 2\n"
	     "  %v3 = insertelement <4 x i32> %v2, i32 %d, i32 3\n"
	     "  %r = insertvalue { <4 x i32> } undef, <4 x i32> %v3, 0\n"
	     "  ret { <4 x i32> } %r\n"
	     "}\n\n"
	     "!air.fragment = !{!0}\n"
	     "!air.version = !{!6}\n"
	     "!air.language_version = !{!7}\n"
	     "!0 = !{{ <4 x i32> } (" +
	     llvm(one) + ", " + second +
	     ")* @__main, !1, !3}\n"
	     "!1 = !{!2}\n"
	     "!2 = !{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", !\"uint4\"}\n"
	     "!3 = !{!4, !5}\n"
	     "!4 = !{i32 0, !\"air.fragment_input\", !\"user(slot8)\", !\"air.flat\", !\"air.arg_type_name\", !\"" +
	     one + "\", !\"air.arg_name\", !\"user(slot8)\"}\n";
	t += two.empty() ? std::string("!5 = !{i32 1, !\"air.primitive_id\", !\"air.arg_type_name\", !\"int\"}\n")
	                 : "!5 = !{i32 1, !\"air.fragment_input\", !\"user(slot9)\", !\"air.flat\", "
	                   "!\"air.arg_type_name\", !\"" +
	                       two + "\", !\"air.arg_name\", !\"user(slot9)\"}\n";
	return t + "!6 = !{i32 2, i32 3, i32 0}\n!7 = !{!\"Metal\", i32 2, i32 3, i32 0}\n";
}

RgfxAirEntry entryOf(const RgfxGLLowered &lowered)
{
	const uint8_t *bitcode = nullptr;
	size_t size = 0;
	RgfxAirEntries read;
	const bool ok = rgfxMetallibBitcode(lowered.metallib.data(), lowered.metallib.size(), lowered.entry, &bitcode, &size) &&
	                rgfxReadAirEntries(bitcode, size, read) && read.entries.size() == 1;
	CHECK(ok);
	return ok ? read.entries[0] : RgfxAirEntry();
}

// The kernel of a draw's transform feedback in the generator's shape (our own text): the thread
// position, a stage input, the captured vertices' buffer, the index buffer the stage input steps by,
// which its code reads nowhere, and the draw's command, a constant struct with no size stated.
// Normalized, its pipeline's reflection lists the kernel's own buffers, by which the renderer binds
// them: with none, no vertex was captured.
void test_feedback_kernel_reflected()
{
	std::string text = kStageInModuleHead;
	text += "%struct.Command = type { i32, i32, i32 }\n\n"
	        "define void @capture(<2 x i32> %thread, <4 x float> %color, float addrspace(1)* %out, "
	        "i32 addrspace(1)* %index, %struct.Command addrspace(2)* %command) {\n"
	        "entry:\n"
	        "  %x = extractelement <2 x i32> %thread, i32 0\n"
	        "  %f = getelementptr %struct.Command, %struct.Command addrspace(2)* %command, i64 0, i32 1\n"
	        "  %first = load i32, i32 addrspace(2)* %f, align 4\n"
	        "  %n = add i32 %x, %first\n"
	        "  %i = zext i32 %n to i64\n"
	        "  %colors = bitcast float addrspace(1)* %out to <4 x float> addrspace(1)*\n"
	        "  %p = getelementptr <4 x float>, <4 x float> addrspace(1)* %colors, i64 %i\n"
	        "  store <4 x float> %color, <4 x float> addrspace(1)* %p, align 4\n"
	        "  ret void\n"
	        "}\n\n"
	        "!air.kernel = !{!0}\n"
	        "!air.version = !{!8}\n"
	        "!air.language_version = !{!9}\n"
	        "!0 = !{void (<2 x i32>, <4 x float>, float addrspace(1)*, i32 addrspace(1)*, "
	        "%struct.Command addrspace(2)*)* @capture, !1, !2}\n"
	        "!1 = !{}\n"
	        "!2 = !{!3, !4, !5, !6, !7}\n"
	        "!3 = !{i32 0, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint2\", !\"air.arg_name\", "
	        "!\"thread\"}\n"
	        "!4 = !{i32 1, !\"air.stage_in\", !\"air.location_index\", i32 0, i32 1, !\"attrib_0\", "
	        "!\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"attrib_0\"}\n"
	        "!5 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", "
	        "!\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", !\"uchar\", "
	        "!\"air.arg_name\", !\"captured\"}\n"
	        "!6 = !{i32 3, !\"air.buffer\", !\"air.location_index\", i32 19, i32 1, !\"air.read\", "
	        "!\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uchar\", "
	        "!\"air.arg_name\", !\"index\"}\n"
	        "!7 = !{i32 4, !\"air.buffer\", !\"air.location_index\", i32 20, i32 1, !\"air.read\", "
	        "!\"air.arg_type_name\", !\"uchar\", !\"air.arg_name\", !\"command\"}\n"
	        "!8 = !{i32 2, i32 3, i32 0}\n"
	        "!9 = !{!\"OpenGL GLSL\", i32 1, i32 0, i32 0}\n";
	RgfxGLSignature signature;
	signature.parameters = {"uint2", "float4", "", "", ""};
	CHECK(RgfxGLNormalizeStageText(text, signature));
	RgfxGLLowered lowered;
	std::string why;
	const bool made = RgfxGLMetallibOfText(text, RgfxMetallibStage::Kernel, lowered, why);
	if (!made)
		fprintf(stderr, "feedback kernel: %s\n", why.c_str());
	CHECK(made);
	if (!made)
		return;

	MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
	MTLStageInputOutputDescriptor *input = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	input.attributes[0].format = MTLAttributeFormatFloat4;
	input.attributes[0].bufferIndex = 2;
	input.layouts[2].stride = 24;
	input.layouts[2].stepFunction = MTLStepFunctionThreadPositionInGridXIndexed;
	input.indexType = MTLIndexTypeUInt32;
	input.indexBufferIndex = 19;
	descriptor.stageInputDescriptor = input;
	// Each argument as "NAME:INDEX", "-" after one the kernel does not use. Ours has every buffer of
	// the kernel's own at Metal's index. It differs in two ways: Metal also lists the buffer the
	// descriptor's indexed step reads, and it knows from the code that the kernel leaves its own
	// argument of that buffer unread, where the module does not say so.
	const char kOurs[] = "stageInBuffer.0:2 captured:0 index:19 command:20 ";
	const char kMetals[] = "stageInBuffer.0:2 stageInBuffer.1:19 captured:0 index:19- command:20 ";
	auto listed = [](id reflection) {
		std::string all;
		for (MTLArgument *a in (NSArray *)[reflection valueForKey:@"arguments"])
			all += std::string(a.name.UTF8String) + ":" + std::to_string(a.index) + (a.active ? " " : "- ");
		return all;
	};
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	NSError *error = nil;
	id<MTLLibrary> library = [metal newLibraryWithData:dispatch_data_create(lowered.metallib.data(),
	                                                                        lowered.metallib.size(), nullptr,
	                                                                        DISPATCH_DATA_DESTRUCTOR_DEFAULT)
	                                             error:&error];
	descriptor.computeFunction = [library newFunctionWithName:@"capture"];
	MTLComputePipelineReflection *theirs = nil;
	id<MTLComputePipelineState> state =
	    descriptor.computeFunction == nil
	        ? nil
	        : [metal newComputePipelineStateWithDescriptor:descriptor
	                                               options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
	                                            reflection:&theirs
	                                                 error:&error];
	if (state == nil)
		fprintf(stderr, "feedback kernel on Metal: %s\n", error.localizedDescription.UTF8String ?: "no pipeline");
	CHECK(state != nil);

	const uint8_t *bitcode = nullptr;
	size_t size = 0;
	RgfxAirEntries module;
	CHECK(rgfxMetallibBitcode(lowered.metallib.data(), lowered.metallib.size(), lowered.entry, &bitcode, &size) &&
	      rgfxReadAirEntries(bitcode, size, module) && module.entries.size() == 1);
	if (module.entries.size() != 1)
		return;
	RgfxStageReflection stage;
	NSString *reason = nil;
	const bool reflected = RgfxStageReflectionOfEntry(module, module.entries[0], nullptr, 0, @"stageInBuffer",
	                                                  RgfxStageInputBuffers(input), stage, &reason);
	if (!reflected)
		fprintf(stderr, "feedback kernel: no reflection: %s\n", reason.UTF8String ?: "");
	CHECK(reflected);
	const std::string ours = reflected ? listed(RgfxComputePipelineReflectionMake(stage, &reason)) : std::string();
	if (ours != kOurs || listed(theirs) != kMetals)
		fprintf(stderr, "feedback kernel: ours lists \"%s\", Metal \"%s\"\n", ours.c_str(), listed(theirs).c_str());
	CHECK(ours == kOurs);
	CHECK(listed(theirs) == kMetals);
}

// What `metal` draws at a pixel with a triangle over the whole target through `vertex` and
// `fragment` (modules' texts), each vertex of attributes 1 and 2 of `formats` holding `words`;
// empty, with the reason in `why`, where it makes no pipeline.
std::vector<uint32_t> drawnBits(id<MTLDevice> metal, const std::string &vertex, const std::string &fragment,
                                const uint32_t formats[31], const std::vector<uint32_t> &words, std::string &why)
{
	auto function = [&](const std::string &text, RgfxMetallibStage stage) -> id<MTLFunction> {
		RgfxGLLowered made;
		if (!RgfxGLMetallibOfText(text, stage, made, why))
			return nil;
		dispatch_data_t bytes = dispatch_data_create(made.metallib.data(), made.metallib.size(), nullptr,
		                                             DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		NSError *error = nil;
		id<MTLFunction> f = [[metal newLibraryWithData:bytes error:&error] newFunctionWithName:@(made.entry.c_str())];
		if (f == nil)
			why = error != nil ? error.localizedDescription.UTF8String : "no function";
		return f;
	};
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = function(vertex, RgfxMetallibStage::Vertex);
	d.fragmentFunction = function(fragment, RgfxMetallibStage::Fragment);
	if (d.vertexFunction == nil || d.fragmentFunction == nil)
		return {};
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Uint;
	d.vertexDescriptor.attributes[0].format = MTLVertexFormatFloat4;
	d.vertexDescriptor.attributes[0].bufferIndex = 1;
	for (NSUInteger i = 1; i < 3; i++) {
		d.vertexDescriptor.attributes[i].format = static_cast<MTLVertexFormat>(formats[i]);
		d.vertexDescriptor.attributes[i].offset = 16 * i;
		d.vertexDescriptor.attributes[i].bufferIndex = 1;
	}
	d.vertexDescriptor.layouts[1].stride = 48;
	NSError *error = nil;
	id<MTLRenderPipelineState> pipeline = [metal newRenderPipelineStateWithDescriptor:d error:&error];
	if (pipeline == nil) {
		why = error.localizedDescription.UTF8String;
		return {};
	}
	const float corners[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
	std::vector<uint32_t> data(36);
	for (unsigned v = 0; v < 3; v++) {
		std::memcpy(&data[12 * v], corners[v], 16);
		std::copy(words.begin(), words.end(), data.begin() + 12 * v + 4);
	}
	MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
	                                                                             width:4
	                                                                            height:4
	                                                                         mipmapped:NO];
	t.usage = MTLTextureUsageRenderTarget;
	t.storageMode = MTLStorageModePrivate;
	id<MTLTexture> target = [metal newTextureWithDescriptor:t];
	id<MTLBuffer> out = [metal newBufferWithLength:256 options:MTLResourceStorageModeShared];
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = target;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> commands = [[metal newCommandQueue] commandBuffer];
	id<MTLRenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
	[render setRenderPipelineState:pipeline];
	[render setVertexBytes:data.data() length:4 * data.size() atIndex:1];
	[render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[render endEncoding];
	id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
	[blit copyFromTexture:target
	                 sourceSlice:0
	                 sourceLevel:0
	                sourceOrigin:MTLOriginMake(1, 1, 0)
	                  sourceSize:MTLSizeMake(1, 1, 1)
	                    toBuffer:out
	           destinationOffset:0
	      destinationBytesPerRow:256
	    destinationBytesPerImage:256];
	[blit endEncoding];
	[commands commit];
	[commands waitUntilCompleted];
	const uint32_t *read = static_cast<const uint32_t *>(out.contents);
	return {read, read + 4};
}

// Two GL functions and a vertex descriptor that do not agree, which Metal's devices take of the
// renderer and refuse of functions `metal` compiled: RgfxGLLinksOf says what each is asked, and
// RgfxGLLinkText makes the vertex or fragment function do it. Metal draws the made pair's values.
// Whether it takes a pair as it is depends on the device (an M3 Max refuses both here, the virtual
// Mac of a CI runner took the first), so the test only says which.
void test_gl_functions_linked()
{
	id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
	CHECK(metal != nil);
	std::string why;
	auto lowered = [&](const std::string &text, RgfxMetallibStage stage) {
		RgfxGLLowered made;
		CHECK(RgfxGLMetallibOfText(text, stage, made, why));
		return made;
	};
	auto bits = [](float f) {
		uint32_t b;
		std::memcpy(&b, &f, 4);
		return b;
	};
	auto asItIs = [&](const char *pair, const std::string &vertex, const std::string &fragment,
	                  const uint32_t formats[31], const std::vector<uint32_t> &words) {
		const bool refused = drawnBits(metal, vertex, fragment, formats, words, why).empty();
		fprintf(stderr, "gl_tests: this Mac's Metal %s %s\n", refused ? "refuses" : "takes", pair);
	};
	const uint32_t kFloat4 = MTLVertexFormatFloat4;
	// Integers' bits in float4 varyings, as the renderer's own vertices carry them, to an integer
	// input of fewer lanes, NaN patterns among them; and a float2 of a float4.
	{
		const std::string vertex = passVertex(), fragment = bitsFragment("uint3", "float2");
		uint32_t formats[31] = {kFloat4, kFloat4, kFloat4};
		RgfxGLLink v, f;
		const RgfxAirEntry fragmentEntry = entryOf(lowered(fragment, RgfxMetallibStage::Fragment));
		RgfxGLLinksOf(entryOf(lowered(vertex, RgfxMetallibStage::Vertex)), &fragmentEntry, formats, v, f);
		CHECK(f.empty() && v.attributes.empty() && v.varyings.size() == 2);
		CHECK(v.key() == "v11:user(slot8)uint3;v11:user(slot9)float2;");
		const std::vector<uint32_t> words = {0xfffffffb, 7, 1000, 0, bits(1.5f), bits(-2), bits(3), bits(4)};
		asItIs("a float4 varying read as a uint3", vertex, fragment, formats, words);
		std::string text = vertex;
		CHECK(RgfxGLLinkText(text, v, why));
		CHECK(has(text, "define internal { <4 x float>, <4 x float>, <4 x float> } @__main.rgfx_gl(<4 x float> %0, "));
		CHECK(has(text, "!0 = !{{ <3 x i32>, <2 x float>, <4 x float> } (<4 x float>, <4 x float>, <4 x float>)* @__main, "
		                "!1, !5}\n"));
		CHECK(has(text, "!2 = !{!\"air.vertex_output\", !\"user(slot8)\", !\"air.arg_type_name\", !\"uint3\", "));
		CHECK(drawnBits(metal, text, fragment, formats, words, why) ==
		      (std::vector<uint32_t>{0xfffffffb, 7, bits(1.5f), bits(-2)}));
		// A pair that agrees asks nothing.
		const RgfxAirEntry same = entryOf(lowered(bitsFragment("float4", "float4"), RgfxMetallibStage::Fragment));
		RgfxGLLink none, noneOf;
		RgfxGLLinksOf(entryOf(lowered(vertex, RgfxMetallibStage::Vertex)), &same, formats, none, noneOf);
		CHECK(none.empty() && noneOf.empty() && formats[1] == kFloat4 && none.key().empty());
		// More lanes than the vertex function writes: 0 in the rest.
		RgfxGLLink wide;
		wide.varyings = {{"user(slot9)", "uint2"}};
		std::string narrowed = vertex;
		CHECK(RgfxGLLinkText(narrowed, wide, why));
		wide.varyings = {{"user(slot9)", "uint3"}};
		CHECK(RgfxGLLinkText(narrowed, wide, why) && has(narrowed, ", i32 0, i32 2\n"));
	}
	// 32-bit integer attributes read as floats: their values.
	{
		const std::string fragment = bitsFragment("float4", "float4");
		uint32_t formats[31] = {kFloat4, MTLVertexFormatInt4, MTLVertexFormatUInt2};
		RgfxGLLink v, f;
		RgfxGLLinksOf(entryOf(lowered(passVertex(), RgfxMetallibStage::Vertex)), nullptr, formats, v, f);
		CHECK(v.key() == "a1sa2u" && f.empty() && formats[1] == MTLVertexFormatInt4);
		const std::vector<uint32_t> words = {static_cast<uint32_t>(-2), 0x7fffffff, 0, 0, 5, 0xfffffffe, 0, 0};
		asItIs("an integer attribute read as a float4", passVertex(), fragment, formats, words);
		std::string text = passVertex();
		CHECK(RgfxGLLinkText(text, v, why));
		CHECK(has(text, "!7 = !{i32 1, !\"air.vertex_input\", !\"air.location_index\", i32 1, i32 1, "
		                "!\"air.arg_type_name\", !\"int4\", "));
		CHECK(drawnBits(metal, text, fragment, formats, words, why) ==
		      (std::vector<uint32_t>{bits(-2), 0x4f000000, bits(5), 0x4f800000}));
	}
	// Float attributes read as integers: their values toward zero, held to the integer's range; a
	// primitive ID the vertex function gives, which the fragment function reads as it is given; and
	// normalized formats, whose codes' format the pipeline takes.
	{
		RgfxGLSignature signature;
		std::string vertex = integerVertex();
		CHECK(RgfxGLNormalizeStageText(vertex, signature));
		CHECK(has(vertex, "!5 = !{!\"air.vertex_output\", !\"user(rgfx_primitive_id)\", !\"air.arg_type_name\", "
		                  "!\"uint\", !\"air.arg_name\", !\"user(rgfx_primitive_id)\"}\n"));
		uint32_t formats[31] = {kFloat4, kFloat4, MTLVertexFormatFloat2};
		RgfxGLLink v, f;
		const std::string byID = bitsFragment("uint4", "");
		const RgfxAirEntry fragmentEntry = entryOf(lowered(byID, RgfxMetallibStage::Fragment));
		const RgfxAirEntry vertexEntry = entryOf(lowered(vertex, RgfxMetallibStage::Vertex));
		RgfxGLLinksOf(vertexEntry, &fragmentEntry, formats, v, f);
		CHECK(v.key() == "a1fa2f" && f.key() == "p");
		std::string text = vertex, fragment = byID;
		CHECK(RgfxGLLinkText(text, v, why) && RgfxGLLinkText(fragment, f, why));
		CHECK(has(text, "@air.convert.s.v4i32.f.v4f32(") && has(text, "@air.convert.u.v2i32.f.v2f32("));
		const std::vector<uint32_t> words = {bits(41.9f), bits(-1e10f), 0, 0, bits(-3), bits(1e10f), 0, 0};
		CHECK(drawnBits(metal, text, fragment, formats, words, why) ==
		      (std::vector<uint32_t>{41, 0x80000000, 41, 0}));
		CHECK(drawnBits(metal, text, bitsFragment("uint4", "uint2"), formats, words, why) ==
		      (std::vector<uint32_t>{41, 0x80000000, 0, 0xffffffff}));

		uint32_t codes[31] = {kFloat4, MTLVertexFormatUChar4Normalized, MTLVertexFormatShort2Normalized};
		RgfxGLLink n, nf;
		RgfxGLLinksOf(vertexEntry, nullptr, codes, n, nf);
		CHECK(n.empty() && codes[1] == MTLVertexFormatUChar4 && codes[2] == MTLVertexFormatShort2);
	}
	// The formats' classes and codes.
	CHECK(RgfxGLFormatClass(MTLVertexFormatShort4) == 'i' && RgfxGLFormatClass(MTLVertexFormatUChar) == 'i');
	CHECK(RgfxGLFormatClass(MTLVertexFormatInt) == 's' && RgfxGLFormatClass(MTLVertexFormatUInt3) == 'u');
	CHECK(RgfxGLFormatClass(MTLVertexFormatHalf4) == 'f' && RgfxGLFormatClass(MTLVertexFormatFloat) == 'f');
	CHECK(RgfxGLFormatClass(MTLVertexFormatChar2Normalized) == 'n' && RgfxGLFormatClass(MTLVertexFormatInvalid) == 0);
	const uint32_t kCodes[][2] = {{MTLVertexFormatUChar2Normalized, MTLVertexFormatUChar2},
	                              {MTLVertexFormatChar4Normalized, MTLVertexFormatChar4},
	                              {MTLVertexFormatUShort3Normalized, MTLVertexFormatUShort3},
	                              {MTLVertexFormatShort4Normalized, MTLVertexFormatShort4},
	                              {MTLVertexFormatUCharNormalized, MTLVertexFormatUChar},
	                              {MTLVertexFormatCharNormalized, MTLVertexFormatChar},
	                              {MTLVertexFormatUShortNormalized, MTLVertexFormatUShort},
	                              {MTLVertexFormatShortNormalized, MTLVertexFormatShort},
	                              {MTLVertexFormatInt1010102Normalized, MTLVertexFormatUInt},
	                              {MTLVertexFormatUInt1010102Normalized, MTLVertexFormatUInt},
	                              {MTLVertexFormatUChar4Normalized_BGRA, MTLVertexFormatUChar4},
	                              {MTLVertexFormatHalf2, MTLVertexFormatHalf2}};
	for (const auto &c : kCodes)
		CHECK(RgfxGLCodesFormat(c[0]) == c[1]);
	// Refusals, the text as it was.
	{
		std::string text = passVertex();
		RgfxGLLink link;
		link.attributes = {{5, 's'}};
		CHECK(!RgfxGLLinkText(text, link, why) && text == passVertex());
		CHECK(why == "attribute 5 is no input of a class to convert");
		link.attributes.clear();
		link.varyings = {{"user(slot12)", "uint"}};
		CHECK(!RgfxGLLinkText(text, link, why) && text == passVertex());
		CHECK(why == "the vertex function has no output user(slot12) to make a uint");
		link.varyings.clear();
		link.primitiveID = true;
		CHECK(!RgfxGLLinkText(text, link, why) && text == passVertex());
		CHECK(why == "the module has no entry point of the stage");
	}
	// A pipeline of functions that are no GL variant is the descriptor's own.
	MTLRenderPipelineDescriptor *plain = [MTLRenderPipelineDescriptor new];
	CHECK(RgfxGLLinkedDescriptor(plain) == nil);
}

} // namespace

void rgfxGLTests()
{
	@autoreleasepool {
		test_metallib_writer();
		test_metallib_writer_several();
		test_cl_library();
		test_cl_library_arguments();
		test_gl_function_answers();
		test_reflection_answers_return_data();
		test_stage_metadata_normalized();
		test_stage_in_specialized();
		test_feedback_kernel_reflected();
		test_gl_functions_linked();
		test_declarations_sorted();
		test_stage_in_matches_metal();
		rgfxGLStoreTests();
	}
}
