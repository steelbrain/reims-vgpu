// pipeline_reflection_check: the reflection the bundle builds for render, mesh and compute pipelines
// (src/RgfxPipelineReflection.*, from the nodes src/RgfxAirArguments.* reads) against the
// reflection Metal answers for the same pipelines on the device it runs on.
//   pipeline_reflection_check DEVICE LIB.metallib [CASE] [-v]
// DEVICE is a substring of the device's name (AMD, Intel, Apple). LIB is
// tools/oracle/oracle_reflection.metal's library. For each case (oracle_reflection's, and the ones
// below), Metal's pipeline is made with options 0 to 3 and both reflections, ours from the same
// functions' AIR in LIB, are walked alike (tools/oracle/oracle_walk.h: every getter and every
// instance variable, recursively), the lines compared by their path:
//   k_arrays     a constant struct of arrays of scalars, vectors, matrices and structs
//   k_predicates arguments under kOn (true) and kOff (false), at plain indices
//   k_builtins   a kernel's further built-in arguments
//   d_more       k_stage_in by a descriptor, its stage input descriptor of buffers 1, 4 and 30, as
//                r_more's
//   r_more       v_more (more built-ins and outputs) and f_more, a vertex descriptor of buffers 1, 4
//                and 30, buffer 30 holding only an attribute the function declares and does not read
//   r_amplification  v_amplification and f_amplification, of vertex amplification's built-ins
//   c_dispatch_groups  a kernel's dispatch_simdgroups_per_threadgroup,
//                dispatch_quadgroups_per_threadgroup and thread_execution_width
//   c_nested     an argument buffer of a struct of members, arrays of them, of samplers, buffers,
//                constants and textures, and a pointer to another argument buffer
//   c_nested_more  an argument buffer of C arrays of samplers and of pointers to argument
//                buffers, a struct of members holding one and a C array, and a C array of those
//   c_deep_ab    a chain of seven argument buffers, each a pointer to the next
//   c_tables     a visible function table, an intersection function table and acceleration
//                structures of both kinds
//   c_ab_tables  the same, as an argument buffer's members
//   c_more_textures  textures of further shapes, sample types and access
//   c_imageblock an imageblock
//   c_imageblock_explicit  an imageblock of an explicit layout
//   c_imageblock_late  the same as the kernel's second argument
//   c_imageblock_on, c_imageblock_off  the same under kBlocks, true and false
//   r_imageblock_data  v_buffers and f_imageblock_data, which reads its tile's imageblock data
//   r_imageblock_master  v_buffers and f_imageblock_master, whose imageblock data views a master
//                struct
//   r_rog_texture  v_buffers and f_rog_texture, which writes a texture in a raster order group
//   c_atomic_texture  a texture of 64-bit atomics (its library, LIB, is
//                tools/oracle/oracle_reflection_31.metal's)
//   c_void       a kernel's device and constant buffers of no pointee type (void)
//   c_ab_void    the same, as an argument buffer's members
//   c_opaque     a kernel's buffers of a struct its program only declares, and of a rate map's data
//   c_ab_opaque  the same, as an argument buffer's members, and an array of them
//   c_void_array, c_void_system
//                kernels of the Mac's own Metal Performance Shaders: ndArrayIdentity, whose buffers
//                are an array of device void * of a function constant's length, which Metal's public
//                language does not declare, and NDArrayVectorMatrixMultiply_1_4, of void buffers.
//                LIB is the system's own library, read where it lies and kept nowhere
//                (MetalPerformanceShaders.framework/Frameworks/MPSNDArray.framework/Resources/
//                default.metallib); a Mac whose library has no such kernel, or makes no pipeline of
//                it, says so and skips the case
//   c_ab_render_commands, c_ab_compute_commands
//                an argument buffer's command buffer and its render or compute pipeline state
//   c_width      thread_execution_width and threads_per_simdgroup of a Metal 2.4 kernel (its LIB is
//                tools/oracle/oracle_reflection_24.metal's)
//   c_ab_depth   an argument buffer's depth/stencil state (its LIB is
//                tools/oracle/oracle_bundle_ds.metal's)
//   s_...        the functions of tests/program_scope.metal (its LIB), which read bindings their
//                program names at its own scope: each kernel's pipeline, gated ones with the constant
//                true and false, vertex and fragment functions', and each function's own reflection
//                (-[_MTLFunction reflectionWithOptions:]); all of them as CASE program_scope
//   annotations  each function of tests/annotations.metal (its LIB): its own reflection
//   r_fetch      v_buffers and f_fetch, which reads its colour attachments (framebuffer fetch)
//   r_fetch_group  v_buffers and f_fetch_group, which reads colour attachment 0 in raster order
//                group 0
//   r_fetch_at   v_buffers and f_fetch_at, which reads colour attachment kFetchAt, 0
//   r_tables     v_buffers and f_tables, an acceleration structure and a function table in a
//                fragment function
//   c_specialised_on, c_specialised_off
//                k_specialised with kOn true, kOff false, kIndex 5 and kMode 1, kOpt undefined;
//                and with both false, kIndex 7, kMode 2 and kOpt true
//   r_specialised_one, r_specialised_two
//                v_specialised and f_plain, a vertex descriptor as r_stage_in's, kMode 1 and 2
//   r_patch      v_patch, a post-tessellation vertex function of a struct of its control points and
//                its patch's attribute, and f_plain; a vertex descriptor of the control points'
//                attributes 0, 1 and 2 in buffer 0, stepping per control point, and the patch's
//                attribute 3 in buffer 1, stepping per patch
//   r_patch_points  v_patch_points, of its control points alone, and f_plain, r_patch's descriptor
//   r_patch_buffers v_patch_buffers, of no stage input, and f_plain
//   r_patch_plain   v_patch_plain, of its control points alone and no position in the patch, and
//                f_plain, r_patch's descriptor
//   r_patch_unused  v_patch_unused, of its control points and a position in the patch it does not
//                read, and f_plain, r_patch's descriptor
// Prints each difference (with -v, every line both walks agree on), a case ours makes no reflection
// of with its reason and Metal's getters' answers (with -v its instance variables' too, to measure
// them), a case Metal makes no pipeline of with its error, and
//   pipeline_reflection_check: C cases, V values, D differ, N not made, U Metal made none
// Exits 1 where any differs. Metal's own answers are the contract the bundle's must equal; a case
// ours does not make answers nil, as the device did before it had any.
// Build: make pipeline-reflection-check (build/pipeline_reflection_check-x86_64; ARCH=arm64 for an
// Apple-silicon Mac), and the library: make build/oracle_reflection.metallib.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <map>
#include <string>
#include <vector>

#include "RgfxAirArguments.hpp"
#import "RgfxPipelineReflection.h"
#import "oracle/oracle_walk.h"

namespace {

id<MTLDevice> D;
id<MTLLibrary> L;
std::vector<uint8_t> Bytes; // LIB's bytes
bool Verbose;
unsigned Cases, Values, Differ, NotMade, Unmade;

// The nodes of LIB's entry point `name`: false where a node of it does not read, as the bundle's
// libraries answer (RgfxLibrary's rgfxAirEntryNamed:).
bool entryOf(const std::string &name, RgfxAirEntries &module)
{
	const uint8_t *p = Bytes.data();
	size_t n = Bytes.size();
	rgfxMetallibAirSlice(p, n);
	const uint8_t *bitcode = nullptr;
	size_t size = 0;
	RgfxAirEntries all;
	if (!rgfxMetallibBitcode(p, n, name, &bitcode, &size) || !rgfxReadAirEntries(bitcode, size, all))
		return false;
	for (RgfxAirEntry &e : all.entries) {
		if (e.name == name && e.nodesRead) {
			module.entries = {e};
			module.constants = all.constants;
			module.code = all.code;
			return true;
		}
	}
	return false;
}

// One function of a case: its name and the constant values it is made with.
struct Fn {
	std::string name;
	std::vector<RgfxFunctionConstant> values;
};

bool stageOf(const Fn &f, NSString *prefix, const std::vector<RgfxDescriptorBuffer> &buffers, RgfxStageReflection &out,
             NSString *__strong *why)
{
	RgfxAirEntries module;
	if (!entryOf(f.name, module)) {
		*why = [NSString stringWithFormat:@"%s: its nodes were not read", f.name.c_str()];
		return false;
	}
	// An Apple GPU's answers on one (rgfxAppleGPU's test, which this tool does not link).
	const bool apple = [D supportsFamily:MTLGPUFamilyApple7];
	return RgfxStageReflectionOfEntry(module, module.entries[0], f.values.data(), static_cast<uint32_t>(f.values.size()),
	                                  prefix, buffers, out, why, apple);
}

RgfxFunctionConstant constant(uint32_t index, MTLDataType type, int32_t value)
{
	RgfxFunctionConstant c = {};
	c.index = index;
	c.data_type = type;
	memcpy(c.value, &value, type == MTLDataTypeBool ? 1 : 4);
	return c;
}

id<MTLFunction> metalFunction(const Fn &f)
{
	NSError *error = nil;
	if (f.values.empty())
		return [L newFunctionWithName:@(f.name.c_str())];
	MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
	for (const RgfxFunctionConstant &c : f.values)
		[values setConstantValue:c.value type:static_cast<MTLDataType>(c.data_type) atIndex:c.index];
	return [L newFunctionWithName:@(f.name.c_str()) constantValues:values error:&error];
}

// The walk's lines of `o` keyed by path: `PATH = VALUE`, `PATH ivar NAME TYPE = VALUE`, `PATH class C`.
std::map<std::string, std::string> linesOf(id o, std::vector<std::string> &order)
{
	NSMutableArray<NSString *> *lines = [NSMutableArray array];
	walk(o, @"", 0, lines);
	resolve_ivars(lines);
	std::map<std::string, std::string> out;
	for (NSString *l in lines) {
		std::string s = l.UTF8String;
		size_t at = s.find(" = ");
		std::string key = at == std::string::npos ? s : s.substr(0, at);
		std::string value = at == std::string::npos ? "" : s.substr(at + 3);
		if (out.count(key) == 0)
			order.push_back(key);
		out[key] = value;
	}
	return out;
}

// Compares Metal's reflection with ours for one case and options.
void compare(const char *name, unsigned opts, id metal, id ours, NSString *why)
{
	Cases++;
	if (metal == nil || ours == nil) {
		if (metal != nil && ours == nil && why != nil) {
			NotMade++;
			printf("%s/%u: ours not made (%s)\n", name, opts, why.UTF8String);
			// Metal's own answers, to measure what ours lacks: its getters, and with -v its instance
			// variables.
			std::vector<std::string> order;
			auto m = linesOf(metal, order);
			for (const std::string &k : order)
				if (Verbose || k.find(" ivar ") == std::string::npos)
					printf("  metal %s = %s\n", k.c_str(), m[k].c_str());
			return;
		}
		Values++;
		if ((metal == nil) != (ours == nil)) {
			Differ++;
			printf("%s/%u: metal %s, ours %s\n", name, opts, metal ? "made" : "nil", ours ? "made" : "nil");
		}
		return;
	}
	std::vector<std::string> mo, oo;
	auto m = linesOf(metal, mo);
	auto o = linesOf(ours, oo);
	for (const std::string &k : mo) {
		Values++;
		auto it = o.find(k);
		if (it == o.end()) {
			Differ++;
			printf("%s/%u%s: metal %s, ours none\n", name, opts, k.c_str(), m[k].c_str());
		} else if (it->second != m[k]) {
			Differ++;
			printf("%s/%u%s: metal %s, ours %s\n", name, opts, k.c_str(), m[k].c_str(), it->second.c_str());
		} else if (Verbose) {
			printf("%s/%u%s = %s\n", name, opts, k.c_str(), m[k].c_str());
		}
	}
	for (const std::string &k : oo) {
		if (m.count(k) == 0) {
			Differ++;
			printf("%s/%u%s: metal none, ours %s\n", name, opts, k.c_str(), o[k].c_str());
		}
	}
}

void computeCase(const char *name, const Fn &kernel, MTLStageInputOutputDescriptor *stageIn, bool byDescriptor)
{
	id<MTLFunction> f = metalFunction(kernel);
	if (f == nil) {
		printf("%s: no function %s\n", name, kernel.name.c_str());
		Differ++;
		return;
	}
	for (unsigned opts = 0; opts < 4; opts++) {
		MTLAutoreleasedComputePipelineReflection metal = nil;
		NSError *error = nil;
		id state = nil;
		if (byDescriptor || stageIn != nil) {
			MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
			d.computeFunction = f;
			d.stageInputDescriptor = stageIn;
			state = [D newComputePipelineStateWithDescriptor:d options:opts reflection:&metal error:&error];
		} else {
			state = [D newComputePipelineStateWithFunction:f options:opts reflection:&metal error:&error];
		}
		if (state == nil) {
			printf("%s/%u: metal made no pipeline: %s\n", name, opts, error.localizedDescription.UTF8String);
			Unmade++;
			return;
		}
		id ours = nil;
		NSString *why = nil;
		RgfxStageReflection k;
		if (RgfxPipelineOptionsReflect(opts) &&
		    stageOf(kernel, @"stageInBuffer", RgfxStageInputBuffers(stageIn), k, &why))
			ours = RgfxComputePipelineReflectionMake(k, &why);
		compare(name, opts, metal, ours, why);
	}
}

// computeCase of kernel `kernel` of a library of the system's (LIB). What its function constants
// mean is not ours to know: they all take one value, then, but for the ones that say they are a size,
// which take 2, a single bit each, and the first values that make a pipeline are the case's.
void systemCase(const char *name, const char *kernel)
{
	id<MTLFunction> f = [L newFunctionWithName:@(kernel)];
	if (f == nil) {
		printf("%s: skipped: this library has no kernel %s\n", name, kernel);
		return;
	}
	NSString *refusal = nil;
	for (int attempt = 0; attempt < 36; attempt++) {
		const bool sized = attempt >= 4;
		const uint32_t all = sized ? 1u << (attempt - 4) : (const uint32_t[]){2, 1, 0, 4}[attempt];
		Fn fn{kernel, {}};
		std::string said;
		for (MTLFunctionConstant *c in f.functionConstantsDictionary.allValues) {
			const uint32_t value = sized && [c.name containsString:@"Size"] ? 2 : all;
			RgfxFunctionConstant k = constant(static_cast<uint32_t>(c.index), c.type, static_cast<int32_t>(value));
			if (c.type == MTLDataTypeFloat) {
				const float number = static_cast<float>(value);
				memcpy(k.value, &number, sizeof(number));
			}
			said += " " + std::string(c.name.UTF8String) + "(" + std::to_string(c.index) + ", type " +
			        std::to_string(c.type) + ")=" + std::to_string(value);
			fn.values.push_back(k);
		}
		id<MTLFunction> made = metalFunction(fn);
		NSError *error = nil;
		if (made == nil || [D newComputePipelineStateWithFunction:made error:&error] == nil) {
			if (refusal == nil)
				refusal = error.localizedDescription ?: @"no function of the constants";
			continue;
		}
		printf("%s: %s with%s\n", name, kernel, said.c_str());
		computeCase(name, fn, nil, false);
		return;
	}
	printf("%s: skipped: no pipeline of %s with the constants tried: %s\n", name, kernel, refusal.UTF8String);
}

void renderCase(const char *name, const Fn &vertex, const Fn *fragment, MTLVertexDescriptor *vd,
                MTLPixelFormat format0, MTLPixelFormat format1)
{
	MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = metalFunction(vertex);
	d.vertexDescriptor = vd;
	if (fragment != nullptr) {
		d.fragmentFunction = metalFunction(*fragment);
		d.colorAttachments[0].pixelFormat = format0;
		d.colorAttachments[1].pixelFormat = format1;
	} else {
		d.rasterizationEnabled = NO;
	}
	for (unsigned opts = 0; opts < 4; opts++) {
		MTLAutoreleasedRenderPipelineReflection metal = nil;
		NSError *error = nil;
		id state = [D newRenderPipelineStateWithDescriptor:d options:opts reflection:&metal error:&error];
		if (state == nil) {
			printf("%s/%u: metal made no pipeline: %s\n", name, opts, error.localizedDescription.UTF8String);
			Unmade++;
			return;
		}
		id ours = nil;
		NSString *why = nil;
		RgfxStageReflection v, f;
		if (RgfxPipelineOptionsReflect(opts) &&
		    stageOf(vertex, @"vertexBuffer", RgfxVertexDescriptorBuffers(vd), v, &why) &&
		    (fragment == nullptr || stageOf(*fragment, @"fragmentBuffer", {}, f, &why)))
			ours = RgfxRenderPipelineReflectionMake(&v, fragment ? &f : nullptr, nullptr, nullptr, &why);
		compare(name, opts, metal, ours, why);
	}
}

// The reflection of a function by itself, by the SPI reflectionWithOptions: of Metal's functions.
void functionCase(const char *name, const Fn &fn)
{
	id<MTLFunction> f = metalFunction(fn);
	const SEL ask = NSSelectorFromString(@"reflectionWithOptions:");
	if (f == nil || ![(id)f respondsToSelector:ask]) {
		printf("%s: skipped: no function, or none that answers its reflection\n", name);
		return;
	}
	id metal = reinterpret_cast<id (*)(id, SEL, NSUInteger)>(objc_msgSend)(f, ask, 3);
	NSString *why = nil;
	RgfxStageReflection s;
	id ours = stageOf(fn, @"stageInBuffer", {}, s, &why) ? RgfxFunctionReflectionMake(s, &why) : nil;
	compare(name, 3, metal, ours, why);
}

void meshCase(const char *name, const Fn &object, const Fn &mesh, const Fn &fragment);

void programScopeCases()
{
	const std::vector<RgfxFunctionConstant> kOn = {constant(0, MTLDataTypeBool, 1)},
	                                        kOff = {constant(0, MTLDataTypeBool, 0)};
	std::vector<std::pair<std::string, Fn>> kernels;
	for (const char *k : {"writes_texture", "writes_through_a_call", "writes_words", "writes_held", "reads_only",
	                      "none_of_them", "reads_every_kind", "reads_beside_its_own"})
		kernels.push_back({k, Fn{k, {}}});
	for (const char *k : {"writes_behind_a_constant", "calls_behind_a_constant"}) {
		kernels.push_back({std::string(k) + "-on", Fn{k, kOn}});
		kernels.push_back({std::string(k) + "-off", Fn{k, kOff}});
	}
	for (const auto &[name, fn] : kernels) {
		computeCase(("s_" + name).c_str(), fn, nil, false);
		functionCase(("s_function_" + name).c_str(), fn);
	}
	for (const char *f : {"writes_in_vertex", "corners", "shown_alone", "shown_beside", "hands_on", "meshes"})
		functionCase((std::string("s_function_") + f).c_str(), Fn{f, {}});
	const Fn corners{"corners", {}}, alone{"shown_alone", {}}, beside{"shown_beside", {}};
	renderCase("s_alone", corners, &alone, nil, MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid);
	renderCase("s_beside", corners, &beside, nil, MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid);
	meshCase("s_mesh", Fn{"hands_on", {}}, Fn{"meshes", {}}, alone);
	renderCase("s_vertex", Fn{"writes_in_vertex", {}}, nullptr, nil, MTLPixelFormatInvalid, MTLPixelFormatInvalid);
}

void meshCase(const char *name, const Fn &object, const Fn &mesh, const Fn &fragment)
{
	Class cls = NSClassFromString(@"MTLMeshRenderPipelineDescriptor");
	if (cls == Nil)
		return;
	MTLMeshRenderPipelineDescriptor *d = [cls new];
	d.objectFunction = metalFunction(object);
	d.meshFunction = metalFunction(mesh);
	d.fragmentFunction = metalFunction(fragment);
	d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	for (unsigned opts = 0; opts < 4; opts++) {
		MTLAutoreleasedRenderPipelineReflection metal = nil;
		NSError *error = nil;
		[D newRenderPipelineStateWithMeshDescriptor:d options:opts reflection:&metal error:&error];
		id ours = nil;
		NSString *why = nil;
		RgfxStageReflection o, m, f;
		if (RgfxPipelineOptionsReflect(opts) && stageOf(object, @"objectBuffer", {}, o, &why) &&
		    stageOf(mesh, @"meshBuffer", {}, m, &why) && stageOf(fragment, @"fragmentBuffer", {}, f, &why))
			ours = RgfxRenderPipelineReflectionMake(nullptr, &f, &o, &m, &why);
		compare(name, opts, metal, ours, why);
	}
}

// A stage input descriptor: its attributes and strides at buffers 0, 1 and 2, or (`spread`) at
// buffers 4, 1 and 30, as vertexDescriptor's.
MTLStageInputOutputDescriptor *stageInput(bool spread)
{
	MTLStageInputOutputDescriptor *s = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	const NSUInteger b0 = spread ? 4 : 0, b1 = 1, b2 = spread ? 30 : 2;
	const struct {
		NSUInteger attribute;
		MTLAttributeFormat format;
		NSUInteger offset, buffer;
	} kAttributes[] = {{0, MTLAttributeFormatFloat4, 0, b0},
	                   {1, MTLAttributeFormatFloat2, 0, b1},
	                   {2, MTLAttributeFormatFloat4, spread ? NSUInteger(0) : NSUInteger(16), spread ? b2 : b0},
	                   {5, MTLAttributeFormatFloat, 0, spread ? b0 : b2}};
	for (const auto &a : kAttributes) {
		s.attributes[a.attribute].format = a.format;
		s.attributes[a.attribute].offset = a.offset;
		s.attributes[a.attribute].bufferIndex = a.buffer;
	}
	const NSUInteger buffers[] = {b0, b1, b2}, strides[] = {32, 8, spread ? NSUInteger(16) : NSUInteger(4)};
	for (NSUInteger i = 0; i < 3; i++) {
		s.layouts[buffers[i]].stride = strides[i];
		s.layouts[buffers[i]].stepFunction = MTLStepFunctionThreadPositionInGridX;
	}
	return s;
}

// A vertex descriptor: d_stage_in's attributes and strides at buffers 0, 1 and 2, or (`spread`) at
// buffers 4, 1 and 30, attribute 2 alone in buffer 30.
MTLVertexDescriptor *vertexDescriptor(bool spread)
{
	MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
	const NSUInteger b0 = spread ? 4 : 0, b1 = 1, b2 = spread ? 30 : 2;
	const struct {
		NSUInteger attribute;
		MTLVertexFormat format;
		NSUInteger offset, buffer;
	} kAttributes[] = {{0, MTLVertexFormatFloat4, 0, b0},
	                   {1, MTLVertexFormatFloat2, 0, b1},
	                   {2, MTLVertexFormatFloat4, spread ? NSUInteger(0) : NSUInteger(16), spread ? b2 : b0},
	                   {5, MTLVertexFormatFloat, 0, spread ? b0 : b2}};
	for (const auto &a : kAttributes) {
		v.attributes[a.attribute].format = a.format;
		v.attributes[a.attribute].offset = a.offset;
		v.attributes[a.attribute].bufferIndex = a.buffer;
	}
	v.layouts[b0].stride = 32;
	v.layouts[b1].stride = 8;
	v.layouts[b2].stride = spread ? 16 : 4;
	return v;
}

// A post-tessellation vertex function's vertex descriptor: its control points' attributes 0
// (float4), 1 (float2, at 16) and 2 (float4, at 32) in buffer 0 of stride 48, stepping per control
// point, and its patch's attribute 3 (float4) in buffer 1 of stride 16, stepping per patch.
MTLVertexDescriptor *patchDescriptor()
{
	MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
	const struct {
		NSUInteger attribute;
		MTLVertexFormat format;
		NSUInteger offset, buffer;
	} kAttributes[] = {{0, MTLVertexFormatFloat4, 0, 0},
	                   {1, MTLVertexFormatFloat2, 16, 0},
	                   {2, MTLVertexFormatFloat4, 32, 0},
	                   {3, MTLVertexFormatFloat4, 0, 1}};
	for (const auto &a : kAttributes) {
		v.attributes[a.attribute].format = a.format;
		v.attributes[a.attribute].offset = a.offset;
		v.attributes[a.attribute].bufferIndex = a.buffer;
	}
	v.layouts[0].stride = 48;
	v.layouts[0].stepFunction = MTLVertexStepFunctionPerPatchControlPoint;
	v.layouts[1].stride = 16;
	v.layouts[1].stepFunction = MTLVertexStepFunctionPerPatch;
	return v;
}

} // namespace

int main(int argc, char **argv)
{
	@autoreleasepool {
		const char *only = nullptr;
		std::vector<const char *> args;
		for (int i = 1; i < argc; i++) {
			if (strcmp(argv[i], "-v") == 0)
				Verbose = true;
			else
				args.push_back(argv[i]);
		}
		if (args.size() < 2) {
			fprintf(stderr, "usage: pipeline_reflection_check DEVICE LIB.metallib [CASE] [-v]\n");
			return 2;
		}
		if (args.size() > 2)
			only = args[2];
		setvbuf(stdout, nullptr, _IOLBF, 0);
		for (id<MTLDevice> d in MTLCopyAllDevices())
			if (strcasestr(d.name.UTF8String, args[0]))
				D = d;
		NSData *bytes = [NSData dataWithContentsOfFile:@(args[1])];
		NSError *error = nil;
		L = bytes ? [D newLibraryWithURL:[NSURL fileURLWithPath:@(args[1])] error:&error] : nil;
		if (D == nil || L == nil) {
			fprintf(stderr, "pipeline_reflection_check: no device %s or library %s\n", args[0], args[1]);
			return 2;
		}
		Bytes.assign(static_cast<const uint8_t *>(bytes.bytes), static_cast<const uint8_t *>(bytes.bytes) + bytes.length);
		printf("# pipeline_reflection_check on \"%s\", %s\n", D.name.UTF8String,
		       NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
		walk_init();
		Ivars = YES;
#define CASE(n) (only == nullptr || strcmp(only, n) == 0)
		const struct {
			const char *name, *kernel;
		} kKernels[] = {{"c_basic", "k_basic"},         {"c_unused", "k_unused"},
		                {"c_types", "k_types"},         {"c_more", "k_more"},
		                {"c_builtins_only", "k_builtins_only"}, {"c_nothing", "k_nothing"},
		                {"c_argument_buffer", "k_argument_buffer"}, {"k_arrays", "k_arrays"},
		                {"k_builtins", "k_builtins"}, {"c_nested", "k_nested"},
		                {"c_nested_more", "k_nested_more"}, {"c_tables", "k_tables"},
		                {"c_ab_tables", "k_ab_tables"}, {"c_more_textures", "k_more_textures"},
		                {"c_imageblock", "k_imageblock"}, {"c_deep_ab", "k_deep_ab"},
		                {"c_imageblock_explicit", "k_imageblock_explicit"}, {"c_imageblock_late", "k_imageblock_late"},
		                {"c_dispatch_groups", "k_dispatch_groups"},
		                {"c_void", "k_void"}, {"c_ab_void", "k_ab_void"},
		                {"c_opaque", "k_opaque"}, {"c_ab_opaque", "k_ab_opaque"},
		                {"c_ab_render_commands", "k_ab_render_commands"},
		                {"c_ab_compute_commands", "k_ab_compute_commands"}};
		for (const auto &k : kKernels)
			if (CASE(k.name))
				computeCase(k.name, Fn{k.kernel, {}}, nil, false);
		const std::vector<RgfxFunctionConstant> values = {constant(0, MTLDataTypeBool, 1),
		                                                  constant(1, MTLDataTypeBool, 0),
		                                                  constant(2, MTLDataTypeInt, 5)};
		if (CASE("c_constants"))
			computeCase("c_constants", Fn{"k_constants", values}, nil, false);
		if (CASE("c_imageblock_on"))
			computeCase("c_imageblock_on", Fn{"k_imageblock_if", {constant(6, MTLDataTypeBool, 1)}}, nil, false);
		if (CASE("c_imageblock_off"))
			computeCase("c_imageblock_off", Fn{"k_imageblock_if", {constant(6, MTLDataTypeBool, 0)}}, nil, false);
		if (only != nullptr && strcmp(only, "c_atomic_texture") == 0)
			computeCase("c_atomic_texture", Fn{"k_atomic_texture", {}}, nil, false);
		if (only != nullptr && strcmp(only, "c_void_array") == 0)
			systemCase("c_void_array", "ndArrayIdentity");
		if (only != nullptr && strcmp(only, "c_void_system") == 0)
			systemCase("c_void_system", "NDArrayVectorMatrixMultiply_1_4");
		if (only != nullptr && strcmp(only, "program_scope") == 0)
			programScopeCases();
		if (only != nullptr && strcmp(only, "annotations") == 0)
			for (NSString *f in L.functionNames)
				functionCase(f.UTF8String, Fn{f.UTF8String, {}});
		if (only != nullptr && strcmp(only, "c_width") == 0)
			computeCase("c_width", Fn{"k_width", {}}, nil, false);
		if (only != nullptr && strcmp(only, "c_ab_depth") == 0)
			computeCase("c_ab_depth", Fn{"div_ds", {}}, nil, false);
		const std::vector<RgfxFunctionConstant> on = {constant(0, MTLDataTypeBool, 1), constant(1, MTLDataTypeBool, 0),
		                                              constant(2, MTLDataTypeInt, 5), constant(3, MTLDataTypeInt, 1)};
		const std::vector<RgfxFunctionConstant> off = {constant(0, MTLDataTypeBool, 0), constant(1, MTLDataTypeBool, 0),
		                                               constant(2, MTLDataTypeInt, 7), constant(3, MTLDataTypeInt, 2),
		                                               constant(4, MTLDataTypeBool, 1)};
		if (CASE("c_specialised_on"))
			computeCase("c_specialised_on", Fn{"k_specialised", on}, nil, false);
		if (CASE("c_specialised_off"))
			computeCase("c_specialised_off", Fn{"k_specialised", off}, nil, false);
		if (CASE("k_predicates"))
			computeCase("k_predicates", Fn{"k_predicates", {values[0], values[1]}}, nil, false);
		if (CASE("d_basic"))
			computeCase("d_basic", Fn{"k_basic", {}}, nil, true);
		if (CASE("d_stage_in"))
			computeCase("d_stage_in", Fn{"k_stage_in", {}}, stageInput(false), true);
		if (CASE("d_more"))
			computeCase("d_more", Fn{"k_stage_in", {}}, stageInput(true), true);
		const Fn textures{"f_textures", {}}, plain{"f_plain", {}}, targets{"f_targets", {}}, more{"f_more", {}};
		if (CASE("r_buffers"))
			renderCase("r_buffers", Fn{"v_buffers", {}}, &textures, nil, MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid);
		if (CASE("r_stage_in"))
			renderCase("r_stage_in", Fn{"v_stage_in", {}}, &plain, vertexDescriptor(false), MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		if (CASE("r_vertex"))
			renderCase("r_vertex", Fn{"v_only", {}}, nullptr, nil, MTLPixelFormatInvalid, MTLPixelFormatInvalid);
		if (CASE("r_targets"))
			renderCase("r_targets", Fn{"v_buffers", {}}, &targets, nil, MTLPixelFormatRGBA32Float,
			           MTLPixelFormatRGBA16Float);
		if (CASE("r_more"))
			renderCase("r_more", Fn{"v_more", {}}, &more, vertexDescriptor(true), MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		const Fn amplification{"f_amplification", {}};
		if (CASE("r_amplification"))
			renderCase("r_amplification", Fn{"v_amplification", {}}, &amplification, nil, MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		const Fn fetch{"f_fetch", {}}, tables{"f_tables", {}};
		if (CASE("r_fetch"))
			renderCase("r_fetch", Fn{"v_buffers", {}}, &fetch, nil, MTLPixelFormatBGRA8Unorm, MTLPixelFormatRGBA16Float);
		const Fn fetchGroup{"f_fetch_group", {}}, fetchAt{"f_fetch_at", {constant(5, MTLDataTypeUInt, 0)}};
		if (CASE("r_fetch_group"))
			renderCase("r_fetch_group", Fn{"v_buffers", {}}, &fetchGroup, nil, MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		const Fn imageblockData{"f_imageblock_data", {}};
		if (CASE("r_imageblock_data"))
			renderCase("r_imageblock_data", Fn{"v_buffers", {}}, &imageblockData, nil, MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		const Fn imageblockMaster{"f_imageblock_master", {}};
		if (CASE("r_imageblock_master"))
			renderCase("r_imageblock_master", Fn{"v_buffers", {}}, &imageblockMaster, nil, MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		const Fn rogTexture{"f_rog_texture", {}};
		if (CASE("r_rog_texture"))
			renderCase("r_rog_texture", Fn{"v_buffers", {}}, &rogTexture, nil, MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		if (CASE("r_fetch_at"))
			renderCase("r_fetch_at", Fn{"v_buffers", {}}, &fetchAt, nil, MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid);
		if (CASE("r_tables"))
			renderCase("r_tables", Fn{"v_buffers", {}}, &tables, nil, MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid);
		if (CASE("r_specialised_one"))
			renderCase("r_specialised_one", Fn{"v_specialised", on}, &plain, vertexDescriptor(false),
			           MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid);
		if (CASE("r_specialised_two"))
			renderCase("r_specialised_two", Fn{"v_specialised", off}, &plain, vertexDescriptor(false),
			           MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid);
		if (CASE("r_mesh"))
			meshCase("r_mesh", Fn{"o_payload", {}}, Fn{"m_payload", {}}, Fn{"f_mesh", {}});
		if (CASE("r_patch"))
			renderCase("r_patch", Fn{"v_patch", {}}, &plain, patchDescriptor(), MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		if (CASE("r_patch_points"))
			renderCase("r_patch_points", Fn{"v_patch_points", {}}, &plain, patchDescriptor(), MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		if (CASE("r_patch_buffers"))
			renderCase("r_patch_buffers", Fn{"v_patch_buffers", {}}, &plain, nil, MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		if (CASE("r_patch_plain"))
			renderCase("r_patch_plain", Fn{"v_patch_plain", {}}, &plain, patchDescriptor(), MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		if (CASE("r_patch_unused"))
			renderCase("r_patch_unused", Fn{"v_patch_unused", {}}, &plain, patchDescriptor(), MTLPixelFormatBGRA8Unorm,
			           MTLPixelFormatInvalid);
		printf("pipeline_reflection_check: %u cases, %u values, %u differ, %u not made, %u Metal made none\n", Cases,
		       Values, Differ, NotMade, Unmade);
		return Differ != 0 ? 1 : 0;
	}
}
