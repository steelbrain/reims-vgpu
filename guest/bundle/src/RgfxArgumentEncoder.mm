/*
 * RgfxArgumentEncoder: see RgfxArgumentEncoder.h. Our own ObjC++; no Apple private SPI.
 */

#import "RgfxArgumentEncoder.h"
#include "RgfxLogOnce.hpp"

#import "RgfxFunction.h"
#import "RgfxInterop.h"
#import "RgfxMetalError.h"
#import "RgfxTexture.h" // rgfxAppleGPU
#import "RgfxUnsupported.h"

#import <objc/runtime.h>

#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "RgfxRegion.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxLog.hpp"

/// The layouts the host answered for a function's argument buffers, by buffer index, which the
/// function holds (rgfxLayoutsOf).
@interface RgfxFunctionLayouts : NSObject {
@package
	std::mutex _lock;
	std::map<NSUInteger, std::shared_ptr<const RgfxArgLayout>> _layouts;
}
@end

@implementation RgfxFunctionLayouts
@end

namespace {

/// `function`'s layouts, made at the first ask.
RgfxFunctionLayouts *rgfxLayoutsOf(RgfxFunction *function)
{
	static char key;
	static std::mutex &making = *new std::mutex(); // never destroyed, as g_bindingsLock
	std::lock_guard<std::mutex> hold(making);
	RgfxFunctionLayouts *layouts = objc_getAssociatedObject(function, &key);
	if (layouts == nil) {
		layouts = [[RgfxFunctionLayouts alloc] init];
		objc_setAssociatedObject(function, &key, layouts, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
	}
	return layouts;
}

/// The first block the host's answer is asked into: a layout of 80 members.
constexpr uint64_t kFirstReplyBlock = 4096;
/// The largest answer asked for: a layout of about 87,000 members.
constexpr uint64_t kMaxReplyBlock = 4u << 20;

/// The host's layout of one query, posted by `post` into a block of `region` (`post` answers the
/// device's status): asked again, once, into a block of the size the host says it needs where
/// the first is too small. Null where no layout comes back.
template <typename Post>
std::shared_ptr<const RgfxArgLayout> hostLayout(RgfxRegion *region, Post post, const char **why)
{
	uint64_t size = kFirstReplyBlock;
	for (int attempt = 0; attempt < 2; attempt++) {
		RgfxRegion::Block block = region->allocate(size);
		if (!block.ok) {
			*why = "no region block for the answer";
			return nullptr;
		}
		const uint32_t status = post(block.offset, size);
		std::vector<uint8_t> bytes;
		if (status == RGFX_STATUS_OK || status == RGFX_STATUS_TOO_SMALL) {
			const uint64_t n = status == RGFX_STATUS_OK ? size : sizeof(uint64_t);
			bytes.resize(static_cast<size_t>(n));
			for (uint64_t i = 0; i < n; i++)
				bytes[static_cast<size_t>(i)] = block.ptr[i];
		}
		region->release(block.offset);
		if (status == RGFX_STATUS_OK) {
			auto layout = RgfxArgLayout::parse(bytes.data(), bytes.size());
			if (!layout)
				*why = "the device's answer is not whole";
			return layout;
		}
		if (status != RGFX_STATUS_TOO_SMALL) {
			*why = status == kRgfxNoAnswer ? "no answer came back" : "the device refused it";
			return nullptr;
		}
		uint64_t needed = 0;
		std::memcpy(&needed, bytes.data(), sizeof(needed));
		if (needed <= size || needed > kMaxReplyBlock) {
			*why = "the device's answer does not fit any block";
			return nullptr;
		}
		size = (needed + 4095) & ~uint64_t(4095);
	}
	*why = "the device's answer does not fit the block it asked for";
	return nullptr;
}

/// The wire's descriptor of `d`, in `*out`: false where a value is past the wire's 32 bits (a
/// data type, an index, an array length, an access, a texture type or a block alignment), which
/// Metal makes no encoder of, as the host answers for one (rt_platform/argument.rs, "Refusals").
bool wireDescriptor(MTLArgumentDescriptor *d, RgfxArgumentDescriptor *out)
{
	const NSUInteger values[] = {d.dataType,          d.index,       d.arrayLength,
	                             (NSUInteger)d.access, d.textureType, d.constantBlockAlignment};
	for (NSUInteger v : values) {
		if (v > UINT32_MAX)
			return false;
	}
	RgfxArgumentDescriptor w = {};
	w.data_type = static_cast<uint32_t>(d.dataType);
	w.index = static_cast<uint32_t>(d.index);
	w.array_length = static_cast<uint32_t>(d.arrayLength);
	w.access = static_cast<uint32_t>(d.access);
	w.texture_type = static_cast<uint32_t>(d.textureType);
	w.constant_block_alignment = static_cast<uint32_t>(d.constantBlockAlignment);
	*out = w;
	return true;
}

uint64_t resourceId(MTLResourceID id)
{
	return id._impl;
}

/// The functions the device's reflections of buffer bindings were noted for, by binding, each
/// held while its binding lives. The lock is never destroyed: a binding may go while the process
/// exits.
std::mutex &g_bindingsLock = *new std::mutex();
NSMapTable<id, RgfxFunction *> *g_bindings;

RgfxFunction *notedFunction(id binding)
{
	std::lock_guard<std::mutex> hold(g_bindingsLock);
	return g_bindings != nil ? [g_bindings objectForKey:binding] : nil;
}

/// What a function's AIR declares at a buffer index.
enum class BufferAt { Unknown, None, Plain, ArgumentBuffer };

/// What `function`'s AIR arguments declare at buffer index `index`: an argument buffer, a plain
/// buffer, or no buffer; Unknown where its AIR was not read, or a buffer's index is an expression
/// of function constants, which may land there.
BufferAt bufferAt(RgfxFunction *function, NSUInteger index)
{
	std::shared_ptr<const RgfxAirFunction> air = [function rgfxAirFunction];
	if (!air)
		return BufferAt::Unknown;
	BufferAt at = BufferAt::None;
	for (const RgfxAirArgument &a : air->arguments) {
		if (a.kind != RgfxAirKind::Buffer && a.kind != RgfxAirKind::IndirectBuffer)
			continue;
		if (a.anyIndex)
			return BufferAt::Unknown;
		if (index < a.index || index - a.index >= (a.count != 0 ? a.count : 1))
			continue;
		at = a.kind == RgfxAirKind::IndirectBuffer ? BufferAt::ArgumentBuffer : BufferAt::Plain;
	}
	return at;
}

} // namespace

void RgfxNoteArgumentBinding(id<MTLBinding> binding, RgfxFunction *function)
{
	if (binding == nil || function == nil)
		return;
	std::lock_guard<std::mutex> hold(g_bindingsLock);
	if (g_bindings == nil)
		g_bindings = [NSMapTable weakToStrongObjectsMapTable];
	[g_bindings setObject:function forKey:binding];
}

NSArray<MTLArgumentDescriptor *> *RgfxDescriptorsOfArguments(MTLStructType *type)
{
	NSMutableArray<MTLArgumentDescriptor *> *out = [NSMutableArray array];
	for (MTLStructMember *m in type.members) {
		MTLArgumentDescriptor *d = [MTLArgumentDescriptor argumentDescriptor];
		d.index = m.argumentIndex;
		MTLDataType t = m.dataType;
		MTLTextureReferenceType *texture = m.textureReferenceType;
		MTLPointerType *pointer = m.pointerType;
		if (t == MTLDataTypeArray) {
			MTLArrayType *a = m.arrayType;
			d.arrayLength = a.arrayLength;
			t = a.elementType;
			texture = a.elementTextureReferenceType;
			pointer = a.elementPointerType;
		}
		if (t == MTLDataTypeStruct || t == MTLDataTypeArray)
			return nil;
		d.dataType = t;
		if (t == MTLDataTypeTexture && texture != nil) {
			d.textureType = texture.textureType;
			d.access = texture.access;
		} else if (t == MTLDataTypePointer && pointer != nil) {
			d.access = pointer.access;
		}
		[out addObject:d];
	}
	return out;
}

@implementation RgfxArgumentEncoder {
	std::shared_ptr<const RgfxArgLayout> _layout;
	id<MTLBuffer> _argumentBuffer; // kept while set
	uint64_t _offset;              // the arguments' offset in it
}

- (instancetype)initWithLayout:(std::shared_ptr<const RgfxArgLayout>)layout
                        device:(id<MTLDevice>)device
                    serializer:(RgfxSerializer *)serializer
{
	// No host handle: the layout is all the host gives an encoder (RGFX_OBJ_NONE).
	self = [super initWithObjId:RGFX_OBJ_NONE device:device serializer:serializer];
	if (self) {
		_layout = layout ? std::move(layout) : std::make_shared<RgfxArgLayout>();
	}
	return self;
}

+ (instancetype)encoderOfArguments:(NSArray<MTLArgumentDescriptor *> *)arguments
                            region:(RgfxRegion *)region
                            device:(id<MTLDevice>)device
                        serializer:(RgfxSerializer *)serializer
{
	if (region == nullptr || serializer == nullptr || arguments.count > UINT32_MAX) {
		static char site;
		if (rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: newArgumentEncoderWithArguments: no encoder: no device region");
		return nil;
	}
	std::vector<RgfxArgumentDescriptor> wire(arguments.count);
	for (NSUInteger i = 0; i < arguments.count; i++) {
		if (!wireDescriptor(arguments[i], &wire[i])) {
			static char site;
			if (rgfxLogFirst(&site))
				rgfxLogLine(@"RGFX: newArgumentEncoderWithArguments: no encoder: argument %lu has "
				            @"a value past 32 bits",
				            static_cast<unsigned long>(i));
			return nil;
		}
	}
	const char *why = "";
	auto layout = hostLayout(
	    region,
	    [&](uint64_t offset, uint64_t length) {
		    return serializer
		    ->argumentLayoutOfDescriptors(wire.data(), static_cast<uint32_t>(wire.size()), offset,
		                                  length);
	    },
	    &why);
	if (!layout) {
		static char site;
		if (rgfxLogFirst(&site, rgfxLogKindOf(why)))
			rgfxLogLine(@"RGFX: newArgumentEncoderWithArguments: (%lu arguments): no encoder: %s",
			            static_cast<unsigned long>(arguments.count), why);
		return nil;
	}
	return [[self alloc] initWithLayout:layout device:device serializer:serializer];
}

+ (instancetype)encoderOfFunction:(RgfxFunction *)function
                      bufferIndex:(NSUInteger)bufferIndex
                           region:(RgfxRegion *)region
                           device:(id<MTLDevice>)device
                       serializer:(RgfxSerializer *)serializer
{
	// Where the function's AIR declares no buffer at the index, both x86 Macs end the process
	// with these words, and where it declares a plain one, both make an encoder of no arguments,
	// 0 bytes long (the AMD 5300M and the Intel 630 under macOS 26.7.1: oracle_bundle
	// argbuf.index.5 and .1). Only an argument buffer's layout is the host's.
	switch (bufferAt(function, bufferIndex)) {
	case BufferAt::None:
		RgfxMetalAssertionFailed(
		    "-[_MTLFunction newArgumentEncoderWithBufferIndex:reflection:functionReflection:]",
		    [NSString stringWithFormat:@"bufferIndex %lu does not identify an argument buffer",
		                               static_cast<unsigned long>(bufferIndex)]);
	case BufferAt::Plain:
		return [[self alloc] initWithLayout:nullptr device:device serializer:serializer];
	case BufferAt::Unknown:
	case BufferAt::ArgumentBuffer:
		break;
	}
	if (region == nullptr || serializer == nullptr || bufferIndex > UINT32_MAX ||
	    function.rgfxLibraryObjId == RGFX_OBJ_NONE) {
		static char site;
		if (rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: newArgumentEncoderWithBufferIndex:%lu: no encoder: no device region or "
			            @"library",
			            static_cast<unsigned long>(bufferIndex));
		return nil;
	}
	// A function's layout never changes and an encoder only reads it, so the host is asked once a
	// function and index. Threads that come together may each ask, and the first answer stays.
	RgfxFunctionLayouts *kept = rgfxLayoutsOf(function);
	{
		std::lock_guard<std::mutex> hold(kept->_lock);
		auto it = kept->_layouts.find(bufferIndex);
		if (it != kept->_layouts.end())
			return [[self alloc] initWithLayout:it->second device:device serializer:serializer];
	}
	const char *why = "";
	auto layout = hostLayout(
	    region,
	    [&](uint64_t offset, uint64_t length) {
		    return serializer
		    ->argumentLayoutOfFunction(function.rgfxLibraryObjId, function.rgfxEntryPointUTF8,
		                               function.rgfxConstants, function.rgfxConstantCount,
		                               static_cast<uint32_t>(bufferIndex), offset, length);
	    },
	    &why);
	if (!layout) {
		static char site;
		if (rgfxLogFirst(&site, rgfxLogKindOf(why)))
			rgfxLogLine(@"RGFX: newArgumentEncoderWithBufferIndex:%lu of %s: no encoder: %s",
			            static_cast<unsigned long>(bufferIndex), function.rgfxEntryPointUTF8, why);
		return nil;
	}
	{
		std::lock_guard<std::mutex> hold(kept->_lock);
		kept->_layouts.emplace(bufferIndex, layout);
	}
	return [[self alloc] initWithLayout:layout device:device serializer:serializer];
}

+ (instancetype)encoderOfBinding:(id<MTLBufferBinding>)binding
                          region:(RgfxRegion *)region
                          device:(id<MTLDevice>)device
                      serializer:(RgfxSerializer *)serializer
{
	if (binding == nil || binding.type != MTLBindingTypeBuffer ||
	    ![(id)binding conformsToProtocol:@protocol(MTLBufferBinding)] ||
	    binding.bufferDataType != MTLDataTypeStruct || !binding.bufferPointerType.elementIsArgumentBuffer)
		return nil; // no argument buffer: the AMD 5300M answers nil (oracle_bundle argbuf.binding.plain)
	if (RgfxFunction *function = notedFunction(binding))
		return [self encoderOfFunction:function
		                   bufferIndex:binding.index
		                        region:region
		                        device:device
		                    serializer:serializer];
	NSArray<MTLArgumentDescriptor *> *arguments = RgfxDescriptorsOfArguments(binding.bufferStructType);
	if (arguments == nil) {
		static char site;
		if (rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: newArgumentEncoderWithBufferBinding: %@: no encoder: a member is a "
			            @"struct, which no argument descriptor names",
			            binding.name);
		return nil;
	}
	return [self encoderOfArguments:arguments region:region device:device serializer:serializer];
}

RGFX_ANSWERS(std::shared_ptr<const RgfxArgLayout>, rgfxLayout, _layout)
RGFX_ANSWERS(NSUInteger, encodedLength, static_cast<NSUInteger>(_layout->encodedLength))
RGFX_ANSWERS(NSUInteger, alignment, static_cast<NSUInteger>(_layout->alignment))

// --- the argument buffer -----------------------------------------------------------

- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset
{
	_argumentBuffer = argumentBuffer;
	_offset = offset;
}

- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer
              startOffset:(NSUInteger)startOffset
             arrayElement:(NSUInteger)arrayElement
{
	_argumentBuffer = argumentBuffer;
	_offset = uint64_t(startOffset) + uint64_t(arrayElement) * _layout->encodedLength;
}

/// Where argument `index` lies in the argument buffer's contents, `size` bytes of it inside the
/// buffer: its place, or the arguments' offset 0 for an index no argument has. Null, logged
/// against the guest's selector `cmd`, where no argument buffer is set (plain Metal's process
/// ends there), it has no contents (Private), or the bytes pass its end.
- (uint8_t *)rgfxAt:(NSUInteger)index size:(uint64_t)size cmd:(SEL)cmd
{
	if (_argumentBuffer == nil) {
		static char site;
		if (rgfxLogFirst(&site, reinterpret_cast<uintptr_t>(cmd)))
			rgfxLogLine(@"RGFX: -[MTLArgumentEncoder %s]: no argument buffer set; nothing written",
			            sel_getName(cmd));
		return nullptr;
	}
	uint8_t *contents = static_cast<uint8_t *>(_argumentBuffer.contents);
	RgfxArgPlace place = {};
	const uint64_t at = index <= UINT32_MAX && _layout->place(static_cast<uint32_t>(index), &place)
	                        ? place.offset
	                        : 0;
	const uint64_t start = _offset + at;
	if (contents == nullptr || start < _offset || start + size < start ||
	    start + size > _argumentBuffer.length) {
		static char site;
		if (rgfxLogFirst(&site, reinterpret_cast<uintptr_t>(cmd)))
			rgfxLogLine(@"RGFX: -[MTLArgumentEncoder %s]: index %lu lies past the argument buffer, "
			            @"or in one the CPU cannot write; nothing written",
			            sel_getName(cmd), static_cast<unsigned long>(index));
		return nullptr;
	}
	return contents + start;
}

- (void)rgfxWord:(uint64_t)word atIndex:(NSUInteger)index cmd:(SEL)cmd
{
	if (uint8_t *at = [self rgfxAt:index size:sizeof(word) cmd:cmd])
		std::memcpy(at, &word, sizeof(word));
}

// --- the arguments -------------------------------------------------------------------

// The words a buffer and a texture leave are their identities, which a no-copy buffer's escape
// note covers (RgfxEscapes): the note goes, by this act, before the word is written.
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	if (RgfxIsResource(buffer))
		RgfxEscapes((RgfxResource *)buffer, RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER);
	// A buffer at no address, one the host refused, is a null pointer, whatever its offset.
	const uint64_t at = buffer != nil ? buffer.gpuAddress : 0;
	[self rgfxWord:at != 0 ? at + offset : 0 atIndex:index cmd:_cmd];
}

- (void)setBuffers:(const id<MTLBuffer> __nullable[__nonnull])buffers
           offsets:(const NSUInteger[__nonnull])offsets
         withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	if (RgfxIsResource(texture))
		RgfxEscapes((RgfxResource *)texture, RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER);
	[self rgfxWord:texture != nil ? resourceId(texture.gpuResourceID) : 0 atIndex:index cmd:_cmd];
}

- (void)setTextures:(const id<MTLTexture> __nullable[__nonnull])textures withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setTexture:textures[i] atIndex:range.location + i];
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	[self rgfxWord:sampler != nil ? resourceId(sampler.gpuResourceID) : 0 atIndex:index cmd:_cmd];
}

- (void)setSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
               withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setSamplerState:samplers[i] atIndex:range.location + i];
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline atIndex:(NSUInteger)index
{
	[self rgfxWord:pipeline != nil ? resourceId(pipeline.gpuResourceID) : 0 atIndex:index cmd:_cmd];
}

- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> __nullable[__nonnull])pipelines
                      withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setRenderPipelineState:pipelines[i] atIndex:range.location + i];
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline atIndex:(NSUInteger)index
{
	[self rgfxWord:pipeline != nil ? resourceId(pipeline.gpuResourceID) : 0 atIndex:index cmd:_cmd];
}

- (void)setComputePipelineStates:(const id<MTLComputePipelineState> __nullable[__nonnull])pipelines
                       withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setComputePipelineState:pipelines[i] atIndex:range.location + i];
}

// No x86 Mac holds a depth/stencil state in an argument buffer: this raises an unrecognized
// selector for every state, nil among them, and writes nothing, as the encoders of both x86
// Macs do, though each answers that it responds (the AMD 5300M's and the Intel 630's under
// macOS 26.7.1: oracle_bundle argbuf.ds.tex, .texnil and .nil; the Intel 630's encoder of a
// depth/stencil descriptor raises at a state's gpuResourceID instead, argbuf.ds.set). On an Apple
// GPU (rgfxAppleGPU) it writes nothing and raises nothing, as the M3 Max's encoders under macOS
// 27.0.1 do for a state and for nil, at a depth/stencil descriptor's index, beside a texture and a
// pointer, and on an encoder of one texture (oracle_bundle Apple argbuf.ds.set, .mixed, .tex,
// .texnil and .nil, 11-13).
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState atIndex:(NSUInteger)index
{
	if (!rgfxAppleGPU(self.device))
		[self doesNotRecognizeSelector:_cmd];
}

- (void)setDepthStencilStates:(const id<MTLDepthStencilState> __nullable[__nonnull])depthStencilStates
                    withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setDepthStencilState:depthStencilStates[i] atIndex:range.location + i];
}

// The buffer's gpuResourceID, the id the host's device numbered it by, as a pipeline's; 0 for nil.
- (void)setIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                         atIndex:(NSUInteger)index
{
	[self rgfxWord:indirectCommandBuffer != nil ? resourceId(indirectCommandBuffer.gpuResourceID) : 0
	       atIndex:index
	           cmd:_cmd];
}

- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> __nullable[__nonnull])buffers
                        withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setIndirectCommandBuffer:buffers[i] atIndex:range.location + i];
}

// The device makes no acceleration structure or intersection function table: only nil reaches
// these, which writes 0.
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                         atIndex:(NSUInteger)index
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
	[self rgfxWord:0 atIndex:index cmd:_cmd];
}

- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                             atIndex:(NSUInteger)index
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
	[self rgfxWord:0 atIndex:index cmd:_cmd];
}

- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                            withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setIntersectionFunctionTable:intersectionFunctionTables[i]
		                           atIndex:range.location + i];
}

// The table's gpuResourceID, the id the host's device numbered it by, as a pipeline's; 0 for nil
// (the AMD Radeon Pro 5300M writes its table's resource id, 8 bytes: macOS 26.7.1, oracle_fnptr).
// A kernel reads the table through it with no useResource:, as on the 5300M's with one.
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)visibleFunctionTable
                        atIndex:(NSUInteger)index
{
	[self rgfxWord:visibleFunctionTable != nil ? resourceId(visibleFunctionTable.gpuResourceID) : 0
	       atIndex:index
	           cmd:_cmd];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])visibleFunctionTables
                       withRange:(NSRange)range
{
	for (NSUInteger i = 0; i < range.length; i++)
		[self setVisibleFunctionTable:visibleFunctionTables[i] atIndex:range.location + i];
}

// Metal's encoder answers these names too, and writes with them the bytes its atIndex: and
// withRange: names write (measured: macOS 27, M3 Max).
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                       atBufferIndex:(NSUInteger)index
{
	[self setIntersectionFunctionTable:intersectionFunctionTable atIndex:index];
}

- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                      withBufferRange:(NSRange)range
{
	[self setIntersectionFunctionTables:intersectionFunctionTables withRange:range];
}

- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)index
{
	[self setVisibleFunctionTable:visibleFunctionTable atIndex:index];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])visibleFunctionTables
                 withBufferRange:(NSRange)range
{
	[self setVisibleFunctionTables:visibleFunctionTables withRange:range];
}

// --- constants and nested argument buffers --------------------------------------------

- (void *)constantDataAtIndex:(NSUInteger)index
{
	if (_argumentBuffer == nil || _argumentBuffer.contents == nullptr)
		return nullptr; // as plain Metal answers with no argument buffer set
	RgfxArgPlace place = {};
	const uint64_t at = index <= UINT32_MAX && _layout->place(static_cast<uint32_t>(index), &place)
	                        ? place.offset
	                        : 0;
	return static_cast<uint8_t *>(_argumentBuffer.contents) + _offset + at;
}

- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index
{
	RgfxArgPlace place = {};
	if (index > UINT32_MAX || !_layout->place(static_cast<uint32_t>(index), &place) ||
	    place.kind != RGFX_ARGUMENT_BUFFER || !place.nested)
		return nil; // no argument buffer at that index, as Metal answers
	return [[RgfxArgumentEncoder alloc] initWithLayout:place.nested
	                                            device:self.device
	                                        serializer:[self serializer]];
}

// --- MTLArgumentEncoderSPI ------------------------------------------------------------

// Metal's layout object of the encoder's arguments, which both x86 Macs' encoders answer (their
// driver's layout class, %spi-answers): nil, logged, since the encoder's layout is the host's and
// the device makes no layout object (newIndirectArgumentBufferLayoutWithStructType:).
- (id)layout
{
	RGFX_UNSUPPORTED("argument buffers of a layout object");
	return nil;
}

@end
