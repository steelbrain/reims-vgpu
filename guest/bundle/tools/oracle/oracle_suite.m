// Programs of metal2vulkan's conformance suite as an app runs them, for what the suite's replay on
// the runtime does not reach: it has no IOSurface and no guest bundle, so the device's caches of a
// surface, its first read-backs and the bundle's own refusals show only here.
//
//   oracle_suite DEVICE [CASE...]
// DEVICE is a substring of the device's name (`AMD`, `NVIDIA`, `Apple`), CASE a case's name; with
// none, every case runs. The cases, named as the suite's recordings are:
//   surface-cpu-and-gpu-in-turn    the CPU writes a surface under a lock, a kernel reads it, a draw
//                                  and a blit write parts of it, and the CPU reads it under a
//                                  read-only lock and under a full one
//   surface-through-two-textures   two textures over one surface, each reading what a draw or a
//                                  blit wrote through the other, on one queue and on two
//   surface-textures-made-between  textures made after the surface was written, and released right
//                                  behind the commit of their own writes
//   surfaces-by-turns              two surfaces filled, drawn over and read back by turns
//   creations-past-their-memory    textures over buffers and in a placement heap that end inside
//                                  the memory and past it
//   event-waits-that-end-unsignalled  waitUntilSignaledValue:timeoutMS: for values not reached
//   function-constants-of-other-types  constant values of another type than the function's
//   gpu-time-of-several-encoders   whether GPUStartTime and GPUEndTime lie around a moment between
//                                  a command buffer's encoders, and after its encoding
// A surface is 8 by 8 RGBA texels, its rows 256 bytes apart; what lies past a row's texels is
// left out. Each surface case runs once with Shared textures and once with Managed ones, whose
// lines start with `managed:`.
//
// Each line is `CASE/NODE=VALUE`, NODE the recording's own name for the answer: bytes in hex, a
// number, true or false, or a command buffer's status. `CASE=ran` ends a case, `=== all done` the
// run. oracle_suite.py compares the lines with the suite's recordings.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <unistd.h>

#import "oracle_say.h"

enum { kSide = 8, kTexels = kSide * 4, kRow = 256, kBytes = kRow * kSide, kMostSteps = 24 };
static const uint64_t kBoundMs = 10000;

static id<MTLDevice> gDevice;
static NSString *gCase;

static void answer(NSString *node, NSString *value) {
  say([NSString stringWithFormat:@"%@/%@", gCase, node].UTF8String, value);
}

static void truth(NSString *node, BOOL value) { answer(node, value ? @"true" : @"false"); }

static NSString *hex(const void *bytes, NSUInteger length) {
  NSMutableString *s = [NSMutableString stringWithCapacity:2 * length];
  for (NSUInteger i = 0; i < length; i++) [s appendFormat:@"%02x", ((const uint8_t *)bytes)[i]];
  return s;
}

// The function constants' kernel, and what draws a rectangle and reads a texture's texels: the
// suite's own shaders.
static NSString *const kSource =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"constant uint optional_count [[function_constant(0)]];\n"
    @"constant bool has_extra [[function_constant(1)]];\n"
    @"constant float vertex_scale [[function_constant(2)]];\n"
    @"kernel void guarded(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
    @"  out[tid] = is_function_constant_defined(optional_count) ? optional_count : 7u;\n"
    @"}\n"
    @"kernel void gated(device uint *out [[buffer(0)]],\n"
    @"                  device const uint *extra [[buffer(1), function_constant(has_extra)]],\n"
    @"                  uint tid [[thread_position_in_grid]]) {\n"
    @"  out[tid] = has_extra ? extra[tid] : 2u;\n"
    @"}\n"
    @"vertex float4 scaled(uint vid [[vertex_id]]) {\n"
    @"  return float4(float(vid & 1u) * vertex_scale, float(vid >> 1), 0.0f, 1.0f);\n"
    @"}\n"
    @"struct VOut { float4 position [[position]]; };\n"
    @"vertex VOut rect(uint vid [[vertex_id]], const device float4 &r [[buffer(0)]]) {\n"
    @"  bool right = vid == 1u || vid == 3u || vid == 4u;\n"
    @"  bool up = vid == 2u || vid == 4u || vid == 5u;\n"
    @"  VOut out;\n"
    @"  float2 at = float2(right ? 1.0 : 0.0, up ? 1.0 : 0.0);\n"
    @"  out.position = float4(mix(r.xy, r.zw, at), 0.25, 1.0);\n"
    @"  return out;\n"
    @"}\n"
    @"fragment float4 colour(const device float4 &c [[buffer(0)]]) { return c; }\n"
    @"kernel void texels(texture2d<float, access::read> t [[texture(0)]],\n"
    @"                   device uint *out [[buffer(0)]],\n"
    @"                   uint2 p [[thread_position_in_grid]]) {\n"
    @"  out[p.y * 8u + p.x] = pack_float_to_unorm4x8(t.read(p));\n"
    @"}\n";

static id<MTLLibrary> library(void) {
  static id<MTLLibrary> made;
  if (made == nil) {
    NSError *error = nil;
    made = [gDevice newLibraryWithSource:kSource options:nil error:&error];
    if (made == nil) {
      say("failed.library", error.localizedDescription);
      exit(1);
    }
  }
  return made;
}

static id<MTLComputePipelineState> kernelState(id<MTLFunction> function) {
  NSError *error = nil;
  id<MTLComputePipelineState> state = nil;
  if (function != nil) state = [gDevice newComputePipelineStateWithFunction:function error:&error];
  return state;
}

// ---- The surface programs ----

typedef struct { uint32_t x, y, width, height; } Area;

typedef enum {
  kMake, kRelease, kCpuWrites, kCpuReads, kCpuReadsForWriting, kDraw, kCopy, kKernel
} Op;

// One step: `on` is a texture's number, or a surface's for the CPU's steps; `of` a surface's for
// kMake, a queue's for the GPU's.
typedef struct {
  Op op;
  int on;
  int of;
  uint8_t turn;
  Area rect;
} Step;

static const Step kInTurn[] = {
    {kMake, 0, 0},
    {kCpuWrites, 0, 0, 1, {0, 0, 8, 8}},
    {kKernel, 0, 0},
    {kDraw, 0, 0, 2, {2, 1, 6, 5}},
    {kCpuReads, 0},
    {kCpuWrites, 0, 0, 3, {0, 4, 4, 4}},
    {kKernel, 0, 0},
    {kCpuReadsForWriting, 0},
    {kCopy, 0, 0, 4, {4, 5, 4, 3}},
    {kKernel, 0, 0},
    {kDraw, 0, 0, 5, {0, 0, 1, 8}},
    {kCpuReads, 0},
    {kCpuReads, 0},
    {kCpuWrites, 0, 0, 6, {7, 7, 1, 1}},
    {kDraw, 0, 0, 7, {6, 7, 1, 1}},
    {kCpuReadsForWriting, 0},
};

static const Step kTwoTextures[] = {
    {kMake, 0, 0},
    {kMake, 1, 0},
    {kCpuWrites, 0, 0, 1, {0, 0, 8, 8}},
    {kDraw, 0, 0, 2, {0, 0, 5, 5}},
    {kKernel, 1, 0},
    {kCopy, 1, 0, 3, {3, 3, 5, 5}},
    {kKernel, 0, 0},
    {kDraw, 0, 1, 4, {6, 0, 2, 2}},
    {kKernel, 1, 0},
    {kCopy, 1, 1, 5, {0, 6, 2, 2}},
    {kDraw, 0, 0, 6, {0, 7, 8, 1}},
    {kKernel, 1, 1},
    {kCpuWrites, 0, 0, 7, {4, 4, 1, 1}},
    {kKernel, 0, 0},
    {kKernel, 1, 1},
    {kCpuReads, 0},
};

static const Step kMadeBetween[] = {
    {kCpuWrites, 0, 0, 1, {0, 0, 8, 8}},
    {kMake, 0, 0},
    {kKernel, 0, 0},
    {kDraw, 0, 0, 2, {1, 1, 7, 3}},
    {kRelease, 0},
    {kMake, 1, 0},
    {kKernel, 1, 0},
    {kCpuWrites, 0, 0, 3, {0, 5, 8, 2}},
    {kRelease, 1},
    {kCpuReads, 0},
    {kMake, 0, 0},
    {kKernel, 0, 0},
    {kCopy, 0, 0, 4, {7, 0, 1, 8}},
    {kRelease, 0},
    {kCpuReads, 0},
};

static const Step kTwoSurfaces[] = {
    {kMake, 0, 0},
    {kMake, 1, 1},
    {kCpuWrites, 0, 0, 1, {0, 0, 8, 8}},
    {kKernel, 0, 0},
    {kDraw, 0, 0, 2, {0, 6, 8, 2}},
    {kCpuWrites, 1, 0, 3, {0, 0, 8, 8}},
    {kKernel, 1, 0},
    {kDraw, 1, 0, 4, {0, 6, 8, 2}},
    {kCpuReads, 0},
    {kCpuWrites, 0, 0, 5, {0, 0, 8, 8}},
    {kKernel, 0, 0},
    {kDraw, 0, 0, 6, {0, 6, 8, 2}},
    {kCpuReads, 1},
    {kCpuWrites, 1, 0, 7, {0, 0, 8, 8}},
    {kKernel, 1, 0},
    {kDraw, 1, 0, 8, {0, 6, 8, 2}},
    {kKernel, 0, 0},
    {kCpuReads, 0},
    {kCpuReads, 1},
};

// The texels the CPU or a blit writes into `rect` in `turn`, its rows one after the other: each
// holds its own place.
static NSData *texelsOf(uint8_t turn, Area rect) {
  NSMutableData *bytes = [NSMutableData data];
  for (uint32_t y = rect.y; y < rect.y + rect.height; y++) {
    for (uint32_t x = rect.x; x < rect.x + rect.width; x++) {
      uint8_t texel[4] = {turn, 0x10 + x, 0x20 + y, 0x80 + turn};
      [bytes appendBytes:texel length:4];
    }
  }
  return bytes;
}

static IOSurfaceRef newSurface(void) {
  NSDictionary *p = @{
    (id)kIOSurfaceWidth : @(kSide),
    (id)kIOSurfaceHeight : @(kSide),
    (id)kIOSurfaceBytesPerElement : @4,
    (id)kIOSurfaceBytesPerRow : @(kRow),
    (id)kIOSurfacePixelFormat : @((uint32_t)'RGBA'),
  };
  IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)p);
  if (s == NULL || IOSurfaceGetBytesPerRow(s) != kRow || IOSurfaceGetAllocSize(s) < kBytes) {
    say("failed.surface", s == NULL ? @"nil" : @"not laid out as asked");
    exit(1);
  }
  IOSurfaceLock(s, 0, NULL);
  memset(IOSurfaceGetBaseAddress(s), 0, IOSurfaceGetAllocSize(s));
  IOSurfaceUnlock(s, 0, NULL);
  return s;
}

// Waits for each command buffer; answers whether every one completed.
static BOOL settle(NSMutableArray<id<MTLCommandBuffer>> *committed) {
  BOOL good = YES;
  for (id<MTLCommandBuffer> cb in committed) {
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      answer(@"failed-command-buffer", cb.error.localizedDescription ?: statusName(cb.status));
      good = NO;
    }
  }
  [committed removeAllObjects];
  return good;
}

static void runSurfaces(const Step *steps, NSUInteger count, MTLStorageMode storage) {
  id<MTLCommandQueue> queues[2] = {[gDevice newCommandQueue], [gDevice newCommandQueue]};
  IOSurfaceRef surfaces[2] = {newSurface(), newSurface()};
  __strong id<MTLTexture> textures[2] = {nil, nil};
  __strong id<MTLBuffer> results[kMostSteps] = {nil};
  NSMutableArray<NSString *> *reads = [NSMutableArray array];
  NSMutableArray<id<MTLCommandBuffer>> *committed = [NSMutableArray array];

  MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = [library() newFunctionWithName:@"rect"];
  d.fragmentFunction = [library() newFunctionWithName:@"colour"];
  d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
  NSError *error = nil;
  id<MTLRenderPipelineState> drawing = [gDevice newRenderPipelineStateWithDescriptor:d
                                                                               error:&error];
  id<MTLComputePipelineState> reading =
      kernelState([library() newFunctionWithName:@"texels"]);
  if (drawing == nil || reading == nil) {
    answer(@"failed-pipeline", error.localizedDescription ?: @"nil");
    return;
  }

  int lastQueue = 0;
  BOOL good = YES;
  for (NSUInteger at = 0; at < count && good; at++) {
    // A pool a step, so that a released texture is gone, and only its command buffer holds it.
    @autoreleasepool {
      const Step s = steps[at];
      BOOL onGpu = s.op == kDraw || s.op == kCopy || s.op == kKernel;
      BOOL onCpu = s.op == kCpuWrites || s.op == kCpuReads || s.op == kCpuReadsForWriting;
      // The CPU, and a command buffer of another queue, follow every one before them.
      if (onCpu || (onGpu && s.of != lastQueue)) good = settle(committed);
      if (onGpu) lastQueue = s.of;
      if (!good) break;
      id<MTLCommandBuffer> cb = onGpu ? [queues[s.of] commandBuffer] : nil;
      switch (s.op) {
        case kMake: {
          MTLTextureDescriptor *t =
              [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:kSide
                                                                height:kSide
                                                             mipmapped:NO];
          t.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
          t.storageMode = storage;
          textures[s.on] = [gDevice newTextureWithDescriptor:t iosurface:surfaces[s.of] plane:0];
          if (textures[s.on] == nil) {
            answer([NSString stringWithFormat:@"failed-step-%lu", (unsigned long)at], @"nil");
            good = NO;
          }
          break;
        }
        case kRelease:
          textures[s.on] = nil;
          break;
        case kCpuWrites: {
          NSData *bytes = texelsOf(s.turn, s.rect);
          NSUInteger row = s.rect.width * 4;
          IOSurfaceLock(surfaces[s.on], 0, NULL);
          uint8_t *base = IOSurfaceGetBaseAddress(surfaces[s.on]);
          for (NSUInteger y = 0; y < s.rect.height; y++)
            memcpy(base + (s.rect.y + y) * kRow + s.rect.x * 4,
                   (const uint8_t *)bytes.bytes + y * row, row);
          IOSurfaceUnlock(surfaces[s.on], 0, NULL);
          break;
        }
        case kCpuReads:
        case kCpuReadsForWriting: {
          IOSurfaceLockOptions options = s.op == kCpuReads ? kIOSurfaceLockReadOnly : 0;
          uint8_t held[kSide * kTexels];
          IOSurfaceLock(surfaces[s.on], options, NULL);
          const uint8_t *base = IOSurfaceGetBaseAddress(surfaces[s.on]);
          for (NSUInteger y = 0; y < kSide; y++)
            memcpy(held + y * kTexels, base + y * kRow, kTexels);
          IOSurfaceUnlock(surfaces[s.on], options, NULL);
          answer([NSString stringWithFormat:@"surface/step-%lu/cpu-reads-surface-%d",
                                            (unsigned long)at, s.on],
                 hex(held, sizeof(held)));
          break;
        }
        case kDraw: {
          float x0 = 2.0f * s.rect.x / kSide - 1, x1 = 2.0f * (s.rect.x + s.rect.width) / kSide - 1;
          float y0 = 1 - 2.0f * s.rect.y / kSide,
                y1 = 1 - 2.0f * (s.rect.y + s.rect.height) / kSide;
          float words[8] = {x0,
                            y0,
                            x1,
                            y1,
                            (0xF0 - s.turn) / 255.0f,
                            (0xE0 + s.turn) / 255.0f,
                            s.turn / 255.0f,
                            1};
          id<MTLBuffer> from = [gDevice newBufferWithBytes:words
                                                    length:sizeof(words)
                                                   options:MTLResourceStorageModeShared];
          MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
          pass.colorAttachments[0].texture = textures[s.on];
          pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
          pass.colorAttachments[0].storeAction = MTLStoreActionStore;
          id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
          [e setRenderPipelineState:drawing];
          [e setVertexBuffer:from offset:0 atIndex:0];
          [e setFragmentBuffer:from offset:16 atIndex:0];
          [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
          [e endEncoding];
          break;
        }
        case kCopy: {
          NSData *bytes = texelsOf(s.turn, s.rect);
          id<MTLBuffer> from = [gDevice newBufferWithBytes:bytes.bytes
                                                    length:bytes.length
                                                   options:MTLResourceStorageModeShared];
          id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
          [e copyFromBuffer:from
                     sourceOffset:0
                sourceBytesPerRow:s.rect.width * 4
              sourceBytesPerImage:bytes.length
                       sourceSize:MTLSizeMake(s.rect.width, s.rect.height, 1)
                        toTexture:textures[s.on]
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(s.rect.x, s.rect.y, 0)];
          [e endEncoding];
          break;
        }
        case kKernel: {
          results[at] = [gDevice newBufferWithLength:kSide * kTexels
                                             options:MTLResourceStorageModeShared];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:reading];
          [e setTexture:textures[s.on] atIndex:0];
          [e setBuffer:results[at] offset:0 atIndex:0];
          [e dispatchThreads:MTLSizeMake(kSide, kSide, 1)
              threadsPerThreadgroup:MTLSizeMake(kSide, kSide, 1)];
          [e endEncoding];
          break;
        }
      }
      if (onGpu) {
        [cb commit];
        [committed addObject:cb];
      }
    }
  }
  if (settle(committed) && good) {
    for (NSUInteger at = 0; at < count; at++) {
      if (steps[at].op != kKernel) continue;
      answer([NSString stringWithFormat:@"surface/step-%lu/kernel-reads-texture-%d",
                                        (unsigned long)at, steps[at].on],
             hex(results[at].contents, kSide * kTexels));
    }
  }
  CFRelease(surfaces[0]);
  CFRelease(surfaces[1]);
}

// ---- The creations past their memory ----

// A 64-texel wide RGBA8Unorm texture of `rows` rows, or a texture buffer of `texels` texels.
static MTLTextureDescriptor *described(NSUInteger texels, NSUInteger rows, MTLStorageMode storage) {
  MTLTextureDescriptor *d =
      rows == 0
          ? [MTLTextureDescriptor
                textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:texels
                                       resourceOptions:(MTLResourceOptions)storage
                                                       << MTLResourceStorageModeShift
                                                 usage:MTLTextureUsageShaderRead]
          : [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:64
                                                              height:rows
                                                           mipmapped:NO];
  d.usage = MTLTextureUsageShaderRead;
  d.storageMode = storage;
  return d;
}

static void runCreations(void) {
  static const struct {
    const char *name;
    NSUInteger length, texels, rows, offset;
  } places[] = {
      {"texels/to-the-last-byte", 16384, 64, 0, 16384 - 256},
      {"texels/past-the-last-byte", 16384, 128, 0, 16384 - 256},
      {"rows/to-the-last-byte", 16384, 0, 63, 256},
      {"rows/one-past-the-last-byte", 16384, 0, 64, 256},
      {"rows/inside-a-short-buffer", 20000, 0, 78, 0},
      {"rows/past-a-short-buffers-allocation", 20000, 0, 129, 0},
  };
  id<MTLTexture> held = nil;
  for (NSUInteger i = 0; i < sizeof(places) / sizeof(places[0]); i++) {
    id<MTLBuffer> buffer = [gDevice newBufferWithLength:places[i].length
                                                options:MTLResourceStorageModeShared];
    for (NSUInteger b = 0; b < places[i].length; b++)
      ((uint8_t *)buffer.contents)[b] = b % 251 + 1;
    MTLTextureDescriptor *d = described(places[i].texels, places[i].rows, MTLStorageModeShared);
    id<MTLTexture> made =
        [buffer newTextureWithDescriptor:d
                                  offset:places[i].offset
                             bytesPerRow:places[i].rows ? 256 : places[i].texels * 4];
    truth([NSString stringWithFormat:@"probe/%s/made", places[i].name], made != nil);
    if (i == 2) held = made;
  }
  MTLHeapDescriptor *h = [MTLHeapDescriptor new];
  h.type = MTLHeapTypePlacement;
  h.storageMode = MTLStorageModePrivate;
  h.size = 64 << 10;
  id<MTLHeap> heap = [gDevice newHeapWithDescriptor:h];
  MTLTextureDescriptor *d = described(1024, 0, MTLStorageModePrivate);
  MTLSizeAndAlign fits = [gDevice heapTextureSizeAndAlignWithDescriptor:d];
  if (heap == nil || fits.align == 0) {
    answer(@"failed-heap", @"nil");
  } else {
    NSUInteger last = (h.size - fits.size) / fits.align * fits.align;
    truth(@"probe/heap/texels/last-place/made",
          [heap newTextureWithDescriptor:d offset:last] != nil);
    truth(@"probe/heap/texels/past-its-end/made",
          [heap newTextureWithDescriptor:d offset:last + fits.align] != nil);
  }
  uint8_t *bytes = calloc(63, 256);
  [held getBytes:bytes bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 63) mipmapLevel:0];
  answer(@"probe/rows/to-the-last-byte/read-back", hex(bytes, 63 * 256));
  free(bytes);
}

// ---- The waits that end unsignalled ----

static void runWaits(void) {
  id<MTLSharedEvent> event = [gDevice newSharedEvent];
  truth(@"probe/new/no-timeout/for-1", [event waitUntilSignaledValue:1 timeoutMS:0]);
  truth(@"probe/new/short/for-1", [event waitUntilSignaledValue:1 timeoutMS:20]);
  answer(@"probe/new/value", @(event.signaledValue).stringValue);
  event.signaledValue = 1;
  truth(@"probe/at-1/no-timeout/for-1", [event waitUntilSignaledValue:1 timeoutMS:0]);
  truth(@"probe/at-1/no-timeout/for-2", [event waitUntilSignaledValue:2 timeoutMS:0]);
  __block BOOL of2 = NO, of3 = NO;
  dispatch_semaphore_t told2 = dispatch_semaphore_create(0), told3 = dispatch_semaphore_create(0);
  [NSThread detachNewThreadWithBlock:^{
    of2 = [event waitUntilSignaledValue:2 timeoutMS:kBoundMs];
    dispatch_semaphore_signal(told2);
  }];
  [NSThread detachNewThreadWithBlock:^{
    of3 = [event waitUntilSignaledValue:3 timeoutMS:kBoundMs];
    dispatch_semaphore_signal(told3);
  }];
  event.signaledValue = 2;
  dispatch_semaphore_wait(told2, DISPATCH_TIME_FOREVER);
  BOOL waits = dispatch_semaphore_wait(told3, DISPATCH_TIME_NOW) != 0;
  event.signaledValue = 3;
  // One that ended early has told already.
  if (waits) dispatch_semaphore_wait(told3, DISPATCH_TIME_FOREVER);
  truth(@"probe/two-threads/for-2/at-2", of2);
  truth(@"probe/two-threads/for-3/still-waits-at-2", waits);
  truth(@"probe/two-threads/for-3/at-3", of3);
  id<MTLCommandBuffer> cb = [[gDevice newCommandQueue] commandBuffer];
  [cb encodeSignalEvent:event value:4];
  [cb commit];
  [cb waitUntilCompleted];
  truth(@"probe/signalled-by-the-gpu/for-4", [event waitUntilSignaledValue:4 timeoutMS:kBoundMs]);
  truth(@"probe/at-4/no-timeout/for-5", [event waitUntilSignaledValue:5 timeoutMS:0]);
  answer(@"probe/at-4/value", @(event.signaledValue).stringValue);
}

// ---- The function constants of other types ----

static void constantRow(NSString *name, void (^set)(MTLFunctionConstantValues *)) {
  MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
  set(values);
  NSError *error = nil;
  id<MTLFunction> f = [library() newFunctionWithName:@"guarded" constantValues:values error:&error];
  id<MTLComputePipelineState> state = kernelState(f);
  truth([name stringByAppendingString:@"/creation-refused"], state == nil);
  if (state == nil) return;
  id<MTLBuffer> out = [gDevice newBufferWithLength:32 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [[gDevice newCommandQueue] commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:state];
  [e setBuffer:out offset:0 atIndex:0];
  [e dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  answer([name stringByAppendingString:@"/status"], statusName(cb.status));
  answer([name stringByAppendingString:@"/words"], hex(out.contents, 32));
}

static void runConstants(void) {
  static const uint32_t five = 5;
  static const float real = 5;
  static const bool yes = true;
  constantRow(@"by-index/a-float", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&real type:MTLDataTypeFloat atIndex:0];
  });
  constantRow(@"by-index/an-int", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&five type:MTLDataTypeInt atIndex:0];
  });
  constantRow(@"by-index/a-bool", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&yes type:MTLDataTypeBool atIndex:0];
  });
  constantRow(@"by-index/its-own", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&five type:MTLDataTypeUInt atIndex:0];
  });
  constantRow(@"by-name/a-float", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&real type:MTLDataTypeFloat withName:@"optional_count"];
  });
  constantRow(@"by-name/its-own", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&five type:MTLDataTypeUInt withName:@"optional_count"];
  });
  constantRow(@"one-the-kernel-does-not-read", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&real type:MTLDataTypeFloat atIndex:2];
  });
  constantRow(@"an-index-the-library-lacks", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&five type:MTLDataTypeUInt atIndex:40];
  });
  constantRow(@"a-name-the-library-lacks", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&five type:MTLDataTypeUInt withName:@"no_such_constant"];
  });
  constantRow(@"a-float-then-its-own", ^(MTLFunctionConstantValues *v) {
    [v setConstantValue:&real type:MTLDataTypeFloat atIndex:0];
    [v setConstantValue:&five type:MTLDataTypeUInt atIndex:0];
  });
}

// ---- The GPU time of several encoders ----

static double hostSeconds(void) {
  mach_timebase_info_data_t base;
  mach_timebase_info(&base);
  return (double)mach_absolute_time() * base.numer / base.denom / 1e9;
}

static void fillTwice(id<MTLCommandBuffer> cb, id<MTLBuffer> into) {
  for (int i = 0; i < 2; i++) {
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e fillBuffer:into range:NSMakeRange(0, into.length) value:1];
    [e endEncoding];
  }
}

static double momentAmid(useconds_t pause) {
  usleep(pause);
  double moment = hostSeconds();
  usleep(pause);
  return moment;
}

static void runTimes(void) {
  id<MTLCommandQueue> queue = [gDevice newCommandQueue];
  id<MTLBuffer> into = [gDevice newBufferWithLength:16 options:MTLResourceStorageModePrivate];
  id<MTLSharedEvent> reached = [gDevice newSharedEvent], goOn = [gDevice newSharedEvent];
  id<MTLCommandBuffer> held = [queue commandBuffer];
  fillTwice(held, into);
  [held encodeSignalEvent:reached value:1];
  [held encodeWaitForEvent:goOn value:1];
  fillTwice(held, into);
  [held commit];
  BOOL ran = [reached waitUntilSignaledValue:1 timeoutMS:kBoundMs];
  double moment = momentAmid(75000);
  goOn.signaledValue = 1;
  [held waitUntilCompleted];
  if (!ran) answer(@"failed-event", @"the first encoders' signal did not come");
  truth(@"order/spans-a-wait-between-its-encoders",
        held.GPUStartTime > 0 && held.GPUStartTime <= moment && moment <= held.GPUEndTime);
  printf("# held: begins %.3f ms before the moment, ends %.3f ms after it\n",
         (moment - held.GPUStartTime) * 1e3, (held.GPUEndTime - moment) * 1e3);
  id<MTLCommandBuffer> paused = [queue commandBuffer];
  fillTwice(paused, into);
  moment = momentAmid(10000);
  fillTwice(paused, into);
  [paused commit];
  [paused waitUntilCompleted];
  truth(@"order/begins-after-a-pause-between-encoders",
        moment <= paused.GPUStartTime && paused.GPUStartTime <= paused.GPUEndTime);
  printf("# paused: begins %.3f ms after the moment, takes %.3f ms\n",
         (paused.GPUStartTime - moment) * 1e3, (paused.GPUEndTime - paused.GPUStartTime) * 1e3);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: oracle_suite DEVICE [CASE...]\n");
    return 2;
  }
  @autoreleasepool {
    gDevice = pickDevice(argv[1]);
    if (gDevice == nil) {
      fprintf(stderr, "no Metal device matching '%s'\n", argv[1]);
      return 2;
    }
    printf("# oracle_suite on \"%s\" (unified memory %d), macOS %s\n", gDevice.name.UTF8String,
           gDevice.hasUnifiedMemory, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
#define SURFACES(steps, storage) \
  ^{ runSurfaces(steps, sizeof(steps) / sizeof(steps[0]), storage); }
#define BOTH(name, steps)                               \
  @[ @name, SURFACES(steps, MTLStorageModeShared) ],    \
      @[ @"managed:" name, SURFACES(steps, MTLStorageModeManaged) ]
    NSArray *cases = @[
      BOTH("surface-cpu-and-gpu-in-turn", kInTurn),
      BOTH("surface-through-two-textures", kTwoTextures),
      BOTH("surface-textures-made-between", kMadeBetween),
      BOTH("surfaces-by-turns", kTwoSurfaces),
      @[ @"creations-past-their-memory", ^{ runCreations(); } ],
      @[ @"event-waits-that-end-unsignalled", ^{ runWaits(); } ],
      @[ @"function-constants-of-other-types", ^{ runConstants(); } ],
      @[ @"gpu-time-of-several-encoders", ^{ runTimes(); } ],
    ];
    for (NSArray *c in cases) {
      gCase = c[0];
      BOOL asked = argc == 2;
      for (int i = 2; i < argc; i++)
        asked |= [[gCase componentsSeparatedByString:@":"].lastObject isEqualToString:@(argv[i])];
      if (!asked) continue;
      // A case that hangs ends the run, its name the last line's.
      say("begins", gCase);
      alarm(60);
      @autoreleasepool {
        ((void (^)(void))c[1])();
      }
      alarm(0);
      say(gCase.UTF8String, @"ran");
    }
    printf("=== all done\n");
  }
  return 0;
}
