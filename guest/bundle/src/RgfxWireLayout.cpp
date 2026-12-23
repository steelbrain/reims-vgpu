/*
 * RgfxWireLayout: the wire's layout, asserted at the guest's own compile, for each architecture
 * the bundle is built for.
 *
 * reims_graphics_wire.h is generated from crates/reims-vgpu-graphics/src/wire.rs, which asserts
 * the same of its own structs. Each record has the size reims_graphics_wire_sizes.h pins at the
 * wire's version, so a header that disagrees with the sizes the guest and the host both rely on
 * fails the bundle's build here, not silently at run time on the wire.
 */

#include "reims_graphics_wire.h"

#define RGFX_WIRE_SIZE(T, n) static_assert(sizeof(T) == n, #T);
#include "reims_graphics_wire_sizes.h"
#undef RGFX_WIRE_SIZE

static_assert(RGFX_WIRE_SIZES_VERSION == RGFX_VERSION, "the sizes are another version's");

// The ring header's lines, one a cache line.
static_assert(__builtin_offsetof(RgfxRingHeader, consumer) == 0x40, "ring consumer line");
static_assert(__builtin_offsetof(RgfxRingHeader, consumer_idle) == 0x80, "ring consumer_idle line");
static_assert(__builtin_offsetof(RgfxRingHeader, armed) == 0xc0, "ring armed line");

static_assert(__builtin_offsetof(RgfxFormatAnswers, linear_alignment) == 0x3e,
              "RgfxFormatAnswers linear_alignment");
static_assert(__builtin_offsetof(RgfxDeviceInfo, formats) == 1432, "RgfxDeviceInfo formats");
static_assert(sizeof(RgfxDeviceInfo) ==
                  1432 + sizeof(RgfxFormatAnswers) * RGFX_DEVICE_INFO_FORMATS,
              "RgfxDeviceInfo ends with its formats");
static_assert(__builtin_offsetof(RgfxDeviceInfo, family_answers) == 976,
              "RgfxDeviceInfo family_answers");
static_assert(__builtin_offsetof(RgfxDeviceInfo, name) == 1112, "RgfxDeviceInfo name");
static_assert(__builtin_offsetof(RgfxRenderPipelineCreate, colors) == 128,
              "RgfxRenderPipelineCreate colors");

// What follows a record starts right after it.
static_assert(RGFX_LIBRARY_BYTES_OFFSET == sizeof(RgfxLibraryCreate), "library bytes offset");
static_assert(RGFX_OP_BODY_OFFSET == sizeof(RgfxOpHeader), "op body offset");
static_assert(RGFX_COMMAND_BUFFER_OPS_OFFSET == sizeof(RgfxCommandBuffer),
              "command-buffer ops offset");
static_assert(RGFX_RENDER_PASS_COLOR_OFFSET == sizeof(RgfxRenderPassDesc),
              "render pass colour offset");
static_assert(RGFX_OP_BLIT_FILL_TEXTURE_BYTES_OFFSET == sizeof(RgfxBlitOpFillTexture),
              "blit fill texture bytes offset");
