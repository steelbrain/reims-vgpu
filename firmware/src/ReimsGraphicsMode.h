/** @file
  The size of the one mode the option ROM offers. No UEFI in it, so that
  crates/reims-vgpu-graphics/tests/firmware_mode.rs compiles and runs it on
  the host.
**/

#ifndef REIMS_GRAPHICS_MODE_H_
#define REIMS_GRAPHICS_MODE_H_

#include <stdint.h>

#include "reims_graphics_wire.h"

//
// The mode used when the device names no connected display with a mode, or
// one whose framebuffer has no room.
//
#define REIMS_GRAPHICS_FALLBACK_WIDTH   1920
#define REIMS_GRAPHICS_FALLBACK_HEIGHT  1080

//
// The smallest mode firmware's console works on. EDK2's GraphicsConsoleDxe
// always offers a text mode of 80 columns by 25 rows, of glyphs 8 by 19
// pixels, and centres it: on a narrower or lower mode its left or top edge
// wraps below 0, and drawing a line of text reads past the glyphs and stops
// the firmware with a fault (edk2-stable202608). So 640x475 at least, here
// 640x480.
//
#define REIMS_GRAPHICS_MIN_WIDTH   640
#define REIMS_GRAPHICS_MIN_HEIGHT  480

//
// A scanout row's bytes are a multiple of this, as the guest's display kext
// lays them out, so the boot frame keeps its layout when the kext takes the
// display over.
//
#define REIMS_GRAPHICS_STRIDE_ALIGN  256

typedef struct {
  uint32_t  Width;
  uint32_t  Height;
  uint32_t  Stride;     // bytes
} REIMS_GRAPHICS_MODE;

/**
  Whether a framebuffer of Width by Height fits Room bytes, and its mode where
  it does.
**/
static inline int
ReimsGraphicsModeFits (
  uint64_t             Width,
  uint64_t             Height,
  uint64_t             Room,
  REIMS_GRAPHICS_MODE  *Mode
  )
{
  uint64_t  Stride;

  if ((Width == 0) || (Height == 0) || (Width > Room / 4) || (Height > Room)) {
    return 0;
  }

  Stride = (Width * 4 + REIMS_GRAPHICS_STRIDE_ALIGN - 1) &
           ~(uint64_t)(REIMS_GRAPHICS_STRIDE_ALIGN - 1);
  if ((Stride > UINT32_MAX) || (Height > Room / Stride)) {
    return 0;
  }

  Mode->Width  = (uint32_t)Width;
  Mode->Height = (uint32_t)Height;
  Mode->Stride = (uint32_t)Stride;
  return 1;
}

/**
  The mode to offer on a display that prefers Width by Height, 0 by 0 where
  none is known, with a framebuffer of RegionRoom bytes at most, and of
  RGFX_SCANOUT_SPAN at most, past which the host refuses a SET_SCANOUT.

  It is the display's own size. Where a side is below the smallest, as in a
  window a person or a tiling desktop made narrow, it is the smallest size of
  the display's shape that has both sides, which the window shows scaled down
  to fill it. Where that has no room it is the fallback. Returns 0 where the
  fallback has none either.
**/
static inline int
ReimsGraphicsChooseMode (
  uint64_t             Width,
  uint64_t             Height,
  uint64_t             RegionRoom,
  REIMS_GRAPHICS_MODE  *Mode
  )
{
  uint64_t  Room;

  Room = (RegionRoom < RGFX_SCANOUT_SPAN) ? RegionRoom : RGFX_SCANOUT_SPAN;
  if ((Width != 0) && (Height != 0) &&
      ((Width < REIMS_GRAPHICS_MIN_WIDTH) || (Height < REIMS_GRAPHICS_MIN_HEIGHT)))
  {
    if (Width * REIMS_GRAPHICS_MIN_HEIGHT <= Height * REIMS_GRAPHICS_MIN_WIDTH) {
      Height = (Height * REIMS_GRAPHICS_MIN_WIDTH + Width - 1) / Width;
      Width  = REIMS_GRAPHICS_MIN_WIDTH;
    } else {
      //
      // The width a whole number of glyphs.
      //
      Width  = ((Width * REIMS_GRAPHICS_MIN_HEIGHT + Height - 1) / Height + 7) & ~(uint64_t)7;
      Height = REIMS_GRAPHICS_MIN_HEIGHT;
    }
  }

  return ReimsGraphicsModeFits (Width, Height, Room, Mode) ||
         ReimsGraphicsModeFits (REIMS_GRAPHICS_FALLBACK_WIDTH, REIMS_GRAPHICS_FALLBACK_HEIGHT, Room, Mode);
}

#endif
