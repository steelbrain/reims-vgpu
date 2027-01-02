// RgfxBootPicture: the logo and progress bar the scanout holds from the firmware until the display
// first shows a surface, kept whole when a mode lays the scanout out anew.
//
// The option ROM's framebuffer is the scanout's head (firmware/), in the size the display had as
// the firmware started. The first mode IOFramebuffer sets, as WindowServer opens the framebuffer,
// has the size the display has by then: another one where the host's window was resized or
// maximized meanwhile. The display would read the same bytes with other rows, and show the picture
// as stripes until the first frame of the desktop. So a mode that has other rows moves the picture:
// it is copied out of the scanout, the scanout is blanked in the rows it had, the display is given
// its new rows, and the picture goes back in those. The copy is made at the size it goes back in,
// the one the host's window showed it at (rgfxPictureFit), so the person sees no change but black
// for as long as the last three steps take.
//
// Nothing else draws there meanwhile: IOFramebuffer has the kernel's console let go of the screen
// before it enables the controller, and hands it the new rows after (IOFramebuffer::newUserClient,
// open and findConsole, read from IOGraphics' open source; initialize_screen, from xnu's).
//
// An arm64 guest's kext moves nothing. Its display starts long before WindowServer, and no one takes
// the screen from the kernel's console then, whose rows stay the boot arguments'. So the host keeps
// the firmware's rows, which picture and console are both in, until the display shows a surface
// (waits). WindowServer asks such a display, as it starts, for the surface it shows, and gets the
// picture as one, in the size of the display's mode (ReimsGraphics::get_displayed_surface).
//
// Header-only and free of the kernel's headers, so its native test (tests/boot_picture_test.cpp)
// builds it as the kext does.
//
// Our own code.
#ifndef RGFX_BOOT_PICTURE_HPP_
#define RGFX_BOOT_PICTURE_HPP_

#include <stdint.h>
#include <string.h>

#include "RgfxBootConsole.hpp"

// How a scanout of 32-bit pixels lies in memory.
struct RgfxRows {
	uint32_t width;
	uint32_t height;
	uint32_t rowBytes;

	uint64_t bytes() const { return static_cast<uint64_t>(rowBytes) * height; }
	bool operator==(const RgfxRows &o) const
	{
		return width == o.width && height == o.height && rowBytes == o.rowBytes;
	}
};

// Where a picture of `from`'s size goes in `to`: as the host's window fits a boot mode into its
// area (reims-vgpu-window's geometry::fit), unscaled where less than a step of the window's modes
// is left, over the whole where the shapes are a step apart at most, and else as large as it fits,
// centred.
struct RgfxPictureFit {
	uint32_t x, y, width, height;
};

constexpr uint32_t kRgfxModeWidthStep = 16, kRgfxModeHeightStep = 2;

inline RgfxPictureFit rgfxPictureFit(const RgfxRows &from, const RgfxRows &to)
{
	if (from.width <= to.width && from.height <= to.height &&
	    to.width - from.width < kRgfxModeWidthStep && to.height - from.height < kRgfxModeHeightStep)
		return {0, 0, from.width, from.height};
	const uint64_t high = static_cast<uint64_t>(from.height) * to.width,
	               wide = static_cast<uint64_t>(from.width) * to.height;
	const uint64_t apart = high > wide ? high - wide : wide - high;
	if (apart < static_cast<uint64_t>(kRgfxModeHeightStep) * to.width)
		return {0, 0, to.width, to.height};
	// Not 0: `from.width` and `from.height`, a picture's that is held (RgfxBootPicture::boots).
	uint32_t width = to.width, height = to.height;
	if (high <= wide)
		height = static_cast<uint32_t>((high + from.width / 2) / from.width);
	else
		width = static_cast<uint32_t>((wide + from.height / 2) / from.height);
	width = width ? width : 1;
	height = height ? height : 1;
	return {(to.width - width) / 2, (to.height - height) / 2, width, height};
}

// The box of the fitted picture that is not black all over, in the pixels of the new rows: what is
// copied. A boot's is its logo and bar.
struct RgfxPictureBox {
	uint32_t x, y, width, height;

	uint64_t bytes() const { return static_cast<uint64_t>(width) * height * 4; }
};

// The source pixels along one side that the fitted pixel `at` of `count` lies between, of `size`:
// the first of the two, and in `*part` how far it is to the next, of 256.
inline uint32_t rgfxPictureSample(uint32_t at, uint32_t size, uint32_t count, uint32_t *part)
{
	// Not 0: `count`, a fitted side, 1 at least (rgfxPictureFit).
	const uint64_t step = (static_cast<uint64_t>(size) << 32) / count;
	const uint64_t middle = (2 * static_cast<uint64_t>(at) + 1) * step / 2, half = 1ull << 31;
	const uint64_t from = middle > half ? middle - half : 0;
	const uint32_t first = static_cast<uint32_t>(from >> 32);
	*part = first + 1 < size ? static_cast<uint32_t>(from >> 24) & 0xff : 0;
	return first < size ? first : size - 1;
}

inline const uint32_t *rgfxPictureRow(const uint8_t *scanout, const RgfxRows &rows, uint32_t y)
{
	return reinterpret_cast<const uint32_t *>(scanout + static_cast<uint64_t>(y) * rows.rowBytes);
}

// The box in `to` of the picture `scanout` holds in `from`'s rows; none (0 x 0) where it is black.
inline RgfxPictureBox rgfxPictureBox(const uint8_t *scanout, const RgfxRows &from,
                                     const RgfxPictureFit &fit)
{
	uint32_t left = from.width, right = 0, top = from.height, bottom = 0;
	for (uint32_t y = 0; y < from.height; y++) {
		const uint32_t *row = rgfxPictureRow(scanout, from, y);
		for (uint32_t x = 0; x < from.width; x++) {
			if (!(row[x] & 0x00ffffff))
				continue;
			left = x < left ? x : left;
			right = x + 1 > right ? x + 1 : right;
			top = y < top ? y : top;
			bottom = y + 1;
		}
	}
	if (!right)
		return {};
	// Each side one source pixel out, whose blend reaches in, and rounded outward.
	// Not 0: `size`, a side of the picture, which has a pixel that is not black.
	const auto low = [](uint32_t at, uint32_t size, uint32_t count) {
		return at ? static_cast<uint32_t>(static_cast<uint64_t>(at - 1) * count / size) : 0;
	};
	const auto high = [](uint32_t at, uint32_t size, uint32_t count) {
		const uint64_t end = (static_cast<uint64_t>(at) + 1) * count / size + 1;
		return end < count ? static_cast<uint32_t>(end) : count;
	};
	const uint32_t x = low(left, from.width, fit.width), y = low(top, from.height, fit.height);
	return {fit.x + x, fit.y + y, high(right, from.width, fit.width) - x,
	        high(bottom, from.height, fit.height) - y};
}

// `a` and `b` blended, `part` of 256 of the way to `b`, each byte of its own.
inline uint32_t rgfxPictureBlend(uint32_t a, uint32_t b, uint32_t part)
{
	const uint32_t even = 0x00ff00ff, rest = 256 - part;
	return (((a & even) * rest + (b & even) * part) >> 8 & even) |
	       (((a >> 8 & even) * rest + (b >> 8 & even) * part) & ~even);
}

// Copies the box out of `scanout`, laid out as `from`, to `kept`, `box.bytes()` of it, at the size
// it is fitted to: each pixel between the four nearest, as the window's sampler reads them.
inline void rgfxTakePicture(const uint8_t *scanout, const RgfxRows &from, const RgfxPictureFit &fit,
                            const RgfxPictureBox &box, uint32_t *kept)
{
	for (uint32_t y = 0; y < box.height; y++) {
		uint32_t down = 0;
		const uint32_t sy = rgfxPictureSample(box.y - fit.y + y, from.height, fit.height, &down);
		const uint32_t *upper = rgfxPictureRow(scanout, from, sy);
		const uint32_t *lower = down ? rgfxPictureRow(scanout, from, sy + 1) : upper;
		for (uint32_t x = 0; x < box.width; x++) {
			uint32_t on = 0;
			const uint32_t sx = rgfxPictureSample(box.x - fit.x + x, from.width, fit.width, &on);
			const uint32_t next = on ? sx + 1 : sx;
			*kept++ = rgfxPictureBlend(rgfxPictureBlend(upper[sx], upper[next], on),
			                           rgfxPictureBlend(lower[sx], lower[next], on), down);
		}
	}
}

// Copies the box from `kept` into `scanout`, laid out as `to`.
inline void rgfxPutPicture(uint8_t *scanout, const RgfxRows &to, const RgfxPictureBox &box,
                           const uint32_t *kept)
{
	for (uint32_t y = 0; y < box.height; y++, kept += box.width)
		memcpy(scanout + static_cast<uint64_t>(box.y + y) * to.rowBytes +
		           static_cast<uint64_t>(box.x) * 4,
		       kept, static_cast<size_t>(box.width) * 4);
}

// The whole picture `scanout` holds in `from`'s rows, drawn into `surface`, laid out as `to`, as
// rgfxTakePicture fits it, on black. Every pixel is opaque: the surface's format has an alpha, which
// the boot framebuffer's fourth byte isn't.
inline void rgfxDrawPicture(const uint8_t *scanout, const RgfxRows &from, uint8_t *surface,
                            const RgfxRows &to)
{
	const RgfxPictureFit fit = rgfxPictureFit(from, to);
	const RgfxPictureBox box = rgfxPictureBox(scanout, from, fit);
	for (uint32_t y = 0; y < to.height; y++) {
		uint32_t *row = reinterpret_cast<uint32_t *>(surface + static_cast<uint64_t>(y) * to.rowBytes);
		memset(row, 0, static_cast<size_t>(to.width) * 4);
		if (y >= box.y && y - box.y < box.height)
			rgfxTakePicture(scanout, from, fit, {box.x, y, box.width, 1}, row + box.x);
		for (uint32_t x = 0; x < to.width; x++)
			row[x] |= 0xff000000;
	}
}

// Which rows the picture has in the scanout, and whether it is still there. Not locked: the
// framebuffer holds its state lock around each call.
struct RgfxBootPicture {
	RgfxRows rows;
	// The scanout holds it, in `rows`.
	bool held;
	// A mode moves it (moves, then moved).
	bool moving;
	// The display shows a surface since the move began.
	bool went;

	// The boot framebuffer the OS had at the start, in a scanout with room for `room` bytes: no
	// picture where its rows are not 32-bit pixels inside it.
	void boots(const RgfxBootConsole &boot, uint64_t room)
	{
		*this = {};
		rows = {boot.width, boot.height, boot.rowBytes};
		held = boot.answered && boot.address && boot.depth == 32 && boot.width && boot.height &&
		       boot.rowBytes / 4 >= boot.width && rows.bytes() <= room;
	}

	// A mode is about to lay the scanout out as `to`: whether the picture has to be moved for it,
	// which `moved` ends.
	bool moves(const RgfxRows &to)
	{
		if (!held || moving || rows == to)
			return false;
		moving = true;
		return true;
	}

	// The move ended, the scanout laid out as `now`, and the picture is in it where `kept`:
	// whether the scanout is to be blanked, as the display showed a surface meanwhile.
	bool moved(const RgfxRows &now, bool kept)
	{
		const bool blank = went;
		rows = now;
		held = kept && !went;
		moving = went = false;
		return blank;
	}

	// An arm64 guest's display starts, and its mode has rows `to`: whether the host is told them
	// only once the display shows a surface, as the kernel's console draws in the firmware's rows
	// until then.
	bool waits(const RgfxRows &to) const { return held && !(rows == to); }

	// The display shows a surface, and the picture under it is to be blanked: whether by the
	// caller, now, or by the move under way.
	bool goes()
	{
		if (moving) {
			went = true;
			return false;
		}
		held = false;
		return true;
	}
};

#endif // RGFX_BOOT_PICTURE_HPP_
