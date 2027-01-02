// The native test of RgfxBootPicture.hpp: the firmware's picture stays whole, centred and as large as
// the host's window showed it when a mode lays the scanout out with other rows, whichever way its
// size goes, and the display reads no row of it in a layout it was not written in. Also the kext's
// order around SET_SCANOUT, and the picture as the surface an arm64 guest's WindowServer asks for.
#include "RgfxBootPicture.hpp"
#include "check.hpp"
#include "kext_source.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr uint32_t kStrideAlign = 256;

RgfxRows rowsOf(uint32_t width, uint32_t height)
{
	return {width, height, (width * 4 + kStrideAlign - 1) & ~(kStrideAlign - 1)};
}

std::string name(const RgfxRows &from, const RgfxRows &to)
{
	return std::to_string(from.width) + "x" + std::to_string(from.height) + " to " +
	       std::to_string(to.width) + "x" + std::to_string(to.height);
}

// The pixel the boot picture has at (`x`, `y`) from the display's centre: a logo whose rows are no
// other's, and a bar under it.
uint32_t drawn(int x, int y)
{
	if (y >= -40 && y < 40 && x >= -40 && x < y)
		return 0x00ffffff;
	return y >= 100 && y < 106 && x >= -120 && x < 120 ? 0x00408060 : 0;
}

// What a display shows: its size and its pixels.
struct Image {
	uint32_t width, height;
	std::vector<uint32_t> pixels;

	double at(int x, int y, int shift) const
	{
		x = std::clamp(x, 0, static_cast<int>(width) - 1);
		y = std::clamp(y, 0, static_cast<int>(height) - 1);
		return pixels[static_cast<size_t>(y) * width + static_cast<size_t>(x)] >> shift & 0xff;
	}
	// Pixel (`x`, `y`) of the image as the window's sampler shows it `w` by `h`.
	double sampled(uint32_t x, uint32_t y, uint32_t w, uint32_t h, int shift) const
	{
		const double sx = std::max((x + 0.5) * width / w - 0.5, 0.0),
		             sy = std::max((y + 0.5) * height / h - 0.5, 0.0);
		const int ix = static_cast<int>(sx), iy = static_cast<int>(sy);
		const double px = sx - ix, py = sy - iy;
		return (at(ix, iy, shift) * (1 - px) + at(ix + 1, iy, shift) * px) * (1 - py) +
		       (at(ix, iy + 1, shift) * (1 - px) + at(ix + 1, iy + 1, shift) * px) * py;
	}
};

struct Scanout {
	std::vector<uint32_t> memory;
	RgfxRows shown;

	// The firmware's picture, in `rows`.
	Scanout(uint64_t room, const RgfxRows &rows) : memory(room / 4), shown(rows)
	{
		for (uint32_t y = 0; y < rows.height; y++)
			for (uint32_t x = 0; x < rows.width; x++)
				pixel(x, y) = drawn(static_cast<int>(x) - static_cast<int>(rows.width / 2),
				                    static_cast<int>(y) - static_cast<int>(rows.height / 2));
	}
	uint8_t *bytes() { return reinterpret_cast<uint8_t *>(memory.data()); }
	uint32_t &pixel(uint32_t x, uint32_t y)
	{
		return memory[static_cast<size_t>(y) * (shown.rowBytes / 4) + x];
	}
	Image image()
	{
		Image i = {shown.width, shown.height, {}};
		for (uint32_t y = 0; y < shown.height; y++)
			for (uint32_t x = 0; x < shown.width; x++)
				i.pixels.push_back(pixel(x, y));
		return i;
	}
	bool black()
	{
		const Image i = image();
		return std::all_of(i.pixels.begin(), i.pixels.end(), [](uint32_t p) { return p == 0; });
	}
};

// Whether `now` is `before` as the window fitted it into `now`'s size, between black bars: in every
// third row, which stripes of any other row length would not pass.
bool sameToTheEye(const Image &before, const Image &now, const RgfxPictureFit &fit)
{
	for (uint32_t y = 0; y < now.height; y += 3)
		for (uint32_t x = 0; x < now.width; x++) {
			const bool inside =
			    x >= fit.x && x < fit.x + fit.width && y >= fit.y && y < fit.y + fit.height;
			for (int shift = 0; shift < 24; shift += 8) {
				const double want =
				    inside ? before.sampled(x - fit.x, y - fit.y, fit.width, fit.height, shift) : 0;
				if (std::fabs(now.at(static_cast<int>(x), static_cast<int>(y), shift) - want) > 4)
					return false;
			}
		}
	return true;
}

// The kext's steps (liftBootPicture, SET_SCANOUT, layBootPicture).
void setMode(Scanout &s, RgfxBootPicture &picture, const RgfxRows &to)
{
	const RgfxRows from = picture.rows;
	const std::string about = name(from, to);
	check(from == s.shown, "the picture has the rows shown", about.c_str());
	const Image before = s.image();
	const RgfxPictureFit fit = rgfxPictureFit(from, to);
	if (picture.moves(to)) {
		const RgfxPictureBox box = rgfxPictureBox(s.bytes(), from, fit);
		check(box.x + box.width <= to.width && box.y + box.height <= to.height,
		      "the box is in the mode", about.c_str());
		std::vector<uint32_t> kept(box.bytes() / 4);
		rgfxTakePicture(s.bytes(), from, fit, box, kept.data());
		std::memset(s.bytes(), 0, from.bytes());
		check(s.black(), "the display reads black before the mode is set", about.c_str());
		s.shown = to;
		check(s.black(), "and black as it is set", about.c_str());
		rgfxPutPicture(s.bytes(), to, box, kept.data());
		check(!picture.moved(to, true), "nothing went meanwhile", about.c_str());
	}
	check(sameToTheEye(before, s.image(), fit), "the picture is whole and as it was shown",
	      about.c_str());
}

RgfxBootPicture bootedAt(const RgfxRows &rows, uint64_t room)
{
	RgfxBootPicture p;
	p.boots(rgfxBootConsole(true, 0xc0000000ull, rows.rowBytes, rows.width, rows.height, 32), room);
	return p;
}

void keptWhole()
{
	const RgfxRows sizes[] = {rowsOf(1024, 768), rowsOf(1920, 1008), rowsOf(640, 1454),
	                          rowsOf(1000, 769)};
	uint64_t room = 0;
	for (const RgfxRows &r : sizes)
		room = r.bytes() > room ? r.bytes() : room;
	for (const RgfxRows &from : sizes)
		for (const RgfxRows &to : sizes) {
			Scanout s(room, from);
			RgfxBootPicture picture = bootedAt(from, room);
			check(picture.held, "the firmware's picture is held", name(from, to).c_str());
			setMode(s, picture, to);
			// The kernel's console, handed the new rows, writes a boot's text to the edges in them
			// (a verbose boot); then WindowServer's own mode, set before it draws.
			for (uint32_t x = 0; x < s.shown.width; x++)
				for (uint32_t y : {0u, 1u, 2u, s.shown.height - 3, s.shown.height - 2})
					s.pixel(x, y) = (x / 8) % 3 ? 0x00aaaaaa : 0;
			setMode(s, picture, sizes[0]);
		}
}

// The window's own cases (reims-vgpu-window's geometry::fit).
void fitted()
{
	const auto is = [](RgfxPictureFit f, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
		return f.x == x && f.y == y && f.width == w && f.height == h;
	};
	check(is(rgfxPictureFit(rowsOf(1024, 768), rowsOf(1920, 1008)), 288, 0, 1344, 1008),
	      "a 4:3 picture as high as a wide mode");
	check(is(rgfxPictureFit(rowsOf(1920, 1080), rowsOf(1024, 768)), 0, 96, 1024, 576),
	      "a wide one as wide as a 4:3 mode");
	check(is(rgfxPictureFit(rowsOf(1920, 1080), rowsOf(3840, 2160)), 0, 0, 3840, 2160),
	      "one of the mode's shape over all of it");
	check(is(rgfxPictureFit(rowsOf(1920, 1008), rowsOf(1930, 1009)), 0, 0, 1920, 1008),
	      "one less than a step smaller as it is");
}

void whoBlanks()
{
	const RgfxRows small = rowsOf(1024, 768), large = rowsOf(1920, 1008);
	RgfxBootPicture p = bootedAt(small, large.bytes());
	check(!p.moves(small), "a mode of the same rows moves nothing");
	check(p.moves(large) && !p.moves(small), "one move at a time");
	check(!p.goes(), "a surface shown during the move leaves the blanking to it");
	check(p.moved(large, true) && !p.held, "which blanks the scanout as it ends");
	check(!p.moves(small), "and nothing is moved after");
	p = bootedAt(small, large.bytes());
	check(p.goes() && !p.held && !p.moves(large), "a surface shown before any mode: gone");
	p = bootedAt(small, large.bytes());
	check(p.moves(large) && !p.moved(large, false) && !p.held && !p.moves(small),
	      "a picture there was no memory for is gone");
}

void noPicture()
{
	const uint64_t room = 1 << 24;
	RgfxBootPicture p;
	p.boots(rgfxBootConsole(false, 0xc0000000ull, 4096, 1024, 768, 32), room);
	check(!p.held, "no console info: no picture");
	p.boots(rgfxBootConsole(true, 0, 0, 0, 0, 0), room);
	check(!p.held, "a boot with no framebuffer");
	p.boots(rgfxBootConsole(true, 0xc0000000ull, 2048, 1024, 768, 16), room);
	check(!p.held, "one of 16 bits a pixel");
	p.boots(rgfxBootConsole(true, 0xc0000000ull, 4000, 1024, 768, 32), room);
	check(!p.held, "rows shorter than its width");
	p.boots(rgfxBootConsole(true, 0xc0000000ull, 4096, 1024, 0xffffffffffull, 32), room);
	check(!p.held, "one past the scanout's room");
}

// The display reads the scanout at any moment, so the picture is out of it before the host has the
// new rows, and goes in again only after.
void kextsOrder()
{
	const std::string src = source("ReimsGraphics.cpp");
	const std::string set = body(src, "IOReturn ReimsGraphics::setScanout(");
	const size_t lift = set.find("liftBootPicture("), told = set.find("RGFX_CMD_SET_SCANOUT"),
	             lay = set.find("layBootPicture(");
	check(lift != std::string::npos && told != std::string::npos && lay != std::string::npos &&
	          lift < told && told < lay,
	      "a mode lifts the picture, tells the host its rows, and lays the picture");
	const std::string lifts = body(src, "void ReimsGraphics::liftBootPicture(");
	check(lifts.find("rgfxTakePicture(") < lifts.find("bzero(") &&
	          lifts.find("bzero(") != std::string::npos,
	      "the scanout is black once the picture is out of it");
	check(body(src, "void ReimsGraphics::clearBootScreen(").find("bootPicture.goes()") !=
	          std::string::npos,
	      "the boot screen's clear and a move agree on who blanks");
}

// An arm64 guest's display starts while the kernel's console draws in the firmware's rows: the
// host keeps those until the display shows a surface, and learns the mode's after.
void consolesRows()
{
	const RgfxRows small = rowsOf(1024, 768), large = rowsOf(1920, 1008);
	RgfxBootPicture p = bootedAt(small, large.bytes());
	check(p.waits(large) && p.waits(large), "a mode of other rows waits, and so does the next");
	check(!p.waits(small), "one of the console's own does not");
	check(p.goes() && !p.waits(large), "and none waits once a surface is shown");
	check(!RgfxBootPicture{}.waits(large), "nor where the display shows no boot screen");
	const std::string src = source("ReimsGraphics.cpp");
	const std::string set = body(src, "IOReturn ReimsGraphics::setScanout(");
	const size_t hold = set.find("holdScanout("), asked = set.find("if (!held)"),
	             told = set.find("RGFX_CMD_SET_SCANOUT");
	check(hold != std::string::npos && told != std::string::npos && hold < asked && asked < told,
	      "a mode that waits is not told to the host");
	const std::string clear = body(src, "void ReimsGraphics::clearBootScreen(");
	check(clear.find("bootPicture.goes()") < clear.find("RGFX_CMD_SET_SCANOUT") &&
	          clear.find("RGFX_CMD_SET_SCANOUT") != std::string::npos,
	      "it is told once a surface is shown");
	check(body(src, "UInt32 ReimsGraphics::postKept(").find("fb->keptScanout") != std::string::npos,
	      "and again where the ring was full");
}
// An arm64 guest's WindowServer takes the display's right mode at once where the display answers a
// surface as large as that mode's pixels; told of none, it starts in the first mode of its list,
// 960x540 at 2x on a 1920x1080 display, and its boot screen is twice as large. The surface is the
// whole boot screen, as the host's window shows it, and opaque.
void surfaceOfIt()
{
	const RgfxRows sizes[] = {rowsOf(1920, 1080), rowsOf(2560, 1440), rowsOf(3840, 2160),
	                          rowsOf(1024, 768), rowsOf(2940, 1912)};
	for (const RgfxRows &from : sizes)
		for (const RgfxRows &to : sizes) {
			const std::string about = name(from, to);
			Scanout s(from.bytes(), from);
			const Image before = s.image();
			// A row more, which stays as it was: nothing is written past the surface.
			std::vector<uint32_t> memory((to.bytes() + to.rowBytes) / 4, 0x12345678);
			rgfxDrawPicture(s.bytes(), from, reinterpret_cast<uint8_t *>(memory.data()), to);
			Image now = {to.width, to.height, {}};
			bool opaque = true, inside = true;
			for (uint32_t y = 0; y <= to.height; y++)
				for (uint32_t x = 0; x < to.rowBytes / 4; x++) {
					const uint32_t p = memory[static_cast<size_t>(y) * (to.rowBytes / 4) + x];
					if (y < to.height && x < to.width) {
						opaque = opaque && p >> 24 == 0xff;
						now.pixels.push_back(p);
					} else {
						inside = inside && p == 0x12345678;
					}
				}
			check(opaque, "every pixel of the surface is opaque", about.c_str());
			check(inside, "nothing is written beside the surface's pixels", about.c_str());
			check(sameToTheEye(before, now, rgfxPictureFit(from, to)),
			      "the surface is the boot screen as it was shown", about.c_str());
		}
	const RgfxRows rows = rowsOf(64, 32);
	std::vector<uint32_t> none(rows.bytes() / 4), drawnBlack(rows.bytes() / 4);
	rgfxDrawPicture(reinterpret_cast<const uint8_t *>(none.data()), rows,
	                reinterpret_cast<uint8_t *>(drawnBlack.data()), rows);
	check(std::all_of(drawnBlack.begin(), drawnBlack.end(),
	                  [](uint32_t p) { return p == 0xff000000; }),
	      "a black boot screen is a black surface");

	const std::string src = source("ReimsGraphicsMobile.cpp");
	const std::string asked = body(src, "RgfxIOMFBWord ReimsGraphics::get_displayed_surface(");
	const size_t ours = asked.find("copyBootSurface("),
	             classes = asked.find("rgfxLegacyGetDisplayedSurface(");
	check(ours != std::string::npos && classes != std::string::npos && ours < classes,
	      "the boot screen is the surface shown, and the class answers after it");
	const std::string made = body(src, "IOReturn ReimsGraphics::copyBootSurface(");
	check(made.find("width = bootScanout.width, height = bootScanout.height") != std::string::npos,
	      "the surface has the pixels of the display's mode, not the firmware's");
	const size_t draws = made.find("rgfxDrawPicture("), still = made.rfind("bootPicture.held"),
	             port = made.find("rgfxIOSurfaceRootPortName(");
	check(draws != std::string::npos && port != std::string::npos && draws < still && still < port,
	      "a boot screen blanked meanwhile is not handed out");
}
} // namespace

int main()
{
	fitted();
	keptWhole();
	whoBlanks();
	noPicture();
	kextsOrder();
	consolesRows();
	surfaceOfIt();
	std::printf("boot_picture_test: %d checks passed\n", checks);
	return 0;
}
