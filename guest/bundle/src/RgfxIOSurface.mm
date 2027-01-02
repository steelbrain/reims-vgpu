/*
 * RgfxIOSurface: see RgfxIOSurface.h. Our own ObjC++.
 */

#import "RgfxIOSurface.h"
#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"

#import "RgfxBuffer.h"
#import "RgfxInterop.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <map>
#include <mutex>
#import <objc/runtime.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <time.h>
#include <tuple>
#include <utility>

#include "RgfxEncoder.hpp"
#include "RgfxManagedLayout.hpp"
#include "RgfxMemoryShadow.hpp"
#include "RgfxRegion.hpp"
#include "RgfxSerializer.hpp"
#include "../../kext/src/RgfxSurfaceRefill.hpp"
#include "../../kext/src/RgfxUserClientABI.hpp"

namespace {

/// The row pitch of a copy: a multiple of every linear-texture row alignment a host
/// GPU asks for.
const uint64_t kShadowRowAlign = 256;

/// The guest's page, which the kext wires a surface's allocation in whole of for its GPU view in
/// place.
const uint64_t kSurfacePage = 0x1000;

/// The least a plane's offset and rows in place are a multiple of where the device caches every
/// surface in place (copyMultiple): 4 bytes, which Vulkan asks of a copy's place in a buffer on a
/// queue that neither draws nor computes.
const uint64_t kShapeCopyAlign = 4;

/// The bytes of the largest texel of a format of texels (RGBA32Float's).
const uint64_t kTexelMost = 16;

uint64_t alignUp(uint64_t v, uint64_t a)
{
	return (v + a - 1) & ~(a - 1);
}

/// The shape of one plane of a surface, as its CPU mapping lays it out.
struct PlaneShape {
	uint64_t rowBytes;        // bytes from one row of elements to the next
	uint64_t rows;            // rows of elements
	uint64_t bytesPerElement; // bytes of one element
	uint64_t elementWidth;    // pixels across one element
	uint64_t elementHeight;   // pixels down one element
};

/// The shape of plane `plane` of `s`; a surface of no planes has the one plane 0.
/// False when the surface has no such plane.
bool planeShape(IOSurfaceRef s, size_t plane, PlaneShape *out)
{
	size_t planes = IOSurfaceGetPlaneCount(s);
	size_t height;
	if (planes == 0) {
		if (plane != 0) {
			return false;
		}
		out->rowBytes = IOSurfaceGetBytesPerRow(s);
		height = IOSurfaceGetHeight(s);
		out->bytesPerElement = IOSurfaceGetBytesPerElement(s);
		out->elementWidth = IOSurfaceGetElementWidth(s);
		out->elementHeight = IOSurfaceGetElementHeight(s);
	} else {
		if (plane >= planes) {
			return false;
		}
		out->rowBytes = IOSurfaceGetBytesPerRowOfPlane(s, plane);
		height = IOSurfaceGetHeightOfPlane(s, plane);
		out->bytesPerElement = IOSurfaceGetBytesPerElementOfPlane(s, plane);
		out->elementWidth = IOSurfaceGetElementWidthOfPlane(s, plane);
		out->elementHeight = IOSurfaceGetElementHeightOfPlane(s, plane);
	}
	uint64_t eh = std::max<uint64_t>(out->elementHeight, 1);
	out->rows = (height + eh - 1) / eh;
	return out->rowBytes != 0 && out->rows != 0;
}

/// Where a region of a texture over a plane lies in the plane's rows, in the blocks of the
/// texture's format (RgfxIOSurfaceTexture's CPU access).
struct RgfxSurfaceCpuSpan {
	uint64_t row;   // the plane's row of the region's first row of blocks
	uint64_t byte;  // the region's first byte in each of those rows
	uint64_t rows;  // rows of blocks
	uint64_t bytes; // bytes of each row of blocks
};

/// Where `region` of a texture of `format` over a plane of shape `s` lies in the plane's rows:
/// row j of the texture's blocks (rgfxPixelFormatBlock) at the plane's row j, as Metal lays a
/// texture over a surface's plane out, whatever the plane's own elements. False for a format of
/// no block there, and for a region whose blocks pass the plane's rows or a row's bytes.
bool cpuSpan(MTLPixelFormat format, const PlaneShape &s, MTLRegion region,
             RgfxSurfaceCpuSpan *span)
{
	RgfxFormatBlock b = {};
	if (!rgfxPixelFormatBlock(static_cast<uint32_t>(format), &b))
		return false;
	const uint64_t x = region.origin.x / b.width, y = region.origin.y / b.height;
	const uint64_t across = (region.origin.x + region.size.width + b.width - 1) / b.width - x;
	const uint64_t down = (region.origin.y + region.size.height + b.height - 1) / b.height - y;
	if (y + down > s.rows || (x + across) * b.bytes > s.rowBytes)
		return false;
	*span = {y, x * b.bytes, down, across * b.bytes};
	return true;
}

/// The bytes of a texel of `format`, or of a block of a compressed one, which the copies of a view
/// of it address its plane in; 1 for a format rgfxPixelFormatBlock gives none, whose texels are
/// its plane's elements (the two-plane formats).
uint64_t viewTexel(MTLPixelFormat format)
{
	RgfxFormatBlock b = {};
	return rgfxPixelFormatBlock(static_cast<uint32_t>(format), &b) ? b.bytes : 1;
}

/// What the offset and rows of a plane of shape `s` are a multiple of, for a view of `texel` bytes
/// a texel (viewTexel) to lie in place where the device caches every surface in place
/// (gCacheEvery). No host texture lies over the pages then: each is a view of an image the host
/// fills from the plane's place and pitch in the cache, and writes back there, by copies that
/// address them in the view's texels (design.md, "Every surface cached"). So a multiple of the
/// view's texel, of the plane's own element (the power of two it is a multiple of; one of no
/// size counts as the largest texel), and of kShapeCopyAlign. CoreVideo lays a buffer's rows out
/// at any multiple its maker names: ImageIO's HEIC pictures 356 across lie at rows of 356 bytes.
uint64_t copyMultiple(const PlaneShape &s, uint64_t texel)
{
	const uint64_t e = s.bytesPerElement;
	const uint64_t element = e == 0 ? kTexelMost : std::min(e & (~e + 1), kTexelMost);
	return std::max({texel, element, kShapeCopyAlign});
}

/// The CPU address of plane `plane` of `s` in this process (null when unmapped).
uint8_t *planeBase(IOSurfaceRef s, size_t plane)
{
	void *p = IOSurfaceGetPlaneCount(s) == 0 ? IOSurfaceGetBaseAddress(s)
	                                         : IOSurfaceGetBaseAddressOfPlane(s, plane);
	return static_cast<uint8_t *>(p);
}

/// One plane of a surface's GPU view: its shape on the CPU, and where its rows lie in the view (in
/// a copy, both kShadowRowAlign multiples).
struct ShadowPlane {
	PlaneShape shape = {};
	uint64_t pitch = 0;  // the view's row pitch
	uint64_t offset = 0; // the plane's first byte in the view
};

/// printf into a std::string.
std::string format(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
std::string format(const char *fmt, ...)
{
	char line[512];
	va_list ap;
	va_start(ap, fmt);
	int n = vsnprintf(line, sizeof(line), fmt, ap);
	va_end(ap);
	return n > 0 ? std::string(line) : std::string();
}

/// The planes of `s` where its own memory holds them, for its GPU view in place: each at its
/// offset from the surface's base (CoreVideo's planar buffers start plane 0 past a header), with
/// its own rows. False, saying why in `*why`, where the host's textures cannot lie over them: the
/// base is not a page's, a plane's offset or rows are not a multiple of `align`, the host's linear
/// texture alignment (0: none known), or where every surface is cached (`every`) of what the
/// host's copies address them in (copyMultiple), for plane `viewed` in a view's `texel` bytes, or
/// a plane passes the allocation.
bool placeInPlace(IOSurfaceRef s, std::vector<ShadowPlane> *planes, uint64_t align, bool every,
                  size_t viewed, uint64_t texel, std::string *why)
{
	uintptr_t base = reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddress(s));
	if (align == 0 && !every) {
		*why = "the host's linear texture alignment is not known";
		return false;
	}
	if (base == 0 || base % kSurfacePage != 0) {
		*why = format("its base 0x%lx is not a page's", static_cast<unsigned long>(base));
		return false;
	}
	uint64_t alloc = IOSurfaceGetAllocSize(s);
	for (size_t k = 0; k < planes->size(); k++) {
		ShadowPlane &p = (*planes)[k];
		uintptr_t at = reinterpret_cast<uintptr_t>(planeBase(s, k));
		if (at < base) {
			*why = format("plane %zu lies before its base", k);
			return false;
		}
		p.offset = at - base;
		p.pitch = p.shape.rowBytes;
		const uint64_t of = every ? copyMultiple(p.shape, k == viewed ? texel : 1) : align;
		if (p.offset % of != 0 || p.pitch % of != 0) {
			*why = format("plane %zu's offset %llu or rows of %llu bytes are not a multiple of "
			              "the host's %llu",
			              k, (unsigned long long)p.offset, (unsigned long long)p.pitch,
			              (unsigned long long)of);
			return false;
		}
		if (p.offset > alloc || p.pitch * p.shape.rows > alloc - p.offset) {
			*why = format("plane %zu (%llu bytes at %llu) passes its %llu-byte allocation", k,
			              (unsigned long long)(p.pitch * p.shape.rows),
			              (unsigned long long)p.offset, (unsigned long long)alloc);
			return false;
		}
	}
	return true;
}

/// The layout of `s` whose planes lie in its own memory as `planes` places them (placeInPlace),
/// as the ask of its block sends it (RgfxSurfacePagesLayout): each plane's offset and rows, and
/// the bytes of a row's elements, its width over its elements' rounded up, at most its rows'
/// pitch. A surface of more planes than the layout holds sends none.
bool pagesLayout(IOSurfaceRef s, const std::vector<ShadowPlane> &planes,
                 RgfxSurfacePagesLayout *out)
{
	if (planes.empty() || planes.size() > RGFX_SURFACE_PAGES_PLANES) {
		return false;
	}
	*out = {};
	out->plane_count = static_cast<uint32_t>(planes.size());
	const bool flat = IOSurfaceGetPlaneCount(s) == 0;
	for (size_t k = 0; k < planes.size(); k++) {
		const ShadowPlane &p = planes[k];
		const uint64_t width = flat ? IOSurfaceGetWidth(s) : IOSurfaceGetWidthOfPlane(s, k);
		const uint64_t ew = std::max<uint64_t>(p.shape.elementWidth, 1);
		const uint64_t texels = (width + ew - 1) / ew * p.shape.bytesPerElement;
		out->planes[k] = {p.offset, p.pitch, std::min(texels, p.pitch), p.shape.rows};
	}
	return true;
}

/// The surface's facts for a log line: its id, OSType, size, allocation and each plane's size
/// and rows.
std::string describe(IOSurfaceRef s)
{
	if (s == nullptr) {
		return "no IOSurface";
	}
	uint32_t f = IOSurfaceGetPixelFormat(s);
	char fourcc[5] = {char(f >> 24), char(f >> 16), char(f >> 8), char(f), 0};
	bool printable = true;
	for (int i = 0; i < 4; i++)
		printable = printable && fourcc[i] >= 0x20 && fourcc[i] < 0x7f;
	std::string out =
	    format("IOSurface %u ", IOSurfaceGetID(s)) +
	    (printable ? format("'%s'", fourcc) : format("0x%08x", f)) +
	    format(" %zux%zu, %zu bytes, %zu planes", IOSurfaceGetWidth(s), IOSurfaceGetHeight(s),
	           IOSurfaceGetAllocSize(s), IOSurfaceGetPlaneCount(s));
	size_t planes = std::max<size_t>(IOSurfaceGetPlaneCount(s), 1);
	for (size_t k = 0; k < planes && k < 4; k++) {
		PlaneShape shape = {};
		if (planeShape(s, k, &shape)) {
			out += format("%s plane %zu: %llu rows of %llu bytes", k == 0 ? ";" : ",", k,
			              (unsigned long long)shape.rows, (unsigned long long)shape.rowBytes);
		}
	}
	return out;
}

/// The textures over surfaces answered nil, by surface and cause: how many, and the line logged
/// for the first (rgfxIOSurfaceNilLog). A surface is known by its id, its object, its OSType and
/// its allocation together, since IOSurface gives a freed surface's id to the next.
struct NilLog {
	using Key = std::tuple<uint32_t, uintptr_t, uint32_t, size_t, std::string>;
	std::mutex lock;
	std::map<Key, std::pair<uint64_t, std::string>> seen;

	static Key key(IOSurfaceRef s, const char *cause)
	{
		if (s == nullptr) {
			return Key(0, 0, 0, 0, cause);
		}
		return Key(IOSurfaceGetID(s), reinterpret_cast<uintptr_t>(s), IOSurfaceGetPixelFormat(s),
		           IOSurfaceGetAllocSize(s), cause);
	}
};

NilLog &nilLog()
{
	static NilLog *l = new NilLog(); // never destroyed: textures are made at any time
	return *l;
}

/// newTextureWithDescriptor:iosurface:plane: answers nil for `surface`, as Metal does a texture
/// it cannot make, for `cause`, which `detail` says more of: counted per surface and cause, and
/// logged once per cause and pixel format in the process (docs/conventions.md), so a texture
/// asked for every frame, over a surface new each frame or not, logs once.
void logNoTexture(IOSurfaceRef surface, const char *cause, const std::string &detail)
{
	std::string line = describe(surface) + ": no texture (" + cause + "): " + detail;
	NilLog &l = nilLog();
	{
		std::lock_guard<std::mutex> g(l.lock);
		// Bounded: a long session's surfaces come and go.
		if (l.seen.size() >= 4096) {
			l.seen.clear();
		}
		auto &entry = l.seen[NilLog::key(surface, cause)];
		if (entry.first++ != 0) {
			return;
		}
		entry.second = line;
	}
	static char site;
	const uint32_t format = surface != nullptr ? IOSurfaceGetPixelFormat(surface) : 0;
	if (rgfxLogFirst(&site, rgfxLogKindOf(cause) ^ format))
		rgfxLogLine(@"RGFX: %s", line.c_str());
}

/// The surface's YCbCr matrix as one of RGFX_YCBCR_MATRIX_*. CoreVideo keeps a pixel buffer's
/// propagated kCVImageBufferYCbCrMatrixKey attachment on its surface as the value
/// "IOSurfaceYCbCrMatrix", the attachment's string (measured on the M3 Max under macOS 27.0.1
/// with IOSurfaceCopyAllValues, for each of CoreVideo's six matrix constants). Read from the
/// surface itself: a CVPixelBuffer made over the surface reads it back too, but holds the
/// surface in use (IOSurfaceIsInUse, a use count of 1) while it lives, which Metal does not.
///
/// Metal reads the value as a number of H.273's: the one CoreVideo gives the name, or the one
/// after "YCbCrMatrix#", CoreVideo's name for a number it has none for, of which it takes the low
/// byte. 1 and 7 are BT.709's matrix, 9 is BT.2020's, 11 and 12 are P3's, 250 is a matrix of
/// its own, and every other number, a text that names none and a value that is no text are
/// BT.601's. Measured on an Apple M3 Max under macOS 27.0.1, for "YCbCrMatrix#0" to
/// "YCbCrMatrix#255" and 28 other values: every texel of formats 500, 503 and 505, in video and
/// full range, by a read, a nearest sample and a linear one between texels, was bit for bit the
/// one with the matrix answered here (64 x 64 random codes, two patterns), but for 250's, which
/// no other value gave. On an M4 Pro under macOS 27.2.1, #5 and #50 read as ITU_R_601_4 and #250
/// did not.
uint32_t ycbcrMatrix(IOSurfaceRef s)
{
	CFTypeRef value = IOSurfaceCopyValue(s, CFSTR("IOSurfaceYCbCrMatrix"));
	if (value == nullptr) {
		return RGFX_YCBCR_MATRIX_NONE;
	}
	static const struct {
		CFStringRef name;
		uint32_t code;
	} kNamed[] = {
	    {CFSTR("ITU_R_709_2"), RGFX_YCBCR_MATRIX_ITU_R_709_2},
	    {CFSTR("ITU_R_2020"), RGFX_YCBCR_MATRIX_ITU_R_2020},
	    // Metal reads it as ITU_R_709_2; the host has its name, and says what it makes of it.
	    {CFSTR("SMPTE_240M_1995"), RGFX_YCBCR_MATRIX_SMPTE_240M_1995},
	    {CFSTR("DCI_P3"), RGFX_YCBCR_MATRIX_DCI_P3},
	    {CFSTR("P3_D65"), RGFX_YCBCR_MATRIX_P3_D65},
	};
	uint32_t code = RGFX_YCBCR_MATRIX_ITU_R_601_4;
	if (CFGetTypeID(value) == CFStringGetTypeID()) {
		for (const auto &m : kNamed) {
			if (CFEqual(value, m.name)) {
				code = m.code;
				break;
			}
		}
		static const char kNumbered[] = "YCbCrMatrix#";
		constexpr size_t kPrefix = sizeof(kNumbered) - 1;
		char text[64];
		if (CFStringGetCString(static_cast<CFStringRef>(value), text, sizeof(text),
		                       kCFStringEncodingASCII) &&
		    std::strncmp(text, kNumbered, kPrefix) == 0) {
			switch (std::strtol(text + kPrefix, nullptr, 10) & 0xff) {
			case 1:
			case 7:
				code = RGFX_YCBCR_MATRIX_ITU_R_709_2;
				break;
			case 9:
				code = RGFX_YCBCR_MATRIX_ITU_R_2020;
				break;
			case 11:
				code = RGFX_YCBCR_MATRIX_DCI_P3;
				break;
			case 12:
				code = RGFX_YCBCR_MATRIX_P3_D65;
				break;
			case 250:
				code = RGFX_YCBCR_MATRIX_OTHER;
				break;
			default:
				break;
			}
		}
	}
	CFRelease(value);
	return code;
}

/// The process's copies between surfaces' pages and the GPU's view of them, by direction: a
/// diagnostic, an os_log line (info) at most every kCopyReportNs while copies run.
struct CopyCount {
	std::atomic<uint64_t> count{0};
	std::atomic<uint64_t> bytes{0};
	std::atomic<uint64_t> ns{0};
};

CopyCount gUploads;    // pages -> the GPU's view
CopyCount gWriteBacks; // the GPU's view -> pages

/// The GPU views the process made of surfaces: in place, or copies, by why.
std::atomic<uint64_t> gInPlace{0};
std::atomic<uint64_t> gCached{0};            // of them, cached on the host (their blocks')

/// The views alive in the process whose blocks are cached: a command buffer looks for its uses of
/// cached surfaces only while one lives (rgfxIOSurfaceNoteUse).
std::atomic<uint64_t> gCachedLive{0};
/// The process has the host fill a cached surface's device cache again once the read-write lock
/// that moved its generation has been let go (rgfxIOSurfaceSetRefill): each commit's use of the
/// surface reads the record in its block's header (RgfxSurfaceShadow::refillAt).
std::atomic<bool> gRefill{false};
/// The RgfxAskUncachedScopes alive on this thread.
thread_local unsigned tAskUncached = 0;

/// The views' locks (RgfxSurfaceShadow::lock) this thread holds, and the CPU locks of a surface
/// taken while a thread held one (rgfxIOSurfaceLocksUnderView), which stay none: a view's lock is
/// taken after its surface's lock, never before. A buffer's write-back at its completion takes
/// the view's lock before the buffer's writes retire, and a CPU lock of the surface waits for
/// them in the kext, so a surface lock taken under the view's lock waited for its own thread's
/// lock until the kext's wait gave up, then went on without the buffer's results.
thread_local unsigned tViewLocks = 0;
std::atomic<uint64_t> gLocksUnderView{0};

/// A view's lock, held for the scope, as the views' lock order counts it.
class ViewLock {
public:
	explicit ViewLock(std::mutex &m) : m_lock(m)
	{
		m_lock.lock();
		tViewLocks++;
	}
	~ViewLock()
	{
		tViewLocks--;
		m_lock.unlock();
	}
	ViewLock(const ViewLock &) = delete;
	ViewLock &operator=(const ViewLock &) = delete;

private:
	std::mutex &m_lock;
};

/// IOSurfaceLock, counted where this thread holds a view's lock (rgfxIOSurfaceLocksUnderView).
/// A lock refused leaves undone what the caller takes it for, `skipped`, as nothing is done
/// without it: logged once for each caller.
IOReturn lockSurface(IOSurfaceRef s, IOSurfaceLockOptions options, uint32_t *seed,
                     const char *skipped)
{
	if (tViewLocks != 0)
		gLocksUnderView.fetch_add(1, std::memory_order_relaxed);
	const IOReturn kr = IOSurfaceLock(s, options, seed);
	if (kr != kIOReturnSuccess && rgfxLogFirst(skipped))
		rgfxLogLine(@"RGFX: IOSurface %u: its lock (options 0x%x) was refused, kr=0x%x: %s",
		            IOSurfaceGetID(s), static_cast<unsigned>(options), kr, skipped);
	return kr;
}

/// A CPU write lock of a surface whose GPU view is a copy (`copy`), for a write through the
/// copy (replaceRegion), taken before the view's lock: let go by unlock(), which answers the
/// seed its unlock leaves, or at its end. None where the view is not a copy, or the lock failed.
class CopyWriteLock {
public:
	CopyWriteLock(IOSurfaceRef surface, bool copy) : m_surface(copy ? surface : nullptr)
	{
		if (m_surface != nullptr &&
		    lockSurface(m_surface, 0, &m_seed,
		                "a CPU write into its copy is not written back to its pages") !=
		        kIOReturnSuccess)
			m_surface = nullptr;
	}
	~CopyWriteLock() { unlock(); }
	CopyWriteLock(const CopyWriteLock &) = delete;
	CopyWriteLock &operator=(const CopyWriteLock &) = delete;

	bool held() const { return m_surface != nullptr; }

	/// Unlocks, once: the seed the unlock leaves.
	uint32_t unlock()
	{
		if (m_surface != nullptr) {
			IOSurfaceUnlock(m_surface, 0, &m_seed);
			m_surface = nullptr;
		}
		return m_seed;
	}

private:
	IOSurfaceRef m_surface;
	uint32_t m_seed = 0;
};
std::atomic<uint64_t> gCopied[kRgfxSurfaceCopyReasons] = {};
/// The device caches every surface the kext gives in place (rgfxIOSurfaceSetCacheEvery): a view
/// that is a copy is then a fallback, the first of each reason logged at the default level, and
/// the copies' summary too where any was made since the last.
std::atomic<bool> gCacheEvery{false};
/// The device uses surfaces in place (rgfxIOSurfaceSetPagesTaken): the kext's unsupported answer
/// to an ask in place is then the device's refusal of the surface's pages, or the kext's of an ask
/// with no device cache where the device caches every surface.
std::atomic<bool> gPagesTaken{false};
// The copies made: in the surface's shared block, or, where the kext gave none, in a block of
// the process's own, which no other holder shares (its GPU sees theirs only through the pages).
std::atomic<uint64_t> gCopyShared{0};
std::atomic<uint64_t> gCopyOwn{0};
// Of the uploads, those made while a CPU held the surface locked for writing, each synced again
// at the CPU's unlock.
std::atomic<uint64_t> gUploadsMidWrite{0};
// The uploads made because such a CPU had let go of its lock (the unlock seed moved).
std::atomic<uint64_t> gSyncsAtUnlock{0};
// The commits that asked the kext whether such a CPU had let go of its lock yet.
std::atomic<uint64_t> gUnlockAsks{0};
// For a cached surface (gRefill): the uses named while the read-write CPU lock that moved their
// generation was held, or being taken, whose device cache the host may fill mid-write; the uses
// that asked the host to fill it again because that lock had been let go
// (RGFX_SURFACE_USE_REFILL); and the uses that asked the kext for the surface's seeds for it.
std::atomic<uint64_t> gNamedMidWrite{0};
std::atomic<uint64_t> gRefillsAtUnlock{0};
std::atomic<uint64_t> gRefillAsks{0};
// Whether the kext answers surfaces' lock and unlock seeds to this process's device
// (rgfxIOSurfaceNoteSurfaceSeeds): -1 where no device said yet.
std::atomic<int> gSurfaceSeeds{-1};

// A summary, at most once a minute (docs/conventions.md).
const uint64_t kCopyReportNs = 60ull * 1000 * 1000 * 1000;

uint64_t nowNs()
{
	return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

/// Logs the copies and the views made since the last report, once kCopyReportNs has passed
/// since it.
void reportCopies(uint64_t now)
{
	// Never destroyed: a copy may end on any thread while the process exits.
	static std::mutex &lock = *new std::mutex();
	static uint64_t last = 0, upCount = 0, upBytes = 0, upNs = 0, upMidWrite = 0, syncsAtUnlock = 0,
	                unlockAsks = 0, wbCount = 0, wbBytes = 0, wbNs = 0, inPlace = 0, cached = 0,
	                forAlignment = 0, unsupported = 0, refused = 0, noRoom = 0, uncached = 0,
	                byHost = 0, shared = 0, own = 0, namedMidWrite = 0, refills = 0,
	                refillAsks = 0;
	std::unique_lock<std::mutex> g(lock, std::try_to_lock);
	if (!g.owns_lock()) {
		return;
	}
	if (last == 0) {
		last = now;
		return;
	}
	if (now - last < kCopyReportNs) {
		return;
	}
	uint64_t uc = gUploads.count, ub = gUploads.bytes, un = gUploads.ns, um = gUploadsMidWrite,
	         ul = gSyncsAtUnlock, ua = gUnlockAsks;
	const int seeds = gSurfaceSeeds.load(std::memory_order_relaxed);
	uint64_t wc = gWriteBacks.count, wb = gWriteBacks.bytes, wn = gWriteBacks.ns;
	uint64_t ip = gInPlace, cc = gCached, ca = gCopied[kRgfxSurfaceCopiedAlignment],
	         cu = gCopied[kRgfxSurfaceCopiedUnsupported], cr = gCopied[kRgfxSurfaceCopiedRefused],
	         cn = gCopied[kRgfxSurfaceCopiedNoRoom], cun = gCopied[kRgfxSurfaceCopiedUncached],
	         ch = gCopied[kRgfxSurfaceCopiedHost], cs = gCopyShared, co = gCopyOwn;
	uint64_t nm = gNamedMidWrite, rf = gRefillsAtUnlock, ra = gRefillAsks;
	// Where every surface the kext gives in place is cached, a copy is a fallback: the line
	// reaches the default level once copies were made since the last.
	const bool fallback = gCacheEvery.load(std::memory_order_relaxed) &&
	                      ca + cu + cr + cn + cun + ch !=
	                          forAlignment + unsupported + refused + noRoom + uncached + byHost;
	// What came since the last line, read here: the line is written on the reports' queue, not on
	// the thread that made the copy or the view (rgfxLogReport).
	const double seconds = (now - last) / 1e9;
	const uint64_t ups = uc - upCount, upSize = ub - upBytes, upTime = un - upNs,
	               midWrite = um - upMidWrite, synced = ul - syncsAtUnlock, asks = ua - unlockAsks,
	               wbs = wc - wbCount, wbSize = wb - wbBytes, wbTime = wn - wbNs,
	               places = ip - inPlace, caches = cc - cached, aligned = ca - forAlignment,
	               unsup = cu - unsupported, kextRefused = cr - refused, roomless = cn - noRoom,
	               askedUncached = cun - uncached, hostRefused = ch - byHost, sharedBlocks = cs - shared,
	               ownBlocks = co - own, named = nm - namedMidWrite, filled = rf - refills,
	               fillAsks = ra - refillAsks;
	rgfxLogReport(^{
		// The process's id and name are the log's own.
		os_log_with_type(rgfxLog(), fallback ? OS_LOG_TYPE_DEFAULT : OS_LOG_TYPE_INFO,
		                 "RGFX: surface copies, %.1f s, unlock seeds %{public}s: %llu uploads %.1f "
		                 "MiB %.2f ms (%llu mid-write, %llu synced again at the unlock, %llu asks "
		                 "for it), %llu write-backs %.1f MiB %.2f ms; views made: %llu in place "
		                 "(%llu cached), copies %llu for alignment, %llu unsupported, %llu refused "
		                 "by the kext, %llu with no room in the kext, %llu asked uncached where "
		                 "every surface is cached, %llu refused by the device; copy blocks: %llu "
		                 "shared, %llu own; cached surfaces: %llu named mid-write, %llu filled "
		                 "again at the unlock, %llu asks for it",
		                 seconds, seeds > 0 ? "on" : seeds == 0 ? "off" : "unknown", ups,
		                 upSize / 1048576.0, upTime / 1e6, midWrite, synced, asks, wbs,
		                 wbSize / 1048576.0, wbTime / 1e6, places, caches, aligned, unsup,
		                 kextRefused, roomless, askedUncached, hostRefused, sharedBlocks, ownBlocks,
		                 named, filled, fillAsks);
	});
	last = now;
	upCount = uc, upBytes = ub, upNs = un, upMidWrite = um, syncsAtUnlock = ul, unlockAsks = ua;
	wbCount = wc, wbBytes = wb, wbNs = wn;
	inPlace = ip, cached = cc, forAlignment = ca, unsupported = cu, refused = cr, noRoom = cn;
	uncached = cun, byHost = ch;
	shared = cs, own = co;
	namedMidWrite = nm, refills = rf, refillAsks = ra;
}

/// Counts a copy of `bytes` that started at `start`.
void countCopy(CopyCount &c, uint64_t bytes, uint64_t start)
{
	uint64_t now = nowNs();
	c.count.fetch_add(1, std::memory_order_relaxed);
	c.bytes.fetch_add(bytes, std::memory_order_relaxed);
	c.ns.fetch_add(now - start, std::memory_order_relaxed);
	reportCopies(now);
}

/// Counts a view of a surface made.
void countView(std::atomic<uint64_t> &c)
{
	c.fetch_add(1, std::memory_order_relaxed);
	reportCopies(nowNs());
}

const char *const kCopyReasonNames[kRgfxSurfaceCopyReasons] = {
    "alignment",
    "unsupported",
    "refused by the kext",
    "no room in the kext",
    "asked uncached where every surface is cached",
    "refused by the device",
};

/// Counts a view of `surface` made as a copy for `reason`. Where every surface the kext gives in
/// place is cached (gCacheEvery), the copy is a fallback: the first of each reason in the process
/// is logged at the default level, with the surface's format and shape.
void countCopy(RgfxSurfaceCopyReason reason, IOSurfaceRef surface)
{
	countView(gCopied[reason]);
	static char site;
	if (gCacheEvery.load(std::memory_order_relaxed) && rgfxLogFirst(&site, reason + 1))
		rgfxLogLine(@"RGFX: every surface in place is cached, but a view of %s is a copy (%s): "
		            @"its reason's count is in the surface copies line",
		            describe(surface).c_str(), kCopyReasonNames[reason]);
}

} // namespace

/// A CPU's write lock of a surface as a copy was synced with its pages: `held` where a CPU held the
/// surface locked for writing then, and `unlockSeed` the surface's unlock seed then
/// (RgfxRegion::surfaceSeeds), which the lock's unlock moves.
struct SyncedWrite {
	bool held = false;
	uint32_t unlockSeed = 0;
};

/// What every process holding a surface's shared block agrees on, in the block past the planes'
/// rows, or at its start in place (RgfxSurfaceShadow::header): for a copy, the surface's seed
/// when the block last matched the surface's pages, valid where `serial` is the block's own (a
/// block made again holds an older one's bytes until its first holder writes it); for a cached
/// block in place, the surface's CPU generation, which the kext writes at each read-write CPU
/// lock of the surface (its kRgfxSurfaceCpuGenOffset) and each command buffer that uses the
/// surface names (rgfxIOSurfaceUses), and how many processes hold the surface, which the kext
/// writes as it caches the block, as a process holds the block again and as each client of the
/// surface goes (its kRgfxSurfaceClientsOffset; 0 where it wrote none), which WindowServer's keep
/// reads. And for a copy synced while a CPU held the surface locked for writing (its lock seed
/// past its unlock seed, RgfxRegion::surfaceSeeds), `writeHeld` is 1 and `unlockSeed` the unlock
/// seed then: the copy holds the pages as they were mid-write, and syncs again once the unlock
/// seed moves (RgfxSurfaceShadow::changed). A cached block in place, which holds no copy, keeps
/// its refill record in `unlockSeed` and `writeHeld`, one 64-bit word at the kext's
/// kRgfxSurfaceRefillOffset (RgfxSurfaceRefill.hpp, RgfxSurfaceShadow::refillAt), which the kext
/// writes as it caches the block and at each read-write CPU lock.
struct RgfxSurfaceHeader {
	uint64_t serial;
	uint32_t seed;
	uint32_t clients;
	uint64_t cpuGen;
	uint32_t unlockSeed;
	uint32_t writeHeld;
};

static_assert(offsetof(RgfxSurfaceHeader, cpuGen) == kRgfxSurfaceCpuGenOffset,
              "where the kext writes the CPU generation");
static_assert(offsetof(RgfxSurfaceHeader, clients) == kRgfxSurfaceClientsOffset,
              "where the kext writes the surface's clients");

static_assert(offsetof(RgfxSurfaceHeader, unlockSeed) == kRgfxSurfaceRefillOffset &&
                  offsetof(RgfxSurfaceHeader, writeHeld) == kRgfxSurfaceRefillOffset + 4 &&
                  kRgfxSurfaceRefillOffset % 8 == 0,
              "where the kext writes a cached block's refill record, one aligned word");
static_assert(sizeof(RgfxSurfaceHeader) % alignof(RgfxSurfaceWriters) == 0,
              "the writers follow the header, aligned");
static_assert(sizeof(RgfxSurfaceHeader) == kRgfxSurfaceWritersOffset,
              "where the kext empties a closed context's slots");

/// The GPU's view of one surface, every plane of it: the surface's own pages, used in place,
/// where the host can (`inPlace`, RgfxRegion::acquireSurfacePages), else a copy in a block of the
/// device region: the surface's shared block, which every process holding the surface draws and
/// samples (the kext's, RgfxRegion::acquireSurface), or this process's own block where the kext
/// gives none. Its planes lie in it in order, as the surface's do in its own memory, each at its
/// own offset, so a texture over one plane that reads another (a two-plane YCbCr texture over
/// plane 0 reads plane 1's chroma) finds both in the one buffer, and every texture over the
/// surface reads and writes the same bytes, as Metal's over one surface do. In place, the shared
/// block holds only the header and the writers.
struct RgfxSurfaceShadow {
	IOSurfaceRef surface = nullptr; // retained
	uint32_t surfaceId = 0;
	std::vector<ShadowPlane> planes; // by plane; a surface without planes has the one plane 0
	// The surface as the view was made of it, for the line a view that no longer describes its
	// surface logs (describes): its IOSurfaceGetPlaneCount, allocation and OSType, and when.
	size_t madePlaneCount = 0;
	uint64_t madeAlloc = 0;
	uint32_t madeFormat = 0;
	uint64_t madeNs = 0;
	RgfxRegion::Block block = {};
	RgfxRegion *region = nullptr; // where the block goes back at the copy's end
	id<MTLBuffer> buffer = nil; // the Shared buffer over the view: the pages, or the block
	std::mutex lock;            // one sync at a time in this process
	// Held by the thread that makes the view, from its entry in the registry until its block, its
	// buffer and a copy's first upload are made: a thread that finds the view meanwhile waits for
	// it (shadowFor), as its texture names the buffer.
	std::mutex making;
	bool shared = false;        // the plane's shared block, else this process's own
	bool inPlace = false;       // the GPU uses the surface's pages; the block holds no copy
	bool cached = false;        // in place, and its GPU copy is the host's device cache
	bool beside = false;        // a copy of this process's own while its view lies in place (misfits)
	std::atomic<bool> keepVolatile{false}; // a texture over it set it volatile or empty: unkept
	// The keep stamps (RgfxEncoder::keepStamp) of the command buffers that last named the view
	// as used (a cached one, rgfxIOSurfaceNoteUse) and as synced at its commit (a copy): each
	// command buffer names it once. Relaxed: a lost write only names it once more.
	std::atomic<uint64_t> usedBy{0};
	std::atomic<uint64_t> syncedBy{0};
	uint64_t serial = 0;        // the shared block's
	RgfxSurfaceHeader *header = nullptr; // the shared block's, past the planes' rows of a copy
	uint32_t seed = 0;          // this process's own block: the seed when it last matched
	SyncedWrite ownWrite;       // and the write lock held then (RgfxSurfaceHeader::writeHeld)
	RgfxSurfaceWriters *writers = nullptr; // past the header: the buffers a present waits for
	uint64_t writersAt = 0;                 // their offset in the block
	std::mutex writersLock;                 // one change of this process's slots at a time
	// By slot: the queue this process named there (0: none), and that queue while it lives.
	uint64_t slotQueue[RGFX_SURFACE_WRITER_SLOTS] = {};
	__weak id slotOwner[RGFX_SURFACE_WRITER_SLOTS];
	// Past the writers, in every block (shadowFor): each queue's latest buffer that only reads
	// the view, the same record, which only the bundles read (rgfxIOSurfaceNameOrder); and this
	// process's slots of it, as the writers'.
	RgfxSurfaceWriters *readers = nullptr;
	uint64_t readerQueue[RGFX_SURFACE_WRITER_SLOTS] = {};
	__weak id readerOwner[RGFX_SURFACE_WRITER_SLOTS];

	~RgfxSurfaceShadow();

	/// Names the buffer at `seqno` on `queue` (id `queueId`) among the copy's writers, which
	/// ran after the buffers `named` (its post's SURFACE_ORDER, rgfxIOSurfaceNameOrder). Where no
	/// slot is left, it takes one of this process's whose buffer it runs after (takeOver).
	void noteWriter(id queue, uint64_t queueId, uint64_t seqno,
	                const std::vector<RgfxSurfaceOrderWait> &named)
	{
		std::lock_guard<std::mutex> g(writersLock);
		if (!noteIn(writers, slotQueue, slotOwner, queue, queueId, seqno) &&
		    !takeOver(writers, slotQueue, slotOwner, queue, queueId, seqno, named)) {
			static std::atomic<bool> logged{false};
			if (!logged.exchange(true)) {
				rgfxLogLine(@"RGFX: IOSurface %u: no writer slot left for queue 0x%llx: a present of "
				            @"the surface may show it before the queue's command buffers finish",
				            surfaceId, (unsigned long long)queueId);
			}
		}
	}

	/// Names the buffer at `seqno` on `queue` (id `queueId`) among the copy's readers, which
	/// ran after the buffers `named` (rgfxIOSurfaceNameOrder). Where no reader slot is left, it
	/// is named among the writers instead, whose every slot a later buffer that uses the surface
	/// names, a write as a read would: in the queue's writer slot, a free one, or one of this
	/// process's whose buffer it runs after (takeOver). A read named so is waited for by a later
	/// read too, and by a present, which is later than a Mac would and never sooner.
	void noteReader(id queue, uint64_t queueId, uint64_t seqno,
	                const std::vector<RgfxSurfaceOrderWait> &named)
	{
		std::lock_guard<std::mutex> g(writersLock);
		if (noteIn(readers, readerQueue, readerOwner, queue, queueId, seqno))
			return;
		if (writers != nullptr &&
		    (noteIn(writers, slotQueue, slotOwner, queue, queueId, seqno) ||
		     takeOver(writers, slotQueue, slotOwner, queue, queueId, seqno, named)))
			return;
		static std::atomic<bool> logged{false};
		if (!logged.exchange(true)) {
			rgfxLogLine(@"RGFX: IOSurface %u: no reader or writer slot left for queue 0x%llx: a later "
			            @"write of the surface by another queue may not wait for its reads",
			            surfaceId, (unsigned long long)queueId);
		}
	}

	/// Where `queue` finds no slot of `rec` (noteIn): gives it a slot of this process's that
	/// names a buffer of another of its queues which the buffer at `seqno` runs after on the GPU,
	/// its post having named that queue at the slot's seqno or later (`named`): a buffer that
	/// names the slot from then on runs after both, as it would have run after each. A slot of
	/// another process's is never written here, and one raised past what `named` holds is kept.
	/// False where none is. Under writersLock.
	static bool takeOver(RgfxSurfaceWriters *rec, uint64_t (&queues)[RGFX_SURFACE_WRITER_SLOTS],
	                     __weak id (&owners)[RGFX_SURFACE_WRITER_SLOTS], id queue,
	                     uint64_t queueId, uint64_t seqno,
	                     const std::vector<RgfxSurfaceOrderWait> &named)
	{
		for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
			const uint64_t holder = queues[i];
			if (holder == 0 || holder == queueId)
				continue;
			// Only this process writes the slot.
			const uint64_t held = __atomic_load_n(&rec->writers[i].seqno, __ATOMIC_RELAXED);
			auto it = std::find_if(named.begin(), named.end(),
			                       [holder](const auto &w) { return w.queue_obj_id == holder; });
			if (it == named.end() || it->seqno < held)
				continue;
			give(rec, queues, owners, i, queue, queueId, seqno);
			return true;
		}
		return false;
	}

	/// Raises `queue`'s slot of `rec` to `seqno`: the slot it holds, else one of ours whose queue
	/// is gone, else an empty one; false where none is left. Under writersLock.
	static bool noteIn(RgfxSurfaceWriters *rec, uint64_t (&queues)[RGFX_SURFACE_WRITER_SLOTS],
	                   __weak id (&owners)[RGFX_SURFACE_WRITER_SLOTS], id queue, uint64_t queueId,
	                   uint64_t seqno)
	{
		for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
			if (queues[i] == queueId) {
				// Only this process writes the slot: its seqno only rises.
				uint64_t *s = &rec->writers[i].seqno;
				if (__atomic_load_n(s, __ATOMIC_RELAXED) < seqno)
					__atomic_store_n(s, seqno, __ATOMIC_RELEASE);
				return true;
			}
		}
		for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
			if (queues[i] != 0 && owners[i] == nil) {
				// A queue of ours that is gone, its buffers all finished: the slot is ours to give.
				give(rec, queues, owners, i, queue, queueId, seqno);
				return true;
			}
		}
		for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
			uint64_t empty = 0;
			if (queues[i] == 0 &&
			    __atomic_compare_exchange_n(&rec->writers[i].queue_obj_id, &empty, queueId, false,
			                                __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
				__atomic_store_n(&rec->writers[i].seqno, seqno, __ATOMIC_RELEASE);
				queues[i] = queueId;
				owners[i] = queue;
				return true;
			}
		}
		return false;
	}

	/// Gives slot `i` of `rec`, ours, to `queue`: its seqno emptied, then the queue, then the
	/// seqno.
	static void give(RgfxSurfaceWriters *rec, uint64_t (&queues)[RGFX_SURFACE_WRITER_SLOTS],
	                 __weak id (&owners)[RGFX_SURFACE_WRITER_SLOTS], uint32_t i, id queue,
	                 uint64_t queueId, uint64_t seqno)
	{
		__atomic_store_n(&rec->writers[i].seqno, 0, __ATOMIC_RELEASE);
		__atomic_store_n(&rec->writers[i].queue_obj_id, queueId, __ATOMIC_RELEASE);
		__atomic_store_n(&rec->writers[i].seqno, seqno, __ATOMIC_RELEASE);
		queues[i] = queueId;
		owners[i] = queue;
	}

	/// Empties this process's slots, of the writers and the readers: the seqno, then the queue.
	void emptyWriters()
	{
		std::lock_guard<std::mutex> g(writersLock);
		emptyIn(writers, slotQueue, slotOwner);
		emptyIn(readers, readerQueue, readerOwner);
	}

	/// Empties the slots of queue `queueId`, of the writers and the readers, that still name its
	/// buffer at `seqno`, which the host has finished: a buffer that named it would wait for
	/// nothing, so the slot is free for a queue of any process to take, and a slot is held only
	/// while the buffer it names runs. A slot a later buffer of the queue raised stays.
	void noteFinished(uint64_t queueId, uint64_t seqno)
	{
		std::lock_guard<std::mutex> g(writersLock);
		finishIn(writers, slotQueue, slotOwner, queueId, seqno);
		finishIn(readers, readerQueue, readerOwner, queueId, seqno);
	}

	static void finishIn(RgfxSurfaceWriters *rec, uint64_t (&queues)[RGFX_SURFACE_WRITER_SLOTS],
	                     __weak id (&owners)[RGFX_SURFACE_WRITER_SLOTS], uint64_t queueId,
	                     uint64_t seqno)
	{
		for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
			// Only this process writes the slot.
			if (queues[i] == queueId &&
			    __atomic_load_n(&rec->writers[i].seqno, __ATOMIC_RELAXED) == seqno) {
				emptySlot(rec, queues, owners, i);
				return;
			}
		}
	}

	static void emptyIn(RgfxSurfaceWriters *rec, uint64_t (&queues)[RGFX_SURFACE_WRITER_SLOTS],
	                    __weak id (&owners)[RGFX_SURFACE_WRITER_SLOTS])
	{
		for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
			if (queues[i] != 0)
				emptySlot(rec, queues, owners, i);
		}
	}

	/// Empties slot `i` of `rec`, ours: the seqno, then the queue.
	static void emptySlot(RgfxSurfaceWriters *rec, uint64_t (&queues)[RGFX_SURFACE_WRITER_SLOTS],
	                      __weak id (&owners)[RGFX_SURFACE_WRITER_SLOTS], uint32_t i)
	{
		__atomic_store_n(&rec->writers[i].seqno, 0, __ATOMIC_RELEASE);
		__atomic_store_n(&rec->writers[i].queue_obj_id, 0, __ATOMIC_RELEASE);
		queues[i] = 0;
		owners[i] = nil;
	}

	uint8_t *copy() const { return const_cast<uint8_t *>(block.ptr); }

	/// What the planes' offsets count from: the surface's base in place, else the copy's.
	uint8_t *pixels() const
	{
		return inPlace ? static_cast<uint8_t *>(IOSurfaceGetBaseAddress(surface)) : copy();
	}

	/// The bytes of the surface's planes, as its CPU mapping lays them out.
	uint64_t planeBytes() const
	{
		uint64_t n = 0;
		for (const ShadowPlane &p : planes) {
			n += p.shape.rowBytes * p.shape.rows;
		}
		return n;
	}

	/// What a texture over the surface tells the host of it (RgfxSurfaceFacts), its YCbCr
	/// matrix as it is now where the view has a chroma plane: only a texture that converts from
	/// a second plane uses it.
	RgfxSurfaceFacts facts() const
	{
		RgfxSurfaceFacts f = {};
		f.surface_pixel_format = IOSurfaceGetPixelFormat(surface);
		f.plane_count = static_cast<uint32_t>(IOSurfaceGetPlaneCount(surface));
		f.width = static_cast<uint32_t>(IOSurfaceGetWidth(surface));
		f.height = static_cast<uint32_t>(IOSurfaceGetHeight(surface));
		if (planes.size() >= 2) {
			f.chroma_offset = planes[1].offset;
			f.chroma_bytes_per_row = planes[1].pitch;
			f.ycbcr_matrix = ycbcrMatrix(surface);
		}
		return f;
	}

	/// The surface's seed when the block last matched its pages, and the write lock a CPU held
	/// then; false where it never has.
	bool syncedSeed(uint32_t *out, SyncedWrite *write = nullptr) const
	{
		if (!shared) {
			*out = seed;
			if (write != nullptr)
				*write = ownWrite;
			return true;
		}
		if (__atomic_load_n(&header->serial, __ATOMIC_ACQUIRE) != serial) {
			return false;
		}
		*out = __atomic_load_n(&header->seed, __ATOMIC_ACQUIRE);
		if (write != nullptr) {
			write->held = __atomic_load_n(&header->writeHeld, __ATOMIC_ACQUIRE) != 0;
			write->unlockSeed = __atomic_load_n(&header->unlockSeed, __ATOMIC_ACQUIRE);
		}
		return true;
	}

	/// The block matches the surface's pages as of seed `s`, a CPU holding the surface locked
	/// for writing then where `write.held` (until the unlock seed moves past `write.unlockSeed`).
	void setSynced(uint32_t s, SyncedWrite write = {})
	{
		if (!shared) {
			seed = s;
			ownWrite = write;
			return;
		}
		// The write lock first: a holder that reads the new seed reads the lock with it.
		__atomic_store_n(&header->unlockSeed, write.unlockSeed, __ATOMIC_RELEASE);
		__atomic_store_n(&header->writeHeld, write.held ? 1u : 0u, __ATOMIC_RELEASE);
		__atomic_store_n(&header->seed, s, __ATOMIC_RELEASE);
		__atomic_store_n(&header->serial, serial, __ATOMIC_RELEASE);
	}

	/// The write lock a CPU holds on the surface now, as the kext reads its seeds: held where the
	/// lock seed is past the unlock seed (IOSurface moves the first at a write lock, the second at
	/// its unlock, both at a GPU write). None known without the kext's seeds.
	SyncedWrite writeNow() const
	{
		uint32_t lockSeed = 0, unlockSeed = 0;
		if (region == nullptr || !region->surfaceSeeds(surfaceId, &lockSeed, &unlockSeed))
			return {};
		return {lockSeed != unlockSeed, unlockSeed};
	}

	/// Why the block no longer matches the surface's pages, in any process that holds the
	/// block: the surface's seed moved since it last did (a CPU wrote the surface under a lock),
	/// or it was synced while a CPU held its write lock, which the CPU has let go since (the
	/// unlock seed moved): the copy holds the pages as they were mid-write. Caller holds `lock`.
	enum class Change { None, Seed, Unlock };
	Change change() const
	{
		uint32_t synced = 0;
		SyncedWrite write = {};
		if (!syncedSeed(&synced, &write) || IOSurfaceGetSeed(surface) != synced)
			return Change::Seed;
		if (!write.held)
			return Change::None;
		gUnlockAsks.fetch_add(1, std::memory_order_relaxed);
		uint32_t lockSeed = 0, unlockSeed = 0;
		return region != nullptr && region->surfaceSeeds(surfaceId, &lockSeed, &unlockSeed) &&
		               unlockSeed != write.unlockSeed
		           ? Change::Unlock
		           : Change::None;
	}
	bool changed() const { return change() != Change::None; }

	/// At a commit that names the cached surface at CPU generation `gen` (rgfxIOSurfaceNameUses),
	/// where the process has the host fill caches again (gRefill): whether the use asks the host to
	/// fill the device cache again at the generation it holds (RGFX_SURFACE_USE_REFILL), as copy
	/// mode syncs a copy again (change), by the generation's refill record in the shared block's
	/// header (RgfxSurfaceRefill.hpp): the first commit once the surface's unlock seed has moved
	/// past the record's, the read-write lock that moved the generation let go, asks, in any
	/// process, whatever filled the cache meanwhile. A commit whose record is settled asks the kext
	/// nothing; any other asks it for the surface's seeds. Without them the record settles at
	/// once: a fill made mid-write stands until the next read-write lock.
	bool refillAt(uint64_t gen)
	{
		auto *at = reinterpret_cast<uint64_t *>(reinterpret_cast<char *>(header) +
		                                        kRgfxSurfaceRefillOffset);
		uint64_t word = __atomic_load_n(at, __ATOMIC_ACQUIRE);
		if (rgfxRefillSettled(word, gen))
			return false;
		gRefillAsks.fetch_add(1, std::memory_order_relaxed);
		uint32_t lockSeed = 0, unlockSeed = 0;
		const bool seeds =
		    region != nullptr && region->surfaceSeeds(surfaceId, &lockSeed, &unlockSeed);
		const RgfxRefillStep step = rgfxRefillStep(word, gen, seeds, lockSeed, unlockSeed);
		// Never over a record another holder or the kext wrote since it was read.
		if (step.write)
			__atomic_compare_exchange_n(at, &word, step.word, false, __ATOMIC_ACQ_REL,
			                            __ATOMIC_ACQUIRE);
		if (step.midWrite)
			gNamedMidWrite.fetch_add(1, std::memory_order_relaxed);
		if (step.refill)
			gRefillsAtUnlock.fetch_add(1, std::memory_order_relaxed);
		if (step.midWrite || step.refill)
			reportCopies(nowNs());
		return step.refill;
	}

	/// The refill refillAt answered a use at `gen` never reached the host: the generation's record
	/// owes it again, unless another holder or the kext wrote a newer one (rgfxRefillLost).
	void refillLost(uint64_t gen)
	{
		auto *at = reinterpret_cast<uint64_t *>(reinterpret_cast<char *>(header) +
		                                        kRgfxSurfaceRefillOffset);
		uint64_t word = __atomic_load_n(at, __ATOMIC_ACQUIRE);
		const RgfxRefillStep step = rgfxRefillLost(word, gen);
		if (step.write)
			__atomic_compare_exchange_n(at, &word, step.word, false, __ATOMIC_ACQ_REL,
			                            __ATOMIC_ACQUIRE);
	}

	/// Pages -> copy, under a read lock of the surface taken before `lock` (the views' lock
	/// order, ViewLock), where `always` or the seed moved (changed) as `lock` is taken; records
	/// the seed. Caller holds neither. Nothing in place.
	void upload(bool always)
	{
		if (inPlace) {
			return;
		}
		uint32_t s = 0;
		uint64_t start = nowNs();
		if (lockSurface(surface, kIOSurfaceLockReadOnly, &s,
		                "its pages are not copied into its GPU view's copy") != kIOReturnSuccess) {
			return;
		}
		ViewLock g(lock);
		const Change why = always ? Change::Seed : change();
		const bool copies = why != Change::None;
		// A CPU that holds the surface locked for writing as the copy is made may not have
		// written all of it yet: the copy is synced again at its unlock (changed). One that
		// locks it later moves the seed past `s`.
		const SyncedWrite write = copies ? writeNow() : SyncedWrite{};
		for (size_t k = 0; copies && k < planes.size(); k++) {
			const ShadowPlane &p = planes[k];
			const uint8_t *src = planeBase(surface, k);
			if (src != nullptr) {
				copyRows(p, copy() + p.offset, p.pitch, src, p.shape.rowBytes);
			}
		}
		IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, &s);
		if (copies) {
			setSynced(s, write);
			countCopy(gUploads, planeBytes(), start);
			if (write.held)
				gUploadsMidWrite.fetch_add(1, std::memory_order_relaxed);
			if (why == Change::Unlock)
				gSyncsAtUnlock.fetch_add(1, std::memory_order_relaxed);
		}
	}

	/// Copy -> pages. A GPU's write, at its buffer's completion, takes no lock: a lock would wait
	/// for the buffer's own writes, which the kext retires only after this, and the seed stays
	/// where the buffer's commit moved it, which the copy recorded then
	/// (rgfxIOSurfaceWritesPosted). A CPU's write goes under the write lock `cpu` holds, taken
	/// before `lock`, and records the seed its unlock leaves, so the next commit does not read
	/// our own write back. Caller holds `lock`. Nothing in place.
	void writeBack(CopyWriteLock *cpu = nullptr)
	{
		if (inPlace || (cpu != nullptr && !cpu->held())) {
			return;
		}
		uint64_t start = nowNs();
		for (size_t k = 0; k < planes.size(); k++) {
			const ShadowPlane &p = planes[k];
			uint8_t *dst = planeBase(surface, k);
			if (dst != nullptr) {
				copyRows(p, dst, p.shape.rowBytes, copy() + p.offset, p.pitch);
			}
		}
		if (cpu != nullptr) {
			const uint32_t s = cpu->unlock();
			// Another process's CPU may hold its own write lock still.
			setSynced(s, writeNow());
		}
		countCopy(gWriteBacks, planeBytes(), start);
	}

	/// Uploads where the block no longer matches the surface's pages (changed): a CPU wrote the
	/// surface under a lock since, or let go of the write lock it held as the block was last
	/// synced. Nothing in place.
	void uploadIfChanged()
	{
		if (inPlace) {
			return;
		}
		{
			ViewLock g(lock);
			if (!changed()) {
				return;
			}
		}
		upload(false);
	}

	/// Plane `p`'s rows from `src` to `dst`, each at its pitch.
	static void copyRows(const ShadowPlane &p, uint8_t *dst, uint64_t dstPitch, const uint8_t *src,
	                     uint64_t srcPitch)
	{
		if (dstPitch == srcPitch) {
			std::memcpy(dst, src, p.shape.rowBytes * p.shape.rows);
			return;
		}
		for (uint64_t r = 0; r < p.shape.rows; r++) {
			std::memcpy(dst + r * dstPitch, src + r * srcPitch, p.shape.rowBytes);
		}
	}
};

namespace {

/// The process's copies by IOSurfaceID. A dead copy's block goes back to the region
/// (RgfxRegion::release), which hands it to the accelerator kext to give out again.
struct Registry {
	std::mutex lock;
	std::map<uint32_t, std::weak_ptr<RgfxSurfaceShadow>> shadows;
	std::map<uint32_t, std::weak_ptr<RgfxSurfaceShadow>> beside; // the copies beside one in place
	size_t sweepAt = 64; // how many entries it holds before the dead copies' go
	// Drops the entries of dead copies, each of which keeps its copy's memory, once there are
	// twice as many as the last sweep left. Caller holds the lock.
	void sweep()
	{
		if (shadows.size() + beside.size() < sweepAt)
			return;
		for (auto *held : {&shadows, &beside})
			for (auto it = held->begin(); it != held->end();)
				it = it->second.expired() ? held->erase(it) : std::next(it);
		sweepAt = std::max<size_t>(64, 2 * (shadows.size() + beside.size()));
	}
};

Registry &registry()
{
	static Registry *r = new Registry(); // never destroyed: copies die at any time
	return *r;
}

} // namespace

RgfxSurfaceShadow::~RgfxSurfaceShadow()
{
	// The buffers that wrote the copy hold it until they finish, so none is left to wait for.
	if (writers != nullptr)
		emptyWriters();
	if (cached)
		gCachedLive.fetch_sub(1, std::memory_order_relaxed);
	// The buffer gives the block back once the host has dropped it (its deallocator); one
	// never made leaves the block to give back here.
	if (buffer != nil)
		buffer = nil;
	else if (block.ok && region != nullptr && shared)
		region->releaseSurface(block.offset);
	else if (block.ok && region != nullptr)
		region->release(block.offset);
	if (surface != nullptr) {
		CFRelease(surface);
	}
}

namespace {

/// Whether `view` lays out the planes of `s` as they are now: as many planes, each of the shape
/// the view was made of. A view the registry holds for the surface's id that does not is not given
/// for the surface (shadowFor), and a texture over a plane past a view's planes is none
/// (RgfxIOSurfaceTexture): the view's planes are where the texture's message says the plane lies,
/// and a plane it does not hold would be sent at offset 0, rows 0 bytes apart.
bool describes(const RgfxSurfaceShadow &view, IOSurfaceRef s)
{
	if (view.planes.size() != std::max<size_t>(IOSurfaceGetPlaneCount(s), 1))
		return false;
	for (size_t k = 0; k < view.planes.size(); k++) {
		const PlaneShape &was = view.planes[k].shape;
		PlaneShape now = {};
		if (!planeShape(s, k, &now) || now.rowBytes != was.rowBytes || now.rows != was.rows ||
		    now.bytesPerElement != was.bytesPerElement || now.elementWidth != was.elementWidth ||
		    now.elementHeight != was.elementHeight)
			return false;
	}
	return true;
}

/// An OSType as its four characters where each is printable, else in hex.
std::string fourCharacters(uint32_t f)
{
	const char c[4] = {char(f >> 24), char(f >> 16), char(f >> 8), char(f)};
	for (char k : c)
		if (k < 0x20 || k >= 0x7f)
			return format("0x%08x", f);
	return format("'%c%c%c%c'", c[0], c[1], c[2], c[3]);
}

/// The views this process found not to describe their surface (describes).
std::atomic<uint64_t> gStaleViews{0};

/// Counts a view that does not describe `asked`, a surface of its id, found `where`, and logs the
/// first few of the process: the surface as the view was made of it, the view's own surface now,
/// and `asked`.
void logStaleView(const RgfxSurfaceShadow &view, IOSurfaceRef asked, const char *where)
{
	const uint64_t n = gStaleViews.fetch_add(1, std::memory_order_relaxed) + 1;
	if (n > 8)
		return;
	IOSurfaceRef own = view.surface;
	rgfxLogLine(@"RGFX: a view does not describe its surface (%s; %llu in the process): made of "
	            @"IOSurface %u, %zu planes, %llu bytes, %s, %llu ms ago, laid out as %zu planes; "
	            @"its surface now %u, %zu planes, %llu bytes, %s; the surface asked is %s, %u, "
	            @"%zu planes, %llu bytes, %s",
	            where, (unsigned long long)n, view.surfaceId, view.madePlaneCount,
	            (unsigned long long)view.madeAlloc, fourCharacters(view.madeFormat).c_str(),
	            (unsigned long long)((nowNs() - view.madeNs) / 1000000), view.planes.size(),
	            IOSurfaceGetID(own), IOSurfaceGetPlaneCount(own),
	            (unsigned long long)IOSurfaceGetAllocSize(own),
	            fourCharacters(IOSurfaceGetPixelFormat(own)).c_str(),
	            asked == own ? "its object" : "another object", IOSurfaceGetID(asked),
	            IOSurfaceGetPlaneCount(asked), (unsigned long long)IOSurfaceGetAllocSize(asked),
	            fourCharacters(IOSurfaceGetPixelFormat(asked)).c_str());
}

/// Whether plane `plane` of `view`, in place, lies at whole texels of `texel` bytes: not where a
/// view made for smaller texels (copyMultiple) meets rows no whole number of these.
bool misfits(const RgfxSurfaceShadow &view, size_t plane, uint64_t texel)
{
	const ShadowPlane &p = view.planes[plane];
	return view.inPlace && (p.offset % texel != 0 || p.pitch % texel != 0);
}

/// The process's GPU view of every plane of `surface`, made (and, a copy, synced) on first use,
/// for a texture over plane `viewed` of `texel` bytes a texel (viewTexel). `beside`: the copy in a
/// block of the process's own that such a texture takes where the view in place does not fit it
/// (misfits). It syncs through the pages: before a commit, from what the GPU wrote in place in
/// command buffers committed before; and as a buffer that writes it completes, under a read-write
/// lock, so the command buffers committed after take its bytes in place (rgfxIOSurfaceWriteBack).
std::shared_ptr<RgfxSurfaceShadow> shadowFor(IOSurfaceRef surface, size_t viewed, uint64_t texel,
                                             RgfxRegion *region, id<MTLDevice> device,
                                             RgfxSerializer *serializer, bool beside = false)
{
	// Every holder lays a copy out alike, from the surface's shape alone: each plane's rows in
	// plane order, then the header, then the writers.
	std::vector<ShadowPlane> planes(std::max<size_t>(IOSurfaceGetPlaneCount(surface), 1));
	uint64_t end = 0;
	for (size_t k = 0; k < planes.size(); k++) {
		ShadowPlane &p = planes[k];
		if (!planeShape(surface, k, &p.shape) || planeBase(surface, k) == nullptr) {
			logNoTexture(surface, "plane shape",
			             format("plane %zu has no rows, or no CPU mapping in this process", k));
			return nullptr;
		}
		p.pitch = alignUp(p.shape.rowBytes, kShadowRowAlign);
		p.offset = alignUp(end, kShadowRowAlign);
		end = p.offset + p.pitch * p.shape.rows;
	}
	// In place, the planes stay where the surface's memory holds them, and the block holds the
	// header and the writers alone.
	std::vector<ShadowPlane> own = planes;
	const uint64_t ownWritersAt = sizeof(RgfxSurfaceHeader);
	const uint64_t ownSize =
	    alignUp(ownWritersAt + sizeof(RgfxSurfaceWriters), RgfxRegion::kDefaultBlockAlign);
	const uint64_t ownLength = alignUp(IOSurfaceGetAllocSize(surface), kSurfacePage);
	uint32_t surfaceId = IOSurfaceGetID(surface);
	Registry &r = registry();
	auto &views = beside ? r.beside : r.shadows;
	// A view the registry held for the id that does not describe the surface (describes); before
	// `shadow`, so it is let go after the registry's lock.
	std::shared_ptr<RgfxSurfaceShadow> stale;
	std::shared_ptr<RgfxSurfaceShadow> shadow;
	// The new view's `making`, held from its entry in the registry until this returns; after
	// `shadow`, so it is let go before a view not made dies.
	std::unique_lock<std::mutex> making;
	{
		std::unique_lock<std::mutex> g(r.lock);
		// A live copy holds its surface, so its id still names that surface. One that does not
		// lay out the surface's planes as they are now is not given: a new view takes its place
		// in the registry, and it lives on for the textures that hold it.
		for (int found = 0; found < 2; found++) {
			auto it = views.find(surfaceId);
			shadow = it != views.end() ? it->second.lock() : nullptr;
			if (shadow == nullptr || shadow == stale)
				break;
			// Its maker may be making its block and buffer still: once it lets go, the buffer
			// is made, or never will be (the maker logged why), and no view is given. Where the
			// maker got no block, this thread asks for one itself.
			g.unlock();
			bool blockless = false;
			{
				std::lock_guard<std::mutex> made(shadow->making);
				blockless = !shadow->block.ok;
				if (!blockless && shadow->buffer == nil)
					return nullptr;
			}
			if (!blockless) {
				if (describes(*shadow, surface))
					return shadow;
				logStaleView(*shadow, surface, "found for its id");
			}
			stale = std::move(shadow);
			g.lock();
		}
		shadow = std::make_shared<RgfxSurfaceShadow>();
		shadow->surface = (IOSurfaceRef)CFRetain(surface);
		shadow->surfaceId = surfaceId;
		shadow->region = region;
		shadow->beside = beside;
		shadow->madePlaneCount = IOSurfaceGetPlaneCount(surface);
		shadow->madeAlloc = IOSurfaceGetAllocSize(surface);
		shadow->madeFormat = IOSurfaceGetPixelFormat(surface);
		shadow->madeNs = nowNs();
		making = std::unique_lock<std::mutex>(shadow->making);
		r.sweep();
		views[surfaceId] = shadow;
	}
	// The registry's lock is let go: the kext's asks below wire a new surface's pages and wait for
	// the host, and hold up only the threads that want this view.
	// The GPU uses the surface's own pages where the host's textures lie over its planes and
	// the kext gives the surface's block in place; else it copies them, as every holder of
	// the surface then does (the kext gives a surface's blocks in one mode).
	RgfxRegion::SurfaceBlock sharedBlock = {};
	std::string notInPlace; // why the view is a copy
	if (!region->hasSurfacePages()) {
		countCopy(kRgfxSurfaceCopiedUnsupported, surface);
		notInPlace = "the device uses no surface in place";
	} else if (beside || !placeInPlace(surface, &own, region->surfacePagesAlignment(),
	                                   gCacheEvery.load(std::memory_order_relaxed), viewed, texel,
	                                   &notInPlace)) {
		countCopy(kRgfxSurfaceCopiedAlignment, surface);
	} else {
		// The bundle asks a device cache for every surface, of any planes and format, as a
		// GPU of its own memory keeps a copy of each surface it uses: a video frame the GPU
		// writes stays in its memory as a window does (design.md, "The device cache"). The
		// outputs of the bundle's own video decoder ask none where the host lands no picture
		// in a cache (RgfxAskUncachedScope), its decode writing their pages.
		// Its layout goes with the ask, by which the host places the cache's first plane where
		// its GPU's textures over the cache may start in place.
		const bool cacheable = tAskUncached == 0;
		RgfxSurfacePagesLayout layout = {};
		const bool laidOut = pagesLayout(surface, own, &layout);
		RgfxRegion::PagesAnswer answer = RgfxRegion::kPagesRefused;
		sharedBlock = region->acquireSurfacePages(IOSurfaceGetBaseAddress(surface), ownLength,
		                                          ownSize, surfaceId, cacheable,
		                                          laidOut ? &layout : nullptr, &answer);
		if (sharedBlock.block.ok) {
			shadow->inPlace = true;
			// Whoever made the block decided: a block another holder made cached is cached
			// for this process too.
			shadow->cached = sharedBlock.cached;
			if (shadow->cached) {
				gCachedLive.fetch_add(1, std::memory_order_relaxed);
				gCached.fetch_add(1, std::memory_order_relaxed);
			}
			countView(gInPlace);
		} else if (answer == RgfxRegion::kPagesUnsupported && !cacheable &&
		           gCacheEvery.load(std::memory_order_relaxed)) {
			// The kext makes every block in place cached or none (`uncacheable`).
			countCopy(kRgfxSurfaceCopiedUncached, surface);
			notInPlace = "it was asked with no device cache, where the device caches every "
			             "surface";
		} else if (answer == RgfxRegion::kPagesUnsupported &&
		           gPagesTaken.load(std::memory_order_relaxed)) {
			countCopy(kRgfxSurfaceCopiedHost, surface);
			notInPlace = "the device refused its pages";
		} else if (answer == RgfxRegion::kPagesUnsupported) {
			countCopy(kRgfxSurfaceCopiedUnsupported, surface);
			notInPlace = "the device uses no surface in place";
		} else if (answer == RgfxRegion::kPagesNoRoom) {
			countCopy(kRgfxSurfaceCopiedNoRoom, surface);
			notInPlace = "the kext had no room for its block in place";
		} else {
			countCopy(kRgfxSurfaceCopiedRefused, surface);
			notInPlace = "the kext gave no block in place";
		}
	}
	uint64_t headerAt = 0, writersAt = ownWritersAt;
	if (shadow->inPlace) {
		shadow->planes = own;
	} else {
		shadow->planes = planes;
		headerAt = alignUp(end, alignof(RgfxSurfaceHeader));
		writersAt = headerAt + sizeof(RgfxSurfaceHeader);
		uint64_t size =
		    alignUp(writersAt + sizeof(RgfxSurfaceWriters), RgfxRegion::kDefaultBlockAlign);
		// The kext finds the surface's shared block by plane 0's pages, which no other
		// surface holds. A copy beside the view in place asks none: the surface's is in place.
		const PlaneShape &first = planes[0].shape;
		if (beside)
			notInPlace = format("its rows in place are no whole texels of %llu bytes",
			                    (unsigned long long)texel);
		else
			sharedBlock = region->acquireSurface(planeBase(surface, 0),
			                                     first.rowBytes * first.rows, size);
		if (!sharedBlock.block.ok) {
			shadow->block = region->allocate(size);
		}
		if (sharedBlock.block.ok)
			gCopyShared.fetch_add(1, std::memory_order_relaxed);
		else if (shadow->block.ok)
			gCopyOwn.fetch_add(1, std::memory_order_relaxed);
		if (!shadow->block.ok && !sharedBlock.block.ok) {
			uint64_t free = 0;
			std::string room = region->freeBytes(&free)
			                       ? format("%llu bytes free", (unsigned long long)free)
			                       : std::string("the kext keeps its free bytes");
			logNoTexture(surface, "region",
			             format("not in place (%s); the kext gave no shared copy block of "
			                    "%llu bytes; and the region has no room for one of the "
			                    "process's own (%s)",
			                    notInPlace.c_str(), (unsigned long long)size, room.c_str()));
		}
	}
	if (sharedBlock.block.ok) {
		shadow->block = sharedBlock.block;
		shadow->shared = true;
		shadow->serial = sharedBlock.serial;
		shadow->header = reinterpret_cast<RgfxSurfaceHeader *>(shadow->copy() + headerAt);
	}
	if (!shadow->block.ok) {
		return nullptr;
	}
	// A block made for this ask holds an older one's bytes: its writers start empty, before
	// any holder's texture names them.
	shadow->writersAt = writersAt;
	shadow->writers = reinterpret_cast<RgfxSurfaceWriters *>(shadow->copy() + writersAt);
	// The readers follow the writers. Every holder asks the block's size from the writers'
	// end alone, so a holder of a bundle without readers asks the same block, and the
	// readers fit in it whatever the surface's shape: the header starts on kShadowRowAlign
	// (a copy's planes start and end on it; in place, at the block's start), the header and
	// both records fit in that much, and the block ends on a multiple of it.
	static_assert(sizeof(RgfxSurfaceHeader) + 2 * sizeof(RgfxSurfaceWriters) <=
	                  kShadowRowAlign,
	              "the header, the writers and the readers fit in one row alignment");
	static_assert(RgfxRegion::kDefaultBlockAlign % kShadowRowAlign == 0,
	              "a block ends on a row alignment");
	shadow->readers = shadow->writers + 1;
	if (!shadow->shared || sharedBlock.fresh)
		std::memset(static_cast<void *>(shadow->writers), 0, 2 * sizeof(RgfxSurfaceWriters));
	uint64_t offset = shadow->block.offset;
	bool shared = shadow->shared;
	void (^letGo)(void) = ^{
		if (shared)
			region->releaseSurface(offset);
		else
			region->release(offset);
	};
	if (shadow->inPlace) {
		// Over the surface's own pages, from its base; the host's span is the block's.
		shadow->buffer = [RgfxBuffer bufferOverSurfacePagesWithContents:shadow->pixels()
		                                                    blockOffset:offset
		                                                      blockSize:shadow->block.size
		                                                         length:ownLength
		                                                        options:MTLResourceStorageModeShared
		                                                    deallocator:letGo
		                                                         device:device
		                                                     serializer:serializer];
	} else {
		// At the host's own GPU address, as over the pages: the host keeps no address the guest
		// picks for a buffer over such a block, so the copy's textures answer none.
		shadow->buffer = [RgfxBuffer bufferOverRegionAtHostAddress:shadow->copy()
		                                             regionOffset:offset
		                                                   length:shadow->block.size
		                                                  options:MTLResourceStorageModeShared
		                                              deallocator:letGo
		                                                   device:device
		                                               serializer:serializer];
	}
	if (shadow->buffer == nil) {
		logNoTexture(surface, "buffer",
		             format("no buffer over its %s", shadow->inPlace ? "pages" : "copy block"));
		return nullptr;
	}
	// In place, the GPU's view is the pages: nothing to sync. This process's own block takes
	// the pages now; a shared one where no holder has synced it with them since their last CPU
	// write.
	if (shadow->inPlace) {
		return shadow;
	}
	if (shared) {
		shadow->uploadIfChanged();
	} else {
		shadow->upload(true);
	}
	return shadow;
}

/// An IOSurface lock of `options` of a cached view's surface, held for its scope, around the
/// texture's own CPU access: the kext's control function brings the GPU's writes from the
/// device cache into the pages, and a read-write lock moves the surface's CPU generation. Nothing
/// for a view not cached, whose pages are the GPU's.
class CachedLock {
public:
	CachedLock(const RgfxSurfaceShadow &s, IOSurfaceLockOptions options)
	    : m_surface(s.cached ? s.surface : nullptr), m_options(options)
	{
		if (m_surface != nullptr &&
		    lockSurface(m_surface, m_options, &m_seed,
		                "a CPU access of its cached view goes on without the GPU's writes "
		                "brought into its pages") != kIOReturnSuccess)
			m_surface = nullptr;
	}
	~CachedLock()
	{
		if (m_surface != nullptr)
			IOSurfaceUnlock(m_surface, m_options, &m_seed);
	}
	CachedLock(const CachedLock &) = delete;
	CachedLock &operator=(const CachedLock &) = delete;

private:
	IOSurfaceRef m_surface;
	IOSurfaceLockOptions m_options;
	uint32_t m_seed = 0;
};

} // namespace

namespace {

// The keep: the views in place the process holds past their textures, so a texture made over the
// same surface soon after finds its view, and the view's block, held, and asks the kext for
// nothing. A compositor makes a texture over its flattened layers' surface each composite and
// lets it go at its end; without the keep each such texture asks the kext for the surface's block
// again, which wires and walks every page of the surface before it finds the block it holds
// (about 140 us for 12 MiB, measured on the RTX 5080 boot, 1.3 asks a composite). WebKit's WebGL
// makes a texture over its drawing buffer each frame (ANGLE's bindTexImage) and lets it go as the
// buffer goes to the display, and the buffer comes back for drawing two or more frames later. A
// block let go sleeps in the kext, but the buffer's trip to the display ends the sleep (as each
// other process lets go of the surface: the kext's dormant blocks, RgfxSurfaceBlocks.hpp), so
// without the keep each frame's texture makes the surface's block anew and waits for the host to
// map its pages (about 40 ms a frame for the 3840x2054 buffer, 15 frames a second, on the RTX
// 5080 boot).
//
// A view stays kept until kKeepNs past its last texture's making, three composites at 60 Hz, and
// while anything else in the process holds its surface (its retain count past the view's own),
// until kKeepHeldNs past it: a ring of buffers turning at a few frames a second keeps its views.
// A surface the view alone holds goes at the first sweep past kKeepNs, so the keep outlives
// neither the surface's last texture nor the process's last other hold of it by much more than
// kKeepNs. The process's commitAndWaitUntilSubmitted calls count no composites: WindowServer makes
// about three a composite (measured on that boot). The keep holds eight views (up to forty in
// WindowServer, below) and at most kKeepMaxBytes of their surfaces, the least recently textured
// let go first. It lets go of all of them at the process's memory pressure and where the kext
// has no room for a block (the region's reclaim, rgfxIOSurfaceKeepReclaim). It also lets a view
// go when setPurgeableState: makes a texture over it volatile or empty.
//
// A kept view holds its surface (CFRetain) as a texture over it does, so
// its IOSurfaceID names no other surface, and its block, so the kext keeps the process's wire of
// the surface's pages as for a live texture: the pages the host maps are the surface's while the
// view is kept, and a texture made over it again is as one made while the last still lived. The
// surface's use count is never touched, so IOSurfaceIsInUse answers as before.
//
// WindowServer's keep also keeps a view of a cached block while another process holds its surface,
// by the kext's count of the surface's clients in the block's header (past WindowServer's own
// one), and lets it go as above once the count is down to WindowServer alone. WindowServer lets a
// layer's contents go as the next ones replace them, and takes them again when they come back: a
// ring of three 3840x2054 buffers turning at 30 Hz came back every 99 ms, and each texture asked
// the kext for the block again, 0.46 to 0.58 ms a frame, while the views went 50 ms past their
// textures (measured on the RTX 5080 boot). The other processes keep by their own holds alone:
// two processes that each kept a view while the other held the surface would keep each other's,
// each view the last hold of the surface in its process, until their caps let them go. A view of
// WindowServer's that another process's kept view alone holds goes once that keep lets go; while
// another process holds the surface of every view WindowServer keeps, its sweep comes kKeepHeldNs
// apart, not kKeepNs. Such views go at the region's reclaim as every kept view does, so the keep
// costs no block a refusal: a texture over one of their surfaces then asks the kext for its block
// again.
constexpr size_t kKeepMaxViews = 8;
constexpr size_t kKeepWideViews = 40;
constexpr uint64_t kKeepMaxBytes = 256ull << 20;
constexpr uint64_t kKeepNs = 50ull * 1000 * 1000;
constexpr uint64_t kKeepHeldNs = 1000ull * 1000 * 1000;
// How long after a view's last texture another over its surface may be the compositor's next pass
// over the same layers: down to four passes a second.
constexpr uint64_t kKeepPassNs = 250ull * 1000 * 1000;

struct Kept {
	std::shared_ptr<RgfxSurfaceShadow> view;
	uint64_t until = 0;     // nowNs() at which it goes where the view alone holds its surface
	uint64_t heldUntil = 0; // nowNs() at which it goes all the same, unless heldElsewhere
	uint64_t passUntil = 0; // nowNs() until which a texture over it may be the next pass's
	uint64_t bytes = 0;     // its surface's
};

/// Whether nothing in the process but `view` holds its surface: the view's is its one retain
/// (the textures over it hold the view, not the surface).
bool viewAloneHolds(const RgfxSurfaceShadow &view)
{
	return CFGetRetainCount(view.surface) <= 1;
}

/// Whether the keep keeps a cached block's view while another process holds its surface: in
/// WindowServer, or as the tests set it (rgfxIOSurfaceKeepCountClients); -1 until first asked.
std::atomic<int> gCountsClients{-1};

bool countsClients()
{
	int on = gCountsClients.load(std::memory_order_relaxed);
	if (on < 0) {
		const char *name = getprogname();
		on = name != nullptr && strcmp(name, "WindowServer") == 0;
		int unset = -1;
		if (!gCountsClients.compare_exchange_strong(unset, on, std::memory_order_relaxed))
			on = unset;
	}
	return on != 0;
}

/// Whether another process holds `view`'s surface, where the keep counts them: the kext's count
/// of its clients in the block's header (RgfxSurfaceHeader::clients) is past this process's one.
/// A block not cached has no count.
bool heldElsewhere(const RgfxSurfaceShadow &view)
{
	return countsClients() && view.cached && view.header != nullptr &&
	       __atomic_load_n(&view.header->clients, __ATOMIC_ACQUIRE) > 1;
}

/// Whether `kept` is due to go at `now` (the keep).
bool keepDue(const Kept &kept, uint64_t now)
{
	const RgfxSurfaceShadow &view = *kept.view;
	if (heldElsewhere(view))
		return false;
	return now >= kept.heldUntil || (now >= kept.until && viewAloneHolds(view));
}

// A pass over many layers need not keep them all. Widen only if the count limit has just cost
// WindowServer two different views it had to make again. Remember the last 32 evictions, enough
// for a ring of forty including the eight still kept. Nothing here holds a surface. Its id may
// be reused, so a match can only change the limit. The registry still decides which view to give.
struct Evictions {
	struct Entry {
		uint32_t id;
		uint64_t bytes, madeNs, passUntil;
	};
	Entry entries[kKeepWideViews - kKeepMaxViews] = {};
	size_t next = 0;
	uint32_t firstId = 0;
	uint64_t firstUntil = 0;

	void record(const Kept &e)
	{
		entries[next] = {e.view->surfaceId, e.bytes, e.view->madeNs, e.passUntil};
		next = (next + 1) % (kKeepWideViews - kKeepMaxViews);
	}

	bool returning(const RgfxSurfaceShadow &view, uint64_t bytes, uint64_t now)
	{
		for (auto &e : entries) {
			if (e.id != view.surfaceId || now >= e.passUntil)
				continue;
			e.passUntil = 0; // consume even a view that lived on through a texture
			if (e.bytes != bytes || e.madeNs == view.madeNs)
				return false;
			if (now < firstUntil && firstId != view.surfaceId)
				return true;
			firstId = view.surfaceId;
			firstUntil = now + kKeepNs;
			return false;
		}
		return false;
	}
};

struct Keep {
	std::mutex lock;
	std::vector<Kept> views; // the least recently textured first
	uint64_t bytes = 0;
	Evictions evictions;
	uint64_t wideUntil = 0;
	uint64_t testNow = 0;
	bool sweeping = false; // a sweep is due
	dispatch_source_t pressure = nil;
};

Keep &keep()
{
	static Keep *k = new Keep(); // never destroyed: views go at any time
	return *k;
}

/// The time the keep goes by: the clock's, or the tests' (rgfxIOSurfaceKeepTimeForTests).
uint64_t keepNow(const Keep &k)
{
	return k.testNow ? k.testNow : nowNs();
}

/// Trim the oldest first. A byte eviction or a return to eight teaches us nothing about the
/// count limit. Only record a view the next pass may still come back to.
void trim(Keep &k, uint64_t now, bool learn, std::vector<std::shared_ptr<RgfxSurfaceShadow>> *gone)
{
	const size_t limit = k.wideUntil ? kKeepWideViews : kKeepMaxViews;
	size_t n = 0;
	while (k.views.size() - n > limit || k.bytes > kKeepMaxBytes) {
		Kept &e = k.views[n++];
		if (learn && !k.wideUntil && k.bytes <= kKeepMaxBytes && now < e.passUntil)
			k.evictions.record(e);
		k.bytes -= e.bytes;
		gone->push_back(std::move(e.view));
	}
	if (n)
		k.views.erase(k.views.begin(), k.views.begin() + n);
}

/// Moves out of `k` (locked) into `gone` the views due to go at `now`, or all of them.
void expire(Keep &k, uint64_t now, bool all, std::vector<std::shared_ptr<RgfxSurfaceShadow>> *gone)
{
	auto out = k.views.begin();
	for (auto it = out; it != k.views.end(); ++it) {
		if (all || keepDue(*it, now) || it->view->keepVolatile.load(std::memory_order_relaxed)) {
			k.bytes -= it->bytes;
			gone->push_back(std::move(it->view));
		} else {
			if (it != out)
				*out = std::move(*it);
			++out;
		}
	}
	k.views.erase(out, k.views.end());
	if (all || (k.wideUntil && now >= k.wideUntil)) {
		k.evictions = {};
		k.wideUntil = 0;
		trim(k, now, false, gone);
	}
}

/// Lets go of the views due to go at `now`, or all of them; their blocks go back outside the
/// keep's lock, as the views die. `now` 0 is the keep's own time.
void sweep(uint64_t now, bool all)
{
	Keep &k = keep();
	std::vector<std::shared_ptr<RgfxSurfaceShadow>> gone;
	{
		std::lock_guard<std::mutex> g(k.lock);
		expire(k, now ? now : keepNow(k), all, &gone);
	}
}

/// Schedules a sweep kKeepNs on, where `k` (locked) holds views and none is due, or kKeepHeldNs
/// on where another process holds the surface of every view it holds: a process that stops making
/// textures lets its kept views go all the same.
void armSweep(Keep &k)
{
	if (k.sweeping || k.views.empty() || k.testNow)
		return;
	k.sweeping = true;
	const bool allElsewhere = std::all_of(k.views.begin(), k.views.end(),
	                                      [](const Kept &e) { return heldElsewhere(*e.view); });
	const uint64_t in = allElsewhere ? kKeepHeldNs : kKeepNs;
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(in)),
	               dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
		Keep &kk = keep();
		std::vector<std::shared_ptr<RgfxSurfaceShadow>> gone;
		{
			std::lock_guard<std::mutex> g(kk.lock);
			kk.sweeping = false;
			if (!kk.testNow)
				expire(kk, nowNs(), false, &gone);
			armSweep(kk);
		}
	});
}

/// Keeps `view`, whose texture was just made, past its textures (the keep); a copy is not kept.
void keepView(const std::shared_ptr<RgfxSurfaceShadow> &view)
{
	if (!view->inPlace)
		return;
	Keep &k = keep();
	std::vector<std::shared_ptr<RgfxSurfaceShadow>> gone;
	std::lock_guard<std::mutex> g(k.lock);
	const uint64_t now = keepNow(k);
	expire(k, now, false, &gone);
	const bool windowServer = countsClients();
	const uint64_t bytes = IOSurfaceGetAllocSize(view->surface);
	const bool eligible = !view->keepVolatile.load(std::memory_order_relaxed) &&
	                      bytes <= kKeepMaxBytes;
	auto held = std::find_if(k.views.begin(), k.views.end(),
	                         [&](const Kept &e) { return e.view == view; });
	if (held != k.views.end()) {
		// Once wide there need be no more misses. Renew only on a recent hit that eight
		// would have missed, before moving it to the most recently textured end.
		if (eligible && k.wideUntil && now < held->passUntil &&
		    static_cast<size_t>(k.views.end() - held) > kKeepMaxViews)
			k.wideUntil = now + kKeepHeldNs;
		k.bytes -= held->bytes;
		// The caller holds the view until after the lock is released.
		k.views.erase(held);
	} else if (eligible && windowServer && !k.wideUntil &&
	           k.evictions.returning(*view, bytes, now)) {
		k.wideUntil = now + kKeepHeldNs;
		k.evictions = {};
	}
	if (eligible) {
		k.views.push_back({view, now + kKeepNs, now + kKeepHeldNs, now + kKeepPassNs, bytes});
		k.bytes += bytes;
	}
	trim(k, now, windowServer, &gone);
	if (k.pressure == nil) {
		k.pressure = dispatch_source_create(
		    DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
		    DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
		    dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
		if (k.pressure != nil) {
			dispatch_source_set_event_handler(k.pressure, ^{
				rgfxIOSurfaceKeepFlush();
			});
			dispatch_resume(k.pressure);
		}
	}
	armSweep(k);
	// `gone` may hold the views' last references: they die once the lock is released (its
	// guard goes first, as it was declared last).
}

} // namespace

void rgfxIOSurfaceKeepFlush(void)
{
	sweep(0, true);
}

bool rgfxIOSurfaceKeepReclaim(void)
{
	Keep &k = keep();
	std::vector<std::shared_ptr<RgfxSurfaceShadow>> gone;
	{
		std::lock_guard<std::mutex> g(k.lock);
		expire(k, 0, true, &gone);
	}
	// The views die here, the least recently textured first, each giving its block back.
	const bool any = !gone.empty();
	for (auto &view : gone)
		view.reset();
	return any;
}

void rgfxIOSurfaceKeepSweepAt(uint64_t now)
{
	sweep(now, false);
}

void rgfxIOSurfaceKeepTimeForTests(uint64_t now)
{
	Keep &k = keep();
	std::lock_guard<std::mutex> g(k.lock);
	k.testNow = now;
	if (!now)
		armSweep(k);
}

void rgfxIOSurfaceKeepCountClients(bool on)
{
	gCountsClients.store(on ? 1 : 0, std::memory_order_relaxed);
}

void rgfxIOSurfaceNoteSurfaceSeeds(bool on)
{
	gSurfaceSeeds.store(on ? 1 : 0, std::memory_order_relaxed);
}

// --- surfaces with no CPU address ----------------------------------------------

bool rgfxIOSurfaceHidden(IOSurfaceRef surface)
{
	const size_t planes = std::max<size_t>(IOSurfaceGetPlaneCount(surface), 1);
	for (size_t k = 0; k < planes; k++)
		if (planeBase(surface, k) == nullptr)
			return true;
	return false;
}

namespace {

/// What this process's textures over a surface with no CPU address share: memory of the GPU's
/// alone, laid out as a copy of the surface is (shadowFor), and the black texture the display
/// shows for the surface.
struct HiddenSurface {
	IOSurfaceRef surface = nullptr; // held, so its id names it while this lives
	std::vector<ShadowPlane> planes;
	uint64_t length = 0;
	RgfxBuffer *bytes = nil; // what reads of the textures see
	RgfxBuffer *zeros = nil; // what `shown` lies over, which nothing writes
	RgfxTexture *shown = nil;
	std::mutex lock;         // `drawn`
	RgfxBuffer *drawn = nil; // what passes draw in a format no texture of its own memory takes

	~HiddenSurface()
	{
		if (surface != nullptr)
			CFRelease(surface);
	}

	RgfxSurfaceFacts facts() const
	{
		RgfxSurfaceFacts f = {};
		f.surface_pixel_format = IOSurfaceGetPixelFormat(surface);
		f.plane_count = static_cast<uint32_t>(IOSurfaceGetPlaneCount(surface));
		f.width = static_cast<uint32_t>(IOSurfaceGetWidth(surface));
		f.height = static_cast<uint32_t>(IOSurfaceGetHeight(surface));
		if (planes.size() >= 2) {
			f.chroma_offset = planes[1].offset;
			f.chroma_bytes_per_row = planes[1].pitch;
			f.ycbcr_matrix = ycbcrMatrix(surface);
		}
		return f;
	}
};

/// The surface id of a texture that shows no surface: a present names it for the scanout, never
/// for a surface.
constexpr uint32_t kShowsNoSurface = 0;

/// The process's hidden surfaces by IOSurfaceID.
struct HiddenSurfaces {
	std::mutex lock;
	std::map<uint32_t, std::weak_ptr<HiddenSurface>> held;
};

HiddenSurfaces &hiddenSurfaces()
{
	static HiddenSurfaces *h = new HiddenSurfaces(); // never destroyed: textures die at any time
	return *h;
}

/// A new buffer of `length` bytes of the GPU's alone, which reads zeros (design.md, "Every new
/// buffer reads zeros").
RgfxBuffer *privateBytes(uint64_t length, id<MTLDevice> device, RgfxSerializer *serializer)
{
	return [RgfxBuffer bufferWithLength:length
	                            options:MTLResourceStorageModePrivate
	                             device:device
	                         serializer:serializer];
}

/// `desc` as the host makes it over memory of the GPU's alone.
RgfxTextureDescriptor privateDescriptor(RgfxTextureDescriptor desc)
{
	desc.options = (desc.options & ~static_cast<uint32_t>(MTLResourceStorageModeMask)) |
	               static_cast<uint32_t>(MTLResourceStorageModePrivate);
	return desc;
}

/// The black texture the display shows for `surface`, of its size, over `*zeros`, which it makes.
RgfxTexture *shownBlack(IOSurfaceRef surface, id<MTLDevice> device, RgfxSerializer *serializer,
                        RgfxBuffer *__strong *zeros)
{
	RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL([MTLTextureDescriptor
	    texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                 width:IOSurfaceGetWidth(surface)
	                                height:IOSurfaceGetHeight(surface)
	                             mipmapped:NO]);
	desc = privateDescriptor(desc);
	const uint64_t pitch = alignUp(uint64_t{4} * desc.width, kShadowRowAlign);
	*zeros = privateBytes(pitch * desc.height, device, serializer);
	if (*zeros == nil)
		return nil;
	RgfxSurfaceFacts facts = {};
	facts.surface_pixel_format = 'BGRA';
	facts.width = desc.width;
	facts.height = desc.height;
	RgfxCreated created = serializer->createTextureFromIOSurface(
	    [*zeros rgfxObjId], 0, pitch, IOSurfaceGetID(surface), 0, desc, RGFX_SURFACE_NO_WRITERS,
	    facts);
	if (created.resource_id == 0 || serializer->refused(created))
		return nil;
	return [[RgfxTexture alloc] initWithObjId:created.obj_id
	                               gpuAddress:0
	                               resourceId:created.resource_id
	                               descriptor:desc
	                                   device:device
	                               serializer:serializer];
}

/// What the process's textures over the hidden `surface` share, made with the first of them; null
/// where the device made none of it.
std::shared_ptr<HiddenSurface> hiddenSurface(IOSurfaceRef surface, id<MTLDevice> device,
                                             RgfxSerializer *serializer)
{
	HiddenSurfaces &all = hiddenSurfaces();
	const uint32_t id = IOSurfaceGetID(surface);
	// Held through the makes, so another thread's texture over the surface finds them: they send
	// and wait for no answer, and a let-go takes no lock.
	std::lock_guard<std::mutex> g(all.lock);
	for (auto it = all.held.begin(); it != all.held.end();)
		it = it->second.expired() ? all.held.erase(it) : std::next(it);
	if (auto it = all.held.find(id); it != all.held.end())
		if (auto held = it->second.lock())
			return held;
	auto h = std::make_shared<HiddenSurface>();
	h->surface = (IOSurfaceRef)CFRetain(surface);
	h->planes.resize(std::max<size_t>(IOSurfaceGetPlaneCount(surface), 1));
	for (size_t k = 0; k < h->planes.size(); k++) {
		ShadowPlane &p = h->planes[k];
		if (!planeShape(surface, k, &p.shape))
			return nullptr;
		p.pitch = alignUp(p.shape.rowBytes, kShadowRowAlign);
		p.offset = alignUp(h->length, kShadowRowAlign);
		h->length = p.offset + p.pitch * p.shape.rows;
	}
	h->bytes = privateBytes(h->length, device, serializer);
	h->shown = h->bytes != nil ? shownBlack(surface, device, serializer, &h->zeros) : nil;
	if (h->shown == nil)
		return nullptr;
	all.held[id] = h;
	return h;
}

} // namespace

@implementation RgfxHiddenSurfaceTexture {
	std::shared_ptr<HiddenSurface> _hidden;
	NSUInteger _plane;
}

+ (instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                            iosurface:(IOSurfaceRef)surface
                                plane:(NSUInteger)plane
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	std::shared_ptr<HiddenSurface> hidden = hiddenSurface(surface, device, serializer);
	if (hidden == nullptr) {
		logNoTexture(surface, "hidden", "the device made no memory for a surface the CPU can't see");
		return nil;
	}
	if (plane >= hidden->planes.size()) {
		logNoTexture(surface, "plane", format("plane %lu, past its planes", (unsigned long)plane));
		return nil;
	}
	const RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL(descriptor);
	const RgfxTextureDescriptor hostDesc = privateDescriptor(desc);
	const ShadowPlane &p = hidden->planes[plane];
	const RgfxSurfaceFacts facts = hidden->facts();
	auto over = [&](RgfxBuffer *bytes) {
		return serializer->createTextureFromIOSurface(
		    [bytes rgfxObjId], p.offset, p.pitch, kShowsNoSurface, static_cast<uint32_t>(plane),
		    hostDesc, RGFX_SURFACE_NO_WRITERS, facts);
	};
	auto made = [&](RgfxCreated created) {
		if (created.resource_id != 0 && !serializer->refused(created))
			return true;
		logNoTexture(surface, "create", "no texture resource id is left, or the device never got "
		                                "its create");
		return false;
	};
	RgfxCreated created = over(hidden->bytes);
	if (!made(created))
		return nil;
	RgfxHiddenSurfaceTexture *t =
	    [[RgfxHiddenSurfaceTexture alloc] initWithObjId:created.obj_id
	                                         gpuAddress:0
	                                         resourceId:created.resource_id
	                                         descriptor:desc
	                                             device:device
	                                         serializer:serializer];
	t->_hidden = hidden;
	t->_plane = plane;
	[t rgfxTakeSurfaceFacts:facts];
	[t rgfxTakeDescriptor:descriptor];
	// What a pass draws goes elsewhere: into a texture of its own memory, which for a format such
	// a texture can't have (rgfxPixelFormatBlock) lies over bytes of the surface's shape.
	if (descriptor.usage == MTLTextureUsageUnknown ||
	    (descriptor.usage & MTLTextureUsageRenderTarget) != 0) {
		RgfxFormatBlock block = {};
		if (rgfxPixelFormatBlock(desc.pixel_format, &block)) {
			MTLTextureDescriptor *own = [descriptor copy];
			own.storageMode = MTLStorageModePrivate;
			t->_rgfxDrawnTo = [RgfxTexture textureWithDescriptor:own
			                                                heap:RGFX_OBJ_NONE
			                                          heapOffset:0
			                                              device:device
			                                          serializer:serializer];
		} else {
			std::lock_guard<std::mutex> g(hidden->lock);
			if (hidden->drawn == nil)
				hidden->drawn = privateBytes(hidden->length, device, serializer);
			RgfxCreated drawn = {};
			if (hidden->drawn != nil && made(drawn = over(hidden->drawn)))
				t->_rgfxDrawnTo = [[RgfxTexture alloc] initWithObjId:drawn.obj_id
				                                          gpuAddress:0
				                                          resourceId:drawn.resource_id
				                                          descriptor:hostDesc
				                                              device:device
				                                          serializer:serializer];
		}
		if (t->_rgfxDrawnTo == nil) {
			logNoTexture(surface, "drawn", "the device made no texture for passes to draw to");
			return nil;
		}
	}
	static char site;
	if (rgfxLogFirst(&site))
		rgfxLogLine(@"RGFX: %s has no CPU address, so its picture is macOS's to hide: textures over "
		            @"it take draws, read none of them, and the display shows it black",
		            describe(surface).c_str());
	return t;
}

RGFX_ANSWERS(IOSurfaceRef, iosurface, _hidden->surface)
RGFX_ANSWERS(NSUInteger, iosurfacePlane, _plane)

// Zeros for the region asked, as far as it lies in the plane.
- (void)getBytes:(void *)pixelBytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
       fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level
            slice:(NSUInteger)slice
{
	RgfxSurfaceCpuSpan span = {};
	if (level != 0 || slice != 0 ||
	    !cpuSpan(self.pixelFormat, _hidden->planes[_plane].shape, region, &span))
		return;
	for (uint64_t r = 0; r < span.rows; r++)
		std::memset(static_cast<uint8_t *>(pixelBytes) + r * bytesPerRow, 0, span.bytes);
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
{
	[self getBytes:pixelBytes
	      bytesPerRow:bytesPerRow
	    bytesPerImage:0
	       fromRegion:region
	      mipmapLevel:level
	            slice:0];
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage
{
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
{
}

@end

@interface RgfxIOSurfaceTexture ()
- (std::shared_ptr<RgfxSurfaceShadow>)rgfxShadow;
- (uint64_t)rgfxOffsetInPlane;
@end

@implementation RgfxIOSurfaceTexture {
	std::shared_ptr<RgfxSurfaceShadow> _shadow;
	// One of `_shadow`'s planes: the texture is made only where its view holds the plane, and a
	// view's planes never change, so `_shadow->planes[_plane]` is always the view's own.
	NSUInteger _plane;
	// Bytes from the plane's first byte to the texture's (textureWithDescriptor:...origin:).
	uint64_t _offset;
}

+ (__kindof RgfxTexture *)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                       iosurface:(IOSurfaceRef)surface
                                           plane:(NSUInteger)plane
                                          region:(RgfxRegion *)region
                                          device:(id<MTLDevice>)device
                                      serializer:(RgfxSerializer *)serializer
{
	if (descriptor != nil && surface != nullptr && serializer != nullptr &&
	    rgfxIOSurfaceHidden(surface))
		return [RgfxHiddenSurfaceTexture textureWithDescriptor:descriptor
		                                             iosurface:surface
		                                                 plane:plane
		                                                device:device
		                                            serializer:serializer];
	return [self textureWithDescriptor:descriptor
	                         iosurface:surface
	                             plane:plane
	                            origin:MTLOriginMake(0, 0, 0)
	                            region:region
	                            device:device
	                        serializer:serializer];
}

+ (instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                            iosurface:(IOSurfaceRef)surface
                                plane:(NSUInteger)plane
                               origin:(MTLOrigin)origin
                               region:(RgfxRegion *)region
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	if (descriptor == nil || surface == nullptr || region == nullptr || serializer == nullptr) {
		logNoTexture(surface, "arguments",
		             descriptor == nil  ? "no descriptor"
		             : surface == nullptr ? "no surface"
		                                  : "no device region or transport");
		return nil;
	}
	if (plane >= std::max<size_t>(IOSurfaceGetPlaneCount(surface), 1)) {
		logNoTexture(surface, "plane", format("plane %lu, past its planes", (unsigned long)plane));
		return nil;
	}
	// shadowFor logs why it made no view.
	const uint64_t texel = viewTexel(descriptor.pixelFormat);
	std::shared_ptr<RgfxSurfaceShadow> shadow =
	    shadowFor(surface, plane, texel, region, device, serializer);
	if (shadow == nullptr) {
		return nil;
	}
	// The plane lies where the view's own planes say, so the view, not the surface's count,
	// bounds it (describes): a view made of the surface as it no longer is gives way to a new
	// one, once; one that still does not lay out the surface's planes makes no texture.
	if (!describes(*shadow, surface)) {
		logStaleView(*shadow, surface, "at a texture's make");
		shadow = shadowFor(surface, plane, texel, region, device, serializer);
		if (shadow == nullptr) {
			return nil;
		}
	}
	if (plane >= shadow->planes.size() || !describes(*shadow, surface)) {
		logNoTexture(surface, "view",
		             format("plane %lu of a view of %zu planes that are not the surface's",
		                    (unsigned long)plane, shadow->planes.size()));
		return nil;
	}
	// Rows in place that are no whole texels of this one's: a copy beside, whose rows any fit.
	if (misfits(*shadow, plane, texel)) {
		shadow = shadowFor(surface, plane, texel, region, device, serializer, true);
		if (shadow == nullptr)
			return nil;
		if (plane >= shadow->planes.size()) {
			logNoTexture(surface, "view", "a copy beside the view in place, of fewer planes");
			return nil;
		}
	}
	// The guest sees the shape it asked for; the host's texture lies over the Shared
	// buffer of its view, so it is Shared.
	RgfxTextureDescriptor desc = rgfxTextureDescriptorFromMTL(descriptor);
	RgfxTextureDescriptor hostDesc = desc;
	hostDesc.options = (hostDesc.options & ~static_cast<uint32_t>(MTLResourceStorageModeMask)) |
	                   static_cast<uint32_t>(MTLResourceStorageModeShared);
	const ShadowPlane &p = shadow->planes[plane];
	// A texture inside its plane lies in the view, in the plane's rows and elements, each pixel
	// an element.
	const uint64_t offset = origin.y * p.pitch + origin.x * p.shape.bytesPerElement;
	const uint64_t width = descriptor.width, height = descriptor.height;
	if (offset != 0 &&
	    (width == 0 || height == 0 || p.shape.elementWidth != 1 || p.shape.elementHeight != 1 ||
	     origin.y + height > p.shape.rows ||
	     (origin.x + width) * p.shape.bytesPerElement > p.shape.rowBytes)) {
		logNoTexture(surface, "origin",
		             format("%llux%llu at (%lu, %lu) of plane %lu, past the plane",
		                    (unsigned long long)width, (unsigned long long)height,
		                    (unsigned long)origin.x, (unsigned long)origin.y, (unsigned long)plane));
		return nil;
	}
	const RgfxSurfaceFacts facts = shadow->facts();
	RgfxCreated created = serializer->createTextureFromIOSurface(
	    [(RgfxResource *)shadow->buffer rgfxObjId], p.offset + offset, p.pitch, shadow->surfaceId,
	    static_cast<uint32_t>(plane), hostDesc, shadow->writersAt, facts);
	if (created.resource_id == 0) {
		// No resource id left: no texture, as Metal answers one it cannot make.
		logNoTexture(surface, "resource id", "every texture resource id is taken");
		return nil;
	}
	if (serializer->refused(created)) {
		logNoTexture(surface, "create", "the device never got its create");
		return nil;
	}
	RgfxIOSurfaceTexture *t = [[RgfxIOSurfaceTexture alloc] initWithObjId:created.obj_id
	                                                           gpuAddress:0
	                                                           resourceId:created.resource_id
	                                                           descriptor:desc
	                                                               device:device
	                                                           serializer:serializer];
	if (t == nil) {
		logNoTexture(surface, "texture", "the texture object was not made");
		return nil;
	}
	keepView(shadow);
	t->_shadow = std::move(shadow);
	t->_plane = plane;
	t->_offset = offset;
	t->_rgfxSurfaceRoot = t;
	[t rgfxTakeSurfaceFacts:facts];
	[t rgfxTakeDescriptor:descriptor];
	return t;
}

// The state answers as any texture's (RgfxTexture); a volatile or empty one, which lets the
// surface's pages be purged, also lets its view go from the keep at once, and keeps it out until
// a texture over the surface is set non-volatile again.
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state
{
	if (_shadow != nullptr &&
	    (state == MTLPurgeableStateVolatile || state == MTLPurgeableStateEmpty ||
	     state == MTLPurgeableStateNonVolatile)) {
		_shadow->keepVolatile.store(state != MTLPurgeableStateNonVolatile,
		                            std::memory_order_relaxed);
		if (state != MTLPurgeableStateNonVolatile)
			sweep(0, false);
	}
	return [super setPurgeableState:state];
}

RGFX_ANSWERS(std::shared_ptr<RgfxSurfaceShadow>, rgfxShadow, _shadow)

// The view of `t`, read with no message and no copy, for the encoders' notes below.
static const std::shared_ptr<RgfxSurfaceShadow> &rgfxShadowOfRoot(
    __unsafe_unretained RgfxIOSurfaceTexture *t)
{
	return t->_shadow;
}

RGFX_ANSWERS(IOSurfaceRef, iosurface, _shadow->surface)

// The texture lies in its view's buffer's allocation, so the textures over one surface share it, as
// Metal's do (measured on the M3 Max under macOS 27: one allocationID and one gpuAddress for two
// textures and a view over a surface, of any storage mode). A view's buffer has no GPU address,
// over the surface's pages in place or over a copy (its create names none), and nor do its
// textures.
RGFX_ANSWERS(uint64_t, gpuAddress, 0)
RGFX_ANSWERS(uint64_t, rgfxAllocationId,
             static_cast<RgfxResource *>(_shadow->buffer).rgfxAllocationId)
RGFX_ANSWERS(NSUInteger, iosurfacePlane, _plane)

// Bytes from the plane's first byte to the texture's: 0 for a texture over its whole plane.
RGFX_ANSWERS(uint64_t, rgfxOffsetInPlane, _offset)

// The bytes the texture takes: its copy of the surface in the region, or the surface's pages its
// buffer lies over in place (SecurityAgent's RenderBox asks as it accounts a surface's texture).
RGFX_ANSWERS(NSUInteger, allocatedSize,
             _shadow->inPlace ? _shadow->buffer.length : static_cast<NSUInteger>(_shadow->block.size))

// The texture's own CPU access reads and writes its view at level 0 / slice 0, in the texels of
// the texture's own format: the copy, a write also going to the surface's pages, or in place the
// pages alone. Row j of the texture's blocks lies at row j of its plane, as Metal lays a texture
// over a surface's plane out (a block-compressed one's rows of blocks on the AMD 5300M and the
// Intel 630 too: oracle_surftex, Q20), whatever the plane's own elements. A texture inside its
// plane (the video driver's, which nothing reads on the CPU) has none, nor has one of a format
// rgfxPixelFormatBlock gives no block (a depth or stencil one, which is Private over a surface).

- (void)getBytes:(void *)pixelBytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
       fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level
            slice:(NSUInteger)slice
{
	RgfxSurfaceCpuSpan span = {};
	if (_offset != 0 || level != 0 || slice != 0 ||
	    !cpuSpan(self.pixelFormat, _shadow->planes[_plane].shape, region, &span)) {
		return;
	}
	_shadow->uploadIfChanged();
	// A cached surface's GPU writes are in the host's device cache: a read lock has the kext
	// bring them into the pages first. Taken before the view's own lock, which a completion
	// takes while the lock may wait for that completion's writes.
	CachedLock cpu(*_shadow, kIOSurfaceLockReadOnly);
	ViewLock g(_shadow->lock);
	const ShadowPlane &p = _shadow->planes[_plane];
	const uint8_t *rows = _shadow->pixels() + p.offset;
	for (uint64_t r = 0; r < span.rows; r++) {
		std::memcpy(static_cast<uint8_t *>(pixelBytes) + r * bytesPerRow,
		            rows + (span.row + r) * p.pitch + span.byte, span.bytes);
	}
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
{
	[self getBytes:pixelBytes
	      bytesPerRow:bytesPerRow
	    bytesPerImage:0
	       fromRegion:region
	      mipmapLevel:level
	            slice:0];
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage
{
	RgfxSurfaceCpuSpan span = {};
	if (_offset != 0 || level != 0 || slice != 0 ||
	    !cpuSpan(self.pixelFormat, _shadow->planes[_plane].shape, region, &span)) {
		return;
	}
	_shadow->uploadIfChanged();
	// A cached surface's GPU copy is the host's device cache: a read-write lock brings the
	// GPU's writes into the pages, and has the next command buffer that uses the surface take
	// the CPU's. Taken before the view's own lock, as in getBytes. So is a copy's write lock,
	// under which the copy's rows go into the pages: a buffer's write-back of the copy takes the
	// view's lock before its writes retire, which the lock waits for.
	CachedLock cpu(*_shadow, 0);
	CopyWriteLock write(_shadow->surface, !_shadow->inPlace);
	ViewLock g(_shadow->lock);
	const ShadowPlane &p = _shadow->planes[_plane];
	uint8_t *rows = _shadow->pixels() + p.offset;
	for (uint64_t r = 0; r < span.rows; r++) {
		std::memcpy(rows + (span.row + r) * p.pitch + span.byte,
		            static_cast<const uint8_t *>(pixelBytes) + r * bytesPerRow, span.bytes);
	}
	_shadow->writeBack(&write);
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
{
	[self replaceRegion:region
	        mipmapLevel:level
	              slice:0
	          withBytes:pixelBytes
	        bytesPerRow:bytesPerRow
	      bytesPerImage:0];
}

@end

void rgfxIOSurfaceSyncBeforeCommit(RgfxEncoder *enc)
{
	for (const std::shared_ptr<void> &p : enc->takeSurfaceSyncs())
		static_cast<RgfxSurfaceShadow *>(p.get())->uploadIfChanged();
}

RgfxAskUncachedScope::RgfxAskUncachedScope()
{
	tAskUncached++;
}

RgfxAskUncachedScope::~RgfxAskUncachedScope()
{
	tAskUncached--;
}

bool rgfxVideoSourceTaken(IOSurfaceRef source, bool deep)
{
	const OSType format = IOSurfaceGetPixelFormat(source);
	const bool taken = deep ? format == 'x420' || format == 'xf20'
	                        : format == '420v' || format == '420f';
	return taken && IOSurfaceGetPlaneCount(source) == 2;
}

bool rgfxVideoSourceTextures(IOSurfaceRef source, bool deep,
                             id<MTLTexture> (^make)(MTLTextureDescriptor *descriptor,
                                                    NSUInteger plane),
                             id<MTLTexture> __strong *luma, id<MTLTexture> __strong *chroma)
{
	if (!rgfxVideoSourceTaken(source, deep))
		return false;
	id<MTLTexture> made[2];
	for (size_t plane = 0; plane < 2; plane++) {
		const MTLPixelFormat format =
		    deep ? (plane == 0 ? MTLPixelFormatR16Unorm : MTLPixelFormatRG16Unorm)
		         : (plane == 0 ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm);
		MTLTextureDescriptor *desc =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
		                                                       width:IOSurfaceGetWidthOfPlane(
		                                                                 source, plane)
		                                                      height:IOSurfaceGetHeightOfPlane(
		                                                                 source, plane)
		                                                   mipmapped:NO];
		desc.usage = MTLTextureUsageShaderRead;
		made[plane] = make(desc, plane);
		if (made[plane] == nil)
			return false;
	}
	*luma = made[0];
	*chroma = made[1];
	return true;
}

// The view of the texture over an IOSurface that `resource` is, or views through any views (the
// root each texture records as it is made); null for any other.
static const std::shared_ptr<RgfxSurfaceShadow> *rgfxSurfaceView(__unsafe_unretained id resource)
{
	if (!RgfxIsResource(resource))
		return nullptr;
	__unsafe_unretained RgfxResource *r = (RgfxResource *)resource;
	__unsafe_unretained RgfxIOSurfaceTexture *root = r->_rgfxSurfaceRoot;
	return root != nil ? &rgfxShadowOfRoot(root) : nullptr;
}

// Records on `enc`, once its command buffer, that its commit syncs `view` where it is a copy.
static void rgfxNoteSync(RgfxEncoder *enc, const std::shared_ptr<RgfxSurfaceShadow> &view)
{
	if (view->inPlace)
		return;
	const uint64_t stamp = enc->keepStamp();
	if (view->syncedBy.load(std::memory_order_relaxed) == stamp)
		return;
	view->syncedBy.store(stamp, std::memory_order_relaxed);
	enc->noteSurfaceSync(view);
}

uint64_t rgfxPlaneRowsHeld(const uint64_t *offsets, size_t count, size_t plane, uint64_t pitch,
                           uint64_t end)
{
	if (plane >= count || pitch == 0)
		return 0;
	const uint64_t first = offsets[plane];
	for (size_t k = 0; k < count; k++) {
		if (offsets[k] > first && offsets[k] < end)
			end = offsets[k];
	}
	return end > first ? (end - first) / pitch : 0;
}

uint64_t rgfxIOSurfaceRowsHeld(__unsafe_unretained id texture)
{
	if (!RgfxIsResource(texture))
		return 0;
	__unsafe_unretained RgfxIOSurfaceTexture *root = ((RgfxResource *)texture)->_rgfxSurfaceRoot;
	if (root == nil || root != texture)
		return 0;
	const std::shared_ptr<RgfxSurfaceShadow> &view = rgfxShadowOfRoot(root);
	if (view == nullptr || !view->inPlace || [root rgfxOffsetInPlane] != 0)
		return 0;
	std::vector<uint64_t> offsets;
	for (const ShadowPlane &p : view->planes)
		offsets.push_back(p.offset);
	const size_t plane = root.iosurfacePlane;
	if (plane >= view->planes.size())
		return 0;
	return rgfxPlaneRowsHeld(offsets.data(), offsets.size(), plane, view->planes[plane].pitch,
	                         IOSurfaceGetAllocSize(view->surface));
}

void rgfxIOSurfaceNoteWrite(RgfxEncoder *enc, __unsafe_unretained id texture)
{
	if (enc == nullptr)
		return;
	if (const std::shared_ptr<RgfxSurfaceShadow> *view = rgfxSurfaceView(texture)) {
		enc->noteSurfaceWrite(*view);
		rgfxNoteSync(enc, *view);
	}
}

void rgfxIOSurfaceNoteUse(RgfxEncoder *enc, __unsafe_unretained id resource)
{
	if (enc == nullptr)
		return;
	const std::shared_ptr<RgfxSurfaceShadow> *view = rgfxSurfaceView(resource);
	if (view == nullptr)
		return;
	rgfxNoteSync(enc, *view);
	const uint64_t stamp = enc->keepStamp();
	if ((*view)->usedBy.load(std::memory_order_relaxed) != stamp) {
		(*view)->usedBy.store(stamp, std::memory_order_relaxed);
		enc->noteSurfaceUse(*view);
	}
}

void rgfxIOSurfaceSetRefill(bool on)
{
	gRefill.store(on, std::memory_order_relaxed);
}

void rgfxIOSurfaceSetCacheEvery(bool on)
{
	gCacheEvery.store(on, std::memory_order_relaxed);
}

void rgfxIOSurfaceSetPagesTaken(bool on)
{
	gPagesTaken.store(on, std::memory_order_relaxed);
}

uint64_t rgfxIOSurfaceCopiedViews(RgfxSurfaceCopyReason reason)
{
	return reason < kRgfxSurfaceCopyReasons ? gCopied[reason].load(std::memory_order_relaxed) : 0;
}

/// Each slot of `rec` that names a queue other than `own`, read as the host reads a writer (its
/// queue, its seqno, then its queue again, a slot whose queue changed between reading as free),
/// added to `waits`: once a queue, at its highest seqno.
static void nameSlots(const RgfxSurfaceWriters *rec, uint64_t own,
                      std::vector<RgfxSurfaceOrderWait> &waits)
{
	for (uint32_t i = 0; i < RGFX_SURFACE_WRITER_SLOTS; i++) {
		const RgfxSurfaceWriter &slot = rec->writers[i];
		const uint64_t queue = __atomic_load_n(&slot.queue_obj_id, __ATOMIC_ACQUIRE);
		if (queue == 0 || queue == own)
			continue;
		const uint64_t seqno = __atomic_load_n(&slot.seqno, __ATOMIC_ACQUIRE);
		if (seqno == 0 || __atomic_load_n(&slot.queue_obj_id, __ATOMIC_ACQUIRE) != queue)
			continue;
		auto it = std::find_if(waits.begin(), waits.end(), [queue](const RgfxSurfaceOrderWait &w) {
			return w.queue_obj_id == queue;
		});
		if (it == waits.end())
			waits.push_back({queue, seqno});
		else if (it->seqno < seqno)
			it->seqno = seqno;
	}
}

std::vector<std::shared_ptr<void>> rgfxIOSurfaceNameUses(
    RgfxEncoder *enc, const std::vector<std::shared_ptr<void>> &writes,
    std::vector<RgfxSurfaceRefillAsk> *refills)
{
	std::vector<std::shared_ptr<void>> uses = enc->takeSurfaceUses();
	if (gCachedLive.load(std::memory_order_relaxed) == 0)
		return uses;
	std::vector<RgfxSurfaceShadow *> named;
	std::vector<RgfxOpSurfaceUse> ops;
	auto name = [&](const std::shared_ptr<void> &p, bool writes) {
		auto *s = static_cast<RgfxSurfaceShadow *>(p.get());
		if (!s->cached)
			return;
		auto it = std::find(named.begin(), named.end(), s);
		if (it != named.end()) {
			if (writes)
				ops[it - named.begin()].flags |= RGFX_SURFACE_USE_WRITES;
			return;
		}
		named.push_back(s);
		RgfxOpSurfaceUse op = {};
		op.block_offset = s->block.offset;
		// As the kext left it at the surface's last read-write CPU lock, in any process.
		op.cpu_gen = __atomic_load_n(&s->header->cpuGen, __ATOMIC_ACQUIRE);
		op.flags = writes ? RGFX_SURFACE_USE_WRITES : 0;
		// The read-write lock that moved the surface to this generation has been let go since its
		// record settled: the host fills the cache again (refillAt).
		if (gRefill.load(std::memory_order_relaxed) && s->refillAt(op.cpu_gen)) {
			op.flags |= RGFX_SURFACE_USE_REFILL;
			refills->push_back({p, op.cpu_gen});
		}
		ops.push_back(op);
	};
	for (const auto &w : writes)
		name(w, true);
	for (const auto &u : uses)
		name(u, false);
	if (!ops.empty())
		enc->prependSurfaceUses(ops.data(), ops.size());
	return uses;
}

void rgfxIOSurfaceRefillsLost(const std::vector<RgfxSurfaceRefillAsk> &refills)
{
	for (const RgfxSurfaceRefillAsk &r : refills)
		static_cast<RgfxSurfaceShadow *>(r.shadow.get())->refillLost(r.gen);
}

std::vector<std::shared_ptr<void>> rgfxIOSurfaceNameOrder(
    RgfxEncoder *enc, const std::vector<std::shared_ptr<void>> &writes,
    const std::vector<std::shared_ptr<void>> &uses, uint64_t queueObjId,
    const RgfxSurfaceOrderWait *upload, std::vector<RgfxSurfaceOrderWait> *named)
{
	std::vector<std::shared_ptr<void>> reads;
	named->clear();
	if (uses.empty() && writes.empty() && upload == nullptr)
		return reads;
	// The buffers of other queues it runs after, as the surfaces' blocks name them now: of each
	// surface it writes, the writers and the readers; of each it only reads, the writers. Each
	// was posted before its slot named it, so before this post.
	std::vector<RgfxSurfaceShadow *> seen;
	std::vector<RgfxSurfaceOrderWait> waits;
	if (upload != nullptr && upload->seqno != 0)
		waits.push_back(*upload);
	for (const auto &w : writes) {
		auto *s = static_cast<RgfxSurfaceShadow *>(w.get());
		if (std::find(seen.begin(), seen.end(), s) != seen.end())
			continue;
		seen.push_back(s);
		if (s->writers != nullptr)
			nameSlots(s->writers, queueObjId, waits);
		nameSlots(s->readers, queueObjId, waits);
	}
	for (const auto &u : uses) {
		auto *s = static_cast<RgfxSurfaceShadow *>(u.get());
		if (std::find(seen.begin(), seen.end(), s) != seen.end())
			continue;
		seen.push_back(s);
		if (s->writers != nullptr)
			nameSlots(s->writers, queueObjId, waits);
		reads.push_back(u);
	}
	enc->prependSurfaceOrder(waits.data(), waits.size());
	*named = std::move(waits);
	return reads;
}

void RgfxSurfaceBindings::rebind(NSUInteger index, __unsafe_unretained id texture, bool overSurface)
{
	auto it = std::find_if(m_bound.begin(), m_bound.end(),
	                       [index](const Bound &b) { return b.index == index; });
	if (!overSurface) {
		if (it != m_bound.end()) {
			m_bound.erase(it);
		}
		return;
	}
	if (it == m_bound.end()) {
		m_bound.push_back({index, texture, false});
		m_changed = true;
	} else if (it->texture != texture) {
		it->texture = texture;
		it->noted = false;
		m_changed = true;
	}
}

RgfxSurfaceBindings::Residency RgfxSurfaceBindings::classify(__unsafe_unretained id resource)
{
	if (resource == nil)
		return Residency::None;
	if (rgfxSurfaceView(resource) == nullptr &&
	    !(RgfxMemoryShadow::anyLive() && rgfxShadowOf(resource) != nullptr))
		return Residency::None;
	return Residency::CheckTexture;
}

void RgfxSurfaceBindings::resident(__unsafe_unretained id resource, Residency &kind)
{
	for (const Resident &r : m_resident) {
		if (r.resource == resource)
			return;
	}
	if (kind == Residency::CheckTexture)
		kind = [resource conformsToProtocol:@protocol(MTLTexture)] ? Residency::Texture
		                                                            : Residency::Buffer;
	m_resident.push_back({resource, kind == Residency::Texture, false});
	m_changed = true;
}

/// Whether the usage `texture` was made with lets a shader write it: ShaderWrite, or Unknown,
/// which allows every use.
static bool rgfxUsageMayWrite(id texture)
{
	const MTLTextureUsage usage = [(id<MTLTexture>)texture usage];
	return usage == MTLTextureUsageUnknown || (usage & MTLTextureUsageShaderWrite) != 0;
}

/// Records on `enc` as written the resident resource at `i`.
void RgfxSurfaceBindings::noteResident(RgfxEncoder *enc, size_t i)
{
	Resident &r = m_resident[i];
	rgfxIOSurfaceNoteWrite(enc, r.resource);
	if (enc != nullptr && RgfxMemoryShadow::anyLive()) {
		if (std::shared_ptr<RgfxMemoryShadow> shadow = rgfxShadowOf(r.resource))
			enc->noteShadowUse(shadow, true);
	}
	r.noted = true;
}

void RgfxSurfaceBindings::noteIndirectWrites(RgfxEncoder *enc)
{
	if (enc != nullptr)
		enc->noteIndirectTextureWrites();
	for (size_t i = 0; i < m_resident.size(); i++) {
		const Resident &r = m_resident[i];
		if (!r.noted && (!r.texture || rgfxUsageMayWrite(r.resource)))
			noteResident(enc, i);
	}
}

void RgfxSurfaceBindings::noteChangedWrites(RgfxEncoder *enc, const RgfxAirFunction *fn)
{
	m_changed = false;
	m_lastFn = fn;
	if (enc != nullptr && !enc->indirectTextureWrites()) {
		bool indirect = fn == nullptr;
		for (size_t i = 0; !indirect && i < fn->arguments.size(); i++) {
			const RgfxAirArgument &a = fn->arguments[i];
			indirect = a.kind == RgfxAirKind::IndirectBuffer && a.writesTextures;
		}
		if (indirect)
			enc->noteIndirectTextureWrites();
	}
	if (m_bound.empty() && m_resident.empty())
		return;
	const bool anywhere = fn != nullptr && rgfxAirWritesTextureAnywhere(*fn);
	for (Bound &b : m_bound) {
		if (b.noted) {
			continue;
		}
		bool writes = fn != nullptr && rgfxAirWritesTexture(*fn, static_cast<uint32_t>(b.index));
		if (!writes && (fn == nullptr || anywhere))
			writes = rgfxUsageMayWrite(b.texture);
		if (writes) {
			rgfxIOSurfaceNoteWrite(enc, b.texture);
			b.noted = true;
		}
	}
	if (m_resident.empty())
		return;
	bool textures = fn == nullptr, buffers = fn == nullptr;
	if (fn != nullptr) {
		for (const RgfxAirArgument &a : fn->arguments) {
			if (a.kind == RgfxAirKind::IndirectBuffer) {
				buffers = true;
				textures = textures || a.writesTextures;
			}
		}
	}
	for (size_t i = 0; i < m_resident.size(); i++) {
		const Resident &r = m_resident[i];
		if (!r.noted && (r.texture ? textures : buffers))
			noteResident(enc, i);
	}
}

RgfxRegion *rgfxIOSurfaceWritesRegion(const std::vector<std::shared_ptr<void>> &writes)
{
	for (const auto &w : writes) {
		auto *s = static_cast<RgfxSurfaceShadow *>(w.get());
		if (s->shared && s->region != nullptr && s->region->hasSurfaceWrites()) {
			return s->region;
		}
	}
	return nullptr;
}

// The surfaces of `writes` with shared blocks in `region`, each once: a process's own block names
// no surface the kext knows, and no other process reads it.
static std::vector<RgfxSurfaceShadow *>
rgfxSharedWrites(RgfxRegion *region, const std::vector<std::shared_ptr<void>> &writes)
{
	std::vector<RgfxSurfaceShadow *> named;
	for (const auto &w : writes) {
		auto *s = static_cast<RgfxSurfaceShadow *>(w.get());
		if (!s->shared || s->region != region ||
		    std::find(named.begin(), named.end(), s) != named.end()) {
			continue;
		}
		named.push_back(s);
	}
	return named;
}

static std::vector<uint64_t> rgfxWriteWords(const std::vector<RgfxSurfaceShadow *> &named)
{
	std::vector<uint64_t> words;
	words.reserve(named.size() * 2);
	for (const RgfxSurfaceShadow *s : named) {
		words.push_back(s->block.offset);
		words.push_back(s->surfaceId);
	}
	return words;
}

std::vector<uint64_t> rgfxIOSurfaceWriteWords(RgfxRegion *region,
                                              const std::vector<std::shared_ptr<void>> &writes)
{
	return rgfxWriteWords(rgfxSharedWrites(region, writes));
}

void rgfxIOSurfaceWritesPosted(RgfxRegion *region, const std::vector<std::shared_ptr<void>> &writes,
                               uint64_t queueObjId, uint64_t seqno)
{
	const std::vector<RgfxSurfaceShadow *> named = rgfxSharedWrites(region, writes);
	const std::vector<uint64_t> words = rgfxWriteWords(named);
	region->noteSurfaceWrites(queueObjId, seqno, words.data(),
	                          static_cast<uint32_t>(words.size() / 2));
	// The kext moved each surface's seed for the GPU's write, which a copy holds: the copy now
	// stands for the surface as of that seed, over any write a CPU's lock held meanwhile is for.
	for (RgfxSurfaceShadow *s : named) {
		if (s->inPlace) {
			continue;
		}
		ViewLock g(s->lock);
		s->setSynced(IOSurfaceGetSeed(s->surface));
	}
}

void rgfxIOSurfaceRetire(RgfxRegion *region, uint64_t queueObjId, uint64_t seqno)
{
	region->retireSurfaceWrites(queueObjId, seqno);
}

void rgfxIOSurfaceNoteCommitted(const std::vector<std::shared_ptr<void>> &writes, id queue,
                                uint64_t queueObjId, uint64_t seqno,
                                const std::vector<RgfxSurfaceOrderWait> &named)
{
	std::vector<RgfxSurfaceShadow *> done;
	for (const auto &w : writes) {
		auto *s = static_cast<RgfxSurfaceShadow *>(w.get());
		if (std::find(done.begin(), done.end(), s) != done.end()) {
			continue;
		}
		done.push_back(s);
		s->noteWriter(queue, queueObjId, seqno, named);
	}
}

void rgfxIOSurfaceNoteRead(const std::vector<std::shared_ptr<void>> &reads, id queue,
                           uint64_t queueObjId, uint64_t seqno,
                           const std::vector<RgfxSurfaceOrderWait> &named)
{
	for (const auto &r : reads)
		static_cast<RgfxSurfaceShadow *>(r.get())->noteReader(queue, queueObjId, seqno, named);
}

void rgfxIOSurfaceNoteFinished(const std::vector<std::shared_ptr<void>> &writes,
                               const std::vector<std::shared_ptr<void>> &reads,
                               uint64_t queueObjId, uint64_t seqno)
{
	for (const std::vector<std::shared_ptr<void>> *views : {&writes, &reads}) {
		for (const auto &v : *views)
			static_cast<RgfxSurfaceShadow *>(v.get())->noteFinished(queueObjId, seqno);
	}
}

uint64_t rgfxIOSurfaceLocksUnderView(void)
{
	return gLocksUnderView.load(std::memory_order_relaxed);
}

uint64_t rgfxIOSurfaceStaleViews(void)
{
	return gStaleViews.load(std::memory_order_relaxed);
}

void rgfxIOSurfaceKeepViewPlanesForTests(IOSurfaceRef surface, size_t keep)
{
	Registry &r = registry();
	std::lock_guard<std::mutex> g(r.lock);
	auto it = r.shadows.find(IOSurfaceGetID(surface));
	std::shared_ptr<RgfxSurfaceShadow> view = it != r.shadows.end() ? it->second.lock() : nullptr;
	// A vector of its own, so that the planes past `keep` are not held at all.
	if (view != nullptr && keep < view->planes.size())
		view->planes = std::vector<ShadowPlane>(view->planes.begin(), view->planes.begin() + keep);
}

uint64_t rgfxIOSurfaceNilLog(IOSurfaceRef surface, const char *cause, std::string *line)
{
	NilLog &l = nilLog();
	std::lock_guard<std::mutex> g(l.lock);
	auto it = l.seen.find(NilLog::key(surface, cause));
	if (it == l.seen.end()) {
		line->clear();
		return 0;
	}
	*line = it->second.second;
	return it->second.first;
}

bool rgfxIOSurfaceWritesInPlace(const std::vector<std::shared_ptr<void>> &writes)
{
	for (const auto &w : writes) {
		if (!static_cast<RgfxSurfaceShadow *>(w.get())->inPlace) {
			return false;
		}
	}
	return true;
}

void rgfxIOSurfaceWriteBack(const std::vector<std::shared_ptr<void>> &writes)
{
	std::vector<RgfxSurfaceShadow *> done;
	for (const auto &w : writes) {
		auto *s = static_cast<RgfxSurfaceShadow *>(w.get());
		if (std::find(done.begin(), done.end(), s) != done.end()) {
			continue;
		}
		done.push_back(s);
		// A copy beside the view in place: under a read-write lock, which has the device cache's
		// next use take the pages. The kext was named none of its writes, so the lock waits for none
		// of them; it is taken before the view's own lock.
		CopyWriteLock cpu(s->surface, s->beside);
		ViewLock g(s->lock);
		s->writeBack(s->beside ? &cpu : nullptr);
	}
}
