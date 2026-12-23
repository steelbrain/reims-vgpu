// The native test of RgfxDisplayModes.hpp: across a change of the device's modes at any
// moment of WindowServer's display setup, the framebuffer's answers stay consistent: the mode
// it answers as current is always one it lists, the startup mode follows the device, a change
// before IOFramebuffer registers its connect interrupt fires once it does, and the mode
// configuration a WindowServer left goes at the next server connection after a change.
#include "RgfxDisplayModes.hpp"
#include "check.hpp"

#include <cstdio>

namespace {
// The OS's timing, which the rules only keep.
struct Timing {
	uint32_t tag;
};

constexpr uint32_t kMax = 4;
using Modes = RgfxDisplayModes<Timing, kMax>;
constexpr int32_t kReservedBase = static_cast<int32_t>(0x80000000u);
constexpr int32_t kProgrammed = static_cast<int32_t>(0x80001000u);

// The host's modes: the window before its first draw, and its size after, at 120 Hz.
constexpr RgfxMode kOffered = {0, 1920, 1080, 120000};
constexpr RgfxMode kWindow = {0, 3840, 2400, 120000};
constexpr RgfxMode kResized = {0, 2560, 1600, 120000};

bool lists(const Modes &m, int32_t id)
{
	int32_t ids[kMax + 1];
	uint32_t n = m.list(ids);
	for (uint32_t i = 0; i < n; i++) {
		if (ids[i] == id)
			return true;
	}
	return false;
}

// What WindowServer reads at its display setup: the mode set (getCurrentDisplayMode), which
// the list holds (getDisplayModes) and whose information the framebuffer gives.
bool consistent(const Modes &m)
{
	int32_t current = m.haveCurrent ? m.current.id : m.startupId;
	RgfxMode info;
	return lists(m, current) && m.modeFor(current, &info) && m.modeFor(m.startupId, &info);
}

// The framebuffer's start: the device's first list, its startup mode set (enableController).
Modes started(const RgfxMode &first)
{
	Modes m;
	m.reset();
	check(m.take(&first, 1, 0), "the first list is a change");
	check(m.startupId == m.preferredId && m.preferredId != 0, "the start takes the preferred mode");
	RgfxMode startup;
	check(m.modeFor(m.startupId, &startup), "the startup mode has its information");
	m.set(startup);
	check(consistent(m), "the started framebuffer's answers are consistent");
	return m;
}

void aChangeBeforeTheConnectInterruptIsRegistered()
{
	// The window draws only after the start's GET_DISPLAYS, so the device's list changes right
	// after the start's first mode is set, before IOFramebuffer registers its connect
	// interrupt; WindowServer is already waiting to open the framebuffer.
	Modes m = started(kOffered);
	int32_t offered = m.current.id;
	RgfxConnectChange connect = {};
	check(m.take(&kWindow, 1, 0), "the window's size is a change");
	check(!connect.changed(false), "no interrupt registered: the change waits");

	int32_t window = m.preferredId;
	check(window != offered, "the window's mode has an ID of its own");
	check(m.current.id == offered && lists(m, offered), "the mode set stays listed");
	check(lists(m, window), "the device's mode is listed");
	check(m.list(nullptr) == 2, "both, and nothing else");
	check(m.startupId == window, "the startup mode follows the device");
	check(consistent(m), "the answers stay consistent");
	RgfxMode info;
	check(m.modeFor(offered, &info) && !m.isPreferred(info), "the mode set is not preferred");
	check(m.modeFor(window, &info) && m.isPreferred(info), "the device's mode is");

	// IOFramebuffer registers the interrupt, off, then turns it on: the change fires once.
	check(!connect.armed(false), "registered off: it still waits");
	check(connect.armed(true), "on: the change fires");
	check(!connect.armed(true), "once");

	// WindowServer sets the device's mode: the old one is no longer listed.
	RgfxMode shown;
	check(m.modeFor(window, &shown), "the window's mode has its information");
	m.set(shown);
	check(!lists(m, offered) && m.list(nullptr) == 1, "the old mode drops once another is set");
	check(consistent(m), "and the answers stay consistent");
}

void aChangeBetweenTheCurrentModeAndTheList()
{
	// WindowServer reads the count and the mode set, then the list changes before it reads
	// the list: the list it is given in the count it was told still names the mode set.
	Modes m = started(kWindow);
	int32_t window = m.current.id;
	uint32_t reported = m.list(nullptr);
	check(reported == 1, "one mode reported");
	RgfxConnectChange connect = {};
	check(m.take(&kResized, 1, 0), "the resize is a change");
	check(connect.changed(true), "the registered interrupt fires at once");
	int32_t out[kMax + 1] = {};
	m.fill(out, reported);
	check(out[0] == window, "the reported list holds the mode set");

	// The connect interrupt has WindowServer ask again: both, the device's preferred.
	reported = m.list(nullptr);
	check(reported == 2, "the mode set and the device's mode");
	m.fill(out, reported);
	check((out[0] == window || out[1] == window) && out[0] != out[1], "each once");
	check(m.startupId == m.preferredId && m.preferredId != window, "the startup follows");
	check(consistent(m), "the answers stay consistent");
}

void aChangeAfterTheStartupModeIsSet()
{
	// WindowServer programs the window's timing, sets it and makes it the startup mode; then
	// the window is resized, and that WindowServer ends before it takes the change in.
	Modes m = started(kWindow);
	RgfxModeConfig config = {};
	config.listChanged(); // the start's first list
	check(config.serverOpens(), "the first server connection: nothing left to keep");

	Timing timing = {7};
	m.clearProgrammed();
	check(m.addProgrammed(kProgrammed, kWindow, timing, kReservedBase), "the timing is programmed");
	check(!m.addProgrammed(kProgrammed, kWindow, timing, kReservedBase), "an ID once");
	check(!m.addProgrammed(5, kWindow, timing, kReservedBase), "only from the reserved base");
	m.followProgrammed();
	check(m.current.id == kProgrammed, "the mode set takes the programmed ID");
	check(m.list(nullptr) == 1 && lists(m, kProgrammed), "the list is the programmed timing");
	RgfxMode set;
	check(m.modeFor(kProgrammed, &set) && m.isPreferred(set), "which is the preferred mode's");
	m.set(set);
	m.startupId = kProgrammed;
	check(consistent(m), "consistent before the change");

	check(m.take(&kResized, 1, 0), "the resize is a change");
	config.listChanged();
	check(lists(m, kProgrammed), "the programmed mode set stays listed");
	check(lists(m, m.preferredId), "the device's new mode is listed");
	check(m.list(nullptr) == 2, "both, and nothing else");
	check(m.startupId == m.preferredId, "the startup mode follows the device");
	check(consistent(m), "the answers stay consistent");
	const Modes::Programmed *p = m.programmedFor(kProgrammed);
	check(p && p->timing.tag == 7, "the programmed timing is kept");

	// The next WindowServer's server connection drops the configuration made from the old list.
	check(config.serverOpens(), "a changed list: the configuration goes");
	check(!config.serverOpens(), "an unchanged one: it stays");
}

void idsStayWithTheirModes()
{
	Modes m = started(kWindow);
	int32_t window = m.current.id;
	RgfxMode both[2] = {kResized, kWindow};
	check(m.take(both, 2, 0), "a new mode listed is a change");
	int32_t resized = m.preferredId;
	check(resized != window, "the new mode has a new ID");
	check(lists(m, window) && m.list(nullptr) == 2, "a listed mode keeps its ID");
	check(!m.take(both, 2, 0), "the same list again is no change");
	check(m.take(both, 2, 1), "another preferred mode is a change");
	check(m.preferredId == window, "the preferred mode is the one named");
	check(m.take(&kResized, 1, 7), "a dropped mode is a change");
	check(m.preferredId == resized, "no preferred mode named: the first");
	check(m.modeCount == 1 && m.current.id == window, "the mode set stays set");
	check(m.take(both, 2, 0), "listed again");
	check(m.modes[1].id == window, "the mode set's mode takes back its ID");
}

// The HiDPI flag is for the modes of a display on a host screen above 1x whose pixels halve
// exactly, at any width: the window's on a screen at twice its points keeps it as it shrinks, one
// on a screen at 1x never has it, and one of an odd size never does, which WindowServer would run
// at half pixels.
void hiDpiModesHalveExactly()
{
	constexpr uint32_t k1x = 120, k2x = 240, kKde = 252;
	check(RgfxMode{0, 2880, 1800, 60000}.hiDpi(k2x), "2880x1800 at 2x");
	check(RgfxMode{0, 3840, 2160, 60000}.hiDpi(k2x), "3840x2160 at 2x");
	check(kWindow.hiDpi(kKde), "the window's 3840x2400 at 2.1x");
	check(RgfxMode{0, 2878, 1800, 60000}.hiDpi(k2x), "below 2880 pixels wide at 2x");
	check(RgfxMode{0, 2720, 1536, 60000}.hiDpi(kKde), "2720x1536 at 2.1x");
	check(!RgfxMode{0, 3840, 2160, 60000}.hiDpi(k1x), "not 3840x2160 at 1x");
	check(!kWindow.hiDpi(0), "not with no scale from the host");
	check(!kOffered.hiDpi(0), "not the 1920x1080 offered before the window draws");
	check(!RgfxMode{0, 3841, 2161, 60000}.hiDpi(k2x), "not an odd width and height");
	check(!RgfxMode{0, 3662, 2039, 60000}.hiDpi(k2x), "not an odd height");
	check(!RgfxMode{0, 3663, 2040, 60000}.hiDpi(k2x), "not an odd width");
}

// A mode the device no longer shows, which the framebuffer lists while it is the mode set, is
// answered never shown and not valid, so no WindowServer restores it to a resized display; the
// device's modes, and the mode set while the device shows it, keep their own flags.
void aModeTheDeviceNoLongerShowsIsNeverShown()
{
	constexpr uint32_t kShownFlags = 0x02800007; // valid, safe, default, valid for HiDPI, native
	check(rgfxListedModeFlags(kShownFlags, false) == kShownFlags, "a shown mode keeps its flags");
	check(rgfxListedModeFlags(kShownFlags, true) == 0x80, "a stale one: never shown, no other flag");
	check((rgfxListedModeFlags(0x00000003, true) & 0x7) == 0, "not valid, not safe, not default");

	Modes none;
	none.reset();
	check(!none.stale(1), "before the device's first list nothing is stale");

	Modes m = started(kWindow);
	int32_t window = m.current.id;
	check(!m.stale(window), "the mode set the device shows is not stale");
	check(m.take(&kResized, 1, 0), "the resize is a change");
	check(lists(m, window) && m.stale(window), "the old mode set is listed, and stale");
	check(!m.stale(m.preferredId), "the device's new mode is not");
	RgfxMode shown;
	check(m.modeFor(m.preferredId, &shown), "the new mode has its information");
	m.set(shown);
	check(!lists(m, window) && !m.stale(m.current.id), "once set, the old one goes");
	RgfxMode both[2] = {kResized, kWindow};
	RgfxMode again;
	check(m.take(both, 2, 0) && m.deviceMode(kWindow.width, kWindow.height, kWindow.refreshMhz,
	                                          &again),
	      "the device shows the window's size again");
	check(!m.stale(again.id) && !m.stale(m.current.id), "neither is stale");

	// A programmed timing of a size the device no longer shows is stale; one it shows is not.
	Modes p = started(kWindow);
	Timing timing = {3};
	p.clearProgrammed();
	check(p.addProgrammed(kProgrammed, kWindow, timing, kReservedBase), "the timing is programmed");
	p.followProgrammed();
	check(!p.stale(kProgrammed), "the programmed timing of the device's size is not stale");
	check(p.take(&kResized, 1, 0) && p.stale(kProgrammed), "after the resize it is");
}

// A display's modes as the host lists them: each size at each rate, the first the preferred one.
using Listed = RgfxDisplayModes<Timing, 8>;
template <uint32_t N> Listed listed(const RgfxMode (&modes)[N])
{
	static_assert(N <= 8, "the list holds them");
	Listed m;
	m.reset();
	check(m.take(modes, N, 0), "the list is taken");
	return m;
}
// Whether, on a host screen of `scale120ths`, the guest may start on just the modes `startable`
// has the bits of.
template <uint32_t N>
bool only(const RgfxMode (&modes)[N], uint32_t startable, uint32_t scale120ths = 120)
{
	const Listed m = listed(modes);
	for (uint32_t i = 0; i < N; i++) {
		if (m.starts(m.modes[i], scale120ths) != ((startable >> i) & 1))
			return false;
	}
	return true;
}

// Of a display 3840 pixels or more either way and faster than 60 Hz, the guest may start only on
// the modes at the screen's rate, at the screen's size or a larger one whose text is as large as
// the host's; of any other display, on every mode.
void aLargeFastDisplayStartsAtItsScreensRateAndSize()
{
	const RgfxMode fast[] = {{0, 3840, 2160, 180000}, {0, 3360, 1890, 180000},
	                         {0, 3840, 2160, 60000},  {0, 3360, 1890, 60000},
	                         {0, 5120, 2880, 180000}, {0, 5120, 2880, 60000}};
	check(only(fast, 0x11, 180), "180 and 60 Hz at 1.5x: the two at 180 Hz");
	const RgfxMode close[] = {{0, 3840, 2400, 180000}, {0, 1920, 1200, 180000},
	                          {0, 3840, 2400, 144000}, {0, 3840, 2400, 120000}};
	check(only(close, 0x1), "180, 144 and 120 Hz: the one at 180 Hz");
	const RgfxMode alone[] = {{0, 3840, 2400, 119880}, {0, 3360, 2100, 119880}};
	check(only(alone, 0x1), "119.88 Hz alone: the screen's size");
	const RgfxMode hundred[] = {{0, 3840, 2160, 100000}, {0, 3840, 2160, 60000}};
	check(only(hundred, 0x1), "100 and 60 Hz: the one at 100 Hz");
	const RgfxMode tall[] = {{0, 2160, 3840, 144000}, {0, 2160, 3840, 60000}};
	check(only(tall, 0x1), "a screen on its side counts by its height");
	const RgfxMode larger[] = {{0, 2880, 1800, 120000}, {0, 1440, 900, 120000},
	                           {0, 2880, 1800, 60000},  {0, 3840, 2400, 120000}};
	check(only(larger, 0x9, 180), "the larger size alone 3840 wide, at 1.5x");
	check(only(larger, 0x1, 240), "the same at 2x: the screen's size");

	const RgfxMode slow[] = {{0, 3840, 2160, 60000}, {0, 3360, 1890, 60000},
	                         {0, 3840, 2160, 50000}};
	check(only(slow, 0x7), "60 Hz: every mode");
	const RgfxMode small[] = {{0, 2560, 1440, 180000}, {0, 1920, 1080, 180000},
	                          {0, 2560, 1440, 60000}};
	check(only(small, 0x7), "2560 x 1440 at 180 Hz: every mode");
	const RgfxMode slower[] = {{0, 3840, 2160, 60000}, {0, 3840, 2160, 120000}};
	check(only(slower, 0x3), "a faster rate the screen is not at: every mode");
}

// The modes a 3840 x 2160 display lists on a host screen at 60 and at 144 Hz, at 1x, 1.5x and 2x
// (the larger ones above 1x alone), and on which of them the guest may start.
void aLargerSizeStartsOnlyWhereItsTextIsTheHosts()
{
	const RgfxMode plain60[] = {{0, 3840, 2160, 60000}, {0, 3360, 1890, 60000}};
	check(only(plain60, 0x3, 120), "60 Hz at 1x: every mode");
	const RgfxMode dense60[] = {{0, 3840, 2160, 60000}, {0, 3360, 1890, 60000},
	                            {0, 5120, 2880, 60000}};
	check(only(dense60, 0x7, 180), "60 Hz at 1.5x: every mode");
	check(only(dense60, 0x7, 240), "60 Hz at 2x: every mode");
	const RgfxMode plain144[] = {{0, 3840, 2160, 144000}, {0, 3360, 1890, 144000},
	                             {0, 3840, 2160, 60000},  {0, 3360, 1890, 60000}};
	check(only(plain144, 0x1, 120), "144 Hz at 1x: the screen's size");
	const RgfxMode dense144[] = {{0, 3840, 2160, 144000}, {0, 3360, 1890, 144000},
	                             {0, 3840, 2160, 60000},  {0, 3360, 1890, 60000},
	                             {0, 5120, 2880, 144000}, {0, 5120, 2880, 60000}};
	check(only(dense144, 0x11, 180), "144 Hz at 1.5x: 5120 x 2880, the host's points, too");
	check(only(dense144, 0x1, 240), "144 Hz at 2x: the screen's size, the host's points");
	check(only(dense144, 0x1, 210), "144 Hz at 1.75x: 5120 x 2880 is not the host's");
	// At 1.75x and at 1.25x the device lists the size of the host's points besides. Below 1.5x it
	// takes more than 1.78 times the screen's pixels, and is no start.
	const RgfxMode by175[] = {{0, 3840, 2160, 144000}, {0, 5120, 2880, 144000},
	                          {0, 4384, 2466, 144000}};
	check(only(by175, 0x5, 210), "144 Hz at 1.75x: 4384 x 2466, the host's points, too");
	const RgfxMode by125[] = {{0, 3840, 2160, 144000}, {0, 5120, 2880, 144000},
	                          {0, 6144, 3456, 144000}};
	check(only(by125, 0x1, 150), "144 Hz at 1.25x: the screen's size, not 6144 x 3456");
}

// A mode or depth the framebuffer does not hold is answered as Apple's paravirtual framebuffer
// answers it: kIOReturnUnsupportedMode for the pixel information, kIOReturnError elsewhere.
void anUnknownModeIsAnsweredAsApplesFramebufferDoes()
{
	check(rgfxNoSuchModeStatus(RgfxModeCall::PixelInformation) == 0xe00002e6u,
	      "the pixel information of no mode: kIOReturnUnsupportedMode");
	check(rgfxNoSuchModeStatus(RgfxModeCall::ModeInformation) == 0xe00002bcu,
	      "the mode information of no mode: kIOReturnError");
	check(rgfxNoSuchModeStatus(RgfxModeCall::TimingInformation) == 0xe00002bcu,
	      "the timing information of no mode: kIOReturnError");
	check(rgfxNoSuchModeStatus(RgfxModeCall::SetMode) == 0xe00002bcu,
	      "setting no mode: kIOReturnError");
	check(rgfxNoSuchModeStatus(RgfxModeCall::SetStartupMode) == 0xe00002bcu,
	      "setting no startup mode: kIOReturnError");
	Modes m = started(kWindow);
	RgfxMode none;
	check(!m.modeFor(0, &none), "mode 0, which WindowServer asks about, is none of ours");
}
} // namespace

int main()
{
	aChangeBeforeTheConnectInterruptIsRegistered();
	aChangeBetweenTheCurrentModeAndTheList();
	aChangeAfterTheStartupModeIsSet();
	idsStayWithTheirModes();
	hiDpiModesHalveExactly();
	aModeTheDeviceNoLongerShowsIsNeverShown();
	aLargeFastDisplayStartsAtItsScreensRateAndSize();
	aLargerSizeStartsOnlyWhereItsTextIsTheHosts();
	anUnknownModeIsAnsweredAsApplesFramebufferDoes();
	std::printf("display_modes_test: OK (%d checks)\n", checks);
	return 0;
}
