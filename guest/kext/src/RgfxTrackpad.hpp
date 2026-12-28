// RgfxTrackpad: the guest's own trackpad, on which the host's TOUCHES put the fingers of a gesture
// on the host's touchpad (design.md, "The guest's trackpad"; RgfxTrackpadDevice.hpp publishes it).
// macOS's own trackpad driver, AppleMultitouchTrackpadHIDEventDriver, drives it, so WindowServer and
// the apps read their gestures from the fingers as from any trackpad's: scrolling with its phases and
// its momentum, pinches, rotation, swipes between pages, spaces and Mission Control, each as System
// Settings has it.
//
// This file is what the driver is told and sent: the HID report descriptor, the answers to the
// feature reports it asks a trackpad for as it starts, and the input reports of the fingers.
//
// What the driver takes was found by trying: a device of a descriptor of our own on x86-64 macOS
// 26.7.2, 14.8.9 and 11.7.11, whose log told each report asked for, and what the driver's nub,
// AppleMultitouchDevice, published of bytes that were each different.
//  - The driver takes a mouse of Apple's vendor number, 0x05AC, whose product is a trackpad's
//    (kRgfxTrackpadProduct): its IOKit personality matches the two numbers, which is why the device
//    has them. macOS lists it as what its names say, "Reims vGPU Trackpad" of "Reims vGPU".
//  - It asks for feature report 0, two bytes, whose second must be 1: the device is ready. Then,
//    for each report it wants, it writes the report's number into feature report 1 and reads report 1
//    back, whose fourth and fifth bytes are that report's length, 0 for one the device does not have.
//    At last it writes 1 into feature report 2: the fingers may come, in input report 2.
//  - The reports it reads name the trackpad's family (0xD1), the sensor's rows and columns (0xD3), its
//    regions (0xD0) and their parameters (0xA1), the surface's size and the range of a finger's place
//    on it (0xD9), and faults (0x7F).
//
// The input report is the one the Linux kernel's driver of such a trackpad reads over USB
// (drivers/hid/hid-magicmouse.c names its fields): 12 bytes, then 9 for each finger.
//
// Header-only and free of the kernel's headers, so its native test (tests/trackpad_test.cpp) builds
// it as the kext does.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_TRACKPAD_HPP_
#define RGFX_TRACKPAD_HPP_

#include <stddef.h>
#include <stdint.h>

#include "RgfxDisplayTable.hpp"
#include "RgfxQuotient.hpp"
#include "reims_graphics_wire.h"

// The numbers the driver's personality matches (above).
constexpr uint32_t kRgfxTrackpadVendor = 0x05ac;
constexpr uint32_t kRgfxTrackpadProduct = 0x0265;

// The device's HID report descriptor: a mouse of three buttons in input report 2, of which the driver
// reads the fingers itself, and never the mouse's motion, which the fingers' reports leave 0.
constexpr uint8_t kRgfxTrackpadReportDescriptor[] = {
    0x05, 0x01, // Usage Page (Generic Desktop)
    0x09, 0x02, // Usage (Mouse)
    0xa1, 0x01, // Collection (Application)
    0x09, 0x01, //   Usage (Pointer)
    0xa1, 0x00, //   Collection (Physical)
    0x85, 0x02, //     Report ID (2)
    0x05, 0x09, //     Usage Page (Button)
    0x19, 0x01, //     Usage Minimum (1)
    0x29, 0x03, //     Usage Maximum (3)
    0x15, 0x00, //     Logical Minimum (0)
    0x25, 0x01, //     Logical Maximum (1)
    0x95, 0x03, //     Report Count (3)
    0x75, 0x01, //     Report Size (1)
    0x81, 0x02, //     Input (Data, Variable, Absolute)
    0x95, 0x01, //     Report Count (1)
    0x75, 0x05, //     Report Size (5)
    0x81, 0x01, //     Input (Constant)
    0x05, 0x01, //     Usage Page (Generic Desktop)
    0x09, 0x30, //     Usage (X)
    0x09, 0x31, //     Usage (Y)
    0x15, 0x81, //     Logical Minimum (-127)
    0x25, 0x7f, //     Logical Maximum (127)
    0x75, 0x08, //     Report Size (8)
    0x95, 0x02, //     Report Count (2)
    0x81, 0x06, //     Input (Data, Variable, Relative)
    0x95, 0x04, //     Report Count (4)
    0x81, 0x01, //     Input (Constant)
    0xc0,       //   End Collection
    0xc0,       // End Collection
};

// A finger's place in the reports, right of the middle and away from the person, is in 1/50 mm, 13
// bits each, one of them the sign.
constexpr int32_t kRgfxTrackpadUnit = 2;
static_assert(RGFX_TOUCH_HALF_WIDTH / kRgfxTrackpadUnit < 4096 &&
                  RGFX_TOUCH_HALF_HEIGHT / kRgfxTrackpadUnit < 4096,
              "a finger's place fits its report");
// macOS takes the place, in 1/100 mm, as right of the surface's middle, and as 50 mm more above its
// lower edge's 0 than the report says: the surface's own edges are told on that scale. Told on the
// reports' own scale instead, every finger was at the upper edge on 11.7.11 and 14.8.9, which then
// made no gesture of it but a sideways one (measured there, with macOS's own reading of the
// fingers).
constexpr int32_t kRgfxTrackpadMiddleUp = 5000;

namespace rgfx_trackpad_detail {
constexpr uint8_t low(int32_t v) { return static_cast<uint8_t>(static_cast<uint32_t>(v) & 0xff); }
constexpr uint8_t high(int32_t v)
{
	return static_cast<uint8_t>((static_cast<uint32_t>(v) >> 8) & 0xff);
}

// Feature report 0: the device is ready.
constexpr uint8_t kReady[] = {0x00, 0x01};
// The trackpad's family, one whose gestures macOS takes from an external trackpad.
constexpr uint8_t kFamily[] = {0xd1, 0x81};
// Little-endian, 18 rows, 24 columns, version 1.0. The sensor is none of ours: the rows and columns
// say how fine it would be, and the driver publishes them and does no more.
constexpr uint8_t kSensor[] = {0xd3, 0x01, 18, 24, 0x01, 0x00};
// One region, all rows and all columns.
constexpr uint8_t kRegions[] = {0xd0, 0x01, 0x01, 0x00, 18, 0x01, 0x00, 24, 0x00};
constexpr uint8_t kRegionParameters[] = {0xa1, 0, 0, 0, 0, 0, 0};
// The surface's width and height in 1/100 mm, 32 bits each, then the least and the greatest place on
// it, across and up, 16 bits each.
constexpr uint8_t kSurface[] = {
    0xd9,
    low(2 * RGFX_TOUCH_HALF_WIDTH), high(2 * RGFX_TOUCH_HALF_WIDTH), 0, 0,
    low(2 * RGFX_TOUCH_HALF_HEIGHT), high(2 * RGFX_TOUCH_HALF_HEIGHT), 0, 0,
    low(-RGFX_TOUCH_HALF_WIDTH), high(-RGFX_TOUCH_HALF_WIDTH),
    low(kRgfxTrackpadMiddleUp - RGFX_TOUCH_HALF_HEIGHT),
    high(kRgfxTrackpadMiddleUp - RGFX_TOUCH_HALF_HEIGHT),
    low(RGFX_TOUCH_HALF_WIDTH), high(RGFX_TOUCH_HALF_WIDTH),
    low(kRgfxTrackpadMiddleUp + RGFX_TOUCH_HALF_HEIGHT),
    high(kRgfxTrackpadMiddleUp + RGFX_TOUCH_HALF_HEIGHT),
};
constexpr uint8_t kFaults[] = {0x7f, 0, 0, 0, 0};
} // namespace rgfx_trackpad_detail

// The longest answer to a feature report.
constexpr size_t kRgfxTrackpadFeatureMax = sizeof(rgfx_trackpad_detail::kSurface);

// The feature reports the driver reads and writes (above). All zeroes is one it has asked nothing of.
class RgfxTrackpadFeatures
{
public:
	// The answer to feature report `id`, its number first, at `*answer`: how long it is, 0 for a
	// report the trackpad does not have.
	size_t get(uint8_t id, const uint8_t **answer)
	{
		if (id == kAsk) {
			const uint8_t *asked_ = nullptr;
			const size_t size = of(asked, &asked_);
			length[0] = kAsk;
			length[1] = asked;
			length[2] = 0;
			// The report's bytes after its number.
			length[3] = static_cast<uint8_t>(size ? size - 1 : 0);
			length[4] = 0;
			*answer = length;
			return sizeof(length);
		}
		return of(id, answer);
	}

	// The driver wrote the `size` bytes at `report`, a feature report, its number first: whether the
	// fingers may come from here.
	bool set(const uint8_t *report, size_t size)
	{
		if (size < 2)
			return false;
		if (report[0] == kAsk)
			asked = report[1];
		return report[0] == kFingers && report[1] == 1;
	}

private:
	static constexpr uint8_t kAsk = 0x01, kFingers = 0x02;
	uint8_t asked;
	uint8_t length[5];

	static size_t of(uint8_t id, const uint8_t **answer)
	{
		using namespace rgfx_trackpad_detail;
		const struct {
			const uint8_t *bytes;
			size_t size;
		} all[] = {{kReady, sizeof(kReady)},     {kFamily, sizeof(kFamily)},
		           {kSensor, sizeof(kSensor)},   {kRegions, sizeof(kRegions)},
		           {kSurface, sizeof(kSurface)}, {kRegionParameters, sizeof(kRegionParameters)},
		           {kFaults, sizeof(kFaults)}};
		for (const auto &one : all)
			if (one.bytes[0] == id) {
				*answer = one.bytes;
				return one.size;
			}
		return 0;
	}
};

// The fingers a TOUCHES says are on the trackpad (RgfxTouches past its header).
struct RgfxTouched {
	uint32_t count;
	// When they were there, in microseconds of the host's, wrapping; 0 where nothing says.
	uint32_t timeUs;
	RgfxTouch fingers[RGFX_TOUCHES_MAX];
};

// The fingers of a TOUCHES whose payload (past its header) is `size` bytes at `payload`: false where
// it is too short to hold them, or says more than it has room for.
inline bool rgfxTouchesRead(const volatile uint8_t *payload, uint32_t size, RgfxTouched *touched)
{
	if (size < sizeof(RgfxTouches) - sizeof(RgfxMsgHeader))
		return false;
	touched->count = rgfxPayload32(payload, 0);
	touched->timeUs = rgfxPayload32(payload, 4);
	for (uint32_t i = 0; i < RGFX_TOUCHES_MAX; i++) {
		RgfxTouch &finger = touched->fingers[i];
		finger.finger = rgfxPayload32(payload, 8 + 12 * i);
		finger.x = static_cast<int32_t>(rgfxPayload32(payload, 12 + 12 * i));
		finger.y = static_cast<int32_t>(rgfxPayload32(payload, 16 + 12 * i));
	}
	return touched->count <= RGFX_TOUCHES_MAX;
}

// One input report: its head, and a part for each finger, one that lifts among them.
constexpr size_t kRgfxTrackpadHeadBytes = 12;
constexpr size_t kRgfxTrackpadFingerBytes = 9;
// A finger that lifts keeps its place for the two reports of its lift, beside a new one's.
constexpr size_t kRgfxTrackpadSlots = 3 * RGFX_TOUCHES_MAX;
constexpr size_t kRgfxTrackpadReportMax =
    kRgfxTrackpadHeadBytes + kRgfxTrackpadFingerBytes * kRgfxTrackpadSlots;

struct RgfxTrackpadReport {
	uint8_t bytes[kRgfxTrackpadReportMax];
	size_t size;
};

// The time between two reports, as a trackpad's own have, and the time in a report is the one it goes
// at. macOS 26 takes the speed a scroll coasts at from when the reports come as well as from the time
// in them: on 26.7.2, with a lift's reports right behind the last move's, about every fifth coast went
// 20 to 50 times too fast, and with this pace alone, their times still the host's, a few in a hundred
// went 10 times too fast. With both, 98 of 99 went as they should and one 4 times too fast; with moves
// 4 ms apart, 3 of 21 went too fast (measured).
constexpr uint32_t kRgfxTrackpadPaceUs = 8000;
// The most the reports are behind the host's words of the fingers (RgfxTrackpadFingers), and how much
// of that a report makes up: 1/64, at most a tenth of the way fingers go from one to the next.
constexpr uint32_t kRgfxTrackpadBehindUs = 50000;
constexpr uint32_t kRgfxTrackpadCatchesUp = 64;

// The fingers on the trackpad, and the reports that tell of them. A finger is one place in the
// reports from its touch to its lift, under a number of its own. As it lifts it is told once more
// where it was, as lifting, then gone, and then no more: what a trackpad sends, and what the driver
// ends a gesture on.
//
// The host's words of the fingers come unevenly, several at once after a while with none, and not as
// often as a report goes. Told as they came on a busy Windows host, ten swipes of one speed coasted 1.3
// to 8 times too far, and told as far apart in time as they were, up to 7 times: macOS takes the way of
// the last report before a lift for the speed (measured, 26.7.2). So the reports go through the time in
// the words (RgfxTouched::timeUs) in steps of the pace, each with every finger where it was then,
// between two words' places. Where no word tells of that time yet, a report waits for it, and the ones
// after it are as far behind from there, which they make up little by little.
//
// All zeroes is a trackpad with no finger on it.
class RgfxTrackpadFingers
{
public:
	// `touched` are the fingers on the trackpad from here. The reports of it come from next.
	void take(const RgfxTouched &touched)
	{
		const RgfxTouched &last = waiting ? words[waiting - 1].touched : passed;
		if (!touched.count && !last.count)
			return;
		const uint32_t since = touched.timeUs - lastTimeUs;
		if (!last.count)
			// A gesture's beginning, whose time is after nothing.
			newestUs += kRgfxTrackpadPaceUs;
		else if (touched.timeUs && lastTimeUs && since < 1u << 31)
			newestUs += since;
		lastTimeUs = touched.timeUs;
		if (waiting == kWords)
			makeRoom();
		words[waiting].touched = touched;
		words[waiting++].atUs = newestUs;
	}

	// Every finger lifts, and none that waits is told.
	void lift()
	{
		RgfxTouched none = {};
		waiting = 0;
		newestUs = toldUs;
		take(none);
	}

	// Whether a report waits for its time.
	bool has() const { return waiting || lifts(); }

	// How long after `nowUs`, of any clock that is past the pace, the next report may go. Where the
	// words do not reach as far as it tells, that is when the fingers are taken to rest there.
	uint32_t in(uint64_t nowUs) const
	{
		const bool reaches = lifts() || (waiting && (newestUs >= toldUs + kRgfxTrackpadPaceUs ||
		                                             !same(words[waiting - 1].touched, passed)));
		const uint64_t at = sentUs + (reaches ? 1 : 3) * kRgfxTrackpadPaceUs;
		return at > nowUs ? static_cast<uint32_t>(at - nowUs) : 0;
	}

	// The report that goes at `nowUs`, written to `*report`: false where none does yet.
	bool next(uint64_t nowUs, RgfxTrackpadReport *report)
	{
		if (!has() || in(nowUs))
			return false;
		sentUs = nowUs;
		for (Slot &slot : slots)
			slot.state = after(slot.state);
		if (waiting)
			step();
		write(report);
		return true;
	}

private:
	// What a slot holds: no finger, as all of them do at first, or one, as its part of a report says.
	enum State : uint8_t { kGone, kStarting, kTouching, kLifting, kLifted };
	// A state's 3 bits in a report, which leaves out a slot of no finger.
	static constexpr uint32_t bits(State state)
	{
		return state == kStarting ? 3 : state == kTouching ? 4 : state == kLifting ? 7 : 0;
	}
	// What a finger is in the report after one that told `state`.
	static constexpr State after(State state)
	{
		return state == kStarting  ? kTouching
		       : state == kLifting ? kLifted
		       : state == kLifted  ? kGone
		                           : state;
	}
	static constexpr bool isOn(State state) { return state == kStarting || state == kTouching; }
	struct Slot {
		uint32_t finger;
		int32_t x, y;
		State state;
	};
	Slot slots[kRgfxTrackpadSlots];
	// The host's words the reports have not come to, the oldest first, each with its time, on a clock
	// that goes on from gesture to gesture.
	struct Word {
		RgfxTouched touched;
		uint64_t atUs;
	};
	static constexpr uint32_t kWords = 16;
	Word words[kWords];
	uint32_t waiting;
	// The last word they came to.
	RgfxTouched passed;
	uint64_t passedUs;
	// The newest word's time on that clock, and on the host's.
	uint64_t newestUs;
	uint32_t lastTimeUs;
	// The time the last report told of on that clock, and when it went, which is the time in it.
	uint64_t toldUs, sentUs;

	// The next report's fingers: where they were a pace after the last one's.
	void step()
	{
		uint64_t to = toldUs + kRgfxTrackpadPaceUs;
		if (to + kRgfxTrackpadBehindUs < newestUs)
			to = newestUs - kRgfxTrackpadBehindUs;
		else if (to < newestUs)
			to += (newestUs - to) / kRgfxTrackpadCatchesUp;
		else
			to = newestUs;
		bool moves = true;
		while (moves && waiting && words[0].atUs <= to) {
			moves = same(words[0].touched, passed);
			pass();
		}
		// The rest of a way that ends in a lift would be a slower step: the lift comes in its place.
		if (moves && waiting && !words[0].touched.count && to > passedUs &&
		    words[0].atUs - passedUs < 2 * kRgfxTrackpadPaceUs) {
			moves = false;
			pass();
		}
		// A touch and a lift have a report of their own.
		if (!moves)
			to = passedUs;
		toldUs = to;
		RgfxTouched now = passed;
		if (waiting && same(words[0].touched, passed))
			for (uint32_t i = 0; i < now.count; i++) {
				RgfxTouch &finger = now.fingers[i];
				const RgfxTouch *next = find(words[0].touched, finger.finger);
				// The next word may list one finger twice, and so lack another of as many.
				if (!next)
					continue;
				finger.x = between(finger.x, next->x, to);
				finger.y = between(finger.y, next->y, to);
			}
		put(now);
	}

	// Where a finger is at `toUs` that goes from `from` at the last word passed to `next` at the next:
	// still at `from` where both are of one time, as a touch and the move behind it are on a host that
	// stamps them alike, or not at all.
	int32_t between(int32_t from, int32_t next, uint64_t toUs) const
	{
		const int64_t way = static_cast<int64_t>(next) - from;
		const int64_t took = static_cast<int64_t>(words[0].atUs - passedUs);
		return static_cast<int32_t>(
		    from + rgfxQuotient(way * static_cast<int64_t>(toUs - passedUs), took));
	}

	// The reports have come to the oldest word that waits.
	void pass()
	{
		passed = words[0].touched;
		passedUs = words[0].atUs;
		drop(0);
	}

	void drop(uint32_t at)
	{
		waiting--;
		for (uint32_t i = at; i < waiting; i++)
			words[i] = words[i + 1];
	}

	// Takes out the oldest word that only moves the fingers, so that a tap and a flick are told whole
	// however late they come, or the newest where each touches or lifts one.
	void makeRoom()
	{
		uint32_t at = 0;
		while (at + 1 < waiting && !same(words[at].touched, at ? words[at - 1].touched : passed))
			at++;
		drop(at);
	}

	bool lifts() const
	{
		for (const Slot &slot : slots)
			if (slot.state == kLifting || slot.state == kLifted)
				return true;
		return false;
	}

	bool has(uint32_t finger) const
	{
		for (const Slot &slot : slots)
			if (slot.finger == finger && isOn(slot.state))
				return true;
		return false;
	}

	static bool same(const RgfxTouched &a, const RgfxTouched &b)
	{
		bool all = a.count == b.count;
		for (uint32_t i = 0; i < a.count; i++)
			all &= find(b, a.fingers[i].finger) != nullptr;
		return all;
	}

	void put(const RgfxTouched &touched)
	{
		for (Slot &slot : slots) {
			if (!isOn(slot.state))
				continue;
			if (const RgfxTouch *now = find(touched, slot.finger))
				place(slot, *now);
			else
				slot.state = kLifting;
		}
		for (uint32_t i = 0; i < touched.count; i++) {
			const RgfxTouch &finger = touched.fingers[i];
			if (has(finger.finger))
				continue;
			for (Slot &slot : slots)
				if (slot.state == kGone) {
					slot.finger = finger.finger;
					slot.state = kStarting;
					place(slot, finger);
					break;
				}
		}
	}

	static const RgfxTouch *find(const RgfxTouched &touched, uint32_t finger)
	{
		for (uint32_t i = 0; i < touched.count; i++)
			if (touched.fingers[i].finger == finger)
				return &touched.fingers[i];
		return nullptr;
	}

	static int32_t within(int32_t v, int32_t most) { return v > most ? most : (v < -most ? -most : v); }

	static void place(Slot &slot, const RgfxTouch &finger)
	{
		slot.x = within(finger.x, RGFX_TOUCH_HALF_WIDTH) / kRgfxTrackpadUnit;
		slot.y = within(finger.y, RGFX_TOUCH_HALF_HEIGHT) / kRgfxTrackpadUnit;
	}

	void write(RgfxTrackpadReport *report) const
	{
		uint8_t *r = report->bytes;
		size_t n = 0;
		bool down = false;
		for (size_t i = 0; i < kRgfxTrackpadSlots; i++) {
			const Slot &slot = slots[i];
			if (slot.state == kGone)
				continue;
			const bool on = isOn(slot.state);
			down |= on;
			uint8_t *f = r + kRgfxTrackpadHeadBytes + kRgfxTrackpadFingerBytes * n++;
			// Its place, 13 bits each; which of a hand's fingers it is, 3; its state, 3.
			const uint32_t where = (static_cast<uint32_t>(slot.x) & 0x1fff) |
			                       (static_cast<uint32_t>(slot.y) & 0x1fff) << 13 |
			                       (2 + static_cast<uint32_t>(i) % 4) << 26 |
			                       bits(slot.state) << 29;
			for (int byte = 0; byte < 4; byte++)
				f[byte] = static_cast<uint8_t>(where >> (8 * byte));
			// A fingertip's length, width, size and pressure, of no press; upright; and its number.
			f[4] = on ? 0x20 : 0;
			f[5] = on ? 0x18 : 0;
			f[6] = on ? 0x28 : 0;
			f[7] = on ? 0x18 : 0;
			f[8] = static_cast<uint8_t>((i + 1) | 4 << 5);
		}
		// The report's number, no button, no motion, whether a finger is down, what the parts after
		// are, and the time, 21 bits.
		const uint32_t milliseconds = static_cast<uint32_t>(sentUs / 1000);
		r[0] = 0x02;
		for (int i = 1; i < 7; i++)
			r[i] = 0;
		r[7] = down ? 3 : 2;
		r[8] = 0x31;
		r[9] = static_cast<uint8_t>((milliseconds << 3) & 0xf8);
		r[10] = static_cast<uint8_t>(milliseconds >> 5);
		r[11] = static_cast<uint8_t>(milliseconds >> 13);
		report->size = kRgfxTrackpadHeadBytes + kRgfxTrackpadFingerBytes * n;
	}
};

#endif // RGFX_TRACKPAD_HPP_
