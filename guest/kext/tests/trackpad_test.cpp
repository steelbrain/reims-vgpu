// The native test of RgfxTrackpad.hpp: what macOS's trackpad driver is told as it starts (each
// feature report it asks for, whose length it asks first, and the word that the fingers may come),
// the fingers a TOUCHES holds, and the reports that put them on the trackpad, move and lift them.
#include "RgfxTrackpad.hpp"
#include "check.hpp"

#include <cstring>
#include <vector>

namespace {
// A finger as a report tells of it.
struct Told {
	int32_t x, y;
	uint32_t state, number;
	bool pressed;
};

int32_t place(uint32_t bits)
{
	return static_cast<int32_t>(bits << 19) >> 19;
}

std::vector<Told> told(const RgfxTrackpadReport &report)
{
	std::vector<Told> all;
	for (size_t at = kRgfxTrackpadHeadBytes; at + kRgfxTrackpadFingerBytes <= report.size;
	     at += kRgfxTrackpadFingerBytes) {
		const uint8_t *f = report.bytes + at;
		const uint32_t where = f[0] | f[1] << 8 | f[2] << 16 | static_cast<uint32_t>(f[3]) << 24;
		all.push_back({place(where & 0x1fff), place(where >> 13 & 0x1fff), where >> 29,
		               static_cast<uint32_t>(f[8] & 0xf), f[7] != 0});
	}
	check(report.size == kRgfxTrackpadHeadBytes + kRgfxTrackpadFingerBytes * all.size(),
	      "a report is its head and its fingers");
	check(report.bytes[0] == 2 && !report.bytes[1] && !report.bytes[2] && !report.bytes[3],
	      "input report 2, no button and no motion");
	return all;
}

uint32_t time(const RgfxTrackpadReport &report)
{
	return report.bytes[9] >> 3 | report.bytes[10] << 5 | report.bytes[11] << 13;
}

RgfxTouched touched(std::vector<RgfxTouch> fingers, uint32_t timeUs = 0)
{
	RgfxTouched t = {};
	t.timeUs = timeUs;
	t.count = static_cast<uint32_t>(fingers.size());
	for (size_t i = 0; i < fingers.size(); i++)
		t.fingers[i] = fingers[i];
	return t;
}
} // namespace

int main()
{
	// The driver's asks: the device is ready, and each report it wants is as long as it is told.
	{
		RgfxTrackpadFeatures features = {};
		const uint8_t *answer = nullptr;
		check(features.get(0, &answer) == 2 && answer[1] == 1, "the device is ready");
		for (const uint8_t id : {0xd1, 0xd3, 0xd0, 0xa1, 0xd9, 0x7f}) {
			const uint8_t ask[] = {1, id};
			check(!features.set(ask, sizeof(ask)), "an ask is no word of the fingers");
			check(features.get(1, &answer) == 5 && answer[0] == 1 && answer[1] == id,
			      "the length asked for");
			const size_t length = answer[3] | answer[4] << 8;
			const size_t size = features.get(id, &answer);
			check(size == length + 1 && size <= kRgfxTrackpadFeatureMax && answer[0] == id,
			      "a report as long as it was told");
		}
		const uint8_t unknown[] = {1, 0xdb};
		features.set(unknown, sizeof(unknown));
		check(features.get(1, &answer) == 5 && answer[3] == 0, "one it has not is 0 long");
		check(features.get(0xdb, &answer) == 0, "and has no answer");
		const uint8_t on[] = {2, 1}, off[] = {2, 0};
		check(features.set(on, 2) && !features.set(off, 2) && !features.set(on, 1),
		      "the fingers may come once the driver says so");
		// The surface: its size in 1/100 mm, and the places at its edges.
		features.get(0xd9, &answer);
		check((answer[1] | answer[2] << 8) == 2 * RGFX_TOUCH_HALF_WIDTH &&
		          (answer[5] | answer[6] << 8) == 2 * RGFX_TOUCH_HALF_HEIGHT,
		      "the surface's size");
		const auto edge = [&](int at) {
			return static_cast<int16_t>(answer[at] | answer[at + 1] << 8);
		};
		check(edge(9) == -8000 && edge(11) == -700 && edge(13) == 8000 && edge(15) == 10700,
		      "its edges, its middle 50 mm up");
	}
	// The event's layout.
	{
		RgfxTouches event = {};
		event.count = 2;
		event.time_us = 77;
		event.fingers[1] = {9, -300, 200};
		uint8_t bytes[sizeof(event)];
		std::memcpy(bytes, &event, sizeof(event));
		const uint8_t *payload = bytes + sizeof(RgfxMsgHeader);
		const uint32_t size = sizeof(event) - sizeof(RgfxMsgHeader);
		RgfxTouched t = {};
		check(rgfxTouchesRead(payload, size, &t), "a whole TOUCHES reads");
		check(t.count == 2 && t.fingers[1].finger == 9 && t.fingers[1].x == -300 &&
		          t.fingers[1].y == 200 && t.timeUs == 77,
		      "its fields in order");
		check(!rgfxTouchesRead(payload, size - 1, &t), "a short one reads nothing");
		event.count = RGFX_TOUCHES_MAX + 1;
		std::memcpy(bytes, &event, sizeof(event));
		check(!rgfxTouchesRead(payload, size, &t), "nor one of more fingers than it holds");
	}
	RgfxTrackpadReport r;
	constexpr uint32_t kPace = kRgfxTrackpadPaceUs;
	// Two fingers touch, move and lift, the host's words of them as far apart as the reports.
	{
		RgfxTrackpadFingers fingers = {};
		uint64_t now = 1'000'000;
		fingers.take(touched({}, 1));
		check(!fingers.has() && !fingers.next(now, &r), "no finger, no report");
		fingers.take(touched({{70, -1000, 0}, {71, 1000, 500}}, 1000));
		check(fingers.has() && !fingers.in(now) && fingers.next(now, &r), "a touch goes at once");
		check(!fingers.has() && !fingers.next(now + kPace, &r), "once");
		const auto t = told(r);
		check(t.size() == 2 && t[0].state == 3 && t[1].state == 3 && t[0].number != t[1].number,
		      "two fingers begin, each with a number");
		check(t[0].x == -500 && t[0].y == 0 && t[1].x == 500 && t[1].y == 250, "where they are");
		check(r.bytes[7] == 3 && t[0].pressed, "a finger is down");
		const uint32_t first = time(r);
		fingers.take(touched({{71, 1000, 1500}, {70, -1000, 1000}}, 1000 + kPace));
		check(!fingers.next(now + kPace - 1, &r) && fingers.next(now += 8500, &r), "a move");
		const auto m = told(r);
		check(m[0].number == t[0].number && m[0].state == 4 && m[0].y == 500 && m[1].y == 750,
		      "each finger keeps its place in the report, however the host lists them");
		check(time(r) - first == 8, "8.5 ms on is 8 in the report");
		fingers.take(touched({{70, -1000, 1000}, {71, 1000, 1500}}, 1000 + 2 * kPace));
		check(fingers.next(now += 8500, &r) && time(r) - first == 17, "and the halves add up");
		// The lift comes right behind the move: macOS 26 would coast 30 times too fast on it.
		fingers.take(touched({}, 1300 + 2 * kPace));
		check(fingers.in(now + 300) == kPace - 300 && !fingers.next(now + 300, &r) &&
		          fingers.has() && !fingers.next(now + kPace - 1, &r),
		      "a lift waits until a trackpad's next report would come");
		check(fingers.next(now += kPace, &r), "then it goes");
		const auto up = told(r);
		uint32_t last = time(r);
		check(up.size() == 2 && up[0].state == 7 && up[0].y == 500 && !up[0].pressed &&
		          r.bytes[7] == 2 && last > first + 17,
		      "the fingers lift where they were");
		check(fingers.has() && !fingers.next(now + kPace - 1, &r) && fingers.next(now += kPace, &r),
		      "the next report of the lift is as late");
		const auto gone = told(r);
		check(gone.size() == 2 && gone[0].state == 0 && gone[1].state == 0 &&
		          time(r) - last == kPace / 1000,
		      "they are gone, and its time says how late");
		last = time(r);
		check(fingers.next(now += kPace, &r) && told(r).empty() && r.bytes[7] == 2 &&
		          time(r) - last == kPace / 1000,
		      "and none is left");
		fingers.take(touched({}, 77));
		check(!fingers.has(), "once");
	}
	// One of three lifts, and another takes its place in the same event.
	{
		RgfxTrackpadFingers fingers = {};
		uint64_t now = 1'000'000;
		fingers.take(touched({{1, 0, 0}, {2, 100, 0}, {3, 200, 0}}, 1));
		fingers.next(now, &r);
		fingers.take(touched({{1, 0, 0}, {4, 300, 0}, {3, 200, 0}}, 1 + kPace));
		check(fingers.next(now += kPace, &r), "a lift among others");
		const auto both = told(r);
		check(both.size() == 4 && both[0].state == 4 && both[1].state == 7 && both[2].state == 4 &&
		          both[3].state == 3,
		      "one lifts as one touches");
		fingers.take(touched({{1, 0, 500}, {4, 300, 0}, {3, 200, 0}}, 1 + 2 * kPace));
		check(fingers.next(now += kPace, &r), "a move that comes meanwhile goes with the lift");
		const auto after = told(r);
		check(after.size() == 4 && after[1].state == 0 && after[3].state == 4 && after[0].y == 250,
		      "then it is gone");
		check(fingers.next(now += kPace, &r) && told(r).size() == 3 && !fingers.has(),
		      "three are left");
		fingers.take(touched({{1, 0, 0}, {4, 300, 0}, {3, 200, 0}}, 1 + 6 * kPace));
		fingers.lift();
		uint32_t reports = 0;
		while (fingers.next(now += kPace, &r))
			check(told(r).size() == (++reports < 3 ? 3u : 0u) && r.bytes[7] == 2,
			      "all of them lift at once, and nothing that waited is told");
		check(reports == 3, "in three reports");
	}
	// A touch and the move behind it are of one time, as a host's are that stamps in milliseconds, or
	// have none: the touch is told where it was, then the move.
	for (const uint32_t at : {0u, 5000u}) {
		RgfxTrackpadFingers fingers = {};
		uint64_t now = 1'000'000;
		fingers.take(touched({{1, 100, 80}, {2, 500, 80}}, at));
		fingers.take(touched({{1, 100, 220}, {2, 500, 260}}, at));
		check(fingers.next(now, &r), "a touch of the move's time");
		const auto t = told(r);
		check(t.size() == 2 && t[0].state == 3 && t[0].y == 40 && t[1].y == 40, "where it was");
		check(fingers.next(now += 3 * kPace, &r), "the move");
		const auto m = told(r);
		check(m.size() == 2 && m[0].state == 4 && m[0].y == 110 && m[1].y == 130 && !fingers.has(),
		      "where it went");
		// And a lift of the time of the move before it.
		fingers.take(touched({{1, 100, 300}, {2, 500, 300}}, at));
		fingers.take(touched({}, at));
		check(fingers.next(now += kPace, &r) && told(r)[0].state == 7 && told(r)[1].state == 7,
		      "a lift of the move's time");
	}
	// A word that lists one finger twice says as many as the last and lacks one of them: that one stays.
	{
		RgfxTrackpadFingers fingers = {};
		fingers.take(touched({{1, 0, 100}, {2, 500, 100}}, 1));
		fingers.take(touched({{1, 0, 900}, {1, 0, 900}}, 1 + 8 * kPace));
		check(fingers.next(1'000'000, &r) && fingers.next(1'000'000 + kPace, &r), "both are told");
		check(told(r).size() == 2 && told(r)[0].y > 50 && told(r)[1].y == 50, "one moves");
	}
	// Whatever times the words have, the same, none, or one before the last, every report is made, and
	// the fingers all lift in the end.
	{
		RgfxTrackpadFingers fingers = {};
		uint64_t now = 1'000'000;
		uint32_t at = 0xffff0000u, random = 1;
		const auto below = [&](uint32_t n) {
			random = random * 1103515245 + 12345;
			return (random >> 16) % n;
		};
		uint32_t reports = 0;
		for (uint32_t i = 0; i < 200000; i++) {
			const uint32_t step = below(5);
			at += step == 0 ? 0 : step == 1 ? 1000 : step == 2 ? 0u - 3000 : below(20000);
			std::vector<RgfxTouch> on;
			for (uint32_t f = below(4); f; f--)
				on.push_back({f, static_cast<int32_t>(below(16000)) - 8000,
				              static_cast<int32_t>(below(10000)) - 5000});
			fingers.take(touched(on, below(8) ? at : 0));
			for (uint32_t n = below(3); n; n--)
				reports += fingers.next(now += below(2) ? kPace : 3 * kPace, &r);
		}
		check(reports > 50000, "the reports go on");
		fingers.take(touched({}, at));
		for (uint32_t n = 0; n < 200 && fingers.has(); n++)
			fingers.next(now += 3 * kPace, &r);
		check(!fingers.has() && told(r).empty(), "and end");
	}
	// The host's messages come late and all at once, with no time in them: each touch and lift is told.
	{
		RgfxTrackpadFingers fingers = {};
		uint64_t now = 1'000'000;
		for (uint32_t i = 0; i <= 40; i++) {
			const int32_t up = static_cast<int32_t>(i) * 100;
			fingers.take(touched({{1, 0, up}, {2, 500, up}}));
		}
		fingers.take(touched({}));
		check(fingers.next(now, &r) && told(r)[0].state == 3 && told(r)[0].y == 0, "the touch");
		check(fingers.next(now += kPace, &r) && told(r)[0].state == 7, "the lift");
		for (uint32_t i = 0; i < 1000; i++)
			fingers.take(touched({{i + 3, 0, 0}}));
		fingers.take(touched({}));
		uint32_t reports = 0;
		while (fingers.next(now += kPace, &r))
			reports++;
		check(reports < 30 && told(r).empty(), "more than it has room for ends as the host's does");
	}
	// Fingers that stop short of the next report's time are told where they rest, once.
	{
		RgfxTrackpadFingers fingers = {};
		uint64_t now = 1'000'000;
		fingers.take(touched({{1, 0, 0}, {2, 500, 0}}, 1));
		fingers.next(now, &r);
		fingers.take(touched({{1, 0, 100}, {2, 500, 100}}, 1 + kPace / 2));
		check(fingers.in(now) == 3 * kPace && !fingers.next(now + kPace, &r), "more may come");
		check(fingers.next(now + 3 * kPace, &r) && told(r)[0].y == 50 && !fingers.has(), "none did");
	}
	// Fingers of one speed, their places as often as a touchpad tells them, the host's words uneven,
	// several at once after up to `stall`: each report is as far from the last as the fingers went in a
	// pace, and a lift has no other step before it. macOS 26 coasted up to 8 times too far on fingers told
	// as they came.
	for (const uint32_t every : {4'000u, 7'000u, 8'000u, 11'000u, 16'000u})
		for (const uint32_t stall : {0u, 20'000u, 45'000u, 200'000u})
			for (const uint32_t lifts : {100u, 4'000u, 8'000u, 11'000u}) {
				RgfxTrackpadFingers fingers = {};
				// The host's clock wraps on the way.
				const uint32_t host = 0u - 300'001;
				const uint64_t start = 1'000'000;
				const uint32_t words = 480'000 / every;
				uint32_t word = 0, seed = every + stall, moves = 0;
				uint64_t reaches = start, sent = 0, lifted = 0;
				int32_t last = 0, step = 0;
				// What the host says 50 ms and more late is told at once.
				const bool late = stall > kRgfxTrackpadBehindUs;
				for (uint64_t now = start; !lifted && now < start + 5'000'000; now += 100) {
					// 1 mm in 10 ms.
					const auto at = [&](uint32_t n) { return n * every - (n == words ? every - lifts : 0); };
					for (; now >= reaches && word <= words && start + at(word) <= now; word++) {
						const int32_t up = static_cast<int32_t>(at(word) / 100) - 2400;
						fingers.take(word == words ? touched({}, host + at(word))
						                           : touched({{1, 0, up}, {2, 500, -up}}, host + at(word)));
					}
					if (now >= reaches && stall)
						reaches = now + (seed = seed * 1103515245 + 12345) % stall;
					if (!fingers.next(now, &r))
						continue;
					check(!sent || now - sent >= kPace, "never sooner than the pace");
					sent = now;
					const auto t = told(r);
					if (t[0].state == 7) {
						lifted = now;
						break;
					}
					check(t[0].y >= -t[1].y - 1 && t[0].y <= -t[1].y + 1, "both fingers go");
					const int32_t gone = t[0].y - last;
					last = t[0].y;
					// 0.8 mm is 40 of a report's 1/50 mm, and a tenth more as it makes up for being late.
					if (moves++)
						check(late || (gone <= 45 && gone >= 0), "never faster than the fingers were");
					step = gone;
				}
				check(lifted && moves >= 5, "every gesture is told and ends");
				check(stall || lifted <= start + 480'000 + every + 3 * kPace, "and none late in vain");
				check(late || (step >= 38 && step <= 45), "the last way before the lift is a whole one");
			}
	// Every report says when it goes itself, across the wrap of its 21 bits too: with a time of the
	// host's in it instead, macOS 26 still coasted 10 times too fast now and then.
	{
		RgfxTrackpadFingers fingers = {};
		uint64_t now = (uint64_t{1} << 21) * 1000 - 3000;
		fingers.take(touched({{1, 0, 0}, {2, 0, 0}}, 1));
		check(fingers.next(now, &r) && time(r) == (1u << 21) - 3, "just before the wrap");
		fingers.take(touched({{1, 0, 0}, {2, 0, 0}}, 1 + kPace));
		check(fingers.next(now += 14'000, &r) && time(r) == 11, "and past it");
	}
	// Five fingers of another gesture each time, off the trackpad: never more than it has room for,
	// and each on it.
	{
		RgfxTrackpadFingers fingers = {};
		uint64_t now = 1'000'000;
		for (uint32_t i = 0; i < 100; i++) {
			std::vector<RgfxTouch> five;
			for (uint32_t f = 0; f < 5; f++)
				five.push_back({i * 5 + f, INT32_MAX, INT32_MIN});
			fingers.take(touched(five));
			check(fingers.next(now += kPace, &r), "each has its report");
			const auto all = told(r);
			check(all.size() == (i > 1 ? 15u : i ? 10u : 5u), "the last two lift beside it");
			uint32_t begins = 0;
			for (const Told &t : all) {
				begins += t.state == 3;
				check(t.x == 4000 && t.y == -2850, "at its edge");
			}
			check(begins == 5, "all five touch");
		}
	}
	std::printf("trackpad_test: %d checks passed\n", checks);
	return 0;
}
