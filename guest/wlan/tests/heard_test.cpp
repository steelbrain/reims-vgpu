// What a scan heard, as macOS 14 and older are given it (RwlnHeard.hpp).
#include "RwlnHeard.hpp"
#include "check.hpp"

#include <memory>

namespace {

RwlNetwork network(uint32_t number, int16_t signal, uint32_t elements = 0)
{
	RwlNetwork made = {};
	made.bssid[0] = 2;
	memcpy(made.bssid + 2, &number, 4);
	made.signal = signal;
	made.elements_length = elements;
	return made;
}

RwlScan scan(const char *name)
{
	RwlScan made = {};
	made.ssid_length = static_cast<uint32_t>(strlen(name));
	memcpy(made.ssid, name, made.ssid_length);
	return made;
}

const RwlScan kAll = scan("");

uint32_t given(RwlnHeard &heard)
{
	uint32_t n = 0;
	while (heard.next())
		n++;
	return n;
}

void each_is_given_once_and_then_from_the_start(RwlnHeard &heard)
{
	heard.clear();
	check(!heard.next(), "nothing was heard");
	heard.begins(kAll);
	uint8_t elements[RWL_ELEMENTS_MAX];
	for (uint32_t i = 0; i < sizeof(elements); i++)
		elements[i] = static_cast<uint8_t>(i * 7);
	heard.put(network(1, -50, 3), elements);
	heard.put(network(2, -60, RWL_ELEMENTS_MAX), elements);
	heard.ends(true, 1);
	const RwlnHeard::Network *one = heard.next(), *two = heard.next();
	check(one && one->network.bssid[2] == 1 && memcmp(one->elements, elements, 3) == 0, "the first");
	check(two && two->network.bssid[2] == 2 && memcmp(two->elements, elements, sizeof(elements)) == 0,
	      "the second, with the most elements there can be");
	check(!heard.next(), "the end");
	check(given(heard) == 2, "and again from the start");
}

void a_scan_takes_the_place_of_the_last(RwlnHeard &heard)
{
	heard.clear();
	heard.begins(kAll);
	for (uint32_t i = 1; i <= 3; i++)
		heard.put(network(i, -50), nullptr);
	heard.ends(true, 1);
	heard.next();
	heard.begins(kAll);
	heard.put(network(2, -40), nullptr);
	heard.put(network(4, -70), nullptr);
	heard.ends(false, 1);
	check(given(heard) == 4, "a scan that failed leaves what it did not hear");
	heard.begins(kAll);
	heard.put(network(4, -70), nullptr);
	heard.put(network(4, -71), nullptr);
	heard.put(network(2, -41), nullptr);
	heard.ends(true, 1);
	const RwlnHeard::Network *one = heard.next(), *two = heard.next();
	check(one && one->network.signal == -41, "an access point is there once, as last heard");
	check(two && two->network.signal == -71 && !heard.next(), "and what is gone is not");
}

void the_weakest_give_way(RwlnHeard &heard)
{
	heard.clear();
	heard.begins(kAll);
	for (uint32_t i = 0; i < RwlnHeard::kMost; i++)
		heard.put(network(i, i == 5 ? -20 : -30), nullptr);
	heard.ends(true, 1);
	heard.begins(kAll);
	heard.put(network(1000, -90), nullptr);
	check(heard.count == RwlnHeard::kMost, "there is no more room");
	bool there = false;
	for (const RwlnHeard::Network &each : heard.networks)
		there = there || each.network.signal == -90;
	check(there, "one of the last scan's gives way to any new one");
	for (uint32_t i = 0; i < RwlnHeard::kMost; i++)
		heard.put(network(2000 + i, -60), nullptr);
	heard.put(network(5000, -95), nullptr);
	heard.put(network(5001, -10), nullptr);
	heard.ends(true, 1);
	check(given(heard) == RwlnHeard::kMost, "all of them are of this scan");
	int weakest = 0, strongest = -100;
	for (const RwlnHeard::Network &each : heard.networks) {
		weakest = each.network.signal < weakest ? each.network.signal : weakest;
		strongest = each.network.signal > strongest ? each.network.signal : strongest;
	}
	check(weakest == -60 && strongest == -10, "the weakest are left out");
}

void the_parts_of_one_scan_are_answered_from_the_first(RwlnHeard &heard)
{
	// As macOS 12.7.6 asks: a part for each of 39 channels, each once the one before has ended.
	constexpr uint32_t kParts = 39;
	heard.clear();
	uint64_t now = 100000;
	check(!heard.answers(kAll, now), "nothing was heard");
	uint32_t scans = 0;
	for (uint32_t part = 0; part < kParts; part++) {
		if (heard.answers(kAll, now)) {
			heard.again();
			now += RwlnHeard::kPartMs;
		} else {
			heard.begins(kAll);
			check(!heard.answers(kAll, now), "a scan that runs answers for none");
			heard.put(network(1, -50), nullptr);
			heard.put(network(2, -60), nullptr);
			now += 8000; // a host that is connected
			heard.ends(true, now);
			scans++;
		}
		check(given(heard) == 2, "each part finds all that was heard");
		now += 1;
	}
	check(scans == 1, "one scan of the host's radio for all of them");
}

void a_scan_answers_only_for_a_while(RwlnHeard &heard)
{
	heard.clear();
	heard.begins(kAll);
	heard.put(network(1, -50), nullptr);
	heard.ends(true, 1000);
	uint64_t now = 1000;
	while (heard.answers(kAll, now)) {
		heard.again();
		now += RwlnHeard::kPartMs;
	}
	check(now == 1000 + RwlnHeard::kFreshMs && RwlnHeard::kFreshMs <= 5000,
	      "a person who looks sees a network that has just come up, however often macOS asks");
}

void a_scan_answers_for_what_it_covered(RwlnHeard &heard)
{
	// The device's scan names no channels, only a network: it is of every channel, so a part for any
	// of them is covered by it.
	static_assert(sizeof(RwlScan) == sizeof(RwlHeader) + RWL_SSID_MAX + sizeof(uint32_t),
	              "a scan with channels of its own answers for those alone");
	heard.clear();
	heard.begins(scan("one"));
	heard.put(network(1, -50), nullptr);
	heard.ends(true, 1000);
	check(heard.answers(scan("one"), 1001), "the same name");
	check(!heard.answers(scan("two"), 1001) && !heard.answers(scan("on"), 1001) &&
	          !heard.answers(kAll, 1001),
	      "another name, which a hidden network answers to alone, and every network are not");
	heard.begins(kAll);
	heard.ends(true, 1000);
	check(heard.answers(kAll, 1001) && !heard.answers(scan("one"), 1001), "nor a name by a scan without");

	heard.cut();
	check(!heard.answers(kAll, 1001), "a scan that was given up has not heard all");
	heard.begins(kAll);
	heard.ends(false, 1000);
	check(!heard.answers(kAll, 1001), "nor has one that failed");
	heard.begins(kAll);
	heard.ends(true, 1000);
	heard.clear();
	check(!heard.answers(kAll, 1001), "and what macOS had cleared is looked for anew");
}

} // namespace

int main()
{
	const auto heard = std::make_unique<RwlnHeard>();
	each_is_given_once_and_then_from_the_start(*heard);
	a_scan_takes_the_place_of_the_last(*heard);
	the_weakest_give_way(*heard);
	the_parts_of_one_scan_are_answered_from_the_first(*heard);
	a_scan_answers_only_for_a_while(*heard);
	a_scan_answers_for_what_it_covered(*heard);
	std::printf("heard_test: OK (%d checks)\n", checks);
	return 0;
}
