// What a scan heard, as macOS 14 is given it (RwlnHeard.hpp).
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
	heard.begins();
	uint8_t elements[RWL_ELEMENTS_MAX];
	for (uint32_t i = 0; i < sizeof(elements); i++)
		elements[i] = static_cast<uint8_t>(i * 7);
	heard.put(network(1, -50, 3), elements);
	heard.put(network(2, -60, RWL_ELEMENTS_MAX), elements);
	heard.ends(true);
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
	heard.begins();
	for (uint32_t i = 1; i <= 3; i++)
		heard.put(network(i, -50), nullptr);
	heard.ends(true);
	heard.next();
	heard.begins();
	heard.put(network(2, -40), nullptr);
	heard.put(network(4, -70), nullptr);
	heard.ends(false);
	check(given(heard) == 4, "a scan that failed leaves what it did not hear");
	heard.begins();
	heard.put(network(4, -70), nullptr);
	heard.put(network(4, -71), nullptr);
	heard.put(network(2, -41), nullptr);
	heard.ends(true);
	const RwlnHeard::Network *one = heard.next(), *two = heard.next();
	check(one && one->network.signal == -41, "an access point is there once, as last heard");
	check(two && two->network.signal == -71 && !heard.next(), "and what is gone is not");
}

void the_weakest_give_way(RwlnHeard &heard)
{
	heard.clear();
	heard.begins();
	for (uint32_t i = 0; i < RwlnHeard::kMost; i++)
		heard.put(network(i, i == 5 ? -20 : -30), nullptr);
	heard.ends(true);
	heard.begins();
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
	heard.ends(true);
	check(given(heard) == RwlnHeard::kMost, "all of them are of this scan");
	int weakest = 0, strongest = -100;
	for (const RwlnHeard::Network &each : heard.networks) {
		weakest = each.network.signal < weakest ? each.network.signal : weakest;
		strongest = each.network.signal > strongest ? each.network.signal : strongest;
	}
	check(weakest == -60 && strongest == -10, "the weakest are left out");
}

} // namespace

int main()
{
	const auto heard = std::make_unique<RwlnHeard>();
	each_is_given_once_and_then_from_the_start(*heard);
	a_scan_takes_the_place_of_the_last(*heard);
	the_weakest_give_way(*heard);
	std::printf("heard_test: OK (%d checks)\n", checks);
	return 0;
}
