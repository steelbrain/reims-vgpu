// The native test of RgfxContextNumbers.hpp: the contexts' numbers, taken in turn below 2^24 and
// wrapping to 1, each given out again only once both its holds are dropped, skipped while held,
// and none taken where every number is held.
#include "RgfxContextNumbers.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int checks = 0;

void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "context_numbers_test: FAILED: %s\n", what);
		std::exit(1);
	}
}

uint32_t take(RgfxContextNumbers &n, uint32_t limit = kRgfxContextNumberLimit)
{
	uint32_t number = 0;
	check(rgfxContextNumberTake(n, limit, &number), "a number taken");
	check(number != 0 && number < limit, "below the limit, never 0");
	return number;
}

uint32_t heldCount(const RgfxContextNumbers &n)
{
	uint32_t count = 0;
	for (const RgfxContextNumberHeld &h : n.held)
		count += h.number != 0 ? 1 : 0;
	return count;
}
} // namespace

int main()
{
	// The numbers: below 2^24, the top 24 bits of an object id, each a doorbell page's bind.
	check(kRgfxContextNumberLimit == 1u << 24, "below 2^24");
	check(((uint64_t{kRgfxContextNumberLimit - 1} << RGFX_CONTEXT_OBJ_ID_SHIFT) >>
	       RGFX_CONTEXT_OBJ_ID_SHIFT) == kRgfxContextNumberLimit - 1,
	      "the last number's ids fit in 64 bits");
	check(((uint64_t{kRgfxContextNumberLimit - 1} << RGFX_DOORBELL_PAGE_BIND_CONTEXT_SHIFT) >>
	       32) == 0,
	      "the last number fits a doorbell page's bind");

	// In turn from 1.
	{
		RgfxContextNumbers n = kRgfxContextNumbersEmpty;
		for (uint32_t want = 1; want <= 10; want++)
			check(take(n) == want, "in turn from 1");
		check(heldCount(n) == 10, "each held");
	}

	// Near the top: the last numbers below 2^24, then round to 1, skipping those held.
	{
		RgfxContextNumbers n = kRgfxContextNumbersEmpty;
		const uint32_t one = take(n), two = take(n);
		check(one == 1 && two == 2, "1 and 2 held");
		n.next = kRgfxContextNumberLimit - 2;
		check(take(n) == kRgfxContextNumberLimit - 2, "2^24 - 2");
		check(take(n) == kRgfxContextNumberLimit - 1, "2^24 - 1, the last");
		check(take(n) == 3, "round past the last to 1, skipping 1 and 2, held");
		// A number freed is the last one the next opens take: the search goes on past 3.
		rgfxContextNumberDrop(n, 1);
		rgfxContextNumberDrop(n, 1);
		check(!rgfxContextNumberHeld(n, 1), "1 free once both its holds are dropped");
		check(take(n) == 4, "the search goes on past the last taken");
	}

	// A number is reused only once both holds are dropped: the close's answer and the client's
	// free, in either order; while one is left, the search passes it.
	{
		RgfxContextNumbers n = kRgfxContextNumbersEmpty;
		n.next = kRgfxContextNumberLimit - 1;
		const uint32_t last = take(n);
		check(last == kRgfxContextNumberLimit - 1, "the last number");
		rgfxContextNumberDrop(n, last); // its close answered OK
		check(rgfxContextNumberHeld(n, last), "held while its client is not freed");
		n.next = last;
		check(take(n) == 1, "a number with a hold left is skipped: round to 1");
		rgfxContextNumberDrop(n, last); // its client freed
		check(!rgfxContextNumberHeld(n, last), "free once both are dropped");
		n.next = last;
		check(take(n) == last, "then taken again");
		// A drop of a number not held changes nothing.
		rgfxContextNumberDrop(n, 77);
		rgfxContextNumberDrop(n, 0);
		check(heldCount(n) == 2, "a drop of a number not held is ignored");
	}

	// Every number held: an open takes none, and takes one once a number is given back.
	{
		RgfxContextNumbers n = kRgfxContextNumbersEmpty;
		const uint32_t limit = 9;
		for (uint32_t want = 1; want < limit; want++)
			check(take(n, limit) == want, "1 to 8 below a limit of 9");
		uint32_t number = 0;
		const RgfxContextNumbers before = n;
		check(!rgfxContextNumberTake(n, limit, &number), "every number held: none taken");
		check(number == 0 && heldCount(n) == heldCount(before) && n.next == before.next,
		      "and nothing changed");
		rgfxContextNumberDrop(n, 6);
		check(!rgfxContextNumberTake(n, limit, &number), "6 still held by its client");
		rgfxContextNumberDrop(n, 6);
		check(rgfxContextNumberTake(n, limit, &number) && number == 6, "6 taken once free");
		check(!rgfxContextNumberTake(n, limit, &number), "then none again");
	}

	// The table full: kRgfxContextNumbersMax held refuse the next open, below 2^24 too.
	{
		RgfxContextNumbers n = kRgfxContextNumbersEmpty;
		for (uint32_t i = 0; i < kRgfxContextNumbersMax; i++)
			(void)take(n);
		uint32_t number = 0;
		check(!rgfxContextNumberTake(n, kRgfxContextNumberLimit, &number),
		      "kRgfxContextNumbersMax held: none taken");
		rgfxContextNumberDrop(n, 100);
		rgfxContextNumberDrop(n, 100);
		check(rgfxContextNumberTake(n, kRgfxContextNumberLimit, &number) &&
		          number == kRgfxContextNumbersMax + 1,
		      "one freed: the search goes on in turn");
	}

	// A limit past 2^24, or of no number, takes none.
	{
		RgfxContextNumbers n = kRgfxContextNumbersEmpty;
		uint32_t number = 0;
		check(!rgfxContextNumberTake(n, kRgfxContextNumberLimit + 1, &number), "past 2^24");
		check(!rgfxContextNumberTake(n, 1, &number), "no number below 1");
	}

	std::printf("context_numbers_test: OK (%d checks)\n", checks);
	return 0;
}
