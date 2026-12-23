// What the native tests share: a check that ends the test with its text where it fails, and the
// count the test reports.

#pragma once

#include <cstdio>
#include <cstdlib>

static int checks;

inline void check(bool ok, const char *what)
{
	checks++;
	if (!ok) {
		std::fprintf(stderr, "FAILED: %s\n", what);
		std::exit(1);
	}
}
