// The check the native tests of the kext and of RgfxGate make, each test a program of its own: the
// first that fails says what it was on stderr, after the test's name, and ends the test with 1.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// How many checks the test made, which its last line says.
inline int checks = 0;

// `about` names the case where a test runs one check over several, a release of macOS say.
inline void check(bool ok, const char *what, const char *about = nullptr)
{
	checks++;
	if (ok)
		return;
	const char *slash = std::strrchr(__BASE_FILE__, '/');
	const char *file = slash != nullptr ? slash + 1 : __BASE_FILE__;
	std::fprintf(stderr, "%.*s: FAILED", static_cast<int>(std::strcspn(file, ".")), file);
	if (about != nullptr)
		std::fprintf(stderr, " (%s)", about);
	std::fprintf(stderr, ": %s\n", what);
	std::exit(1);
}

inline void check(bool ok, const std::string &what)
{
	check(ok, what.c_str());
}
