// What a test reads of the kext's sources, for a rule that no native test can run: the kernel's
// classes are not there.

#pragma once

#include "check.hpp"

#include <fstream>
#include <iterator>
#include <string>

inline std::string sourceOf(const char *name)
{
	std::ifstream file(std::string(RWLN_SRC "/") + name);
	check(file.good(), "a source is there to be read");
	return {std::istreambuf_iterator<char>(file), {}};
}

// A function, from its signature to the brace that ends it at the start of a line.
inline std::string functionOf(const std::string &text, const std::string &signature)
{
	const size_t from = text.find(signature);
	check(from != std::string::npos, signature.c_str());
	return text.substr(from, text.find("\n}", from) - from);
}

inline bool has(const std::string &text, const std::string &part)
{
	return text.find(part) != std::string::npos;
}

// Whether both are there, and the first of the one before the first of the other.
inline bool before(const std::string &text, const std::string &one, const std::string &other)
{
	const size_t at = text.find(other);
	return at != std::string::npos && text.find(one) < at;
}
