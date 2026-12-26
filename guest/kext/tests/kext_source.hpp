// The kext's sources as a test reads them, for a rule of what the kext calls and in which order that
// no header of its own holds. The sources are at RGFX_KEXT_SRC, which the Makefile gives.
#pragma once

#include "check.hpp"

#include <fstream>
#include <sstream>
#include <string>

#ifndef RGFX_KEXT_SRC
#error "RGFX_KEXT_SRC, the kext's src directory, comes from the Makefile"
#endif

inline std::string source(const char *file)
{
	std::ifstream in(std::string(RGFX_KEXT_SRC) + "/" + file);
	check(in.good(), std::string("read ") + file);
	std::stringstream text;
	text << in.rdbuf();
	return text.str();
}

// The body of the function whose definition starts with `head`, braces balanced; comments and
// string literals are dropped, so a word in either is not taken for a call.
inline std::string body(const std::string &text, const std::string &head)
{
	const size_t at = text.find(head);
	check(at != std::string::npos, head + " is defined");
	size_t open = text.find('{', at);
	check(open != std::string::npos, head + " has a body");
	std::string out;
	int depth = 0;
	for (size_t i = open; i < text.size(); i++) {
		if (text.compare(i, 2, "//") == 0) {
			i = text.find('\n', i);
			if (i == std::string::npos)
				break;
			out += '\n';
			continue;
		}
		if (text.compare(i, 2, "/*") == 0) {
			i = text.find("*/", i + 2) + 1;
			continue;
		}
		if (text[i] == '"') {
			for (i++; i < text.size() && text[i] != '"'; i++)
				if (text[i] == '\\')
					i++;
			out += "\"\"";
			continue;
		}
		out += text[i];
		if (text[i] == '{')
			depth++;
		else if (text[i] == '}' && --depth == 0)
			break;
	}
	return out;
}
