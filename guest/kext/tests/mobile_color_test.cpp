// The native test of RgfxMobileColor.hpp: the DISPLAY_COLOR matrix rows the arm64 display posts for
// the colour matrix WindowServer sets with a swap (ReimsGraphicsMobile.cpp's
// swap_set_color_matrix), against the same conversion done in floating point here: each word
// converted to a double, times 2^-32, rounded to a float. Also the override's source: it converts
// the matrix, posts it as the matrix stage, and answers the post's result, or 0 on a host that
// shows no matrix (rgfxColorMatrixAnswer). And the colour filter scale the display
// takes (set_parameter): 1.0 alone, answered 0, the rest the class's.
#include "RgfxMobileColor.hpp"
#include "check.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

namespace {

// The conversion in floating point: to a double, times 2^-32, to a float.
uint32_t floatBits(int64_t word)
{
	const float f = static_cast<float>(static_cast<double>(word) * 0x1p-32);
	uint32_t bits = 0;
	std::memcpy(&bits, &f, sizeof(bits));
	return bits;
}

// A float's word as kern_SwapSetColorMatrix makes it: times 2^32, rounded toward zero.
int64_t wordOf(float f)
{
	return static_cast<int64_t>(static_cast<double>(f) * 0x1p32);
}

uint32_t bitsOf(float f)
{
	uint32_t bits = 0;
	std::memcpy(&bits, &f, sizeof(bits));
	return bits;
}

// Each word converts as floating point converts it: edges, the boundaries where a double
// and then a float round (ties among them), and a pseudo-random spread over every magnitude.
void conversion()
{
	const int64_t edges[] = {
	    0, 1, -1, 2, 3, 0x7fffffff, int64_t(1) << 32, -(int64_t(1) << 32), (int64_t(1) << 32) + 1,
	    INT64_MAX, INT64_MIN, INT64_MIN + 1, INT64_MAX - 1, int64_t(1) << 62, -(int64_t(1) << 62),
	};
	for (int64_t w : edges)
		check(rgfxFixed32ToFloatBits(w) == floatBits(w),
		      "an edge word converts as two roundings do", "edge");
	// Around each power of two, for the first rounding (past 53 bits) and the second (past 24):
	// halfway points and one either side, which a single rounding gets otherwise than two.
	for (int p = 1; p < 63; p++) {
		const int64_t base = int64_t(1) << p;
		for (int drop : {p - 53, p - 24, p - 25, p - 54}) {
			if (drop < 1)
				continue;
			const int64_t half = int64_t(1) << (drop - 1);
			for (int64_t k = 0; k < 6; k++) {
				const int64_t mid = base + (k << drop) + half;
				for (int64_t d = -2; d <= 2; d++) {
					for (int64_t w : {mid + d, -(mid + d)})
						check(rgfxFixed32ToFloatBits(w) == floatBits(w),
						      "a word near a boundary converts as two roundings do", "tie");
				}
			}
		}
	}
	uint64_t x = 0x9e3779b97f4a7c15ull;
	for (int i = 0; i < 2000000; i++) {
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		const int64_t w = static_cast<int64_t>(x) >> (x % 63);
		check(rgfxFixed32ToFloatBits(w) == floatBits(w), "a word converts as two roundings do",
		      "spread");
	}
}

// NULL is the identity; a matrix gives its nine words' rows with a fourth 0, reading neither
// field_00 nor field_60.
void rows()
{
	RgfxColorEntry r[kRgfxMobileMatrixRows];
	rgfxMobileColorMatrix(nullptr, r);
	const uint32_t one = bitsOf(1.0f);
	for (uint32_t i = 0; i < kRgfxMobileMatrixRows; i++) {
		const uint32_t row[4] = {r[i].x, r[i].y, r[i].z, r[i].w};
		for (uint32_t j = 0; j < 4; j++)
			check(row[j] == (i == j ? one : 0), "NULL is the identity", "identity");
	}

	// A grey matrix, as WindowServer's words of floats carry it: each row the same weights.
	const float grey[3] = {0.2126f, 0.7152f, 0.0722f};
	int64_t words[kRgfxMobileMatrixWords];
	for (uint32_t k = 0; k < kRgfxMobileMatrixWords; k++)
		words[k] = int64_t(0x5a5a5a5a5a5a5a5a) - k; // field_00 and field_60: not read
	for (uint32_t i = 0; i < 3; i++)
		for (uint32_t j = 0; j < 3; j++)
			words[kRgfxMobileMatrixFirstWord + 3 * i + j] = wordOf(grey[j]);
	rgfxMobileColorMatrix(words, r);
	for (uint32_t i = 0; i < kRgfxMobileMatrixRows; i++) {
		const uint32_t row[4] = {r[i].x, r[i].y, r[i].z, r[i].w};
		for (uint32_t j = 0; j < 3; j++)
			check(row[j] == floatBits(wordOf(grey[j])), "row i is the matrix's row i", "grey");
		check(row[3] == 0, "the fourth entry is 0", "grey");
	}

	// Rows and columns apart: entry (i, j) is word 3 + 3i + j.
	for (uint32_t i = 0; i < 3; i++)
		for (uint32_t j = 0; j < 3; j++)
			words[kRgfxMobileMatrixFirstWord + 3 * i + j] =
			    wordOf(static_cast<float>(10 * i + j) - 4.5f);
	rgfxMobileColorMatrix(words, r);
	for (uint32_t i = 0; i < kRgfxMobileMatrixRows; i++) {
		const uint32_t row[3] = {r[i].x, r[i].y, r[i].z};
		for (uint32_t j = 0; j < 3; j++)
			check(row[j] == bitsOf(static_cast<float>(10 * i + j) - 4.5f),
			      "entry (i, j) is word 3 + 3i + j", "order");
	}
	// An identity matrix's words give the identity's rows, which the host stages off.
	for (uint32_t i = 0; i < 3; i++)
		for (uint32_t j = 0; j < 3; j++)
			words[kRgfxMobileMatrixFirstWord + 3 * i + j] = i == j ? int64_t(1) << 32 : 0;
	rgfxMobileColorMatrix(words, r);
	for (uint32_t i = 0; i < kRgfxMobileMatrixRows; i++) {
		const uint32_t row[4] = {r[i].x, r[i].y, r[i].z, r[i].w};
		for (uint32_t j = 0; j < 4; j++)
			check(row[j] == (i == j ? one : 0), "the identity's words are the identity", "ones");
	}
}

std::string readFile(const char *path)
{
	std::ifstream in(path);
	check(in.good(), "the file can be read", path);
	return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// The override converts the matrix, posts it as the matrix stage where the host took the colour,
// and answers 0 whatever the post did.
void source()
{
	const std::string src = readFile("src/ReimsGraphicsMobile.cpp");
	const size_t at = src.find("RgfxIOMFBWord ReimsGraphics::swap_set_color_matrix(");
	check(at != std::string::npos, "the override is defined", "source");
	const size_t end = src.find("\n}\n", at);
	check(end != std::string::npos, "the override ends", "source");
	const std::string body = src.substr(at, end - at);
	check(body.find("rgfxMobileColorMatrix(reinterpret_cast<const int64_t *>(matrix), rows);") !=
	          std::string::npos,
	      "it converts the matrix", "source");
	const char *post =
	    "shows ? postDisplayColor(0, RGFX_COLOR_MATRIX, kRgfxMobileMatrixRows,";
	check(body.find("const bool shows = displayColor();") != std::string::npos &&
	          body.find(post) != std::string::npos,
	      "it posts the matrix stage where the host took the colour", "source");
	check(body.find("return word(rgfxColorMatrixAnswer(shows, posted));") != std::string::npos,
	      "it answers by the post's result", "source");
}

// The answer: the post's own where the display shows a matrix, so a matrix that never went is set
// again; 0 where it shows none.
void answer()
{
	const int32_t noMemory = static_cast<int32_t>(0xe00002bd);
	const int32_t timedOut = static_cast<int32_t>(0xe00002d6);
	check(rgfxColorMatrixAnswer(true, 0) == 0, "a matrix posted is set", "answer");
	for (int32_t failed : {noMemory, timedOut})
		check(rgfxColorMatrixAnswer(true, failed) == failed, "one not posted is set again",
		      "answer");
	for (int32_t posted : {0, noMemory, timedOut})
		check(rgfxColorMatrixAnswer(false, posted) == 0, "no matrix shown: set, once", "answer");
}

// The colour filter scale: parameter 3 with the one value 1.0 in 16.16 is the display's, anything
// else is not.
void filterScale()
{
	const uint64_t one = 0x10000, two[2] = {0x10000, 0x10000};
	check(rgfxColorFilterScaleIsOne(3, &one, 1), "a scale of 1.0 is the display's", "scale");
	for (uint64_t v : {uint64_t(0), uint64_t(0x8000), uint64_t(0xffff), uint64_t(0x10001),
	                   uint64_t(0x20000), ~uint64_t(0)})
		check(!rgfxColorFilterScaleIsOne(3, &v, 1), "another scale goes to the class", "scale");
	check(!rgfxColorFilterScaleIsOne(3, two, 2), "two values go to the class", "scale");
	check(!rgfxColorFilterScaleIsOne(3, &one, 0), "no value goes to the class", "scale");
	check(!rgfxColorFilterScaleIsOne(3, nullptr, 1), "no values go to the class", "scale");
	for (uint32_t name : {0u, 1u, 2u, 4u, 0x11u, 0xffffffffu})
		check(!rgfxColorFilterScaleIsOne(name, &one, 1), "another parameter goes to the class",
		      "scale");
}

// The override answers 0 for the scale of 1.0 and the class's answer for the rest, posting
// nothing.
void filterScaleSource()
{
	const std::string src = readFile("src/ReimsGraphicsMobile.cpp");
	const size_t at = src.find("RgfxIOMFBWord ReimsGraphics::set_parameter(");
	check(at != std::string::npos, "the override is defined", "scale source");
	const size_t end = src.find("\n}\n", at);
	check(end != std::string::npos, "the override ends", "scale source");
	const std::string body = src.substr(at, end - at);
	check(body.find("rgfxColorFilterScaleIsOne(parameter, values, count)") != std::string::npos,
	      "it decides by the scale", "scale source");
	check(body.find("one ? word(kIOReturnSuccess)") != std::string::npos, "1.0 is answered 0",
	      "scale source");
	check(body.find(": rgfxLegacySetParameter(this, name, values, count)") != std::string::npos,
	      "the rest is the class's", "scale source");
	check(body.find("postDisplayColor") == std::string::npos, "it posts nothing", "scale source");
	check(src.find("__asm__(\"__ZN25IOMobileFramebufferLegacy13set_parameterE18IOMFBParameterName"
	               "PKyj\")") != std::string::npos,
	      "the class's is its own set_parameter", "scale source");
}

} // namespace

int main()
{
	static_assert(kRgfxMobileMatrixFirstWord + 3 * kRgfxMobileMatrixRows + 3 ==
	                  kRgfxMobileMatrixWords,
	              "field_00, the matrix and field_60");
	static_assert(kRgfxMobileMatrixRows == 3, "the wire's matrix stage has three entries");
	conversion();
	rows();
	source();
	answer();
	filterScale();
	filterScaleSource();
	std::printf("mobile_color_test: %d checks passed\n", checks);
	return 0;
}
