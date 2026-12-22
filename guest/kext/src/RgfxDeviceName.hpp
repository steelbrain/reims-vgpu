// RgfxDeviceName: the GPU name the kext states to the guest, from the host's device name in the
// device info (RgfxDeviceInfo's name_len and name, written at RGFX_DEVICE_INFO_OFFSET when the
// device is made). On an arm64 guest it is the host's name whole. On an x86-64 guest it is the
// host's name without the vendor words "Intel", "NVIDIA" and "AMD" (rgfxDeviceModelX86):
// "GeForce RTX 4060 Laptop GPU". The bundle's Metal device answers the host's name whole as its
// `name` on an arm64 guest, and on an x86-64 guest the x86-64 name (rgfxX86Name): "AMD - " and
// the host's name without "Intel" and "NVIDIA", on every host GPU, with no "AMD - " where that
// name begins with the word AMD itself (rgfxMetalNameOf, guest/bundle/src/RgfxCaps.hpp).
//
// A Mac's GPU states its name as its IOPCIDevice's `model`, an OSData of the name's bytes, which
// System Information shows as the GPU's "Chipset Model"; without one it shows "Graphics" and the
// memory instead. Measured on an Intel Mac under macOS 26.7.1, both GPUs: the Intel UHD Graphics
// 630's `model` is its 22 bytes and a NUL, the AMD Radeon Pro 5300M's its 20 bytes with none,
// and System Information names both. So the kext sets `model` as the Intel's is: the name's
// bytes, then a NUL. The host's name is its first name_len bytes (at most RGFX_DEVICE_NAME_LEN),
// cut at a NUL among them. On an arm64 guest, a host that gave no name (name_len 0, or a NUL
// first) has none stated; on an x86-64 guest it has "reims-graphics".
//
// Why the x86-64 name holds no vendor word: WindowServer's compositor (SkyLight)
// takes a Metal device whose name holds "Intel" for an Intel GPU, and then scales a
// full-screen video's YUV layer through Intel's video pixel processor (AppleGVACore). That
// processor keeps only plugins of Intel's renderer IDs, so with the device's own ID it has none,
// and WindowServer ends on its assert. Measured: a 4K video full screen in QuickTime Player
// killed WindowServer on a 780M host under the name "Intel - AMD Radeon 780M Graphics (RADV
// PHOENIX)" and on an Iris Xe host under "Intel - Intel(R) Iris(R) Xe Graphics (RPL-P)", on
// macOS 26.7.2 and 15.8.2. The compositor's other test, a name holding "NVIDIA", is the other
// vendor word: without either, every host takes the path of an AMD GPU's Mac.
//
// Why an x86-64 guest's `model` is not the x86-64 name: About This Mac shows `model` as the Mac's
// "Graphics", and System Information as the GPU's "Chipset Model", where "AMD - " names a vendor
// that made no part of an NVIDIA or Intel host's GPU. What reads a vendor out of the GPU's name
// reads the Metal device's (the compositor, above; the GL renderer and apps, rgfxMetalNameOf),
// which keeps the x86-64 name. So `model` names the GPU as the host does, with no vendor's word
// in it, AMD's included.
//
// Header-only and free of the kernel's headers, so its native tests (tests/device_name_test.cpp,
// built for the x86-64 kext's rules and, as device_name_arm64_test, the arm64e kext's) build it
// as the kext does, and the bundle builds rgfxX86Name from it.
//
// Our own code; it depends only on the committed wire header.
#ifndef RGFX_DEVICE_NAME_HPP_
#define RGFX_DEVICE_NAME_HPP_

#include "reims_graphics_wire.h"

#include <stddef.h>
#include <stdint.h>

#ifndef RGFX_GUEST_ARM64
#define RGFX_GUEST_ARM64 0
#endif

// The bytes of RgfxDeviceInfo the kext reads for the name: from name_len to the name's end.
static constexpr uint64_t kRgfxDeviceNameFirst = offsetof(RgfxDeviceInfo, name_len);
static constexpr uint64_t kRgfxDeviceNameEnd = offsetof(RgfxDeviceInfo, name) + RGFX_DEVICE_NAME_LEN;

// The x86-64 name's prefix, and the name after it where the host's name leaves none.
static constexpr char kRgfxX86NamePrefix[] = "AMD - ";
static constexpr char kRgfxNoHostName[] = "reims-graphics";
static constexpr size_t kRgfxX86NamePrefixLen = sizeof(kRgfxX86NamePrefix) - 1;

// The most bytes of an x86-64 name: the prefix, a whole name field and a NUL.
static constexpr size_t kRgfxX86NameMax = kRgfxX86NamePrefixLen + RGFX_DEVICE_NAME_LEN + 1;

// The most bytes of `model`, on either guest: a whole name field and a NUL.
static constexpr size_t kRgfxDeviceModelMax = RGFX_DEVICE_NAME_LEN + 1;

// The vendor words the x86-64 name holds none of, and the marks it takes out with one directly
// before them: "(R)" and "(TM)", and the UTF-8 of "®" and "™". In lower case: each matches in
// any ASCII case.
static constexpr const char *kRgfxVendorWords[] = {"intel", "nvidia"};
static constexpr const char *kRgfxVendorMarks[] = {"(r)", "(tm)", "\xc2\xae", "\xe2\x84\xa2"};

// The vendor words an x86-64 guest's `model` holds none of: the x86-64 name's, and AMD's.
static constexpr const char *kRgfxModelVendorWords[] = {"intel", "nvidia", "amd"};

// `c` in ASCII's lower case; every other byte as it is.
inline uint8_t rgfxAsciiLower(uint8_t c)
{
	return c >= 'A' && c <= 'Z' ? static_cast<uint8_t>(c + ('a' - 'A')) : c;
}

// How many of the `n` bytes at `s` `lower` (lower case, NUL-ended) matches in any ASCII case:
// its length, or 0 where it does not match.
inline size_t rgfxMatchAnyCase(const uint8_t *s, size_t n, const char *lower)
{
	size_t i = 0;
	for (; lower[i]; i++) {
		if (i >= n || rgfxAsciiLower(s[i]) != static_cast<uint8_t>(lower[i]))
			return 0;
	}
	return i;
}

// Whether the `n` bytes at `s` begin with the prefix's own word, "AMD", in any ASCII case and as a
// whole word: the name's end or a byte that is no ASCII letter or digit after it ("AMD Radeon",
// "AMD(R) X", "amd"; not "AMDGPU X"). Such a name takes no prefix, so it does not read "AMD - AMD".
inline bool rgfxBeginsWithPrefixWord(const uint8_t *s, size_t n)
{
	const size_t word = rgfxMatchAnyCase(s, n, "amd");
	if (!word)
		return false;
	if (word == n)
		return true;
	const uint8_t c = rgfxAsciiLower(s[word]);
	return !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'));
}

// One pass over the `n` bytes at `s`, in place: each of `words` (lower case) taken out, in any
// ASCII case, with the mark directly after it, if any, and then one space, if one follows. The
// bytes left.
template <size_t Words>
inline size_t rgfxDropWordsOnce(uint8_t *s, size_t n, const char *const (&words)[Words])
{
	size_t out = 0;
	for (size_t i = 0; i < n;) {
		size_t word = 0;
		for (const char *one : words) {
			if ((word = rgfxMatchAnyCase(s + i, n - i, one)))
				break;
		}
		if (!word) {
			s[out++] = s[i++];
			continue;
		}
		i += word;
		for (const char *mark : kRgfxVendorMarks) {
			if (const size_t m = rgfxMatchAnyCase(s + i, n - i, mark)) {
				i += m;
				break;
			}
		}
		if (i < n && s[i] == ' ')
			i++;
	}
	return out;
}

// rgfxDropWordsOnce of the x86-64 name's vendor words (kRgfxVendorWords).
inline size_t rgfxDropVendorWordsOnce(uint8_t *s, size_t n)
{
	return rgfxDropWordsOnce(s, n, kRgfxVendorWords);
}

// The x86-64 name of a host GPU whose name is the `length` bytes at `name`, cut at a NUL among
// them and at RGFX_DEVICE_NAME_LEN, into `out`, NUL-ended: its length, the NUL not counted.
// "AMD - " and the host's name, with every vendor word taken out as rgfxDropVendorWordsOnce
// takes them, pass after pass until none is left (so taking one out never leaves another);
// every other byte of the host's is kept, its spaces too. "AMD - reims-graphics" where the
// host's name leaves nothing. Where what is left begins with the word AMD
// (rgfxBeginsWithPrefixWord), it is the name as it is, with no prefix: "AMD Radeon 780M Graphics
// (RADV PHOENIX)". Nothing else in the name is read: the device's type and vendor decide nothing,
// and a name with AMD later in it ("Radeon (AMD)") takes the prefix.
inline size_t rgfxX86Name(const uint8_t *name, size_t length, char (&out)[kRgfxX86NameMax])
{
	for (size_t i = 0; i < kRgfxX86NamePrefixLen; i++)
		out[i] = kRgfxX86NamePrefix[i];
	uint8_t *host = reinterpret_cast<uint8_t *>(out + kRgfxX86NamePrefixLen);
	size_t n = 0;
	while (n < length && n < RGFX_DEVICE_NAME_LEN && name[n]) {
		host[n] = name[n];
		n++;
	}
	for (size_t before = n + 1; n != before;) {
		before = n;
		n = rgfxDropVendorWordsOnce(host, n);
	}
	if (!n) {
		for (; kRgfxNoHostName[n]; n++)
			host[n] = static_cast<uint8_t>(kRgfxNoHostName[n]);
	}
	host[n] = 0;
	if (rgfxBeginsWithPrefixWord(host, n)) {
		for (size_t i = 0; i <= n; i++)
			out[i] = static_cast<char>(host[i]);
		return n;
	}
	return kRgfxX86NamePrefixLen + n;
}

// `model`'s bytes on an arm64 guest into `out`, from a name_len and the name field's
// RGFX_DEVICE_NAME_LEN bytes: the host's name and a NUL. How many, its NUL counted, or 0 when
// the host gave no name.
inline size_t rgfxDeviceModel(uint32_t nameLen, const uint8_t *name, uint8_t (&out)[kRgfxDeviceModelMax])
{
	const size_t limit = nameLen < RGFX_DEVICE_NAME_LEN ? nameLen : RGFX_DEVICE_NAME_LEN;
	size_t n = 0;
	while (n < limit && name[n]) {
		out[n] = name[n];
		n++;
	}
	if (!n)
		return 0;
	out[n] = 0;
	return n + 1;
}

// `model`'s bytes on an x86-64 guest into `out`, from a name_len and the name field's
// RGFX_DEVICE_NAME_LEN bytes: the host's name, cut as rgfxX86Name cuts it, with every word of
// kRgfxModelVendorWords taken out as rgfxDropWordsOnce takes them, pass after pass, and no
// prefix: "GeForce RTX 4060 Laptop GPU", "Iris(R) Xe Graphics (RPL-P)", "Radeon 780M Graphics
// (RADV PHOENIX)"; "reims-graphics" where that leaves nothing. Then a NUL. How many, its NUL
// counted; never 0.
inline size_t rgfxDeviceModelX86(uint32_t nameLen, const uint8_t *name, uint8_t (&out)[kRgfxDeviceModelMax])
{
	size_t n = 0;
	while (n < nameLen && n < RGFX_DEVICE_NAME_LEN && name[n]) {
		out[n] = name[n];
		n++;
	}
	for (size_t before = n + 1; n != before;) {
		before = n;
		n = rgfxDropWordsOnce(out, n, kRgfxModelVendorWords);
	}
	if (!n) {
		for (; kRgfxNoHostName[n]; n++)
			out[n] = static_cast<uint8_t>(kRgfxNoHostName[n]);
	}
	out[n] = 0;
	return n + 1;
}

// `model`'s bytes out of the device info's bytes from kRgfxDeviceNameFirst to kRgfxDeviceNameEnd,
// as the kext's guest takes them (RGFX_GUEST_ARM64).
inline size_t rgfxDeviceModelFrom(const uint8_t *span, uint8_t (&out)[kRgfxDeviceModelMax])
{
	uint32_t nameLen = 0;
	for (unsigned i = 0; i < sizeof(nameLen); i++)
		nameLen |= static_cast<uint32_t>(span[i]) << (8 * i);
	const uint8_t *name = span + (offsetof(RgfxDeviceInfo, name) - kRgfxDeviceNameFirst);
	return RGFX_GUEST_ARM64 ? rgfxDeviceModel(nameLen, name, out) : rgfxDeviceModelX86(nameLen, name, out);
}

#endif // RGFX_DEVICE_NAME_HPP_
