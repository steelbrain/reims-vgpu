// The native test of RgfxDeviceName.hpp: the `model` bytes the kext states on the PCI device, from
// the host's device name, as each guest's kext takes it (built twice: device_name_test for the
// x86-64 kext, device_name_arm64_test with RGFX_GUEST_ARM64 for the arm64e kext). Both cut the
// host's name at its length, at the field and at a NUL, and end it with a NUL, as an Intel Mac's
// Intel UHD Graphics 630 states its own (measured, macOS 26.7.1). The arm64e kext states the
// host's name whole, and none for no name. The x86-64 kext states the host's name without
// "Intel", "NVIDIA" and "AMD", with no prefix, and "reims-graphics" for no name. The x86-64 build
// also checks the x86-64 name the bundle's Metal device answers (rgfxX86Name), "AMD - " and the
// host's name without "Intel" and "NVIDIA" (no prefix where that begins with the word AMD), and
// "AMD - reims-graphics" for no name.
#include "RgfxDeviceName.hpp"
#include "check.hpp"

#include <cstdio>
#include <cstring>

namespace {
// `model` as the kext reads it: out of a whole device info's bytes, the host's layout, every byte
// of it not the name's set to 0xa5.
size_t fromDeviceInfo(uint32_t nameLen, const void *name, size_t bytes, uint8_t (&out)[kRgfxDeviceModelMax])
{
	static RgfxDeviceInfo info;
	std::memset(&info, 0xa5, sizeof(info));
	info.name_len = nameLen;
	std::memset(info.name, 0, sizeof(info.name));
	std::memcpy(info.name, name, bytes);
	std::memset(out, 0x5a, kRgfxDeviceModelMax);
	return rgfxDeviceModelFrom(reinterpret_cast<const uint8_t *>(&info) + kRgfxDeviceNameFirst, out);
}

// Whether `model`, `n` bytes, is `want` and its NUL.
bool is(const uint8_t *model, size_t n, const char *want)
{
	const size_t len = std::strlen(want);
	return n == len + 1 && !std::memcmp(model, want, len) && model[len] == 0;
}

#if !RGFX_GUEST_ARM64
// Whether `s` holds one of `words` in any ASCII case.
template <size_t Count>
bool holdsWord(const uint8_t *s, size_t n, const char *const (&words)[Count])
{
	for (size_t i = 0; i < n; i++) {
		for (const char *word : words) {
			if (rgfxMatchAnyCase(s + i, n - i, word))
				return true;
		}
	}
	return false;
}

// The x86-64 name of the `length` bytes at `host`, as the bundle makes it.
bool x86NameOfIs(const void *host, size_t length, const char *want)
{
	char name[kRgfxX86NameMax];
	std::memset(name, 0x5a, sizeof(name));
	const size_t n = rgfxX86Name(static_cast<const uint8_t *>(host), length, name);
	return n == std::strlen(want) && !std::memcmp(name, want, n + 1) &&
	       !holdsWord(reinterpret_cast<const uint8_t *>(name), n, kRgfxVendorWords);
}

// The x86-64 name of `host`.
bool x86NameIs(const char *host, const char *want)
{
	return x86NameOfIs(host, std::strlen(host), want);
}

// `model` of `host` through the device info.
bool modelIs(const char *host, const char *want)
{
	uint8_t model[kRgfxDeviceModelMax];
	const size_t n = fromDeviceInfo(static_cast<uint32_t>(std::strlen(host)), host, std::strlen(host), model);
	return is(model, n, want) && !holdsWord(model, n, kRgfxModelVendorWords);
}
#endif
} // namespace

int main()
{
	uint8_t model[kRgfxDeviceModelMax];
	const char intel[] = "Intel UHD Graphics 630";
	const char nvidia[] = "NVIDIA GeForce RTX 5080 Laptop GPU";
	uint8_t full[RGFX_DEVICE_NAME_LEN];
	for (size_t i = 0; i < sizeof(full); i++)
		full[i] = static_cast<uint8_t>('A' + i % 26);
	size_t n = 0;

#if RGFX_GUEST_ARM64
	// A host GPU's name: its bytes and a NUL, as the Intel GPU's 23 bytes of `model`.
	n = fromDeviceInfo(22, intel, 22, model);
	check(n == 23, "a 22-byte name is 23 bytes of model");
	check(!std::memcmp(model, intel, 23), "the name's bytes, then its NUL");
	n = fromDeviceInfo(sizeof(nvidia) - 1, nvidia, sizeof(nvidia) - 1, model);
	check(n == sizeof(nvidia) && !std::memcmp(model, nvidia, sizeof(nvidia)),
	      "the host's GPU name, NUL-ended");

	// No name: name_len 0 states none, whatever the field holds; so does a NUL first.
	check(fromDeviceInfo(0, intel, 22, model) == 0, "name_len 0 is no name");
	check(fromDeviceInfo(0, "", 0, model) == 0, "an empty field is no name");
	check(fromDeviceInfo(5, "\0abcd", 5, model) == 0, "a NUL first is no name");

	// A whole field, 256 bytes and no NUL in it: all of them, then a NUL past the field.
	n = fromDeviceInfo(RGFX_DEVICE_NAME_LEN, full, sizeof(full), model);
	check(n == RGFX_DEVICE_NAME_LEN + 1, "a full field is 256 bytes and a NUL");
	check(!std::memcmp(model, full, sizeof(full)) && model[RGFX_DEVICE_NAME_LEN] == 0,
	      "every byte of a full field, NUL-ended");
	// A length past the field reads the field alone, never the bytes after it (architecture_name).
	n = fromDeviceInfo(UINT32_MAX, full, sizeof(full), model);
	check(n == RGFX_DEVICE_NAME_LEN + 1 && model[RGFX_DEVICE_NAME_LEN] == 0,
	      "a length past the field is cut to it");
	n = fromDeviceInfo(RGFX_DEVICE_NAME_LEN + 1, full, sizeof(full), model);
	check(n == RGFX_DEVICE_NAME_LEN + 1, "257 is cut to the field too");

	// A length short of the name: its first bytes, NUL-ended.
	n = fromDeviceInfo(5, intel, 22, model);
	check(is(model, n, "Intel"), "name_len bounds the name");
	// A NUL inside the length: the name up to it.
	n = fromDeviceInfo(10, "AMD\0Radeon", 10, model);
	check(is(model, n, "AMD"), "a NUL inside the length ends the name");
#else
	// The x86-64 name, the bundle's Metal device's: "AMD - " and the host's name without its vendor
	// words, then a NUL.
	check(x86NameIs(intel, "AMD - UHD Graphics 630"), "Intel's word and its space go");
	check(x86NameIs(nvidia, "AMD - GeForce RTX 5080 Laptop GPU"), "NVIDIA's word and its space go");
	check(x86NameIs("Intel(R) Iris(R) Xe Graphics (RPL-P)", "AMD - Iris(R) Xe Graphics (RPL-P)"),
	      "a mark after the word goes with it; a later one stays");
	check(x86NameIs("Intel(R) UHD Graphics 630 (CFL GT2)", "AMD - UHD Graphics 630 (CFL GT2)"),
	      "the UHD 630 on Linux");
	check(x86NameIs("Intel(R) Arc(tm) A770 Graphics (DG2)", "AMD - Arc(tm) A770 Graphics (DG2)"),
	      "the A770");
	check(x86NameIs("NVIDIA GeForce RTX 3090", "AMD - GeForce RTX 3090"), "the 3090");
	check(x86NameIs("AMD Radeon 780M Graphics (RADV PHOENIX)", "AMD Radeon 780M Graphics (RADV PHOENIX)"),
	      "a name that begins with the word AMD whole, with no prefix");
	check(x86NameIs("amd(R) X", "amd(R) X"), "the word AMD in any case, before a byte no letter or digit");
	check(x86NameIs("NVIDIA AMD X", "AMD X"), "the word AMD first once the vendor words go");
	check(x86NameIs("Radeon (AMD) Graphics", "AMD - Radeon (AMD) Graphics"), "AMD later: the prefix");
	check(x86NameIs("AMDGPU X", "AMD - AMDGPU X"), "AMD beginning a longer word: the prefix");
	check(x86NameIs("intel(tm) nViDiA\xc2\xae X\xe2\x84\xa2", "AMD - X\xe2\x84\xa2"),
	      "any case and either UTF-8 mark; a mark after no word stays");
	check(x86NameIs("InNVIDIAtel(R) X", "AMD - X"), "a word that taking one out leaves goes too");
	check(x86NameIs("Mesa Intel", "AMD - Mesa "), "a word at the end; the space before it stays");

	// No name, or nothing left: "reims-graphics" after the prefix; a NUL first is no name.
	check(x86NameIs("", "AMD - reims-graphics"), "no name is AMD - reims-graphics");
	check(x86NameOfIs("\0abcd", 5, "AMD - reims-graphics"), "a NUL first is no name");
	check(x86NameIs("NVIDIA", "AMD - reims-graphics"), "a name of a vendor word alone leaves none");
	check(x86NameIs("Intel(R) ", "AMD - reims-graphics"), "a word, its mark and its space leave none");

	// A whole field, 256 bytes and no NUL in it: the prefix, all of them, then a NUL; a length past
	// the field reads the field alone, never the bytes after it.
	{
		char name[kRgfxX86NameMax];
		check(rgfxX86Name(full, sizeof(full), name) == kRgfxX86NameMax - 1 &&
		          !std::memcmp(name, "AMD - ", 6) && !std::memcmp(name + 6, full, sizeof(full)) &&
		          name[kRgfxX86NameMax - 1] == 0,
		      "every byte of a full field after the prefix, NUL-ended");
		check(rgfxX86Name(full, SIZE_MAX, name) == kRgfxX86NameMax - 1, "a length past the field is cut to it");
	}

	// A length short of the name: its first bytes; a NUL inside the length ends it.
	check(x86NameOfIs(nvidia, 11, "AMD - GeFo"), "the length bounds the name before its words go");
	check(x86NameOfIs("AMD\0Radeon", 10, "AMD"), "a NUL inside the length ends the name: AMD alone, with no prefix");

	// `model`: the host's name without "Intel", "NVIDIA" and "AMD", with no prefix, then a NUL.
	check(modelIs(intel, "UHD Graphics 630"), "Intel's word and its space go");
	check(modelIs(nvidia, "GeForce RTX 5080 Laptop GPU"), "NVIDIA's word and its space go");
	check(modelIs("NVIDIA GeForce RTX 4060 Laptop GPU", "GeForce RTX 4060 Laptop GPU"),
	      "the RTX 4060 Laptop GPU on Windows");
	check(modelIs("Intel(R) Iris(R) Xe Graphics (RPL-P)", "Iris(R) Xe Graphics (RPL-P)"),
	      "a mark after the word goes with it; a later one stays");
	check(modelIs("AMD Radeon 780M Graphics (RADV PHOENIX)", "Radeon 780M Graphics (RADV PHOENIX)"),
	      "AMD's word and its space go too");
	check(modelIs("amd(R) X", "X"), "AMD's word in any case, with its mark");
	check(modelIs("llvmpipe (LLVM 15.0.7, 256 bits)", "llvmpipe (LLVM 15.0.7, 256 bits)"),
	      "a name with no vendor word, whole");

	// No name, or nothing left: "reims-graphics"; a NUL first is no name.
	n = fromDeviceInfo(0, intel, 22, model);
	check(is(model, n, "reims-graphics"), "name_len 0 is reims-graphics");
	n = fromDeviceInfo(5, "\0abcd", 5, model);
	check(is(model, n, "reims-graphics"), "a NUL first is no name");
	check(modelIs("NVIDIA", "reims-graphics"), "a name of a vendor word alone leaves none");
	check(modelIs("AMD ", "reims-graphics"), "AMD's word and its space leave none");

	// A whole field, 256 bytes and no NUL in it: all of them, then a NUL.
	n = fromDeviceInfo(RGFX_DEVICE_NAME_LEN, full, sizeof(full), model);
	check(n == kRgfxDeviceModelMax, "a full field is 256 bytes and a NUL");
	check(!std::memcmp(model, full, sizeof(full)) && model[RGFX_DEVICE_NAME_LEN] == 0,
	      "every byte of a full field, NUL-ended");
	// A length past the field reads the field alone, never the bytes after it (architecture_name).
	n = fromDeviceInfo(UINT32_MAX, full, sizeof(full), model);
	check(n == kRgfxDeviceModelMax && model[RGFX_DEVICE_NAME_LEN] == 0, "a length past the field is cut to it");

	// A length short of the name: its first bytes; a NUL inside the length ends it.
	n = fromDeviceInfo(11, nvidia, sizeof(nvidia) - 1, model);
	check(is(model, n, "GeFo"), "name_len bounds the name before its words go");
	n = fromDeviceInfo(10, "AMD\0Radeon", 10, model);
	check(is(model, n, "reims-graphics"), "a NUL inside the length ends the name: AMD alone leaves none");
#endif

	// The span the kext reads holds name_len and the whole field, and lies inside the device info.
	check(kRgfxDeviceNameFirst == offsetof(RgfxDeviceInfo, name_len), "the span starts at name_len");
	check(kRgfxDeviceNameEnd == offsetof(RgfxDeviceInfo, name) + sizeof(RgfxDeviceInfo{}.name),
	      "the span ends at the name field's end");
	check(kRgfxDeviceNameEnd <= sizeof(RgfxDeviceInfo), "the span ends inside the device info");

	std::printf("device_name_test: OK (%d checks, %s kext)\n", checks, RGFX_GUEST_ARM64 ? "arm64e" : "x86-64");
	return 0;
}
