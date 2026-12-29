/*
 * RgfxTextureWord: the high 32 bits of a texture's gpuResourceID, above the index the host knows
 * the texture by. A shader that reads a texture through an argument buffer has only the ID, and
 * metal2vulkan's take from its high half what the texture's own image does not tell them
 * (its docs/RESOURCE-ID.md):
 *
 * | bits | a texture | a texture buffer of a format with a word layout |
 * |---|---|---|
 * | 0-11 | the border texels: bit 3c + b where channel c reads 1 for border color b | its texels' layout |
 * | 12 | the format has no alpha | the same |
 * | 13 | a two-plane YCbCr surface's codes are full range | 1 |
 * | 14-15 | its matrix: 0 BT.601, 1 BT.709, 2 BT.2020 | 0 |
 * | 16-31 | the MTLPixelFormat | the same |
 *
 * The bundle writes them only where a shader reads something else without them, as Metal's IDs on
 * the AMD 5300M and the Intel 630 are bare indices:
 *
 * - A format whose texels the shader maps itself (kMapped below): an extended-range one, a 4:2:2
 *   pair, a two-plane one, a 10-bit plane. Without the word it reads the image's raw fields.
 * - A texture buffer of a format a device may hold as 32-bit words, or of one without alpha, whose
 *   reads past its end the shader itself answers.
 * - Any other texture, for its border texels alone, where shaders read them: Metal 4.1's
 *   read(sampler, ...), new in macOS 27, which no x86-64 guest runs.
 *
 * Every other texture reads the same with 0, which a test of reims-vgpu-vulkan's checks on the GPU
 * (`the_guest_s_bare_texture_ids_read_as_whole_ones_on_vulkan`). tests/texture_words.hpp holds
 * every format's words, which the bundle's tests hold this to and another test there holds to the
 * runtime's own. Header-only and free of Metal's headers, so the tests build it as the bundle
 * does. Our own code.
 */
#ifndef RGFX_TEXTURE_WORD_HPP_
#define RGFX_TEXTURE_WORD_HPP_

#include <stdint.h>

#include "RgfxManagedLayout.hpp"
#include "reims_graphics_wire.h"

/// In rgfxFormatBorders' answer: a shader maps the texels of a texture of the format itself.
inline constexpr uint32_t kRgfxMappedFormat = 0x8000;

/// Bits 0-12 of the word of a texture of `format` under each channel's own swizzle, with
/// kRgfxMappedFormat; 0 for a format the host makes no texture of. Three bits a channel, red
/// lowest: 4 (1 at the opaque white border alone) for a colour channel the format has, 6 (at opaque
/// black too) for its alpha, 0 for a colour channel it lacks and 7 for an alpha it lacks, where bit
/// 12 is set.
inline uint32_t rgfxFormatBorders(uint32_t format)
{
	enum : uint16_t {
		kAlpha = 0x0800, // A8Unorm: its border's alpha is the color's red
		kR = 0x1e04,
		kRG = 0x1e24,
		kRGB = 0x1f24, // the depth and stencil formats too
		kRGBA = 0x0d24,
		kRotated = 0x09a4, // ARGB8Unorm, held rotated: its border's channels rotate with it
		kMapped = kRgfxMappedFormat,
	};
	static constexpr struct {
		uint16_t first, last, borders;
	} kFormats[] = {
	    {1, 1, kAlpha}, {10, 14, kR}, {20, 20, kR}, {22, 26, kR}, {30, 34, kRG}, {40, 40, kRGB},
	    {41, 44, kRGBA}, {53, 55, kR}, {60, 60, kRG}, {62, 66, kRG}, {70, 74, kRGBA},
	    {80, 81, kRGBA}, {84, 84, kRotated}, {90, 91, kRGBA}, {92, 93, kRGB}, {94, 94, kRGBA},
	    {103, 105, kRG}, {110, 110, kRGBA}, {112, 116, kRGBA}, {123, 125, kRGBA}, {130, 135, kRGBA},
	    {140, 141, kR}, {142, 143, kRG}, {150, 151, kRGB}, {152, 153, kRGBA}, {160, 163, kRGB},
	    {164, 167, kRGBA}, {170, 170, kR}, {172, 172, kR}, {174, 174, kRG}, {176, 176, kRG},
	    {178, 179, kRGBA}, {180, 181, kRGB}, {182, 183, kRGBA}, {185, 200, kRGBA},
	    {203, 218, kRGBA}, {221, 236, kRGBA}, {240, 241, kRGB | kMapped}, {250, 250, kRGB},
	    {252, 253, kRGB}, {255, 255, kRGB}, {260, 262, kRGB}, {300, 304, kRGB}, {313, 315, kRGB},
	    {323, 325, kRGB}, {500, 500, kRGB | kMapped}, {502, 503, kRGB | kMapped},
	    {505, 507, kRGB | kMapped}, {508, 510, kRGB}, {520, 520, kRGB | kMapped},
	    {522, 523, kRGB | kMapped}, {525, 527, kRGB | kMapped}, {528, 530, kRGB},
	    {540, 540, kRGB | kMapped}, {541, 541, kRGB}, {542, 543, kRGB | kMapped}, {544, 545, kRGB},
	    {550, 550, kRGBA | kMapped}, {551, 551, kRGBA},
	    {552, 553, kRGBA | kMapped}, {554, 555, kRGB | kMapped},
	    {576, 576, kR | kMapped}, {577, 577, kR}, {578, 578, kRG | kMapped}, {579, 579, kRG},
	    {586, 586, kRGBA},
	};
	for (const auto &f : kFormats) {
		if (format < f.first)
			return 0;
		if (format <= f.last)
			return f.borders;
	}
	return 0;
}

/// `swizzle` over `under`, both packed as RgfxTextureDescriptor.swizzle is: what a view of swizzle
/// `swizzle` reads of a texture read through `under`. Each channel takes what `under` gives the
/// channel it names, and zero and one stay.
inline uint32_t rgfxSwizzleOver(uint32_t swizzle, uint32_t under)
{
	uint32_t out = 0;
	for (uint32_t at = 0; at < 32; at += 8) {
		const uint32_t source = swizzle >> at & 0xff;
		const bool channel = source >= 2 && source <= 5;
		out |= (channel ? under >> 8 * (source - 2) & 0xff : source) << at;
	}
	return out;
}

/// The word of a texture of `desc` read through `swizzle` (a view's over its texture's), but for
/// what a two-plane format's surface adds (rgfxSurfaceWord). 0 where a shader reads the texture the
/// same without it, `borders` telling whether one may read its border texels, and for a format the
/// host makes no texture of.
inline uint32_t rgfxTextureWord(const RgfxTextureDescriptor &desc, uint32_t swizzle, bool borders)
{
	const uint32_t own = rgfxFormatBorders(desc.pixel_format);
	if (own == 0)
		return 0;
	const uint32_t noAlpha = own & 1 << 12;
	const uint32_t format = desc.pixel_format << 16 | noAlpha;
	if (desc.texture_type == 9 /* MTLTextureTypeTextureBuffer */) {
		// The formats a device may hold as 32-bit words where its own texture buffers lack them,
		// by the code the shaders know each by, from 1.
		static constexpr uint16_t kWordFormats[] = {
		    1,  10, 11, 12, 13, 14, 20, 22, 23, 24, 25, 30, 31,  32,  33,  34,  40,  41,  42,  43,
		    60, 62, 63, 64, 65, 71, 80, 81, 90, 91, 94, 92, 93, 110, 112, 554, 555, 552, 553};
		uint32_t code = 0;
		for (uint32_t i = 0; i < sizeof(kWordFormats) / sizeof(kWordFormats[0]); i++) {
			if (kWordFormats[i] == desc.pixel_format)
				code = i + 1;
		}
		RgfxFormatBlock texel = {};
		if (code == 0 || !rgfxPixelFormatBlock(desc.pixel_format, &texel)) // read through no swizzle
			return borders || noAlpha != 0 ? format | (own & 0xfff) : 0;
		// Bits 0-1 the texels its last word holds past its width, 8-9 the texels a word holds as a
		// power of two, 10 a texel of two words, 11 made both to be read and to be written.
		const uint32_t each = texel.bytes < 4 ? 4 / texel.bytes : 1;
		const uint32_t past = (each - desc.width % each) % each;
		const bool both = desc.usage == 0 || (desc.usage & 3) == 3; // ShaderRead | ShaderWrite
		return format | 1 << 13 | past | code << 2 | (each >> 1) << 8 |
		       static_cast<uint32_t>(texel.bytes == 8) << 10 | static_cast<uint32_t>(both) << 11;
	}
	if (!borders && (own & kRgfxMappedFormat) == 0)
		return 0;
	uint32_t texels = 0;
	for (uint32_t c = 0; c < 4; c++) {
		const uint32_t source = swizzle >> 8 * c & 0xff;
		const uint32_t lane = source == 1                  ? 7
		                      : source >= 2 && source <= 5 ? own >> 3 * (source - 2) & 7
		                                                   : 0;
		texels |= lane << 3 * c;
	}
	return format | texels;
}

/// What the word of a texture in a two-plane YCbCr `format` over the surface of `facts` adds: the
/// range its OSType names and its matrix, as the host converts the texture's texels
/// (`ycbcr_conversion`, crates/reims-vgpu-vulkan/src/rt_platform/buffer.rs). 0 for any other
/// format.
inline uint32_t rgfxSurfaceWord(uint32_t format, const RgfxSurfaceFacts &facts)
{
	uint32_t fullRange = 0; // the OSType of the format's full range
	switch (format) {
	case 500: case 520: case 540: // YCBCR8_420_2P, its _sRGB twin, RGB8_420_2P
		fullRange = '420f';
		break;
	case 503: case 523: case 542: // YCBCR8_444_2P, its _sRGB twin, RGB8_444_2P
		fullRange = '444f';
		break;
	case 505: case 525: case 543: // YCBCR10_420_2P, its _sRGB twin, RGB10_420_2P
		fullRange = 'xf20';
		break;
	case 502: case 522: // YCBCR8_422_2P, its _sRGB twin
		fullRange = '422f';
		break;
	case 506: case 526: // YCBCR10_422_2P, its _sRGB twin
		fullRange = 'xf22';
		break;
	case 507: case 527: // YCBCR10_444_2P, its _sRGB twin
		fullRange = 'xf44';
		break;
	default:
		return 0;
	}
	uint32_t matrix = 0; // BT.601, a surface's of no matrix too
	if (facts.ycbcr_matrix == RGFX_YCBCR_MATRIX_ITU_R_709_2 ||
	    facts.ycbcr_matrix == RGFX_YCBCR_MATRIX_SMPTE_240M_1995)
		matrix = 1;
	else if (facts.ycbcr_matrix == RGFX_YCBCR_MATRIX_ITU_R_2020)
		matrix = 2;
	return static_cast<uint32_t>(facts.surface_pixel_format == fullRange) << 13 | matrix << 14;
}

#endif // RGFX_TEXTURE_WORD_HPP_
