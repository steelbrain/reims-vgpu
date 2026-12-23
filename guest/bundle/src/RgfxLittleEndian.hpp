// A little-endian number of a .metallib or a module at `p`, whatever its alignment: the bundle's
// architectures' own order.
//
// Our own code.
#pragma once

#include <cstdint>
#include <cstring>

template <typename T> inline T rgfxRead(const uint8_t *p)
{
	T v;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline uint16_t rgfxRead16(const uint8_t *p) { return rgfxRead<uint16_t>(p); }
inline uint32_t rgfxRead32(const uint8_t *p) { return rgfxRead<uint32_t>(p); }
inline uint64_t rgfxRead64(const uint8_t *p) { return rgfxRead<uint64_t>(p); }
