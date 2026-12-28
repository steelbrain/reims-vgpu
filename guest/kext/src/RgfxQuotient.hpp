// RgfxQuotient: a division whose divisor can be 0, as what comes from the host or lies between two
// events can. On x86-64 the CPU faults on such a division, and in the kernel that is a panic. An arm64
// CPU answers 0, so the guest's tests are built to stop at one.
//
// Header-only and free of the kernel's headers, so the native tests build it as the kext does.
#ifndef RGFX_QUOTIENT_HPP_
#define RGFX_QUOTIENT_HPP_

// `n` / `d`, and 0 where `d` is 0.
template <typename N>
constexpr N rgfxQuotient(N n, N d)
{
	return d ? n / d : 0;
}

#endif // RGFX_QUOTIENT_HPP_
