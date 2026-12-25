// Kernels whose calls, each counted as its callee's body, weigh past the stage bound: a create of
// one is held for its compile in the helper, and guesses at the library's others. Two take no
// function constant, one declares one, and one is small. No test runs them.
#include <metal_stdlib>
using namespace metal;

constant float shift [[function_constant(0)]];

// The body of each part, long enough that the small kernel's module is a fraction of the others'.
#define MIXED(x, k)                                                                                \
    x = sin(x) * float(k) + fract(x * 3.5f);                                                       \
    x = max(x * 0.75f, float((k) ^ 5u)) - min(x, 2.5f);                                            \
    x = x / (1.5f + abs(x)) + cos(x * 0.3f);                                                       \
    x = select(x * 1.7f, x - 0.4f, ((k) & 3u) == 1u) + sqrt(abs(x));                               \
    x = clamp(x, -8.0f, 9.0f) * float((k) >> 2u) + floor(x);

template <uint N>
[[gnu::noinline]] float part(float x, uint k) {
    float a = part<N - 1>(x * 1.25f + float(k), k ^ N);
    float b = part<N - 2>(a + float(N), k + 3u * N);
    MIXED(a, k)
    return a - b * float(k & 7u);
}

template <>
[[gnu::noinline]] float part<1>(float x, uint k) {
    MIXED(x, k)
    return x;
}

template <>
[[gnu::noinline]] float part<0>(float x, uint k) {
    MIXED(x, k + 9u)
    return sqrt(abs(x) + float(k)) - 0.5f;
}

kernel void heavy_first(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = part<14>(float(i), i);
}

kernel void heavy_second(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = part<14>(float(i) + 2.0f, i * 5u);
}

kernel void heavy_shifted(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = part<14>(float(i) + shift, i);
}

kernel void light(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = float(i);
}
