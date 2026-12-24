#include <metal_stdlib>
using namespace metal;
// Kernels of many buffers, each writing the sum of those it reads at the thread's index. A pipeline
// of OpenCL mode binds each buffer 3 past its own index, so `sums_28`'s last is at Metal's last
// index, 30, `sums_29`'s one past it, and `sums_28_of_31` takes three more that it never reads.
kernel void sums_28(device uint *out [[buffer(0)]],
    device const uint *a1 [[buffer(1)]], device const uint *a2 [[buffer(2)]],
    device const uint *a3 [[buffer(3)]], device const uint *a4 [[buffer(4)]],
    device const uint *a5 [[buffer(5)]], device const uint *a6 [[buffer(6)]],
    device const uint *a7 [[buffer(7)]], device const uint *a8 [[buffer(8)]],
    device const uint *a9 [[buffer(9)]], device const uint *a10 [[buffer(10)]],
    device const uint *a11 [[buffer(11)]], device const uint *a12 [[buffer(12)]],
    device const uint *a13 [[buffer(13)]], device const uint *a14 [[buffer(14)]],
    device const uint *a15 [[buffer(15)]], device const uint *a16 [[buffer(16)]],
    device const uint *a17 [[buffer(17)]], device const uint *a18 [[buffer(18)]],
    device const uint *a19 [[buffer(19)]], device const uint *a20 [[buffer(20)]],
    device const uint *a21 [[buffer(21)]], device const uint *a22 [[buffer(22)]],
    device const uint *a23 [[buffer(23)]], device const uint *a24 [[buffer(24)]],
    device const uint *a25 [[buffer(25)]], device const uint *a26 [[buffer(26)]],
    device const uint *a27 [[buffer(27)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i] + a7[i] + a8[i] +
             a9[i] + a10[i] + a11[i] + a12[i] + a13[i] + a14[i] + a15[i] + a16[i] +
             a17[i] + a18[i] + a19[i] + a20[i] + a21[i] + a22[i] + a23[i] + a24[i] +
             a25[i] + a26[i] + a27[i];
}
kernel void sums_29(device uint *out [[buffer(0)]],
    device const uint *a1 [[buffer(1)]], device const uint *a2 [[buffer(2)]],
    device const uint *a3 [[buffer(3)]], device const uint *a4 [[buffer(4)]],
    device const uint *a5 [[buffer(5)]], device const uint *a6 [[buffer(6)]],
    device const uint *a7 [[buffer(7)]], device const uint *a8 [[buffer(8)]],
    device const uint *a9 [[buffer(9)]], device const uint *a10 [[buffer(10)]],
    device const uint *a11 [[buffer(11)]], device const uint *a12 [[buffer(12)]],
    device const uint *a13 [[buffer(13)]], device const uint *a14 [[buffer(14)]],
    device const uint *a15 [[buffer(15)]], device const uint *a16 [[buffer(16)]],
    device const uint *a17 [[buffer(17)]], device const uint *a18 [[buffer(18)]],
    device const uint *a19 [[buffer(19)]], device const uint *a20 [[buffer(20)]],
    device const uint *a21 [[buffer(21)]], device const uint *a22 [[buffer(22)]],
    device const uint *a23 [[buffer(23)]], device const uint *a24 [[buffer(24)]],
    device const uint *a25 [[buffer(25)]], device const uint *a26 [[buffer(26)]],
    device const uint *a27 [[buffer(27)]], device const uint *a28 [[buffer(28)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i] + a7[i] + a8[i] +
             a9[i] + a10[i] + a11[i] + a12[i] + a13[i] + a14[i] + a15[i] + a16[i] +
             a17[i] + a18[i] + a19[i] + a20[i] + a21[i] + a22[i] + a23[i] + a24[i] +
             a25[i] + a26[i] + a27[i] + a28[i];
}
kernel void sums_28_of_31(device uint *out [[buffer(0)]],
    device const uint *a1 [[buffer(1)]], device const uint *a2 [[buffer(2)]],
    device const uint *a3 [[buffer(3)]], device const uint *a4 [[buffer(4)]],
    device const uint *a5 [[buffer(5)]], device const uint *a6 [[buffer(6)]],
    device const uint *a7 [[buffer(7)]], device const uint *a8 [[buffer(8)]],
    device const uint *a9 [[buffer(9)]], device const uint *a10 [[buffer(10)]],
    device const uint *a11 [[buffer(11)]], device const uint *a12 [[buffer(12)]],
    device const uint *a13 [[buffer(13)]], device const uint *a14 [[buffer(14)]],
    device const uint *a15 [[buffer(15)]], device const uint *a16 [[buffer(16)]],
    device const uint *a17 [[buffer(17)]], device const uint *a18 [[buffer(18)]],
    device const uint *a19 [[buffer(19)]], device const uint *a20 [[buffer(20)]],
    device const uint *a21 [[buffer(21)]], device const uint *a22 [[buffer(22)]],
    device const uint *a23 [[buffer(23)]], device const uint *a24 [[buffer(24)]],
    device const uint *a25 [[buffer(25)]], device const uint *a26 [[buffer(26)]],
    device const uint *a27 [[buffer(27)]], device const uint *a28 [[buffer(28)]],
    device const uint *a29 [[buffer(29)]], device const uint *a30 [[buffer(30)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i] + a7[i] + a8[i] +
             a9[i] + a10[i] + a11[i] + a12[i] + a13[i] + a14[i] + a15[i] + a16[i] +
             a17[i] + a18[i] + a19[i] + a20[i] + a21[i] + a22[i] + a23[i] + a24[i] +
             a25[i] + a26[i] + a27[i];
}
