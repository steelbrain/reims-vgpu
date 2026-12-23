// A fragment function that stores 1 into fragment buffer 0 and returns green.
#include <metal_stdlib>
using namespace metal;
fragment float4 mutdec_fwrite(device uint *flag [[buffer(0)]]) {
    flag[0] = 1;
    return float4(0.0, 1.0, 0.0, 1.0);
}
