#pragma once
// int8 KV cache rows: per (position, kv group) 256 int8 values, then 8 half scales (one per 32 dims) = 272 bytes,
// against 512 for f16. 16-byte aligned (272 = 17 · 16), so a 32-dim block is two uint4 loads.
#include <cuda_fp16.h>
#include <cstdint>
static constexpr int KV8_ROW = 272;
// all 32 lanes of a warp, each with one value of the 32-dim block that holds dim
static __device__ __forceinline__ void kv8_put(uint8_t * row, int dim, float x) {
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const __half dh = __float2half(a / 127.0f);
    const float d = __half2float(dh);
    const int q = d > 0.0f ? max(-127, min(127, __float2int_rn(x / d))) : 0;
    row[dim] = (uint8_t) (int8_t) q;
    if ((dim & 31) == 0) ((__half *) (row + 256))[dim >> 5] = dh;
}
static __device__ __forceinline__ float kv8_scale(const uint8_t * row, int blk) {
    return __half2float(((const __half *) (row + 256))[blk]);
}
static __device__ __forceinline__ float i8f(uint32_t w, int e) { return (float) (int8_t) (w >> (8 * e)); }
// 16 int8 (one uint4) times s -> 16 halves (two uint4)
static __device__ __forceinline__ void kv8_cvt16(uint4 src, float s, uint4 & o0, uint4 & o1) {
    const uint32_t w[4] = {src.x, src.y, src.z, src.w};
    uint32_t h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 a = __floats2half2_rn(i8f(w[i], 0) * s, i8f(w[i], 1) * s);
        const __half2 b = __floats2half2_rn(i8f(w[i], 2) * s, i8f(w[i], 3) * s);
        h[2 * i] = *(const uint32_t *) &a;
        h[2 * i + 1] = *(const uint32_t *) &b;
    }
    o0 = make_uint4(h[0], h[1], h[2], h[3]);
    o1 = make_uint4(h[4], h[5], h[6], h[7]);
}
