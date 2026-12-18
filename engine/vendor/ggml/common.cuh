// Minimal stand-in for ggml-cuda/common.cuh: just what vecdotq.cuh needs (CUDA, sm_75+).
// vecdotq.cuh and ggml-common.h are vendored unchanged from ggml (MIT, see LICENSE-ggml-MIT).
#pragma once

#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#define WARP_SIZE 32

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
    return __dp4a(a, b, c);
}

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
    uint32_t bits = x == 0 ? 0x00400000u : (uint32_t) x << 23;
    float r;
    memcpy(&r, &bits, sizeof(float));
    return r;
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F || x == 0xFF) {
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = exp == 0 ? ldexpf((float) man, -9) : ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return raw / 2;
}
