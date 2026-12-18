// Chert prompt chunks (P3): int8 tensor-core GEMMs on Turing (mma.m8n8k16) and token-parallel layer kernels.
// The GEMM tile loaders unpack each weight type into int8 + per-16/32 scales with ggml's arithmetic (vecdotq.cuh,
// MIT, vendored); activations are the step's q8_1 blocks. Numerics follow the decode kernels, not bit-exactly.
#include "env.h"
#include "prefill.h"
#include "kv8.cuh"
#include "qsa_sel.cuh"
#include "kvpage.cuh"

#include "../vendor/ggml/vecdotq.cuh"

#include <cfloat>
#include <cstdio>

// ------------------------------------------------------------------ helpers (as in kernels.cu)
static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
static __device__ float block_sum(float v, float * sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float r = l < nw ? sh[l] : 0.0f;
    r = warp_sum(r);
    return r;
}
static __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
static __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
static __device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static __device__ __forceinline__ void warp_q8_1(float v, block_q8_1 * dst) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    dst->qs[threadIdx.x & 31] = q;
    if ((threadIdx.x & 31) == 0) dst->ds = make_half2(__float2half(d), __float2half(sum));
}
// q8s block of 32 lanes: q[lane] and (d, Σv), the arithmetic of warp_q8_1
static __device__ __forceinline__ void warp_q8s(float v, int8_t * q, __half2 * ds) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = amax / 127.0f;
    q[threadIdx.x & 31] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if ((threadIdx.x & 31) == 0) *ds = make_half2(__float2half(d), __float2half(sum));
}
static __device__ __forceinline__ void rope64(float * v, int pos) {
    if (threadIdx.x < 32) {
        const int i = threadIdx.x;
        const float theta_scale = powf(1.0e7f, -2.0f / 64.0f);
        const float theta = (float) pos * powf(theta_scale, (float) i);
        const float c = cosf(theta), s = sinf(theta);
        const float a = v[i], b = v[i + 32];
        v[i] = a * c - b * s;
        v[i + 32] = b * c + a * s;
    }
}
static __device__ __forceinline__ int byte_of(int v, int i) { return (v >> (8 * i)) & 0xFF; }
// int -> float for |i| < 2^22 with one integer and one float add (I2F is quarter rate on Turing)
static __device__ __forceinline__ float i2f(int i) { return __int_as_float(i + 0x4B400000) - 12582912.0f; }

static __device__ __forceinline__ void mma8816(int & c0, int & c1, int a, int b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a), "r"(b));
}

// ------------------------------------------------------------------ weight loaders
// one 32-value sub-block sb of a row: 32 int8 (v), scales of values 0-15 (d0) and 16-31 (d1), min term (m: value =
// d*q - m, K-quants only). rp: the row (split types: half d[blocks] then the blocks without d).
struct WSub {
    int v[8];
    float d0, d1, m;
};
template <int T> struct WL;

static __device__ __forceinline__ void kscale(int j, const uint8_t * s, int & sc, int & m) {
    if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}

template <> struct WL<T_Q4_K> {
    static constexpr bool g16 = false, mn = true;
    static constexpr int gbytes = 0;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void *, WSub & o) {
        const block_q4_K * b = (const block_q4_K *) rp + (sb >> 3);
        const int j = sb & 7, sh = 4 * (j & 1);
        const int4 * q = (const int4 *) (b->qs + 32 * (j >> 1));
        const int4 q0 = q[0], q1 = q[1];
        const int w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = (w[i] >> sh) & 0x0F0F0F0F;
        int sc, m;
        kscale(j, b->scales, sc, m);
        const float2 dm = __half22float2(b->dm);
        o.d0 = o.d1 = dm.x * sc;
        o.m = dm.y * m;
    }
};
template <> struct WL<T_Q5_K> {
    static constexpr bool g16 = false, mn = true;
    static constexpr int gbytes = 0;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void *, WSub & o) {
        const block_q5_K * b = (const block_q5_K *) rp + (sb >> 3);
        const int j = sb & 7, sh = 4 * (j & 1);
        const int4 * q = (const int4 *) (b->qs + 32 * (j >> 1));
        const int4 * h = (const int4 *) b->qh;
        const int4 q0 = q[0], q1 = q[1], h0 = h[0], h1 = h[1];
        const int w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const int hh[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = ((w[i] >> sh) & 0x0F0F0F0F) | (((hh[i] >> j) & 0x01010101) << 4);
        int sc, m;
        kscale(j, b->scales, sc, m);
        const float2 dm = __half22float2(b->dm);
        o.d0 = o.d1 = dm.x * sc;
        o.m = dm.y * m;
    }
};
template <> struct WL<T_Q6_K> {
    static constexpr bool g16 = true, mn = false;
    static constexpr int gbytes = 0;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void *, WSub & o) {
        const block_q6_K * b = (const block_q6_K *) rp + (sb >> 3);
        const int j = sb & 7, n = j >> 2, part = j & 3;
        const int lo = 16 * n + 8 * (part & 1), hi = 8 * n, shl = 4 * (part >> 1), shh = 2 * part;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ql = get_int_b2(b->ql, lo + i), qh = get_int_b2(b->qh, hi + i);
            o.v[i] = __vsubss4(((ql >> shl) & 0x0F0F0F0F) | (((qh >> shh) & 0x03030303) << 4), 0x20202020);
        }
        const float d = __half2float(b->d);
        o.d0 = d * b->scales[8 * n + 2 * part];
        o.d1 = d * b->scales[8 * n + 2 * part + 1];
        o.m = 0.0f;
    }
};
template <> struct WL<T_IQ4_XS> {
    static constexpr bool g16 = false, mn = false;
    static constexpr int gbytes = 0;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void *, WSub & o) {
        const block_iq4_xs * b = (const block_iq4_xs *) rp + (sb >> 3);
        const int ib = sb & 7;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 t = get_int_from_table_16(get_int_b4(b->qs + 16 * ib, k), kvalues_iq4nl);
            o.v[k] = t.x;
            o.v[k + 4] = t.y;
        }
        const int ls = ((b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((b->scales_h >> (2 * ib)) & 3) << 4);
        o.d0 = o.d1 = __half2float(b->d) * (ls - 32);
        o.m = 0.0f;
    }
};
template <> struct WL<T_Q8_0> {
    static constexpr bool g16 = false, mn = false;
    static constexpr int gbytes = 0;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void *, WSub & o) {
        const block_q8_0 * b = (const block_q8_0 *) rp + sb;
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = get_int_b2(b->qs, i);
        o.d0 = o.d1 = __half2float(b->d);
        o.m = 0.0f;
    }
};
template <> struct WL<T_Q8S> {
    static constexpr bool g16 = false, mn = false;
    static constexpr int gbytes = 0;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void *, WSub & o) {
        const int4 * q = (const int4 *) (rp + 2 * (K / 32) + 32 * sb);
        const int4 q0 = q[0], q1 = q[1];
        o.v[0] = q0.x; o.v[1] = q0.y; o.v[2] = q0.z; o.v[3] = q0.w;
        o.v[4] = q1.x; o.v[5] = q1.y; o.v[6] = q1.z; o.v[7] = q1.w;
        o.d0 = o.d1 = __half2float(((const half *) rp)[sb]);
        o.m = 0.0f;
    }
};
template <> struct WL<T_Q8R> {  // rp = int8 row; the scale is read by the kernel (it lives after all rows)
    static constexpr bool g16 = false, mn = false;
    static constexpr int gbytes = 0;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void *, WSub & o) {
        const int4 * q = (const int4 *) (rp + 32 * sb);
        const int4 q0 = q[0], q1 = q[1];
        o.v[0] = q0.x; o.v[1] = q0.y; o.v[2] = q0.z; o.v[3] = q0.w;
        o.v[4] = q1.x; o.v[5] = q1.y; o.v[6] = q1.z; o.v[7] = q1.w;
        o.d0 = o.d1 = 0.0f;
        o.m = 0.0f;
    }
};
template <> struct WL<T_IQ3_S_S> {
    static constexpr bool g16 = false, mn = false;
    static constexpr int gbytes = 2048;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void * grid, WSub & o) {
        const uint32_t * g = (const uint32_t *) grid;
        const int kb = sb >> 3, j = sb & 7;
        const uint8_t * bb = rp + 2 * (K / 256) + kb * 108;
        const int * bi = (const int *) bb;
        const int q0 = bi[2 * j], q1 = bi[2 * j + 1];
        const int qh = bb[64 + j];
        const int signs = bi[18 + j];
        const int sc = (bb[104 + (j >> 1)] >> (4 * (j & 1))) & 0xF;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int b0 = l0 < 4 ? byte_of(q0, l0) : byte_of(q1, l0 - 4);
            const int b1 = l0 < 4 ? byte_of(q0, l0 + 1) : byte_of(q1, l0 - 3);
            const int gx = g[b0 | ((qh << (8 - l0)) & 0x100)];
            const int gy = g[b1 | ((qh << (7 - l0)) & 0x100)];
            const int sp = byte_of(signs, l0 / 2);
            const int s0 = __vcmpne4(((sp & 0x03) << 7) | ((sp & 0x0C) << 21), 0);
            const int s1 = __vcmpne4(((sp & 0x30) << 3) | ((sp & 0xC0) << 17), 0);
            o.v[l0] = __vsub4(gx ^ s0, s0);
            o.v[l0 + 1] = __vsub4(gy ^ s1, s1);
        }
        o.d0 = o.d1 = __half2float(((const half *) rp)[kb]) * (1 + 2 * sc);
        o.m = 0.0f;
    }
};
template <> struct WL<T_IQ3_XXS_S> {
    static constexpr bool g16 = false, mn = false;
    static constexpr int gbytes = 1024;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void * grid, WSub & o) {
        const uint32_t * g = (const uint32_t *) grid;
        const int kb = sb >> 3, j = sb & 7;
        const int * bi = (const int *) (rp + 2 * (K / 256) + kb * 96);
        const int q0 = bi[2 * j], q1 = bi[2 * j + 1];
        const uint32_t aux = (uint32_t) bi[16 + j];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int b0 = l0 < 4 ? byte_of(q0, l0) : byte_of(q1, l0 - 4);
            const int b1 = l0 < 4 ? byte_of(q0, l0 + 1) : byte_of(q1, l0 - 3);
            const int gx = g[b0], gy = g[b1];
            const uint32_t signs = unpack_ksigns(aux >> (7 * l0 / 2));
            const int s0 = __vcmpne4(signs & 0x08040201, 0);
            const int s1 = __vcmpne4(signs & 0x80402010, 0);
            o.v[l0] = __vsub4(gx ^ s0, s0);
            o.v[l0 + 1] = __vsub4(gy ^ s1, s1);
        }
        o.d0 = o.d1 = __half2float(((const half *) rp)[kb]) * (2 * (int) (aux >> 28) + 1) * 0.25f;
        o.m = 0.0f;
    }
};
template <> struct WL<T_IQ2_XXS_S> {
    static constexpr bool g16 = false, mn = false;
    static constexpr int gbytes = 2048;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void * grid, WSub & o) {
        const uint2 * g = (const uint2 *) grid;
        const int kb = sb >> 3, j = sb & 7;
        const int * bi = (const int *) (rp + 2 * (K / 256) + kb * 64);
        const int q2 = bi[2 * j];
        const uint32_t aux = (uint32_t) bi[2 * j + 1];
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 gp = g[byte_of(q2, k0 / 2)];
            const uint32_t signs = unpack_ksigns(aux >> (7 * k0 / 2));
            const int s0 = __vcmpne4(signs & 0x08040201, 0);
            const int s1 = __vcmpne4(signs & 0x80402010, 0);
            o.v[k0] = __vsub4((int) gp.x ^ s0, s0);
            o.v[k0 + 1] = __vsub4((int) gp.y ^ s1, s1);
        }
        o.d0 = o.d1 = __half2float(((const half *) rp)[kb]) * (2 * (int) (aux >> 28) + 1) * 0.125f;
        o.m = 0.0f;
    }
};
template <> struct WL<T_IQ2_XS_S> {
    static constexpr bool g16 = true, mn = false;
    static constexpr int gbytes = 4096;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void * grid, WSub & o) {
        const uint2 * g = (const uint2 *) grid;
        const int kb = sb >> 3, j = sb & 7;
        const uint8_t * bb = rp + 2 * (K / 256) + kb * 72;
        const int * bi = (const int *) bb;
        const int q0 = bi[2 * j], q1 = bi[2 * j + 1];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qq = l0 < 4 ? q0 : q1;
            const int q = (qq >> (16 * ((l0 / 2) & 1))) & 0xFFFF;
            const uint2 gp = g[q & 0x1FF];
            const uint32_t signs = unpack_ksigns(q >> 9);
            const int s0 = __vcmpne4(signs & 0x08040201, 0);
            const int s1 = __vcmpne4(signs & 0x80402010, 0);
            o.v[l0] = __vsub4((int) gp.x ^ s0, s0);
            o.v[l0 + 1] = __vsub4((int) gp.y ^ s1, s1);
        }
        const int sc = bb[64 + j];
        const float dw = __half2float(((const half *) rp)[kb]);
        o.d0 = dw * (2 * (sc & 0xF) + 1) * 0.125f;
        o.d1 = dw * (2 * (sc >> 4) + 1) * 0.125f;
        o.m = 0.0f;
    }
};
template <> struct WL<T_IQ2_S_S> {
    static constexpr bool g16 = true, mn = false;
    static constexpr int gbytes = 8192;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void * grid, WSub & o) {
        const uint2 * g = (const uint2 *) grid;
        const int kb = sb >> 3, j = sb & 7;
        const uint8_t * bb = rp + 2 * (K / 256) + kb * 80;
        const int * bi = (const int *) bb;
        const int qs = bi[j], signs = bi[8 + j];
        const int qh = bb[64 + j];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 gp = g[byte_of(qs, l0 / 2) | ((qh << (8 - l0)) & 0x300)];
            const int sp = byte_of(signs, l0 / 2);
            const int s0 = __vcmpne4(((sp & 0x03) << 7) | ((sp & 0x0C) << 21), 0);
            const int s1 = __vcmpne4(((sp & 0x30) << 3) | ((sp & 0xC0) << 17), 0);
            o.v[l0] = __vsub4((int) gp.x ^ s0, s0);
            o.v[l0 + 1] = __vsub4((int) gp.y ^ s1, s1);
        }
        const int sc = bb[72 + j];
        const float dw = __half2float(((const half *) rp)[kb]);
        o.d0 = dw * (2 * (sc & 0xF) + 1) * 0.125f;
        o.d1 = dw * (2 * (sc >> 4) + 1) * 0.125f;
        o.m = 0.0f;
    }
};
template <> struct WL<T_IQ1_M> {
    static constexpr bool g16 = true, mn = false;
    static constexpr int gbytes = 8192;
    static __device__ __forceinline__ void load(const uint8_t * rp, int K, int sb, const void * grid, WSub & o) {
        const uint32_t * g = (const uint32_t *) grid;
        const block_iq1_m * b = (const block_iq1_m *) rp + (sb >> 3);
        const int j = sb & 7;
        const int qs = get_int_b4(b->qs, j);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = b->qh[2 * j + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid_v = g[byte_of(qs, l0 / 2) | ((qhl & 0x07) << 8)];
            const int sub = (qhl & 0x08) ? 0x09090909 : 0x07070707;  // 8·(nibble - 1 ∓ 1/8)
            o.v[l0] = __vsub4((grid_v & 0x0F0F0F0F) << 3, sub);
            o.v[l0 + 1] = __vsub4(((grid_v >> 4) & 0x0F0F0F0F) << 3, sub);
        }
        const uint16_t * sc = (const uint16_t *) b->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d = __half2float(scale.f16) * 0.125f;
        const int tmp = sc[j / 2] >> (6 * (j % 2));
        o.d0 = d * (2 * ((tmp >> 0) & 0x07) + 1);
        o.d1 = d * (2 * ((tmp >> 3) & 0x07) + 1);
        o.m = 0.0f;
    }
};
template <int T> static __device__ __forceinline__ const void * grid_src() {
    if constexpr (T == T_IQ3_S_S) return iq3s_grid;
    else if constexpr (T == T_IQ3_XXS_S) return iq3xxs_grid;
    else if constexpr (T == T_IQ2_XXS_S) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS_S) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S_S) return iq2s_grid;
    else if constexpr (T == T_IQ1_M) return iq1s_grid_gpu;
    else return nullptr;
}

// ------------------------------------------------------------------ the GEMM
// Block tile BN weight rows × BM logical rows (tokens or expert pairs), K in steps of 128 (4 sub-blocks).
// Warps WN × WM, each a (BN/WN) × (BM/WM) tile of 8×8 mma tiles. Per 32 (or 16) values: integer mma, then
// acc += int · (w_scale · x_scale) (− w_min · x_sum for K-quants) in float.
#ifndef CHERT_MMQ_BK
#define CHERT_MMQ_BK 128
#endif
template <int T, int BN, int BM, int WN, int WM>
__global__ void __launch_bounds__(WN * WM * 32) k_mmq(const MmqArgs a) {
    constexpr int NTH = WN * WM * 32, BK = CHERT_MMQ_BK, SB = BK / 32, LD = BK + 16;
    constexpr bool G16 = WL<T>::g16, MN = WL<T>::mn;
    constexpr int TR = BN / WN, TT = BM / WM, MT = TR / 8, NT = TT / 8;
    constexpr int GB = WL<T>::gbytes > 0 ? WL<T>::gbytes : 16;
    __shared__ __align__(16) int8_t sw[BN * LD];
    __shared__ __align__(16) int8_t sx[BM * LD];
    __shared__ float swd[BN][SB * 2];
    __shared__ float swm[MN ? BN : 1][SB];
    __shared__ float sxd[BM][SB];
    __shared__ float sxs[MN ? BM : 1][SB];
    __shared__ int s_x[BM], s_y[BM];
    __shared__ __align__(16) uint8_t sgrid[GB];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wr = warp % WN, wt = warp / WN;
    const int row0 = blockIdx.x * BN;
    int e = 0, p0, p1;
    if (a.tiles) {
        if ((int) blockIdx.y >= *a.ntiles) return;
        const int4 tl = a.tiles[blockIdx.y];
        e = tl.x; p0 = tl.y; p1 = tl.z;
    } else {
        p0 = blockIdx.y * BM;
        p1 = min(a.nrow_x, p0 + BM);
    }
    const int np = p1 - p0;
    for (int i = tid; i < BM; i += NTH) {
        const int p = p0 + i;
        s_x[i] = i < np ? (a.x_idx ? a.x_idx[p] : p) : -1;
        s_y[i] = i < np ? (a.y_idx ? a.y_idx[p] : p) : -1;
    }
    if constexpr (WL<T>::gbytes > 0) {
        const uint4 * gs = (const uint4 *) grid_src<T>();
        for (int i = tid; i < GB / 16; i += NTH) ((uint4 *) sgrid)[i] = gs[i];
    }
    const uint8_t * wa = a.W + (size_t) e * a.e_stride;
    const uint8_t * wb = a.W2 ? a.W2 + (size_t) e * a.e_stride : wa;

    float acc[MT][NT][2];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = 0.0f;
    __syncthreads();

#ifndef MMQ_EXP
#define MMQ_EXP 0
#endif
    const int npass = a.X2 ? 2 : 1;
    for (int pass = 0; pass < npass; ++pass) {
    const int8_t * X = pass ? a.X2 : a.X;
    const __half2 * Xd = pass ? a.Xd2 : a.Xd;
    for (int k0 = 0; k0 < a.K; k0 += BK) {
        if (MMQ_EXP != 2 && MMQ_EXP != 4)   // experiment 2: skip the tile loads (4: only the weights)
#pragma unroll
        for (int i = tid; i < BN * SB; i += NTH) {
            const int r = i / SB, s = i % SB, gr = row0 + r, sbg = k0 / 32 + s;
            WSub o;
            if (gr < a.nrows) {
                const uint8_t * rp = gr < a.split ? wa + (size_t) gr * a.row_bytes : wb + (size_t) (gr - a.split) * a.row_bytes;
                WL<T>::load(rp, a.K, sbg, sgrid, o);
                if constexpr (T == T_Q8R)
                    o.d0 = o.d1 = __half2float(((const half *) (a.W + (size_t) a.nrows * a.K))[(size_t) gr * (a.K / 32) + sbg]);
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) o.v[q] = 0;
                o.d0 = o.d1 = o.m = 0.0f;
            }
            int4 * dst = (int4 *) (sw + r * LD + s * 32);
            dst[0] = make_int4(o.v[0], o.v[1], o.v[2], o.v[3]);
            dst[1] = make_int4(o.v[4], o.v[5], o.v[6], o.v[7]);
            swd[r][2 * s] = o.d0;
            swd[r][2 * s + 1] = o.d1;
            if constexpr (MN) swm[r][s] = o.m;
        }
        if (MMQ_EXP != 2 && MMQ_EXP != 3)   // 3: skip only the activations
#pragma unroll
        for (int i = tid; i < BM * SB; i += NTH) {
            const int t = i / SB, s = i % SB, xr = s_x[t];
            int4 q0 = make_int4(0, 0, 0, 0), q1 = q0;
            float d = 0.0f, sm = 0.0f;
            if (xr >= 0) {
                const int4 * qp = (const int4 *) (X + (size_t) xr * a.x_stride + k0 + 32 * s);
                q0 = qp[0];
                q1 = qp[1];
                d = __low2float(Xd[(size_t) xr * a.xd_stride + k0 / 32 + s]);
                if constexpr (MN) {  // d·Σq, as ggml's K-quant dots (not the stored sum of the unquantised values)
                    int is = 0;
                    is = __dp4a(q0.x, 0x01010101, is); is = __dp4a(q0.y, 0x01010101, is);
                    is = __dp4a(q0.z, 0x01010101, is); is = __dp4a(q0.w, 0x01010101, is);
                    is = __dp4a(q1.x, 0x01010101, is); is = __dp4a(q1.y, 0x01010101, is);
                    is = __dp4a(q1.z, 0x01010101, is); is = __dp4a(q1.w, 0x01010101, is);
                    sm = d * (float) is;
                }
            }
            int4 * dst = (int4 *) (sx + t * LD + s * 32);
            dst[0] = q0;
            dst[1] = q1;
            sxd[t][s] = d;
            if constexpr (MN) sxs[t][s] = sm;
        }
        __syncthreads();
        if (MMQ_EXP != 1)   // experiment 1: skip the math
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            int ic[MT][NT][2];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                if (G16 || kk == 0) {
#pragma unroll
                    for (int i = 0; i < MT; ++i)
#pragma unroll
                        for (int j = 0; j < NT; ++j) ic[i][j][0] = ic[i][j][1] = 0;
                }
                const int ko = s * 32 + kk * 16 + (lane & 3) * 4;
                int af[MT], bf[NT];
#pragma unroll
                for (int i = 0; i < MT; ++i) af[i] = *(const int *) (sw + (wr * TR + i * 8 + (lane >> 2)) * LD + ko);
#pragma unroll
                for (int j = 0; j < NT; ++j) bf[j] = *(const int *) (sx + (wt * TT + j * 8 + (lane >> 2)) * LD + ko);
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma8816(ic[i][j][0], ic[i][j][1], af[i], bf[j]);
                if (G16 || kk == 1) {
                    // scales into registers once per sub-block (not per 8×8 tile)
                    float xd0[NT], xd1[NT], xs0[NT], xs1[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int t = wt * TT + j * 8 + (lane & 3) * 2;
                        xd0[j] = sxd[t][s];
                        xd1[j] = sxd[t + 1][s];
                        if constexpr (MN) { xs0[j] = sxs[t][s]; xs1[j] = sxs[t + 1][s]; }
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const int r = wr * TR + i * 8 + (lane >> 2);
                        const float wd = swd[r][2 * s + (G16 ? kk : 0)];
                        float wm = 0.0f;
                        if constexpr (MN) wm = swm[r][s];
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            acc[i][j][0] += i2f(ic[i][j][0]) * (wd * xd0[j]);
                            acc[i][j][1] += i2f(ic[i][j][1]) * (wd * xd1[j]);
                            if constexpr (MN) {
                                acc[i][j][0] -= wm * xs0[j];
                                acc[i][j][1] -= wm * xs1[j];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int r = row0 + wr * TR + i * 8 + (lane >> 2);
        if (r >= a.nrows) continue;
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int t = wt * TT + j * 8 + (lane & 3) * 2 + q;
                if (t < np) {
                    if (a.Yh) a.Yh[(size_t) s_y[t] * a.y_stride + r] = __float2half(acc[i][j][q]);
                    else a.Y[(size_t) s_y[t] * a.y_stride + r] = acc[i][j][q];
                }
            }
    }
}

// the default L1/shared split leaves room for 2 blocks per SM; ask for the largest shared carveout once per kernel
template <typename K> static void carve(K k) {
    static bool done = false;
    if (!done) {
        done = true;
        cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    }
}
template <int T>
static void launch_mmq(const MmqArgs & a, cudaStream_t st, int bm) {
    if (bm == 64) {
        constexpr int BN = 64, BM = 64;
        const dim3 g((a.nrows + BN - 1) / BN, a.tiles ? a.max_tiles : (a.nrow_x + BM - 1) / BM);
        carve(k_mmq<T, BN, BM, 2, 2>);
        k_mmq<T, BN, BM, 2, 2><<<g, 128, 0, st>>>(a);
    } else if (bm == 129) {  // 8 warps, 64 rows × 128 tokens: weights decoded once per 128 tokens
        constexpr int BN = 64, BM = 128;
        const dim3 g((a.nrows + BN - 1) / BN, a.tiles ? a.max_tiles : (a.nrow_x + BM - 1) / BM);
        carve(k_mmq<T, BN, BM, 2, 4>);
        k_mmq<T, BN, BM, 2, 4><<<g, 256, 0, st>>>(a);
    } else if (bm == 65) {   // 8 warps, 128 × 64
        constexpr int BN = 128, BM = 64;
        const dim3 g((a.nrows + BN - 1) / BN, a.tiles ? a.max_tiles : (a.nrow_x + BM - 1) / BM);
        carve(k_mmq<T, BN, BM, 4, 2>);
        k_mmq<T, BN, BM, 4, 2><<<g, 256, 0, st>>>(a);
    } else if (bm == 33) {   // 8 warps, 128 × 32
        constexpr int BN = 128, BM = 32;
        const dim3 g((a.nrows + BN - 1) / BN, a.tiles ? a.max_tiles : (a.nrow_x + BM - 1) / BM);
        carve(k_mmq<T, BN, BM, 4, 2>);
        k_mmq<T, BN, BM, 4, 2><<<g, 256, 0, st>>>(a);
    } else if (bm == 32) {
        constexpr int BN = 128, BM = 32;
        const dim3 g((a.nrows + BN - 1) / BN, a.tiles ? a.max_tiles : (a.nrow_x + BM - 1) / BM);
        carve(k_mmq<T, BN, BM, 4, 1>);
        k_mmq<T, BN, BM, 4, 1><<<g, 128, 0, st>>>(a);
    } else {
        constexpr int BN = 128, BM = 16;
        const dim3 g((a.nrows + BN - 1) / BN, a.tiles ? a.max_tiles : (a.nrow_x + BM - 1) / BM);
        carve(k_mmq<T, BN, BM, 4, 1>);
        k_mmq<T, BN, BM, 4, 1><<<g, 128, 0, st>>>(a);
    }
}

bool mmq(int type, const MmqArgs & a, cudaStream_t st, int bm) {
    if (a.K % 128) return false;
    switch (type) {
        case T_Q4_K:      launch_mmq<T_Q4_K>(a, st, bm); return true;
        case T_Q5_K:      launch_mmq<T_Q5_K>(a, st, bm); return true;
        case T_Q6_K:      launch_mmq<T_Q6_K>(a, st, bm); return true;
        case T_IQ4_XS:    launch_mmq<T_IQ4_XS>(a, st, bm); return true;
        case T_Q8_0:      launch_mmq<T_Q8_0>(a, st, bm); return true;
        case T_Q8S:       launch_mmq<T_Q8S>(a, st, bm); return true;
        case T_Q8R:       launch_mmq<T_Q8R>(a, st, bm); return true;
        case T_IQ3_S_S:   launch_mmq<T_IQ3_S_S>(a, st, bm); return true;
        case T_IQ3_XXS_S: launch_mmq<T_IQ3_XXS_S>(a, st, bm); return true;
        case T_IQ2_XXS_S: launch_mmq<T_IQ2_XXS_S>(a, st, bm); return true;
        case T_IQ2_XS_S:  launch_mmq<T_IQ2_XS_S>(a, st, bm); return true;
        case T_IQ2_S_S:   launch_mmq<T_IQ2_S_S>(a, st, bm); return true;
        case T_IQ1_M:     launch_mmq<T_IQ1_M>(a, st, bm); return true;
        default: return false;
    }
}
int mmq_type(int t, bool split) {
    switch (t) {
        case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ4_XS: case T_IQ1_M: return t;
        case T_Q8_0: return split ? T_Q8S : T_Q8_0;
        case T_IQ3_S: return split ? T_IQ3_S_S : -1;
        case T_IQ3_XXS: return split ? T_IQ3_XXS_S : -1;
        case T_IQ2_XXS: return split ? T_IQ2_XXS_S : -1;
        case T_IQ2_XS: return split ? T_IQ2_XS_S : -1;
        case T_IQ2_S: return split ? T_IQ2_S_S : -1;
        default: return -1;
    }
}

// ------------------------------------------------------------------ f32 / bf16 GEMM (CUDA cores)
// tile 64 rows × 64 tokens, k step 16, 256 threads with 4×4 outputs each
template <bool BF16>
__global__ void __launch_bounds__(256) k_sgemm(const void * __restrict__ W, int nrows, int K,
        const float * __restrict__ X, int ldx, float * __restrict__ Y, int ldy, int ntok) {
    __shared__ float ws[16][64 + 4], xs[16][64 + 4];
    const int tid = threadIdx.x, r0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const int tr = (tid & 15) * 4, tt = (tid >> 4) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        {   // 64 rows × 16 k: thread loads 4 consecutive k of one row
            const int r = tid >> 2, k = (tid & 3) * 4, gr = r0 + r;
            float v[4] = {0, 0, 0, 0};
            if (gr < nrows) {
                if (BF16) {
                    const uint2 u = *(const uint2 *) ((const __nv_bfloat16 *) W + (size_t) gr * K + k0 + k);
                    v[0] = __uint_as_float(u.x << 16); v[1] = __uint_as_float(u.x & 0xffff0000u);
                    v[2] = __uint_as_float(u.y << 16); v[3] = __uint_as_float(u.y & 0xffff0000u);
                } else {
                    const float4 f = *(const float4 *) ((const float *) W + (size_t) gr * K + k0 + k);
                    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) ws[k + q][r] = v[q];
        }
        {
            const int t = tid >> 2, k = (tid & 3) * 4, gt = t0 + t;
            float4 f = make_float4(0, 0, 0, 0);
            if (gt < ntok) f = *(const float4 *) (X + (size_t) gt * ldx + k0 + k);
            xs[k][t] = f.x; xs[k + 1][t] = f.y; xs[k + 2][t] = f.z; xs[k + 3][t] = f.w;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 wv = *(const float4 *) &ws[k][tr];
            const float4 xv = *(const float4 *) &xs[k][tt];
            const float w4[4] = {wv.x, wv.y, wv.z, wv.w}, x4[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += w4[i] * x4[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = t0 + tt + j;
        if (t >= ntok) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + tr + i;
            if (r < nrows) Y[(size_t) t * ldy + r] = acc[i][j];
        }
    }
}
// fp16 tensor cores (m16n8k8, f32 accumulate) for the bf16 / f32 weights, with f32-level accuracy: x = hi + lo
// (two halves), and f32 weights as hi + lo too (bf16 weights are exact in half). Tile 64 tokens × 64 rows, k step 32,
// 4 warps of 32 × 32.
static __device__ __forceinline__ void hmma8(float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
static __device__ __forceinline__ void split_h4(float4 v, uint2 & hi, uint2 & lo) {
    const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y), l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
    hi = make_uint2(*(const uint32_t *) &h0, *(const uint32_t *) &h1);
    lo = make_uint2(*(const uint32_t *) &l0, *(const uint32_t *) &l1);
}
const char * g_sgemm_mode = nullptr;
template <bool BF16, bool XSPLIT>
__global__ void __launch_bounds__(128) k_hgemm(const void * __restrict__ W, int nrows, int K, const float * __restrict__ X,
        int ldx, float * __restrict__ Y, int ldy, int ntok) {
    constexpr int BT = 64, BR = 64, BK = 32, LD = BK + 8;
    constexpr bool WSPLIT = !BF16;
    __shared__ __align__(16) __half xh[BT * LD], xl[XSPLIT ? BT * LD : 8], wh[BR * LD], wl[WSPLIT ? BR * LD : 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wt = warp & 1, wr = warp >> 1;
    const int g = lane >> 2, tq = lane & 3;
    const int t0 = blockIdx.y * BT, r0 = blockIdx.x * BR;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = tid; i < BT * BK / 4; i += 128) {
            const int t = i >> 3, c = i & 7;
            const float4 v = t0 + t < ntok ? *(const float4 *) (X + (size_t) (t0 + t) * ldx + k0 + 4 * c)
                                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint2 hi, lo;
            split_h4(v, hi, lo);
            *(uint2 *) (xh + t * LD + 4 * c) = hi;
            if constexpr (XSPLIT) *(uint2 *) (xl + t * LD + 4 * c) = lo;
        }
        if constexpr (BF16) {
#pragma unroll
            for (int i = tid; i < BR * BK / 8; i += 128) {
                const int r = i >> 2, c = i & 3;
                uint4 u = make_uint4(0, 0, 0, 0);
                if (r0 + r < nrows) u = *(const uint4 *) ((const uint16_t *) W + (size_t) (r0 + r) * K + k0 + 8 * c);
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const __half2 h = __floats2half2_rn(__uint_as_float(w[q] << 16), __uint_as_float(w[q] & 0xffff0000u));
                    o[q] = *(const uint32_t *) &h;
                }
                *(uint4 *) (wh + r * LD + 8 * c) = make_uint4(o[0], o[1], o[2], o[3]);
            }
        } else {
#pragma unroll
            for (int i = tid; i < BR * BK / 4; i += 128) {
                const int r = i >> 3, c = i & 7;
                const float4 v = r0 + r < nrows ? *(const float4 *) ((const float *) W + (size_t) (r0 + r) * K + k0 + 4 * c)
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                uint2 hi, lo;
                split_h4(v, hi, lo);
                *(uint2 *) (wh + r * LD + 4 * c) = hi;
                *(uint2 *) (wl + r * LD + 4 * c) = lo;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK / 8; ++kk) {
            const int ko = kk * 8 + 2 * tq;
            uint32_t ah[2][2], al[2][2], bh[4], bl[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int t = wt * 32 + mi * 16 + g;
                ah[mi][0] = *(const uint32_t *) (xh + t * LD + ko);
                ah[mi][1] = *(const uint32_t *) (xh + (t + 8) * LD + ko);
                if constexpr (XSPLIT) {
                    al[mi][0] = *(const uint32_t *) (xl + t * LD + ko);
                    al[mi][1] = *(const uint32_t *) (xl + (t + 8) * LD + ko);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int r = wr * 32 + ni * 8 + g;
                bh[ni] = *(const uint32_t *) (wh + r * LD + ko);
                if constexpr (WSPLIT) bl[ni] = *(const uint32_t *) (wl + r * LD + ko);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    hmma8(acc[mi][ni], ah[mi][0], ah[mi][1], bh[ni]);
                    if constexpr (XSPLIT) hmma8(acc[mi][ni], al[mi][0], al[mi][1], bh[ni]);
                    if constexpr (WSPLIT) hmma8(acc[mi][ni], ah[mi][0], ah[mi][1], bl[ni]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int t = t0 + wt * 32 + mi * 16 + g, r = r0 + wr * 32 + ni * 8 + 2 * tq;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                if (r + q >= nrows) continue;
                if (t < ntok) Y[(size_t) t * ldy + r + q] = acc[mi][ni][q];
                if (t + 8 < ntok) Y[(size_t) (t + 8) * ldy + r + q] = acc[mi][ni][2 + q];
            }
        }
}
void sgemm(const void * W, bool bf16, int nrows, int K, const float * X, int ldx, float * Y, int ldy, int ntok,
           cudaStream_t st) {
    static const char * env = chert_env("SGEMM");   // "f32": the CUDA-core kernel; "h1": tensor cores, x in one half
    const char * mode = g_sgemm_mode ? g_sgemm_mode : env;
    if (mode && !strcmp(mode, "f32") || K % 32 || ldx % 4) {
        const dim3 g((nrows + 63) / 64, (ntok + 63) / 64);
        if (bf16) k_sgemm<true><<<g, 256, 0, st>>>(W, nrows, K, X, ldx, Y, ldy, ntok);
        else      k_sgemm<false><<<g, 256, 0, st>>>(W, nrows, K, X, ldx, Y, ldy, ntok);
        return;
    }
    const bool x1 = mode && !strcmp(mode, "h1");
    const dim3 g((nrows + 63) / 64, (ntok + 63) / 64);
    if (bf16) { if (x1) k_hgemm<true, false><<<g, 128, 0, st>>>(W, nrows, K, X, ldx, Y, ldy, ntok);
                else    k_hgemm<true, true><<<g, 128, 0, st>>>(W, nrows, K, X, ldx, Y, ldy, ntok); }
    else      { if (x1) k_hgemm<false, false><<<g, 128, 0, st>>>(W, nrows, K, X, ldx, Y, ldy, ntok);
                else    k_hgemm<false, true><<<g, 128, 0, st>>>(W, nrows, K, X, ldx, Y, ldy, ntok); }
}

// ------------------------------------------------------------------ MoE: pairs sorted by expert, tiles
__global__ void __launch_bounds__(1024) k_moe_sort(const int * __restrict__ ids, int npairs, int bm,
        int * __restrict__ x_idx, int * __restrict__ y_idx, int4 * __restrict__ tiles, int * __restrict__ ntiles) {
    __shared__ int cnt[256], off[256], toff[256], cur[256];
    const int t = threadIdx.x;
    if (t < 256) { cnt[t] = 0; cur[t] = 0; }
    __syncthreads();
    for (int i = t; i < npairs; i += blockDim.x) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (t == 0) {
        int o = 0, to = 0;
        for (int e = 0; e < 256; ++e) {
            off[e] = o; toff[e] = to;
            o += cnt[e];
            to += (cnt[e] + bm - 1) / bm;
        }
        *ntiles = to;
    }
    __syncthreads();
    for (int i = t; i < npairs; i += blockDim.x) {
        const int e = ids[i];
        const int p = off[e] + atomicAdd(&cur[e], 1);
        x_idx[p] = i >> 3;
        y_idx[p] = (i >> 3) * 9 + (i & 7);
    }
    if (t < 256) {
        const int n = cnt[t];
        for (int k = 0; k * bm < n; ++k)
            tiles[toff[t] + k] = make_int4(t, off[t] + k * bm, off[t] + min(n, (k + 1) * bm), 0);
    }
}
void moe_sort(const int * ids, int T, int bm, const MoeSort & s, cudaStream_t st) {
    k_moe_sort<<<1, 1024, 0, st>>>(ids, T * 8, bm, s.x_idx, s.y_idx, s.tiles, s.ntiles);
}
int moe_max_tiles(int T, int bm) { return (T * 8 + bm - 1) / bm + 256; }

// ------------------------------------------------------------------ token-parallel layer kernels
__global__ void k_pf_embed(const __nv_bfloat16 * __restrict__ E, const int * __restrict__ toks, float * __restrict__ res) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = __bfloat162float(E[(size_t) toks[t] * 2048 + c]);
#pragma unroll
    for (int s = 0; s < 4; ++s) res[(size_t) t * 8192 + s * 2048 + c] = v;
}
void pf_embed(const void * E, const int * toks, float * res, int T, cudaStream_t st) {
    k_pf_embed<<<dim3(8, T), 256, 0, st>>>((const __nv_bfloat16 *) E, toks, res);
}

// combine + quant in one pass: block per token, 8 warps; warp w = stream w/2, channels (w%2)·1024 + g·32 + lane for
// g = 0..31 (lane-contiguous loads), one q8_1 block per (warp, g). rs per stream from both warps' Σv².
__global__ void __launch_bounds__(256) k_pf_hc_cq(float * __restrict__ res, const float * __restrict__ y, int ys,
        const float * __restrict__ moe_w, const float * __restrict__ raw, int mode, const float * __restrict__ wn,
        float * __restrict__ rs, Q8S xq) {
    __shared__ float ssw[8];
    const int tk = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, s = warp >> 1;
    const int cb = (warp & 1) * 1024 + lane;   // channel of group 0 in this stream
    float * rr = res + (size_t) tk * 8192 + s * 2048 + cb;
    const float * yy = y + (size_t) tk * ys + cb;
    float v[32];
#pragma unroll
    for (int g = 0; g < 32; ++g) v[g] = rr[g * 32];
    if (mode) {
        const float gate = 2.0f * sigm(raw[tk * 260 + 256 + s] * 0.25f);
        if (mode == 1) {
#pragma unroll
            for (int g = 0; g < 32; ++g) v[g] += gate * yy[g * 32];
        } else {
            float w9[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) w9[k] = moe_w[tk * 9 + k];
#pragma unroll
            for (int g = 0; g < 32; ++g) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 9; ++k) acc += w9[k] * yy[k * 2048 + g * 32];
                v[g] += gate * acc;
            }
        }
#pragma unroll
        for (int g = 0; g < 32; ++g) rr[g * 32] = v[g];
    }
    float sq = 0.0f;
#pragma unroll
    for (int g = 0; g < 32; ++g) sq += v[g] * v[g];
    sq = warp_sum(sq);
    if (lane == 0) ssw[warp] = sq;
    __syncthreads();
    const float r = rsqrtf((ssw[2 * s] + ssw[2 * s + 1]) / 2048.0f + 1e-6f);
    if ((warp & 1) == 0 && lane == 0) rs[tk * 4 + s] = r;
    const float * w = wn + s * 2048 + cb;
    const int c0 = s * 2048 + (warp & 1) * 1024;
#pragma unroll
    for (int g = 0; g < 32; ++g)
        warp_q8s(v[g] * w[g * 32] * r, xq.q + (size_t) tk * 8192 + c0 + g * 32, xq.d + (size_t) tk * 256 + c0 / 32 + g);
}
void pf_hc_cq(float * res, const float * y, int ys, const float * moe_w, const float * raw, int mode, const float * wn,
              float * rs, Q8S xq, int T, cudaStream_t st) {
    k_pf_hc_cq<<<T, 256, 0, st>>>(res, y, ys, moe_w, raw, mode, wn, rs, xq);
}
// silu(raw/4) has outliers (|v| ~ 70 next to values ~ 0.01): one int8 pass would zero the small ones. Two passes:
// q8_1 of v, then q8_1 of what it missed; the up GEMM runs on both and the mixer adds them (~1/127² of the max).
__global__ void __launch_bounds__(256) k_pf_hc_lo(const float * __restrict__ raw, Q8S loq, Q8S loq2) {
    const int tk = blockIdx.x, t = threadIdx.x;
    const float v = silu_f(raw[tk * 260 + t] * 0.25f);
    warp_q8s(v, loq.q + tk * 256 + (t & ~31), loq.d + tk * 8 + (t >> 5));
    // what the first pass stores, recomputed in registers (same arithmetic as warp_q8_1)
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float q = amax == 0.0f ? 0.0f : (float) (int8_t) roundf(v / d);
    const float r = v - __half2float(__float2half(d)) * q;
    warp_q8s(r, loq2.q + tk * 256 + (t & ~31), loq2.d + tk * 8 + (t >> 5));
}
void pf_hc_lo(const float * raw, Q8S loq, Q8S loq2, int T, cudaStream_t st) {
    k_pf_hc_lo<<<T, 256, 0, st>>>(raw, loq, loq2);
}
// grid (16, T), block 128: x[ch] = ¼ Σ_s res·rs·wn·σ(g), and its q8_1
__global__ void __launch_bounds__(128) k_pf_hc_mix(const float * __restrict__ res, const float * __restrict__ rs,
        const float * __restrict__ wn, const __half * __restrict__ g, const float * __restrict__ g32, float * __restrict__ x,
        Q8S xq) {
    const int tk = blockIdx.y, ch = blockIdx.x * 128 + threadIdx.x;
    float m = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t i = (size_t) tk * 8192 + s * 2048 + ch;
        m += res[i] * rs[tk * 4 + s] * wn[s * 2048 + ch] * sigm(g ? __half2float(g[i]) : g32[i]);
    }
    m *= 0.25f;
    x[(size_t) tk * 2048 + ch] = m;
    warp_q8s(m, xq.q + (size_t) tk * 2048 + (ch & ~31), xq.d + (size_t) tk * 64 + ch / 32);
}
void pf_hc_mix(const float * res, const float * rs, const float * wn, const __half * g, const float * g32, float * x,
               Q8S xq, int T, cudaStream_t st) {
    k_pf_hc_mix<<<dim3(16, T), 128, 0, st>>>(res, rs, wn, g, g32, x, xq);
}
__global__ void k_pf_combine_moe(float * __restrict__ res, const float * __restrict__ moe, const float * __restrict__ moe_w,
        const float * __restrict__ raw) {
    const int tk = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, s = i / 2048, c = i % 2048;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 9; ++k) acc += moe_w[tk * 9 + k] * moe[((size_t) tk * 9 + k) * 2048 + c];
    res[(size_t) tk * 8192 + i] += 2.0f * sigm(raw[tk * 260 + 256 + s] * 0.25f) * acc;
}
void pf_combine_moe(float * res, const float * moe, const float * moe_w, const float * raw, int T, cudaStream_t st) {
    k_pf_combine_moe<<<dim3(32, T), 256, 0, st>>>(res, moe, moe_w, raw);
}

// PLE (layer 1). Pass 1, grid (4, T) block 1024: the gate of each stream and the conv inputs nv (+ gates after
// the T*8192 values). Pass 2, grid (8, T) block 1024: the dilated conv over p-9, p-6, p-3, p, reading earlier
// chunk positions from nv and older ones from the ring. Pass 3 refreshes the ring with the chunk's last 16.
__global__ void __launch_bounds__(1024) k_pf_ple1(const float * __restrict__ res, const float * __restrict__ key,
        const float * __restrict__ value, const float * __restrict__ nk, const float * __restrict__ nq,
        const float * __restrict__ nc, float * __restrict__ nvb, int T) {
    __shared__ float sh[32];
    const int s = blockIdx.x, tk = blockIdx.y;
    res += (size_t) tk * 8192; key += (size_t) tk * 8192; value += (size_t) tk * 2048;
    float kk = 0, rr = 0, kr = 0, vv = 0;
    for (int c = threadIdx.x; c < 2048; c += 1024) {
        const int i = s * 2048 + c;
        const float k = key[i], r = res[i];
        kk += k * k;
        rr += r * r;
        kr += k * nk[i] * r * nq[i];
        vv += value[c] * value[c];
    }
    kk = block_sum(kk, sh);
    rr = block_sum(rr, sh);
    kr = block_sum(kr, sh);
    vv = block_sum(vv, sh);
    const float rk = rsqrtf(kk / 2048.0f + 1e-6f), rq = rsqrtf(rr / 2048.0f + 1e-6f);
    const float sc = kr * rk * rq / sqrtf(2048.0f);
    const float sg = sc > 0 ? 1.0f : (sc < 0 ? -1.0f : 0.0f);
    const float gate = sigm(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    const float rv = rsqrtf(gate * gate * vv / 2048.0f + 1e-6f);
    for (int c = threadIdx.x; c < 2048; c += 1024) {
        const int ch = s * 2048 + c;
        nvb[(size_t) tk * 8192 + ch] = value[c] * gate * rv * nc[ch];
    }
    if (threadIdx.x == 0) nvb[(size_t) T * 8192 + tk * 4 + s] = gate;
}
__global__ void __launch_bounds__(1024) k_pf_ple2(float * __restrict__ res, const float * __restrict__ value,
        const __nv_bfloat16 * __restrict__ cw, const float * __restrict__ ring, const float * __restrict__ nvb, int p0,
        int T) {
    const int tk = blockIdx.y, ch = blockIdx.x * 1024 + threadIdx.x, s = ch / 2048, c = ch % 2048, p = p0 + tk;
    auto NV = [&](int q) { return q >= p0 ? nvb[(size_t) (q - p0) * 8192 + ch] : ring[(q & 15) * 8192 + ch]; };
    const float gv = value[(size_t) tk * 2048 + c] * nvb[(size_t) T * 8192 + tk * 4 + s];
    const float w0 = __bfloat162float(cw[ch * 4 + 0]), w1 = __bfloat162float(cw[ch * 4 + 1]);
    const float w2 = __bfloat162float(cw[ch * 4 + 2]), w3 = __bfloat162float(cw[ch * 4 + 3]);
    const float conv = w0 * NV(p - 9) + w1 * NV(p - 6) + w2 * NV(p - 3) + w3 * NV(p);
    res[(size_t) tk * 8192 + ch] += gv + silu_f(conv);
}
__global__ void k_pf_ring(float * __restrict__ ring, int slots, const float * __restrict__ src, int src_stride, int width,
        int p0, int T) {
    const int n = min(T, slots), q = p0 + T - n + blockIdx.y;
    for (int ch = blockIdx.x * blockDim.x + threadIdx.x; ch < width; ch += gridDim.x * blockDim.x)
        ring[(size_t) (q & (slots - 1)) * width + ch] = src[(size_t) (q - p0) * src_stride + ch];
}
void pf_ple(float * res, const float * key, const float * value, const float * nk, const float * nq, const float * nc,
            const void * cw, float * ring, float * nvbuf, int p0, int T, cudaStream_t st) {
    k_pf_ple1<<<dim3(4, T), 1024, 0, st>>>(res, key, value, nk, nq, nc, nvbuf, T);
    k_pf_ple2<<<dim3(8, T), 1024, 0, st>>>(res, value, (const __nv_bfloat16 *) cw, ring, nvbuf, p0, T);
    k_pf_ring<<<dim3(8, T < 16 ? T : 16), 1024, 0, st>>>(ring, 16, nvbuf, 8192, 8192, p0, T);
}

// GDN for a chunk in three kernels.
// 1. prep, grid (T, 32 heads), block 128: the conv (earlier chunk positions from qkvz itself, older from the ring),
//    silu, l2-norm of q and k, and per head β, the decay g and q·k. Q, K [T][16][128], V [T][32][128],
//    sc [T][32][4] = {β, g, q·k, 0}.
// 2. scan, grid 128 (head × 4 groups of 32 value columns), block 256: warp = 4 columns, lane = 4 key rows, so a
//    thread keeps 16 state values; the token loop needs no block barrier (column sums by warp shuffles).
// 3. post, grid (T, 32), block 128: output norm, gate z, q8_1.
__global__ void __launch_bounds__(128) k_pf_gdn_prep(const float * __restrict__ qkvz, const float * __restrict__ cw,
        const float * __restrict__ ring, const float * __restrict__ ba, const float * __restrict__ dt,
        const float * __restrict__ ssm_a, float * __restrict__ Q, float * __restrict__ K, float * __restrict__ V,
        float4 * __restrict__ sc, int p0) {
    __shared__ float sh[32];
    const int tk = blockIdx.x, h = blockIdx.y, j = threadIdx.x, p = p0 + tk;
    const float * qz = qkvz + (size_t) tk * 12288;
    auto prev = [&](int qp, int ch) { return qp >= p0 ? qkvz[(size_t) (qp - p0) * 12288 + ch] : ring[(qp & 7) * 8192 + ch]; };
    auto conv = [&](int ch) {
        const float4 w = ((const float4 *) cw)[ch];
        return silu_f(w.x * prev(p - 3, ch) + w.y * prev(p - 2, ch) + w.z * prev(p - 1, ch) + w.w * qz[ch]);
    };
    V[((size_t) tk * 32 + h) * 128 + j] = conv(4096 + h * 128 + j);
    const int kh = h % 16;
    const float qv = conv(kh * 128 + j), kv = conv(2048 + kh * 128 + j);
    const float qn = block_sum(qv * qv, sh);
    const float kn = block_sum(kv * kv, sh);
    const float qq = qv * rsqrtf(qn + 1e-6f), kk = kv * rsqrtf(kn + 1e-6f);
    if (h < 16) {
        Q[((size_t) tk * 16 + h) * 128 + j] = qq;
        K[((size_t) tk * 16 + h) * 128 + j] = kk;
    }
    const float kq = block_sum(qq * kk, sh);
    if (j == 0) {
        const float * bb = ba + tk * 64;
        sc[(size_t) tk * 32 + h] = make_float4(sigm(bb[h]), expf(softplus_f(bb[32 + h] + dt[h]) * ssm_a[h]), kq, 0.0f);
    }
}
__global__ void __launch_bounds__(256) k_pf_gdn_scan(const float * __restrict__ Q, const float * __restrict__ K,
        const float * __restrict__ V, const float4 * __restrict__ sc, float * __restrict__ S, float * __restrict__ O, int T) {
    const int h = blockIdx.x >> 2, kh = h % 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j0 = (blockIdx.x & 3) * 32 + warp * 4;   // this warp's 4 value columns
    const int i0 = lane * 4;                           // this lane's 4 key rows
    float * Sh = S + (size_t) h * 16384;
    float s[4][4];  // [key row][column]
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const float4 r = *(const float4 *) (Sh + (i0 + a) * 128 + j0);
        s[a][0] = r.x; s[a][1] = r.y; s[a][2] = r.z; s[a][3] = r.w;
    }
    const float rs128 = rsqrtf(128.0f);
    float4 kn = *(const float4 *) (K + (size_t) kh * 128 + i0);
    float4 qn = *(const float4 *) (Q + (size_t) kh * 128 + i0);
    float4 vn = *(const float4 *) (V + (size_t) h * 128 + j0);
    float4 cn = sc[h];
    for (int tk = 0; tk < T; ++tk) {
        const float4 k4 = kn, q4 = qn, v4 = vn, c4 = cn;
        if (tk + 1 < T) {  // next token's inputs: independent of the state, in flight during this token
            kn = *(const float4 *) (K + ((size_t) (tk + 1) * 16 + kh) * 128 + i0);
            qn = *(const float4 *) (Q + ((size_t) (tk + 1) * 16 + kh) * 128 + i0);
            vn = *(const float4 *) (V + ((size_t) (tk + 1) * 32 + h) * 128 + j0);
            cn = sc[(size_t) (tk + 1) * 32 + h];
        }
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w}, qv[4] = {q4.x, q4.y, q4.z, q4.w};
        const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
        const float beta = c4.x, eg = c4.y, kq = c4.z;
        float sk[4], sq[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a = 0.0f, b = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r][c] *= eg;
                a += s[r][c] * kv[r];
                b += s[r][c] * qv[r];
            }
            sk[c] = a;
            sq[c] = b;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sk[c] += __shfl_xor_sync(0xffffffff, sk[c], o);
                sq[c] += __shfl_xor_sync(0xffffffff, sq[c], o);
            }
        float d[4], ov[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            d[c] = (vv[c] - sk[c]) * beta;
            ov[c] = (sq[c] + d[c] * kq) * rs128;
#pragma unroll
            for (int r = 0; r < 4; ++r) s[r][c] += kv[r] * d[c];
        }
        if (lane == 0) *(float4 *) (O + ((size_t) tk * 32 + h) * 128 + j0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) *(float4 *) (Sh + (i0 + a) * 128 + j0) = make_float4(s[a][0], s[a][1], s[a][2], s[a][3]);
}
// scan, one warp per block: 512 blocks = 32 heads × 16 groups of 8 value columns. Lane = column c (lane/4) and
// key-row quarter rq (lane%4): 32 state values per thread, Σ over rows by 2 shuffle levels. k and q of GS tokens
// are staged in shared memory at once (all loads in flight together), rows padded so the 4 quarters hit
// different banks.
static constexpr int GS = 4, GQ = 36;   // tokens per stage (all 512 blocks resident), padded quarter
__global__ void __launch_bounds__(32) k_pf_gdn_scan2(const float * __restrict__ Q, const float * __restrict__ K,
        const float * __restrict__ V, const float4 * __restrict__ sc, float * __restrict__ S, float * __restrict__ O, int T) {
    __shared__ __align__(16) float sk_[GS][4 * GQ], sq_[GS][4 * GQ];
    __shared__ float sv[GS][8];
    __shared__ float4 scs[GS];
    const int lane = threadIdx.x, h = blockIdx.x >> 4, kh = h % 16;
    const int cg = (blockIdx.x & 15) * 8, c = cg + (lane >> 2), rq = lane & 3, r0 = rq * 32;
    float * Sh = S + (size_t) h * 16384;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = Sh[(r0 + r) * 128 + c];
    const float rs128 = rsqrtf(128.0f);
    for (int t0 = 0; t0 < T; t0 += GS) {
        const int n = min(GS, T - t0);
        __syncwarp();
        // stage: GS tokens × 128 k and q = 2 × GS × 32 float4; lane takes float4 index lane + 32·i
#pragma unroll
        for (int i = 0; i < GS; ++i) {
            const int tk = t0 + i;
            if (i < n) {
                const float4 kv = *(const float4 *) (K + ((size_t) tk * 16 + kh) * 128 + 4 * lane);
                const float4 qv = *(const float4 *) (Q + ((size_t) tk * 16 + kh) * 128 + 4 * lane);
                const int row = 4 * lane, qd = row >> 5, off = qd * GQ + (row & 31);
                *(float4 *) &sk_[i][off] = kv;
                *(float4 *) &sq_[i][off] = qv;
            }
        }
        {
            const int i = lane >> 3, cc = lane & 7;   // 32 lanes: GS (4) tokens × 8 columns
            if (i < n) sv[i][cc] = V[((size_t) (t0 + i) * 32 + h) * 128 + cg + cc];
            if (lane < n) scs[lane] = sc[(size_t) (t0 + lane) * 32 + h];
        }
        __syncwarp();
        for (int i = 0; i < n; ++i) {
            const float4 c4 = scs[i];
            const float beta = c4.x, eg = c4.y, kq = c4.z, v = sv[i][lane >> 2];
            const float * kp = &sk_[i][rq * GQ];
            const float * qp = &sq_[i][rq * GQ];
            float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            float4 kr[8];
#pragma unroll
            for (int r = 0; r < 32; r += 4) {
                const float4 k4 = *(const float4 *) (kp + r), q4 = *(const float4 *) (qp + r);
                kr[r / 4] = k4;
                s[r] *= eg; s[r + 1] *= eg; s[r + 2] *= eg; s[r + 3] *= eg;
                a0 += s[r] * k4.x; a1 += s[r + 1] * k4.y; a0 += s[r + 2] * k4.z; a1 += s[r + 3] * k4.w;
                b0 += s[r] * q4.x; b1 += s[r + 1] * q4.y; b0 += s[r + 2] * q4.z; b1 += s[r + 3] * q4.w;
            }
            float sk = a0 + a1, sq = b0 + b1;
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            const float d = (v - sk) * beta;
#pragma unroll
            for (int r = 0; r < 32; r += 4) {
                const float4 k4 = kr[r / 4];
                s[r] += k4.x * d; s[r + 1] += k4.y * d; s[r + 2] += k4.z * d; s[r + 3] += k4.w * d;
            }
            if (rq == 0) O[((size_t) (t0 + i) * 32 + h) * 128 + c] = (sq + d * kq) * rs128;
        }
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) Sh[(r0 + r) * 128 + c] = s[r];
}
__global__ void __launch_bounds__(128) k_pf_gdn_post(const float * __restrict__ O, const float * __restrict__ qkvz,
        const float * __restrict__ norm_w, float * __restrict__ out, Q8S oq) {
    __shared__ float sh[32];
    const int tk = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
    const float o = O[((size_t) tk * 32 + h) * 128 + j];
    const float on = block_sum(o * o, sh);
    const float z = qkvz[(size_t) tk * 12288 + 8192 + h * 128 + j];
    const float r = o * rsqrtf(on / 128.0f + 1e-6f) * norm_w[j] * sigm(z);
    out[(size_t) tk * 4096 + h * 128 + j] = r;
    warp_q8s(r, oq.q + (size_t) tk * 4096 + h * 128 + (j & ~31), oq.d + (size_t) tk * 128 + h * 4 + (j >> 5));
}
void pf_gdn(const float * qkvz, const float * cw, float * ring, const float * ba, const float * dt, const float * ssm_a,
            float * S, const float * norm_w, float * out, Q8S oq, float * scratch, int p0, int T, cudaStream_t st) {
    float * Q = scratch, * K = Q + (size_t) T * 2048, * V = K + (size_t) T * 2048, * O = V + (size_t) T * 4096;
    float4 * sc = (float4 *) (O + (size_t) T * 4096);
    static const char * skip = chert_env("GDN_SKIP");   // timing experiments: "p", "s", "o" skip a kernel
    if (!skip || !strchr(skip, 'p')) k_pf_gdn_prep<<<dim3(T, 32), 128, 0, st>>>(qkvz, cw, ring, ba, dt, ssm_a, Q, K, V, sc, p0);
    static const bool scan1 = chert_env("GDN_SCAN1") != nullptr;
    if (!skip || !strchr(skip, 's')) {
        if (scan1) k_pf_gdn_scan<<<128, 256, 0, st>>>(Q, K, V, sc, S, O, T);
        else k_pf_gdn_scan2<<<512, 32, 0, st>>>(Q, K, V, sc, S, O, T);
    }
    if (!skip || !strchr(skip, 'o')) k_pf_gdn_post<<<dim3(T, 32), 128, 0, st>>>(O, qkvz, norm_w, out, oq);
    k_pf_ring<<<dim3(8, T < 8 ? T : 8), 1024, 0, st>>>(ring, 8, qkvz, 12288, 8192, p0, T);
}

// QSA: grid (22, T) per token as k_qsa_prep blocks 0..21; then the pooled index keys of the pools completed in the
// chunk (grid = their count, 128 threads), then the raw-key ring refresh.
// KV quantisation experiments in the f16 path (CHERT_KVSIM bits): 1 K int8, 2 V int8, 4 Hadamard over 32 dims first,
// 8 scale per 16 dims. Writes the dequantised value, so the f16 kernels show the storage error alone.
static __device__ __forceinline__ float fwht32(float x) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, x, h);
        x = (lane & h) ? o - x : x + o;
    }
    return x * 0.17677669529663687f;
}
static __device__ __forceinline__ float kv_fake(float x, int mode) {
    if (mode & 4) x = fwht32(x);
    float a = fabsf(x);
    const int top = (mode & 8) ? 8 : 16;
    for (int o = top; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = __half2float(__float2half(a / 127.0f));
    float y = d > 0.0f ? (float) max(-127, min(127, __float2int_rn(x / d))) * d : 0.0f;
    if (mode & 4) y = fwht32(y);
    return y;
}
__global__ void __launch_bounds__(256) k_pf_qsa_prep(const float * __restrict__ Qf, const float * __restrict__ KVI,
        const float * __restrict__ qn, const float * __restrict__ kn, const float * __restrict__ iqn,
        float * __restrict__ qr, __half * __restrict__ Kc, __half * __restrict__ Vc, float * __restrict__ iqr, int p0,
        int kv8, const int * __restrict__ pt) {
    __shared__ float v[256], sh[32];
    const int b = blockIdx.x, t = threadIdx.x, tk = blockIdx.y, p = p0 + tk;
    const float * kv = KVI + (size_t) tk * 1664;
    if (b < 18) {
        const bool isq = b < 16;
        const float x = isq ? Qf[(size_t) tk * 8192 + b * 512 + t] : kv[(b - 16) * 256 + t];
        const float ss = block_sum(x * x, sh);
        v[t] = x * rsqrtf(ss / 256.0f + 1e-6f) * (isq ? qn[t] : kn[t]);
        __syncthreads();
        rope64(v, p);
        __syncthreads();
        if (isq) {
            qr[(size_t) tk * 4096 + b * 256 + t] = v[t];
        } else {
            const int g = b - 16;
            const size_t row = kv_row(pt, p);
            if (kv8 > 0) {
                kv8_put((uint8_t *) Kc + (row * 2 + g) * KV8_ROW, t, v[t]);
                kv8_put((uint8_t *) Vc + (row * 2 + g) * KV8_ROW, t, kv[512 + g * 256 + t]);
            } else if (kv8 < 0) {
                const int m = -kv8;
                const float kx = v[t], vx = kv[512 + g * 256 + t];
                const float kq = kv_fake(kx, m), vq = kv_fake(vx, m);
                Kc[(row * 2 + g) * 256 + t] = __float2half(m & 1 ? kq : kx);
                Vc[(row * 2 + g) * 256 + t] = __float2half(m & 2 ? vq : vx);
            } else {
                Kc[(row * 2 + g) * 256 + t] = __float2half(v[t]);
                Vc[(row * 2 + g) * 256 + t] = __float2half(kv[512 + g * 256 + t]);
            }
        }
    } else {
        const int h = b - 18;
        const float x = t < 128 ? kv[1024 + h * 128 + t] : 0.0f;
        const float ss = block_sum(x * x, sh);
        if (t < 128) v[t] = x * rsqrtf(ss / 128.0f + 1e-6f) * iqn[t];
        __syncthreads();
        rope64(v, p);
        __syncthreads();
        if (t < 128) iqr[(size_t) tk * 512 + h * 128 + t] = v[t];
    }
}
__global__ void __launch_bounds__(128) k_pf_pool(const float * __restrict__ KVI, const float * __restrict__ kraw,
        const float * __restrict__ ikn, __half * __restrict__ pooled, int p0, const int * __restrict__ pt) {
    __shared__ float v[128], sh[32];
    const int j = p0 / 4 + blockIdx.x, t = threadIdx.x, p = 4 * j + 3;
    auto IK = [&](int q) { return q >= p0 ? KVI[(size_t) (q - p0) * 1664 + 1536 + t] : kraw[(q & 7) * 128 + t]; };
    const float m = (IK(p - 3) + IK(p - 2) + IK(p - 1) + IK(p)) * 0.25f;
    const float ss = block_sum(m * m, sh);
    v[t] = m * rsqrtf(ss / 128.0f + 1e-6f) * ikn[t];
    __syncthreads();
    rope64(v, p - 3);
    __syncthreads();
    pooled[kv_pool(pt, j) * 128 + t] = __float2half(v[t]);
}
void pf_qsa_prep(const float * Qf, const float * KVI, const float * qn, const float * kn, const float * iqn,
                 const float * ikn, float * qr, void * Kc, void * Vc, float * iqr, float * kraw, float * pooled, int p0,
                 int T, cudaStream_t st, const int * pt) {
    static const int kvsim = chert_env("KVSIM") ? -atoi(chert_env("KVSIM")) : 0;
    k_pf_qsa_prep<<<dim3(22, T), 256, 0, st>>>(Qf, KVI, qn, kn, iqn, qr, (__half *) Kc, (__half *) Vc, iqr, p0,
                                               g_kv8 ? g_kv8 : kvsim, pt);
    const int np = (p0 + T) / 4 - p0 / 4;
    if (np > 0) k_pf_pool<<<np, 128, 0, st>>>(KVI, kraw, ikn, (__half *) pooled, p0, pt);
    k_pf_ring<<<dim3(1, T < 8 ? T : 8), 128, 0, st>>>(kraw, 8, KVI + 1536, 1664, 128, p0, T);
}

// attention, sparse part: per token scores over its visible pools + histogram, then its selection (as the step)
static constexpr int SEL_BINS = 4096, SEL_SHIFT = 19, SEL_CAP = 4096, SEL_MAXP = 1024;
__global__ void __launch_bounds__(256) k_pf_score(const float * __restrict__ iqr, const __half * __restrict__ pooled,
        float * __restrict__ score, int sstride, unsigned * __restrict__ ghist, int p0, int top_pools,
        const int * __restrict__ pt) {
    __shared__ unsigned hist[SEL_BINS];
    const int tk = blockIdx.y, p = p0 + tk, nv = (p + 1) / 4;
    if (nv <= top_pools) return;
    iqr += (size_t) tk * 512; score += (size_t) tk * sstride; ghist += (size_t) tk * SEL_BINS;
    for (int i = threadIdx.x; i < SEL_BINS; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, sub = lane & 7;
    float q[4][16];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int k = 0; k < 16; ++k) q[h][k] = iqr[h * 128 + sub * 16 + k];
    const int gw = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, nw = gridDim.x * (blockDim.x / 32);
    for (int j0 = gw * 4; j0 < nv; j0 += nw * 4) {
        const int j = j0 + (lane >> 3);
        float d[4] = {0, 0, 0, 0};
        if (j < nv) {
            const uint4 * kp = (const uint4 *) (pooled + kv_pool(pt, j) * 128 + sub * 16);
            const uint4 r0 = kp[0], r1 = kp[1];
            const __half2 * k2a = (const __half2 *) &r0;
            const __half2 * k2b = (const __half2 *) &r1;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float2 f = __half22float2(m < 4 ? k2a[m] : k2b[m - 4]);
#pragma unroll
                for (int h = 0; h < 4; ++h) d[h] += q[h][2 * m] * f.x + q[h][2 * m + 1] * f.y;
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            d[h] += __shfl_xor_sync(0xffffffff, d[h], 4);
            d[h] += __shfl_xor_sync(0xffffffff, d[h], 2);
            d[h] += __shfl_xor_sync(0xffffffff, d[h], 1);
        }
        if (sub == 0 && j < nv) {
            const float sv = (fmaxf(d[0], 0) + fmaxf(d[1], 0) + fmaxf(d[2], 0) + fmaxf(d[3], 0)) * rsqrtf(128.0f);
            score[j] = sv;
            atomicAdd(&hist[__float_as_uint(sv) >> SEL_SHIFT], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < SEL_BINS; i += blockDim.x)
        if (hist[i]) atomicAdd(&ghist[i], hist[i]);
}
template <bool GLOBAL>
static __device__ void sel_refine(const float * __restrict__ score, int nv, const unsigned * cu, int nc,
        unsigned * hist, unsigned & s_prefix, unsigned & s_mask, unsigned & s_need, int shift_hi) {
    const int t = threadIdx.x, lane = t & 31;
    const int N = GLOBAL ? nv : nc;
    for (int shift = shift_hi; shift >= 0; shift -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        const unsigned pre = s_prefix, msk = s_mask;
        for (int j0 = 0; j0 < N; j0 += 1024) {
            const int j = j0 + t;
            unsigned bin = 0xffffffffu;
            if (j < N) {
                const unsigned u = GLOBAL ? __float_as_uint(score[j]) : cu[j];
                if ((u & msk) == pre) bin = (u >> shift) & 255u;
            }
            const unsigned m = __match_any_sync(0xffffffffu, bin);
            if (bin != 0xffffffffu && lane == __ffs(m) - 1) atomicAdd(&hist[bin], (unsigned) __popc(m));
        }
        __syncthreads();
        if (t < 32) {
            unsigned c[8], tot = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) { c[k] = hist[255 - (lane * 8 + k)]; tot += c[k]; }
            unsigned incl = tot;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const unsigned excl = incl - tot;
            const unsigned need = s_need;
            if (excl < need && need <= incl) {
                unsigned acc = excl;
                int bin = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (acc + c[k] >= need) { bin = 255 - (lane * 8 + k); break; }
                    acc += c[k];
                }
                s_need = need - acc;
                s_prefix = pre | ((unsigned) bin << shift);
                s_mask = msk | (255u << shift);
            }
        }
        __syncthreads();
        if (shift == 0) break;
        if (shift < 8) shift = 8;  // next round uses shift 0
    }
}

// per token (grid T, block 1024) as k_qsa_select: cells [T][cstride], ncells [T] (negative: dense over p+1)
__global__ void __launch_bounds__(1024) k_pf_select(const float * __restrict__ score_all, int sstride,
        int * __restrict__ cells_all, int cstride, int * __restrict__ ncells_all, unsigned * __restrict__ ghist_all,
        int p0, int top_pools) {
    __shared__ unsigned hist[256];
    __shared__ unsigned cu[SEL_CAP];
    __shared__ int cj[SEL_CAP];
    __shared__ unsigned wsum[32];
    __shared__ unsigned s_prefix, s_mask, s_need, s_cnt, s_eq, s_nc, s_B;
    __shared__ int s_sel[SEL_MAXP];       // the chosen pools, any order (cells get them in pool order)
    __shared__ unsigned s_wcnt[64];
    const int tk = blockIdx.x, p = p0 + tk;
    const float * score = score_all + (size_t) tk * sstride;
    int * cells = cells_all + (size_t) tk * cstride;
    unsigned * ghist = ghist_all + (size_t) tk * SEL_BINS;
    const int nv = (p + 1) / 4;
    const int ntail = (p + 1) % 4;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    if (nv <= top_pools) {
        if (t == 0) ncells_all[tk] = -(p + 1);
        return;
    }
    unsigned c[4], tot = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { c[k] = ghist[SEL_BINS - 1 - (t * 4 + k)]; tot += c[k]; }
    unsigned incl = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) wsum[w] = incl;
    if (t == 0) { s_cnt = 0; s_eq = 0; s_nc = 0; }
    __syncthreads();
    if (w == 0) {
        unsigned v = wsum[lane], x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        wsum[lane] = x - v;
    }
    __syncthreads();
    {
        const unsigned excl = wsum[w] + incl - tot;
        const unsigned need = (unsigned) top_pools;
        if (excl < need && need <= excl + tot) {
            unsigned acc = excl;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (acc + c[k] >= need) { s_B = SEL_BINS - 1 - (t * 4 + k); s_need = need - acc; break; }
                acc += c[k];
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) ghist[SEL_BINS - 1 - (t * 4 + k)] = 0;
    __syncthreads();
    const unsigned B = s_B;
    for (int j = t; j < nv; j += 1024) {
        const unsigned u = __float_as_uint(score[j]);
        const unsigned key = u >> SEL_SHIFT;
        if (key > B) {
            s_sel[atomicAdd(&s_cnt, 1u)] = j;
        } else if (key == B) {
            const unsigned ci = atomicAdd(&s_nc, 1u);
            if (ci < SEL_CAP) { cu[ci] = u; cj[ci] = j; }
        }
    }
    if (t == 0) { s_prefix = B << SEL_SHIFT; s_mask = 0xffffffffu << SEL_SHIFT; }
    __syncthreads();
    const int nc = (int) s_nc;
    const bool fits = nc <= SEL_CAP;
    if (fits) sel_refine<false>(score, nv, cu, nc, hist, s_prefix, s_mask, s_need, 11);
    else      sel_refine<true>(score, nv, cu, nc, hist, s_prefix, s_mask, s_need, 11);
    const unsigned thr = s_prefix, need_eq = s_need;
    sel_finish(score, nv, cu, cj, fits, nc, thr, need_eq, s_sel, &s_cnt, &s_eq, s_wcnt, cells);
    __syncthreads();
    if (t < ntail) cells[top_pools * 4 + t] = p - t;
    if (t == 0) ncells_all[tk] = top_pools * 4 + ntail;
}

// attention of one token and kv group over its cells, online softmax in chunks of 64: grid (T, 2), block 256.
// QK: 8 lanes per cell (32 dims each), 4 cells per warp step; PV: thread owns a dim pair, two cell streams.
static constexpr int PA_CH = 64;
__global__ void __launch_bounds__(256) k_pf_att(const float * __restrict__ qr_all, const __half * __restrict__ Kc,
        const __half * __restrict__ Vc, const int * __restrict__ cells_all, int cstride, const int * __restrict__ ncells_all,
        const float * __restrict__ Qf, float * __restrict__ out, const int * __restrict__ pt) {
    __shared__ float qs[8][264];
    __shared__ float sc[8][PA_CH];
    __shared__ int cidx[PA_CH];
    __shared__ float s_m[8], s_l[8], s_a[8];
    __shared__ float2 red[8][128];
    const int tk = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const float * qr = qr_all + (size_t) tk * 4096;
    const int * cells = cells_all + (size_t) tk * cstride;
    const int nc_raw = ncells_all[tk];
    const bool dense = nc_raw < 0;
    const int nc = dense ? -nc_raw : nc_raw;
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) qs[hh][t + (t >> 5)] = qr[(g * 8 + hh) * 256 + t];
    if (t < 8) { s_m[t] = -FLT_MAX; s_l[t] = 0.0f; }
    const int warp = t >> 5, lane = t & 31, sub = lane & 7;
    const int dp = t & 127, par = t >> 7;
    float2 acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) acc[hh] = make_float2(0.0f, 0.0f);
    for (int c0 = 0; c0 < nc; c0 += PA_CH) {
        const int n = min(PA_CH, nc - c0);
        __syncthreads();
        if (t < n) cidx[t] = (int) kv_row(pt, dense ? c0 + t : cells[c0 + t]);
        __syncthreads();
        for (int i0 = warp * 4; i0 < n; i0 += 32) {
            const int i = i0 + (lane >> 3);
            float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (i < n) {
                const uint4 * kp = (const uint4 *) (Kc + ((size_t) cidx[i] * 2 + g) * 256 + sub * 32);
#pragma unroll
                for (int v4 = 0; v4 < 4; ++v4) {
                    const uint4 kr = kp[v4];
                    const __half2 * k2 = (const __half2 *) &kr;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float2 f = __half22float2(k2[m]);
                        const int dd = sub * 33 + v4 * 8 + 2 * m;
#pragma unroll
                        for (int hh = 0; hh < 8; ++hh) d[hh] += qs[hh][dd] * f.x + qs[hh][dd + 1] * f.y;
                    }
                }
            }
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                d[hh] += __shfl_xor_sync(0xffffffff, d[hh], 4);
                d[hh] += __shfl_xor_sync(0xffffffff, d[hh], 2);
                d[hh] += __shfl_xor_sync(0xffffffff, d[hh], 1);
            }
            if (i < n) {
                float dv = d[0];
#pragma unroll
                for (int hh = 1; hh < 8; ++hh) if (sub == hh) dv = d[hh];
                sc[sub][i] = dv * (1.0f / 16.0f);
            }
        }
        __syncthreads();
        {   // online softmax per head: warp hh
            const int hh = warp;
            float m = -FLT_MAX;
            for (int i = lane; i < n; i += 32) m = fmaxf(m, sc[hh][i]);
            m = warp_max(m);
            const float mo = s_m[hh], mn = fmaxf(mo, m);
            float l = 0.0f;
            for (int i = lane; i < n; i += 32) {
                const float e = __expf(sc[hh][i] - mn);
                sc[hh][i] = e;
                l += e;
            }
            l = warp_sum(l);
            if (lane == 0) {
                const float al = mo == -FLT_MAX ? 0.0f : __expf(mo - mn);
                s_a[hh] = al;
                s_l[hh] = s_l[hh] * al + l;
                s_m[hh] = mn;
            }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) { acc[hh].x *= s_a[hh]; acc[hh].y *= s_a[hh]; }
#pragma unroll 4
        for (int i = par; i < n; i += 2) {
            const float2 vv = __half22float2(((const __half2 *) (Vc + ((size_t) cidx[i] * 2 + g) * 256))[dp]);
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                const float p = sc[hh][i];
                acc[hh].x += p * vv.x;
                acc[hh].y += p * vv.y;
            }
        }
    }
    __syncthreads();
    if (par) {
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) red[hh][dp] = acc[hh];
    }
    __syncthreads();
    if (!par) {
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const int h = g * 8 + hh;
            const float2 o2 = red[hh][dp];
            const float il = 1.0f / s_l[hh];
            const float2 gq = *(const float2 *) (Qf + (size_t) tk * 8192 + h * 512 + 256 + 2 * dp);
            float2 o = make_float2((acc[hh].x + o2.x) * il * sigm(gq.x), (acc[hh].y + o2.y) * il * sigm(gq.y));
            *(float2 *) (out + (size_t) tk * 4096 + h * 256 + 2 * dp) = o;
        }
    }
}
__global__ void k_pf_quant_rows(const float * __restrict__ x, int cols, block_q8_1 * __restrict__ q) {
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c < cols) warp_q8_1(x[(size_t) r * cols + c], q + (size_t) r * (cols / 32) + c / 32);
}
__global__ void k_pf_quant_rows_s(const float * __restrict__ x, int cols, Q8S q) {
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c < cols) warp_q8s(x[(size_t) r * cols + c], q.q + (size_t) r * cols + (c & ~31), q.d + (size_t) r * (cols / 32) + c / 32);
}
void pf_quant_rows_s(const float * x, int n, int cols, Q8S q, cudaStream_t st) {
    k_pf_quant_rows_s<<<dim3((cols + 255) / 256, n), 256, 0, st>>>(x, cols, q);
}
void pf_quant_rows(const float * x, int n, int cols, void * q, cudaStream_t st) {
    k_pf_quant_rows<<<dim3((cols + 255) / 256, n), 256, 0, st>>>(x, cols, (block_q8_1 *) q);
}
// ---- tiled prompt attention (tensor cores)
// Per tile of 8 consecutive query tokens: the union of the key pools they may see, each with an 8-bit mask of the
// tokens that see it. Dense tokens see pools 0..p/4; sparse ones their selected pools and the partial pool at p.
// Grid ntiles, block 256. Entries ascending: pool << 8 | mask.
__global__ void __launch_bounds__(256) k_pf_union(const int * __restrict__ cells_all, int cstride,
        const int * __restrict__ ncells_all, int top_pools, int p0, int T, int * __restrict__ ulist, int ucap,
        int * __restrict__ ucnt, uint8_t * __restrict__ umask_all, int umask_stride) {
    __shared__ int wsum[8];
    __shared__ int s_base;
    const int tile = blockIdx.x, t0 = tile * PF_FA_BQ, nt = min(PF_FA_BQ, T - t0), tid = threadIdx.x;
    uint8_t * umask = umask_all + (size_t) tile * umask_stride;
    unsigned * um32 = (unsigned *) umask;
    auto mark = [&](int pool, int tl) { atomicOr(&um32[pool >> 2], 1u << (8 * (pool & 3) + tl)); };
    for (int tl = 0; tl < nt; ++tl) {
        const int tk = t0 + tl, p = p0 + tk, nc = ncells_all[tk];
        if (nc < 0) {
            for (int j = tid; j <= p / 4; j += 256) mark(j, tl);
        } else {
            const int * cells = cells_all + (size_t) tk * cstride;
            for (int i = tid; i < top_pools; i += 256) mark(cells[4 * i] >> 2, tl);
            if (tid == 0 && (p + 1) % 4) mark((p + 1) / 4, tl);
        }
    }
    __syncthreads();
    const int pmax = p0 + t0 + nt - 1, nw = pmax / 4 / 4 + 1;  // words covering pools 0..pmax/4
    int * out = ulist + (size_t) tile * ucap;
    if (tid == 0) s_base = 0;
    __syncthreads();
    const int lane = tid & 31, warp = tid >> 5;
    for (int w0 = 0; w0 < nw; w0 += 256) {
        const int w = w0 + tid;
        unsigned v = 0;
        if (w < nw) { v = um32[w]; if (v) um32[w] = 0; }
        int c = ((v & 0xffu) != 0) + ((v & 0xff00u) != 0) + ((v & 0xff0000u) != 0) + ((v >> 24) != 0);
        int incl = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += y;
        }
        if (lane == 31) wsum[warp] = incl;
        __syncthreads();
        int before = s_base;
        for (int k = 0; k < warp; ++k) before += wsum[k];
        int pos = before + incl - c;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned m = (v >> (8 * b)) & 0xffu;
            if (m) out[pos++] = ((4 * w + b) << 8) | (int) m;
        }
        __syncthreads();
        if (tid == 0) { int tot = 0; for (int k = 0; k < 8; ++k) tot += wsum[k]; s_base += tot; }
        __syncthreads();
    }
    if (tid == 0) ucnt[tile] = s_base;
}

static __device__ __forceinline__ void mma16816h(float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
static __device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t *) &h;
}
// grid (ntiles, 2 kv groups), block 256 = 8 warps: warp w = rows 16·(w&3).. (tokens 2(w&3), +1; row g = head g),
// output dims 128·(w>>2)... Each warp computes the scores of its 16 rows over all 32 keys of a step (full 256 dims,
// Q in registers), so the softmax is warp-local and P feeds the PV mma straight from registers.
static constexpr int FA_KS = 32, FA_LD = 256 + 8;
#define NEG_INF __int_as_float(0xff800000)
template <bool KV8>
__global__ void __launch_bounds__(256, 1) k_pf_fa(const float * __restrict__ qr_all, const __half * __restrict__ Kc,
        const __half * __restrict__ Vc, const int * __restrict__ ulist, int ucap, const int * __restrict__ ucnt,
        const float * __restrict__ Qf, float * __restrict__ out, int p0, int T, const int * __restrict__ pt) {
    __shared__ __align__(16) __half Ks[FA_KS * FA_LD];
    __shared__ __align__(16) __half Vs[FA_KS * FA_LD];
    __shared__ int kpos[FA_KS];
    __shared__ int kmsk[FA_KS];
    const int tile = blockIdx.x, grp = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int t0 = tile * PF_FA_BQ, nt = min(PF_FA_BQ, T - t0);
    const int rg = warp & 3, dh = warp >> 2, g = lane >> 2, tq = lane & 3;
    const int tl0 = 2 * rg, tl1 = tl0 + 1;          // tokens of rows g and g + 8
    const int pA = p0 + t0 + tl0, pB = pA + 1;      // their positions
    const int pmax = p0 + t0 + nt - 1;
    const int head = grp * 8 + g;
    // Q fragments (×1/16), rows g (token tl0) and g + 8 (token tl1), dims ks·8 + 2tq
    uint32_t qa[32][2];
    {
        const float * qA = qr_all + (size_t) (t0 + tl0) * 4096 + head * 256;
        const float * qB = qr_all + (size_t) (t0 + tl1) * 4096 + head * 256;
        const bool vA = tl0 < nt, vB = tl1 < nt;
#pragma unroll
        for (int ks = 0; ks < 32; ++ks) {
            const int d = ks * 8 + 2 * tq;
            const float2 a = vA ? *(const float2 *) (qA + d) : make_float2(0.0f, 0.0f);
            const float2 b = vB ? *(const float2 *) (qB + d) : make_float2(0.0f, 0.0f);
            qa[ks][0] = pack_h2(a.x * 0.0625f, a.y * 0.0625f);
            qa[ks][1] = pack_h2(b.x * 0.0625f, b.y * 0.0625f);
        }
    }
    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float mA = NEG_INF, mB = NEG_INF, lA = 0.0f, lB = 0.0f;
    const int cnt = ucnt[tile];
    const int * list = ulist + (size_t) tile * ucap;
    for (int c0 = 0; c0 < cnt; c0 += FA_KS / 4) {
        __syncthreads();
        {   // 32 keys = 8 pools; thread: key tid/8, 32 dims of K and of V
            const int kk = tid >> 3, part = tid & 7, ci = c0 + (kk >> 2);
            int pos = -1, msk = 0;
            if (ci < cnt) {
                const int e = list[ci];
                pos = 4 * (e >> 8) + (kk & 3);
                msk = e & 0xff;
                if (pos > pmax) { pos = -1; msk = 0; }
            }
            uint4 * kd = (uint4 *) (Ks + kk * FA_LD + part * 32);
            uint4 * vd = (uint4 *) (Vs + kk * FA_LD + part * 32);
            if (pos >= 0 && KV8) {
                const size_t row = kv_row(pt, pos);
                const uint8_t * kr = (const uint8_t *) Kc + (row * 2 + grp) * KV8_ROW;
                const uint8_t * vr = (const uint8_t *) Vc + (row * 2 + grp) * KV8_ROW;
                const uint4 * ks4 = (const uint4 *) (kr + part * 32);
                const uint4 * vs4 = (const uint4 *) (vr + part * 32);
                const uint4 k0 = ks4[0], k1 = ks4[1], v0 = vs4[0], v1 = vs4[1];
                const float sk = kv8_scale(kr, part), sv = kv8_scale(vr, part);
                kv8_cvt16(k0, sk, kd[0], kd[1]);
                kv8_cvt16(k1, sk, kd[2], kd[3]);
                kv8_cvt16(v0, sv, vd[0], vd[1]);
                kv8_cvt16(v1, sv, vd[2], vd[3]);
            } else if (pos >= 0) {
                const size_t row = kv_row(pt, pos);
                const uint4 * ksrc = (const uint4 *) (Kc + (row * 2 + grp) * 256 + part * 32);
                const uint4 * vsrc = (const uint4 *) (Vc + (row * 2 + grp) * 256 + part * 32);
#pragma unroll
                for (int q = 0; q < 4; ++q) { kd[q] = ksrc[q]; vd[q] = vsrc[q]; }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) { kd[q] = make_uint4(0, 0, 0, 0); vd[q] = make_uint4(0, 0, 0, 0); }
            }
            if (part == 0) { kpos[kk] = pos; kmsk[kk] = msk; }
        }
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 32; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t b0 = *(const uint32_t *) (Ks + (j * 8 + g) * FA_LD + ks * 8 + 2 * tq);
                mma16816h(sc[j], qa[ks][0], qa[ks][1], b0);
            }
        }
        // mask: c0,c1 = row g (token tl0), keys 8j+2tq, +1; c2,c3 = row g+8 (token tl1)
        float rmA = NEG_INF, rmB = NEG_INF;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = j * 8 + 2 * tq + q, kp = kpos[k], km = kmsk[k];
                const bool okA = ((km >> tl0) & 1) && kp <= pA;
                const bool okB = ((km >> tl1) & 1) && kp <= pB;
                sc[j][q] = okA ? sc[j][q] : NEG_INF;
                sc[j][2 + q] = okB ? sc[j][2 + q] : NEG_INF;
                rmA = fmaxf(rmA, sc[j][q]);
                rmB = fmaxf(rmB, sc[j][2 + q]);
            }
        rmA = fmaxf(rmA, __shfl_xor_sync(0xffffffffu, rmA, 1));
        rmA = fmaxf(rmA, __shfl_xor_sync(0xffffffffu, rmA, 2));
        rmB = fmaxf(rmB, __shfl_xor_sync(0xffffffffu, rmB, 1));
        rmB = fmaxf(rmB, __shfl_xor_sync(0xffffffffu, rmB, 2));
        const float nmA = fmaxf(mA, rmA), nmB = fmaxf(mB, rmB);
        const float bA = nmA == NEG_INF ? 0.0f : nmA, bB = nmB == NEG_INF ? 0.0f : nmB;
        const float aA = __expf(mA - bA), aB = __expf(mB - bB);   // 0 while m was -inf
        mA = nmA; mB = nmB;
        lA *= aA; lB *= aB;
#pragma unroll
        for (int n = 0; n < 16; ++n) { o[n][0] *= aA; o[n][1] *= aA; o[n][2] *= aB; o[n][3] *= aB; }
        uint32_t pa[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float e0 = __expf(sc[j][0] - bA), e1 = __expf(sc[j][1] - bA);
            const float e2 = __expf(sc[j][2] - bB), e3 = __expf(sc[j][3] - bB);
            lA += e0 + e1;
            lB += e2 + e3;
            pa[j][0] = pack_h2(e0, e1);
            pa[j][1] = pack_h2(e2, e3);
        }
        // O[16 rows][dims dh·128 + 8n + ..] += P[16][32] · V[32][..]; V fragments by ldmatrix.trans
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b[4];
                const __half * vp = Vs + (j * 8 + (lane & 7)) * FA_LD + dh * 128 + (nb * 4 + (lane >> 3)) * 8;
                const unsigned sa = (unsigned) __cvta_generic_to_shared(vp);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(sa));
#pragma unroll
                for (int q = 0; q < 4; ++q) mma16816h(o[nb * 4 + q], pa[j][0], pa[j][1], b[q]);
            }
        }
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const float iA = 1.0f / lA, iB = 1.0f / lB;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int d = dh * 128 + n * 8 + 2 * tq;
        if (tl0 < nt) {
            const int tk = t0 + tl0;
            const float2 gq = *(const float2 *) (Qf + (size_t) tk * 8192 + head * 512 + 256 + d);
            *(float2 *) (out + (size_t) tk * 4096 + head * 256 + d) =
                make_float2(o[n][0] * iA * sigm(gq.x), o[n][1] * iA * sigm(gq.y));
        }
        if (tl1 < nt) {
            const int tk = t0 + tl1;
            const float2 gq = *(const float2 *) (Qf + (size_t) tk * 8192 + head * 512 + 256 + d);
            *(float2 *) (out + (size_t) tk * 4096 + head * 256 + d) =
                make_float2(o[n][2] * iB * sigm(gq.x), o[n][3] * iB * sigm(gq.y));
        }
    }
}

void pf_attn(const PfAttn & a, int p0, int T, cudaStream_t st) {
    const int cstride = 4 * a.top_pools + 4;
    for (int s0 = 0; s0 < T; s0 += a.score_sub) {   // sub-batches: the score rows are reused
        const int n = min(a.score_sub, T - s0);
        if ((p0 + s0 + n) / 4 > a.top_pools)  // some token sees more pools than it keeps: score + select
            k_pf_score<<<dim3(16, n), 256, 0, st>>>(a.iqr + (size_t) s0 * 512, (const __half *) a.pooled, a.score,
                                                   a.score_stride, a.hist, p0 + s0, a.top_pools, a.pt);
        k_pf_select<<<n, 1024, 0, st>>>(a.score, a.score_stride, a.cells + (size_t) s0 * cstride, cstride, a.ncells + s0,
                                        a.hist, p0 + s0, a.top_pools);
    }
    static const bool old_att = chert_env("PF_OLDATT") != nullptr;
    if ((old_att || !a.ulist) && !g_kv8) {   // the per-token kernel reads f16 rows only
        k_pf_att<<<dim3(T, 2), 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.cells, cstride,
                                             a.ncells, a.Qf, a.out, a.pt);
    } else {
        const int ntiles = (T + PF_FA_BQ - 1) / PF_FA_BQ, ucap = PF_FA_BQ * (a.top_pools + 1);
        k_pf_union<<<ntiles, 256, 0, st>>>(a.cells, cstride, a.ncells, a.top_pools, p0, T, a.ulist, ucap, a.ucnt, a.umask,
                                           a.umask_stride);
        if (g_kv8) k_pf_fa<true><<<dim3(ntiles, 2), 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc,
                                                                 a.ulist, ucap, a.ucnt, a.Qf, a.out, p0, T, a.pt);
        else k_pf_fa<false><<<dim3(ntiles, 2), 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.ulist,
                                                            ucap, a.ucnt, a.Qf, a.out, p0, T, a.pt);
    }
    pf_quant_rows_s(a.out, T, 4096, a.oq, st);
}

// prompt scoring: out = {log p(tgt), argmax (int bits), log p(argmax)} of one row of logits
__global__ void __launch_bounds__(1024) k_pf_nll(const float * __restrict__ lg, int n, int tgt, float * __restrict__ out) {
    __shared__ float sm[32], ss[32];
    __shared__ int si[32];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float m = -FLT_MAX;
    int mi = 0;
    for (int i = t; i < n; i += 1024) if (lg[i] > m) { m = lg[i]; mi = i; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
    }
    if (lane == 0) { sm[w] = m; si[w] = mi; }
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < 32; ++i) if (sm[i] > sm[0] || (sm[i] == sm[0] && si[i] < si[0])) { sm[0] = sm[i]; si[0] = si[i]; }
    }
    __syncthreads();
    const float M = sm[0];
    float s = 0.0f;
    for (int i = t; i < n; i += 1024) s += __expf(lg[i] - M);
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) ss[w] = s;
    __syncthreads();
    if (t == 0) {
        float S = 0.0f;
        for (int i = 0; i < 32; ++i) S += ss[i];
        const float lse = M + logf(S);
        out[0] = lg[tgt] - lse;
        out[1] = __int_as_float(si[0]);
        out[2] = M - lse;
    }
}
void pf_nll(const float * logits, int n, int tgt, float * out, cudaStream_t st) {
    k_pf_nll<<<1, 1024, 0, st>>>(logits, n, tgt, out);
}

// router top-k for T tokens: one warp each (as topk_warp)
__global__ void k_pf_topk(const float * __restrict__ logits_all, int * __restrict__ ids_all, float * __restrict__ w_all,
        int T) {
    const int tk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (tk >= T) return;
    const float * logits = logits_all + (size_t) tk * 257;
    int * ids = ids_all + tk * 8;
    float * w = w_all + tk * 9;
    const int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = logits[lane * 8 + j];
    float m = v[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) m = fmaxf(m, v[j]);
    m = warp_max(m);
    float z = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = expf(v[j] - m); z += v[j]; }
    z = warp_sum(z);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] /= z;
    float sel_sum = 0.0f, my_w = 0.0f;
    int my_id = 0;
    for (int k = 0; k < 8; ++k) {
        float bv = -1.0f;
        int bi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) if (v[j] > bv) { bv = v[j]; bi = lane * 8 + j; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffff, bv, o);
            const int i2 = __shfl_xor_sync(0xffffffff, bi, o);
            if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
        }
        if ((bi >> 3) == lane) {
#pragma unroll
            for (int j = 0; j < 8; ++j) if ((bi & 7) == j) v[j] = -1.0f;
        }
        if (lane == k) { my_w = bv; my_id = bi; }
        sel_sum += bv;
    }
    sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
    if (lane < 8) { ids[lane] = my_id; w[lane] = my_w / sel_sum; }
    if (lane == 8) w[8] = sigm(logits[256]);
}
void pf_router_topk(const float * logits, int * ids, float * w, int T, cudaStream_t st) {
    k_pf_topk<<<(T + 3) / 4, 128, 0, st>>>(logits, ids, w, T);
}

// rows of [gate 512 | up 512] -> q8_1 of silu(gate)·up, 16 blocks a row
__global__ void __launch_bounds__(512) k_pf_swiglu_q(const float * __restrict__ gu, Q8S hq) {
    const int r = blockIdx.x, t = threadIdx.x;
    const float g = gu[(size_t) r * 1024 + t], u = gu[(size_t) r * 1024 + 512 + t];
    warp_q8s(silu_f(g) * u, hq.q + (size_t) r * 512 + (t & ~31), hq.d + (size_t) r * 16 + (t >> 5));
}
void pf_swiglu_q(const float * gu, int n, Q8S hq, cudaStream_t st) {
    if (n > 0) k_pf_swiglu_q<<<n, 512, 0, st>>>(gu, hq);
}
