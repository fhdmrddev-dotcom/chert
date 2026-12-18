#include <type_traits>
#include "env.h"
// Chert decode kernels for Qwen4-35B-A3B on sm_75. See ARCH.md for the math.
// Quantised dot products come from ggml's vecdotq.cuh (MIT, vendored unchanged).
#include "kernels.h"
#include "kv8.cuh"
#include "qsa_sel.cuh"
#include "kvpage.cuh"
int g_kv8 = 1;

#include "../vendor/ggml/vecdotq.cuh"

#include <algorithm>
#include <cstdlib>
#include <cfloat>
#include <cstdio>

// ------------------------------------------------------------------ helpers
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
// sum over all threads of the block (blockDim.x multiple of 32, <= 1024); sh needs 32 floats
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

// quantise the 32 values held by one full warp (lane i holds element i) into one q8_1 block
static __device__ __forceinline__ void warp_q8_1(float v, block_q8_1 * dst) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    dst->qs[threadIdx.x & 31] = q;
    if ((threadIdx.x & 31) == 0) dst->ds = make_half2(__float2half(d), __float2half(sum));
}

// NeoX rope on dims [0, 64) of a vector in shared memory, threads 0..31 do one pair each (ggml float math)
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

// ------------------------------------------------------------------ quantised GEMV (q8_1 activations)
template <int T> struct QTr;
#define QTR(T, QK, QI, VDR, FN)                                                                         \
    template <> struct QTr<T> {                                                                         \
        static constexpr int qk = QK, qi = QI, vdr = VDR;                                               \
        static __device__ __forceinline__ float dot(const void * vx, const block_q8_1 * y, int kbx, int iqs) { \
            return FN(vx, y, kbx, iqs);                                                                 \
        }                                                                                               \
    };
QTR(T_Q4_0, QK4_0, QI4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1)
QTR(T_Q5_0, QK5_0, QI5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1)
QTR(T_Q8_0, QK8_0, QI8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1)
QTR(T_Q2_K, QK_K, QI2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1)
QTR(T_Q3_K, QK_K, QI3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1)
QTR(T_Q4_K, QK_K, QI4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1)
QTR(T_Q5_K, QK_K, QI5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1)
QTR(T_Q6_K, QK_K, QI6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1)
QTR(T_IQ2_XXS, QK_K, QI2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1)
QTR(T_IQ2_XS, QK_K, QI2_XS, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1)
QTR(T_IQ2_S, QK_K, QI2_S, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1)
QTR(T_IQ3_XXS, QK_K, QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1)
QTR(T_IQ3_S, QK_K, QI3_S, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1)
QTR(T_IQ1_S, QK_K, QI1_S, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1)
QTR(T_IQ1_M, QK_K, QI1_M, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1)
QTR(T_IQ4_NL, QK4_NL, QI4_NL, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1)
QTR(T_IQ4_XS, QK_K, QI4_XS, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1)

// Several activation columns against one weight block: the block is loaded and decoded once, then each column gets
// exactly the arithmetic of the single-column vec_dot (same integer sums, same float expression), so the result
// for a token does not depend on how many tokens share the launch.
template <int T> struct QTrN {
    template <int NC> static __device__ __forceinline__ void dot(const void * vx, const block_q8_1 * y, int x_col,
                                                                 int kbx, int iqs, int nc, float * sa) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            sa[c] += QTr<T>::dot(vx, y + c * x_col, kbx, iqs);
        }
    }
};
template <> struct QTrN<T_IQ4_XS> {
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, const block_q8_1 * y, int x_col,
                                                                 int kbx, int iqs, int nc, float * sa) {
        const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;
        int2 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        const int ls = ((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4);
        const float dw = __half2float(bq4->d);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            const block_q8_1 * yb = y + c * x_col + iqs/4;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = ggml_cuda_dp4a(v[j].x, get_int_b4(yb->qs, j + 0), sumi);
                sumi = ggml_cuda_dp4a(v[j].y, get_int_b4(yb->qs, j + 4), sumi);
            }
            sumi *= ls - 32;
            const float d = dw * __low2float(yb->ds);
            sa[c] += d * sumi;
        }
    }
};
// K-quant scale/min unpack shared by Q4_K and Q5_K (as in vec_dot_q4_K_q8_1)
static __device__ __forceinline__ void kq_scales(const uint8_t * scales8, int bq8_offset, uint16_t * aux) {
    const uint16_t * scales = (const uint16_t *) scales8;
    const int j  = bq8_offset/2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
template <> struct QTrN<T_Q4_K> {
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, const block_q8_1 * y, int x_col,
                                                                 int kbx, int iqs, int nc, float * sa) {
        const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;
        const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
        const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        int v[2] = {q4[0], q4[4]};
        uint16_t aux[2];
        kq_scales(bq4_K->scales, bq8_offset, aux);
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        const half2 dm = bq4_K->dm;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            int u[2*QR4_K];
            float d8[QR4_K];
#pragma unroll
            for (int i = 0; i < QR4_K; ++i) {
                const block_q8_1 * bq8i = y + c * x_col + bq8_offset + i;
                d8[i] = __low2float(bq8i->ds);
                const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
                u[2*i+0] = q8[0];
                u[2*i+1] = q8[4];
            }
            sa[c] += vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, dm, d8);
        }
    }
};
template <> struct QTrN<T_Q5_K> {
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, const block_q8_1 * y, int x_col,
                                                                 int kbx, int iqs, int nc, float * sa) {
        const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;
        const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
        const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));
        int vl[2] = {ql[0], ql[4]};
        int vh[2] = {qh[0] >> bq8_offset, qh[4] >> bq8_offset};
        uint16_t aux[2];
        kq_scales(bq5_K->scales, bq8_offset, aux);
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        const half2 dm = bq5_K->dm;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            int u[2*QR5_K];
            float d8[QR5_K];
#pragma unroll
            for (int i = 0; i < QR5_K; ++i) {
                const block_q8_1 * bq8i = y + c * x_col + bq8_offset + i;
                d8[i] = __low2float(bq8i->ds);
                const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
                u[2*i+0] = q8[0];
                u[2*i+1] = q8[4];
            }
            sa[c] += vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, dm, d8);
        }
    }
};
template <> struct QTrN<T_Q6_K> {
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, const block_q8_1 * y, int x_col,
                                                                 int kbx, int iqs, int nc, float * sa) {
        const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
        const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
        const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
        int vl[VDR_Q6_K_Q8_1_MMVQ];
        int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            vl[j] = get_int_b2(bq6_K->ql, iqs + j);
            vh[j] = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
        }
        const int8_t * scales = bq6_K->scales + scale_offset;
        const float d = bq6_K->d;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            const block_q8_1 * yc = y + c * x_col;
            int u[VDR_Q6_K_Q8_1_MMVQ*QR6_K];
            float d8[QR6_K];
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
                for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j)
                    u[VDR_Q6_K_Q8_1_MMVQ*i + j] = get_int_b4(yc[bq8_offset + 2*i].qs, iqs % QI8_1 + j);
                d8[i] = __low2float(yc[bq8_offset + 2*i].ds);
            }
            sa[c] += vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, d, d8);
        }
    }
};
template <> struct QTrN<T_Q8_0> {
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, const block_q8_1 * y, int x_col,
                                                                 int kbx, int iqs, int nc, float * sa) {
        const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
        int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) v[i] = get_int_b2(bq8_0->qs, iqs + i);
        const float dw = bq8_0->d;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            const block_q8_1 * yc = y + c * x_col;
            int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
            for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) u[i] = get_int_b4(yc->qs, iqs + i);
            sa[c] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, dw, __low2half(yc->ds));
        }
    }
};

// y[slot][row] = W[mat(slot)][row] . x[slot]      (DUAL: silu(Wa.x) * (Wb.x))
// TPR threads per row (16..128), blockDim.x = 128.  grid = (ceil(nrows / rows_per_block), n_slots)
// NC > 1: nc (<= NC) activation columns share each weight read; every column is summed in the same order as NC = 1
template <int T, int TPR, bool DUAL, int NC>
__global__ void __launch_bounds__(128) k_gemv_q(const uint8_t * __restrict__ Wa, const uint8_t * __restrict__ Wb,
        size_t row_bytes, size_t mat_stride, const int * __restrict__ ids, int ncols, int nrows,
        const block_q8_1 * __restrict__ x, int x_slot_blocks, float * __restrict__ y, int y_slot_stride,
        const __nv_bfloat16 * __restrict__ tail, int main_blocks, int tail_rows, const float * __restrict__ tail_x,
        float * __restrict__ tail_y, int nc, int x_col, int y_col, int tx_col, int ty_col) {
    constexpr int qk = QTr<T>::qk, qi = QTr<T>::qi, vdr = QTr<T>::vdr;
    constexpr int tpb = qi / vdr;            // threads per quant block
    static_assert(TPR >= tpb, "TPR too small");
    constexpr int bpi = TPR / tpb;           // quant blocks per iteration
    constexpr int rpb = 128 / TPR;
    if (tail != nullptr && (int) blockIdx.x >= main_blocks) {  // BF16 rows riding on this launch, warp per row
        const int r = ((int) blockIdx.x - main_blocks) * 4 + (threadIdx.x >> 5);
        const int ln = threadIdx.x & 31;
        if (r < tail_rows) {
            const uint4 * wr = (const uint4 *) (tail + (size_t) r * ncols);
            float sacc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) sacc[c] = 0.0f;
            for (int i = ln; i < ncols / 8; i += 32) {
                const uint4 w = wr[i];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c >= nc) break;
                    const float4 x0 = ((const float4 *) (tail_x + c * tx_col))[2 * i];
                    const float4 x1 = ((const float4 *) (tail_x + c * tx_col))[2 * i + 1];
                    sacc[c] += __uint_as_float(w.x << 16) * x0.x + __uint_as_float(w.x & 0xffff0000u) * x0.y;
                    sacc[c] += __uint_as_float(w.y << 16) * x0.z + __uint_as_float(w.y & 0xffff0000u) * x0.w;
                    sacc[c] += __uint_as_float(w.z << 16) * x1.x + __uint_as_float(w.z & 0xffff0000u) * x1.y;
                    sacc[c] += __uint_as_float(w.w << 16) * x1.z + __uint_as_float(w.w & 0xffff0000u) * x1.w;
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c >= nc) break;
                const float v = warp_sum(sacc[c]);
                if (ln == 0) tail_y[c * ty_col + r] = v;
            }
        }
        return;
    }
    const int lane = threadIdx.x % TPR;
    const int row = blockIdx.x * rpb + threadIdx.x / TPR;
    const int slot = blockIdx.y;
    const int mat = ids ? ids[slot] : 0;
    const size_t off = (size_t) mat * mat_stride + (size_t) row * row_bytes;
    const block_q8_1 * xs = x + (size_t) slot * x_slot_blocks;
    const int bpr = ncols / qk;
    float sa[NC], sb = 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) sa[c] = 0.0f;
    if (row < nrows) {
        for (int kbx = lane / tpb; kbx < bpr; kbx += bpi) {
            const int kqs = vdr * (lane % tpb);
            const block_q8_1 * xb = xs + kbx * (qk / QK8_1);
            if (NC == 1) sa[0] += QTr<T>::dot(Wa + off, xb, kbx, kqs);
            else         QTrN<T>::template dot<NC>(Wa + off, xb, x_col, kbx, kqs, nc, sa);
            if (DUAL) sb += QTr<T>::dot(Wb + off, xb, kbx, kqs);
        }
    }
    if (TPR <= 32) {
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) {
#pragma unroll
            for (int c = 0; c < NC; ++c) sa[c] += __shfl_xor_sync(0xffffffff, sa[c], o, TPR);
            if (DUAL) sb += __shfl_xor_sync(0xffffffff, sb, o, TPR);
        }
    } else {
        __shared__ float red[NC + 1][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) sa[c] = warp_sum(sa[c]);
        if (DUAL) sb = warp_sum(sb);
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) red[c][w] = sa[c];
            red[NC][w] = sb;
        }
        __syncthreads();
        if (lane == 0) {
            const int w0 = threadIdx.x >> 5;
#pragma unroll
            for (int c = 0; c < NC; ++c) sa[c] = 0.0f;
            sb = 0.0f;
#pragma unroll
            for (int k = 0; k < TPR / 32; ++k) {
#pragma unroll
                for (int c = 0; c < NC; ++c) sa[c] += red[c][w0 + k];
                sb += red[NC][w0 + k];
            }
        }
    }
    if (lane == 0 && row < nrows) {
        if (DUAL) y[(size_t) slot * y_slot_stride + row] = silu_f(sa[0]) * sb;
        else {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < nc) y[(size_t) slot * y_slot_stride + c * y_col + row] = sa[c];
        }
    }
}

// ---- dense column kernel: a lane always reads the same activation positions, so it keeps them (all columns) in
// registers and a group of TPR lanes walks R rows; only the weights stream. The sum of a row is the same for any
// nc (lane: its blocks in order; then xor-shuffle over the warp; then the group's warps in order), so a token's
// result does not depend on how many tokens share the launch.
// QX<T>: X = one column's activation values for one (kbx, iqs); load() reads them, dot() decodes the weight block
// once and adds each column's product with the same arithmetic as the single-column vec_dot.
static int g_dense = chert_env("DENSE") ? atoi(chert_env("DENSE")) : 1;  // 0: old column kernel
template <int T> struct QX;
template <> struct QX<T_Q4_K> {
    struct X { int u[2 * QR4_K]; float d8[QR4_K]; };
    static __device__ __forceinline__ void load(X & x, const block_q8_1 * y, int iqs) {
        const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1 * bq8i = y + bq8_offset + i;
            x.d8[i] = __low2float(bq8i->ds);
            const int * q8 = (const int *) bq8i->qs + ((iqs/2)%4);
            x.u[2*i+0] = q8[0];
            x.u[2*i+1] = q8[4];
        }
    }
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, int kbx, int iqs, const X * x, float * sa) {
        const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;
        const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
        const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        int v[2] = {q4[0], q4[4]};
        uint16_t aux[2];
        kq_scales(bq4_K->scales, bq8_offset, aux);
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        const half2 dm = bq4_K->dm;
#pragma unroll
        for (int c = 0; c < NC; ++c) sa[c] += vec_dot_q4_K_q8_1_impl_vmmq(v, x[c].u, sc, m, dm, x[c].d8);
    }
};
template <> struct QX<T_Q5_K> {
    using X = QX<T_Q4_K>::X;  // same activation footprint (QR5_K == QR4_K)
    static __device__ __forceinline__ void load(X & x, const block_q8_1 * y, int iqs) { QX<T_Q4_K>::load(x, y, iqs); }
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, int kbx, int iqs, const X * x, float * sa) {
        const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;
        const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
        const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));
        int vl[2] = {ql[0], ql[4]};
        int vh[2] = {qh[0] >> bq8_offset, qh[4] >> bq8_offset};
        uint16_t aux[2];
        kq_scales(bq5_K->scales, bq8_offset, aux);
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        const half2 dm = bq5_K->dm;
#pragma unroll
        for (int c = 0; c < NC; ++c) sa[c] += vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, x[c].u, sc, m, dm, x[c].d8);
    }
};
template <> struct QX<T_Q6_K> {
    struct X { int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K]; float d8[QR6_K]; };
    static __device__ __forceinline__ void load(X & x, const block_q8_1 * y, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
            for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j)
                x.u[VDR_Q6_K_Q8_1_MMVQ*i + j] = get_int_b4(y[bq8_offset + 2*i].qs, iqs % QI8_1 + j);
            x.d8[i] = __low2float(y[bq8_offset + 2*i].ds);
        }
    }
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, int kbx, int iqs, const X * x, float * sa) {
        const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
        const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
        const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
        int vl[VDR_Q6_K_Q8_1_MMVQ], vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            vl[j] = get_int_b2(bq6_K->ql, iqs + j);
            vh[j] = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
        }
        const int8_t * scales = bq6_K->scales + scale_offset;
        const float d = bq6_K->d;
#pragma unroll
        for (int c = 0; c < NC; ++c) sa[c] += vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, x[c].u, scales, d, x[c].d8);
    }
};
template <> struct QX<T_IQ4_XS> {
    struct X { int u[8]; float d8; };
    static __device__ __forceinline__ void load(X & x, const block_q8_1 * y, int iqs) {
        const block_q8_1 * yb = y + iqs/4;
#pragma unroll
        for (int j = 0; j < 4; ++j) { x.u[j] = get_int_b4(yb->qs, j); x.u[j + 4] = get_int_b4(yb->qs, j + 4); }
        x.d8 = __low2float(yb->ds);
    }
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, int kbx, int iqs, const X * x, float * sa) {
        const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;
        int2 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        const int ls = ((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4);
        const float dw = __half2float(bq4->d);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = ggml_cuda_dp4a(v[j].x, x[c].u[j], sumi);
                sumi = ggml_cuda_dp4a(v[j].y, x[c].u[j + 4], sumi);
            }
            sumi *= ls - 32;
            sa[c] += dw * x[c].d8 * sumi;
        }
    }
};
template <> struct QX<T_Q8_0> {
    struct X { int u[VDR_Q8_0_Q8_1_MMVQ]; half ds; };
    static __device__ __forceinline__ void load(X & x, const block_q8_1 * y, int iqs) {
#pragma unroll
        for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) x.u[i] = get_int_b4(y->qs, iqs + i);
        x.ds = __low2half(y->ds);
    }
    template <int NC> static __device__ __forceinline__ void dot(const void * vbq, int kbx, int iqs, const X * x, float * sa) {
        const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
        int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) v[i] = get_int_b2(bq8_0->qs, iqs + i);
        const float dw = bq8_0->d;
#pragma unroll
        for (int c = 0; c < NC; ++c) sa[c] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, x[c].u, dw, x[c].ds);
    }
};
template <int T> struct QXNeed { static constexpr int tpb = QTr<T>::qi / QTr<T>::vdr; };
// lanes per row: the same rule as launch_q, so a row is summed in the same order as k_gemv_q (nc = 1 stays there)
template <int need> struct DenseTpr { static constexpr int v = need <= 64 ? 32 : (need <= 128 ? 64 : 128); };
#define DENSE_MAX_RB 128
// grid: ceil(nrows / (G*R)) main blocks + tail blocks; block 256 threads = G groups of TPR lanes, each group R rows
template <int T, int NCOLS, int NC, int RU>
__global__ void __launch_bounds__(256) k_dense(const uint8_t * __restrict__ W, size_t row_bytes, int nrows, int R,
        const block_q8_1 * __restrict__ x, float * __restrict__ y, const __nv_bfloat16 * __restrict__ tail,
        int main_blocks, int tail_rows, const float * __restrict__ tail_x, float * __restrict__ tail_y, int nc,
        int x_col, int y_col, int tx_col, int ty_col) {
    constexpr int qk = QTr<T>::qk, vdr = QTr<T>::vdr, tpb = QXNeed<T>::tpb;
    constexpr int bpr = NCOLS / qk, need = bpr * tpb;
    constexpr int TPR = DenseTpr<need>::v;
    static_assert(need % TPR == 0, "lanes per row");
    constexpr int ITS = need > TPR ? need / TPR : 1, G = 256 / TPR, WPG = TPR / 32;
    if (tail != nullptr && (int) blockIdx.x >= main_blocks) {  // BF16 rows riding on this launch, warp per row
        const int r = ((int) blockIdx.x - main_blocks) * 8 + (threadIdx.x >> 5);
        const int ln = threadIdx.x & 31;
        if (r < tail_rows) {
            const uint4 * wr = (const uint4 *) (tail + (size_t) r * NCOLS);
            float sacc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) sacc[c] = 0.0f;
            for (int i = ln; i < NCOLS / 8; i += 32) {
                const uint4 w = wr[i];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c >= nc) break;
                    const float4 x0 = ((const float4 *) (tail_x + c * tx_col))[2 * i];
                    const float4 x1 = ((const float4 *) (tail_x + c * tx_col))[2 * i + 1];
                    sacc[c] += __uint_as_float(w.x << 16) * x0.x + __uint_as_float(w.x & 0xffff0000u) * x0.y;
                    sacc[c] += __uint_as_float(w.y << 16) * x0.z + __uint_as_float(w.y & 0xffff0000u) * x0.w;
                    sacc[c] += __uint_as_float(w.z << 16) * x1.x + __uint_as_float(w.z & 0xffff0000u) * x1.y;
                    sacc[c] += __uint_as_float(w.w << 16) * x1.z + __uint_as_float(w.w & 0xffff0000u) * x1.w;
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c >= nc) break;
                const float v = warp_sum(sacc[c]);
                if (ln == 0) tail_y[c * ty_col + r] = v;
            }
        }
        return;
    }
    __shared__ float part[DENSE_MAX_RB][NC][WPG > 1 ? WPG : 1];
    const int lane = threadIdx.x % TPR, g = threadIdx.x / TPR, w = lane / 32;
    const int kqs = vdr * (lane % tpb);
    // this lane's activations, every column: loaded once, used for all R rows
    typename QX<T>::X xr[ITS][NC];
#pragma unroll
    for (int i = 0; i < ITS; ++i) {
        const int kbx = lane / tpb + i * (TPR / tpb);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            QX<T>::load(xr[i][c], x + (c < nc ? c : 0) * x_col + kbx * (qk / QK8_1), kqs);
    }
    const int row0 = blockIdx.x * G * R;
    for (int r = 0; r < R; r += RU) {  // RU rows at a time: their weight loads are in flight together
        float sa[RU][NC];
#pragma unroll
        for (int u = 0; u < RU; ++u) {
#pragma unroll
            for (int c = 0; c < NC; ++c) sa[u][c] = 0.0f;
            const int row = row0 + (r + u) * G + g;   // groups take interleaved rows: neighbours stream together
            if (r + u < R && row < nrows) {
                const uint8_t * Wr = W + (size_t) row * row_bytes;
#pragma unroll
                for (int i = 0; i < ITS; ++i) {
                    const int kbx = lane / tpb + i * (TPR / tpb);
                    QX<T>::template dot<NC>(Wr, kbx, kqs, xr[i], sa[u]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < RU; ++u) {
            const int lr = (r + u) * G + g, row = row0 + lr;
#pragma unroll
            for (int c = 0; c < NC; ++c) sa[u][c] = warp_sum(sa[u][c]);
            if ((threadIdx.x & 31) == 0 && r + u < R) {
                if (WPG == 1) {
                    if (row < nrows) {
#pragma unroll
                        for (int c = 0; c < NC; ++c) if (c < nc) y[c * y_col + row] = sa[u][c];
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < NC; ++c) part[lr][c][w] = sa[u][c];
                }
            }
        }
    }
    if (WPG > 1) {  // the group's warps, in order
        __syncthreads();
        for (int k = threadIdx.x; k < G * R * NC; k += 256) {
            const int lr = k / NC, c = k % NC, row = row0 + lr;
            if (c < nc && row < nrows) {
                float v = 0.0f;
#pragma unroll
                for (int q = 0; q < WPG; ++q) v += part[lr][c][q];
                y[c * y_col + row] = v;
            }
        }
    }
}
template <int T, int NCOLS, int NC>
static void launch_dense(const GemvArgs & a, cudaStream_t st) {
    constexpr int need = NCOLS / QTr<T>::qk * QXNeed<T>::tpb;
    constexpr int TPR = DenseTpr<need>::v, G = 256 / TPR;
    // rows per group: enough blocks for ~2 waves of 4 blocks/SM on 68 SMs, at least 4 rows to share the activations
    // rows per lane group (swept, cold): 16 for the big matrices, 8 for the 2048-row ones; 2 rows per iteration
    // only pays for the lm_head. CHERT_DENSE_R / CHERT_DENSE_RU override for sweeps.
    static const int r_env = chert_env("DENSE_R") ? atoi(chert_env("DENSE_R")) : 0;
    static const int ru_env = chert_env("DENSE_RU") ? atoi(chert_env("DENSE_RU")) : 0;
    int R = r_env ? r_env : (a.nrows >= 8192 ? 16 : 8);
    R = R > DENSE_MAX_RB / G ? DENSE_MAX_RB / G : R;
    const int ru = ru_env ? ru_env : (a.nrows >= 65536 ? 2 : 1);
    const int main_blocks = (a.nrows + G * R - 1) / (G * R);
    const int tail_blocks = a.tail ? (a.tail_rows + 7) / 8 : 0;
    auto kern = ru == 2 ? k_dense<T, NCOLS, NC, 2> : k_dense<T, NCOLS, NC, 1>;
    kern<<<main_blocks + tail_blocks, 256, 0, st>>>(a.Wa, a.row_bytes, a.nrows, R,
        (const block_q8_1 *) a.x, a.y, (const __nv_bfloat16 *) a.tail, main_blocks, a.tail_rows, a.tail_x, a.tail_y,
        a.nc, a.x_col, a.y_col, a.tx_col, a.ty_col);
}
template <int T, int NCOLS>
static void launch_dense_nc(const GemvArgs & a, cudaStream_t st) {
    switch (a.nc) {
        case 2: launch_dense<T, NCOLS, 2>(a, st); break;
        case 3: launch_dense<T, NCOLS, 3>(a, st); break;
        default: launch_dense<T, NCOLS, 4>(a, st); break;
    }
}
// dense trunk matrices (one matrix, 2048 or 4096 columns, no DUAL) of the types with a QX
static bool dispatch_dense(int type, const GemvArgs & a, cudaStream_t st) {
    if (a.Wb || a.ids || a.n_slots != 1 || a.nc < 2 || a.nc > 4 || (a.ncols != 2048 && a.ncols != 4096)) return false;
#define D(TT) case TT: if (a.ncols == 2048) launch_dense_nc<TT, 2048>(a, st); else launch_dense_nc<TT, 4096>(a, st); return true;
    switch (type) {
        D(T_Q4_K) D(T_Q5_K) D(T_Q6_K) D(T_IQ4_XS) D(T_Q8_0)
        default: return false;
    }
#undef D
}

template <int T, int TPR, bool DUAL, int NC>
static void launch_tpr(const GemvArgs & a, cudaStream_t st) {
    constexpr int rpb = 128 / TPR;
    const int main_blocks = (a.nrows + rpb - 1) / rpb;
    const int tail_blocks = a.tail ? (a.tail_rows + 3) / 4 : 0;
    dim3 g(main_blocks + tail_blocks, a.n_slots);
    k_gemv_q<T, TPR, DUAL, NC><<<g, 128, 0, st>>>(a.Wa, a.Wb, a.row_bytes, a.mat_stride, a.ids, a.ncols, a.nrows,
                                                  (const block_q8_1 *) a.x, a.x_slot_blocks, a.y, a.y_slot_stride,
                                                  (const __nv_bfloat16 *) a.tail, main_blocks, a.tail_rows, a.tail_x,
                                                  a.tail_y, a.nc, a.x_col, a.y_col, a.tx_col, a.ty_col);
}

template <int T, bool DUAL, int NC>
static void launch_q(const GemvArgs & a, cudaStream_t st) {
    constexpr int tpb = QTr<T>::qi / QTr<T>::vdr;
    const int need = (a.ncols / QTr<T>::qk) * tpb;   // lane-iterations for one row
    if (need <= 16 && tpb <= 16) launch_tpr<T, 16, DUAL, NC>(a, st);
    else if (need <= 64)         launch_tpr<T, 32, DUAL, NC>(a, st);
    else if (need <= 128)        launch_tpr<T, 64, DUAL, NC>(a, st);
    else                         launch_tpr<T, 128, DUAL, NC>(a, st);
}

template <int T, bool DUAL> static void launch_q1(const GemvArgs & a, cudaStream_t st) { launch_q<T, DUAL, 1>(a, st); }
// several columns: the dense trunk types only (MoE experts and DUAL go through k_moe)
static bool dispatch_qn(int type, const GemvArgs & a, cudaStream_t st) {
    switch (type) {
        case T_Q4_K:   launch_q<T_Q4_K, false, 4>(a, st); return true;
        case T_Q5_K:   launch_q<T_Q5_K, false, 4>(a, st); return true;
        case T_Q6_K:   launch_q<T_Q6_K, false, 4>(a, st); return true;
        case T_IQ4_XS: launch_q<T_IQ4_XS, false, 4>(a, st); return true;
        case T_Q8_0:   launch_q<T_Q8_0, false, 4>(a, st); return true;
        default: return false;
    }
}
template <bool DUAL>
static bool dispatch_q(int type, const GemvArgs & a, cudaStream_t st) {
    switch (type) {
        case T_Q4_0:    launch_q1<T_Q4_0, DUAL>(a, st); return true;
        case T_Q5_0:    launch_q1<T_Q5_0, DUAL>(a, st); return true;
        case T_Q8_0:    launch_q1<T_Q8_0, DUAL>(a, st); return true;
        case T_Q2_K:    launch_q1<T_Q2_K, DUAL>(a, st); return true;
        case T_Q3_K:    launch_q1<T_Q3_K, DUAL>(a, st); return true;
        case T_Q4_K:    launch_q1<T_Q4_K, DUAL>(a, st); return true;
        case T_Q5_K:    launch_q1<T_Q5_K, DUAL>(a, st); return true;
        case T_Q6_K:    launch_q1<T_Q6_K, DUAL>(a, st); return true;
        case T_IQ2_XXS: launch_q1<T_IQ2_XXS, DUAL>(a, st); return true;
        case T_IQ2_XS:  launch_q1<T_IQ2_XS, DUAL>(a, st); return true;
        case T_IQ2_S:   launch_q1<T_IQ2_S, DUAL>(a, st); return true;
        case T_IQ3_XXS: launch_q1<T_IQ3_XXS, DUAL>(a, st); return true;
        case T_IQ3_S:   launch_q1<T_IQ3_S, DUAL>(a, st); return true;
        case T_IQ1_S:   launch_q1<T_IQ1_S, DUAL>(a, st); return true;
        case T_IQ1_M:   launch_q1<T_IQ1_M, DUAL>(a, st); return true;
        case T_IQ4_NL:  launch_q1<T_IQ4_NL, DUAL>(a, st); return true;
        case T_IQ4_XS:  launch_q1<T_IQ4_XS, DUAL>(a, st); return true;
        default: return false;
    }
}

bool gemv_q(int type, const GemvArgs & a, cudaStream_t st) {
    if (g_dense && dispatch_dense(type, a, st)) return true;
    if (a.nc > 1) return !a.Wb && a.nc <= 4 && dispatch_qn(type, a, st);
    return a.Wb ? dispatch_q<true>(type, a, st) : dispatch_q<false>(type, a, st);
}

// ------------------------------------------------------------------ float-activation GEMV (BF16 / F32 weights)
// warp per row; ncols multiple of 256 (bf16) or 128 (f32)
__global__ void k_gemv_bf16(const __nv_bfloat16 * __restrict__ W, int ncols, int nrows, const float * __restrict__ x,
        float * __restrict__ y, float scale, int nc, int xs, int ys) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;
    const uint4 * wr = (const uint4 *) (W + (size_t) row * ncols);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = lane; i < ncols / 8; i += 32) {
        const uint4 w = wr[i];
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= nc) break;
            const float4 x0 = ((const float4 *) (x + c * xs))[2 * i];
            const float4 x1 = ((const float4 *) (x + c * xs))[2 * i + 1];
            const float xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[c] += __uint_as_float(ww[j] << 16) * xx[2 * j];
                s[c] += __uint_as_float(ww[j] & 0xffff0000u) * xx[2 * j + 1];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c >= nc) break;
        const float v = warp_sum(s[c]);
        if (lane == 0) y[c * ys + row] = v * scale;
    }
}

__global__ void __launch_bounds__(128) k_gemv_f32(const float * __restrict__ W, int ncols, int nrows,
        const float * __restrict__ x, float * __restrict__ y) {
    __shared__ float red[4];
    const int row = blockIdx.x;
    const float4 * wr = (const float4 *) (W + (size_t) row * ncols);
    float s = 0.0f;
    for (int i = threadIdx.x; i < ncols / 4; i += 128) {
        const float4 w = wr[i];
        const float4 v = ((const float4 *) x)[i];
        s += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = red[0] + red[1] + red[2] + red[3];
}

void gemv_bf16(const void * W, int ncols, int nrows, const float * x, float * y, cudaStream_t st, float scale, int nc, int xs, int ys) {
    k_gemv_bf16<<<(nrows + 7) / 8, 256, 0, st>>>((const __nv_bfloat16 *) W, ncols, nrows, x, y, scale, nc, xs ? xs : ncols, ys ? ys : nrows);
}
void gemv_f32(const void * W, int ncols, int nrows, const float * x, float * y, cudaStream_t st) {
    k_gemv_f32<<<nrows, 128, 0, st>>>((const float *) W, ncols, nrows, x, y);
}

// ------------------------------------------------------------------ q8_1 quantise (n multiple of 32)
__global__ void k_quant(const float * __restrict__ x, block_q8_1 * __restrict__ q, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] : 0.0f;
    if (i - (int) (threadIdx.x & 31) < n) warp_q8_1(v, q + i / 32);
}
void quant_q8_1(const float * x, void * q, int n, cudaStream_t st) {
    k_quant<<<(n + 255) / 256, 256, 0, st>>>(x, (block_q8_1 *) q, n);
}

// ------------------------------------------------------------------ embedding
__global__ void k_embed(const __nv_bfloat16 * __restrict__ E, const StepIO * __restrict__ io, float * __restrict__ res) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;  // 0..2047
    const float v = __bfloat162float(E[(size_t) io->token * 2048 + c]);
#pragma unroll
    for (int s = 0; s < 4; ++s) res[s * 2048 + c] = v;
}
void embed(const void * E, const StepIO * io, float * res, cudaStream_t st) {
    k_embed<<<8, 256, 0, st>>>((const __nv_bfloat16 *) E, io, res);
}

// ------------------------------------------------------------------ hyper-connections
// grid 4 (stream), block 1024, 2 elements per thread at c = i*1024 + tid.
// mode 0: no combine; 1: res += 2σ(inj[s]) * y; 2: y = Σ_slot w[slot] * moe[slot] (9 slots)
__global__ void __launch_bounds__(1024) k_hc_pre(float * __restrict__ res, const float * __restrict__ y,
        const float * __restrict__ moe_w, const float * __restrict__ raw260, int mode, const float * __restrict__ wn,
        float * __restrict__ xn, block_q8_1 * __restrict__ xq) {
    __shared__ float sh[32];
    const int s = blockIdx.x;
    float r[2];
    float wgt = 0.0f;
    if (mode) wgt = 2.0f * sigm(raw260[256 + s] * 0.25f);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = i * 1024 + threadIdx.x;
        float v = res[s * 2048 + c];
        if (mode == 1) {
            v += wgt * y[c];
        } else if (mode == 2) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 9; ++k) acc += moe_w[k] * y[k * 2048 + c];
            v += wgt * acc;
        }
        r[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float rs = rsqrtf(ss / 2048.0f + 1e-6f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = i * 1024 + threadIdx.x;
        if (mode) res[s * 2048 + c] = r[i];
        const float v = r[i] * rs * wn[s * 2048 + c];
        if (xn) xn[s * 2048 + c] = v;
        if (xq) warp_q8_1(v, xq + (s * 2048 + c) / 32);
    }
}
void hc_pre(float * res, const float * y, const float * moe_w, const float * raw260, int mode, const float * wn,
        float * xn, void * xq, cudaStream_t st) {
    k_hc_pre<<<4, 1024, 0, st>>>(res, y, moe_w, raw260, mode, wn, xn, (block_q8_1 *) xq);
}

// x[c] = ¼ Σ_s xn[s,c] σ(W_up[s*2048+c] . silu(raw[0:256]/4)); block = 32 channels × 4 streams
// WBF16: W_up is BF16 [8192 × 256], else Q8_0 rows of 272 bytes
template <bool WBF16>
__global__ void __launch_bounds__(256) k_up_mix(const uint8_t * __restrict__ W, const float * __restrict__ raw,
        const float * __restrict__ xn, float * __restrict__ x, block_q8_1 * __restrict__ xq) {
    __shared__ float lo[256];
    __shared__ float g[128];
    const int c0 = blockIdx.x * 32;
    lo[threadIdx.x] = silu_f(raw[threadIdx.x] * 0.25f);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e0 = lane * 8;  // elements e0..e0+7
    float lv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lv[j] = lo[e0 + j];
    for (int rr = warp; rr < 128; rr += 8) {
        const int s = rr / 32, cc = rr % 32;
        const int row = s * 2048 + c0 + cc;
        float d = 0.0f;
        if (WBF16) {
            const uint4 w = *(const uint4 *) (W + (size_t) row * 512 + e0 * 2);
            const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d += __uint_as_float(ww[j] << 16) * lv[2 * j] + __uint_as_float(ww[j] & 0xffff0000u) * lv[2 * j + 1];
            }
        } else {
            const block_q8_0 * b = (const block_q8_0 *) (W + (size_t) row * 272) + (e0 / 32);
            const float sc = __half2float(b->d);
            const int8_t * q = b->qs + (e0 % 32);
#pragma unroll
            for (int j = 0; j < 8; ++j) d += (float) q[j] * lv[j];
            d *= sc;
        }
        d = warp_sum(d);
        if (lane == 0) g[rr] = d;
    }
    __syncthreads();
    if (warp == 0) {
        const int c = c0 + lane;
        float m = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) m += xn[s * 2048 + c] * sigm(g[s * 32 + lane]);
        m *= 0.25f;
        x[c] = m;
        if (xq) warp_q8_1(m, xq + c / 32);
    }
}
void up_mix(const void * W, bool w_bf16, const float * raw, const float * xn, float * x, void * xq, cudaStream_t st) {
    if (w_bf16) k_up_mix<true><<<64, 256, 0, st>>>((const uint8_t *) W, raw, xn, x, (block_q8_1 *) xq);
    else        k_up_mix<false><<<64, 256, 0, st>>>((const uint8_t *) W, raw, xn, x, (block_q8_1 *) xq);
}

// standalone combine (before PLE on layer 1): res[s] += 2σ(inj[s]) * Σ_k w[k]·moe[k]
__global__ void k_combine_moe(float * __restrict__ res, const float * __restrict__ y, const float * __restrict__ moe_w,
        const float * __restrict__ raw260) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // 0..8191
    const int s = i / 2048, c = i % 2048;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 9; ++k) acc += moe_w[k] * y[k * 2048 + c];
    res[i] += 2.0f * sigm(raw260[256 + s] * 0.25f) * acc;
}
void combine_moe(float * res, const float * y, const float * moe_w, const float * raw260, cudaStream_t st) {
    k_combine_moe<<<32, 256, 0, st>>>(res, y, moe_w, raw260);
}

// ------------------------------------------------------------------ PLE (layer 1)
// grid 4 (stream), block 1024 (2 channels each)
__global__ void __launch_bounds__(1024) k_ple(float * __restrict__ res, const float * __restrict__ key,
        const float * __restrict__ value, const float * __restrict__ nk, const float * __restrict__ nq,
        const float * __restrict__ nc, const __nv_bfloat16 * __restrict__ cw, float * __restrict__ ring,
        const StepIO * __restrict__ io) {
    __shared__ float sh[32];
    const int s = blockIdx.x;
    const int p = io->pos;
    ring += (size_t) io->req * 16 * 8192;   // the request's own ring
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
    // ring of 16 positions: reads pos-9, pos-6, pos-3, writes pos
    const int s0 = (p - 9) & 15, s1 = (p - 6) & 15, s2 = (p - 3) & 15, sw = p & 15;
    for (int c = threadIdx.x; c < 2048; c += 1024) {
        const int ch = s * 2048 + c;
        const float gv = value[c] * gate;
        const float nv = gv * rv * nc[ch];
        const float w0 = __bfloat162float(cw[ch * 4 + 0]), w1 = __bfloat162float(cw[ch * 4 + 1]);
        const float w2 = __bfloat162float(cw[ch * 4 + 2]), w3 = __bfloat162float(cw[ch * 4 + 3]);
        const float conv = w0 * ring[s0 * 8192 + ch] + w1 * ring[s1 * 8192 + ch] + w2 * ring[s2 * 8192 + ch] + w3 * nv;
        ring[sw * 8192 + ch] = nv;
        res[ch] += gv + silu_f(conv);
    }
}
void ple_mix(float * res, const float * key, const float * value, const float * nk, const float * nq, const float * nc,
        const void * cw, float * ring, const StepIO * io, cudaStream_t st) {
    k_ple<<<4, 1024, 0, st>>>(res, key, value, nk, nq, nc, (const __nv_bfloat16 *) cw, ring, io);
}

// ------------------------------------------------------------------ GDN
// grid 32 (v-head), block 256: column j = t & 127, rows (t >> 7)*64 .. +64. S layout [h][i][j] f32.
// The depthwise conv runs here too: ring of 4 slots [4][8192], slot p%4 takes u_t, the other three hold t-3..t-1,
// so blocks reading a shared q/k channel never race the block that writes it.
// nt tokens in order (io[0..nt-1]); per token: qkvz [12288], ba [64], out [4096], oq [128 blocks].
// State slots (per layer, stride 32*16384 floats): read slot io[0].s_in, write the state after token tk to slot
// (io[0].s_out + tk * io[0].s_stride) % io[0].s_mod (stride 0: one slot, in place). The conv ring holds 8 positions.
__global__ void __launch_bounds__(256) k_gdn_core(const float * __restrict__ qkvz, const float * __restrict__ cw,
        float * __restrict__ ring, const StepIO * __restrict__ io, const float * __restrict__ ba,
        const float * __restrict__ dt, const float * __restrict__ ssm_a, float * __restrict__ S,
        const float * __restrict__ norm_w, float * __restrict__ out, block_q8_1 * __restrict__ oq, int nt,
        long long s_req) {
    __shared__ float q[128], k[128], vs[128], sh[32], rsk[128], rsq[128];
    const int h = blockIdx.x, t = threadIdx.x, j = t & 127, half = t >> 7, kh = h % 16;
    // block row y = segment y of the step: the tokens of one request, in order (the host groups them)
    int beg = -1, end = nt;
    for (int i = 0, sg = 0; i < nt; ++i) {
        if (i > 0 && io[i].req != io[i - 1].req) ++sg;
        if (sg == (int) blockIdx.y && beg < 0) beg = i;
        if (sg > (int) blockIdx.y) { end = i; break; }
    }
    if (beg < 0) return;
    const StepIO & s0 = io[beg];
    S += (size_t) s0.req * (size_t) s_req;
    ring += (size_t) s0.req * (30 * 8 * 8192);
    const size_t slot = (size_t) 32 * 16384;
    const float * Sin = S + (size_t) s0.s_in * slot + (size_t) h * 16384 + (size_t) half * 64 * 128;
    float sv[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) sv[i] = Sin[i * 128 + j];
    for (int tk = beg; tk < end; ++tk) {
        const float * qz = qkvz + tk * 12288;
        const float * bb = ba + tk * 64;
        const int p = io[tk].pos;
        const int sw = p & 7, s3 = (p - 3) & 7, s2 = (p - 2) & 7, s1 = (p - 1) & 7;
        auto conv = [&](int ch, bool wr) {
            const float u = qz[ch];
            const float4 w = ((const float4 *) cw)[ch];
            const float c = w.x * ring[s3 * 8192 + ch] + w.y * ring[s2 * 8192 + ch] + w.z * ring[s1 * 8192 + ch] + w.w * u;
            if (wr) ring[sw * 8192 + ch] = u;
            return silu_f(c);
        };
        float qv = 0.0f, kv = 0.0f;
        if (!half) {
            qv = conv(kh * 128 + j, h < 16);
            vs[j] = conv(4096 + h * 128 + j, true);
        } else {
            kv = conv(2048 + kh * 128 + j, h < 16);
        }
        const float qn = block_sum(qv * qv, sh);
        const float kn = block_sum(kv * kv, sh);
        if (!half) q[j] = qv * rsqrtf(qn + 1e-6f);
        else       k[j] = kv * rsqrtf(kn + 1e-6f);
        __syncthreads();
        const float kq = block_sum(half ? 0.0f : q[j] * k[j], sh);
        const float v = vs[j];
        const float beta = sigm(bb[h]);
        const float eg = expf(softplus_f(bb[32 + h] + dt[h]) * ssm_a[h]);
        const float * kk = k + half * 64;
        const float * qq = q + half * 64;
        float sk = 0.0f, sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            sv[i] = sv[i] * eg;
            sk += sv[i] * kk[i];
            sq += sv[i] * qq[i];
        }
        if (half) { rsk[j] = sk; rsq[j] = sq; }
        __syncthreads();
        if (!half) { sk += rsk[j]; sq += rsq[j]; rsk[j] = sk; rsq[j] = sq; }
        __syncthreads();
        sk = rsk[j];
        sq = rsq[j];
        const float d = (v - sk) * beta;
        float * Sout = S + (size_t) ((s0.s_out + (tk - beg) * s0.s_stride) % s0.s_mod) * slot + (size_t) h * 16384 + (size_t) half * 64 * 128;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            sv[i] = sv[i] + kk[i] * d;
            Sout[i * 128 + j] = sv[i];
        }
        const float o = (sq + d * kq) * rsqrtf(128.0f);
        const float on = block_sum(half ? 0.0f : o * o, sh);
        if (!half) {
            const float z = qz[8192 + h * 128 + j];
            const float r = o * rsqrtf(on / 128.0f + 1e-6f) * norm_w[j] * sigm(z);
            out[tk * 4096 + h * 128 + j] = r;
            warp_q8_1(r, oq + tk * 128 + h * 4 + (j >> 5));
        }
        __syncthreads();  // q, k, vs and the reductions are reused by the next token
    }
}
void gdn_core(const float * qkvz, const float * cw, float * ring, const StepIO * io, const float * ba, const float * dt,
              const float * ssm_a, float * S, const float * norm_w, float * out, void * oq, cudaStream_t st, int nt,
              long long s_req) {
    k_gdn_core<<<dim3(32, nt), 256, 0, st>>>(qkvz, cw, ring, io, ba, dt, ssm_a, S, norm_w, out, (block_q8_1 *) oq, nt,
                                             s_req);
}

// ------------------------------------------------------------------ QSA
// blocks: 0..15 q heads, 16..17 kv heads, 18..21 indexer q heads, 22 indexer k
__global__ void __launch_bounds__(256) k_qsa_prep(const float * __restrict__ Qf, const float * __restrict__ K,
        const float * __restrict__ V, const float * __restrict__ IQ, const float * __restrict__ IK,
        const float * __restrict__ qn, const float * __restrict__ kn, const float * __restrict__ iqn,
        const float * __restrict__ ikn, float * __restrict__ qr, __half * __restrict__ Kc, __half * __restrict__ Vc,
        float * __restrict__ iqr, float * __restrict__ kraw, float * __restrict__ pooled,
        const StepIO * __restrict__ io, int kv8, KvPages pg) {
    __shared__ float v[256], sh[32];
    const int b = blockIdx.x, t = threadIdx.x;
    const int p = io->pos;
    const int * pt = pg.pt ? pg.pt + io->req * pg.stride : nullptr;
    const size_t row = kv_row(pt, p);
    kraw += io->req * 8 * 128;
    if (b < 18) {
        const bool isq = b < 16;
        const float x = isq ? Qf[b * 512 + t] : K[(b - 16) * 256 + t];
        const float ss = block_sum(x * x, sh);
        v[t] = x * rsqrtf(ss / 256.0f + 1e-6f) * (isq ? qn[t] : kn[t]);
        __syncthreads();
        rope64(v, p);
        __syncthreads();
        if (isq) {
            qr[b * 256 + t] = v[t];
        } else {
            const int g = b - 16;
            if (kv8) {
                kv8_put((uint8_t *) Kc + (row * 2 + g) * KV8_ROW, t, v[t]);
                kv8_put((uint8_t *) Vc + (row * 2 + g) * KV8_ROW, t, V[g * 256 + t]);
            } else {
                Kc[(row * 2 + g) * 256 + t] = __float2half(v[t]);
                Vc[(row * 2 + g) * 256 + t] = __float2half(V[g * 256 + t]);
            }
        }
    } else if (b < 22) {
        const int h = b - 18;
        const float x = t < 128 ? IQ[h * 128 + t] : 0.0f;
        const float ss = block_sum(x * x, sh);
        if (t < 128) v[t] = x * rsqrtf(ss / 128.0f + 1e-6f) * iqn[t];
        __syncthreads();
        rope64(v, p);
        __syncthreads();
        if (t < 128) iqr[h * 128 + t] = v[t];
    } else {
        const float x = t < 128 ? IK[t] : 0.0f;
        // kraw is a ring of the last 8 raw index keys (a pool needs its own 4 positions; 8 survive a rollback)
        if (t < 128) kraw[(p & 7) * 128 + t] = x;
        if ((p + 1) % 4 == 0) {
            float m = 0.0f;
            if (t < 128) m = (kraw[((p - 3) & 7) * 128 + t] + kraw[((p - 2) & 7) * 128 + t] +
                              kraw[((p - 1) & 7) * 128 + t] + x) * 0.25f;
            const float ss = block_sum(m * m, sh);
            if (t < 128) v[t] = m * rsqrtf(ss / 128.0f + 1e-6f) * ikn[t];
            __syncthreads();
            rope64(v, p - 3);
            __syncthreads();
            if (t < 128) ((__half *) pooled)[kv_pool(pt, p / 4) * 128 + t] = __float2half(v[t]);
        }
    }
}
void qsa_prep(const QsaPrepArgs & a, cudaStream_t st) {
    k_qsa_prep<<<23, 256, 0, st>>>(a.Qf, a.K, a.V, a.IQ, a.IK, a.qn, a.kn, a.iqn, a.ikn, a.qr, (__half *) a.Kc,
                                   (__half *) a.Vc, a.iqr, a.kraw, a.pooled, a.io, g_kv8, a.pg);
}

// scores over visible pools (only when more than top_pools are visible). warp per pool; pooled keys are f16.
// Also builds a histogram of the top 12 bits of each score (scores are >= 0, so bits order like values).
static constexpr int SEL_BINS = 4096, SEL_SHIFT = 19, SEL_CAP = 4096, SEL_MAXP = 1024;
__global__ void __launch_bounds__(256) k_qsa_score(const float * __restrict__ iqr, const float * __restrict__ pooled,
        float * __restrict__ score, const StepIO * __restrict__ io, int top_pools, unsigned * __restrict__ ghist,
        KvPages pg, int sstride, int window) {
    __shared__ unsigned hist[SEL_BINS];
    {
        const int y = blockIdx.y;   // token of the step
        io += y; iqr += y * 512; score += (size_t) y * sstride; ghist += y * SEL_BINS;
    }
    const int p = io->pos;
    if (window > 0) return;   // a window is attended densely: no scores
    const int * pt = pg.pt ? pg.pt + io->req * pg.stride : nullptr;
    const int nv = (p + 1) / 4;
    if (nv <= top_pools) return;
    for (int i = threadIdx.x; i < SEL_BINS; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, sub = lane & 7;
    // lane owns dims sub*16 .. +16 of every head; 4 pools per warp per step
    float q[4][16];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int k = 0; k < 16; ++k) q[h][k] = iqr[h * 128 + sub * 16 + k];
    const __half * ph = (const __half *) pooled;
    const int gw = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, nw = gridDim.x * (blockDim.x / 32);
    for (int j0 = gw * 4; j0 < nv; j0 += nw * 4) {
        const int j = j0 + (lane >> 3);
        float d[4] = {0, 0, 0, 0};
        if (j < nv) {
            const uint4 * kp = (const uint4 *) (ph + kv_pool(pt, j) * 128 + sub * 16);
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

// radix refinement over 8-bit digits of values whose bits under `msk` equal `pre`; source = smem candidates or
// global scores. Updates pre/msk/need so that the threshold is pre and `need` of the equal ones are taken.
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

// one block of 1024: pick the top `top_pools` pools, write their cells + the tail. Uses the score kernel's
// histogram to find the boundary bin; values above it are taken directly, the boundary bin is refined.
__global__ void __launch_bounds__(1024) k_qsa_select(const float * __restrict__ score, int * __restrict__ cells,
        int * __restrict__ ncells, const StepIO * __restrict__ io, int top_pools, unsigned * __restrict__ ghist,
        int sstride, int cstride, int window) {
    {
        const int y = blockIdx.x;   // token of the step
        score += (size_t) y * sstride; cells += (size_t) y * cstride; ncells += y; io += y; ghist += y * SEL_BINS;
    }
    if (window > 0 && io->pos + 1 > window) {   // the last `window` positions, listed
        const int p0 = io->pos + 1 - window;
        for (int i = threadIdx.x; i < window; i += blockDim.x) cells[i] = p0 + i;
        if (threadIdx.x == 0) *ncells = window;
        return;
    }
    __shared__ unsigned hist[256];
    __shared__ unsigned cu[SEL_CAP];
    __shared__ int cj[SEL_CAP];
    __shared__ unsigned wsum[32];
    __shared__ unsigned s_prefix, s_mask, s_need, s_cnt, s_eq, s_nc, s_B;
    __shared__ int s_sel[SEL_MAXP];       // the chosen pools, any order (cells get them in pool order)
    __shared__ unsigned s_wcnt[64];
    const int p = io->pos;
    const int nv = (p + 1) / 4;
    const int ntail = (p + 1) % 4;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    if (nv <= top_pools) {
        if (t == 0) *ncells = -(p + 1);
        return;
    }
    // 1. boundary bin from the top: thread t owns bins 4095-4t .. 4092-4t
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
        wsum[lane] = x - v;  // exclusive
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
    // 2. one pass: take everything above B, collect bin B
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
    // 3. refine bin B over the low 19 bits (digits at 11, 3, then 0)
    const int nc = (int) s_nc;
    const bool fits = nc <= SEL_CAP;
    if (fits) sel_refine<false>(score, nv, cu, nc, hist, s_prefix, s_mask, s_need, 11);
    else      sel_refine<true>(score, nv, cu, nc, hist, s_prefix, s_mask, s_need, 11);
    const unsigned thr = s_prefix, need_eq = s_need;
    sel_finish(score, nv, cu, cj, fits, nc, thr, need_eq, s_sel, &s_cnt, &s_eq, s_wcnt, cells);
    __syncthreads();
    if (t < ntail) cells[top_pools * 4 + t] = p - t;
    if (t == 0) *ncells = top_pools * 4 + ntail;
}

static constexpr int ATT_CH = 64;

// flash-decode partials: grid (chunks of ATT_CH cells, 2 kv groups), block 256.
// QK: 8 lanes per cell (32 dims each), 4 cells per warp step. PV: thread owns a dim pair, two cell streams.
template <bool KV8>
__global__ void __launch_bounds__(256) k_attn_part(const float * __restrict__ qr, const __half * __restrict__ Kc,
        const __half * __restrict__ Vc, const int * __restrict__ cells, const int * __restrict__ ncells_p,
        float * __restrict__ po, float * __restrict__ pm, float * __restrict__ pl, const StepIO * __restrict__ io,
        KvPages pg, int cstride) {
    {
        const int y = blockIdx.z;   // token of the step
        qr += y * 4096; cells += (size_t) y * cstride; ncells_p += y; io += y;
        po += (size_t) y * gridDim.x * 16 * 256; pm += y * gridDim.x * 16; pl += y * gridDim.x * 16;
    }
    const int * pt = pg.pt ? pg.pt + io->req * pg.stride : nullptr;
    __shared__ float qs[8][264];          // dim d at d + d/32 (bank spread)
    __shared__ float sc[8][ATT_CH];
    __shared__ int cidx[ATT_CH];
    __shared__ float2 red[8][128];
    const int ch = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const int nc_raw = *ncells_p;
    const bool dense = nc_raw < 0;
    const int nc = dense ? -nc_raw : nc_raw;
    const int c0 = ch * ATT_CH;
    const int n = min(ATT_CH, nc - c0);
    if (n <= 0) {
        if (t < 8) { pm[ch * 16 + g * 8 + t] = -FLT_MAX; pl[ch * 16 + g * 8 + t] = 0.0f; }
        return;
    }
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) qs[hh][t + (t >> 5)] = qr[(g * 8 + hh) * 256 + t];
    if (t < n) cidx[t] = (int) kv_row(pt, dense ? c0 + t : cells[c0 + t]);   // pool row of the position
    __syncthreads();
    const int warp = t >> 5, lane = t & 31, sub = lane & 7;
    for (int i0 = warp * 4; i0 < n; i0 += 32) {
        const int i = i0 + (lane >> 3);
        float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (i < n && KV8) {
            const uint8_t * row = (const uint8_t *) Kc + ((size_t) cidx[i] * 2 + g) * KV8_ROW;
            const uint4 * kp = (const uint4 *) (row + sub * 32);
#pragma unroll
            for (int v4 = 0; v4 < 2; ++v4) {
                const uint4 kr = kp[v4];
                const uint32_t w[4] = {kr.x, kr.y, kr.z, kr.w};
#pragma unroll
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float f = i8f(w[m], e);
                        const int dd = sub * 33 + v4 * 16 + 4 * m + e;
#pragma unroll
                        for (int hh = 0; hh < 8; ++hh) d[hh] += qs[hh][dd] * f;
                    }
            }
            const float s = kv8_scale(row, sub);
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) d[hh] *= s;
        } else if (i < n) {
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
        if (i < n && sub < 8) {
            float dv = d[0];
#pragma unroll
            for (int hh = 1; hh < 8; ++hh) if (sub == hh) dv = d[hh];
            sc[sub][i] = dv * (1.0f / 16.0f);
        }
    }
    __syncthreads();
    {   // softmax per head: warp hh
        const int hh = warp;
        float m = -FLT_MAX;
        for (int i = lane; i < n; i += 32) m = fmaxf(m, sc[hh][i]);
        m = warp_max(m);
        float l = 0.0f;
        for (int i = lane; i < n; i += 32) {
            const float e = __expf(sc[hh][i] - m);
            sc[hh][i] = e;
            l += e;
        }
        l = warp_sum(l);
        if (lane == 0) { pm[ch * 16 + g * 8 + hh] = m; pl[ch * 16 + g * 8 + hh] = l; }
    }
    __syncthreads();
    const int dp = t & 127, par = t >> 7;
    float2 acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) acc[hh] = make_float2(0.0f, 0.0f);
#pragma unroll 4
    for (int i = par; i < n; i += 2) {
        float2 vv;
        if (KV8) {
            const uint8_t * row = (const uint8_t *) Vc + ((size_t) cidx[i] * 2 + g) * KV8_ROW;
            const char2 c = ((const char2 *) row)[dp];
            const float s = kv8_scale(row, dp >> 4);
            vv = make_float2(c.x * s, c.y * s);
        } else {
            vv = __half22float2(((const __half2 *) (Vc + ((size_t) cidx[i] * 2 + g) * 256))[dp]);
        }
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const float p = sc[hh][i];
            acc[hh].x += p * vv.x;
            acc[hh].y += p * vv.y;
        }
    }
    if (par) {
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) red[hh][dp] = acc[hh];
    }
    __syncthreads();
    if (!par) {
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const float2 o = red[hh][dp];
            float2 * dst = (float2 *) (po + ((size_t) ch * 16 + g * 8 + hh) * 256) + dp;
            *dst = make_float2(acc[hh].x + o.x, acc[hh].y + o.y);
        }
    }
}

// grid (16 heads, 4 dim quarters), block 64: merge chunks, gate, quantise
__global__ void __launch_bounds__(64) k_attn_merge(const float * __restrict__ po, const float * __restrict__ pm,
        const float * __restrict__ pl, int nchunks, const float * __restrict__ Qf, float * __restrict__ out,
        block_q8_1 * __restrict__ oq) {
    {
        const int y = blockIdx.z;   // token of the step
        po += (size_t) y * nchunks * 16 * 256; pm += y * nchunks * 16; pl += y * nchunks * 16;
        Qf += y * 8192; out += y * 4096; oq += y * 128;
    }
    const int h = blockIdx.x, d = blockIdx.y * 64 + threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, pm[c * 16 + h]);
    float L = 0.0f, o = 0.0f;
#pragma unroll 4
    for (int c = 0; c < nchunks; ++c) {
        const float l = pl[c * 16 + h];
        const float e = l == 0.0f ? 0.0f : __expf(pm[c * 16 + h] - M);
        L += l * e;
        o += l == 0.0f ? 0.0f : po[((size_t) c * 16 + h) * 256 + d] * e;
    }
    o = o / L * sigm(Qf[h * 512 + 256 + d]);
    out[h * 256 + d] = o;
    warp_q8_1(o, oq + h * 8 + (d >> 5));
}

void qsa_attend(const QsaAttnArgs & a, cudaStream_t st) {
    k_qsa_score<<<136, 256, 0, st>>>(a.iqr, a.pooled, a.score, a.io, a.top_pools, a.ghist, a.pg, a.score_stride, a.window);
    k_qsa_select<<<1, 1024, 0, st>>>(a.score, a.cells, a.ncells, a.io, a.top_pools, a.ghist, a.score_stride, a.cells_stride, a.window);
    dim3 g(a.max_chunks, 2);
    if (g_kv8) k_attn_part<true><<<g, 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.cells, a.ncells,
                                                    a.po, a.pm, a.pl, a.io, a.pg, a.cells_stride);
    else k_attn_part<false><<<g, 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.cells, a.ncells, a.po,
                                               a.pm, a.pl, a.io, a.pg, a.cells_stride);
    k_attn_merge<<<dim3(16, 4), 64, 0, st>>>(a.po, a.pm, a.pl, a.max_chunks, a.Qf, a.out, (block_q8_1 *) a.oq);
}
// all a.nt tokens of a step at once (their K/V and pooled keys are written already)
void qsa_attend_n(const QsaAttnArgs & a, cudaStream_t st) {
    const int n = a.nt;
    k_qsa_score<<<dim3(136, n), 256, 0, st>>>(a.iqr, a.pooled, a.score, a.io, a.top_pools, a.ghist, a.pg, a.score_stride, a.window);
    k_qsa_select<<<n, 1024, 0, st>>>(a.score, a.cells, a.ncells, a.io, a.top_pools, a.ghist, a.score_stride,
                                     a.cells_stride, a.window);
    const dim3 g(a.max_chunks, 2, n);
    if (g_kv8) k_attn_part<true><<<g, 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.cells, a.ncells,
                                                    a.po, a.pm, a.pl, a.io, a.pg, a.cells_stride);
    else k_attn_part<false><<<g, 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.cells, a.ncells, a.po,
                                               a.pm, a.pl, a.io, a.pg, a.cells_stride);
    k_attn_merge<<<dim3(16, 4, n), 64, 0, st>>>(a.po, a.pm, a.pl, a.max_chunks, a.Qf, a.out, (block_q8_1 *) a.oq);
}
void qsa_attend_piece(const QsaAttnArgs & a, int which, cudaStream_t st) {
    if (which == 0) k_qsa_score<<<136, 256, 0, st>>>(a.iqr, a.pooled, a.score, a.io, a.top_pools, a.ghist, a.pg, a.score_stride, a.window);
    if (which == 1) {
        k_qsa_score<<<136, 256, 0, st>>>(a.iqr, a.pooled, a.score, a.io, a.top_pools, a.ghist, a.pg, a.score_stride, a.window);
        k_qsa_select<<<1, 1024, 0, st>>>(a.score, a.cells, a.ncells, a.io, a.top_pools, a.ghist, a.score_stride, a.cells_stride, a.window);
    }
    if (which == 2 && g_kv8) k_attn_part<true><<<dim3(a.max_chunks, 2), 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.cells, a.ncells, a.po, a.pm, a.pl, a.io, a.pg, a.cells_stride);
    if (which == 2 && !g_kv8) k_attn_part<false><<<dim3(a.max_chunks, 2), 256, 0, st>>>(a.qr, (const __half *) a.Kc, (const __half *) a.Vc, a.cells, a.ncells, a.po, a.pm, a.pl, a.io, a.pg, a.cells_stride);
    if (which == 3) k_attn_merge<<<dim3(16, 4), 64, 0, st>>>(a.po, a.pm, a.pl, a.max_chunks, a.Qf, a.out, (block_q8_1 *) a.oq);
}

// ------------------------------------------------------------------ MoE routing
// one warp: softmax over 256 router logits, top-8 (lowest index on ties), renormalise; w[8] = σ(shared gate)
__global__ void k_moe_topk(const float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ w) {
    const int lane = threadIdx.x;
    float v[8];
    const float4 a = ((const float4 *) logits)[lane * 2], b = ((const float4 *) logits)[lane * 2 + 1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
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
void moe_topk(const float * logits, int * ids, float * w, cudaStream_t st) {
    k_moe_topk<<<1, 32, 0, st>>>(logits, ids, w);
}

// ------------------------------------------------------------------ output argmax
// 120 blocks: each folds its slice into a packed (ordered value, inverted index) max; the last block publishes
__device__ unsigned long long g_argmax_best = 0;
__device__ unsigned g_argmax_done = 0;
__global__ void __launch_bounds__(256) k_argmax(const float * __restrict__ x, int n, StepIO * __restrict__ io) {
    __shared__ unsigned long long wb[8];
    __shared__ bool last;
    unsigned long long best = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const unsigned u = __float_as_uint(x[i]);
        const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        const unsigned long long k = ((unsigned long long) key << 32) | (0xFFFFFFFFu - (unsigned) i);
        best = k > best ? k : best;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long b2 = __shfl_xor_sync(0xffffffff, best, o);
        best = b2 > best ? b2 : best;
    }
    if ((threadIdx.x & 31) == 0) wb[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 8; ++w) best = wb[w] > best ? wb[w] : best;
        atomicMax(&g_argmax_best, best);
        __threadfence();
        last = atomicAdd(&g_argmax_done, 1u) == gridDim.x - 1;
        if (last) {
            const unsigned long long b = atomicExch(&g_argmax_best, 0ull);
            const unsigned key = (unsigned) (b >> 32);
            const unsigned u = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
            io->out_token = (int) (0xFFFFFFFFu - (unsigned) (b & 0xFFFFFFFFu));
            io->out_logit = __uint_as_float(u);
            g_argmax_done = 0;
        }
    }
}
// draft head: rows of the lm_head gathered by token id; argmax index -> token id
__global__ void k_gather_rows(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst, const int * __restrict__ idx,
                              int row_words) {
    const int r = blockIdx.x;
    const uint32_t * s = src + (size_t) idx[r] * row_words;
    uint32_t * d = dst + (size_t) r * row_words;
    for (int i = threadIdx.x; i < row_words; i += blockDim.x) d[i] = s[i];
}
void gather_rows(const void * src, void * dst, const int * idx, int n, size_t row_bytes, cudaStream_t st) {
    k_gather_rows<<<n, 256, 0, st>>>((const uint32_t *) src, (uint32_t *) dst, idx, (int) (row_bytes / 4));
}
// ------------------------------------------------------------------ sampling
// One block per token. The top-K logits (K = top_k, at most SAMPLE_KMAX) by a radix select over ordered keys, sorted
// by (logit desc, id asc); softmax at temp; top_p and min_p cut the tail. With a draft token d (speculation, the draft
// is the MTP's greedy pick, a one-hot proposal): accept d with probability p(d), else draw from p with d removed. Both
// give exactly the distribution of plain sampling.
__device__ __forceinline__ unsigned okey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(1024) k_sample(const float * __restrict__ logits, int nv, StepIO * __restrict__ ios) {
    constexpr int CAP = 2 * SAMPLE_KMAX;
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_need;
    __shared__ unsigned long long cand[CAP];   // (key << 32) | ~id: sorting descending puts low ids first on ties
    __shared__ unsigned s_nc;
    __shared__ float prob[CAP];
    StepIO * io = ios + blockIdx.x;
    if (!(io->temp > 0.f)) return;
    const float * x = logits + (size_t) blockIdx.x * nv;
    const int t = threadIdx.x;
    const int K = io->top_k > 0 && io->top_k < SAMPLE_KMAX ? io->top_k : SAMPLE_KMAX;
    // radix select of the K-th largest key, 8 bits at a time
    if (t == 0) { s_prefix = 0; s_need = K; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        const unsigned pre = s_prefix;
        const unsigned hmask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int i = t; i < nv; i += 1024) {
            const unsigned k = okey(x[i]);
            if ((k & hmask) == pre) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t == 0) {
            unsigned need = s_need, b = 255;
            for (;; --b) {   // from the top bin down until the K-th key falls in bin b
                if (hist[b] >= need || b == 0) break;
                need -= hist[b];
            }
            s_prefix = pre | (b << shift);
            s_need = need;
        }
        __syncthreads();
    }
    const unsigned thr = s_prefix;   // the K-th largest key
    if (t == 0) s_nc = 0;
    __syncthreads();
    for (int i = t; i < nv; i += 1024) {
        const unsigned k = okey(x[i]);
        if (k >= thr) {
            const unsigned j = atomicAdd(&s_nc, 1u);
            if (j < CAP) cand[j] = ((unsigned long long) k << 32) | (0xFFFFFFFFu - (unsigned) i);
        }
    }
    __syncthreads();
    const int nc = min((int) s_nc, CAP);
    for (int i = nc + t; i < CAP; i += 1024) cand[i] = 0;
    __syncthreads();
    // bitonic sort, descending
    for (int size = 2; size <= CAP; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < CAP; i += 1024) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = cand[i], b = cand[j];
                    if (desc ? a < b : a > b) { cand[i] = b; cand[j] = a; }
                }
            }
            __syncthreads();
        }
    if (t != 0) return;
    const int n = min(nc, K);
    auto val = [&](int i) {
        const unsigned k = (unsigned) (cand[i] >> 32);
        return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
    };
    auto tok = [&](int i) { return (int) (0xFFFFFFFFu - (unsigned) (cand[i] & 0xFFFFFFFFu)); };
    const float inv_t = 1.f / io->temp, m = val(0);
    float sum = 0.f;
    for (int i = 0; i < n; ++i) { prob[i] = __expf((val(i) - m) * inv_t); sum += prob[i]; }
    int keep = n;
    {   // top_p: the smallest prefix whose mass reaches top_p; min_p: drop p < min_p · p_max
        const float tp = io->top_p > 0.f && io->top_p < 1.f ? io->top_p * sum : 2.f * sum;
        const float mp = io->min_p > 0.f ? io->min_p * prob[0] : 0.f;
        float c = 0.f;
        for (int i = 0; i < n; ++i) {
            if (i > 0 && (c >= tp || prob[i] < mp)) { keep = i; break; }
            c += prob[i];
        }
    }
    float tot = 0.f;
    for (int i = 0; i < keep; ++i) tot += prob[i];
    const int d = io->dnext;
    float u = io->u1;
    int skip = -1;
    if (d >= 0) {
        float pd = 0.f;
        for (int i = 0; i < keep; ++i) if (tok(i) == d) { pd = prob[i] / tot; skip = i; }
        if (u < pd) { io->out_token = d; return; }
        if (skip >= 0) tot -= prob[skip];
        u = io->u2;
    }
    const float target = u * tot;
    float c = 0.f;
    int pick = -1;
    for (int i = 0; i < keep; ++i) {
        if (i == skip) continue;
        c += prob[i];
        pick = i;
        if (c > target) break;
    }
    if (pick < 0) pick = 0;   // only the rejected draft was left (cannot happen unless keep = 1 and d was it)
    io->out_token = tok(pick);
}
void sample_tokens(const float * logits, int nv, int nt, StepIO * io, cudaStream_t st) { k_sample<<<nt, 1024, 0, st>>>(logits, nv, io); }
__global__ void k_remap_token(StepIO * io, const int * __restrict__ map) { io->out_token = map[io->out_token]; }
void remap_token(StepIO * io, const int * map, cudaStream_t st) { k_remap_token<<<1, 1, 0, st>>>(io, map); }

// MTP input: per token j and stream s, [rms(e)·enorm | rms(h_s)·hnorm_s] (4096) as q8_1. grid (4, nt), block 256.
// hs: h of token j at h + j*8192 (h_stride 1) or one h for all (0)
__global__ void __launch_bounds__(256) k_mtp_in(const float * __restrict__ emb, const float * __restrict__ h,
        int h_stride, const float * __restrict__ enorm, const float * __restrict__ hnorm, block_q8_1 * __restrict__ out) {
    __shared__ float sh[32];
    const int s = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const float * e = emb + (size_t) j * 8192;            // stream 0 of the embedding
    const float * hh = h + (size_t) j * h_stride * 8192 + s * 2048;
    float se = 0.0f, shh = 0.0f;
    for (int c = t; c < 2048; c += 256) { se += e[c] * e[c]; shh += hh[c] * hh[c]; }
    se = block_sum(se, sh);
    shh = block_sum(shh, sh);
    const float re = rsqrtf(se / 2048.0f + 1e-6f), rh = rsqrtf(shh / 2048.0f + 1e-6f);
    block_q8_1 * o = out + ((size_t) j * 4 + s) * 128;
    for (int c = t; c < 2048; c += 256) {
        warp_q8_1(e[c] * re * enorm[c], o + c / 32);
        warp_q8_1(hh[c] * rh * hnorm[s * 2048 + c], o + 64 + c / 32);
    }
}
__global__ void k_req_rows(float * __restrict__ dst, const float * __restrict__ src, const StepIO * __restrict__ io,
        int nt, int gather) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < nt; ++j) {
        if (gather) dst[(size_t) j * 8192 + e] = src[(size_t) io[j].req * 8192 + e];
        else        dst[(size_t) io[j].req * 8192 + e] = src[(size_t) j * 8192 + e];
    }
}
void req_rows(float * dst, const float * src, const StepIO * io, int nt, bool gather, cudaStream_t st) {
    k_req_rows<<<32, 256, 0, st>>>(dst, src, io, nt, gather ? 1 : 0);
}
void mtp_in(const float * emb, const float * h, const float * enorm, const float * hnorm, void * out, int nt,
            cudaStream_t st, int h_stride) {
    k_mtp_in<<<dim3(4, nt), 256, 0, st>>>(emb, h, h_stride, enorm, hnorm, (block_q8_1 *) out);
}

void argmax(const float * x, int n, StepIO * io, cudaStream_t st) { k_argmax<<<120, 256, 0, st>>>(x, n, io); }

// ------------------------------------------------------------------ fused MoE
// IQ dots reading their codebooks from shared memory (ggml's read them from global, which replays heavily in L1
// when a warp hits ~16 different lines per lookup)
// Expert weights of these types are stored split, per row: the block scales d first (half [blocks per row]), then
// the blocks without d. Rows keep their size; every block becomes 4-byte aligned, so the dots read whole ints
// (ggml's layout is 2-byte aligned and costs two 16-bit loads per int). Repacked at load by split_d().
struct sblock_iq2_xxs { uint16_t qs[QK_K/8]; };
struct sblock_iq2_xs  { uint16_t qs[QK_K/8]; uint8_t scales[QK_K/32]; };
struct sblock_iq2_s   { uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t scales[QK_K/32]; };
struct sblock_iq3_xxs { uint8_t qs[3*QK_K/8]; };
struct sblock_iq3_s   { uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t signs[QK_K/8]; uint8_t scales[IQ3S_N_SCALE]; };
static_assert(sizeof(sblock_iq2_xxs) == 64 && sizeof(sblock_iq2_xs) == 72 && sizeof(sblock_iq2_s) == 80 &&
              sizeof(sblock_iq3_xxs) == 96 && sizeof(sblock_iq3_s) == 108, "split block sizes");
template <int BPR>
static __device__ __forceinline__ float dot_q8_0_split(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
        int kbx, int iqs) {
    const int * qs = (const int *) ((const uint8_t *) vbq + 2 * BPR + kbx * 32);
    const int2 v2 = *(const int2 *) (qs + iqs);  // iqs even: 8-byte aligned
    int v[VDR_Q8_0_Q8_1_MMVQ] = {v2.x, v2.y};
    int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) u[i] = get_int_b4(bq8_1->qs, iqs + i);
    const half d = ((const half *) vbq)[kbx];
    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, d, __low2half(bq8_1->ds));
}
template <int BPR>
static __device__ __forceinline__ float dot_iq2_xxs_s(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
        int kbx, int iqs, const uint2 * __restrict__ g2) {
    const sblock_iq2_xxs * bq2 = (const sblock_iq2_xxs *) ((const uint8_t *) vbq + 2 * BPR + kbx * sizeof(sblock_iq2_xxs));
    const float dw = __half2float(((const half *) vbq)[kbx]);
    const int q2 = get_int_b4(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b4(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = g2[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        sumi = ggml_cuda_dp4a(grid0, get_int_b4(bq8_1[iqs / 2].qs, k0 + 0), sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        sumi = ggml_cuda_dp4a(grid1, get_int_b4(bq8_1[iqs / 2].qs, k0 + 1), sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    return dw * __low2float(bq8_1[iqs / 2].ds) * sumi;
}
template <int BPR>
static __device__ __forceinline__ float dot_iq3_s_s(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
        int kbx, int iqs, const uint32_t * __restrict__ g3) {
    const sblock_iq3_s * bq3 = (const sblock_iq3_s *) ((const uint8_t *) vbq + 2 * BPR + kbx * sizeof(sblock_iq3_s));
    const float dw = __half2float(((const half *) vbq)[kbx]);
    const int2 qs_packed = make_int2(get_int_b4(bq3->qs, iqs + 0), get_int_b4(bq3->qs, iqs + 1));
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b4(bq3->signs, iqs / 2);
    const uint8_t * sp = (const uint8_t *) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int gx = g3[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const int gy = g3[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
        const int signs0 = __vcmpne4(((sp[l0 / 2] & 0x03) << 7) | ((sp[l0 / 2] & 0x0C) << 21), 0);
        const int signs1 = __vcmpne4(((sp[l0 / 2] & 0x30) << 3) | ((sp[l0 / 2] & 0xC0) << 17), 0);
        sumi = ggml_cuda_dp4a(__vsub4(gx ^ signs0, signs0), get_int_b4(bq8_1[iqs / 2].qs, l0 + 0), sumi);
        sumi = ggml_cuda_dp4a(__vsub4(gy ^ signs1, signs1), get_int_b4(bq8_1[iqs / 2].qs, l0 + 1), sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return dw * __low2float(bq8_1[iqs / 2].ds) * sumi;
}
template <int BPR>
static __device__ __forceinline__ float dot_iq2_xs_s(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
        int kbx, int iqs, const uint2 * __restrict__ g) {
    const sblock_iq2_xs * bq2 = (const sblock_iq2_xs *) ((const uint8_t *) vbq + 2 * BPR + kbx * sizeof(sblock_iq2_xs));
    const float dw = __half2float(((const half *) vbq)[kbx]);
    const int2 q2_packed = make_int2(get_int_b4(bq2->qs, iqs + 0), get_int_b4(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = g[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) { sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0); sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0); }
        else        { sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1); sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1); }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return dw * __low2float(bq8_1[iqs / 2].ds) * sumi;
}
template <int BPR>
static __device__ __forceinline__ float dot_iq2_s_s(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
        int kbx, int iqs, const uint2 * __restrict__ g) {
    const sblock_iq2_s * bq2 = (const sblock_iq2_s *) ((const uint8_t *) vbq + 2 * BPR + kbx * sizeof(sblock_iq2_s));
    const float dw = __half2float(((const half *) vbq)[kbx]);
    const int qs_packed = get_int_b4(bq2->qs, iqs / 2);
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b4(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t * sp = (const uint8_t *) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 gp = g[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const int signs0 = __vcmpne4(((sp[l0 / 2] & 0x03) << 7) | ((sp[l0 / 2] & 0x0C) << 21), 0);
        const int signs1 = __vcmpne4(((sp[l0 / 2] & 0x30) << 3) | ((sp[l0 / 2] & 0xC0) << 17), 0);
        const int grid_l = __vsub4((int) gp.x ^ signs0, signs0);
        const int grid_h = __vsub4((int) gp.y ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) { sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0); sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0); }
        else        { sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1); sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1); }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return dw * __low2float(bq8_1[iqs / 2].ds) * sumi;
}
template <int BPR>
static __device__ __forceinline__ float dot_iq3_xxs_s(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
        int kbx, int iqs, const uint32_t * __restrict__ g) {
    const sblock_iq3_xxs * bq3 = (const sblock_iq3_xxs *) ((const uint8_t *) vbq + 2 * BPR + kbx * sizeof(sblock_iq3_xxs));
    const float dw = __half2float(((const half *) vbq)[kbx]);
    const int2 q3_packed = make_int2(get_int_b4(bq3->qs, iqs), get_int_b4(bq3->qs, iqs + 1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b4(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int gx = g[q3[l0 + 0]], gy = g[q3[l0 + 1]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        sumi = ggml_cuda_dp4a(__vsub4(gx ^ signs0, signs0), get_int_b4(bq8_1[iqs / 2].qs, l0 + 0), sumi);
        sumi = ggml_cuda_dp4a(__vsub4(gy ^ signs1, signs1), get_int_b4(bq8_1[iqs / 2].qs, l0 + 1), sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return dw * __low2float(bq8_1[iqs / 2].ds) * sumi;
}

// per-type codebook copied to shared memory (bytes; 16 for types without one)
template <int T> struct Grid { static constexpr int bytes = 16; static __device__ const void * src() { return nullptr; } };
template <> struct Grid<T_IQ2_XXS> { static constexpr int bytes = 2048; static __device__ const void * src() { return iq2xxs_grid; } };
template <> struct Grid<T_IQ2_XS>  { static constexpr int bytes = 4096; static __device__ const void * src() { return iq2xs_grid; } };
template <> struct Grid<T_IQ2_S>   { static constexpr int bytes = 8192; static __device__ const void * src() { return iq2s_grid; } };
template <> struct Grid<T_IQ3_XXS> { static constexpr int bytes = 1024; static __device__ const void * src() { return iq3xxs_grid; } };
template <> struct Grid<T_IQ3_S>   { static constexpr int bytes = 2048; static __device__ const void * src() { return iq3s_grid; } };
template <int T> static constexpr bool kNeedsGrid = Grid<T>::bytes > 16;
template <int T>
static __device__ __forceinline__ void load_grid(uint4 * dst) {
    if constexpr (kNeedsGrid<T>) {
        const uint4 * s = (const uint4 *) Grid<T>::src();
        for (int i = threadIdx.x; i < Grid<T>::bytes / 16; i += blockDim.x) dst[i] = s[i];
    }
}
template <int T> static constexpr bool kSplit = T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS ||
                                                 T == T_IQ3_S || T == T_Q8_0;
// W: the row; BPR: blocks per row
template <int T, int BPR>
static __device__ __forceinline__ float sdot(const void * W, const block_q8_1 * xb, int kbx, int iqs, const void * g) {
    if constexpr (T == T_IQ2_XXS) return dot_iq2_xxs_s<BPR>(W, xb, kbx, iqs, (const uint2 *) g);
    else if constexpr (T == T_IQ2_XS) return dot_iq2_xs_s<BPR>(W, xb, kbx, iqs, (const uint2 *) g);
    else if constexpr (T == T_IQ2_S) return dot_iq2_s_s<BPR>(W, xb, kbx, iqs, (const uint2 *) g);
    else if constexpr (T == T_IQ3_XXS) return dot_iq3_xxs_s<BPR>(W, xb, kbx, iqs, (const uint32_t *) g);
    else if constexpr (T == T_IQ3_S) return dot_iq3_s_s<BPR>(W, xb, kbx, iqs, (const uint32_t *) g);
    else if constexpr (T == T_Q8_0) return dot_q8_0_split<BPR>(W, xb, kbx, iqs);
    else return QTr<T>::dot(W, xb, kbx, iqs);
}

// row dot for TPR lanes of one row: W row base, x q8_1, ncols
// fully unrolled (NCOLS is a compile-time constant), so a lane issues all its weight loads before it needs them;
// the sum runs in the same kbx order as a rolled loop
template <int T, int TPR, int NCOLS>
static __device__ __forceinline__ float row_dot(const uint8_t * W, const block_q8_1 * x, int lane, const void * sg) {
    constexpr int qk = QTr<T>::qk, qi = QTr<T>::qi, vdr = QTr<T>::vdr, tpb = qi / vdr, bpi = TPR / tpb;
    static_assert(TPR >= tpb, "TPR too small");
    constexpr int bpr = NCOLS / qk, its = (bpr + bpi - 1) / bpi;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < its; ++i) {
        const int kbx = lane / tpb + i * bpi;
        if (bpr % bpi == 0 || kbx < bpr) s += sdot<T, bpr>(W, x + kbx * (qk / QK8_1), kbx, vdr * (lane % tpb), sg);
    }
    return s;
}
template <int T, int TPR, int NCOLS>
static __device__ __forceinline__ void row_dot2(const uint8_t * Wa, const uint8_t * Wb, const block_q8_1 * x,
        int lane, float & sa, float & sb, const void * sg) {
    constexpr int qk = QTr<T>::qk, qi = QTr<T>::qi, vdr = QTr<T>::vdr, tpb = qi / vdr, bpi = TPR / tpb;
    static_assert(TPR >= tpb, "TPR too small");
    constexpr int bpr = NCOLS / qk, its = (bpr + bpi - 1) / bpi;
#pragma unroll
    for (int i = 0; i < its; ++i) {
        const int kbx = lane / tpb + i * bpi;
        if (bpr % bpi == 0 || kbx < bpr) {
            const block_q8_1 * xb = x + kbx * (qk / QK8_1);
            sa += sdot<T, bpr>(Wa, xb, kbx, vdr * (lane % tpb), sg);
            sb += sdot<T, bpr>(Wb, xb, kbx, vdr * (lane % tpb), sg);
        }
    }
}
// the same row against NP activation vectors (x + c*XC): written as one pass so the compiler loads and decodes each
// weight int once for all NP dots. Per vector, the same sum in the same order as row_dot / row_dot2.
template <int T, int TPR, int NCOLS, int NP, int XC>
static __device__ __forceinline__ void row_dotN(const uint8_t * W, const block_q8_1 * x, int lane, float (&s)[NP],
                                                const void * sg) {
    constexpr int qk = QTr<T>::qk, qi = QTr<T>::qi, vdr = QTr<T>::vdr, tpb = qi / vdr, bpi = TPR / tpb;
    static_assert(TPR >= tpb, "TPR too small");
    constexpr int bpr = NCOLS / qk, its = (bpr + bpi - 1) / bpi;
#pragma unroll
    for (int i = 0; i < its; ++i) {
        const int kbx = lane / tpb + i * bpi;
        if (bpr % bpi == 0 || kbx < bpr) {
#pragma unroll
            for (int c = 0; c < NP; ++c)
                s[c] += sdot<T, bpr>(W, x + c * XC + kbx * (qk / QK8_1), kbx, vdr * (lane % tpb), sg);
        }
    }
}
template <int T, int TPR, int NCOLS, int NP, int XC>
static __device__ __forceinline__ void row_dot2N(const uint8_t * Wa, const uint8_t * Wb, const block_q8_1 * x,
        int lane, float (&sa)[NP], float (&sb)[NP], const void * sg) {
    constexpr int qk = QTr<T>::qk, qi = QTr<T>::qi, vdr = QTr<T>::vdr, tpb = qi / vdr, bpi = TPR / tpb;
    static_assert(TPR >= tpb, "TPR too small");
    constexpr int bpr = NCOLS / qk, its = (bpr + bpi - 1) / bpi;
#pragma unroll
    for (int i = 0; i < its; ++i) {
        const int kbx = lane / tpb + i * bpi;
        if (bpr % bpi == 0 || kbx < bpr) {
#pragma unroll
            for (int c = 0; c < NP; ++c) {
                const block_q8_1 * xb = x + c * XC + kbx * (qk / QK8_1);
                sa[c] += sdot<T, bpr>(Wa, xb, kbx, vdr * (lane % tpb), sg);
                sb[c] += sdot<T, bpr>(Wb, xb, kbx, vdr * (lane % tpb), sg);
            }
        }
    }
}
// sum over a group of TPR lanes (every lane of the group gets it). TPR > 32: warps meet in shared memory, so all
// threads of the block must call it together.
template <int TPR>
static __device__ __forceinline__ float group_sum(float a, float * red) {
    if constexpr (TPR <= 32) {
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o, TPR);
        return a;
    } else {
        a = warp_sum(a);
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) red[w] = a;
        __syncthreads();
        constexpr int WPG = TPR / 32;
        const int g0 = (w / WPG) * WPG;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < WPG; ++k) s += red[g0 + k];
        __syncthreads();
        return s;
    }
}
#ifndef MOE_GU_TS
#define MOE_GU_TS 64   // shared gate/up: 64 lanes a row, 4 rows a block (~17 KB, like an expert block)
#endif
#ifndef MOE_D_TS
#define MOE_D_TS 16    // shared down: 16 lanes a row, 16 rows a block (~9 KB)
#endif
#ifndef MOE_D_RS
#define MOE_D_RS 1
#endif
#ifndef MOE_GU_TE
#define MOE_GU_TE 32   // routed gate/up: lanes a row (swept: 32 best)
#endif
#ifndef MOE_GU_RE
#define MOE_GU_RE 1    // routed gate/up: rows a lane group
#endif
#ifndef MOE_D_TE
#define MOE_D_TE 8     // routed down: lanes a row (raised to the type minimum; swept: 8 best)
#endif
#ifndef MOE_D_RE
#define MOE_D_RE 4     // routed down: rows a lane group (swept: 4 best)
#endif

// RPG rows per lane group, each against NP activation vectors; dst[base[c] + row] gets entry c's result
template <int T, int TPR, int RPG, int NCOLS, bool GU, int NP>
static __device__ __forceinline__ void moe_rows(const uint8_t * A, const uint8_t * B, size_t rb, int row0,
        const block_q8_1 * x, const int * base, float * dst, const void * sg, float * red) {
    // A, B: the tile's first row (global memory or the block's shared copy); row0: its row index for the output
    constexpr int XC = NCOLS / QK8_1;
    const int lane = threadIdx.x % TPR, grp = threadIdx.x / TPR;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const int lr = r * (256 / TPR) + grp, row = row0 + lr;
        float a[NP], b[NP];
#pragma unroll
        for (int c = 0; c < NP; ++c) a[c] = b[c] = 0.0f;
        if (GU) row_dot2N<T, TPR, NCOLS, NP, XC>(A + (size_t) lr * rb, B + (size_t) lr * rb, x, lane, a, b, sg);
        else    row_dotN<T, TPR, NCOLS, NP, XC>(A + (size_t) lr * rb, x, lane, a, sg);
#pragma unroll
        for (int c = 0; c < NP; ++c) {
            a[c] = group_sum<TPR>(a[c], red);
            if (GU) b[c] = group_sum<TPR>(b[c], red);
        }
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NP; ++c) dst[base[c] + row] = GU ? silu_f(a[c]) * b[c] : a[c];
        }
    }
}

// MoE matvecs sized for one wave on Turing (1024 threads/SM). Block 256 threads; shared-expert blocks first
// (heavier per thread), then 8 expert slots. A group of TPR lanes owns RPG rows of one matrix.
// GU: gate+up (2048 cols, 512 rows), h = silu(g)·u -> hf f32.  !GU: down (512 cols, 2048 rows) from hf.
template <int T, int TS, int TPR_E, int RPG_E, int TPR_S, int RPG_S, bool GU, int NPM>
__global__ void __launch_bounds__(256) k_moe(const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb,
        size_t e_row, size_t e_stride, const uint8_t * __restrict__ sa, const uint8_t * __restrict__ sb, size_t s_row,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ xg, float * __restrict__ hf,
        float * __restrict__ out, int nt) {
    // nt tokens: xg [nt][64 blocks], ids [nt][8], hf [nt][9][512], out [nt][9][2048]. Shared-expert blocks serve all
    // tokens (one weight read); each (token, expert) pair has its own blocks. Per token, the same arithmetic as nt = 1.
    constexpr int NCOLS = GU ? 2048 : 512, NROWS = GU ? 512 : 2048;
    constexpr int RPB_S = 256 / TPR_S * RPG_S, RPB_E = 256 / TPR_E * RPG_E;
    constexpr int NB_S = NROWS / RPB_S, NB_E = NROWS / RPB_E;
    static_assert(NROWS % RPB_S == 0 && NROWS % RPB_E == 0, "rows per block");
    __shared__ block_q8_1 hq[GU ? 1 : 16 * NPM];
    __shared__ uint4 sgr[Grid<T>::bytes / 16];
    __shared__ block_q8_1 xs[GU ? 64 * NPM : 1];
    __shared__ float red[8];
    __shared__ int s_pair[NT_MAX];            // (token, slot) entries routed to this block's expert: token*8 + slot
    __shared__ int s_np, s_eid, s_base[NT_MAX];
    const int t = threadIdx.x;
    const bool shb = (int) blockIdx.x < NB_S;
    // routed blocks: one per (distinct expert u, row tile). The step's nt*8 (token, slot) entries are grouped by
    // expert, so an expert used by several tokens has its weights read once; blocks past the distinct count exit.
    const int u = shb ? 0 : ((int) blockIdx.x - NB_S) / NB_E;
    if (!shb && NPM == 1) {  // one token: its 8 experts are distinct
        if (t == 0) { s_eid = ids[u]; s_pair[0] = u; s_np = 1; }
        __syncthreads();
    } else if (!shb) {
        if (t < 32) {
            const int n = nt * 8;
            const int id = t < n ? ids[t] : -1 - t;
            const unsigned same = __match_any_sync(0xffffffffu, id);
            const bool lead = t < n && (__ffs(same) - 1) == t;
            const unsigned leads = __ballot_sync(0xffffffffu, lead);
            if (lead && __popc(leads & ((1u << t) - 1)) == u) {
                s_eid = id;
                int np = 0;
                for (unsigned m = same; m; m &= m - 1) s_pair[np++] = __ffs(m) - 1;
                s_np = np;
            }
            if (t == 0 && u >= __popc(leads)) s_np = 0;
        }
        __syncthreads();
        if (s_np == 0) return;
    }
    // this block's weight tile: RPB contiguous rows of A (and of B for gate/up)
    const size_t rb = shb ? s_row : e_row;
    const int row0 = shb ? (int) blockIdx.x * RPB_S : (((int) blockIdx.x - NB_S) % NB_E) * RPB_E;
    const size_t eoff = shb ? 0 : (size_t) s_eid * e_stride;
    const uint8_t * gA = (shb ? sa : wa + eoff) + (size_t) row0 * rb;
    const uint8_t * gB = GU ? (shb ? sb : wb + eoff) + (size_t) row0 * rb : nullptr;
    const int np = shb ? nt : s_np;           // dot products per weight row: tokens (shared) or entries (routed)
    if (t < np) {  // where entry t's results go: hf [nt][9][512] or out [nt][9][2048]
        const int tk = shb ? t : s_pair[t] / 8, sl = shb ? 8 : s_pair[t] % 8;
        s_base[t] = GU ? tk * 4608 + sl * 512 : tk * 18432 + sl * 2048;
    }
    if (kNeedsGrid<T>) load_grid<T>(sgr);
    // the activations of each entry into shared memory (x of its token; for down, its h quantized)
    if (GU) {  // keeps the global load queue for weights
        constexpr int W = 64 * (int) sizeof(block_q8_1) / 4;
        for (int c = 0; c < np; ++c) {
            const int tk = shb ? c : s_pair[c] / 8;
            const int * src = (const int *) (xg + tk * 64);
            int * dst = (int *) (xs + c * 64);
            for (int i = t; i < W; i += 256) dst[i] = src[i];
        }
        __syncthreads();
    }
    const block_q8_1 * x = GU ? xs : xg;
    if (!GU) {
        const int w = t >> 5, ln = t & 31;
        for (int c = 0; c < np; ++c) {
            const int hrow = shb ? c * 4608 + 8 * 512 : (s_pair[c] / 8) * 4608 + (s_pair[c] % 8) * 512;
#pragma unroll
            for (int k = 0; k < 2; ++k)
                warp_q8_1(hf[hrow + (k * 8 + w) * 32 + ln], hq + c * 16 + k * 8 + w);
        }
        __syncthreads();
        x = hq;
    }
    float * dst = GU ? hf : out;
    const uint8_t * A = gA, * B = gB;
    // NPM = the step's token count: a kernel only holds the variants it can need (registers, occupancy)
#define MOE_NP(TT, TPR, RPG, A, B, RB, ROW0) \
    if (NPM == 1 || np == 1) moe_rows<TT, TPR, RPG, NCOLS, GU, 1>(A, B, RB, ROW0, x, s_base, dst, sgr, red); \
    else if (NPM == 2 || np == 2) moe_rows<TT, TPR, RPG, NCOLS, GU, (NPM >= 2 ? 2 : 1)>(A, B, RB, ROW0, x, s_base, dst, sgr, red); \
    else if (NPM == 3 || np == 3) moe_rows<TT, TPR, RPG, NCOLS, GU, (NPM >= 3 ? 3 : 1)>(A, B, RB, ROW0, x, s_base, dst, sgr, red); \
    else moe_rows<TT, TPR, RPG, NCOLS, GU, (NPM >= 4 ? 4 : 1)>(A, B, RB, ROW0, x, s_base, dst, sgr, red);
    static_assert(NT_MAX == 4, "MOE_NP covers 1..4 entries");
    if (shb) {
        MOE_NP(TS, TPR_S, RPG_S, A, B, rb, row0)
    } else {
        MOE_NP(T, TPR_E, RPG_E, A, B, rb, row0)
    }
#undef MOE_NP
}

template <int T> struct MinTpr { static constexpr int v = QTr<T>::qi / QTr<T>::vdr < 4 ? 4 : QTr<T>::qi / QTr<T>::vdr; };

template <int T>
static void launch_moe_gu(const MoeArgs & m, cudaStream_t st) {
    constexpr int TE = MinTpr<T>::v < MOE_GU_TE ? MOE_GU_TE : MinTpr<T>::v, RE = MOE_GU_RE, TS = MOE_GU_TS;
    const int nb = 512 / (256 / TS) + m.nt * 8 * (512 / (256 / TE * RE));
#define L(N) k_moe<T, T_Q8_0, TE, RE, TS, 1, true, N><<<nb, 256, 0, st>>>(m.eg, m.eu, m.e_row_gu, m.e_stride_gu, \
        m.sg, m.su, m.s_row_gu, m.ids, (const block_q8_1 *) m.x, m.hf, nullptr, m.nt)
    switch (m.nt) { case 1: L(1); break; case 2: L(2); break; case 3: L(3); break; default: L(4); }
#undef L
}
template <int T>
static void launch_moe_down(const MoeArgs & m, cudaStream_t st) {
    constexpr int TE = MinTpr<T>::v < MOE_D_TE ? MOE_D_TE : MinTpr<T>::v, RE = MOE_D_RE, TS = MOE_D_TS, RS = MOE_D_RS;
    const int nb = 2048 / (256 / TS * RS) + m.nt * 8 * (2048 / (256 / TE * RE));
#define L(N) k_moe<T, T_Q8_0, TE, RE, TS, RS, false, N><<<nb, 256, 0, st>>>(m.ed, nullptr, m.e_row_d, m.e_stride_d, \
        m.sd, nullptr, m.s_row_d, m.ids, nullptr, m.hf, m.out, m.nt)
    switch (m.nt) { case 1: L(1); break; case 2: L(2); break; case 3: L(3); break; default: L(4); }
#undef L
}
#define MOE_TYPES(X) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) X(T_Q2_K) X(T_Q3_K) X(T_IQ2_XXS) X(T_IQ2_XS) X(T_IQ2_S) \
                     X(T_IQ3_XXS) X(T_IQ3_S) X(T_IQ1_S) X(T_IQ1_M) X(T_IQ4_XS) X(T_Q8_0)
// bandwidth probe: read n16 uint4 (sum into one word so the loads stay)
__global__ void k_stream(const uint4 * __restrict__ p, size_t n16, unsigned * out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x9E3779B9u) *out = a;
}
void stream_read(const void * p, size_t bytes, int blocks, unsigned * out, cudaStream_t st) {
    k_stream<<<blocks, 256, 0, st>>>((const uint4 *) p, bytes / 16, out);
}

bool moe_ffn(const MoeArgs & m, cudaStream_t st, int which) {
    if (which != 2)
    switch (m.t_gu) {
#define C(TT) case TT: launch_moe_gu<TT>(m, st); break;
        MOE_TYPES(C)
#undef C
        default: return false;
    }
    if (which != 1)
    switch (m.t_d) {
#define C(TT) case TT: launch_moe_down<TT>(m, st); break;
        MOE_TYPES(C)
#undef C
        default: return false;
    }
    return true;
}
bool moe_ffn(const MoeArgs & m, cudaStream_t st) {
    switch (m.t_gu) {
#define C(TT) case TT: launch_moe_gu<TT>(m, st); break;
        MOE_TYPES(C)
#undef C
        default: return false;
    }
    switch (m.t_d) {
#define C(TT) case TT: launch_moe_down<TT>(m, st); break;
        MOE_TYPES(C)
#undef C
        default: return false;
    }
    return true;
}

// ------------------------------------------------------------------ router + top-k (last block finishes)
static __device__ void topk_warp(const float * logits, int * ids, float * w) {
    const int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __ldcg(logits + lane * 8 + j);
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
    if (lane == 8) w[8] = sigm(__ldcg(logits + 256));
}

// grid 257 (rows: 256 experts + shared gate), block 128
// nc tokens: x [nc][2048], logits [nc][260], ids [nc][8], w [nc][9]
__global__ void __launch_bounds__(128) k_router(const float * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ logits, unsigned * __restrict__ counter, int * __restrict__ ids, float * __restrict__ w,
        int nc) {
    __shared__ float red[4][4];
    __shared__ bool last;
    const int row = blockIdx.x;
    const float4 * wr = (const float4 *) (W + (size_t) row * 2048);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = threadIdx.x; i < 512; i += 128) {
        const float4 a = wr[i];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= nc) break;
            const float4 v = ((const float4 *) (x + c * 2048))[i];
            s[c] += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c >= nc) break;
        const float v = warp_sum(s[c]);
        if ((threadIdx.x & 31) == 0) red[c][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int c = 0; c < nc; ++c) logits[c * 260 + row] = red[c][0] + red[c][1] + red[c][2] + red[c][3];
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (last && threadIdx.x < 32) {
        __threadfence();
        for (int c = 0; c < nc; ++c) topk_warp(logits + c * 260, ids + c * 8, w + c * 9);
        if (threadIdx.x == 0) *counter = 0;
    }
}
void router_topk(const void * W257, const float * x, float * logits, unsigned * counter, int * ids, float * w,
        cudaStream_t st, int nc) {
    k_router<<<257, 128, 0, st>>>((const float *) W257, x, logits, counter, ids, w, nc);
}

// ------------------------------------------------------------------ hyper-connection mixer, wide version
// combine + per-stream q8_1 of (v * w_norm) + sum of squares. grid 64, block 128 (4 streams × 32 channels)
// HC mixer for nc tokens. Per token: res [8192], y (mode 1: [2048], mode 2: [9][2048]), moe_w [9], raw [260],
// xa (A8: int8 [8192] + float [256]) 9216 bytes, part [260] (256 group sums + rs[4]), x [2048], xq [64 blocks].
// Each token is computed exactly as with nc = 1 (same order of operations).
__global__ void __launch_bounds__(128) k_hc_combine(float * __restrict__ res, const float * __restrict__ y,
        const float * __restrict__ moe_w, const float * __restrict__ raw260, int mode, const float * __restrict__ wn,
        uint8_t * __restrict__ xa, float * __restrict__ ss, int ys) {
    const int tk = blockIdx.y;
    res += tk * 8192; y += tk * ys; moe_w += tk * 9; raw260 += tk * 260; xa += tk * 9216; ss += tk * 260;
    const int s = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = blockIdx.x * 32 + lane;
    const int i = s * 2048 + c;
    float v = res[i];
    if (mode == 1) {
        v += 2.0f * sigm(raw260[256 + s] * 0.25f) * y[c];
    } else if (mode == 2) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 9; ++k) acc += moe_w[k] * y[k * 2048 + c];
        v += 2.0f * sigm(raw260[256 + s] * 0.25f) * acc;
    }
    if (mode) res[i] = v;
    // v·wn quantised into the aligned A8 layout: int8 [8192] then float scales [256]
    {
        const float u = v * wn[i];
        const float amax = warp_max(fabsf(u));
        const float d = amax / 127.0f;
        ((int8_t *) xa)[i] = amax == 0.0f ? 0 : (int8_t) roundf(u / d);
        if (lane == 0) ((float *) (xa + 8192))[i / 32] = d;
    }
    // Σv² per 32-element group; consumers add the 64 groups of a stream in a fixed order (deterministic)
    const float q = warp_sum(v * v);
    if (lane == 0) ss[s * 64 + blockIdx.x] = q;
}

// ------------------------------------------------------------------ HC mixer weights, repacked at load
// Q8_0 blocks (34 bytes) are only 2-byte aligned. Repacked in place into: int8 [rows][cols] then half [rows][cols/32]
// (same size), so rows load as 16-byte vectors.
__global__ void k_repack_q8_0(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int nrows, int ncols) {
    const int nb = ncols / 32;
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (long long) nrows * nb) return;
    const block_q8_0 * sb = (const block_q8_0 *) src + b;
    int8_t * q = (int8_t *) dst + b * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) q[k] = sb->qs[k];
    ((half *) (dst + (size_t) nrows * ncols))[b] = sb->d;
}
// MoE weights of the split types: per row, block scales first, then the blocks without them (see sblock_*)
__global__ void k_split_d(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, long long nblk, int bpr, int bs) {
    const long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const long long r = b / bpr;
    const int k = (int) (b % bpr);
    const uint8_t * sb = src + b * bs;
    uint8_t * row = dst + r * bpr * bs;
    row[2 * k] = sb[0];
    row[2 * k + 1] = sb[1];
    uint8_t * db = row + 2 * bpr + (size_t) k * (bs - 2);
    for (int i = 2; i < bs; ++i) db[i - 2] = sb[i];
}
bool moe_split_type(int type) {
    return type == T_IQ2_XXS || type == T_IQ2_XS || type == T_IQ2_S || type == T_IQ3_XXS || type == T_IQ3_S || type == T_Q8_0;
}
void split_d(void * w, long long nrows, int ncols, int type, cudaStream_t st) {
    int bs = 0, qk = QK_K;
    switch (type) {
        case T_IQ2_XXS: bs = sizeof(block_iq2_xxs); break;
        case T_IQ2_XS:  bs = sizeof(block_iq2_xs); break;
        case T_IQ2_S:   bs = sizeof(block_iq2_s); break;
        case T_IQ3_XXS: bs = sizeof(block_iq3_xxs); break;
        case T_IQ3_S:   bs = sizeof(block_iq3_s); break;
        case T_Q8_0:    bs = sizeof(block_q8_0); qk = 32; break;
        default: return;
    }
    const int bpr = ncols / qk;
    const long long nblk = nrows * bpr;
    const size_t nbytes = (size_t) nblk * bs;
    void * tmp = nullptr;
    cudaMalloc(&tmp, nbytes);
    cudaMemcpyAsync(tmp, w, nbytes, cudaMemcpyDeviceToDevice, st);
    k_split_d<<<(unsigned) ((nblk + 255) / 256), 256, 0, st>>>((const uint8_t *) tmp, (uint8_t *) w, nblk, bpr, bs);
    cudaStreamSynchronize(st);
    cudaFree(tmp);
}
void repack_q8_0(void * w, int nrows, int ncols, cudaStream_t st) {
    const size_t nbytes = (size_t) nrows * ncols / 32 * 34;
    void * tmp = nullptr;
    cudaMalloc(&tmp, nbytes);
    cudaMemcpyAsync(tmp, w, nbytes, cudaMemcpyDeviceToDevice, st);
    const long long nblk = (long long) nrows * ncols / 32;
    k_repack_q8_0<<<(unsigned) ((nblk + 255) / 256), 256, 0, st>>>((const uint8_t *) tmp, (uint8_t *) w, nrows, ncols);
    cudaStreamSynchronize(st);
    cudaFree(tmp);
}

static __device__ __forceinline__ int dp4a_16(const int4 a, const int4 b, int acc) {
    acc = __dp4a(a.x, b.x, acc); acc = __dp4a(a.y, b.y, acc);
    acc = __dp4a(a.z, b.z, acc); return __dp4a(a.w, b.w, acc);
}

// raw[row] = Σ_s rs_s · (W_di[row, s] · xw_s). W repacked [260][8192] int8 + half [260][256]; x in A8 layout.
// grid 260, block 256: thread t owns the 32 columns of block t (stream t/64). The weights are read once for nc tokens.
// grid 260/RPB, block 256: thread t owns the 32 columns of block t (stream t/64) for all RPB rows of the block, so it
// loads each token's 32 activations once. The weights are read once for nc tokens.
template <int NC, int RPB>  // tokens: compile-time, so the per-token loops unroll and their loads issue together
__global__ void __launch_bounds__(256) k_hc_di2(const uint8_t * __restrict__ W, const uint8_t * __restrict__ xa,
        float * __restrict__ ss, float * __restrict__ raw) {
    constexpr int nc = NC;
    __shared__ float red[RPB][NC][8];
    __shared__ float rs[NC][4];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int row0 = blockIdx.x * RPB;
    int4 x0[NC], x1[NC];
    float dx[NC];
#pragma unroll
    for (int c = 0; c < nc; ++c) {
        const uint8_t * xc = xa + c * 9216;
        const int4 * xp = (const int4 *) (xc + t * 32);
        x0[c] = xp[0]; x1[c] = xp[1];
        dx[c] = ((const float *) (xc + 8192))[t];
    }
    if (w < 4) {  // rs per token from the 256 group sums, fixed order
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            const float a = warp_sum(ss[c * 260 + w * 64 + lane] + ss[c * 260 + w * 64 + 32 + lane]);
            if (lane == 0) rs[c][w] = rsqrtf(a / 2048.0f + 1e-6f);
        }
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        const int row = row0 + r;
        const int4 * wp = (const int4 *) (W + (size_t) row * 8192 + t * 32);
        const int4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
        const float dw = __half2float(((const half *) (W + (size_t) 260 * 8192))[row * 256 + t]);
#pragma unroll
        for (int c = 0; c < nc; ++c) {
            float acc = (float) dp4a_16(w1, x1[c], dp4a_16(w0, x0[c], 0)) * dw * dx[c];
            acc = warp_sum(acc);
            if (lane == 0) red[r][c][w] = acc;
        }
    }
    __syncthreads();
    if (t < RPB * nc) {
        const int r = t / nc, c = t % nc, row = row0 + r;
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) v += (red[r][c][2 * s] + red[r][c][2 * s + 1]) * rs[c][s];
        raw[c * 260 + row] = v;
        if (row == 0) {  // for k_up_mix3
#pragma unroll
            for (int s = 0; s < 4; ++s) ss[c * 260 + 256 + s] = rs[c][s];
        }
    }
}
#ifndef HC_DI_RPB
#define HC_DI_RPB 2
#endif

// x[c] = ¼ Σ_s xn[s,c] σ(W_up[s*2048+c] · silu(raw/4)). W repacked [8192][256] int8 + half [8192][8].
// grid 64, block 1024: warp w owns channel ch; lane = stream (lane/8) × 32-column part (lane%8).
template <int NC>
__global__ void __launch_bounds__(1024) k_up_mix3(const uint8_t * __restrict__ W, const float * __restrict__ raw,
        const float * __restrict__ res, const float * __restrict__ wn, const float * __restrict__ ss,
        float * __restrict__ x, block_q8_1 * __restrict__ xq) {
    constexpr int nc = NC;
    __shared__ __align__(16) float lo[NC][8 * 36];  // stride 36: the 8 parts' float4 reads hit distinct banks
    __shared__ float mx[4][32];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int ch = blockIdx.x * 32 + w;
    const int s = lane >> 3, part = lane & 7;
    const int row = s * 2048 + ch;
    const int4 * wp = (const int4 *) (W + (size_t) row * 256 + part * 32);
    const int4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
    const float dw = __half2float(((const half *) (W + (size_t) 8192 * 256))[row * 8 + part]);
    if (t < nc * 256) {  // one entry per thread (all 1024 threads at 4 tokens): the barrier below waits less
        const int c = t >> 8, j = t & 255;
        lo[c][(j >> 5) * 36 + (j & 31)] = silu_f(raw[c * 260 + j] * 0.25f);
    }
    // the 32 weights as floats, once for all tokens (int->float is quarter rate on Turing); bytes by shifts:
    // taking the address of a register array would put it in local memory
    float wf[32];
    {
        const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wf[4 * k + 0] = (float) ((wv[k] << 24) >> 24); wf[4 * k + 1] = (float) ((wv[k] << 16) >> 24);
            wf[4 * k + 2] = (float) ((wv[k] << 8) >> 24);  wf[4 * k + 3] = (float) (wv[k] >> 24);
        }
    }
    // lane c*4+k: token c's res·rs·wn of stream k for this channel, loaded before the loop (all tokens at once)
    float pre = 0.0f;
    if (lane < 4 * nc) {
        const int c = lane >> 2, k = lane & 3;
        pre = res[c * 8192 + k * 2048 + ch] * ss[c * 260 + 256 + k] * wn[k * 2048 + ch];
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < nc; ++c) {
        const float4 * l4 = (const float4 *) (lo[c] + part * 36);
        float d = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 l = l4[k];
            d += wf[4 * k] * l.x + wf[4 * k + 1] * l.y + wf[4 * k + 2] * l.z + wf[4 * k + 3] * l.w;
        }
        d *= dw;
        d += __shfl_xor_sync(0xffffffff, d, 4);
        d += __shfl_xor_sync(0xffffffff, d, 2);
        d += __shfl_xor_sync(0xffffffff, d, 1);
        float g[4], p[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { g[k] = __shfl_sync(0xffffffff, d, k * 8); p[k] = __shfl_sync(0xffffffff, pre, c * 4 + k); }
        if (lane == 0) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) m += p[k] * sigm(g[k]);
            m *= 0.25f;
            x[c * 2048 + ch] = m;
            mx[c][w] = m;
        }
    }
    __syncthreads();
    if (w < nc) warp_q8_1(mx[w][lane], xq + w * 64 + blockIdx.x);
}

static int g_hc_mask = chert_env("HC_MASK") ? atoi(chert_env("HC_MASK")) : 7;  // benchmarking: kernels to run
void hc_mix(const HcArgs & a, cudaStream_t st) {
    // a.part: per token 256 group sums of squares (k_hc_combine) + rs[4] (k_hc_di2), reduced in a fixed order
    if (g_hc_mask & 1) k_hc_combine<<<dim3(64, a.nt), 128, 0, st>>>(a.res, a.y, a.moe_w, a.raw, a.mode, a.wn, (uint8_t *) a.xwq, a.part,
                                                 a.mode == 2 ? 9 * 2048 : 2048);
#define HC(N) if (g_hc_mask & 2) k_hc_di2<N, HC_DI_RPB><<<260 / HC_DI_RPB, 256, 0, st>>>((const uint8_t *) a.W_di, (const uint8_t *) a.xwq, a.part, a.raw); \
    if (g_hc_mask & 4) k_up_mix3<N><<<64, 1024, 0, st>>>((const uint8_t *) a.W_up, a.raw, a.res, a.wn, a.part, a.x, (block_q8_1 *) a.xq)
    switch (a.nt) { case 1: HC(1); break; case 2: HC(2); break; case 3: HC(3); break; default: HC(4); break; }
#undef HC
}

// ------------------------------------------------------------------ PLE row gather from mapped host memory
// one block of 512: warp h hashes its n-gram, pulls the 72-byte IQ4_NL row and dequantises 128 values
__global__ void __launch_bounds__(512) k_ple_gather(const uint8_t * __restrict__ table, const PleMeta m,
        const StepIO * __restrict__ io, float * __restrict__ out) {
    __shared__ uint32_t rowbuf[16][18];
    io += blockIdx.x;      // grid n: one token each (the step launches 1)
    out += blockIdx.x * 2048;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long t0 = io->token;
    long long t1 = io->prev1, t2 = io->prev2;
    bool cut = t1 < 0 || t1 == m.eos;
    if (cut) t1 = m.eos;
    cut = cut || t2 < 0 || t2 == m.eos;
    if (cut) t2 = m.eos;
    unsigned long long mix = (unsigned long long) t0 * m.mult[0] ^ (unsigned long long) t1 * m.mult[1];
    if (h >= 8) mix ^= (unsigned long long) t2 * m.mult[2];
    const unsigned long long row = m.staged ? (unsigned long long) (blockIdx.x * 16 + h) : mix % m.vocab[h] + m.off[h];
    if (lane < 18) rowbuf[h][lane] = ((const uint32_t *) (table + row * 72))[lane];
    __syncwarp();
    const uint8_t * rb = (const uint8_t *) rowbuf[h];
    const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t * blk = rb + b * 18;
        const float d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
        const int q = lane < 16 ? (blk[2 + lane] & 15) : (blk[2 + lane - 16] >> 4);
        out[h * 128 + b * 32 + lane] = d * (float) kv[q];
    }
}
void ple_gather(const void * table, const PleMeta & m, const StepIO * io, float * out, cudaStream_t st) {
    k_ple_gather<<<1, 512, 0, st>>>((const uint8_t *) table, m, io, out);
}
void ple_gather_n(const void * table, const PleMeta & m, const StepIO * io, float * out, int n, cudaStream_t st) {
    k_ple_gather<<<n, 512, 0, st>>>((const uint8_t *) table, m, io, out);
}

// ------------------------------------------------------------------ cross-GPU hand-off (no P2P on GeForce/WDDM)
// Payload and flag live in mapped, portable pinned host memory. The sender writes the payload, fences to system
// scope, then publishes io->seq in the flag; the receiver spins on the flag (bounded) and copies the payload in.
__global__ void __launch_bounds__(256) k_hop_send(const float * __restrict__ res, float * hop, const StepIO * __restrict__ io, int n) {
    volatile float * dst = hop;
    for (int i = threadIdx.x; i < n; i += 256) dst[i] = res[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (hop + HOP_FLOATS) = io->seq;
        __threadfence_system();
    }
}
__global__ void __launch_bounds__(256) k_hop_recv(const float * hop, float * __restrict__ res, StepIO * io, int n) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const int want = io->seq;
        volatile const int * flag = (volatile const int *) (hop + HOP_FLOATS);
        long long spins = 0;
        // ~1 µs per poll over PCIe: bounded well under the 2 s display-driver watchdog
        while (*flag != want && ++spins < 600000) {}
        ok = spins < 600000;
        if (!ok) io->hop_err = 1;
        __threadfence_system();
    }
    __syncthreads();
    volatile const float * src = hop;
    for (int i = threadIdx.x; i < n; i += 256) res[i] = src[i];
}
void hop_send(const float * res, float * hop, const StepIO * io, cudaStream_t st, int n) { k_hop_send<<<1, 256, 0, st>>>(res, hop, io, n); }
void hop_recv(const float * hop, float * res, StepIO * io, cudaStream_t st, int n) { k_hop_recv<<<1, 256, 0, st>>>(hop, res, io, n); }
