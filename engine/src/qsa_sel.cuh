#pragma once
// End of the pool selection (block of 1024): the pools above the threshold are already in s_sel[0 .. s_cnt).
// Adds the pools equal to the threshold (when more tie than there are places: the lowest pool indices), then writes
// cells in increasing pool order. Both choices are fixed, so the selection and the attention's summation order
// do not depend on thread timing.
static __device__ __forceinline__ void sel_finish(const float * __restrict__ score, int nv, const unsigned * cu,
        const int * cj, bool fits, int nc, unsigned thr, unsigned need_eq, int * s_sel, unsigned * s_cnt,
        unsigned * s_eq, unsigned * wcnt, int * __restrict__ cells) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int N = fits ? nc : nv;
    for (int i = t; i < N; i += 1024) {
        const unsigned u = fits ? cu[i] : __float_as_uint(score[i]);
        // above the threshold within the boundary bin (scores >= 0, so the bits order like the values; bins above
        // it, key = bits >> 19, were taken already)
        if (u > thr) {
            if ((u >> 19) == (thr >> 19)) s_sel[atomicAdd(s_cnt, 1u)] = fits ? cj[i] : i;
        } else if (u == thr) {
            atomicAdd(s_eq, 1u);
        }
    }
    __syncthreads();
    const unsigned neq = *s_eq;
    if (neq <= need_eq) {
        for (int i = t; i < N; i += 1024) {
            const unsigned u = fits ? cu[i] : __float_as_uint(score[i]);
            if (u == thr) s_sel[atomicAdd(s_cnt, 1u)] = fits ? cj[i] : i;
        }
    } else {
        unsigned base = 0;   // ties taken so far (the same in every thread)
        for (int j0 = 0, par = 0; j0 < nv && base < need_eq; j0 += 1024, par ^= 1) {
            const int j = j0 + t;
            const bool eq = j < nv && __float_as_uint(score[j]) == thr;
            const unsigned bal = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) wcnt[par * 32 + w] = __popc(bal);
            __syncthreads();
            unsigned pre = 0, tot = 0;
            for (int k = 0; k < 32; ++k) {
                const unsigned c = wcnt[par * 32 + k];
                pre += k < w ? c : 0u;
                tot += c;
            }
            if (eq && base + pre + __popc(bal & ((1u << lane) - 1u)) < need_eq) s_sel[atomicAdd(s_cnt, 1u)] = j;
            base += tot;
        }
    }
    __syncthreads();
    const int ns = (int) *s_cnt;
    for (int i = t; i < ns; i += 1024) {   // rank = place in pool order
        const int j = s_sel[i];
        int r = 0;
        for (int k = 0; k < ns; ++k) r += s_sel[k] < j;
        *(int4 *) (cells + r * 4) = make_int4(4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3);
    }
}
