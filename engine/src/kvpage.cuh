#pragma once
// Paged KV: the KV rows and pooled index keys of every request live in one pool per layer, in pages of 256
// positions (64 pools). A request's page table row maps its page i (positions 256·i ..) to a pool page. No table:
// position = row (one request, as before).
#include <cstddef>
static constexpr int KV_PAGE = 256, KV_PAGE_SHIFT = 8, KV_PAGE_POOLS = 64;
static __device__ __forceinline__ size_t kv_row(const int * pt, int pos) {
    return pt ? ((size_t) __ldg(pt + (pos >> KV_PAGE_SHIFT)) << KV_PAGE_SHIFT) | (size_t) (pos & (KV_PAGE - 1))
              : (size_t) pos;
}
static __device__ __forceinline__ size_t kv_pool(const int * pt, int j) {
    return pt ? ((size_t) __ldg(pt + (j >> 6)) << 6) | (size_t) (j & 63) : (size_t) j;
}
