// Prompt chunks (P3): many tokens per layer pass. Int8 tensor-core GEMMs (Turing mma.m8n8k16) for every quantised
// matrix, grouped by expert for the MoE, and token-parallel versions of the step's small kernels.
#pragma once

#include <cuda_fp16.h>
#include "kernels.h"

// pseudo weight types for the GEMM loaders (layouts the engine repacks at load)
enum : int {
    T_Q8S = 101,   // Q8_0 stored split per row: half d[blocks] then 32-byte blocks (MoE shared expert)
    T_Q8R = 102,   // Q8_0 repacked per matrix: int8 [rows][cols] then half [rows][cols/32] (HC mixer weights)
    T_IQ2_XXS_S = 116, T_IQ2_XS_S = 117, T_IQ3_XXS_S = 118, T_IQ3_S_S = 121, T_IQ2_S_S = 122,  // split i-quants
};

// Y[y_row(p)][r] = Σ_k W[r][k] · X[x_row(p)][k] for logical rows p of a tile, weight rows r.
// Dense: tiles of BM consecutive p in [0, nrow_x). Grouped (tiles != nullptr): tile i = {expert, p0, p1}.
// prompt activations "q8s": int8 [rows][K], then half2 (d, Σ) [rows][K/32] after all rows: 36 bytes per 32 values
// as q8_1, but a tile row is one aligned 16-byte load pair instead of nine 4-byte loads
struct Q8S {
    int8_t * q = nullptr;
    __half2 * d = nullptr;
    int K = 0;
    Q8S row(size_t r) const { Q8S o; o.q = q + r * K; o.d = d + r * (K / 32); o.K = K; return o; }
};
inline Q8S q8s_at(void * base, size_t rows, int K) {
    Q8S o; o.q = (int8_t *) base; o.d = (__half2 *) ((int8_t *) base + rows * K); o.K = K; return o;
}
struct MmqArgs {
    const uint8_t * W = nullptr;
    const uint8_t * W2 = nullptr;     // rows >= split come from W2 (row - split): gate|up in one GEMM
    int split = 1 << 30;
    size_t row_bytes = 0;
    size_t e_stride = 0;              // bytes between experts (W and W2)
    int nrows = 0, K = 0;
    const int8_t * X = nullptr;       // q8s values
    int x_stride = 0;                 // bytes between X rows
    const __half2 * Xd = nullptr;     // q8s scales
    int xd_stride = 0;                // half2 between X rows
    const int8_t * X2 = nullptr;      // optional second input, same layout: Y = W·X + W·X2 (one accumulator)
    const __half2 * Xd2 = nullptr;
    float * Y = nullptr;
    __half * Yh = nullptr;            // half output instead of Y (same strides)
    int y_stride = 0;                 // floats between Y rows
    int nrow_x = 0;                   // dense: logical rows
    const int4 * tiles = nullptr;
    const int * ntiles = nullptr;
    int max_tiles = 0;
    const int * x_idx = nullptr;      // logical row -> X row (nullptr: same)
    const int * y_idx = nullptr;      // logical row -> Y row (nullptr: same)
};
bool mmq(int type, const MmqArgs & a, cudaStream_t st, int bm = 64);
inline int mmq_bm(int code) { return code >= 128 ? 128 : code >= 64 ? 64 : code >= 32 ? 32 : 16; }  // token rows of a tile config
int mmq_type(int gtype, bool split);  // the loader type for a weight as the engine stores it (-1: none)

// f32 / bf16 weights: Y[t][r] = Σ_k W[r][k] X[t][k] (W row-major [nrows][K])
void pf_nll(const float * logits, int n, int tgt, float * out, cudaStream_t st);   // {log p(tgt), argmax, log p(argmax)}
extern const char * g_sgemm_mode;   // overrides CHERT_SGEMM (tests)
void sgemm(const void * W, bool bf16, int nrows, int K, const float * X, int ldx, float * Y, int ldy, int ntok,
           cudaStream_t st);

// MoE routing of a chunk: pairs sorted by expert, tiles of at most bm pairs of one expert
struct MoeSort {
    int * x_idx;     // [T*8] sorted pair -> token
    int * y_idx;     // [T*8] sorted pair -> token*9 + slot
    int4 * tiles;    // [max tiles]
    int * ntiles;    // [1]
};
void moe_sort(const int * ids, int T, int bm, const MoeSort & s, cudaStream_t st);
int moe_max_tiles(int T, int bm);

// chunk kernels: T tokens at positions p0 .. p0+T-1
void pf_embed(const void * E, const int * toks, float * res, int T, cudaStream_t st);
void pf_hc_lo(const float * raw, Q8S loq, Q8S loq2, int T, cudaStream_t st);
// combine (as pf_hc_combine) and the mixer input q8_1 (as pf_hc_quant) in one pass: one block per token
void pf_hc_cq(float * res, const float * y, int ys, const float * moe_w, const float * raw, int mode, const float * wn,
              float * rs, Q8S xq, int T, cudaStream_t st);
void pf_hc_mix(const float * res, const float * rs, const float * wn, const __half * g, const float * g32, float * x,
               Q8S xq, int T, cudaStream_t st);
void pf_combine_moe(float * res, const float * moe, const float * moe_w, const float * raw, int T, cudaStream_t st);
void pf_ple(float * res, const float * key, const float * value, const float * nk, const float * nq, const float * nc,
            const void * cw, float * ring, float * nvbuf, int p0, int T, cudaStream_t st);
// scratch: T * 12416 floats (Q, K, V, O, per-head scalars)
void pf_gdn(const float * qkvz, const float * cw, float * ring, const float * ba, const float * dt, const float * ssm_a,
            float * S, const float * norm_w, float * out, Q8S oq, float * scratch, int p0, int T, cudaStream_t st);
void pf_qsa_prep(const float * Qf, const float * KVI, const float * qn, const float * kn, const float * iqn,
                 const float * ikn, float * qr, void * Kc, void * Vc, float * iqr, float * kraw, float * pooled, int p0,
                 int T, cudaStream_t st, const int * pt = nullptr);   // pt: the request's page table row
struct PfAttn {
    const float *iqr, *pooled, *qr, *Qf;
    const void *Kc, *Vc;
    float * score;      // [T][score_stride]
    int score_stride;
    int score_sub;      // tokens per score sub-batch (score and hist hold this many rows)
    const int * pt;     // the request's KV page table row (nullptr: position = row)
    unsigned * hist;    // [T][4096], zero; left zero
    int * cells;        // [T][4*top_pools+4]
    int * ncells;       // [T]
    float * out;        // [T][4096]
    Q8S oq;             // [T][4096]
    int top_pools;
    // tiled attention (8 query tokens per tile): pool union per tile
    int * ulist;        // [T/8+1][8*(top_pools+1)] entries pool<<8 | token mask
    int * ucnt;         // [T/8+1]
    uint8_t * umask;    // [T/8+1][umask_stride], zero; left zero
    int umask_stride;   // >= max_ctx/4 + 4, multiple of 4
};
static constexpr int PF_FA_BQ = 8;
void pf_attn(const PfAttn & a, int p0, int T, cudaStream_t st);
void pf_router_topk(const float * logits, int * ids, float * w, int T, cudaStream_t st);
void pf_swiglu_q(const float * gu, int n, Q8S hq, cudaStream_t st);  // rows of [gate 512 | up 512] -> q8s [512]
void pf_quant_rows(const float * x, int n, int cols, void * q, cudaStream_t st);   // q8_1 (decode layout)
void pf_quant_rows_s(const float * x, int n, int cols, Q8S q, cudaStream_t st);  // q8s
void ple_gather_n(const void * table, const PleMeta & m, const StepIO * io, float * out, int n, cudaStream_t st);
