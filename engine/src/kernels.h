// Kernel launchers for the Chert decode step.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum GType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21,
    T_IQ2_S = 22, T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30,
};

// per-step inputs/outputs, in pinned host memory mirrored to the device by the graph's first/last copy
struct StepIO {
    int   pos;
    int   token;
    int   out_token;
    float out_logit;
    int   prev1, prev2;               // tokens at pos-1 and pos-2 (-1: none)
    int   seq;                        // step number (unique per step), tags the cross-GPU hand-off
    int   hop_err;                    // set by a receiving part whose wait for the hand-off timed out
    int   s_in, s_out;                // GDN state slots (io[0]): read s_in, write the state after token t to
    int   s_stride;                   //   (s_out + t * s_stride) % s_mod (stride 0: one slot, updated in place)
    int   s_mod;                      //   number of state slots
    int   req;                        // request slot of this token (its state, KV pages, rings)
    // sampling (sample_tokens; temp <= 0: greedy, out_token stays the argmax)
    float temp, top_p, min_p;
    int   top_k;                      // 0: SAMPLE_KMAX
    float u1, u2;                     // uniform numbers in [0, 1) for this position
    int   dnext;                      // the draft token after this one in a verify run (-1: none): accepted with
                                      //   probability p(dnext), else a token is drawn from p without it
};
constexpr int SAMPLE_KMAX = 256;      // candidates kept for sampling (top_k is capped there)
void sample_tokens(const float * logits, int nv, int nt, StepIO * io, cudaStream_t st);   // logits [nt][nv]
// a token's KV pages: row io->req of the page table [req][stride] (nullptr: one request, position = row)
struct KvPages {
    const int * pt = nullptr;
    int stride = 0;
};

struct PleMeta {
    unsigned long long mult[3], off[16], vocab[16];
    int eos;
    int staged;   // 1: table = rows already gathered by the host, 16 per token in step order (--ple-map)
};

#define NT_MAX 4                       // most tokens in one step (speculative verify)
#define HOP_FLOATS (NT_MAX * 8192)

struct GemvArgs {
    const uint8_t * Wa = nullptr;
    const uint8_t * Wb = nullptr;     // DUAL (silu(Wa x) * Wb x) when set
    size_t row_bytes = 0;
    size_t mat_stride = 0;            // bytes between experts
    const int * ids = nullptr;        // expert per slot (nullptr: matrix 0)
    int ncols = 0, nrows = 0, n_slots = 1;
    const void * x = nullptr;         // q8_1 activations
    int x_slot_blocks = 0;            // q8_1 blocks between slots (0: shared x)
    float * y = nullptr;
    int y_slot_stride = 0;
    const void * tail = nullptr;      // optional BF16 rows [tail_rows][ncols] computed by extra blocks (f32 x)
    int tail_rows = 0;
    const float * tail_x = nullptr;
    float * tail_y = nullptr;
    int nc = 1;                       // activation columns (tokens) sharing each weight read (<= 4)
    int x_col = 0, y_col = 0;         // between columns: q8_1 blocks of x, floats of y
    int tx_col = 0, ty_col = 0;       // between columns: floats of tail_x, tail_y
};

struct MoeArgs {
    int t_gu = 0, t_d = 0;            // expert types (shared expert must be Q8_0)
    const uint8_t *eg, *eu, *ed, *sg, *su, *sd;
    size_t e_row_gu, e_stride_gu, s_row_gu, e_row_d, e_stride_d, s_row_d;
    const int * ids;
    const void * x;                   // q8_1 of the FFN input (2048)
    float * hf;                       // f32 [9][512]
    float * out;                      // [9][2048]
    int nt = 1;                       // tokens: x [nt][64 blocks], ids [nt][8], hf [nt][9][512], out [nt][9][2048]
};
void stream_read(const void * p, size_t bytes, int blocks, unsigned * out, cudaStream_t st);  // bandwidth probe

struct HcArgs {
    float * res;
    const float * y;
    const float * moe_w;
    float * raw;                      // [260]: Σ rs·(W_di x) (consumers apply the 1/4)
    int mode;                         // 0 none, 1 res += 2σ(inj)·y, 2 y = Σ moe_w·moe
    const float * wn;
    void * xwq;                       // q8_1 scratch [256 blocks]
    float * ss;                       // [4] zeroed per step
    const uint8_t * W_di;
    const uint8_t * W_up;
    float * x;
    void * xq;
    float * part;                     // [260] per token: 256 group sums of squares + rs[4]
    int nt = 1;                       // tokens (per-token strides: see hc_mix in kernels.cu)
};

extern int g_kv8;   // KV cache rows in int8 with a half scale per 32 (kv8.cuh), else f16; set before allocation
struct QsaPrepArgs {
    const float *Qf, *K, *V, *IQ, *IK, *qn, *kn, *iqn, *ikn;
    float * qr;
    void *Kc, *Vc;
    float *iqr, *kraw, *pooled;
    const StepIO * io;
    KvPages pg{};
};

struct QsaAttnArgs {
    const float *iqr, *pooled, *qr, *Qf;  // pooled: f16 [pools][128]
    const void *Kc, *Vc;
    float * score;
    int * cells;
    int * ncells;
    float *po, *pm, *pl;
    float * out;
    void * oq;
    const StepIO * io;
    int top_pools;
    int max_chunks;
    unsigned * ghist = nullptr;       // [4096] score histogram, zeroed again by the select kernel
    KvPages pg{};
    // several tokens in one launch of each kernel (qsa_attend_n): token y uses io + y, iqr/qr/Qf/out/oq + y·(512,
    // 4096, 8192, 4096, 128 blocks), score + y·score_stride, cells + y·cells_stride, ncells + y, ghist + y·4096,
    // po/pm/pl + y·max_chunks·(16·256, 16, 16)
    int nt = 1;
    int score_stride = 0, cells_stride = 0;
    int window = 0;   // > 0: dense attention over the last `window` positions only (<= 4·top_pools; the MTP layer)
};
void qsa_attend_n(const QsaAttnArgs & a, cudaStream_t st);

bool gemv_q(int type, const GemvArgs & a, cudaStream_t st);
void gemv_bf16(const void * W, int ncols, int nrows, const float * x, float * y, cudaStream_t st, float scale = 1.0f,
               int nc = 1, int xs = 0, int ys = 0);
void gemv_f32(const void * W, int ncols, int nrows, const float * x, float * y, cudaStream_t st);
void quant_q8_1(const float * x, void * q, int n, cudaStream_t st);
void embed(const void * E, const StepIO * io, float * res, cudaStream_t st);
void hc_pre(float * res, const float * y, const float * moe_w, const float * raw260, int mode, const float * wn,
            float * xn, void * xq, cudaStream_t st);
void up_mix(const void * W, bool w_bf16, const float * raw, const float * xn, float * x, void * xq, cudaStream_t st);
void combine_moe(float * res, const float * y, const float * moe_w, const float * raw260, cudaStream_t st);
void ple_mix(float * res, const float * key, const float * value, const float * nk, const float * nq, const float * nc,
             const void * cw, float * ring, const StepIO * io, cudaStream_t st);
void gdn_core(const float * qkvz, const float * cw, float * ring, const StepIO * io, const float * ba, const float * dt,
              const float * ssm_a, float * S, const float * norm_w, float * out, void * oq, cudaStream_t st, int nt = 1,
              long long s_req = 0);   // s_req: floats between requests' GDN states (conv rings: 30·8·8192)
void qsa_prep(const QsaPrepArgs & a, cudaStream_t st);
void qsa_attend(const QsaAttnArgs & a, cudaStream_t st);
void qsa_attend_piece(const QsaAttnArgs & a, int which, cudaStream_t st);
void moe_topk(const float * logits, int * ids, float * w, cudaStream_t st);
bool moe_ffn(const MoeArgs & m, cudaStream_t st);
bool moe_ffn(const MoeArgs & m, cudaStream_t st, int which);
void router_topk(const void * W257, const float * x, float * logits, unsigned * counter, int * ids, float * w,
                 cudaStream_t st, int nc = 1);
// repack a Q8_0 matrix in place into int8 [rows][cols] + half [rows][cols/32] (HC mixer weights)
void repack_q8_0(void * w, int nrows, int ncols, cudaStream_t st);
bool moe_split_type(int type);                                          // MoE weights stored split (see split_d)
void split_d(void * w, long long nrows, int ncols, int type, cudaStream_t st);
void hc_mix(const HcArgs & a, cudaStream_t st);
void ple_gather(const void * table, const PleMeta & m, const StepIO * io, float * out, cudaStream_t st);
// cross-GPU hand-off through mapped pinned host memory: hop = [8192 floats payload][flag at +8192 floats]
void hop_send(const float * res, float * hop, const StepIO * io, cudaStream_t st, int n);
void hop_recv(const float * hop, float * res, StepIO * io, cudaStream_t st, int n);
void argmax(const float * x, int n, StepIO * io, cudaStream_t st);
void gather_rows(const void * src, void * dst, const int * idx, int n, size_t row_bytes, cudaStream_t st);
void remap_token(StepIO * io, const int * map, cudaStream_t st);   // io->out_token = map[io->out_token]
// MTP input for nt tokens: [rms(e)·enorm | rms(h_s)·hnorm_s] per stream as q8_1 [nt][4][128 blocks]
// rows of 8192 by request: gather dst[j] = src[io[j].req]; scatter dst[io[j].req] = src[j] (in token order: the
// request's last token wins)
void req_rows(float * dst, const float * src, const StepIO * io, int nt, bool gather, cudaStream_t st);
void mtp_in(const float * emb, const float * h, const float * enorm, const float * hnorm, void * out, int nt,
            cudaStream_t st, int h_stride = 1);
