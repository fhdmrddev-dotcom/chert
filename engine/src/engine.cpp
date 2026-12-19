// Chert: Qwen4-35B-A3B decode engine for one RTX 2080 Ti (sm_75). P1: single-sequence greedy decode.
#include "env.h"
#include "gguf.h"
#include "kernels.h"
#include "prefill.h"

#include <algorithm>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <functional>
#include <map>
#include <set>
#include <thread>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

static void die(const std::string & m) {
    fprintf(stderr, "error: %s\n", m.c_str());
    exit(1);
}

// ---- host-side conversions for the MTP block (its Q4_K HC / shared-expert / k,v weights feed kernels that want
// Q8_0 or BF16). Drafts only have to be good guesses: verification keeps the output exact.
static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, ex = (h >> 10) & 31, m = h & 1023;
    uint32_t b;
    if (ex == 0) {
        if (m == 0) b = s;
        else { float v = std::ldexp((float) m, -24); memcpy(&b, &v, 4); b |= s; }
    } else if (ex == 31) b = s | 0x7F800000u | (m << 13);
    else b = s | ((ex + 112) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4);
    return f;
}
static uint16_t f2h(float f) {  // round to nearest even; scales here are normal and finite
    uint32_t b; memcpy(&b, &f, 4);
    const uint32_t s = (b >> 16) & 0x8000;
    const int ex = (int) ((b >> 23) & 255) - 127 + 15;
    uint32_t m = b & 0x7FFFFF;
    if (ex <= 0) {  // subnormal half
        if (ex < -10) return (uint16_t) s;
        m |= 0x800000;
        const int sh = 14 - ex;
        uint32_t hm = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t) (s | hm);
    }
    if (ex >= 31) return (uint16_t) (s | 0x7C00);
    uint32_t hv = ((uint32_t) ex << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (hv & 1))) ++hv;
    return (uint16_t) (s | hv);
}
static uint16_t f2bf(float f) {
    uint32_t b; memcpy(&b, &f, 4);
    return (uint16_t) ((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}
static void dequant_q4_K(const uint8_t * src, float * dst, int64_t n) {
    for (int64_t i = 0; i < n / 256; ++i) {
        const uint8_t * b = src + i * 144;
        uint16_t dh, mh;
        memcpy(&dh, b, 2); memcpy(&mh, b + 2, 2);
        const float d = h2f(dh), dmin = h2f(mh);
        const uint8_t * sc = b + 4, * q = b + 16;
        auto smk = [&](int j, uint8_t & s, uint8_t & m) {
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        };
        float * y = dst + i * 256;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
            uint8_t s, m;
            smk(is, s, m);
            const float d1 = d * s, m1 = dmin * m;
            smk(is + 1, s, m);
            const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) y[j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
        }
    }
}
static void quant_q8_0_host(const float * x, uint8_t * dst, int64_t n) {
    for (int64_t i = 0; i < n / 32; ++i) {
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(x[i * 32 + k]));
        const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        uint8_t * b = dst + i * 34;
        const uint16_t dh = f2h(d);
        memcpy(b, &dh, 2);
        for (int k = 0; k < 32; ++k) ((int8_t *) b)[2 + k] = (int8_t) std::lround(x[i * 32 + k] * id);
    }
}

static constexpr int KV_PAGE_N = 256;   // positions per KV page (kvpage.cuh)
struct DT {
    const uint8_t * d = nullptr;
    uint32_t type = 0;
    int64_t ne0 = 0, ne1 = 1, ne2 = 1;
    size_t row_bytes = 0, nbytes = 0;
    explicit operator bool() const { return d != nullptr; }
};

struct Layer {
    bool qsa = false;
    DT hc_attn_norm, hc_attn_di, hc_attn_up, hc_ffn_norm, hc_ffn_di, hc_ffn_up;
    DT qkvz, ba, conv, dt, ssm_a, ssm_norm, ssm_out;
    DT wq, wk, wv, wo, qn, kn, iq, ik, iqn, ikn;
    DT ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;
    DT router, gate_e, up_e, down_e, sh_gate_inp, sh_gate, sh_up, sh_down;
    void * router257 = nullptr;   // [257][2048] f32: router rows + shared-expert gate row
    void * kvi = nullptr;         // QSA: [512 k | 512 v | 512 index q | 128 index k][2048] bf16
};

static constexpr int N_LAYER = 40;
static constexpr int N_VOCAB = 248320;
static constexpr int TOP_POOLS = 512;
static constexpr int MAX_CHUNKS = 33;  // ceil((4*512 + 3) / 64)

// --ple-map reads each step's PLE rows through the file mapping. Every page it touches stays in this process's
// working set, and the rows are spread by a hash, so within hours nearly the whole 10.7 GiB table is resident and
// Windows counts it as in use (it showed as 1.8 GB free RAM on a 64 GB machine). The pages are clean file pages:
// taking them out of the working set moves them to the standby cache, where they still serve a re-read as a soft
// fault (microseconds) but count as available and are the first memory Windows reuses. This thread does that
// whenever the file-backed part of the working set has grown by CHERT_PLE_WS_MB (default 1024; 0 turns it off).
struct ChertPmc2 {   // PROCESS_MEMORY_COUNTERS_EX2 (Windows 10 1809+), spelled out so older SDK headers build
    DWORD cb, PageFaultCount;
    SIZE_T PeakWorkingSetSize, WorkingSetSize, QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage,
        QuotaPeakNonPagedPoolUsage, QuotaNonPagedPoolUsage, PagefileUsage, PeakPagefileUsage, PrivateUsage,
        PrivateWorkingSetSize;
    ULONG64 SharedCommitUsage;
};
extern "C" __declspec(dllimport) BOOL WINAPI K32GetProcessMemoryInfo(HANDLE, void *, DWORD);
static std::atomic<long long> g_ple_trims{0}, g_ple_trim_mb{0};
static long long shared_ws_bytes() {
    ChertPmc2 m{};
    m.cb = sizeof m;
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m)) return -1;
    return (long long) m.WorkingSetSize - (long long) m.PrivateWorkingSetSize;
}
static void start_ple_trimmer(const uint8_t * data, size_t bytes) {
    const long long budget = (chert_env("PLE_WS_MB") ? atoll(chert_env("PLE_WS_MB")) : 1024) << 20;
    if (budget <= 0) { printf("[chert] PLE pages stay in the working set (CHERT_PLE_WS_MB=0)\n"); return; }
    if (shared_ws_bytes() < 0) { printf("[chert] no working-set counters; PLE pages stay resident\n"); return; }
    const uintptr_t a = (uintptr_t) data & ~(uintptr_t) 4095;
    const size_t n = (((uintptr_t) data + bytes + 4095) & ~(uintptr_t) 4095) - a;
    std::thread([a, n, budget] {
        long long floor = shared_ws_bytes();
        for (;;) {
            Sleep(1000);
            const long long s = shared_ws_bytes();
            if (s < 0 || s - floor <= budget) continue;
            VirtualUnlock((void *) a, n);   // pages not locked: removed from the working set (returns FALSE by design)
            floor = shared_ws_bytes();
            ++g_ple_trims;
            g_ple_trim_mb += (s - floor) >> 20;
        }
    }).detach();
    printf("[chert] PLE pages leave the working set past %lld MiB (to the standby cache)\n", budget >> 20);
}

static int g_ple_map = 1;   // --ple-map (default): PLE rows from the mapped file; --ple-pin: whole table pinned

struct Engine {
    // a part of the model on one GPU: layers [l0, l1). The first part embeds, the last runs the head.
    int dev = 0, l0 = 0, l1 = N_LAYER;
    Engine * nx = nullptr;          // next part (other GPU), or nullptr
    float * hop = nullptr;          // mapped pinned hand-off buffer shared by the parts
    int seq = 0;
    // lanes (P6 pipeline): another set of parts with the same weights and request state (owner sh), its own
    // scratch, streams and graphs, so two groups of requests can be on the two cards at once
    const Engine * sh = nullptr;
    cudaEvent_t lane_ev = nullptr;          // this part's last step graph is done
    const Engine * card_owner[4] = {};      // owner: per part index, the lane part that last ran a step there
    double t_launch = 0;
    int inflight = 0;                       // tokens of the step in flight (launch_multi)
    bool cross_wait = false;
    std::thread helper;
    long long tk_next = 0;                  // owner: launch tickets handed out / first parts launched
    std::atomic<long long> tk_done{0};
    double tm_prep = 0, tm_head = 0, tm_rest = 0;   // launch_multi host time: books + PLE, first part, the rest                     // cross_wait: launches the later parts                // lanes: a part's graph is queued only once the part before is done
                                            // (its hand-off kernel then finds the data at once instead of holding
                                            // the card while the other lane's work waits behind it)
    bool first() const { return l0 == 0; }
    bool last() const { return l1 == N_LAYER; }
    bool owns(int il) const { return il >= l0 && il < l1; }
    void use() const { CK(cudaSetDevice(dev)); }
    Engine & tail() { return nx ? nx->tail() : *this; }
    std::unique_ptr<GGUF> g1, g2;
    uint8_t * arena = nullptr;
    size_t arena_size = 0;
    std::map<std::string, DT> w;
    Layer L[N_LAYER];
    DT tok_embd, out_hc_norm, out_hc_down, out_hc_up, output;
    const GTensor * ple_table = nullptr;
    void * embd_hostp = nullptr;   // token embedding in pinned host RAM (mapped)
    std::vector<uint64_t> ple_mult, ple_off, ple_vocab;
    void * ple_host = nullptr;      // pinned, mapped copy of the PLE table (nullptr: host gather fallback)
    void * ple_devp = nullptr;
    PleMeta pmeta{};
    float * ple_emb = nullptr;      // device [2048]
    float * h_ple = nullptr;        // pinned host [2048] for the fallback
    // --ple-map: the table stays in the memory-mapped file (page cache, reclaimable); the host copies each step's
    // rows (16 x 72 bytes a token) into small pinned buffers the GPU reads
    bool ple_map = false;
    uint8_t * ple_stage = nullptr;  // decode steps: NT_MAX tokens (mapped pinned)
    uint8_t * ple_stage_d = nullptr;
    uint8_t * pf_stage[2] = {}, * pf_stage_d[2] = {};   // prompt chunks, double-buffered
    cudaEvent_t pf_ev[2] = {};
    cudaEvent_t pf_hop = nullptr;   // split: this part's layers of a prompt chunk are done
    int pf_sb = 0;
    double t_ple_pf = 0, t_ple_cp = 0;   // host time in ple_fill: prefetch call, copies
    void ple_fill(uint8_t * dst, const StepIO * ios, int n) {
        static auto prefetch = (BOOL (WINAPI *)(HANDLE, ULONG_PTR, void *, ULONG))
            GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
        struct Range { void * a; SIZE_T n; };
        std::vector<const uint8_t *> src((size_t) n * 16);
        std::vector<Range> rg((size_t) n * 16);
        const int64_t eos = pmeta.eos;
        for (int i = 0; i < n; ++i) {
            const uint64_t t0 = (uint64_t) (int64_t) ios[i].token;
            int64_t t1 = ios[i].prev1, t2 = ios[i].prev2;
            bool cut = t1 < 0 || t1 == eos;
            if (cut) t1 = eos;
            cut = cut || t2 < 0 || t2 == eos;
            if (cut) t2 = eos;
            uint64_t mix = t0 * pmeta.mult[0] ^ (uint64_t) t1 * pmeta.mult[1];
            for (int h = 0; h < 16; ++h) {
                if (h == 8) mix ^= (uint64_t) t2 * pmeta.mult[2];
                const uint8_t * p = ple_table->data + (mix % pmeta.vocab[h] + pmeta.off[h]) * 72;
                src[i * 16 + h] = p;
                const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, b = ((uintptr_t) p + 72 + 4095) & ~(uintptr_t) 4095;
                rg[i * 16 + h] = {(void *) a, (SIZE_T) (b - a)};
            }
        }
        static const int use_pf = chert_env("PLE_PF") ? atoi(chert_env("PLE_PF")) : 1;
        static const int big_th = chert_env("PLE_TH") ? atoi(chert_env("PLE_TH")) : 8;
        const auto f0 = std::chrono::steady_clock::now();
        if (prefetch && use_pf) prefetch(GetCurrentProcess(), (ULONG_PTR) rg.size(), rg.data(), 0);
        const auto f1 = std::chrono::steady_clock::now();
        auto copy = [&](size_t a, size_t b) { for (size_t k = a; k < b; ++k) memcpy(dst + k * 72, src[k], 72); };
        const size_t N = src.size();
        const int nth = N >= 4096 ? big_th : 1;
        struct Tm { const std::chrono::steady_clock::time_point & f0, & f1; double & a, & b;
            ~Tm() { auto f2 = std::chrono::steady_clock::now(); a += std::chrono::duration<double>(f1 - f0).count();
                    b += std::chrono::duration<double>(f2 - f1).count(); } } tm{f0, f1, t_ple_pf, t_ple_cp};
        if (nth == 1) { copy(0, N); return; }
        std::vector<std::thread> th;
        for (int t = 0; t < nth; ++t) th.emplace_back(copy, N * t / nth, N * (t + 1) / nth);
        for (auto & x : th) x.join();
    }

    int max_ctx = 0;
    int score_stride = 0, cells_stride = 0;   // per-token strides of the decode attention scratch
    double t_host = 0, t_gpu = 0;
    int top_pools = TOP_POOLS;
    bool dump = false;

    // device buffers
    StepIO * h_io = nullptr;  // pinned
    StepIO * d_io = nullptr;
    float *res, *xn, *raw260, *x, *big, *ba, *gdn_out, *y;
    void *xq, *gdn_q, *attn_q;
    float *Qf, *Kp, *Vp, *IQ, *IK, *qr, *iqr, *score, *po, *pm, *pl, *attn_out;
    int *cells, *ncells, *ids;
    float *hc_ss, *KVI, *hc_part = nullptr;
    cudaEvent_t done = nullptr;  // end of this request's step on the tail part
    unsigned * counter = nullptr;
    unsigned * ghist = nullptr;
    void * xwq = nullptr;
    float *logits_r, *moe_w, *h, *moe_out, *ple_key, *ple_value, *ple_ring, *logits, *dbg, *probe;
    // state
    float * S = nullptr;          // [30][s_slots][32*128*128]
    int s_slots = 1;              // GDN state slots per layer (NT_MAX + 1 with speculation: a ring; a verify step
                                  // writes the state after each of its tokens to the slots after the current one)
    int s_cur = 0;                // slot holding the current state
    // MTP drafter (blk.40): one QSA layer + MoE + head mixer, sharing token_embd and the lm_head
    bool mtp = false;
    Layer M;
    DT eh_proj, mtp_enorm, mtp_hnorm, mtp_head_norm, mtp_head_down, mtp_head_up;
    float * mres = nullptr;       // [NT][8192] MTP residual
    float * memb = nullptr;       // [NT][8192] embeddings (4 copies, stream 0 used)
    float * mtp_h = nullptr;      // [n_req][8192] last MTP residual: the h of the next chained draft
    float * mhb = nullptr;        // [NT][8192] chained h gathered by request (several requests)
    int mtp_window = 0;           // > 0: the MTP layer attends to the last mtp_window positions (its cache a ring)
    int * d_pt_mtp = nullptr;     // the MTP cache's page table: request r's page i -> ring page r·w + i % w
    KvPages mtp_pages() const { return mtp_window > 0 ? KvPages{d_pt_mtp, pt_stride} : pages(); }
    uint8_t * mein_q = nullptr;   // [NT][4 streams][128 q8_1 blocks]: concat(enorm(e), hnorm(h_s))
    StepIO * d_mio = nullptr, * h_mio = nullptr;
    cudaGraphExec_t mgx[2][2][NT_MAX + 1] = {};   // [full head][from trunk][tokens]
    std::vector<char> in_draft;   // [N_VOCAB] token is in the reduced draft head
    int * h_ids_dbg = nullptr;    // CHERT_IDS: [40][NT_MAX][8] expert ids of the last step (debug)
    int mtp_pos_off = 0;          // MTP rope/cache position = trunk position of h + this
    int draft_vocab = N_VOCAB;    // MTP head over draft_vocab tokens only
    DT dhead;                     // the lm_head rows of those tokens (or the first draft_vocab rows)
    int * dmap = nullptr;         // [draft_vocab] row -> token id (nullptr: identity)
    // ranked token ids (most frequent first): the draft head keeps the first n
    void set_draft_vocab(const std::vector<int> & rank, int n) {
        use();
        draft_vocab = std::min(n, N_VOCAB);
        dhead = output;
        dhead.ne1 = draft_vocab;
        in_draft.assign(N_VOCAB, 0);
        for (int i = 0; i < draft_vocab; ++i) in_draft[rank.empty() ? i : rank[i]] = 1;
        if (rank.empty()) return;
        int * didx = nullptr;
        CK(cudaMalloc(&didx, draft_vocab * 4));
        CK(cudaMemcpy(didx, rank.data(), draft_vocab * 4, cudaMemcpyHostToDevice));
        uint8_t * rows = nullptr;
        CK(cudaMalloc(&rows, (size_t) draft_vocab * output.row_bytes));
        if (output.row_bytes % 4) die("lm_head rows not 4-byte sized");
        gather_rows(output.d, rows, didx, draft_vocab, output.row_bytes, st);
        CK(cudaStreamSynchronize(st));
        dhead.d = rows;
        dhead.nbytes = (size_t) draft_vocab * output.row_bytes;
        dmap = didx;
    }
    float * conv_ring = nullptr;  // [30][8][8192]
    std::vector<void *> Kc, Vc;
    std::vector<float *> kraw, pooled;
    size_t state_bytes = 0;

    cudaStream_t st = nullptr;
    bool prof = false;
    std::vector<cudaEvent_t> pev;
    std::vector<std::string> plab;
    void mark(const char * label) {
        if (!prof) return;
        cudaEvent_t e;
        CK(cudaEventCreate(&e));
        cudaStreamCaptureStatus cs;
        CK(cudaStreamIsCapturing(st, &cs));
        if (cs == cudaStreamCaptureStatusActive) CK(cudaEventRecordWithFlags(e, st, cudaEventRecordExternal));
        else CK(cudaEventRecord(e, st));   // prompt chunks run outside graphs
        pev.push_back(e);
        plab.push_back(label);
    }
    void prof_report(int runs);
    std::set<std::string> skipset;
    bool on(const char * l) const { return skipset.find(l) == skipset.end(); }
    std::map<std::string, double> pacc;
    void prof_collect() {
        for (size_t i = 0; i + 1 < pev.size(); ++i) {
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, pev[i], pev[i + 1]));
            pacc[plab[i]] += ms;
        }
    }
    cudaGraphExec_t gexec = nullptr;          // single-token step (= gx[1])
    cudaGraphExec_t gx[NT_MAX + 1] = {};      // step of n tokens
    std::vector<int> history;  // tokens by position (the active request's; the others are parked)
    // ---- several requests (P4): request slots with their own state; KV rows from one pool of 256-position pages
    int n_req = 1;                 // request slots
    int pool_pages = 0;            // KV pool size in pages (default: every request at max_ctx)
    int pt_stride = 0;             // pages of one request at max_ctx
    int * d_pt = nullptr;          // page table [n_req][pt_stride] on this part
    cudaStream_t cst = nullptr;    // page-table updates
    int * pt_pin = nullptr;        // pinned staging row for them
    std::vector<int> h_pt, npages, free_pages;   // head part: host table, pages per request, free pool pages
    long long s_req = 0;           // floats between requests' GDN states
    int cur_req = 0;               // the request in history / s_cur
    struct Parked { std::vector<int> history; int s_cur = 0; };
    std::vector<Parked> parked;
    KvPages pages() const { return KvPages{d_pt, pt_stride}; }
    void use_req(int r) {
        if (r == cur_req) return;
        if (r < 0 || r >= n_req) die("no request slot " + std::to_string(r));
        parked[cur_req].history.swap(history);
        parked[cur_req].s_cur = s_cur;
        cur_req = r;
        history.swap(parked[r].history);
        s_cur = parked[r].s_cur;
    }
    std::vector<int> & hist_of(int r) { return r == cur_req ? history : parked[r].history; }
    int & scur_of(int r) { return r == cur_req ? s_cur : parked[r].s_cur; }
    // pages for positions 0 .. upto of request r; the table goes to every part on its stream
    void ensure_pages(int r, int upto) {
        const int need = upto / KV_PAGE_N + 1;
        if (need > pt_stride) die("context full");
        bool dirty = false;
        while (npages[r] < need) {
            if (free_pages.empty()) die("KV pool full (" + std::to_string(pool_pages) + " pages)");
            h_pt[(size_t) r * pt_stride + npages[r]++] = free_pages.back();
            free_pages.pop_back();
            dirty = true;
        }
        if (dirty)
            for (Engine * q = this; q; q = q->nx) {
                q->use();
                // from pinned memory on a copy stream, waited for: done before any lane's next step reads it
                // (a cudaMemcpy from pageable memory may return before the data has landed)
                if (!q->cst) {
                    CK(cudaStreamCreateWithFlags(&q->cst, cudaStreamNonBlocking));
                    CK(cudaHostAlloc((void **) &q->pt_pin, pt_stride * sizeof(int), cudaHostAllocPortable));
                }
                memcpy(q->pt_pin, h_pt.data() + (size_t) r * pt_stride, pt_stride * sizeof(int));
                CK(cudaMemcpyAsync(q->d_pt + (size_t) r * pt_stride, q->pt_pin, pt_stride * sizeof(int),
                                   cudaMemcpyHostToDevice, q->cst));
                CK(cudaStreamSynchronize(q->cst));
            }
        use();
    }
    // forget request r: its pages go back to the pool, its state is zeroed
    void free_req(int r) {
        for (int i = npages[r] - 1; i >= 0; --i) free_pages.push_back(h_pt[(size_t) r * pt_stride + i]);
        std::sort(free_pages.rbegin(), free_pages.rend());   // the lowest page is handed out first
        npages[r] = 0;
        hist_of(r).clear();
        scur_of(r) = 0;
        for (Engine * q = this; q; q = q->nx) q->zero_req(r);
        use();
    }
    void zero_req(int r) {   // on the copy stream, waited for (the steps' streams do not wait for the legacy one)
        use();
        if (!cst) {
            CK(cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking));
            CK(cudaHostAlloc((void **) &pt_pin, pt_stride * sizeof(int), cudaHostAllocPortable));
        }
        CK(cudaMemsetAsync(S + (size_t) r * s_req, 0, (size_t) s_req * 4, cst));
        CK(cudaMemsetAsync(conv_ring + (size_t) r * 30 * 8 * 8192, 0, (size_t) 30 * 8 * 8192 * 4, cst));
        CK(cudaMemsetAsync(ple_ring + (size_t) r * 16 * 8192, 0, 16 * 8192 * 4, cst));
        for (auto * k : kraw) if (k) CK(cudaMemsetAsync(k + (size_t) r * 8 * 128, 0, 8 * 128 * 4, cst));
        CK(cudaStreamSynchronize(cst));
    }

    DT get(const std::string & n, bool required = true) {
        auto it = w.find(n);
        if (it == w.end()) {
            if (required) die("missing tensor " + n);
            return DT{};
        }
        return it->second;
    }

    // a second request on the same part: same weights, own buffers, state, stream and graph
    void share_weights(const Engine & o) {
        dev = o.dev; l0 = o.l0; l1 = o.l1;
        arena = o.arena; arena_size = o.arena_size; w = o.w;
        for (int i = 0; i < N_LAYER; ++i) L[i] = o.L[i];
        tok_embd = o.tok_embd; out_hc_norm = o.out_hc_norm; out_hc_down = o.out_hc_down; out_hc_up = o.out_hc_up;
        output = o.output; ple_table = o.ple_table; ple_mult = o.ple_mult; ple_off = o.ple_off;
        ple_vocab = o.ple_vocab; ple_host = o.ple_host; ple_devp = o.ple_devp; pmeta = o.pmeta; ple_map = o.ple_map;
        top_pools = o.top_pools;
    }

    void share_mtp(const Engine & o) {
        mtp = o.mtp; M = o.M; eh_proj = o.eh_proj; mtp_enorm = o.mtp_enorm; mtp_hnorm = o.mtp_hnorm;
        mtp_head_norm = o.mtp_head_norm; mtp_head_down = o.mtp_head_down; mtp_head_up = o.mtp_head_up;
        mtp_pos_off = o.mtp_pos_off; mtp_window = o.mtp_window; draft_vocab = o.draft_vocab; dhead = o.dhead;
        dmap = o.dmap; in_draft = o.in_draft;
    }
    bool wanted(const std::string & name) const {
        if (name.rfind("token_embd", 0) == 0 && mtp && last()) return true;   // the MTP embeds its draft tokens
        if (name.rfind("blk.", 0) == 0) {
            const int il = std::atoi(name.c_str() + 4);
            if (il == N_LAYER) return false;   // blk.40 = MTP: load_mtp() reads and converts it
            return il < N_LAYER && owns(il);
        }
        if (name.rfind("token_embd", 0) == 0) return first();
        if (name.rfind("output", 0) == 0) return last();
        return false;
    }

    void load(const std::string & p1, const std::string & p2) {
        use();
        auto t0 = std::chrono::steady_clock::now();
        g1 = std::make_unique<GGUF>(p1);
        g2 = std::make_unique<GGUF>(p2);
        ple_table = g2->find("per_layer_token_embd.weight");
        if (!ple_table) die("PLE table not found in " + p2);
        if (ple_table->type != T_IQ4_NL) die("PLE table must be IQ4_NL");
        for (auto v : g1->getai("qwen4exp.ple.layer_multipliers")) ple_mult.push_back((uint64_t) v);
        for (auto v : g1->getai("qwen4exp.ple.head_offsets")) ple_off.push_back((uint64_t) v);
        for (auto v : g1->getai("qwen4exp.ple.head_vocab_sizes")) ple_vocab.push_back((uint64_t) v);
        if (ple_mult.size() != 3 || ple_off.size() != 16 || ple_vocab.size() != 16) die("unexpected PLE metadata");
        if (ple_table->row_bytes != 72) die("unexpected PLE row size");
        for (int i = 0; i < 3; ++i) pmeta.mult[i] = ple_mult[i];
        for (int i = 0; i < 16; ++i) { pmeta.off[i] = ple_off[i]; pmeta.vocab[i] = ple_vocab[i]; }
        pmeta.eos = 248044;
        pmeta.staged = g_ple_map;
        ple_map = g_ple_map;
        if (owns(1) && ple_map) {
            printf("[chert] PLE table %.2f GiB read from the mapped file per step (--ple-map)\n", ple_table->nbytes / 1073741824.0);
            start_ple_trimmer(ple_table->data, ple_table->nbytes);
        } else if (owns(1)) {
            auto t0 = std::chrono::steady_clock::now();
            if (cudaHostAlloc(&ple_host, ple_table->nbytes, cudaHostAllocMapped) == cudaSuccess) {
                if (g2->read_range(g2->file_offset(ple_table->data), ple_host, ple_table->nbytes)) {
                    CK(cudaHostGetDevicePointer(&ple_devp, ple_host, 0));
                    printf("[chert] PLE table %.2f GiB pinned in host RAM, gathered by the GPU (%.1f s)\n",
                           ple_table->nbytes / 1073741824.0,
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                } else {
                    cudaFreeHost(ple_host);
                    ple_host = nullptr;
                }
            } else {
                cudaGetLastError();
                ple_host = nullptr;
            }
            if (!ple_host) printf("[chert] PLE table could not be pinned; using the host gather (slower)\n");
        }

        // upload every trunk tensor (blk.40 = MTP is skipped in P1)
        std::vector<const GTensor *> up;
        size_t total = 0;
        // the token embedding (bf16, 0.95 GiB) stays in pinned host RAM: a step reads one 4 KB row per token
        // through the mapping. CHERT_EMBD_GPU=1 uploads it.
        const bool embd_host = !chert_env("EMBD_GPU");
        for (auto & kv : g1->tensors) {
            if (!wanted(kv.first)) continue;
            if (embd_host && kv.first == "token_embd.weight") {
                const GTensor & t = kv.second;
                // one pinned copy serves both cards: it is portable and mapped, so the second part maps the first
                // part's copy instead of pinning another 0.95 GiB
                static void * shared_hp = nullptr;
                static size_t shared_bytes = 0;
                void * hp = nullptr;
                const bool reuse = shared_hp && shared_bytes == t.nbytes;
                if (reuse) hp = shared_hp;
                if (reuse || (cudaHostAlloc(&hp, t.nbytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                              g1->read_range(g1->file_offset(t.data), hp, t.nbytes))) {
                    if (!reuse) { shared_hp = hp; shared_bytes = t.nbytes; }
                    DT d;
                    void * dp = nullptr;
                    CK(cudaHostGetDevicePointer(&dp, hp, 0));
                    d.d = (const uint8_t *) dp;
                    d.type = t.type; d.ne0 = t.ne[0]; d.ne1 = t.ne[1]; d.ne2 = t.ne[2];
                    d.row_bytes = t.row_bytes; d.nbytes = t.nbytes;
                    w[t.name] = d;
                    embd_hostp = hp;
                    printf(reuse ? "[chert] token embedding: the pinned copy above, mapped into this GPU too\n"
                                 : "[chert] token embedding %.2f GiB in pinned host RAM\n", t.nbytes / 1073741824.0);
                    continue;
                }
                cudaGetLastError();
                if (hp) cudaFreeHost(hp);
                printf("[chert] token embedding could not be pinned; uploading it\n");
            }
            up.push_back(&kv.second);
            total += (kv.second.nbytes + 255) & ~(size_t) 255;
        }
        arena_size = total;
        CK(cudaMalloc(&arena, total));
        size_t off = 0;
        const size_t CH = 64u << 20;
        void * stage[2];
        CK(cudaMallocHost(&stage[0], CH));
        CK(cudaMallocHost(&stage[1], CH));
        cudaEvent_t ev[2];
        CK(cudaEventCreate(&ev[0]));
        CK(cudaEventCreate(&ev[1]));
        CK(cudaEventRecord(ev[0], st));
        CK(cudaEventRecord(ev[1], st));
        int bi = 0;
        for (auto * t : up) {
            for (size_t a = 0; a < t->nbytes; a += CH) {
                const size_t n = std::min(CH, t->nbytes - a);
                CK(cudaEventSynchronize(ev[bi]));
                // ReadFile into the pinned stage (not memcpy from the mapping: mapped pages would stay in our
                // working set, ~15 GB of it)
                if (!g1->read_range(g1->file_offset(t->data) + a, stage[bi], n)) die("read failed: " + t->name);
                CK(cudaMemcpyAsync(arena + off + a, stage[bi], n, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev[bi], st));
                bi ^= 1;
            }
            DT d;
            d.d = arena + off;
            d.type = t->type;
            d.ne0 = t->ne[0];
            d.ne1 = t->ne[1];
            d.ne2 = t->ne[2];
            d.row_bytes = t->row_bytes;
            d.nbytes = t->nbytes;
            w[t->name] = d;
            off += (t->nbytes + 255) & ~(size_t) 255;
        }
        CK(cudaStreamSynchronize(st));
        cudaFreeHost(stage[0]);
        cudaFreeHost(stage[1]);
        cudaEventDestroy(ev[0]);
        cudaEventDestroy(ev[1]);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[chert] GPU %d: layers %d-%d, uploaded %zu tensors, %.2f GiB in %.1f s\n", dev, l0, l1 - 1, up.size(),
               total / 1073741824.0, secs);

        if (first() || (mtp && last())) {
            tok_embd = get("token_embd.weight");
            if (tok_embd.type != T_BF16) die("unexpected token_embd type");
        }
        if (last()) {
            out_hc_norm = get("output_hc_norm.weight");
            out_hc_down = get("output_hc_down.weight");
            out_hc_up = get("output_hc_up.weight");
            output = get("output.weight");
            if (out_hc_down.type != T_BF16 || out_hc_up.type != T_BF16) die("unexpected head types");
        }
        for (int il = l0; il < l1; ++il) {
            Layer & l = L[il];
            auto n = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
            l.qsa = (il % 4) == 3;
            l.hc_attn_norm = get(n("hc_attn_norm.weight"));
            l.hc_attn_di = get(n("hc_attn_down_inject.weight"));
            l.hc_attn_up = get(n("hc_attn_up.weight"));
            l.hc_ffn_norm = get(n("hc_ffn_norm.weight"));
            l.hc_ffn_di = get(n("hc_ffn_down_inject.weight"));
            l.hc_ffn_up = get(n("hc_ffn_up.weight"));
            for (DT * d : {&l.hc_attn_di, &l.hc_attn_up, &l.hc_ffn_di, &l.hc_ffn_up}) {
                if (d->type != T_Q8_0) die("HC weights must be Q8_0 in " + n(""));
                repack_q8_0((void *) d->d, (int) d->ne1, (int) d->ne0, st);  // aligned layout for the HC kernels
            }
            if (l.hc_attn_di.ne0 != 8192 || l.hc_attn_di.ne1 != 260 || l.hc_attn_up.ne0 != 256 || l.hc_attn_up.ne1 != 8192)
                die("unexpected HC weight shapes");
            if (!l.qsa) {
                l.qkvz = get(n("attn_qkv_gate.weight"));
                l.ba = get(n("ssm_beta_alpha.weight"));
                l.conv = get(n("ssm_conv1d.weight"));
                l.dt = get(n("ssm_dt.bias"));
                l.ssm_a = get(n("ssm_a"));
                l.ssm_norm = get(n("ssm_norm.weight"));
                l.ssm_out = get(n("ssm_out.weight"));
                if (l.conv.type != T_F32) die("ssm_conv1d must be F32");
            } else {
                l.wq = get(n("attn_q.weight"));
                l.wk = get(n("attn_k.weight"));
                l.wv = get(n("attn_v.weight"));
                l.wo = get(n("attn_output.weight"));
                l.qn = get(n("attn_q_norm.weight"));
                l.kn = get(n("attn_k_norm.weight"));
                l.iq = get(n("indexer.q_proj.weight"));
                l.ik = get(n("indexer.k_proj.weight"));
                l.iqn = get(n("indexer.q_norm.weight"));
                l.ikn = get(n("indexer.k_norm.weight"));
            }
            if (il == 1) {
                l.ple_key = get(n("ple_key.weight"));
                l.ple_value = get(n("ple_value.weight"));
                l.ple_nk = get(n("ple_norm_key.weight"));
                l.ple_nq = get(n("ple_norm_query.weight"));
                l.ple_nc = get(n("ple_norm_conv.weight"));
                l.ple_conv = get(n("ple_conv1d.weight"));
                if (l.ple_key.type != T_BF16 || l.ple_value.type != T_BF16 || l.ple_conv.type != T_BF16)
                    die("unexpected PLE weight types");
            }
            l.router = get(n("ffn_gate_inp.weight"));
            l.gate_e = get(n("ffn_gate_exps.weight"));
            l.up_e = get(n("ffn_up_exps.weight"));
            l.down_e = get(n("ffn_down_exps.weight"));
            l.sh_gate_inp = get(n("ffn_gate_inp_shexp.weight"));
            l.sh_gate = get(n("ffn_gate_shexp.weight"));
            l.sh_up = get(n("ffn_up_shexp.weight"));
            l.sh_down = get(n("ffn_down_shexp.weight"));
            if (l.router.type != T_F32 || l.sh_gate_inp.type != T_F32) die("router must be F32");
            if (l.gate_e.type != l.up_e.type) die("gate/up expert types differ in " + n(""));
            if (l.sh_gate.type != l.sh_up.type) die("shared gate/up types differ in " + n(""));
            if (l.sh_gate.type != T_Q8_0 || l.sh_down.type != T_Q8_0) die("shared expert must be Q8_0 in " + n(""));
            for (DT * d : {&l.gate_e, &l.up_e, &l.down_e, &l.sh_gate, &l.sh_up, &l.sh_down})
                if (moe_split_type(d->type))  // the MoE kernel reads these types split (block scales first in a row)
                    split_d((void *) d->d, (long long) d->nbytes / d->row_bytes, (int) d->ne0, d->type, st);
            if (chert_env("TYPES"))
                printf("[types] L%d gate/up %s down %s\n", il, gtype_info(l.gate_e.type).name, gtype_info(l.down_e.type).name);
            CK(cudaMalloc(&l.router257, 257 * 2048 * 4));
            CK(cudaMemcpy(l.router257, l.router.d, 256 * 2048 * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy((uint8_t *) l.router257 + 256 * 2048 * 4, l.sh_gate_inp.d, 2048 * 4, cudaMemcpyDeviceToDevice));
            if (l.qsa) {
                for (DT * d : {&l.wk, &l.wv, &l.iq, &l.ik})
                    if (d->type != T_BF16 || d->ne0 != 2048) die("QSA k/v/indexer weights must be BF16 in " + n(""));
                CK(cudaMalloc(&l.kvi, (size_t) 1664 * 2048 * 2));
                uint8_t * dst = (uint8_t *) l.kvi;
                for (DT * d : {&l.wk, &l.wv, &l.iq, &l.ik}) {
                    CK(cudaMemcpy(dst, d->d, d->nbytes, cudaMemcpyDeviceToDevice));
                    dst += d->nbytes;
                }
            }
        }
    }

    template <class T> T * dalloc(size_t n) {
        T * p = nullptr;
        CK(cudaMalloc(&p, n * sizeof(T)));
        CK(cudaMemset(p, 0, n * sizeof(T)));
        return p;
    }

    void alloc(int ctx) {
        use();
        max_ctx = (ctx + 3) / 4 * 4;
        if (!h_io) {  // shared by all parts: portable so every GPU can copy from/to it
            CK(cudaHostAlloc((void **) &h_io, NT_MAX * sizeof(StepIO), cudaHostAllocPortable));
            memset(h_io, 0, NT_MAX * sizeof(StepIO));
        }
        // per-token buffers hold NT_MAX tokens (batched steps); scratch used one token at a time does not
        const int NTk = NT_MAX;
        d_io = dalloc<StepIO>(NTk);
        res = dalloc<float>(NTk * 8192);
        xn = dalloc<float>(NTk * 8192);
        raw260 = dalloc<float>(NTk * 260);
        x = dalloc<float>(NTk * 2048);
        big = dalloc<float>(NTk * 12288);
        ba = dalloc<float>(NTk * 64);
        gdn_out = dalloc<float>(NTk * 4096);
        y = dalloc<float>(NTk * 2048);
        xq = dalloc<uint8_t>(NTk * 64 * 36);
        gdn_q = dalloc<uint8_t>(NTk * 128 * 36);
        attn_q = dalloc<uint8_t>(NTk * 128 * 36);
        Qf = dalloc<float>(NTk * 8192);
        Kp = dalloc<float>(512);
        Vp = dalloc<float>(512);
        IQ = dalloc<float>(512);
        IK = dalloc<float>(128);
        // attention scratch for every token of a step (qsa_attend_n)
        qr = dalloc<float>((size_t) NTk * 16 * 256);
        iqr = dalloc<float>((size_t) NTk * 512);
        score_stride = max_ctx / 4 + 4;
        score = dalloc<float>((size_t) NTk * score_stride);
        cells_stride = 4 * TOP_POOLS + 8;
        cells = dalloc<int>((size_t) NTk * cells_stride);
        ncells = dalloc<int>(NTk + 4);
        po = dalloc<float>((size_t) NTk * MAX_CHUNKS * 16 * 256);
        pm = dalloc<float>((size_t) NTk * MAX_CHUNKS * 16);
        pl = dalloc<float>((size_t) NTk * MAX_CHUNKS * 16);
        attn_out = dalloc<float>(NTk * 4096);
        logits_r = dalloc<float>(NTk * 260);
        ids = dalloc<int>(NTk * 8);
        moe_w = dalloc<float>(NTk * 9);
        h = dalloc<float>(NTk * 9 * 512);
        moe_out = dalloc<float>(NTk * 9 * 2048);
        ple_key = dalloc<float>(NTk * 8192);
        ple_value = dalloc<float>(NTk * 2048);
        ple_ring = sh ? sh->ple_ring : dalloc<float>((size_t) n_req * 16 * 8192);
        logits = dalloc<float>((size_t) NTk * N_VOCAB);
        dbg = dalloc<float>((size_t) N_LAYER * 8192);
        probe = dalloc<float>(51200);
        hc_ss = dalloc<float>(82 * 4);
        hc_part = dalloc<float>(NTk * 260);  // per token: 256 group sums + rs[4]
        CK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        ple_emb = dalloc<float>(NTk * 2048);
        CK(cudaMallocHost(&h_ple, 2048 * 4));
        if (ple_map) {
            CK(cudaHostAlloc(&ple_stage, NT_MAX * 16 * 72, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void **) &ple_stage_d, ple_stage, 0));
        }
        KVI = dalloc<float>(NTk * 1664);
        counter = dalloc<unsigned>(4);
        ghist = dalloc<unsigned>((size_t) NTk * 4096);
        xwq = dalloc<uint8_t>(NTk * 9216);
        // GDN state: s_slots per layer (1 normally; NT_MAX + 1 when speculating, so a rejected draft costs nothing
        // to undo: the accepted token's slot becomes the current one)
        s_req = (long long) (g_hi() - g_lo()) * s_slots * 32 * 128 * 128;   // this part's GDN layers only
        S = sh ? sh->S : dalloc<float>((size_t) n_req * s_req);
        conv_ring = sh ? sh->conv_ring : dalloc<float>((size_t) n_req * 30 * 8 * 8192);
        state_bytes = sh ? 0 : (size_t) n_req * (s_req * 4 + (size_t) 30 * 8 * 8192 * 4);
        CK(cudaEventCreateWithFlags(&lane_ev, cudaEventDisableTiming));
        const size_t kv_row = g_kv8 ? 2 * 272 : 2 * 256 * 2;   // bytes per position of K (and of V): 2 kv groups
        pt_stride = (max_ctx + KV_PAGE_N - 1) / KV_PAGE_N;
        if (pool_pages <= 0) pool_pages = n_req * pt_stride;
        const size_t prow = (size_t) pool_pages * KV_PAGE_N;   // pool rows (positions)
        d_pt = sh ? sh->d_pt : dalloc<int>((size_t) n_req * pt_stride);
        h_pt.assign((size_t) n_req * pt_stride, 0);
        npages.assign(n_req, 0);
        free_pages.clear();
        for (int i = pool_pages - 1; i >= 0; --i) free_pages.push_back(i);
        parked.assign(n_req, Parked{});
        if (sh) { Kc = sh->Kc; Vc = sh->Vc; kraw = sh->kraw; pooled = sh->pooled; }   // MTP's cache included
        for (int i = 0; i < 10 && !sh; ++i) {
            if (!owns(4 * i + 3)) {
                Kc.push_back(nullptr); Vc.push_back(nullptr); kraw.push_back(nullptr); pooled.push_back(nullptr);
                continue;
            }
            Kc.push_back(dalloc<uint8_t>(prow * kv_row));
            Vc.push_back(dalloc<uint8_t>(prow * kv_row));
            kraw.push_back(dalloc<float>((size_t) n_req * 8 * 128));                 // ring of 8 raw keys per request
            pooled.push_back(dalloc<float>((size_t) pool_pages * KV_PAGE_N / 4 * 128 / 2));   // f16 pooled keys
            state_bytes += prow * kv_row * 2 + (size_t) pool_pages * KV_PAGE_N / 4 * 128 * 2;
        }
        if (chert_env("IDS")) CK(cudaHostAlloc(&h_ids_dbg, N_LAYER * NT_MAX * 8 * 4, cudaHostAllocPortable));
        if (mtp) {  // the MTP layer's own cache: QSA slot 10 (the pool, or a ring of mtp_window per request)
            size_t mrows = prow;
            if (sh) { d_pt_mtp = sh->d_pt_mtp; mtp_h = sh->mtp_h; }
            if (mtp_window > 0 && !sh) {
                if (mtp_window % KV_PAGE_N || mtp_window > 4 * top_pools) die("--mtp-window: a multiple of 256, at most 2048");
                const int w = mtp_window / KV_PAGE_N;
                std::vector<int> t((size_t) n_req * pt_stride);
                for (int r = 0; r < n_req; ++r)
                    for (int i = 0; i < pt_stride; ++i) t[(size_t) r * pt_stride + i] = r * w + i % w;
                d_pt_mtp = dalloc<int>(t.size());
                CK(cudaMemcpy(d_pt_mtp, t.data(), t.size() * sizeof(int), cudaMemcpyHostToDevice));
                mrows = (size_t) n_req * mtp_window;
            }
            if (!sh) {
                Kc.push_back(dalloc<uint8_t>(mrows * kv_row));
                Vc.push_back(dalloc<uint8_t>(mrows * kv_row));
                kraw.push_back(dalloc<float>((size_t) n_req * 8 * 128));
                pooled.push_back(dalloc<float>(mrows / 4 * 128 / 2));
                state_bytes += mrows * kv_row * 2 + mrows / 4 * 128 * 2;
            }
            mres = dalloc<float>(NTk * 8192);
            memb = dalloc<float>(NTk * 8192);
            if (!sh) mtp_h = dalloc<float>((size_t) n_req * 8192);   // per request
            mhb = dalloc<float>((size_t) NTk * 8192);
            mein_q = dalloc<uint8_t>((size_t) NTk * 4 * 128 * 36);
            d_mio = dalloc<StepIO>(NTk);
            CK(cudaHostAlloc(&h_mio, NTk * sizeof(StepIO), cudaHostAllocPortable));
            memset(h_mio, 0, NTk * sizeof(StepIO));
        }
        size_t fr = 0, tt = 0;
        CK(cudaMemGetInfo(&fr, &tt));
        printf("[chert] GPU %d: state for %d request%s x %d tokens (KV pool %d tokens) %.2f GiB; %.2f GiB free\n", dev,
               n_req, n_req > 1 ? "s" : "", max_ctx, pool_pages * KV_PAGE_N, state_bytes / 1073741824.0,
               fr / 1073741824.0);
    }

    void reset() {
        use();
        CK(cudaMemset(S, 0, (size_t) n_req * s_req * 4));
        CK(cudaMemset(conv_ring, 0, (size_t) n_req * 30 * 8 * 8192 * 4));
        CK(cudaMemset(ple_ring, 0, (size_t) n_req * 16 * 8192 * 4));
        for (auto * k : kraw) if (k) CK(cudaMemset(k, 0, (size_t) n_req * 8 * 128 * 4));
        CK(cudaDeviceSynchronize());   // the steps' non-blocking streams do not wait for these
        s_cur = 0;
        history.clear();
        cur_req = 0;
        for (auto & q : parked) q = Parked{};
        npages.assign(n_req, 0);
        free_pages.clear();
        for (int i = pool_pages - 1; i >= 0; --i) free_pages.push_back(i);
        if (nx) nx->reset();
    }

    // y = W x, choosing the q8_1 or float path by weight type
    void mv(const DT & W, const void * xqv, const float * xf, float * out) {
        if (W.type == T_BF16) {
            gemv_bf16(W.d, (int) W.ne0, (int) W.ne1, xf, out, st);
        } else if (W.type == T_F32) {
            gemv_f32(W.d, (int) W.ne0, (int) W.ne1, xf, out, st);
        } else {
            GemvArgs a;
            a.Wa = W.d;
            a.row_bytes = W.row_bytes;
            a.ncols = (int) W.ne0;
            a.nrows = (int) W.ne1;
            a.x = xqv;
            a.y = out;
            if (!gemv_q(W.type, a, st)) die("unsupported weight type " + std::to_string(W.type));
        }
    }

    // y = W x for nt tokens: columns xq (q8_1 blocks apart), xf (floats apart), out (floats apart). The dense
    // quantised types always use the column kernel, so a token gets the same arithmetic whatever nt is.
    void mvb(const DT & W, const void * xqv, int xq_col, const float * xf, int xf_col, float * out, int out_col, int nt) {
        if (W.type == T_BF16) {
            gemv_bf16(W.d, (int) W.ne0, (int) W.ne1, xf, out, st, 1.0f, nt, xf_col, out_col);
        } else if (W.type == T_F32) {
            for (int j = 0; j < nt; ++j) gemv_f32(W.d, (int) W.ne0, (int) W.ne1, xf + j * xf_col, out + j * out_col, st);
        } else {
            GemvArgs a;
            a.Wa = W.d; a.row_bytes = W.row_bytes; a.ncols = (int) W.ne0; a.nrows = (int) W.ne1;
            a.x = xqv; a.y = out;
            a.nc = nt; a.x_col = xq_col; a.y_col = out_col;
            if (!gemv_q(W.type, a, st)) {
                if (nt > 1) die("no column kernel for weight type " + std::to_string(W.type));
                a.nc = 1;
                if (!gemv_q(W.type, a, st)) die("unsupported weight type " + std::to_string(W.type));
            }
        }
    }
    // the column kernel when the type has one (nc = 1 included), else the plain one
    bool gemv_cols(int type, GemvArgs a, int nt) {
        if (gemv_q(type, a, st)) return true;
        if (nt > 1) return false;
        a.nc = 1;
        return gemv_q(type, a, st);
    }

    void moe(const Layer & l, int which = 0, int nt = 1) {
        MoeArgs m;
        m.t_gu = (int) l.gate_e.type;
        m.t_d = (int) l.down_e.type;
        m.eg = l.gate_e.d; m.eu = l.up_e.d; m.ed = l.down_e.d;
        m.sg = l.sh_gate.d; m.su = l.sh_up.d; m.sd = l.sh_down.d;
        m.e_row_gu = l.gate_e.row_bytes; m.e_stride_gu = l.gate_e.row_bytes * l.gate_e.ne1; m.s_row_gu = l.sh_gate.row_bytes;
        m.e_row_d = l.down_e.row_bytes; m.e_stride_d = l.down_e.row_bytes * l.down_e.ne1; m.s_row_d = l.sh_down.row_bytes;
        m.ids = ids; m.x = xq; m.hf = h; m.out = moe_out; m.nt = nt;
        for (const void * p : {(const void *) m.eg, (const void *) m.eu, (const void *) m.ed, (const void *) m.sg,
                               (const void *) m.su, (const void *) m.sd})
            if ((uintptr_t) p % 16) die("MoE weights must be 16-byte aligned");
        if (!moe_ffn(m, st, which)) die("unsupported expert type");
    }

    int cur_nt = 1;  // tokens of the graph being recorded
    void hc(int mode, const DT & norm, const DT & di, const DT & up, const float * yy, int & mix) {
        HcArgs a{res, yy, moe_w, raw260, mode, (const float *) norm.d, xwq, hc_ss + 4 * mix, di.d, up.d, x, xq, hc_part};
        a.nt = cur_nt;
        hc_mix(a, st);
        ++mix;
    }

    void pr(int il, size_t off, const void * src, size_t nfloat) {
        if (dump && il == 0) CK(cudaMemcpyAsync(probe + off, src, nfloat * 4, cudaMemcpyDeviceToDevice, st));
    }

    // one step of nt consecutive tokens (positions h_io[0].pos ..): the weights are read once for all of them
    void record(int nt = 1) {
        cur_nt = nt;
        if (nt > 1 && dump) die("--dump needs single-token steps");
        auto XQ = [&](void * base, int blocks, int j) { return (void *) ((uint8_t *) base + (size_t) j * blocks * 36); };
        CK(cudaMemcpyAsync(d_io, h_io, nt * sizeof(StepIO), cudaMemcpyHostToDevice, st));
        CK(cudaMemsetAsync(hc_ss, 0, 82 * 4 * sizeof(float), st));
        if (first()) for (int j = 0; j < nt; ++j) embed(tok_embd.d, d_io + j, res + j * 8192, st);
        else hop_recv(hop, res, d_io, st, nt * 8192);   // residual of layer l0-1, already combined by the sender
        int qi = l0 / 4, gi = l0 - l0 / 4, mix = 0;
        for (int il = l0; il < l1; ++il) {
            const Layer & l = L[il];
            const bool fresh = il == l0 && !first();
            if (il == 1) {
                if (!dump && !fresh)
                    for (int j = 0; j < nt; ++j)
                        combine_moe(res + j * 8192, moe_out + (size_t) j * 9 * 2048, moe_w + j * 9, raw260 + j * 260, st);
                for (int j = 0; j < nt; ++j) {
                    if (ple_map) ple_gather(ple_stage_d + j * 16 * 72, pmeta, d_io + j, ple_emb + j * 2048, st);
                    else if (ple_devp) ple_gather(ple_devp, pmeta, d_io + j, ple_emb + j * 2048, st);
                    else if (nt == 1) CK(cudaMemcpyAsync(ple_emb, h_ple, 2048 * 4, cudaMemcpyHostToDevice, st));
                    else die("batched steps need the pinned PLE table");
                }
                gemv_bf16(l.ple_key.d, 2048, 8192, ple_emb, ple_key, st, 1.0f, nt, 2048, 8192);
                gemv_bf16(l.ple_value.d, 2048, 2048, ple_emb, ple_value, st, 1.0f, nt, 2048, 2048);
                for (int j = 0; j < nt; ++j)  // the PLE conv ring runs through positions in order
                    ple_mix(res + j * 8192, ple_key + j * 8192, ple_value + j * 2048, (const float *) l.ple_nk.d,
                            (const float *) l.ple_nq.d, (const float *) l.ple_nc.d, l.ple_conv.d, ple_ring, d_io + j, st);
                if (on("hc")) hc(0, l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, moe_out, mix);
            } else {
                if (on("hc")) hc((il == 0 || dump || fresh) ? 0 : 2, l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, moe_out, mix);
            }
            pr(il, 0, x, 2048);
            pr(il, 2048, raw260, 260);
            if (!l.qsa) {
                GemvArgs a;
                a.Wa = l.qkvz.d; a.row_bytes = l.qkvz.row_bytes; a.ncols = 2048; a.nrows = (int) l.qkvz.ne1;
                a.x = xq; a.y = big;
                a.tail = l.ba.d; a.tail_rows = 64; a.tail_x = x; a.tail_y = ba;
                a.nc = nt; a.x_col = 64; a.y_col = 12288; a.tx_col = 2048; a.ty_col = 64;
                if (l.ba.type != T_BF16) die("ssm_beta_alpha must be BF16");
                if (on("qkvz") && !gemv_cols(l.qkvz.type, a, nt)) die("unsupported qkvz type");
                if (on("gdn_core"))  // recurrent: the kernel runs the tokens in order, state in registers
                    gdn_core(big, (const float *) l.conv.d, conv_ring + (size_t) gi * 8 * 8192, d_io, ba,
                             (const float *) l.dt.d, (const float *) l.ssm_a.d,
                             S + (size_t) (gi - g_lo()) * s_slots * 32 * 128 * 128, (const float *) l.ssm_norm.d, gdn_out, gdn_q,
                             st, nt, s_req);
                if (on("ssm_out")) mvb(l.ssm_out, gdn_q, 128, gdn_out, 4096, y, 2048, nt);
                pr(il, 34336, big, 12288);
                pr(il, 46624, ba, 64);
                pr(il, 46688, gdn_out, 4096);
                ++gi;
            } else {
                GemvArgs a;
                a.Wa = l.wq.d; a.row_bytes = l.wq.row_bytes; a.ncols = 2048; a.nrows = (int) l.wq.ne1;
                a.x = xq; a.y = Qf;
                a.tail = l.kvi; a.tail_rows = 1664; a.tail_x = x; a.tail_y = KVI;
                a.nc = nt; a.x_col = 64; a.y_col = 8192; a.tx_col = 2048; a.ty_col = 1664;
                if (on("qsa_proj") && !gemv_cols(l.wq.type, a, nt)) die("unsupported attn_q type");
                for (int j = 0; j < nt; ++j) {  // K/V, pooled keys and queries of every token first
                    float * kv = KVI + j * 1664;
                    QsaPrepArgs pa{Qf + j * 8192, kv, kv + 512, kv + 1024, kv + 1536, (const float *) l.qn.d,
                                   (const float *) l.kn.d, (const float *) l.iqn.d, (const float *) l.ikn.d,
                                   qr + j * 4096, Kc[qi], Vc[qi], iqr + j * 512, kraw[qi], pooled[qi], d_io + j};
                    pa.pg = pages();
                    if (on("qsa_prep")) qsa_prep(pa, st);
                }
                {   // then the attention of all of them in one launch per kernel: each token sees the cache up to its
                    // own position, so a later token's rows are never read by an earlier one
                    QsaAttnArgs aa{iqr, pooled[qi], qr, Qf, Kc[qi], Vc[qi], score, cells, ncells, po, pm, pl,
                                   attn_out, attn_q, d_io, top_pools, MAX_CHUNKS, ghist};
                    aa.pg = pages();
                    aa.nt = nt;
                    aa.score_stride = score_stride;
                    aa.cells_stride = cells_stride;
                    if (on("qsa_attend")) qsa_attend_n(aa, st);
                }
                if (on("wo")) mvb(l.wo, attn_q, 128, attn_out, 4096, y, 2048, nt);
                ++qi;
            }
            if (on("hc")) hc(1, l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, y, mix);
            pr(il, 2560, y, 2048);
            pr(il, 4608, res, 8192);
            pr(il, 12800, x, 2048);
            pr(il, 14848, raw260, 260);
            if (on("router")) router_topk(l.router257, x, logits_r, counter, ids, moe_w, st, nt);
            if (h_ids_dbg) CK(cudaMemcpyAsync(h_ids_dbg + (size_t) il * NT_MAX * 8, ids, nt * 8 * 4, cudaMemcpyDeviceToHost, st));
            if (on("moe")) moe(l, 0, nt);
            pr(il, 15360, logits_r, 257);
            pr(il, 15872, moe_w, 9);
            pr(il, 15888, ids, 8);
            pr(il, 15904, moe_out, 9 * 2048);
            if (dump) {
                combine_moe(res, moe_out, moe_w, raw260, st);
                CK(cudaMemcpyAsync(dbg + (size_t) il * 8192, res, 8192 * 4, cudaMemcpyDeviceToDevice, st));
            }
        }
        if (!last()) {
            if (!dump)
                for (int j = 0; j < nt; ++j)
                    combine_moe(res + j * 8192, moe_out + (size_t) j * 9 * 2048, moe_w + j * 9, raw260 + j * 260, st);
            hop_send(res, hop, d_io, st, nt * 8192);
            return;
        }
        if (on("head")) {
            for (int j = 0; j < nt; ++j) {
                hc_pre(res + j * 8192, moe_out + (size_t) j * 9 * 2048, moe_w + j * 9, raw260 + j * 260, dump ? 0 : 2,
                       (const float *) out_hc_norm.d, xn + j * 8192, nullptr, st);
                gemv_bf16(out_hc_down.d, 8192, 256, xn + j * 8192, raw260 + j * 260, st);
                up_mix(out_hc_up.d, true, raw260 + j * 260, xn + j * 8192, x + j * 2048, XQ(xq, 64, j), st);
            }
        }
        if (on("lm_head")) mvb(output, xq, 64, x, 2048, logits, N_VOCAB, nt);
        for (int j = 0; j < nt; ++j) argmax(logits + (size_t) j * N_VOCAB, N_VOCAB, d_io + j, st);
        sample_tokens(logits, N_VOCAB, nt, d_io, st);   // tokens with temp > 0 (the others keep the argmax)
        CK(cudaMemcpyAsync(h_io, d_io, nt * sizeof(StepIO), cudaMemcpyDeviceToHost, st));
    }

    // ---------------------------------------------------------------- prompt chunks (P3)
    int pc = 0;                    // chunk capacity (0: prompts go through the step graphs)
    int *p_toks = nullptr, *p_ids = nullptr, *p_cells = nullptr, *p_ncells = nullptr, *p_ulist = nullptr, *p_ucnt = nullptr;
    uint8_t * p_umask = nullptr;
    int p_umstride = 0;
    StepIO *p_io = nullptr, *p_ioh = nullptr;
    float *p_res, *p_rs, *p_raw, *p_g, *p_x, *p_big, *p_ba, *p_gdn, *p_y, *p_kvi, *p_qr, *p_iqr, *p_att;
    float *p_logits, *p_mw, *p_gu, *p_moe, *p_emb, *p_key, *p_val, *p_nv, *p_score, *p_gscr;
    unsigned * p_hist = nullptr;
    void *p_xq, *p_loq, *p_loq2, *p_xq2, *p_gdnq, *p_attq, *p_hq, *p_shq;
    Q8S q_xq, q_loq, q_loq2, q_xq2, q_gdnq, q_attq, q_hq, q_shq;   // the same buffers as q8s
    MoeSort p_ms{};
    int p_sstride = 0, p_ssub = 0;
    const int PF_BM_E = chert_env("PF_BME") ? atoi(chert_env("PF_BME")) : 65;  // expert tile config (mmq bm code)
    void alloc_pf(int T) {
        use();
        pc = T;
        p_toks = dalloc<int>(T);
        p_io = dalloc<StepIO>(T);
        CK(cudaHostAlloc(&p_ioh, T * sizeof(StepIO), cudaHostAllocPortable));
        if (ple_map)
            for (int b = 0; b < 2; ++b) {
                CK(cudaHostAlloc(&pf_stage[b], (size_t) T * 16 * 72, cudaHostAllocMapped));
                CK(cudaHostGetDevicePointer((void **) &pf_stage_d[b], pf_stage[b], 0));
                CK(cudaEventCreateWithFlags(&pf_ev[b], cudaEventDisableTiming));
            }
        CK(cudaEventCreateWithFlags(&pf_hop, cudaEventDisableTiming));
        p_res = dalloc<float>((size_t) T * 8192);
        p_rs = dalloc<float>((size_t) T * 4);
        p_raw = dalloc<float>((size_t) T * 260);
        p_x = dalloc<float>((size_t) T * 2048);
        p_y = dalloc<float>((size_t) T * 2048);
        p_logits = dalloc<float>((size_t) T * 257);
        p_mw = dalloc<float>((size_t) T * 9);
        // Buffers whose lifetimes never meet share memory (offsets in floats per token, all multiples of 64).
        // Region 1, three phases of a layer:
        //   expert output p_moe [0, 18432): written by the MoE, read by the next layer's mixer combine
        //   attention scratch, between that combine and the attention output (p_y):
        //     GDN: p_big [0, 12288), p_gdn [12288, 16384), p_gscr [16384, 28800), p_ba [28800, 28864),
        //          q_gdnq [28864, 30016)
        //     QSA: p_big, p_kvi [12288, 13952), p_qr [13952, 18048), p_iqr [18048, 18560), p_att [18560, 22656),
        //          q_attq [22656, 23808), p_cells [23808, 25860)
        //   layer 1's PLE, after the combine and before the mixer: p_emb [0, 2048), p_key [2048, 10240),
        //     p_val [10240, 12288), p_nv [12288, 20484)
        // Region 2: the mixer gate p_g [0, 8192) (inside the mixer only); the MoE's p_gu [0, 8192), q_hq
        //   [8192, 9344), q_shq [9344, 9488) (inside the MoE only).
        float * u1 = dalloc<float>((size_t) T * 30016);
        float * u2 = dalloc<float>((size_t) T * 9488);
        auto at1 = [&](size_t off) { return u1 + (size_t) T * off; };
        auto at2 = [&](size_t off) { return u2 + (size_t) T * off; };
        p_moe = at1(0);
        p_big = at1(0); p_gdn = at1(12288); p_gscr = at1(16384); p_ba = at1(28800);
        p_kvi = at1(12288); p_qr = at1(13952); p_iqr = at1(18048); p_att = at1(18560);
        p_emb = at1(0); p_key = at1(2048); p_val = at1(10240); p_nv = at1(12288);
        p_g = at2(0); p_gu = at2(0);
        p_sstride = max_ctx / 4 + 4;
        // pool scores are made and used per sub-batch of tokens: at most 64 MB whatever the context
        p_ssub = (int) std::max<size_t>(16, std::min<size_t>(T, ((size_t) 64 << 20) / ((size_t) p_sstride * 4)));
        if (chert_env("SSUB")) p_ssub = std::max(1, std::min(T, atoi(chert_env("SSUB"))));   // tests
        p_score = dalloc<float>((size_t) p_ssub * p_sstride);
        p_hist = dalloc<unsigned>((size_t) p_ssub * 4096);
        p_ids = dalloc<int>((size_t) T * 8);
        if (4 * top_pools + 4 > 2052) die("prompt cells: --top-pools above 512");
        p_cells = (int *) at1(23808);
        p_ncells = dalloc<int>(T);
        {
            const int nt = T / PF_FA_BQ + 1;
            p_ulist = dalloc<int>((size_t) nt * PF_FA_BQ * (top_pools + 1));
            p_ucnt = dalloc<int>(nt);
            p_umstride = (max_ctx / 4 + 8) & ~3;
            p_umask = dalloc<uint8_t>((size_t) nt * p_umstride);
            CK(cudaMemset(p_umask, 0, (size_t) nt * p_umstride));
        }
        p_xq = dalloc<uint8_t>((size_t) T * 256 * 36);
        p_loq = dalloc<uint8_t>((size_t) T * 8 * 36);
        p_loq2 = dalloc<uint8_t>((size_t) T * 8 * 36);
        p_xq2 = dalloc<uint8_t>((size_t) T * 64 * 36);
        p_gdnq = at1(28864);
        p_attq = at1(22656);
        p_hq = at2(8192);
        p_shq = at2(9344);
        q_xq = q8s_at(p_xq, T, 8192);
        q_loq = q8s_at(p_loq, T, 256);
        q_loq2 = q8s_at(p_loq2, T, 256);
        q_xq2 = q8s_at(p_xq2, T, 2048);
        q_gdnq = q8s_at(p_gdnq, T, 4096);
        q_attq = q8s_at(p_attq, T, 4096);
        q_hq = q8s_at(p_hq, (size_t) T * 8, 512);
        q_shq = q8s_at(p_shq, T, 512);
        p_ms.x_idx = dalloc<int>((size_t) T * 8);
        p_ms.y_idx = dalloc<int>((size_t) T * 8);
        p_ms.tiles = dalloc<int4>(moe_max_tiles(T, mmq_bm(PF_BM_E)));
        p_ms.ntiles = dalloc<int>(1);
        size_t fr = 0, tt = 0;
        CK(cudaMemGetInfo(&fr, &tt));
        printf("[chert] prompt chunks of %d tokens; %.2f GiB free\n", T, fr / 1073741824.0);
    }
    // a quantised weight as a GEMM operand
    MmqArgs mq(const DT & W, int T, const Q8S & x, float * Y, int ys) {
        MmqArgs a;
        a.W = W.d; a.row_bytes = W.row_bytes; a.nrows = (int) W.ne1; a.K = (int) W.ne0;
        a.X = x.q; a.x_stride = x.K; a.Xd = x.d; a.xd_stride = x.K / 32;
        a.Y = Y; a.y_stride = ys; a.nrow_x = T;
        return a;
    }
    void gemm(const DT & W, int T, const Q8S & x, float * Y, int ys, bool split = false) {
        const int t = mmq_type((int) W.type, split);
        if (t < 0 || !mmq(t, mq(W, T, x, Y, ys), st, PF_BM_D)) die("no GEMM for weight type " + std::to_string(W.type));
    }
    const int PF_BM_D = chert_env("PF_BMD") ? atoi(chert_env("PF_BMD")) : 129;   // dense GEMM tile config (mmq bm code)
    // HC mixer for the chunk: combine (mode as the step), then x = mix(res) and its q8_1 (p_x, p_xq2)
    const bool pf_fine = chert_env("PF_FINE") != nullptr;   // --prof: one section per prompt kernel group
    void fm(const char * l) { if (pf_fine) mark(l); }
    const bool hc_g32 = chert_env("HC_G16") == nullptr;   // f32 mixer gate input (half costs accuracy: test only)
    void hc_pf(int mode, const DT & norm, const DT & di, const DT & up, const float * yy, int ys, int T) {
        fm("hc_combine");
        pf_hc_cq(p_res, yy, ys, p_mw, p_raw, mode, (const float *) norm.d, p_rs, q_xq, T, st);
        fm("hc_di");
        MmqArgs a = mq(di, T, q_xq, p_raw, 260);
        a.row_bytes = a.K;   // repacked: int8 rows of K bytes, the scales after all rows
        if (!mmq(T_Q8R, a, st, PF_BM_D)) die("HC down GEMM");
        fm("hc_lo");
        pf_hc_lo(p_raw, q_loq, q_loq2, T, st);
        fm("hc_up");
        MmqArgs b = mq(up, T, q_loq, nullptr, 8192);
        b.row_bytes = b.K;
        b.X2 = q_loq2.q;        // both q8 passes into one accumulator
        b.Xd2 = q_loq2.d;
        if (hc_g32) b.Y = p_g;
        else b.Yh = (__half *) p_g;  // σ input, half
        if (!mmq(T_Q8R, b, st, PF_BM_D)) die("HC up GEMM");
        fm("hc_mix");
        pf_hc_mix(p_res, p_rs, (const float *) norm.d, hc_g32 ? nullptr : (const __half *) p_g, hc_g32 ? p_g : nullptr,
                  p_x, q_xq2, T, st);
    }
    // routed experts grouped by expert, shared expert dense; out p_moe [T][9][2048]
    void moe_pf(const Layer & l, int T) {
        fm("moe_sort");
        moe_sort(p_ids, T, mmq_bm(PF_BM_E), p_ms, st);
        fm("moe_gu");
        const int tg = mmq_type((int) l.gate_e.type, moe_split_type(l.gate_e.type));
        const int td = mmq_type((int) l.down_e.type, moe_split_type(l.down_e.type));
        if (tg < 0 || td < 0) die("no GEMM for the expert types");
        MmqArgs a;
        a.W = l.gate_e.d; a.W2 = l.up_e.d; a.split = (int) l.gate_e.ne1; a.row_bytes = l.gate_e.row_bytes;
        a.e_stride = l.gate_e.row_bytes * l.gate_e.ne1; a.nrows = 2 * (int) l.gate_e.ne1; a.K = (int) l.gate_e.ne0;
        a.X = q_xq2.q; a.x_stride = 2048; a.Xd = q_xq2.d; a.xd_stride = 64; a.Y = p_gu; a.y_stride = 1024;
        a.tiles = p_ms.tiles; a.ntiles = p_ms.ntiles; a.max_tiles = moe_max_tiles(T, mmq_bm(PF_BM_E)); a.x_idx = p_ms.x_idx;
        if (!mmq(tg, a, st, PF_BM_E)) die("expert gate/up GEMM");
        fm("moe_swiglu");
        pf_swiglu_q(p_gu, T * 8, q_hq, st);
        fm("moe_down");
        MmqArgs d;
        d.W = l.down_e.d; d.row_bytes = l.down_e.row_bytes; d.e_stride = l.down_e.row_bytes * l.down_e.ne1;
        d.nrows = (int) l.down_e.ne1; d.K = (int) l.down_e.ne0;
        d.X = q_hq.q; d.x_stride = 512; d.Xd = q_hq.d; d.xd_stride = 16; d.Y = p_moe; d.y_stride = 2048;
        d.tiles = p_ms.tiles; d.ntiles = p_ms.ntiles; d.max_tiles = a.max_tiles; d.y_idx = p_ms.y_idx;
        if (!mmq(td, d, st, PF_BM_E)) die("expert down GEMM");
        fm("moe_shared");
        const int ts = mmq_type((int) l.sh_gate.type, moe_split_type(l.sh_gate.type));
        MmqArgs s1 = mq(l.sh_gate, T, q_xq2, p_gu, 1024);
        s1.W2 = l.sh_up.d; s1.split = (int) l.sh_gate.ne1; s1.nrows = 2 * (int) l.sh_gate.ne1;
        if (!mmq(ts, s1, st, PF_BM_D)) die("shared expert gate/up GEMM");
        pf_swiglu_q(p_gu, T, q_shq, st);
        MmqArgs s2 = mq(l.sh_down, T, q_shq, p_moe + 8 * 2048, 9 * 2048);
        if (!mmq(mmq_type((int) l.sh_down.type, moe_split_type(l.sh_down.type)), s2, st, PF_BM_D)) die("shared expert down GEMM");
    }
    // T prompt tokens at the next positions in one pass per layer; returns the greedy token after the last.
    // Leaves p_res = the final residual of every position (the MTP's h).
    const char * pf_probe = chert_env("PF_PROBE");   // write layer 0 of token 0 in the --dump probe layout
    const char * pf_dump = chert_env("PF_DUMP");     // write every position as --dump does (one chunk)
    const int * nll_ids = nullptr;                       // --nll: score every prompt position against the next id
    size_t nll_n = 0;
    float * nll_dev = nullptr;                           // [position][3]
    float * p_dbg = nullptr;
    void pp(int il, size_t off, const float * src, size_t n) {
        if (pf_probe && il == 0) CK(cudaMemcpyAsync(probe + off, src, n * 4, cudaMemcpyDeviceToDevice, st));
    }
    int pf_chunk(const int * toks, int T) {
        use();
        if (!first()) die("pf_chunk: call it on the first part");
        if (nx && (pf_dump || nll_ids || pf_probe)) die("prompt dumps and scores need the whole model on one GPU");
        if (T < 1 || T > pc) die("pf_chunk: bad chunk size");
        if (!ple_devp && !ple_map) die("prompt chunks need the pinned PLE table (or --ple-map)");
        const int p0 = (int) history.size();
        if (p0 + T > max_ctx) die("context full");
        ensure_pages(cur_req, p0 + T - 1);
        const int r = cur_req;
        for (int j = 0; j < T; ++j) history.push_back(toks[j]);
        for (int j = 0; j < T; ++j) {
            StepIO & io = p_ioh[j];
            io = StepIO{};
            io.req = r;
            const int q = p0 + j;
            io.pos = q;
            io.token = toks[j];
            io.prev1 = q >= 1 ? history[q - 1] : -1;
            io.prev2 = q >= 2 ? history[q - 2] : -1;
        }
        const int sb = pf_sb;
        if (ple_map) {
            pf_sb ^= 1;
            CK(cudaEventSynchronize(pf_ev[sb]));   // the chunk two back has read this buffer
            ple_fill(pf_stage[sb], p_ioh, T);
        }
        CK(cudaMemcpyAsync(p_io, p_ioh, T * sizeof(StepIO), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(p_toks, toks, T * 4, cudaMemcpyHostToDevice, st));
        pf_embed(tok_embd.d, p_toks, p_res, T, st);
        pf_layers(r, s_cur, p0, T, sb);
        Engine * prev = this;
        for (Engine * q = nx; q; prev = q, q = q->nx) {   // split: the combined residual of every position moves on
            CK(cudaEventRecord(prev->pf_hop, prev->st));
            q->use();
            CK(cudaStreamWaitEvent(q->st, prev->pf_hop, 0));
            CK(cudaMemcpyAsync(q->p_io, p_ioh, T * sizeof(StepIO), cudaMemcpyHostToDevice, q->st));
            CK(cudaMemcpyPeerAsync(q->p_res, q->dev, prev->p_res, prev->dev, (size_t) T * 8192 * 4, q->st));
            q->pf_layers(r, s_cur, p0, T, sb);
        }
        const int tok = tail().pf_out(p0, T);
        use();
        return tok;
    }
    // this part's layers over a prompt chunk of request r (GDN state slot sc); p_io and p_res are in place
    void pf_layers(int r, int sc, int p0, int T, int sb) {
        const int * ptr = d_pt + (size_t) r * pt_stride;
        int qi = l0 / 4, gi = l0 - l0 / 4;
        for (int il = l0; il < l1; ++il) {
            const Layer & l = L[il];
            mark("pf_hc");
            if (il == 1) {
                pf_combine_moe(p_res, p_moe, p_mw, p_raw, T, st);
                ple_gather_n(ple_map ? (void *) pf_stage_d[sb] : ple_devp, pmeta, p_io, p_emb, T, st);
                if (ple_map) CK(cudaEventRecord(pf_ev[sb], st));
                sgemm(l.ple_key.d, true, 8192, 2048, p_emb, 2048, p_key, 8192, T, st);
                sgemm(l.ple_value.d, true, 2048, 2048, p_emb, 2048, p_val, 2048, T, st);
                pf_ple(p_res, p_key, p_val, (const float *) l.ple_nk.d, (const float *) l.ple_nq.d,
                       (const float *) l.ple_nc.d, l.ple_conv.d, ple_ring + (size_t) r * 16 * 8192, p_nv, p0, T, st);
                hc_pf(0, l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, nullptr, 0, T);
            } else {
                hc_pf(il == l0 ? 0 : 2, l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, p_moe, 9 * 2048, T);
            }
            pp(il, 0, p_x, 2048);
            pp(il, 2048, p_raw, 260);
            if (!l.qsa) {
                mark("pf_qkvz");
                gemm(l.qkvz, T, q_xq2, p_big, 12288);
                fm("ba_sgemm");
                sgemm(l.ba.d, true, 64, 2048, p_x, 2048, p_ba, 64, T, st);
                mark("pf_gdn");
                pf_gdn(p_big, (const float *) l.conv.d, conv_ring + ((size_t) r * 30 + gi) * 8 * 8192, p_ba,
                       (const float *) l.dt.d, (const float *) l.ssm_a.d,
                       S + (size_t) r * s_req + ((size_t) (gi - g_lo()) * s_slots + sc) * 32 * 128 * 128,
                       (const float *) l.ssm_norm.d, p_gdn, q_gdnq, p_gscr, p0, T, st);
                mark("pf_ssm_out");
                gemm(l.ssm_out, T, q_gdnq, p_y, 2048);
                pp(il, 34336, p_big, 12288);
                pp(il, 46624, p_ba, 64);
                pp(il, 46688, p_gdn, 4096);
                ++gi;
            } else {
                mark("pf_qproj");
                gemm(l.wq, T, q_xq2, p_big, 8192);
                fm("kvi_sgemm");
                sgemm(l.kvi, true, 1664, 2048, p_x, 2048, p_kvi, 1664, T, st);
                mark("pf_attn");
                pf_qsa_prep(p_big, p_kvi, (const float *) l.qn.d, (const float *) l.kn.d, (const float *) l.iqn.d,
                            (const float *) l.ikn.d, p_qr, Kc[qi], Vc[qi], p_iqr, kraw[qi] + (size_t) r * 8 * 128,
                            pooled[qi], p0, T, st, ptr);
                PfAttn pa{p_iqr, pooled[qi], p_qr, p_big, Kc[qi], Vc[qi], p_score, p_sstride, p_ssub, ptr, p_hist, p_cells, p_ncells,
                          p_att, q_attq, top_pools, p_ulist, p_ucnt, p_umask, p_umstride};
                fm("attn_core");
                pf_attn(pa, p0, T, st);
                mark("pf_wo");
                gemm(l.wo, T, q_attq, p_y, 2048);
                ++qi;
            }
            mark("pf_hc");
            hc_pf(1, l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, p_y, 2048, T);
            pp(il, 2560, p_y, 2048);
            pp(il, 4608, p_res, 8192);
            pp(il, 12800, p_x, 2048);
            pp(il, 14848, p_raw, 260);
            mark("pf_router");
            sgemm(l.router257, false, 257, 2048, p_x, 2048, p_logits, 257, T, st);
            pf_router_topk(p_logits, p_ids, p_mw, T, st);
            mark("pf_moe");
            moe_pf(l, T);
            if (pf_dump) {
                if (!p_dbg) p_dbg = dalloc<float>((size_t) N_LAYER * pc * 8192);
                float * dd = p_dbg + (size_t) il * pc * 8192;
                CK(cudaMemcpyAsync(dd, p_res, (size_t) T * 8192 * 4, cudaMemcpyDeviceToDevice, st));
                pf_combine_moe(dd, p_moe, p_mw, p_raw, T, st);
            }
            pp(il, 15360, p_logits, 257);
            pp(il, 15872, p_mw, 9);
            pp(il, 15888, (const float *) p_ids, 8);
            pp(il, 15904, p_moe, 9 * 2048);
        }
        if (!last()) pf_combine_moe(p_res, p_moe, p_mw, p_raw, T, st);   // the next part starts from it
    }
    // last part: the token after the chunk (and the debugging outputs)
    int pf_out(int p0, int T) {
        use();
        mark("pf_head");
        pf_combine_moe(p_res, p_moe, p_mw, p_raw, T, st);   // final residual of every position
        float * rl = p_res + (size_t) (T - 1) * 8192;
        hc_pre(rl, nullptr, nullptr, nullptr, 0, (const float *) out_hc_norm.d, xn, nullptr, st);
        gemv_bf16(out_hc_down.d, 8192, 256, xn, raw260, st);
        up_mix(out_hc_up.d, true, raw260, xn, x, xq, st);
        mv(output, xq, x, logits);
        h_io[0] = StepIO{};
        h_io[0].pos = p0 + T - 1;
        CK(cudaMemcpyAsync(d_io, h_io, sizeof(StepIO), cudaMemcpyHostToDevice, st));
        argmax(logits, N_VOCAB, d_io, st);
        CK(cudaMemcpyAsync(h_io, d_io, sizeof(StepIO), cudaMemcpyDeviceToHost, st));
        mark("pf_end");
        CK(cudaStreamSynchronize(st));
        if (pf_dump) {
            FILE * f = fopen(pf_dump, "wb");
            std::vector<float> row((size_t) N_LAYER * 8192), lg(N_VOCAB);
            for (int t = 0; t < T; ++t) {
                float * rt = p_res + (size_t) t * 8192;
                hc_pre(rt, nullptr, nullptr, nullptr, 0, (const float *) out_hc_norm.d, xn, nullptr, st);
                gemv_bf16(out_hc_down.d, 8192, 256, xn, raw260, st);
                up_mix(out_hc_up.d, true, raw260, xn, x, xq, st);
                mv(output, xq, x, logits);
                CK(cudaStreamSynchronize(st));
                for (int il = 0; il < N_LAYER; ++il)
                    CK(cudaMemcpy(row.data() + (size_t) il * 8192, p_dbg + ((size_t) il * pc + t) * 8192, 8192 * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(lg.data(), logits, N_VOCAB * 4, cudaMemcpyDeviceToHost));
                fwrite(row.data(), 4, row.size(), f);
                fwrite(lg.data(), 4, lg.size(), f);
            }
            fclose(f);
            pf_dump = nullptr;
        }
        if (nll_ids) {
            if (!nll_dev) nll_dev = dalloc<float>((size_t) 3 * nll_n);
            for (int t = 0; t < T && (size_t) (p0 + t + 1) < nll_n; ++t) {
                float * rt = p_res + (size_t) t * 8192;
                hc_pre(rt, nullptr, nullptr, nullptr, 0, (const float *) out_hc_norm.d, xn, nullptr, st);
                gemv_bf16(out_hc_down.d, 8192, 256, xn, raw260, st);
                up_mix(out_hc_up.d, true, raw260, xn, x, xq, st);
                mv(output, xq, x, logits);
                pf_nll(logits, N_VOCAB, nll_ids[p0 + t + 1], nll_dev + (size_t) 3 * (p0 + t), st);
            }
            CK(cudaStreamSynchronize(st));
        }
        if (pf_probe) {
            std::vector<float> pb(51200);
            CK(cudaMemcpy(pb.data(), probe, pb.size() * 4, cudaMemcpyDeviceToHost));
            FILE * f = fopen(pf_probe, "wb");
            fwrite(pb.data(), 4, pb.size(), f);
            fclose(f);
            pf_probe = nullptr;
        }
        return h_io[0].out_token;
    }
    // --pf-test: chunk GEMMs against the step kernels on every layer's real weights (random activations)
    void pf_test() {
        use();
        const int T = 16;
        std::vector<float> hx((size_t) T * 4096);
        uint32_t rng = 12345;
        auto rnd = [&] { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) & 0xFFFF) / 32768.0f - 1.0f; };
        for (auto & v : hx) v = rnd();
        float * dx = dalloc<float>(hx.size());
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        // the decode reference reads q8_1, the chunk GEMMs q8s: the same rows quantised both ways
        void * tq_x = dalloc<uint8_t>((size_t) T * 64 * 36);
        void * tq_g = dalloc<uint8_t>((size_t) T * 128 * 36);
        pf_quant_rows(dx, T, 2048, tq_x, st);
        pf_quant_rows(dx, T, 4096, tq_g, st);
        pf_quant_rows_s(dx, T, 2048, q_xq2, st);
        pf_quant_rows_s(dx, T, 4096, q_gdnq, st);
        float * yref = dalloc<float>((size_t) T * 9 * 2048);
        auto cmp = [&](const char * name, int il, const float * a, const float * b, size_t n) {
            std::vector<float> ha(n), hb(n);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
            double md = 0, mx = 0;
            for (size_t i = 0; i < n; ++i) { md = std::max(md, (double) std::fabs(ha[i] - hb[i])); mx = std::max(mx, (double) std::fabs(hb[i])); }
            CK(cudaGetLastError());
            printf("[pf-test] L%-2d %-16s max|diff| %.3g of max %.3g (rel %.2e)%s\n", il, name, md, mx, md / (mx + 1e-30),
                   md / (mx + 1e-30) > 2e-3 ? "  <-- CHECK" : "");
            if (md / (mx + 1e-30) > 0.1) printf("[pf-test]   got %.4f %.4f %.4f %.4f  want %.4f %.4f %.4f %.4f\n", ha[0], ha[1], ha[2], ha[3], hb[0], hb[1], hb[2], hb[3]);
        };
        auto ref_dense = [&](const DT & W, int K, const void * X, float * Y) {
            for (int j = 0; j < T; ++j) {
                GemvArgs a;
                a.Wa = W.d; a.row_bytes = W.row_bytes; a.ncols = K; a.nrows = (int) W.ne1;
                a.x = (const uint8_t *) X + (size_t) j * (K / 32) * 36; a.y = Y + (size_t) j * W.ne1;
                if (!gemv_q(W.type, a, st)) die("ref gemv type");
            }
        };
        for (int il = 0; il < N_LAYER; ++il) {
            const Layer & l = L[il];
            const char * ty = gtype_info(l.qsa ? l.wq.type : l.qkvz.type).name;
            if (!l.qsa) {
                ref_dense(l.qkvz, 2048, tq_x, yref);
                gemm(l.qkvz, T, q_xq2, p_big, 12288);
                cmp((std::string("qkvz ") + ty).c_str(), il, p_big, yref, (size_t) T * 12288);
                ref_dense(l.ssm_out, 4096, tq_g, yref);
                gemm(l.ssm_out, T, q_gdnq, p_y, 2048);
                cmp((std::string("ssm_out ") + gtype_info(l.ssm_out.type).name).c_str(), il, p_y, yref, (size_t) T * 2048);
            } else {
                ref_dense(l.wq, 2048, tq_x, yref);
                gemm(l.wq, T, q_xq2, p_big, 8192);
                cmp((std::string("q ") + ty).c_str(), il, p_big, yref, (size_t) T * 8192);
                ref_dense(l.wo, 4096, tq_g, yref);
                gemm(l.wo, T, q_gdnq, p_y, 2048);
                cmp((std::string("wo ") + gtype_info(l.wo.type).name).c_str(), il, p_y, yref, (size_t) T * 2048);
            }
            // MoE: the step kernel token by token (ids from the real router on these x) vs the grouped GEMMs
            {   // the tensor-core small GEMMs against the f32 kernel
                struct { const char * nm; const void * w; bool bf; int n; } sg[] = {
                    {"router f32", l.router257, false, 257}, {"kvi bf16", l.kvi, true, 1664}, {"ba bf16", l.ba.d, true, 64}};
                for (auto & g : sg) {
                    if (!g.w || (!l.qsa && g.n == 1664) || (l.qsa && g.n == 64)) continue;
                    g_sgemm_mode = "f32";
                    sgemm(g.w, g.bf, g.n, 2048, dx, 2048, yref, g.n, T, st);
                    for (const char * m : {"h2", "h1"}) {
                        g_sgemm_mode = m;
                        sgemm(g.w, g.bf, g.n, 2048, dx, 2048, p_big, g.n, T, st);
                        cmp((std::string(g.nm) + " " + m).c_str(), il, p_big, yref, (size_t) T * g.n);
                    }
                }
                g_sgemm_mode = "f32";
            }
            sgemm(l.router257, false, 257, 2048, dx, 2048, p_logits, 257, T, st);
            g_sgemm_mode = nullptr;
            pf_router_topk(p_logits, p_ids, p_mw, T, st);
            moe_pf(l, T);
            for (int j = 0; j < T; ++j) {
                CK(cudaMemcpyAsync(ids, p_ids + j * 8, 32, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(xq, (uint8_t *) tq_x + (size_t) j * 64 * 36, 64 * 36, cudaMemcpyDeviceToDevice, st));
                moe(l, 0, 1);
                CK(cudaMemcpyAsync(yref + (size_t) j * 9 * 2048, moe_out, 9 * 2048 * 4, cudaMemcpyDeviceToDevice, st));
            }
            char nm[64];
            snprintf(nm, sizeof nm, "moe %s/%s", gtype_info(l.gate_e.type).name, gtype_info(l.down_e.type).name);
            cmp(nm, il, p_moe, yref, (size_t) T * 9 * 2048);
        }
        {   // lm_head (Q6_K) on the first 16 tokens' x
            const DT & W = output;
            std::vector<float> dummy;
            for (int j = 0; j < 2; ++j) {
                GemvArgs a;
                a.Wa = W.d; a.row_bytes = W.row_bytes; a.ncols = 2048; a.nrows = (int) W.ne1;
                a.x = (const uint8_t *) tq_x + (size_t) j * 64 * 36; a.y = logits;
                gemv_q(W.type, a, st);
                float * yb = dalloc<float>(W.ne1);
                MmqArgs m = mq(W, 1, q_xq2.row(j), yb, (int) W.ne1);
                mmq(mmq_type((int) W.type, false), m, st);
                cmp("lm_head Q6_K", -1, yb, logits, W.ne1);
                CK(cudaFree(yb));
            }
        }
        CK(cudaStreamSynchronize(st));
    }

    // bench only: random index keys for the visible pools, so the top-k select sees realistic score spreads
    void random_pooled(int upto) {
        const size_t n = (size_t) (upto / 4 + 1) * 128;
        std::vector<uint16_t> hbuf(n);
        uint64_t x = 0x9E3779B97F4A7C15ull;
        for (auto & h : hbuf) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            const float u = ((x >> 40) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
            // f32 -> f16 for |u| < 1 (normal range; tiny values flush to 0)
            uint32_t b; memcpy(&b, &u, 4);
            const uint32_t sg = (b >> 16) & 0x8000;
            const int e = (int) ((b >> 23) & 255) - 127 + 15;
            h = e <= 0 ? (uint16_t) sg : (uint16_t) (sg | (e << 10) | ((b >> 13) & 0x3FF));
        }
        use();
        for (auto * pp : pooled) if (pp) CK(cudaMemcpy(pp, hbuf.data(), n * 2, cudaMemcpyHostToDevice));
        if (nx) nx->random_pooled(upto);
    }

    // time each operation of one GDN layer and one QSA layer in isolation: a graph of `reps` launches
    void kbench(int reps) {
        struct Op { std::string name; double bytes; std::function<void()> f; };
        std::vector<Op> ops;
        const int gl = 4, ql = 7;  // a GDN layer and a QSA layer
        const Layer & g = L[gl];
        const Layer & q = L[ql];
        const int gi = 3, qi = 1;
        auto B = [](const DT & d) { return (double) d.nbytes; };
        int mx = 0;
        ops.push_back({"hc mixer (3 k)", B(g.hc_attn_di) + B(g.hc_attn_up), [&] { mx = 0; cur_nt = 1; hc(2, g.hc_attn_norm, g.hc_attn_di, g.hc_attn_up, moe_out, mx); }});
        ops.push_back({"gdn qkvz+ba", B(g.qkvz) + B(g.ba), [&] {
            GemvArgs a; a.Wa = g.qkvz.d; a.row_bytes = g.qkvz.row_bytes; a.ncols = 2048; a.nrows = (int) g.qkvz.ne1;
            a.x = xq; a.y = big; a.tail = g.ba.d; a.tail_rows = 64; a.tail_x = x; a.tail_y = ba; gemv_q(g.qkvz.type, a, st); }});
        ops.push_back({"gdn core+conv", 2.0 * 32 * 128 * 128 * 4, [&] { gdn_core(big, (const float *) g.conv.d, conv_ring + (size_t) gi * 8 * 8192, d_io, ba, (const float *) g.dt.d, (const float *) g.ssm_a.d, S + (size_t) gi * s_slots * 32 * 128 * 128, (const float *) g.ssm_norm.d, gdn_out, gdn_q, st); }});
        ops.push_back({"ssm_out", B(g.ssm_out), [&] { mv(g.ssm_out, gdn_q, gdn_out, y); }});
        ops.push_back({"qsa q+kvi", B(q.wq) + 1664.0 * 4096, [&] {
            GemvArgs a; a.Wa = q.wq.d; a.row_bytes = q.wq.row_bytes; a.ncols = 2048; a.nrows = (int) q.wq.ne1;
            a.x = xq; a.y = Qf; a.tail = q.kvi; a.tail_rows = 1664; a.tail_x = x; a.tail_y = KVI; gemv_q(q.wq.type, a, st); }});
        QsaPrepArgs pa{Qf, KVI, KVI + 512, KVI + 1024, KVI + 1536, (const float *) q.qn.d, (const float *) q.kn.d, (const float *) q.iqn.d, (const float *) q.ikn.d, qr, Kc[qi], Vc[qi], iqr, kraw[qi], pooled[qi], d_io};
        QsaAttnArgs aa{iqr, pooled[qi], qr, Qf, Kc[qi], Vc[qi], score, cells, ncells, po, pm, pl, attn_out, attn_q, d_io, top_pools, MAX_CHUNKS, ghist};
        ops.push_back({"qsa prep", 0, [&] { qsa_prep(pa, st); }});
        ops.push_back({"qsa attend", 2051.0 * 2 * 2 * 512, [&] { qsa_attend(aa, st); }});
        ops.push_back({"  attn score", 0, [&] { qsa_attend_piece(aa, 0, st); }});
        ops.push_back({"  attn score+sel", 0, [&] { qsa_attend_piece(aa, 1, st); }});
        ops.push_back({"  attn part", 0, [&] { qsa_attend_piece(aa, 2, st); }});
        ops.push_back({"  attn merge", 0, [&] { qsa_attend_piece(aa, 3, st); }});
        ops.push_back({"qsa wo", B(q.wo), [&] { mv(q.wo, attn_q, attn_out, y); }});
        ops.push_back({"router+topk", 257.0 * 8192, [&] { router_topk(g.router257, x, logits_r, counter, ids, moe_w, st); }});
        const double eb = (double) g.gate_e.nbytes / 256;
        ops.push_back({"  moe gate/up", 8 * 2 * eb + B(g.sh_gate) * 2, [&] { moe(g, 1); }});
        ops.push_back({"  moe down", 8.0 * g.down_e.nbytes / 256 + B(g.sh_gate), [&] { moe(g, 2); }});
        for (int il : {0, 4, 20, 39}) {
            const Layer & lx = L[il];
            char nm[64];
            snprintf(nm, sizeof nm, "  moe L%d %s/%s", il, gtype_info(lx.gate_e.type).name, gtype_info(lx.down_e.type).name);
            ops.push_back({nm, 8.0 * 2 * lx.gate_e.nbytes / 256 + 8.0 * lx.down_e.nbytes / 256 + 3.0 * lx.sh_gate.nbytes, [&, il] { moe(L[il]); }});
        }
        {   // all 40 layers in turn (cold L2, as in a real step): the honest per-layer MoE time
            double eb_all = 0;
            for (int il = 0; il < 40; ++il)
                eb_all += 8.0 * 2 * L[il].gate_e.nbytes / 256 + 8.0 * L[il].down_e.nbytes / 256 + 3.0 * L[il].sh_gate.nbytes;
            ops.push_back({"moe 40-layer avg", eb_all / 40, [&] { static int rot = 0; moe(L[rot++ % 40]); }});
            {   // the floor: plain reads of the same bytes, cold (rotating through the expert weights of 40 layers)
                static uint8_t * big_src = nullptr;
                static unsigned * sink = nullptr;
                const size_t span = 40ull << 20;
                if (!big_src) { CK(cudaMalloc(&big_src, span * 12)); CK(cudaMalloc(&sink, 4)); }
                for (double mb : {14.0, 9.4, 4.7})
                    for (int nb : {272, 544, 1088}) {
                        const size_t bytes = (size_t) (mb * 1048576.0) & ~(size_t) 15;
                        char nm[64];
                        snprintf(nm, sizeof nm, "stream %.1f MB, %d blocks", mb, nb);
                        ops.push_back({nm, (double) bytes, [&, bytes, nb, span] { static int r = 0; stream_read(big_src + (size_t) (r++ % 12) * span, bytes, nb, sink, st); }});
                    }
            }
        }
        ops.push_back({"moe (2 k)", 8 * 2 * eb + 8.0 * g.down_e.nbytes / 256 + B(g.sh_gate) * 3, [&] { moe(g); }});
        ops.push_back({"lm_head", B(output), [&] { mv(output, xq, x, logits); }});
        ops.push_back({"argmax", N_VOCAB * 4.0, [&] { argmax(logits, N_VOCAB, d_io, st); }});
        {   // dense matrices cold, as in a real step: each launch takes the next layer of that kind
            static std::vector<int> gls, qls;
            if (gls.empty()) for (int il = 0; il < N_LAYER; ++il) if (owns(il)) (L[il].qsa ? qls : gls).push_back(il);
            for (int n : {1, graphs_nt}) {
                const std::string xs = " cold x" + std::to_string(n);
                ops.push_back({"qkvz+ba" + xs, B(g.qkvz) + B(g.ba), [&, n] { static int r = 0; const Layer & l = L[gls[r++ % gls.size()]];
                    GemvArgs a; a.Wa = l.qkvz.d; a.row_bytes = l.qkvz.row_bytes; a.ncols = 2048; a.nrows = (int) l.qkvz.ne1;
                    a.x = xq; a.y = big; a.tail = l.ba.d; a.tail_rows = 64; a.tail_x = x; a.tail_y = ba;
                    a.nc = n; a.x_col = 64; a.y_col = 12288; a.tx_col = 2048; a.ty_col = 64; gemv_q(l.qkvz.type, a, st); }});
                ops.push_back({"ssm_out" + xs, B(g.ssm_out), [&, n] { static int r = 0; const Layer & l = L[gls[r++ % gls.size()]];
                    mvb(l.ssm_out, gdn_q, 128, gdn_out, 4096, y, 2048, n); }});
                ops.push_back({"q+kvi" + xs, B(q.wq) + 1664.0 * 4096, [&, n] { static int r = 0; const Layer & l = L[qls[r++ % qls.size()]];
                    GemvArgs a; a.Wa = l.wq.d; a.row_bytes = l.wq.row_bytes; a.ncols = 2048; a.nrows = (int) l.wq.ne1;
                    a.x = xq; a.y = Qf; a.tail = l.kvi; a.tail_rows = 1664; a.tail_x = x; a.tail_y = KVI;
                    a.nc = n; a.x_col = 64; a.y_col = 8192; a.tx_col = 2048; a.ty_col = 1664; gemv_q(l.wq.type, a, st); }});
                ops.push_back({"wo" + xs, B(q.wo), [&, n] { static int r = 0; const Layer & l = L[qls[r++ % qls.size()]];
                    mvb(l.wo, attn_q, 128, attn_out, 4096, y, 2048, n); }});
                if (graphs_nt == 1) break;
            }
        }
        const int N = graphs_nt;  // --nt N: the batched kernels for N tokens (the step's own calls)
        if (N > 1) {
            // experts of tokens 1..N-1: token 0's set shifted, so every (token, expert) pair is distinct (worst case)
            router_topk(g.router257, x, logits_r, counter, ids, moe_w, st);
            CK(cudaStreamSynchronize(st));
            std::vector<int> hid(NT_MAX * 8);
            std::vector<float> hw(NT_MAX * 9);
            const int kb_share = chert_env("KB_SHARE") ? atoi(chert_env("KB_SHARE")) : 4;
            CK(cudaMemcpy(hid.data(), ids, 8 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hw.data(), moe_w, 9 * 4, cudaMemcpyDeviceToHost));
            for (int j = 1; j < N; ++j)
                for (int k = 0; k < 9; ++k) {
                    // the first kb_share slots repeat token 0's experts (real 4-token steps: ~20 distinct of 32)
                    if (k < 8) hid[j * 8 + k] = k < kb_share ? hid[k] : (hid[k] + 37 * j) % 256;
                    hw[j * 9 + k] = hw[k];
                }
            CK(cudaMemcpy(ids, hid.data(), N * 8 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(moe_w, hw.data(), N * 9 * 4, cudaMemcpyHostToDevice));
            const std::string xs = " x" + std::to_string(N);
            ops.push_back({"hc mixer" + xs, B(g.hc_attn_di) + B(g.hc_attn_up), [&, N] { mx = 0; cur_nt = N; hc(2, g.hc_attn_norm, g.hc_attn_di, g.hc_attn_up, moe_out, mx); cur_nt = 1; }});
            ops.push_back({"gdn qkvz+ba" + xs, B(g.qkvz) + B(g.ba), [&, N] {
                GemvArgs a; a.Wa = g.qkvz.d; a.row_bytes = g.qkvz.row_bytes; a.ncols = 2048; a.nrows = (int) g.qkvz.ne1;
                a.x = xq; a.y = big; a.tail = g.ba.d; a.tail_rows = 64; a.tail_x = x; a.tail_y = ba;
                a.nc = N; a.x_col = 64; a.y_col = 12288; a.tx_col = 2048; a.ty_col = 64; gemv_q(g.qkvz.type, a, st); }});
            ops.push_back({"gdn core" + xs, 2.0 * 32 * 128 * 128 * 4, [&, N] { gdn_core(big, (const float *) g.conv.d, conv_ring + (size_t) gi * 8 * 8192, d_io, ba, (const float *) g.dt.d, (const float *) g.ssm_a.d, S + (size_t) gi * s_slots * 32 * 128 * 128, (const float *) g.ssm_norm.d, gdn_out, gdn_q, st, N); }});
            ops.push_back({"ssm_out" + xs, B(g.ssm_out), [&, N] { mvb(g.ssm_out, gdn_q, 128, gdn_out, 4096, y, 2048, N); }});
            ops.push_back({"qsa q+kvi" + xs, B(q.wq) + 1664.0 * 4096, [&, N] {
                GemvArgs a; a.Wa = q.wq.d; a.row_bytes = q.wq.row_bytes; a.ncols = 2048; a.nrows = (int) q.wq.ne1;
                a.x = xq; a.y = Qf; a.tail = q.kvi; a.tail_rows = 1664; a.tail_x = x; a.tail_y = KVI;
                a.nc = N; a.x_col = 64; a.y_col = 8192; a.tx_col = 2048; a.ty_col = 1664; gemv_q(q.wq.type, a, st); }});
            ops.push_back({"qsa wo" + xs, B(q.wo), [&, N] { mvb(q.wo, attn_q, 128, attn_out, 4096, y, 2048, N); }});
            ops.push_back({"moe" + xs, N * (8 * 2 * eb + 8.0 * g.down_e.nbytes / 256) + B(g.sh_gate) * 3, [&, N] { moe(g, 0, N); }});
            ops.push_back({"moe 40-layer" + xs, 0, [&, N] { static int rot = 0; moe(L[rot++ % 40], 0, N); }});
            ops.push_back({"lm_head" + xs, B(output), [&, N] { mvb(output, xq, 64, x, 2048, logits, N_VOCAB, N); }});
            ops.push_back({"router" + xs, 257.0 * 8192, [&, N] { router_topk(g.router257, x, logits_r, counter, ids, moe_w, st, N); }});  // last: it overwrites the ids
        }
        {   // check the selected pool set against an exact CPU top-k
            qsa_prep(pa, st);
            qsa_attend_piece(aa, 1, st);
            CK(cudaStreamSynchronize(st));
            const int p = h_io->pos, nv = (p + 1) / 4;
            std::vector<float> sc(nv);
            std::vector<int> cl(top_pools * 4 + 4);
            int nc = 0;
            CK(cudaMemcpy(sc.data(), score, nv * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cl.data(), cells, cl.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&nc, ncells, 4, cudaMemcpyDeviceToHost));
            std::vector<float> srt(sc);
            std::nth_element(srt.begin(), srt.begin() + (top_pools - 1), srt.end(), std::greater<float>());
            const float thr = srt[top_pools - 1];
            int above = 0, bad = 0, dup = 0;
            for (float v : sc) above += v > thr;
            std::vector<char> seen(nv, 0);
            for (int i = 0; i < top_pools; ++i) {
                const int j = cl[i * 4] / 4;
                if (j < 0 || j >= nv || cl[i * 4] % 4) { ++bad; continue; }
                if (seen[j]++) ++dup;
                if (sc[j] < thr) ++bad;
            }
            int miss = 0;
            for (int j = 0; j < nv; ++j) miss += sc[j] > thr && !seen[j];
            printf("[kbench] select check at pos %d: ncells %d (want %d), threshold %.4f, above %d, bad %d, dup %d, missing %d -> %s\n",
                   p, nc, top_pools * 4 + (p + 1) % 4, thr, above, bad, dup, miss, (bad || dup || miss || nc != top_pools * 4 + (p + 1) % 4) ? "FAIL" : "ok");
        }
        printf("[kbench] layer %d (GDN, qkvz %s, experts %s/%s) and %d (QSA), pos %d\n", gl, gtype_info(g.qkvz.type).name,
               gtype_info(g.gate_e.type).name, gtype_info(g.down_e.type).name, ql, h_io->pos);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (auto & op : ops) {
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < reps; ++r) op.f();
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphLaunch(ge, st));
            float ms = 1e30f;
            for (int trial = 0; trial < 5; ++trial) {  // the fastest of 5: other load on the machine only adds time
                CK(cudaEventRecord(e0, st));
                CK(cudaGraphLaunch(ge, st));
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float m1 = 0;
                CK(cudaEventElapsedTime(&m1, e0, e1));
                ms = std::min(ms, m1);
            }
            const double us = 1000.0 * ms / reps;
            printf("[kbench] %-18s %8.2f us  %7.1f GB/s\n", op.name.c_str(), us, op.bytes > 0 ? op.bytes / (us * 1e3) : 0.0);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
        }
    }

    int graphs_nt = 1;  // build graphs for 1..graphs_nt tokens
    // blk.40 from the first GGUF: kept types where a kernel takes them, converted on the host where not
    void load_mtp() {
        use();
        auto t0 = std::chrono::steady_clock::now();
        size_t bytes = 0;
        auto raw = [&](const std::string & name) {
            const GTensor * t = g1->find(name);
            if (!t) die("MTP tensor missing: " + name);
            std::vector<uint8_t> h(t->nbytes);
            if (!g1->read_range(g1->file_offset(t->data), h.data(), t->nbytes)) die("read failed: " + name);
            return std::make_pair(t, std::move(h));
        };
        auto upload = [&](const GTensor * t, const void * src, uint32_t type, size_t row_bytes, size_t nbytes) {
            uint8_t * d = nullptr;
            CK(cudaMalloc(&d, nbytes));
            CK(cudaMemcpy(d, src, nbytes, cudaMemcpyHostToDevice));
            bytes += nbytes;
            DT o;
            o.d = d; o.type = type; o.ne0 = t->ne[0]; o.ne1 = t->ne[1]; o.ne2 = t->ne[2];
            o.row_bytes = row_bytes; o.nbytes = nbytes;
            return o;
        };
        auto as_is = [&](const std::string & name) {
            auto r = raw(name);
            return upload(r.first, r.second.data(), r.first->type, r.first->row_bytes, r.first->nbytes);
        };
        auto to_f32 = [&](const std::pair<const GTensor *, std::vector<uint8_t>> & r) {
            const int64_t n = r.first->ne[0] * r.first->ne[1] * r.first->ne[2];
            std::vector<float> f(n);
            if (r.first->type == T_Q4_K) dequant_q4_K(r.second.data(), f.data(), n);
            else die("MTP: no host dequantiser for type " + std::to_string(r.first->type) + " (" + r.first->name + ")");
            return f;
        };
        auto as_q8_0 = [&](const std::string & name) {
            auto r = raw(name);
            if (r.first->type == T_Q8_0) return upload(r.first, r.second.data(), T_Q8_0, r.first->row_bytes, r.first->nbytes);
            auto f = to_f32(r);
            std::vector<uint8_t> q(f.size() / 32 * 34);
            quant_q8_0_host(f.data(), q.data(), (int64_t) f.size());
            return upload(r.first, q.data(), T_Q8_0, r.first->ne[0] / 32 * 34, q.size());
        };
        auto as_bf16 = [&](const std::string & name) {
            auto r = raw(name);
            if (r.first->type == T_BF16) return upload(r.first, r.second.data(), T_BF16, r.first->row_bytes, r.first->nbytes);
            auto f = to_f32(r);
            std::vector<uint16_t> b(f.size());
            for (size_t i = 0; i < f.size(); ++i) b[i] = f2bf(f[i]);
            return upload(r.first, b.data(), T_BF16, r.first->ne[0] * 2, b.size() * 2);
        };
        auto n = [&](const char * s) { return std::string("blk.40.") + s; };
        Layer & l = M;
        l.qsa = true;
        l.hc_attn_norm = as_is(n("hc_attn_norm.weight"));
        l.hc_attn_di = as_q8_0(n("hc_attn_down_inject.weight"));
        l.hc_attn_up = as_q8_0(n("hc_attn_up.weight"));
        l.hc_ffn_norm = as_is(n("hc_ffn_norm.weight"));
        l.hc_ffn_di = as_q8_0(n("hc_ffn_down_inject.weight"));
        l.hc_ffn_up = as_q8_0(n("hc_ffn_up.weight"));
        for (DT * d : {&l.hc_attn_di, &l.hc_attn_up, &l.hc_ffn_di, &l.hc_ffn_up})
            repack_q8_0((void *) d->d, (int) d->ne1, (int) d->ne0, st);
        l.wq = as_is(n("attn_q.weight"));
        l.wk = as_bf16(n("attn_k.weight"));
        l.wv = as_bf16(n("attn_v.weight"));
        l.wo = as_is(n("attn_output.weight"));
        l.qn = as_is(n("attn_q_norm.weight"));
        l.kn = as_is(n("attn_k_norm.weight"));
        l.iq = as_bf16(n("indexer.q_proj.weight"));
        l.ik = as_bf16(n("indexer.k_proj.weight"));
        l.iqn = as_is(n("indexer.q_norm.weight"));
        l.ikn = as_is(n("indexer.k_norm.weight"));
        l.router = as_is(n("ffn_gate_inp.weight"));
        l.gate_e = as_is(n("ffn_gate_exps.weight"));
        l.up_e = as_is(n("ffn_up_exps.weight"));
        l.down_e = as_is(n("ffn_down_exps.weight"));
        l.sh_gate_inp = as_is(n("ffn_gate_inp_shexp.weight"));
        l.sh_gate = as_q8_0(n("ffn_gate_shexp.weight"));
        l.sh_up = as_q8_0(n("ffn_up_shexp.weight"));
        l.sh_down = as_q8_0(n("ffn_down_shexp.weight"));
        for (DT * d : {&l.gate_e, &l.up_e, &l.down_e, &l.sh_gate, &l.sh_up, &l.sh_down})
            if (moe_split_type(d->type)) split_d((void *) d->d, (long long) d->nbytes / d->row_bytes, (int) d->ne0, d->type, st);
        CK(cudaMalloc(&l.router257, 257 * 2048 * 4));
        CK(cudaMemcpy(l.router257, l.router.d, 256 * 2048 * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy((uint8_t *) l.router257 + 256 * 2048 * 4, l.sh_gate_inp.d, 2048 * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMalloc(&l.kvi, (size_t) 1664 * 2048 * 2));
        {
            uint8_t * dst = (uint8_t *) l.kvi;
            for (DT * d : {&l.wk, &l.wv, &l.iq, &l.ik}) {
                if (d->type != T_BF16 || d->ne0 != 2048) die("MTP k/v/indexer conversion");
                CK(cudaMemcpy(dst, d->d, d->nbytes, cudaMemcpyDeviceToDevice));
                dst += d->nbytes;
            }
        }
        eh_proj = as_is(n("nextn.eh_proj.weight"));
        mtp_enorm = as_is(n("nextn.enorm.weight"));
        mtp_hnorm = as_is(n("nextn.hnorm.weight"));
        mtp_head_norm = as_is(n("nextn.hc_head_norm.weight"));
        mtp_head_down = as_bf16(n("nextn.hc_head_down.weight"));
        mtp_head_up = as_bf16(n("nextn.hc_head_up.weight"));
        if (eh_proj.ne0 != 4096 || eh_proj.ne1 != 2048 || mtp_head_down.ne0 != 8192 || mtp_head_down.ne1 != 256 ||
            mtp_head_up.ne0 != 256 || mtp_head_up.ne1 != 8192 || l.hc_attn_di.ne1 != 260)
            die("unexpected MTP shapes");
        CK(cudaStreamSynchronize(st));
        printf("[chert] MTP block loaded: %.0f MiB (%.1f s)\n", bytes / 1048576.0,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // one MTP pass over nt positions: h from the trunk's step residuals (from_trunk, token j's h = res[j]) or from
    // the previous MTP pass (mtp_h, nt = 1); h_mio[j] holds the position and the NEXT token. Drafts the token after.
    void record_mtp(int nt, bool from_trunk, bool full_head) {
        const Layer & l = M;
        auto XQ = [&](void * base, int blocks, int j) { return (void *) ((uint8_t *) base + (size_t) j * blocks * 36); };
        CK(cudaMemcpyAsync(d_mio, h_mio, nt * sizeof(StepIO), cudaMemcpyHostToDevice, st));
        for (int j = 0; j < nt; ++j) embed(tok_embd.d, d_mio + j, memb + j * 8192, st);
        const bool multi = n_req > 1;   // tokens of several requests: per-token h and a draft for every token
        if (!from_trunk && multi) req_rows(mhb, mtp_h, d_mio, nt, true, st);
        mtp_in(memb, from_trunk ? res : multi ? mhb : mtp_h, (const float *) mtp_enorm.d, (const float *) mtp_hnorm.d,
               mein_q, nt, st, from_trunk || multi ? 1 : 0);
        for (int j = 0; j < nt; ++j) {  // res_hc[s] = eh_proj . [enorm(e) | hnorm(h_s)]: the 4 streams as 4 columns
            GemvArgs a;
            a.Wa = eh_proj.d; a.row_bytes = eh_proj.row_bytes; a.ncols = 4096; a.nrows = 2048;
            a.x = mein_q + (size_t) j * 4 * 128 * 36; a.y = mres + j * 8192;
            a.nc = 4; a.x_col = 128; a.y_col = 2048;
            if (!gemv_q(eh_proj.type, a, st)) die("MTP eh_proj type");
        }
        float * res_save = res;
        StepIO * io_save = d_io;
        res = mres; d_io = d_mio; cur_nt = nt;
        int mix = 0;
        hc(0, l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, moe_out, mix);
        {
            GemvArgs a;
            a.Wa = l.wq.d; a.row_bytes = l.wq.row_bytes; a.ncols = 2048; a.nrows = (int) l.wq.ne1;
            a.x = xq; a.y = Qf;
            a.tail = l.kvi; a.tail_rows = 1664; a.tail_x = x; a.tail_y = KVI;
            a.nc = nt; a.x_col = 64; a.y_col = 8192; a.tx_col = 2048; a.ty_col = 1664;
            if (!gemv_cols(l.wq.type, a, nt)) die("MTP attn_q type");
            const int qi = 10;
            for (int j = 0; j < nt; ++j) {
                float * kv = KVI + j * 1664;
                QsaPrepArgs pa{Qf + j * 8192, kv, kv + 512, kv + 1024, kv + 1536, (const float *) l.qn.d,
                               (const float *) l.kn.d, (const float *) l.iqn.d, (const float *) l.ikn.d, qr, Kc[qi],
                               Vc[qi], iqr, kraw[qi], pooled[qi], d_io + j};
                pa.pg = mtp_pages();
                qsa_prep(pa, st);
                QsaAttnArgs aa{iqr, pooled[qi], qr, Qf + j * 8192, Kc[qi], Vc[qi], score, cells, ncells, po, pm, pl,
                               attn_out + j * 4096, XQ(attn_q, 128, j), d_io + j, top_pools, MAX_CHUNKS, ghist};
                aa.pg = mtp_pages();
                aa.window = mtp_window;
                qsa_attend(aa, st);
            }
            mvb(l.wo, attn_q, 128, attn_out, 4096, y, 2048, nt);
        }
        hc(1, l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, y, mix);
        router_topk(l.router257, x, logits_r, counter, ids, moe_w, st, nt);
        moe(l, 0, nt);
        res = res_save;
        d_io = io_save;
        for (int j = 0; j < nt; ++j)
            combine_moe(mres + j * 8192, moe_out + (size_t) j * 9 * 2048, moe_w + j * 9, raw260 + j * 260, st);
        if (multi) {   // every token drafts (each request keeps the draft of its last one)
            req_rows(mtp_h, mres, d_mio, nt, false, st);
            for (int j = 0; j < nt; ++j) {
                hc_pre(mres + j * 8192, moe_out + (size_t) j * 9 * 2048, moe_w + j * 9, raw260 + j * 260, 0,
                       (const float *) mtp_head_norm.d, xn + j * 8192, nullptr, st);
                gemv_bf16(mtp_head_down.d, 8192, 256, xn + j * 8192, raw260 + j * 260, st);
                up_mix(mtp_head_up.d, true, raw260 + j * 260, xn + j * 8192, x + j * 2048, XQ(xq, 64, j), st);
            }
            if (full_head) {
                mvb(output, xq, 64, x, 2048, logits, N_VOCAB, nt);
                for (int j = 0; j < nt; ++j) argmax(logits + (size_t) j * N_VOCAB, N_VOCAB, d_mio + j, st);
            } else {
                mvb(dhead, xq, 64, x, 2048, logits, draft_vocab, nt);
                for (int j = 0; j < nt; ++j) {
                    argmax(logits + (size_t) j * draft_vocab, draft_vocab, d_mio + j, st);
                    if (dmap) remap_token(d_mio + j, dmap, st);
                }
            }
            CK(cudaMemcpyAsync(h_mio, d_mio, nt * sizeof(StepIO), cudaMemcpyDeviceToHost, st));
            return;
        }
        const int L = nt - 1;  // only the last position drafts (the others fill the MTP cache)
        CK(cudaMemcpyAsync(mtp_h, mres + L * 8192, 8192 * 4, cudaMemcpyDeviceToDevice, st));
        hc_pre(mres + L * 8192, moe_out, moe_w, raw260, 0, (const float *) mtp_head_norm.d, xn, nullptr, st);
        gemv_bf16(mtp_head_down.d, 8192, 256, xn, raw260, st);
        up_mix(mtp_head_up.d, true, raw260, xn, x, xq, st);
        if (full_head) {
            mvb(output, xq, 64, x, 2048, logits, N_VOCAB, 1);
            argmax(logits, N_VOCAB, d_mio + L, st);
        } else {
            mvb(dhead, xq, 64, x, 2048, logits, draft_vocab, 1);  // the draft picks among draft_vocab tokens
            argmax(logits, draft_vocab, d_mio + L, st);
            if (dmap) remap_token(d_mio + L, dmap, st);
        }
        CK(cudaMemcpyAsync(h_mio, d_mio, nt * sizeof(StepIO), cudaMemcpyDeviceToHost, st));
    }
    // positions pos[j] (trunk positions of h), next tokens nxt[j]; returns the drafted token after the last
    int mtp_run(bool from_trunk, int nt, const int * pos, const int * nxt, bool full_head = false) {
        use();
        for (int j = 0; j < nt; ++j) {
            h_mio[j] = StepIO{};
            h_mio[j].pos = pos[j] + mtp_pos_off;
            h_mio[j].token = nxt[j];
            h_mio[j].prev1 = h_mio[j].prev2 = -1;
            h_mio[j].req = cur_req;
        }
        cudaStream_t s2 = mtp_stream();
        CK(cudaGraphLaunch(mgx[full_head || draft_vocab >= N_VOCAB][from_trunk][nt], s2));
        CK(cudaStreamSynchronize(s2));
        return h_mio[nt - 1].out_token;
    }

    // the MTP's trunk input (res, last part): rows j..j+m-1 of the last prompt chunk, or row src moved to dst
    // lanes: MTP passes go on a high-priority stream (after everything on st), so the card runs them ahead of the
    // other lane's queued step instead of after it
    cudaStream_t mst = nullptr;
    cudaEvent_t mdep = nullptr;
    cudaStream_t mtp_stream() {
        if (!mst) return st;
        CK(cudaEventRecord(mdep, st));
        CK(cudaStreamWaitEvent(mst, mdep, 0));
        return mst;
    }
    void trunk_from_pf(int j, int m) {
        use();
        CK(cudaMemcpyAsync(res, p_res + (size_t) j * 8192, (size_t) m * 8192 * 4, cudaMemcpyDeviceToDevice, st));
    }
    void trunk_move(int dst, int src) {
        use();
        CK(cudaMemcpyAsync(res + (size_t) dst * 8192, res + (size_t) src * 8192, 8192 * 4, cudaMemcpyDeviceToDevice, st));
    }

    void build_graph() {
        use();
        for (int n = 1; n <= NT_MAX; ++n)
            if (gx[n]) { CK(cudaGraphExecDestroy(gx[n])); gx[n] = nullptr; }
        for (int n = 1; n <= graphs_nt; ++n) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            record(n);
            CK(cudaStreamEndCapture(st, &gr));
            size_t nn = 0;
            CK(cudaGraphGetNodes(gr, nullptr, &nn));
            CK(cudaGraphInstantiate(&gx[n], gr, 0));
            CK(cudaGraphDestroy(gr));
            printf("[chert] GPU %d step graph for %d token%s: %zu nodes\n", dev, n, n > 1 ? "s" : "", nn);
        }
        if (mtp)
            for (int fh = 0; fh < 2; ++fh)
                for (int f = 0; f < 2; ++f)
                    for (int n = 1; n <= (f || n_req > 1 ? graphs_nt : 1); ++n) {
                        auto & g = mgx[fh][f][n];
                        if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
                        cudaGraph_t gr;
                        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                        record_mtp(n, f == 1, fh == 1);
                        CK(cudaStreamEndCapture(st, &gr));
                        CK(cudaGraphInstantiate(&g, gr, 0));
                        CK(cudaGraphDestroy(gr));
                    }
        cur_nt = 1;
        gexec = gx[1];
        if (nx) { nx->graphs_nt = graphs_nt; nx->build_graph(); }
    }

    static float fp16_to_f32(uint16_t hb) {
        const uint32_t s = (hb >> 15) & 1, e = (hb >> 10) & 31, m = hb & 1023;
        float v;
        if (e == 0) v = std::ldexp((float) m, -24);
        else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
        else v = std::ldexp((float) (m | 1024), (int) e - 25);
        return s ? -v : v;
    }

    // PLE rows for the token at position p (history already holds it), dequantised into h_io->ple_emb
    void ple_rows(int p) {
        static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const int64_t eos = 248044;
        int64_t ctx[3];
        ctx[0] = history[p];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int64_t t = p - s >= 0 ? history[p - s] : -1;
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint64_t mix = (uint64_t) ctx[0] * ple_mult[0];
        for (int n = 2; n <= 3; ++n) {
            mix ^= (uint64_t) ctx[n - 1] * ple_mult[n - 1];
            for (int gg = 0; gg < 8; ++gg) {
                const int hh = (n - 2) * 8 + gg;
                const uint64_t row = mix % ple_vocab[hh] + ple_off[hh];
                const uint8_t * rp = ple_table->data + row * ple_table->row_bytes;  // 4 blocks of 18 bytes
                float * dst = h_ple + hh * 128;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t * blk = rp + b * 18;
                    const float d = fp16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
                    for (int j = 0; j < 16; ++j) {
                        dst[b * 32 + j] = d * kv[blk[2 + j] & 15];
                        dst[b * 32 + j + 16] = d * kv[blk[2 + j] >> 4];
                    }
                }
            }
        }
    }

    // run one token at the next position; returns the greedy next token
    // after a verify step of nt tokens: keep the first a of them (1 <= a <= nt)
    // sampling settings per request (temp 0: greedy); the random numbers of a position come from (seed, position)
    struct Sampling { float temp = 0.f, top_p = 1.f, min_p = 0.f; int top_k = 0; unsigned long long seed = 0; };
    std::vector<Sampling> samp;
    static unsigned long long mix64(unsigned long long z) {
        z += 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    void set_sampling(StepIO & io, int r, int pos, int dnext) {
        if (samp.size() < (size_t) n_req) samp.resize(n_req);
        const Sampling & S = samp[r];
        io.temp = S.temp; io.top_p = S.top_p; io.min_p = S.min_p; io.top_k = S.top_k;
        const unsigned long long a = mix64(S.seed * 0x100000001B3ull + (unsigned long long) pos);
        io.u1 = (float) ((a >> 40) * (1.0 / 16777216.0));
        io.u2 = (float) (((a >> 16) & 0xFFFFFF) * (1.0 / 16777216.0));
        io.dnext = dnext;
    }
    // an MTP pass over tokens of several requests: req[j], trunk position pos[j], next token nxt[j]; drafts[j] = the
    // draft after token j (each request uses the one of its last token)
    void mtp_run_multi(bool from_trunk, int nt, const int * req, const int * pos, const int * nxt, int * drafts,
                       bool full_head = false) {
        use();
        for (int j = 0; j < nt; ++j) {
            h_mio[j] = StepIO{};
            h_mio[j].pos = pos[j] + mtp_pos_off;
            h_mio[j].token = nxt[j];
            h_mio[j].prev1 = h_mio[j].prev2 = -1;
            h_mio[j].req = req[j];
        }
        static const bool dbg = chert_env("MTP_TIME") != nullptr;
        static cudaEvent_t ea = nullptr, eb = nullptr;
        static double gsum = 0, wsum = 0;
        static long long cnt = 0;
        const auto w0 = std::chrono::steady_clock::now();
        if (dbg) {
            if (!ea) { CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb)); }
        }
        cudaStream_t s2 = mtp_stream();
        if (dbg) CK(cudaEventRecord(ea, s2));
        CK(cudaGraphLaunch(mgx[full_head || draft_vocab >= N_VOCAB][from_trunk][nt], s2));
        if (dbg) CK(cudaEventRecord(eb, s2));
        CK(cudaStreamSynchronize(s2));
        if (dbg) {
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, ea, eb));
            gsum += ms;
            wsum += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
            if (++cnt % 500 == 0) {
                fprintf(stderr, "[mtp] GPU %d: %.2f ms on the GPU, %.2f ms wall per pass\n", dev, gsum / 500, wsum / 500);
                gsum = wsum = 0;
            }
        }
        for (int j = 0; j < nt; ++j) drafts[j] = h_mio[j].out_token;
    }
    // ---- checkpoints (prefix cache): everything of request r that is not stored by position, in pinned host RAM:
    // the GDN states (current slot), the conv and PLE rings, the partial index-key pools and the MTP's h. With the
    // history up to pos, it restores the request to that position (K/V and pooled keys are positional).
    struct Ckpt { int pos = -1; float * host = nullptr; unsigned long long stamp = 0; };
    // GDN layers of this part: [g_lo, g_hi) (every 4th layer is QSA)
    int g_lo() const { return l0 - l0 / 4; }
    int g_hi() const { return l1 - l1 / 4; }
    size_t ckpt_part() const {
        size_t nk = 0;
        for (auto * k : kraw) if (k) ++nk;
        return (size_t) (g_hi() - g_lo()) * (32 * 128 * 128 + 8 * 8192) + (first() ? (size_t) 16 * 8192 : 0) +
               nk * 8 * 128 + (mtp ? 8192 : 0);
    }
    size_t ckpt_floats() const { return ckpt_part() + (nx ? nx->ckpt_floats() : 0); }
    // every part writes its share, one after the other (sc: the head's current GDN slot of request r)
    void ckpt_io(int r, float * h, bool save, int sc = -1) {
        if (sc < 0) sc = scur_of(r);
        use();
        const size_t gs = (size_t) 32 * 128 * 128;   // one layer's GDN state
        const int g0 = g_lo(), ng = g_hi() - g0;
        float * base = S + (size_t) r * s_req + (size_t) sc * gs;   // S holds this part's GDN layers
        const size_t pitch = (size_t) s_slots * gs * 4;
        if (save) CK(cudaMemcpy2DAsync(h, gs * 4, base, pitch, gs * 4, ng, cudaMemcpyDeviceToHost, st));
        else CK(cudaMemcpy2DAsync(base, pitch, h, gs * 4, gs * 4, ng, cudaMemcpyHostToDevice, st));
        h += ng * gs;
        auto blk = [&](float * dev, size_t n) {
            if (save) CK(cudaMemcpyAsync(h, dev, n * 4, cudaMemcpyDeviceToHost, st));
            else CK(cudaMemcpyAsync(dev, h, n * 4, cudaMemcpyHostToDevice, st));
            h += n;
        };
        blk(conv_ring + ((size_t) r * 30 + g0) * 8 * 8192, (size_t) ng * 8 * 8192);
        if (first()) blk(ple_ring + (size_t) r * 16 * 8192, (size_t) 16 * 8192);
        for (auto * k : kraw) if (k) blk(k + (size_t) r * 8 * 128, 8 * 128);
        if (mtp) blk(mtp_h + (size_t) r * 8192, 8192);
        CK(cudaStreamSynchronize(st));
        if (nx) { nx->ckpt_io(r, h, save, sc); use(); }
    }
    // a verify step of request r kept a of its nt tokens
    void accept_req(int r, int nt, int a) {
        std::vector<int> & h = hist_of(r);
        h.resize(h.size() - nt + a);
        scur_of(r) = (scur_of(r) + a) % s_slots;
    }
    void accept(int nt, int a) {
        history.resize(history.size() - nt + a);
        s_cur = (s_cur + a) % s_slots;
    }

    // one step over several requests, one token each, requests in increasing order: the weights are read once for
    // all of them. out[i] = greedy token after toks[i].
    // spec: tokens of a request after its first are drafts (a verify step); the requests' runs must be contiguous
    // and in increasing order. Request r's state after its token t goes to slot s_cur + 1 + t; accept_req() keeps some.
    void step_multi(const int * reqs, const int * toks, int n, int * out, bool spec = false) {
        launch_multi(*this, reqs, toks, n, spec);
        wait_multi(out);
    }
    // the step on this lane's parts; bk (the state owner's head part) keeps the requests' books. Each card runs
    // the lanes' steps in launch order.
    void launch_multi(Engine & bk, const int * reqs, const int * toks, int n, bool spec) {
        use();
        if (n < 1 || n > graphs_nt) die("step_multi: no graph for " + std::to_string(n) + " tokens");
        if (!ple_devp && !ple_map) die("several requests need the pinned PLE table (or --ple-map)");
        const auto t0 = std::chrono::steady_clock::now();
        ++seq;
        for (int i = 0; i < n; ++i) {
            const int r = reqs[i];
            if (r < 0 || r >= n_req || (i > 0 && r < reqs[i - 1])) die("step_multi: bad request order");
            std::vector<int> & h = bk.hist_of(r);
            const int q = (int) h.size();
            if (q + 1 > max_ctx) die("context full");
            bk.ensure_pages(r, q);
            h.push_back(toks[i]);
            StepIO & io = h_io[i];
            io.pos = q;
            io.token = toks[i];
            io.prev1 = q >= 1 ? h[q - 1] : -1;
            io.prev2 = q >= 2 ? h[q - 2] : -1;
            io.seq = seq;
            io.hop_err = 0;
            io.s_in = bk.scur_of(r);
            io.s_out = spec ? (bk.scur_of(r) + 1) % s_slots : bk.scur_of(r);
            io.s_stride = spec ? 1 : 0;
            io.s_mod = s_slots;
            io.req = r;
            bk.set_sampling(io, r, q, spec && i + 1 < n && reqs[i + 1] == r ? toks[i + 1] : -1);
        }
        const auto t1 = std::chrono::steady_clock::now();
        // with cross_wait a helper thread does the launching (host time the server loop needs for the other lane):
        // the PLE rows and the first part, in launch order (tickets), then each later part once the part before is
        // done (on WDDM a queued wait would hold up everything later on that card, the other lane's MTP too)
        auto launch_part = [&bk, n](Engine * q, int pi, bool order) {
            q->use();
            const Engine * prev = bk.card_owner[pi];
            if (order && prev && prev != q) CK(cudaStreamWaitEvent(q->st, prev->lane_ev, 0));
            CK(cudaGraphLaunch(q->gx[n], q->st));
            CK(cudaEventRecord(q->lane_ev, q->st));
            if (order) bk.card_owner[pi] = q;
        };
        const auto tl0 = std::chrono::steady_clock::now();
        const auto tl1 = tl0;
        if (!bk.cross_wait) {
            if (ple_map) ple_fill(ple_stage, h_io, n);
            int pi = 0;
            for (Engine * q = this; q; q = q->nx, ++pi) launch_part(q, pi, true);
            Engine & T = tail();
            T.use();
            CK(cudaEventRecord(T.done, T.st));
        } else {
            if (helper.joinable()) helper.join();
            const long long ticket = bk.tk_next++;
            helper = std::thread([this, launch_part, &bk, ticket, n]() {
                while (bk.tk_done.load() != ticket) std::this_thread::yield();
                if (ple_map) ple_fill(ple_stage, h_io, n);
                launch_part(this, 0, true);
                bk.tk_done.store(ticket + 1);
                for (Engine * qp = this, * q = nx; q; qp = q, q = q->nx) {
                    qp->use();
                    CK(cudaEventSynchronize(qp->lane_ev));
                    launch_part(q, 1, false);
                }
                Engine & T = tail();
                T.use();
                CK(cudaEventRecord(T.done, T.st));
            });
        }
        const auto tl2 = std::chrono::steady_clock::now();
        tm_prep += std::chrono::duration<double>(t1 - t0).count();
        tm_head += std::chrono::duration<double>(tl1 - tl0).count();
        tm_rest += std::chrono::duration<double>(tl2 - tl1).count();
        use();
        inflight = n;
        t_host += std::chrono::duration<double>(t1 - t0).count();
        t_launch = std::chrono::duration<double>(t1.time_since_epoch()).count();
    }
    void wait_multi(int * out) {
        if (helper.joinable()) helper.join();
        use();
        CK(cudaEventSynchronize(tail().done));
        if (h_io->hop_err) die("cross-GPU hand-off timed out");
        t_gpu += std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t_launch;
        for (int i = 0; i < inflight; ++i) out[i] = h_io[i].out_token;
        inflight = 0;
    }
    int step(int token) {
        int out = 0;
        step_n(&token, 1, &out);
        return out;
    }
    // run nt tokens at the next positions in one step; out[j] = greedy token after toks[j]
    // spec: a verify step. The state after token j goes to slot s_cur + 1 + j (ring of s_slots); accept() keeps some.
    void step_n(const int * toks, int nt, int * out, bool spec = false) {
        use();
        if (nt < 1 || nt > graphs_nt) die("step_n: no graph for " + std::to_string(nt) + " tokens");
        const int p = (int) history.size();
        if (p + nt > max_ctx) die("context full");
        ensure_pages(cur_req, p + nt - 1);
        for (int j = 0; j < nt; ++j) history.push_back(toks[j]);
        ++seq;
        for (int j = 0; j < nt; ++j) {
            StepIO & io = h_io[j];
            const int q = p + j;
            io.pos = q;
            io.token = toks[j];
            io.prev1 = q >= 1 ? history[q - 1] : -1;
            io.prev2 = q >= 2 ? history[q - 2] : -1;
            io.seq = seq;
            io.hop_err = 0;
            io.s_in = s_cur;      // plain steps: the state is updated in place
            io.s_out = spec ? (s_cur + 1) % s_slots : s_cur;
            io.s_stride = spec ? 1 : 0;
            io.s_mod = s_slots;
            io.req = cur_req;
            set_sampling(io, cur_req, q, spec && j + 1 < nt ? toks[j + 1] : -1);
        }
        auto t0 = std::chrono::steady_clock::now();
        if (ple_map) ple_fill(ple_stage, h_io, nt);
        else if (!ple_devp) ple_rows(p);
        auto t1 = std::chrono::steady_clock::now();
        CK(cudaGraphLaunch(gx[nt], st));
        for (Engine * q = nx; q; q = q->nx) { q->use(); CK(cudaGraphLaunch(q->gx[nt], q->st)); }
        if (nx) use();
        Engine & T = tail();
        T.use();
        CK(cudaEventRecord(T.done, T.st));
        use();
        CK(cudaEventSynchronize(T.done));
        if (h_io->hop_err) die("cross-GPU hand-off timed out");
        auto t2 = std::chrono::steady_clock::now();
        t_host += std::chrono::duration<double>(t1 - t0).count();
        t_gpu += std::chrono::duration<double>(t2 - t1).count();
        for (int j = 0; j < nt; ++j) out[j] = h_io[j].out_token;
    }
};

void Engine::prof_report(int runs) {
    double tot = 0;
    for (auto & kv : pacc) tot += kv.second;
    std::vector<std::pair<double, std::string>> v;
    for (auto & kv : pacc) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    printf("[prof] GPU time per token by section (%d runs): total %.3f ms\n", runs, tot / runs);
    for (auto & p : v) printf("[prof] %-10s %7.3f ms  %5.1f%%\n", p.second.c_str(), p.first / runs, 100.0 * p.first / tot);
}

static_assert(true, "");
// "@path": the file's text, else the string itself
static std::string at_file(const std::string & s) {
    if (s.empty() || s[0] != '@') return s;
    FILE * f = fopen(s.c_str() + 1, "rb");
    if (!f) die("cannot open " + s.substr(1));
    std::string t;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) t.append(buf, n);
    fclose(f);
    return t;
}
static std::vector<int> parse_ids(const std::string & s) {
    std::vector<int> v;
    size_t a = 0;
    while (a < s.size()) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) v.push_back(std::stoi(s.substr(a, b - a)));
        a = b + 1;
    }
    return v;
}

#include "serve.h"

int main(int argc, char ** argv) {
    // --model: the first shard of the GGUF; --ple: the GGUF file holding per_layer_token_embd (often the last shard)
    std::string m1, m2;
    std::string ids_s, dump_path, cases_path;
    bool prof = false, ablate = false, kb = false;
    int gen = 16, ctx = 4096, bench_pos = -1, bench_steps = 64, top_pools = TOP_POOLS;
    int samp_test = 0, samp_topk = 20;
    int lanes = 1;
    int serve_port = 0, serve_chunk = 2048, serve_mix = 8, ckpt_every = 32768;
    float samp_temp = 1.0f, samp_topp = 0.95f, samp_minp = 0.0f;
    int split = 0, dev2 = 1, pipe = 1, nt_max = 1, batch_test = 0, spec = 0, mtp_pos_off = 0;
    bool use_mtp = false;
    int mtp_window = 0;
    int draft_n = N_VOCAB;
    std::string draft_rank;  // --split K: layers 0..K-1 on device 0, K..39 on device dev2
    int pchunk = 0;
    int follow = 0;
    int n_req = 1, pool_tokens = 0, multi_test = 0;
    std::string ids2_s;
    std::string nll_path;   // time the last N prompt tokens on their own (a follow-up turn on the earlier context)
    bool pf_test = false, pf_cmp = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) die("missing value for " + a); return argv[++i]; };
        if (a == "--model") m1 = nx();
        else if (a == "--ple") m2 = nx();
        else if (a == "--ids") {  // a list, or @file holding one
            ids_s = nx();
            if (!ids_s.empty() && ids_s[0] == '@') {
                FILE * f = fopen(ids_s.c_str() + 1, "rb");
                if (!f) die("cannot open " + ids_s.substr(1));
                std::string t;
                char buf[65536];
                size_t n;
                while ((n = fread(buf, 1, sizeof buf, f)) > 0) t.append(buf, n);
                fclose(f);
                ids_s = t;
            }
        }
        else if (a == "--cases") cases_path = nx();
        else if (a == "--samp-test") samp_test = std::stoi(nx());         // sampled runs: plain vs speculative
        else if (a == "--temp") samp_temp = std::stof(nx());
        else if (a == "--top-k") samp_topk = std::stoi(nx());
        else if (a == "--top-p") samp_topp = std::stof(nx());
        else if (a == "--min-p") samp_minp = std::stof(nx());
        else if (a == "--gen") gen = std::stoi(nx());
        else if (a == "--ctx") ctx = std::stoi(nx());
        else if (a == "--dump") dump_path = nx();
        else if (a == "--bench-pos") bench_pos = std::stoi(nx());
        else if (a == "--bench-steps") bench_steps = std::stoi(nx());
        else if (a == "--top-pools") top_pools = std::stoi(nx());
        else if (a == "--prof") prof = true;
        else if (a == "--ablate") ablate = true;
        else if (a == "--kbench") kb = true;
        else if (a == "--split") split = std::stoi(nx());
        else if (a == "--dev2") dev2 = std::stoi(nx());
        else if (a == "--pipe") pipe = std::stoi(nx());
        else if (a == "--nt") nt_max = std::stoi(nx());                 // build step graphs for 1..N tokens
        else if (a == "--batch-test") batch_test = std::stoi(nx());     // chunks of N vs single steps, bitwise
        else if (a == "--spec") spec = std::stoi(nx());                 // speculative decoding, up to N drafts a step
        else if (a == "--mtp") use_mtp = true;                           // drafts from the MTP block (blk.40)
        else if (a == "--mtp-pos-off") mtp_pos_off = std::stoi(nx());
        else if (a == "--mtp-window") mtp_window = std::stoi(nx());       // MTP attends to the last N positions
        else if (a == "--draft-vocab") draft_n = std::stoi(nx());       // MTP head: this many tokens
        else if (a == "--draft-rank") draft_rank = nx();               // ranked token ids (draftvocab.py)
        else if (a == "--pchunk") pchunk = std::stoi(nx());              // prompt chunks of N tokens (0: step graphs)
        else if (a == "--req") n_req = std::stoi(nx());                    // request slots (P4)
        else if (a == "--pool") pool_tokens = std::stoi(nx());             // KV pool size in tokens (default req x ctx)
        else if (a == "--ids2") ids2_s = nx();                             // second prompt (--multi-test)
        else if (a == "--multi-test") multi_test = std::stoi(nx());       // N tokens: requests alone vs batched
        else if (a == "--lanes") lanes = std::stoi(nx());                // split + serve: 2 = pipeline two groups
        else if (a == "--serve") serve_port = std::stoi(nx());           // API engine on 127.0.0.1:PORT (serve.h)
        else if (a == "--serve-chunk") serve_chunk = std::stoi(nx());    // prompt chunk while another slot generates
        else if (a == "--serve-mix") serve_mix = std::stoi(nx());        // steps between two such chunks
        else if (a == "--ckpt-every") ckpt_every = std::stoi(nx());      // prefix-cache checkpoint interval (tokens)
        else if (a == "--kv8") g_kv8 = 1;                                  // int8 KV cache, scale per 32 dims (default)
        else if (a == "--kv16") g_kv8 = 0;                                 // f16 KV cache
        else if (a == "--ple-map") g_ple_map = 1;                          // PLE rows from the mapped file per step
        else if (a == "--ple-pin") g_ple_map = 0;                          // PLE table pinned in host RAM (10.7 GiB)
        else if (a == "--nll") nll_path = nx();                            // chunked prompt: per-position scores to a file
        else if (a == "--follow") follow = std::stoi(nx());              // time the last N prompt tokens separately
        else if (a == "--pf-test") pf_test = true;                       // chunk GEMMs vs the step kernels
        else if (a == "--pf-cmp") pf_cmp = true;                         // chunked prompt vs stepped prompt
        else die("unknown arg " + a);
    }
    if (m1.empty() || m2.empty()) die("give the model files: --model <first GGUF shard> --ple <GGUF with per_layer_token_embd>");
    if (split && (split < 2 || split > N_LAYER - 1)) die("--split must be in 2..39");
    if (split && (kb || ablate || prof)) die("--split does not support --kbench/--ablate/--prof yet");
    for (int d : split ? std::vector<int>{0, dev2} : std::vector<int>{0}) {
        cudaDeviceProp prop;
        CK(cudaGetDeviceProperties(&prop, d));
        printf("[chert] device %d: %s, %d SMs, %.1f GiB\n", d, prop.name, prop.multiProcessorCount,
               prop.totalGlobalMem / 1073741824.0);
    }

    Engine E, E2;
    Engine & ET = split ? E2 : E;   // the last part: MTP, trunk output
    void * hb = nullptr;  // hand-off buffer (host view)
    E.dump = !dump_path.empty();
    E.top_pools = top_pools;
    E.prof = prof;
    if (split) {
        E.l1 = split;
        E.nx = &E2;
        E2.dev = dev2;
        E2.l0 = split;
        E2.top_pools = top_pools;
        E2.dump = E.dump;
        // hand-off buffer: 8192 floats + flag, mapped into both GPUs
        CK(cudaSetDevice(0));
        CK(cudaHostAlloc(&hb, HOP_FLOATS * 4 + 256, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(hb, 0, HOP_FLOATS * 4 + 256);
        for (Engine * q : {&E, &E2}) {
            q->use();
            CK(cudaHostGetDevicePointer((void **) &q->hop, hb, 0));
        }
    }
    if (bench_pos >= 0) ctx = std::max(ctx, bench_pos + bench_steps * std::max(nt_max, batch_test) + 16);
    if (spec < 0 || spec >= NT_MAX) die("--spec must be 0.." + std::to_string(NT_MAX - 1));
    for (Engine * q = &E; q; q = q->nx) {
        q->use();
        CK(cudaStreamCreateWithFlags(&q->st, cudaStreamNonBlocking));
        q->mtp = use_mtp && q->last();   // the MTP block runs after the trunk, on the last part
        q->load(m1, m2);
        q->h_io = E.h_io;
        q->s_slots = spec ? NT_MAX + 1 : 1;
        q->n_req = n_req;
        q->pool_pages = pool_tokens > 0 ? (pool_tokens + KV_PAGE_N - 1) / KV_PAGE_N : 0;
        if (q->mtp) {
            q->mtp_pos_off = mtp_pos_off;
            q->mtp_window = mtp_window;
            std::vector<int> rank;
            if (!draft_rank.empty()) {
                FILE * f = fopen(draft_rank.c_str(), "rb");
                if (!f) die("cannot open " + draft_rank);
                rank.resize(N_VOCAB);
                if (fread(rank.data(), 4, N_VOCAB, f) != (size_t) N_VOCAB) die("short draft rank file");
                fclose(f);
            }
            q->set_draft_vocab(rank, draft_n);
            q->load_mtp();
        }
        q->alloc(ctx);
    }
    if (pipe == 2) {
        // second request: its own parts sharing the weights, own hand-off buffer
        if (bench_pos < 0) die("--pipe 2 is bench-only for now");
        static Engine R0, R1;
        R0.share_weights(E);
        R0.prof = false;
        if (split) {
            R1.share_weights(E2);
            R0.nx = &R1;
            void * hb2 = nullptr;
            CK(cudaSetDevice(0));
            CK(cudaHostAlloc(&hb2, HOP_FLOATS * 4 + 256, cudaHostAllocMapped | cudaHostAllocPortable));
            memset(hb2, 0, HOP_FLOATS * 4 + 256);
            for (Engine * q : {&R0, &R1}) { q->use(); CK(cudaHostGetDevicePointer((void **) &q->hop, hb2, 0)); }
        }
        for (Engine * q = &R0; q; q = q->nx) {
            q->use();
            CK(cudaStreamCreateWithFlags(&q->st, cudaStreamNonBlocking));
            q->h_io = R0.h_io;
            q->alloc(ctx);
        }
        R0.reset();
        R0.build_graph();
        E.reset();
        E.build_graph();
        for (Engine * q : {&E, &R0}) {
            q->history.assign(bench_pos, 220);
            q->random_pooled(bench_pos);
            for (int i = 0; i < 4; ++i) q->step(220);
        }
        double secs[2] = {0, 0};
        auto run = [&](Engine * q, int k) {
            auto a0 = std::chrono::steady_clock::now();
            int tok = 220;
            for (int i = 0; i < bench_steps; ++i) tok = q->step(tok);
            secs[k] = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
        };
        auto w0 = std::chrono::steady_clock::now();
        std::thread th(run, &R0, 1);
        run(&E, 0);
        th.join();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
        printf("[pipe] 2 requests at pos %d: %.1f + %.1f tok/s each, %.1f tok/s total\n", bench_pos,
               bench_steps / secs[0], bench_steps / secs[1], 2 * bench_steps / wall);
        return 0;
    }
    if (batch_test) nt_max = std::max(nt_max, batch_test);
    if (spec) nt_max = std::max(nt_max, spec + 1);
    if (nt_max < 1 || nt_max > NT_MAX) die("--nt must be 1.." + std::to_string(NT_MAX));
    E.graphs_nt = nt_max;
    E.use();
    E.reset();
    E.build_graph();
    E.use();
    if ((pf_test || pf_cmp) && !pchunk) pchunk = 512;
    if (pchunk) for (Engine * q = &E; q; q = q->nx) q->alloc_pf(pchunk);
    if (pf_test) { E.pf_test(); return 0; }
    Engine & T = E.tail();
    auto tail_logits = [&](std::vector<float> & out) {
        T.use();
        CK(cudaMemcpy(out.data(), T.logits, out.size() * 4, cudaMemcpyDeviceToHost));
        E.use();
    };

    if (bench_pos >= 0) {
        // timing only: state is zeros, positions start at bench_pos
        E.history.assign(bench_pos, 220);
        E.random_pooled(bench_pos);
        int tok = 220;
        for (int i = 0; i < 4; ++i) tok = E.step(tok);  // warm-up
        E.t_host = E.t_gpu = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < bench_steps; ++i) {
            tok = E.step(tok);
            if (E.prof) E.prof_collect();
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (E.prof) E.prof_report(bench_steps);
        if (kb) E.kbench(200);
        if (nt_max > 1) {
            // steps of nt_max tokens (the verify step of speculation): time per step, and with each section skipped
            std::vector<int> tk(nt_max, 220), outk(nt_max);
            auto run_nt = [&](int steps) {
                E.history.resize(bench_pos);
                for (int i = 0; i < 3; ++i) E.step_n(tk.data(), nt_max, outk.data());
                E.history.resize(bench_pos);
                auto a0 = std::chrono::steady_clock::now();
                for (int i = 0; i < steps; ++i) E.step_n(tk.data(), nt_max, outk.data());
                return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count() / steps;
            };
            const double one = 1000.0 * s / bench_steps;
            const double ms = run_nt(bench_steps / 2);
            printf("[bench-nt] %d tokens per step: %.3f ms/step = %.2f x a single step (%.3f ms)\n", nt_max, ms, ms / one, one);
            if (ablate) {
                const char * labs[] = {"hc", "qkvz", "gdn_core", "ssm_out", "qsa_proj", "qsa_prep", "qsa_attend", "wo",
                                       "router", "moe", "head", "lm_head"};
                for (const char * lb : labs) {
                    E.skipset = {lb};
                    E.build_graph();
                    const double m2 = run_nt(bench_steps / 2);
                    printf("[ablate-nt] %-11s %7.3f ms  (%5.1f%%)\n", lb, ms - m2, 100.0 * (ms - m2) / ms);
                }
                E.skipset.clear();
                E.build_graph();
            }
        }
        if (split) {
            // each part's graph alone (the receiver's flag is pre-set so it does not wait)
            for (Engine * q = &E; q; q = q->nx) {
                q->use();
                const int R = 200;
                auto a0 = std::chrono::steady_clock::now();
                for (int i = 0; i < R; ++i) {
                    E.h_io->seq = ++E.seq;
                    ((volatile int *) hb)[8192] = E.seq;
                    CK(cudaGraphLaunch(q->gexec, q->st));
                    CK(cudaStreamSynchronize(q->st));
                }
                const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count() / R;
                printf("[part] GPU %d layers %d-%d: %.3f ms/step alone (%.3f ms/layer)\n", q->dev, q->l0, q->l1 - 1, ms,
                       ms / (q->l1 - q->l0));
            }
            E.use();
        }
        if (ablate) {
            const double base = 1000.0 * s / bench_steps;
            const char * labs[] = {"hc", "qkvz", "gdn_core", "ssm_out", "qsa_proj", "qsa_prep", "qsa_attend", "wo",
                                   "router", "moe", "head", "lm_head"};
            double sum = 0;
            for (const char * lb : labs) {
                E.skipset = {lb};
                E.build_graph();
                E.history.resize(bench_pos);
                for (int i = 0; i < 4; ++i) tok = E.step(220);
                auto a0 = std::chrono::steady_clock::now();
                for (int i = 0; i < bench_steps; ++i) E.step(220);
                const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count() / bench_steps;
                printf("[ablate] %-11s %7.3f ms  (%5.1f%%)\n", lb, base - ms, 100.0 * (base - ms) / base);
                sum += base - ms;
            }
            printf("[ablate] sum of parts %.3f ms of %.3f ms; rest %.3f ms\n", sum, base, base - sum);
        }
        printf("[bench] host PLE %.3f ms/token, graph launch+sync %.3f ms/token\n", 1000.0 * E.t_host / bench_steps,
               1000.0 * E.t_gpu / bench_steps);
        printf("[bench] pos %d: %d steps in %.3f s = %.2f ms/token = %.1f tok/s\n", bench_pos, bench_steps, s,
               1000.0 * s / bench_steps, bench_steps / s);
        return 0;
    }

    // prompt prefill in steps of up to nt_max tokens (bit-identical to single steps); returns the next token
    // with MTP, each chunk also fills the MTP cache (h of position q with the token at q+1); *draft gets the
    // MTP guess for the token after the returned one
    auto prefill = [&](const std::vector<int> & ids, int * draft = nullptr) {
        E.reset();
        int o[NT_MAX], nxt = 0, d = -1;
        const int n = (int) ids.size();
        if (E.pc > 0) {   // chunks; the MTP catches up from each chunk's final residuals, nt_max positions at a time
            for (int i = 0; i < n; i += E.pc) {
                const int c = std::min(E.pc, n - i);
                nxt = E.pf_chunk(ids.data() + i, c);
                if (ET.mtp)
                    for (int j = 0; j < c; j += nt_max) {
                        const int m = std::min(nt_max, c - j);
                        ET.trunk_from_pf(j, m);
                        int pos[NT_MAX], nt2[NT_MAX];
                        for (int k = 0; k < m; ++k) { const int q = i + j + k; pos[k] = q; nt2[k] = q + 1 < n ? ids[q + 1] : nxt; }
                        d = ET.mtp_run(true, m, pos, nt2);
                    }
            }
            if (draft) *draft = d;
            return nxt;
        }
        for (int i = 0; i < n; i += nt_max) {
            const int c = std::min(nt_max, n - i);
            E.step_n(ids.data() + i, c, o);
            nxt = o[c - 1];
            if (ET.mtp) {
                int pos[NT_MAX], nt2[NT_MAX];
                for (int j = 0; j < c; ++j) { pos[j] = i + j; nt2[j] = i + j + 1 < n ? ids[i + j + 1] : nxt; }
                d = ET.mtp_run(true, c, pos, nt2);
            }
        }
        if (draft) *draft = d;
        return nxt;
    };
    // prompt lookup: the most recent earlier match of the last n tokens (n = 4..1) proposes what followed it
    auto lookup = [](const std::vector<int> & seq, int k, std::vector<int> & d) {
        d.clear();
        const int L = (int) seq.size();
        for (int n = std::min(4, L - 1); n >= 1 && d.empty(); --n) {
            for (int i = L - 2; i >= n - 1; --i) {      // seq[i-n+1..i] == seq[L-n..L-1]
                bool m = true;
                for (int t = 0; t < n && m; ++t) m = seq[i - t] == seq[L - 1 - t];
                if (!m) continue;
                for (int j = i + 1; j < L && (int) d.size() < k; ++j) d.push_back(seq[j]);
                break;
            }
        }
    };
    // one case: plain greedy, then speculative greedy; the token streams must be identical
    auto run_spec_case = [&](const char * name, const std::vector<int> & cid) {
        int t0 = prefill(cid);
        std::vector<int> plain;
        auto a0 = std::chrono::steady_clock::now();
        for (int i = 0; i < gen; ++i) { plain.push_back(t0); t0 = E.step(t0); }
        const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
        int d1 = -1;
        int pend = prefill(cid, &d1);
        int p = (int) cid.size();  // position of pend
        std::vector<int> out, seq(cid), d;
        int steps = 0, drafted = 0, accepted = 0, full_steps = 0, kcount[NT_MAX] = {0};
        double ids_uniq[NT_MAX + 1] = {0}, ids_cnt[NT_MAX + 1] = {0};
        double t_draft = 0;
        // cost model: alpha[i] = P(draft i accepted | draft i-1 accepted); tv[n] = ms of an n-token verify step;
        // tc = ms of the MTP catch-up, tdr = ms of one chained draft. Each step drafts the k (0..spec) with the
        // most expected tokens per ms.
        double alpha[NT_MAX] = {0, 0.7, 0.7, 0.7}, tv[NT_MAX + 1] = {0}, tc = 0.6, tdr = 0.5;
        const double r_nt[NT_MAX + 1] = {0, 1.0, 1.25, 1.47, 1.66};  // starting step costs (measured, then learned)
        const double t1 = 1000.0 * tp / gen;
        for (int n = 1; n <= NT_MAX; ++n) tv[n] = t1 * r_nt[n];
        auto ms_since = [](std::chrono::steady_clock::time_point t) {
            return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        };
        // the reduced draft head while the recent tokens all lie in it; else the full head
        auto want_full = [&]() {
            if (!ET.mtp || ET.in_draft.empty()) return false;
            for (int i = std::max(0, (int) seq.size() - 16); i < (int) seq.size(); ++i)
                if (!ET.in_draft[seq[i]]) return true;
            return false;
        };
        auto b0 = std::chrono::steady_clock::now();
        out.push_back(pend);
        while ((int) out.size() < gen) {
            seq.push_back(pend);
            const int kmax = std::min(spec, gen - (int) out.size());
            int k = kmax;
            if (ET.mtp) {
                double best = 1.0 / (tv[1] + tc), P = 1.0, Ek = 1.0;
                k = 0;
                for (int kk = 1; kk <= kmax; ++kk) {
                    P *= alpha[kk];
                    Ek += P;
                    const double v = Ek / (tv[kk + 1] + tc + (kk - 1) * tdr);
                    if (v > best) { best = v; k = kk; }
                }
                if (k < kmax && steps % 8 == 7) ++k;  // explore: keeps alpha of the next draft position measured
            }
            ++kcount[k];
            const bool full = want_full();
            full_steps += full;
            auto q0 = std::chrono::steady_clock::now();
            if (ET.mtp) {  // chain: MTP at position p+i-1 with draft i predicts draft i+1
                d.clear();
                if (k >= 1) d.push_back(d1);
                for (int i = 1; i < k; ++i) {
                    const int ps = p + i - 1;
                    auto c0 = std::chrono::steady_clock::now();
                    d.push_back(ET.mtp_run(false, 1, &ps, &d[i - 1], full));
                    tdr = 0.9 * tdr + 0.1 * ms_since(c0);
                }
            } else {
                lookup(seq, k, d);
            }
            t_draft += ms_since(q0) / 1000.0;
            int toks[NT_MAX], o[NT_MAX];
            toks[0] = pend;
            for (size_t j = 0; j < d.size(); ++j) toks[j + 1] = d[j];
            const int nt = 1 + (int) d.size();
            auto v0 = std::chrono::steady_clock::now();
            E.step_n(toks, nt, o, true);
            tv[nt] = 0.8 * tv[nt] + 0.2 * ms_since(v0);
            int a = 1;
            while (a < nt && toks[a] == o[a - 1]) ++a;
            E.accept(nt, a);
            if (E.h_ids_dbg && nt > 1) {  // distinct experts per layer for this verify step
                for (int L = 0; L < N_LAYER; ++L) {
                    std::set<int> u;
                    for (int j = 0; j < nt * 8; ++j) u.insert(E.h_ids_dbg[(L * NT_MAX) * 8 + j]);
                    ids_uniq[nt] += (double) u.size(); 
                }
                ids_cnt[nt] += N_LAYER;
            }
            if (ET.mtp) {
                // acceptance per draft position, up to the first rejection; with no drafts, the free draft d1
                // still tells whether draft 1 would have been accepted
                if (k == 0) alpha[1] = 0.9 * alpha[1] + 0.1 * (d1 == o[0]);
                for (int i = 1; i <= k; ++i) {
                    const bool ok = a - 1 >= i;
                    alpha[i] = 0.9 * alpha[i] + 0.1 * ok;
                    if (!ok) break;
                }
                // fill the MTP cache for the kept positions; the last one drafts the next token
                auto q1 = std::chrono::steady_clock::now();
                int pos[NT_MAX], nt2[NT_MAX];
                for (int j = 0; j < a; ++j) { pos[j] = p + j; nt2[j] = j + 1 < a ? toks[j + 1] : o[a - 1]; }
                for (int j = 1; j < a; ++j) seq.push_back(toks[j]);
                d1 = ET.mtp_run(true, a, pos, nt2, want_full());
                const double c = ms_since(q1);
                tc = 0.9 * tc + 0.1 * c;
                t_draft += c / 1000.0;
            } else {
                for (int j = 1; j < a; ++j) seq.push_back(toks[j]);
            }
            p += a;
            for (int j = 0; j < a; ++j) out.push_back(o[j]);
            pend = o[a - 1];
            ++steps; drafted += nt - 1; accepted += a - 1;
        }
        const double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
        out.resize(gen);
        const bool same = out == plain;
        printf("[spec] %-10s plain %6.1f tok/s | spec %6.1f tok/s (x%.2f) | %d steps, %.2f tok/step, drafts %d, accepted %d (%.0f%%), drafting %.1f ms/step | %s\n",
               name, gen / tp, gen / ts, tp / ts, steps, (double) gen / steps, drafted, accepted,
               drafted ? 100.0 * accepted / drafted : 0.0, 1000.0 * t_draft / steps, same ? "identical" : "DIFFERENT");
        if (E.h_ids_dbg)
            printf("[spec]   distinct experts per layer: 2 tokens %.2f, 3 tokens %.2f, 4 tokens %.2f (of 16/24/32)\n",
                   ids_uniq[2] / std::max(1.0, ids_cnt[2]), ids_uniq[3] / std::max(1.0, ids_cnt[3]),
                   ids_uniq[4] / std::max(1.0, ids_cnt[4]));
        if (ET.mtp)
            printf("[spec]   drafts per step 0/1/2/3: %d/%d/%d/%d, full head %d of %d steps | ms: catch-up %.2f, chained draft %.2f, verify 1/2/3/4 %.2f/%.2f/%.2f/%.2f | alpha %.2f %.2f %.2f\n",
                   kcount[0], kcount[1], kcount[2], kcount[3], full_steps, steps, tc, tdr, tv[1], tv[2], tv[3], tv[4],
                   alpha[1], alpha[2], alpha[3]);
        if (!same) {
            int k = 0;
            while (out[k] == plain[k]) ++k;
            printf("[spec]   first difference at token %d: %d vs %d\n", k, out[k], plain[k]);
        }
        fflush(stdout);
    };
    if (!cases_path.empty()) {
        // many prompts in one load: each line "name path-to-ids-file"; prints the greedy continuation of each
        // and the top-1/top-2 logit gap of every generated token
        FILE * cf = fopen(cases_path.c_str(), "r");
        if (!cf) die("cannot open " + cases_path);
        char name[256], path[1024];
        std::vector<float> lg(N_VOCAB);
        while (fscanf(cf, "%255s %1023[^\n]", name, path) == 2) {
            FILE * f = fopen(path, "r");
            if (!f) die(std::string("cannot open ") + path);
            std::vector<int> cid;
            int v;
            while (fscanf(f, " %d ,", &v) == 1) cid.push_back(v);
            fclose(f);
            if ((int) cid.size() + gen + 1 > E.max_ctx) die(std::string("case too long for --ctx: ") + name);
            if (spec) { run_spec_case(name, cid); continue; }
            E.reset();
            auto c0 = std::chrono::steady_clock::now();
            int nx2 = 0;
            for (int t : cid) nx2 = E.step(t);
            const double tp2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
            std::vector<int> out;
            std::vector<float> gap;
            for (int i = 0; i < gen; ++i) {
                tail_logits(lg);
                float b1 = -1e30f, b2 = -1e30f;
                for (float x : lg) { if (x > b1) { b2 = b1; b1 = x; } else if (x > b2) b2 = x; }
                gap.push_back(b1 - b2);
                out.push_back(nx2);
                nx2 = E.step(nx2);
            }
            printf("[case] %s %zu %.1f\n[gen]", name, cid.size(), tp2);
            for (int t : out) printf(" %d", t);
            printf("\n[gap]");
            for (float g : gap) printf(" %.3f", g);
            printf("\n");
            fflush(stdout);
        }
        fclose(cf);
        return 0;
    }
    std::vector<int> ids = parse_ids(ids_s);
    if (samp_test > 0) {
        // sampling with speculation must give the distribution of plain sampling: per generated position, the
        // total-variation distance between the token histograms of plain runs (seeds s) and speculative runs (seeds
        // s), against two plain sets with different seeds (the noise level)
        if (!ET.mtp) die("--samp-test needs --mtp");
        Engine::Sampling S0;
        S0.temp = samp_temp; S0.top_k = samp_topk; S0.top_p = samp_topp; S0.min_p = samp_minp;
        const int G = gen;
        auto plain_run = [&](unsigned long long seed) {
            Engine::Sampling S = S0; S.seed = seed; E.samp.assign(1, S);
            // the prompt's last token goes through a step (sampled), as in the server
            std::vector<int> o, head(ids.begin(), ids.end() - 1);
            prefill(head);
            int cur = ids.back();
            for (int i = 0; i < G; ++i) { cur = E.step(cur); o.push_back(cur); }
            return o;
        };
        auto spec_run = [&](unsigned long long seed, int & steps, int & acc) {
            Engine::Sampling S = S0; S.seed = seed; E.samp.assign(1, S);
            std::vector<int> o, head(ids.begin(), ids.end() - 1);
            int d1 = -1;
            prefill(head, &d1);
            int p = (int) head.size(), pend = ids.back();
            // the prompt's last token through a step (sampled), then verify steps of pend + 3 drafts
            int first;
            E.step_n(&pend, 1, &first);
            {
                int ps = p, nn = first;
                d1 = ET.mtp_run(true, 1, &ps, &nn);
            }
            ++p;
            pend = first;
            o.push_back(first);
            while ((int) o.size() < G) {
                const int k = std::min(3, G - (int) o.size());
                std::vector<int> d;
                if (k >= 1) d.push_back(d1);
                for (int i = 1; i < k; ++i) { const int ps = p + i - 1; d.push_back(ET.mtp_run(false, 1, &ps, &d[i - 1])); }
                int toks[NT_MAX], oo[NT_MAX];
                toks[0] = pend;
                for (size_t j = 0; j < d.size(); ++j) toks[j + 1] = d[j];
                const int nt = 1 + (int) d.size();
                E.step_n(toks, nt, oo, true);
                int a = 1;
                while (a < nt && toks[a] == oo[a - 1]) ++a;
                E.accept(nt, a);
                int pos[NT_MAX], nt2[NT_MAX];
                for (int j = 0; j < a; ++j) { pos[j] = p + j; nt2[j] = j + 1 < a ? toks[j + 1] : oo[a - 1]; }
                d1 = ET.mtp_run(true, a, pos, nt2);
                for (int j = 0; j < a; ++j) o.push_back(oo[j]);
                p += a;
                pend = oo[a - 1];
                ++steps; acc += a - 1;
            }
            o.resize(G);
            return o;
        };
        std::vector<std::map<int, int>> hp(G), hq(G), hs(G);
        int steps = 0, acc = 0;
        const auto a0 = std::chrono::steady_clock::now();
        for (int i = 0; i < samp_test; ++i) {
            auto x = plain_run(1000 + i), y = plain_run(5000000 + i), z = spec_run(1000 + i, steps, acc);
            for (int j = 0; j < G; ++j) { ++hp[j][x[j]]; ++hq[j][y[j]]; ++hs[j][z[j]]; }
        }
        auto tv = [&](const std::map<int, int> & a, const std::map<int, int> & b) {
            std::set<int> keys;
            for (auto & kv : a) keys.insert(kv.first);
            for (auto & kv : b) keys.insert(kv.first);
            double t = 0;
            for (int k : keys) {
                auto ia = a.find(k), ib = b.find(k);
                t += std::fabs((ia == a.end() ? 0 : ia->second) - (ib == b.end() ? 0 : ib->second));
            }
            return 0.5 * t / samp_test;
        };
        printf("[samp-test] %d runs of %d tokens each way (temp %.2f top_k %d top_p %.2f min_p %.2f), %.1f s; spec: %.2f drafts accepted per step\n",
               samp_test, G, samp_temp, samp_topk, samp_topp, samp_minp,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count(), (double) acc / std::max(1, steps));
        double sp = 0, ss = 0;
        for (int j = 0; j < G; ++j) {
            const double a = tv(hp[j], hq[j]), b = tv(hp[j], hs[j]);
            sp += a; ss += b;
            printf("[samp-test]   token %d: distinct %zu | TV plain vs plain %.3f, plain vs spec %.3f\n", j, hp[j].size(), a, b);
        }
        printf("[samp-test] mean TV: plain vs plain %.3f, plain vs spec %.3f\n", sp / G, ss / G);
        return 0;
    }
    if (ids.empty() && !serve_port) die("--ids required");
    if (serve_port) {
        if (E.pc <= 0) die("--serve needs --pchunk");
        if (spec > 0 && !ET.mtp) die("--serve speculates with the MTP only (--mtp)");
        Server S(E, serve_port, nt_max, ET.mtp ? spec : 0);
        static Engine R0, R1;   // the second lane: same weights and request state, own scratch and graphs
        if (lanes == 2) {
            if (!split || E.n_req < 2) die("--lanes 2 needs --split and --req 2 or more");
            R0.share_weights(E);
            R1.share_weights(E2);
            R0.nx = &R1;
            void * hb2 = nullptr;
            CK(cudaSetDevice(0));
            CK(cudaHostAlloc(&hb2, HOP_FLOATS * 4 + 256, cudaHostAllocMapped | cudaHostAllocPortable));
            memset(hb2, 0, HOP_FLOATS * 4 + 256);
            Engine * own = &E;
            for (Engine * q = &R0; q; q = q->nx, own = own->nx) {
                q->use();
                CK(cudaHostGetDevicePointer((void **) &q->hop, hb2, 0));
                CK(cudaStreamCreateWithFlags(&q->st, cudaStreamNonBlocking));
                q->h_io = R0.h_io;
                q->s_slots = own->s_slots;
                q->n_req = own->n_req;
                q->pool_pages = own->pool_pages;
                q->top_pools = own->top_pools;
                q->share_mtp(*own);
                q->sh = own;
                q->alloc(ctx);
            }
            R0.graphs_nt = E.graphs_nt;
            R0.build_graph();
            E.use();
            S.lane2 = &R0;
            E.cross_wait = true;
            int lo = 0, hi = 0;
            CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            for (Engine * q : {&ET, &R0.tail()}) {
                q->use();
                CK(cudaStreamCreateWithPriority(&q->mst, cudaStreamNonBlocking, hi));
                CK(cudaEventCreateWithFlags(&q->mdep, cudaEventDisableTiming));
            }
            E.use();
        } else if (lanes != 1) die("--lanes: 1 or 2");
        S.chunk_mixed = serve_chunk;
        S.mix = serve_mix;
        S.ckpt_every = ckpt_every;
        return S.run();
    }
    if (multi_test) {
        // two requests: each alone, then both in one batched step per token. Tokens and logits must match bit for bit.
        if (E.n_req < 2 || E.graphs_nt < 2) die("--multi-test needs --req 2 and --nt 2");
        const std::vector<int> ids2 = parse_ids(at_file(ids2_s));
        if (ids2.empty()) die("--multi-test needs --ids2");
        const int G = multi_test;
        auto prompt = [&](const std::vector<int> & v) {
            int nt = 0;
            if (E.pc > 0)
                for (size_t i = 0; i < v.size(); i += E.pc) nt = E.pf_chunk(v.data() + i, (int) std::min<size_t>(E.pc, v.size() - i));
            else
                for (int t : v) nt = E.step(t);
            return nt;
        };
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto secs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double>(b - a).count();
        };
        std::vector<int> tok[2];
        std::vector<float> lg[2];
        double t_solo[2] = {0, 0};
        const std::vector<int> * pr[2] = {&ids, &ids2};
        for (int r = 0; r < 2; ++r) {
            E.reset();
            E.use_req(r);
            int t = prompt(*pr[r]);
            CK(cudaDeviceSynchronize());
            const auto a = now();
            for (int g = 0; g < G; ++g) {
                tok[r].push_back(t);
                t = E.step(t);
                lg[r].push_back(E.h_io[0].out_logit);
            }
            t_solo[r] = secs(a, now());
        }
        E.reset();
        E.use_req(0);
        int cur[2];
        cur[0] = prompt(ids);
        E.use_req(1);
        cur[1] = prompt(ids2);
        CK(cudaDeviceSynchronize());
        int same_t = 0, same_l = 0;
        const int reqs[2] = {0, 1};
        E.t_host = E.t_gpu = 0;
        const auto a = now();
        for (int g = 0; g < G; ++g) {
            int out[2];
            for (int r = 0; r < 2; ++r) {
                same_t += cur[r] == tok[r][g];
            }
            E.step_multi(reqs, cur, 2, out);
            for (int r = 0; r < 2; ++r) {
                float l = E.h_io[r].out_logit;
                same_l += memcmp(&l, &lg[r][g], 4) == 0;
                cur[r] = out[r];
            }
        }
        const double t_b = secs(a, now());
        printf("[multi-test] prompts %zu and %zu tokens, %d tokens each: same tokens %d/%d, bit-identical logits %d/%d\n",
               ids.size(), ids2.size(), G, same_t, 2 * G, same_l, 2 * G);
        printf("[multi-test] alone %.1f and %.1f tok/s; batched %.1f tok/s combined (%.2f ms a step)\n", G / t_solo[0],
               G / t_solo[1], 2 * G / t_b, 1000.0 * t_b / G);
        printf("[multi-test] per batched step: host %.3f ms, graph launch to done %.3f ms\n", 1000.0 * E.t_host / G,
               1000.0 * E.t_gpu / G);
        if (!(spec > 0 && ET.mtp)) return 0;
        if (E.pc <= 0) die("--multi-test with --spec needs --pchunk");
        // ---- the same two requests with MTP speculation: each drafts 0..spec tokens, one verify step for both
        E.reset();
        const int R = 2;
        int pend[R], pos0[R], d1[R];
        for (int r = 0; r < R; ++r) {   // prompt in chunks; the MTP cache catches up from each chunk's residuals
            E.use_req(r);
            const std::vector<int> & v = *pr[r];
            const int n = (int) v.size();
            int nxt = 0;
            for (int i = 0; i < n; i += E.pc) {
                const int c = std::min(E.pc, n - i);
                nxt = E.pf_chunk(v.data() + i, c);
                for (int j = 0; j < c; j += nt_max) {
                    const int m = std::min(nt_max, c - j);
                    ET.trunk_from_pf(j, m);
                    int rq[NT_MAX], ps[NT_MAX], nt2[NT_MAX], dr[NT_MAX];
                    for (int k = 0; k < m; ++k) { const int q = i + j + k; rq[k] = r; ps[k] = q; nt2[k] = q + 1 < n ? v[q + 1] : nxt; }
                    ET.mtp_run_multi(true, m, rq, ps, nt2, dr);
                    d1[r] = dr[m - 1];
                }
            }
            pend[r] = nxt;
            pos0[r] = n;
        }
        CK(cudaDeviceSynchronize());
        std::vector<int> outs[R];
        double alpha[R][NT_MAX];
        for (int r = 0; r < R; ++r) for (int i = 0; i < NT_MAX; ++i) alpha[r][i] = 0.7;
        double tv[NT_MAX + 1], tc = 0.8, tdr = 0.6;
        const double t1 = 1000.0 * (t_solo[0] + t_solo[1]) / (2 * G);
        const double r_nt[NT_MAX + 1] = {0, 1.0, 1.3, 1.5, 1.7};
        for (int n = 1; n <= NT_MAX; ++n) tv[n] = t1 * r_nt[n];
        int p[R] = {pos0[0], pos0[1]};
        int steps = 0, drafted = 0, accepted = 0;
        auto ms_since = [](std::chrono::steady_clock::time_point t) {
            return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        };
        const auto b0 = now();
        for (int r = 0; r < R; ++r) outs[r].push_back(pend[r]);
        while ((int) outs[0].size() < G || (int) outs[1].size() < G) {
            // drafts per request: the split of the step's tokens with the most expected tokens per ms
            int k[R] = {0, 0}, best_k[R] = {0, 0};
            double best = -1;
            const int lim0 = (int) outs[0].size() < G ? std::min(spec, G - (int) outs[0].size()) : -1;
            const int lim1 = (int) outs[1].size() < G ? std::min(spec, G - (int) outs[1].size()) : -1;
            for (k[0] = std::min(lim0, 0); k[0] <= lim0; ++k[0])
                for (k[1] = std::min(lim1, 0); k[1] <= lim1; ++k[1]) {
                    if (k[0] < 0 && k[1] < 0) continue;
                    const int N = (k[0] >= 0 ? 1 + k[0] : 0) + (k[1] >= 0 ? 1 + k[1] : 0);
                    if (N > E.graphs_nt) continue;
                    double ev = 0;
                    for (int r = 0; r < R; ++r) {
                        if (k[r] < 0) continue;
                        double P = 1;
                        ev += 1;
                        for (int i = 1; i <= k[r]; ++i) { P *= alpha[r][i]; ev += P; }
                    }
                    const int chain = std::max(0, std::max(k[0], k[1]) - 1);
                    const double v = ev / (tv[N] + tc + chain * tdr);
                    if (v > best) { best = v; best_k[0] = k[0]; best_k[1] = k[1]; }
                }
            if (steps % 8 == 7)   // explore: keeps alpha of the next draft position measured
                for (int r = 0; r < R; ++r) {
                    const int lim = r ? lim1 : lim0;
                    const int N = (best_k[0] >= 0 ? 1 + best_k[0] : 0) + (best_k[1] >= 0 ? 1 + best_k[1] : 0);
                    if (best_k[r] >= 0 && best_k[r] < lim && N < E.graphs_nt) { ++best_k[r]; break; }
                }
            std::vector<int> dr[R];
            for (int r = 0; r < R; ++r) if (best_k[r] >= 1) dr[r].push_back(d1[r]);
            const int kmax = std::max(best_k[0], best_k[1]);
            for (int i = 1; i < kmax; ++i) {   // chained drafts of every request that wants draft i+1, one MTP pass
                int rq[R], ps[R], nt2[R], o2[R], m = 0;
                for (int r = 0; r < R; ++r)
                    if (best_k[r] > i) { rq[m] = r; ps[m] = p[r] + i - 1; nt2[m] = dr[r][i - 1]; ++m; }
                const auto c0 = now();
                ET.mtp_run_multi(false, m, rq, ps, nt2, o2);
                tdr = 0.9 * tdr + 0.1 * ms_since(c0);
                for (int j = 0; j < m; ++j) dr[rq[j]].push_back(o2[j]);
            }
            int rq[NT_MAX], tk[NT_MAX], o[NT_MAX], off[R], cnt[R], N = 0;
            for (int r = 0; r < R; ++r) {
                off[r] = N;
                cnt[r] = best_k[r] >= 0 ? 1 + best_k[r] : 0;
                if (!cnt[r]) continue;
                rq[N] = r; tk[N++] = pend[r];
                for (int d : dr[r]) { rq[N] = r; tk[N++] = d; }
            }
            const auto v0 = now();
            E.step_multi(rq, tk, N, o, true);
            tv[N] = 0.8 * tv[N] + 0.2 * ms_since(v0);
            int a[R] = {0, 0}, total = 0;
            for (int r = 0; r < R; ++r) {
                if (!cnt[r]) continue;
                a[r] = 1;
                while (a[r] < cnt[r] && tk[off[r] + a[r]] == o[off[r] + a[r] - 1]) ++a[r];
                E.accept_req(r, cnt[r], a[r]);
                for (int i = 1; i <= best_k[r]; ++i) {
                    const bool ok = a[r] - 1 >= i;
                    alpha[r][i] = 0.9 * alpha[r][i] + 0.1 * ok;
                    if (!ok) break;
                }
                if (best_k[r] == 0) alpha[r][1] = 0.9 * alpha[r][1] + 0.1 * (d1[r] == o[off[r]]);
                drafted += cnt[r] - 1;
                accepted += a[r] - 1;
            }
            // MTP catch-up over the kept positions of every request (their residuals made contiguous)
            int crq[NT_MAX], cps[NT_MAX], cnx[NT_MAX], cdr[NT_MAX], last[R] = {-1, -1};
            for (int r = 0; r < R; ++r) {
                for (int j = 0; j < a[r]; ++j) {
                    if (off[r] + j != total)
                        ET.trunk_move(total, off[r] + j);
                    crq[total] = r;
                    cps[total] = p[r] + j;
                    cnx[total] = j + 1 < a[r] ? tk[off[r] + j + 1] : o[off[r] + a[r] - 1];
                    last[r] = total++;
                }
            }
            const auto q1 = now();
            ET.mtp_run_multi(true, total, crq, cps, cnx, cdr);
            tc = 0.9 * tc + 0.1 * ms_since(q1);
            for (int r = 0; r < R; ++r) {
                if (!cnt[r]) continue;
                d1[r] = cdr[last[r]];
                for (int j = 0; j < a[r]; ++j) outs[r].push_back(o[off[r] + j]);
                pend[r] = o[off[r] + a[r] - 1];
                p[r] += a[r];
            }
            ++steps;
        }
        const double ts = secs(b0, now());
        int same = 0;
        for (int r = 0; r < R; ++r) {
            outs[r].resize(G);
            for (int g = 0; g < G; ++g) same += outs[r][g] == tok[r][g];
        }
        printf("[multi-spec] %d steps, drafts %d, accepted %d (%.0f%%): %.1f tok/s combined; same tokens as plain %d/%d\n",
               steps, drafted, accepted, drafted ? 100.0 * accepted / drafted : 0.0, 2 * G / ts, same, 2 * G);
        printf("[multi-spec] ms: verify 1/2/3/4 %.2f/%.2f/%.2f/%.2f, catch-up %.2f, chained draft %.2f | alpha %.2f %.2f / %.2f %.2f\n",
               tv[1], tv[2], tv[3], tv[4], tc, tdr, alpha[0][1], alpha[0][2], alpha[1][1], alpha[1][2]);
        return 0;
    }
    if (batch_test) {
        // the same prompt one token at a time, then in chunks of batch_test: logits must match bit for bit
        const int n = (int) ids.size();
        std::vector<float> one((size_t) n * N_VOCAB), many((size_t) n * N_VOCAB);
        std::vector<int> t1(n), t2(n);
        auto rows = [&](float * dst, int count) {
            T.use();
            CK(cudaMemcpy(dst, T.logits, (size_t) count * N_VOCAB * 4, cudaMemcpyDeviceToHost));
            E.use();
        };
        E.reset();
        auto a0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) { t1[i] = E.step(ids[i]); rows(one.data() + (size_t) i * N_VOCAB, 1); }
        const double s1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
        E.reset();
        a0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i += batch_test) {
            const int c = std::min(batch_test, n - i);
            E.step_n(ids.data() + i, c, t2.data() + i);
            rows(many.data() + (size_t) i * N_VOCAB, c);
        }
        const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
        int same_rows = 0, same_tok = 0;
        double maxd = 0;
        for (int i = 0; i < n; ++i) {
            bool eq = true;
            for (int k = 0; k < N_VOCAB; ++k) {
                const float a = one[(size_t) i * N_VOCAB + k], b = many[(size_t) i * N_VOCAB + k];
                if (memcmp(&a, &b, 4)) { eq = false; maxd = std::max(maxd, (double) std::fabs(a - b)); }
            }
            same_rows += eq;
            same_tok += t1[i] == t2[i];
        }
        printf("[batch-test] %d tokens, chunks of %d: bit-identical logits %d/%d, same argmax %d/%d, max |diff| %.6g\n", n,
               batch_test, same_rows, n, same_tok, n, maxd);
        printf("[batch-test] time: single %.3f s, chunked %.3f s\n", s1, s2);
        return 0;
    }
    FILE * df = nullptr;
    if (E.dump) {
        df = fopen(dump_path.c_str(), "wb");
        if (!df) die("cannot open " + dump_path);
    }
    std::vector<float> hbuf((size_t) N_LAYER * 8192), hlog(N_VOCAB);
    if (pf_cmp) {
        // the prompt stepped, then chunked: last-position logits and the greedy continuation
        const int n = (int) ids.size(), ng = std::max(gen, 1);
        std::vector<float> la(N_VOCAB), lb(N_VOCAB);
        std::vector<int> ga, gb;
        E.reset();
        auto a0 = std::chrono::steady_clock::now();
        int nx1 = 0;
        for (int i = 0; i < n; i += nt_max) {
            int o[NT_MAX];
            const int c = std::min(nt_max, n - i);
            E.step_n(ids.data() + i, c, o);
            nx1 = o[c - 1];
        }
        const double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
        CK(cudaMemcpy(la.data(), E.logits + (size_t) (((n - 1) % nt_max)) * N_VOCAB, N_VOCAB * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < ng; ++i) { ga.push_back(nx1); nx1 = E.step(nx1); }
        E.reset();
        CK(cudaDeviceSynchronize());
        a0 = std::chrono::steady_clock::now();
        int nx2 = 0;
        for (int i = 0; i < n; i += E.pc) nx2 = E.pf_chunk(ids.data() + i, std::min(E.pc, n - i));
        const double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
        CK(cudaMemcpy(lb.data(), E.logits, N_VOCAB * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < ng; ++i) { gb.push_back(nx2); nx2 = E.step(nx2); }
        double md = 0, mx = 0;
        int a1 = 0, b1 = 0;
        for (int k = 0; k < N_VOCAB; ++k) {
            md = std::max(md, (double) std::fabs(la[k] - lb[k]));
            mx = std::max(mx, (double) std::fabs(la[k]));
            if (la[k] > la[a1]) a1 = k;
            if (lb[k] > lb[b1]) b1 = k;
        }
        int same = 0;
        while (same < ng && ga[same] == gb[same]) ++same;
        printf("[pf-cmp] %d tokens: stepped %.3f s (%.0f tok/s), chunked %.3f s (%.0f tok/s)\n", n, ts, n / ts, tc, n / tc);
        printf("[pf-cmp] last logits: max|diff| %.4f of max %.3f, argmax %d vs %d; continuation identical for %d/%d tokens\n",
               md, mx, a1, b1, same, ng);
        return 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    int next = 0;
    if (E.pc > 0 && !E.dump) {
        if (!nll_path.empty()) { E.nll_ids = ids.data(); E.nll_n = ids.size(); }
        const size_t nb = follow > 0 && (size_t) follow < ids.size() ? ids.size() - follow : ids.size();
        for (size_t i = 0; i < nb; i += E.pc) next = E.pf_chunk(ids.data() + i, (int) std::min<size_t>(E.pc, nb - i));
        if (nb < ids.size()) {
            for (Engine * q = &E; q; q = q->nx) { q->use(); CK(cudaDeviceSynchronize()); }
            E.use();
            const auto tf = std::chrono::steady_clock::now();
            for (size_t i = nb; i < ids.size(); i += E.pc)
                next = E.pf_chunk(ids.data() + i, (int) std::min<size_t>(E.pc, ids.size() - i));
            for (Engine * q = &E; q; q = q->nx) { q->use(); CK(cudaDeviceSynchronize()); }
            E.use();
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf).count();
            printf("[follow] %zu tokens after %zu: %.3f s (%.0f tok/s)\n", ids.size() - nb, nb, dt, (ids.size() - nb) / dt);
        }
        if (E.nll_dev) {
            std::vector<float> h((size_t) 3 * (ids.size() - 1));
            CK(cudaMemcpy(h.data(), E.nll_dev, h.size() * 4, cudaMemcpyDeviceToHost));
            FILE * f = fopen(nll_path.c_str(), "wb");
            fwrite(h.data(), 4, h.size(), f);
            fclose(f);
            double s = 0;
            int hit = 0;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                s -= h[3 * i];
                int am;
                memcpy(&am, &h[3 * i + 1], 4);
                hit += am == ids[i + 1];
            }
            printf("[nll] %zu positions: mean NLL %.5f (ppl %.4f), argmax = next token %.2f%%\n", ids.size() - 1,
                   s / (ids.size() - 1), exp(s / (ids.size() - 1)), 100.0 * hit / (ids.size() - 1));
        }
        printf("[prompt] chunks of %d -> %d", E.pc, next);
        if (E.prof) { E.prof_collect(); E.prof_report(1); }
        ids.resize(0 + ids.size());
    } else
    printf("[prompt]");
    for (size_t i = 0; i < (E.pc > 0 && !E.dump ? 0 : ids.size()); ++i) {
        next = E.step(ids[i]);
        printf(" %d", next);
        if (df) {
            for (Engine * q = &E; q; q = q->nx) {  // each part holds the rows of its own layers
                q->use();
                CK(cudaMemcpy(hbuf.data() + (size_t) q->l0 * 8192, q->dbg + (size_t) q->l0 * 8192,
                              (size_t) (q->l1 - q->l0) * 8192 * 4, cudaMemcpyDeviceToHost));
            }
            tail_logits(hlog);
            fwrite(hbuf.data(), 4, hbuf.size(), df);
            fwrite(hlog.data(), 4, hlog.size(), df);
            if (i == 0) {
                std::vector<float> pb(51200);
                CK(cudaMemcpy(pb.data(), E.probe, pb.size() * 4, cudaMemcpyDeviceToHost));
                FILE * pf = fopen((dump_path + ".probe").c_str(), "wb");
                fwrite(pb.data(), 4, pb.size(), pf);
                fclose(pf);
            }
        }
    }
    printf("\n");
    const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (df) fclose(df);
    printf("[gen]");
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < gen; ++i) {
        printf(" %d", next);
        next = E.step(next);
    }
    const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    printf("\n[time] prompt %zu tok in %.3f s; gen %d tok in %.3f s = %.1f tok/s\n", ids.size(), tp, gen, tg,
           gen > 0 ? gen / tg : 0.0);
    if (E.ple_map) printf("[ple-map] host: prefetch %.3f s, copies %.3f s\n", E.t_ple_pf, E.t_ple_cp);
    return 0;
}
