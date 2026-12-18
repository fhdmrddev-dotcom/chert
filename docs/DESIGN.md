# How Chert works, and how fast it is

Chert was written in December 2026 to answer one question: how much of an RTX 2080 Ti 22 GB can a Qwen4-35B-A3B
engine use? This page has the design, where the time goes, every result that shaped it, and what was tried and
dropped. Measurements are from one machine: RTX 2080 Ti 22 GB (PCIe Gen3 x4), RTX 3080 Ti 12 GB (drives the
display), Windows 11 (WDDM), CUDA 13.

## The model and the card

- **Qwen4-35B-A3B:** 40 layers. 30 are Gated DeltaNet (linear attention, a fixed-size state per request); 10 are
  Qwen Sparse Attention (QSA: each token attends to a selected top-2048 of earlier positions). Every layer has 256
  routed experts, 8 active per token, plus a shared expert. Hyper-connections mix 4 residual streams. An n-gram
  embedding (PLE, 10.7 GiB at IQ4_NL) adds a looked-up row per token per layer. A multi-token-prediction (MTP)
  layer predicts the token after next. The exact math is in [engine/ARCH.md](../engine/ARCH.md).
- **Weights:** ISTA-DASLab's GSQ-RCO IQ3_XXS, 13.1 GiB on the card. One decoded token reads ~2.29 GB of weights:
  only 0.38 GB of routed experts, and ~1.9 GB of dense layers (DeltaNet, attention, hyper-connections, router,
  shared expert, head).
- **The card:** 616 GB/s. A 4-token verify window (one token plus 3 drafts) reads ~3.8 GB, so the bandwidth floor
  is 6.2 ms a window, 270–350 tok/s. Realistic on Windows: 200–260 tok/s.

## Where the time went before (17 Dec 2026)

| Engine on the 2080 Ti, same weights | Writing, 1 request | Prompt reading |
|---|---|---|
| llama.cpp b13171 | ~73 tok/s (with a drafter) | ~1,700 tok/s |
| Strata 0.1.83 | 108–122 tok/s | ~600 tok/s |
| Bandwidth / tensor-core limit | 270–350 tok/s | 8,000+ (fp16), 30,000+ (int8) |

Both used roughly a quarter to half of the card's bandwidth. The losses:
- **Writing:** kernel launches and gaps between graphs, host round trips for sampling and draft acceptance, PLE
  lookups over PCIe, and WDDM's submission cost.
- **Prompt reading** on Turing depends mostly on the expert format and its kernels: the IQ codebooks are expensive
  to unpack into tensor-core tiles without `cp.async` (sm_80+). The same engine read IQ3 at 600 tok/s and Q8_0 at
  3,500.
- **Two requests:** private per-request sessions that push experts off the card, batches without speculation, and
  writing that stops while another request reads its prompt.

## Design

| Piece | Approach | Ideas from |
|---|---|---|
| Decode step | One CUDA graph per step width (1–4 tokens). Sampling and draft acceptance on the GPU, so the CPU only reads the final tokens. | qwen4_fast (static graph), Strata |
| Matrix-vector work | dp4a kernels reading the quantized weights directly; IQ codebooks in shared memory; expert weights repacked at load so every block is 4-byte aligned | llama.cpp MMVQ, Strata's sm_75 measurements |
| Attention (QSA) | Sparse top-2048 decode on an int8 KV cache, split over the selected blocks | Strata, qwen4_fast |
| Speculation | The model's own MTP layer as the drafter, a 64K-token draft head, a cost model choosing 0–3 drafts per step | Strata, qwen4_fast_iq |
| Prompt: experts and dense layers | int8 tensor-core GEMMs (`mma.m8n8k16`), weights decoded to int8 tiles in shared memory, 64-token tiles per expert | airium's Turing route for Strata, qwen4_fast_iq |
| Prompt: DeltaNet | One warp per 8 value columns, 32 state rows per thread | Project Maya (sm_75 DeltaNet) |
| PLE table | Read from the memory-mapped model file: the host copies each step's rows into small pinned buffers | qwen4_fast_iq |
| Turns | DeltaNet state checkpoints plus a prefix cache per slot: a follow-up turn reads only its new tokens | Strata, Basalt |
| Several requests | One paged int8 KV pool shared by all slots; every writing request in one batched step, speculation for all | Basalt |
| Two cards | Layer split plus two pipelined lanes, hand-off through mapped pinned memory | (below) |

No code was taken from these projects; the quantized block layouts and dot products come from ggml (MIT,
`engine/vendor/ggml/`).

## Results

### Writing, one request, no speculation

| Context | tok/s |
|---|---|
| 32K | 134 → 141 after kernel work |
| 128K | 131 → 137 |

Biggest wins: PLE rows gathered by the GPU (host page faults had cost 0.7–3.3 ms a token), histogram-guided top-k
for attention (one pass instead of 4 radix passes), f16 index keys, IQ codebooks in shared memory, activations in
shared memory for the expert kernel, one-wave expert grids.

### Speculation (MTP)

- The MTP layer drafts from the trunk's residual and the next token's embedding; a draft costs ~0.55 ms with the
  64K draft head (1.8 ms with the full head). The head falls back to the full vocabulary when recent tokens are
  outside the draft set (CJK, Arabic).
- A step of 1–4 tokens costs 1 / 1.25 / 1.47 / 1.66 × one token, after the dense kernels learned to stream weights
  once for all tokens and the expert kernel to read each distinct expert once.
- 16 prompts × 256 tokens, all identical to plain greedy: code 206–284 tok/s, prose 163–209 (plain 140–146).

### Prompt reading (2048-token chunks)

| Prompt | Time | tok/s |
|---|---|---|
| 4K | 1.33 s | 3,077 |
| 16K | 5.56 s | 2,945 |
| 64K | 24.2 s | 2,703 |
| 128K | 52 s | 2,500 |

A 1K-token follow-up after 15K / 64K / 130K tokens of history: 0.41 / 0.44 / 0.50 s.

### Several requests on one card

- **int8 KV cache** (a scale per 32 values): 11.5 KB a position instead of 21.1. Mean NLL over 4K–32K prompts moves
  by less than the noise of any 1e-5 change in the small matrix kernels; it is the default (`--kv16` keeps f16).
- **2 × 250K-token prompts, 256 tokens each:** 201 tok/s combined with speculation (124 alone). Memory at
  2 × 262K: weights 13.06 GiB, request state 6.23 GiB, prompt buffers 0.55 GiB, 0.14 GiB free.
- **One-hour soak** with two real coding agents (Claude Code): 68 tasks, 1,156 requests, no errors; 95% of prompt
  tokens served from the prefix cache; 122 tok/s per request with both writing, 194 alone.
- **More slots over one pool** (4 × 262K over 448K): 166 / 112 / 82 / 65 tok/s per request with 1–4 at once
  (133 / 181 / 205 / 222 combined, including prompt reading).

### Two cards: RTX 2080 Ti + RTX 3080 Ti

GeForce cards on Windows have no peer access, so every hand-off goes through host memory:

| Hand-off of one 8 KB activation | One way |
|---|---|
| `cudaMemcpyAsync` through pinned RAM + cross-device events (llama.cpp's split) | 205–220 µs |
| Kernels on both cards exchange through mapped pinned memory and spin on a flag | 6.5–6.7 µs |

- **Split** (`--split K`): the 2080 keeps the embeddings and layers 0..K-1; the 3080 runs the rest, the head and the
  MTP layer. One request: 233 tok/s mean over 30 cases with speculation (2080 alone 197), all identical to greedy.
- **Two lanes** (`--lanes 2`): a second set of graphs, scratch and streams shares the weights and all request state;
  the server splits the writing requests into two groups, so while the 2080 runs one group's layers the 3080 runs
  the other's.
- **The WDDM lesson:** a queued wait for the other card (a spinning hand-off kernel, or a stream wait on its event)
  holds up everything queued after it on that card, from every stream; stream priority does not help. A 0.5 ms MTP
  pass took 3.7 ms of wall time. The fix: a helper thread launches the 3080's part only once the 2080's part is
  done, and with both lanes busy also fills the PLE rows and launches the 2080's part. A 2080 graph launch costs
  ~1.7 ms of host time on WDDM.

Writing per request, 4 × 262K over a 640K pool, with sampling:

| At once | 2080 alone (3 × 262K) | Pooled, K=24 | K=26 | K=28 |
|---|---|---|---|---|
| 1 | 166 | 183 | 185 | 187 |
| 2 | 112 | 145 | 144 | 148 |
| 3 | 82 | 119 | 108 | 117 |
| 4 | (65, 4 slots) | 97 | 96 | 95 |

The 2080 bounds the pipeline: a 4-token step over 26–28 of its layers takes ~8 ms, the turn time. Balance would
want K ≈ 21, but at 4 × 262K the 3080's memory needs K ≥ 24.

## Accuracy

- `engine/ref/ref.py` is an exact NumPy forward pass of the model. The engine matches its top-1 tokens 12/12 on
  dense and sparse attention, 64/65 on a 65-token sequence (the miss is a near-tie), logit correlation 0.998.
- Against llama.cpp on 20 prompts up to 32K: 19/20 agree on the first token, 8/20 on all 64. The two large
  disagreements were checked against the exact reference, and llama.cpp was the one off both times.
- Speculative output is identical to plain greedy on every test; batched requests are bit-identical to single ones;
  repeated runs are bit-identical (fixed-order reductions, deterministic top-k ties).
- Sampling with drafts accepts a draft with probability p(draft) and otherwise draws from p without it, which is
  exactly plain sampling (checked by total variation over 400 runs).

## Tried and dropped

- **Fusing kernels with in-kernel grid barriers** (the hyper-connection mixer as one kernel): 1.93 ms a token
  against 1.31 for three kernels. Each barrier costs ~1.4 µs; a kernel boundary inside a CUDA graph costs well under
  1 µs on these cards. On Turing and Ampere the time is latency inside kernels, not launches.
- For the expert kernel: one persistent launch, staging weight tiles in shared memory, L2 prefetches, two rows per
  warp. None beat the plain kernel (~39.5 µs a layer against a 26.5 µs cold-read floor).
- Steps of 8 tokens: expert reads grow with every token, so an 8-token step would cost ~2.4× one token, for ~3–13%.
- For prompt reading: fused mixer kernels, warp-specialised GEMM, 128 × 128 tiles, half-precision gate input.

## Next

- Pipeline prompt chunks across the two cards (prompt reading is serial between them now).
- A smaller 3080 share of the KV pool, to move the split toward K ≈ 22.
- Kernels tuned for sm_86 (the 3080 runs a layer only 1.33× faster than the 2080, not the 1.48× its bandwidth
  allows).
- The n-gram table at BF16 or Q8_0 (ISTA's own files), and Linux.
