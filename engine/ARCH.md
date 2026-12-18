# Qwen4-35B-A3B (`qwen4exp`): exact decode forward pass

Source of truth: `ref/llama.cpp/src/models/qwen4exp.cpp` (unslothai b13171-mix, MIT), plus
`delta-net-base.cpp`, `llama-memory-hybrid-idx.cpp` and `llama-graph.cpp` (MoE).
GGUF shapes are `[ne0 = row length (input), ne1 = rows (output), ne2 = expert]`.

## Hyperparameters (from the GGUF)

| name | value |
|---|---|
| n_embd | 2048 |
| trunk layers | 40 (blk.0–39); blk.40 = MTP block (not used in P1) |
| GDN (recurrent) layers | every layer except il % 4 == 3 (30 layers) |
| QSA (attention) layers | il % 4 == 3 (10 layers: 3, 7, …, 39) |
| hyper-connections | hc = 4 streams, hc_dim = 8192, low rank 256 |
| attention | 16 q heads, 2 kv heads, head dim 256, scale 1/16 |
| rope | IMRoPE, n_rot 64 of 256, sections [11,11,10,0], base 1e7; text tokens ⇒ plain NeoX rope on dims 0..63, pairs (i, i+32), θᵢ = p·base^(−2i/64) |
| indexer | 4 heads × 128, kpool 4, top_k 2048 cells (512 pools) |
| GDN | 16 k-heads × 128, 32 v-heads × 128, conv kernel 4, conv channels 8192 |
| MoE | 256 experts, top 8, n_ff 512, softmax → top-8 → renormalise (sum clamp 6.1e-5), no extra scale; shared expert n_ff 512 with σ gate |
| rms eps | 1e-6 |
| vocab | 248320; eos 248046; PLE eos 248044 |
| PLE | layer 1 only; 16 heads × 128 = 2048; n-gram 3; 8 heads per n-gram; conv kernel 4, dilation 3 |

## Weights read per decoded token (approximate)

| part | size per token |
|---|---|
| 8 routed experts × 3 matrices × 40 layers | 0.38 GB |
| GDN `attn_qkv_gate` (Q4_K/IQ4_XS, 12288×2048) × 30 | 0.40 GB |
| output head Q6_K | 0.40 GB |
| HC (down_inject, up) × 2 × 40 | 0.34 GB |
| GDN `ssm_out` × 30 | 0.18 GB |
| QSA projections × 10 | 0.20 GB |
| shared experts × 40 | 0.13 GB |
| router F32 × 40 | 0.08 GB |
| PLE key/value (BF16, layer 1) | 0.04 GB |
| **total** | **≈ 2.15 GB → 3.5 ms at 616 GB/s; 4.1 ms at 85 %** |

## Notation

`rms(x)` = x / sqrt(mean(x²) + 1e-6). `σ` = sigmoid. `res[s][c]`, s ∈ 0..3, c ∈ 0..2047 is the wide
residual. Vectors of 8192 are stream-major: index s·2048 + c. All HC/PLE norm weights are
`[8192]` (already folded to 1 + w by the converter: multiply as-is).

## Step for one token t at position p

```
e      = token_embd[t]                      (BF16 row, 2048)
res[s] = e  for s = 0..3

for il in 0..39:
    if il == 1: PLE(res)                     (below)
    # --- attention half ---
    x, inj = HC_MIX(res, hc_attn_norm, hc_attn_down_inject, hc_attn_up)
    y      = GDN(il, x) if il % 4 != 3 else QSA(il, x)
    res[s] += 2·σ(inj[s]) · y                (HC_COMBINE)
    # --- FFN half ---
    x, inj = HC_MIX(res, hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up)
    y      = MOE(il, x)
    res[s] += 2·σ(inj[s]) · y

x       = HC_MIX_HEAD(res, output_hc_norm, output_hc_down, output_hc_up)   (no inject)
logits  = output · x                         (Q6_K, 248320 rows)
```

### HC_MIX(res, w_norm, W_di [260×8192], W_up [8192×256])
```
xn[s·2048+c] = rms(res[s])[c] · w_norm[s·2048+c]          (norm per stream)
t   = (W_di · xn) / 4                                     (260 rows)
lo  = silu(t[0:256]);  inj = t[256:260]
g   = W_up · lo                                           (8192)
x[c] = ¼ Σ_s xn[s·2048+c] · σ(g[s·2048+c])
```
Head variant: `W_down [256×8192]` (BF16) instead of W_di, no inject.

### GDN(il, x)  (gated delta net, 32 v-heads)
```
qkvz = attn_qkv_gate · x        rows: q[0:2048] (16×128) | k[2048:4096] (16×128) | v[4096:8192] (32×128) | z[8192:12288] (32×128)
ba   = ssm_beta_alpha · x       (BF16) beta = σ(ba[0:32]); alpha = ba[32:64]
g    = softplus(alpha + ssm_dt) · ssm_a           (ssm_a is already −exp(A_log))
conv: u = qkvz[0:8192]; c_out[ch] = Σ_k w[ch·4+k]·hist_k[ch], hist = (u[t−3], u[t−2], u[t−1], u[t]); a = silu(c_out); keep last 3 u
q_h = a[h·128:…], k_h = a[2048+h·128:…], v_h = a[4096+h·128:…]
q, k: l2-normalised per head: x / sqrt(Σx² + 1e-6)
for v-head h (0..31), key head kh = h % 16 (tiled, NOT h/2):
    S_h ← S_h · exp(g_h)                         (S: 128×128, f32)
    δ_j = (v_h[j] − Σ_i S[i][j]·k_kh[i]) · β_h
    S[i][j] += k_kh[i] · δ_j
    o_h[j]  = (Σ_i S[i][j]·q_kh[i]) / sqrt(128)
o_h = rms(o_h) · ssm_norm[0:128] · σ(z_h)
y   = ssm_out · o                                 (4096 → 2048)
```
State per layer: 32 × 128 × 128 f32 = 2 MiB, plus conv history 3 × 8192.

### QSA(il, x)  (sparse attention with lightning indexer)
```
Qf = attn_q · x     per head h: rows h·512 .. +256 = q_h, +256 .. +512 = gate_h
K  = attn_k · x (2×256), V = attn_v · x (2×256)       (BF16 or Q4_K)
q_h = rope(rms(q_h)·q_norm), k_g = rope(rms(k_g)·k_norm), v_g as is → write K, V at cell p
indexer:
    kraw = index_k_proj · x (128) → store at cell p (raw: no norm, no rope)
    if (p+1) % 4 == 0: pooled block j = p/4: kp = rope_{pos=4j}(rms(mean(kraw[4j..4j+3]))·index_k_norm)
    iq_h = rope_p(rms(index_q_proj·x [h·128:…])·index_q_norm),  h = 0..3
    visible pools: j < (p+1)/4;  tail: the (p+1) % 4 newest cells p, p−1, …
    score_j = Σ_h relu(iq_h · kp_j) / sqrt(128)
    keep the top min(n_vis, 512) pools (all 4 cells each) + the tail
    (p < 2048 + 3 ⇒ every cell is kept: dense attention)
attention over the kept cells: q head h uses kv head h / 8; softmax(q·k / 16) · v
o_h = attn_h · σ(gate_h)
y   = attn_output · o                              (4096 → 2048)
```

### MOE(il, x)
```
r      = ffn_gate_inp · x            (F32, 256)
p      = softmax(r); sel = top-8 of p; w = p[sel] / max(Σ p[sel], 6.1e-5)
y      = Σ_e w_e · down_e( silu(gate_e·x) ⊙ up_e·x )
y     += σ(ffn_gate_inp_shexp · x) · down_sh( silu(gate_sh·x) ⊙ up_sh·x )
```

### PLE(res)  (layer 1, before the attention HC_MIX)
```
n-gram ids: ctx0 = t, ctx1 = token at p−1, ctx2 = token at p−2; a missing predecessor, or one at/after an
            earlier EOS (248044) going back, reads as 248044 (the token's own EOS does not cut)
mix2 = ctx0·m0 ^ ctx1·m1;  mix3 = mix2 ^ ctx2·m2        (uint64, wrapping)
row_h = mix_n % vocab[h] + offset[h],  heads 0..7 use mix2, 8..15 use mix3
emb   = concat_h per_layer_token_embd[row_h]   (IQ4_NL table, 16 × 128 = 2048; lives in shard 2, 10.7 GiB → host RAM)
key   = ple_key · emb (8192);  value = ple_value · emb (2048)     (BF16)
kn[s] = rms(key[s])·ple_norm_key[s];  qn[s] = rms(res[s])·ple_norm_query[s]
sc_s  = Σ_c kn[s][c]·qn[s][c] / sqrt(2048)
gate_s = σ(sign(sc_s)·sqrt(max(|sc_s|, 1e-6)))
gv[s][c] = value[c] · gate_s
nv[s] = rms(gv[s]) · ple_norm_conv[s]                      (8192)
conv  = silu( Σ_k w[ch·4+k] · nv_{t−(3−k)·3}[ch] )          (ple_conv1d BF16; history of 9 past nv, zero at start)
res[s] += gv[s] + conv[s]
```

## Kernel plan for one decode step (target: one CUDA graph, ~12 kernels per layer)

| # | kernel | fuses |
|---|---|---|
| 1 | `hc_pre` | previous HC_COMBINE + rms of 4 streams + w_norm + q8_1 quantise of xn |
| 2 | `gemv_di` | W_di (Q8_0) · xn, ÷4, silu → lo (f32), inj |
| 3 | `gemv_up_mix` | W_up · lo (f32 activations, K=256) + σ-gate + stream mean → x + q8_1 |
| 4 | `gemv` | GDN qkvz + beta/alpha (or QSA q/k/v/indexer) |
| 5 | `gdn_core` | conv + silu + l2 + recurrence + gated norm + q8_1 (one block per v-head) |
| 5' | `qsa_prep`, `qsa_index`, `qsa_attn` | norms + rope + KV write + pooling; scores + top-k; flash-decode + gate + q8_1 |
| 6 | `gemv` | ssm_out / attn_output |
| 7–9 | `hc_pre`, `gemv_di`, `gemv_up_mix` | FFN mixer |
| 10 | `router` | F32 GEMV + softmax + top-8 + shared gate |
| 11 | `moe_gate_up` | 8 experts + shared, gate and up rows together, silu·mul, q8_1 |
| 12 | `moe_down` | 8 experts + shared, weighted sum in-block |

The step reads the position and token from device memory, so the graph is captured once and replayed.
The CPU stays in the loop only for the PLE rows (host table) and for streaming the token out.
