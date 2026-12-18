"""NumPy reference forward pass for Qwen4-35B-A3B (qwen4exp), following ARCH.md.

Processes one sequence of token ids at positions 0..T-1 in a batch (weights dequantised once), and
saves intermediates for checking the CUDA engine:  python ref.py --ids 1,2,3 --out ref.npz

Slow (minutes) but independent of llama.cpp's kernels: weights come from gguf-py's dequantisers.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ref", "llama.cpp", "gguf-py"))
from gguf import GGUFReader, dequantize  # noqa: E402

# the same files as the engine's --model and --ple
GGUF1 = os.environ.get("CHERT_MODEL", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
GGUF2 = os.environ.get("CHERT_PLE", "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")

E = 2048
HC = 4
EPS = 1e-6


def rms(x, eps=EPS):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sig(x)


def rope_neox(x, pos, n_rot=64, base=1e7):
    """x [..., T?, d]: rotate dims 0..n_rot-1 in NeoX pairs (i, i + n_rot/2). pos broadcast on axis -2."""
    half = n_rot // 2
    inv = base ** (-np.arange(half, dtype=np.float64) * 2.0 / n_rot)
    ang = np.asarray(pos, dtype=np.float64)[..., None] * inv  # [..., half]
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    out = x.copy()
    x1 = x[..., :half]
    x2 = x[..., half:n_rot]
    out[..., :half] = x1 * c - x2 * s
    out[..., half:n_rot] = x2 * c + x1 * s
    return out


class Weights:
    def __init__(self):
        t0 = time.time()
        self.r1 = GGUFReader(GGUF1)
        self.r2 = GGUFReader(GGUF2)
        self.t = {t.name: t for t in self.r1.tensors}
        self.t.update({t.name: t for t in self.r2.tensors})
        f = self.r1.fields
        self.ple_mult = [int(x) for x in f["qwen4exp.ple.layer_multipliers"].contents()]
        self.ple_off = [int(x) for x in f["qwen4exp.ple.head_offsets"].contents()]
        self.ple_vocab = [int(x) for x in f["qwen4exp.ple.head_vocab_sizes"].contents()]
        self.cache = {}
        print(f"[ref] opened gguf in {time.time() - t0:.1f}s", flush=True)

    def has(self, name):
        return name in self.t

    def get(self, name):
        if name not in self.cache:
            t = self.t[name]
            self.cache[name] = dequantize(t.data, t.tensor_type).astype(np.float32)
        return self.cache[name]

    def rows(self, name, idx):
        t = self.t[name]
        return dequantize(t.data[np.asarray(idx)], t.tensor_type).astype(np.float32)

    def expert(self, name, e):
        t = self.t[name]
        return dequantize(t.data[e], t.tensor_type).astype(np.float32)

    def drop(self, prefix):
        for k in [k for k in self.cache if k.startswith(prefix)]:
            del self.cache[k]


class Ref:
    def __init__(self, w, topk_cells=2048, save_layers=True):
        self.w = w
        self.topk_cells = topk_cells
        self.save = {}
        self.save_layers = save_layers

    # ---------------------------------------------------------------- pieces
    def hc_mix(self, res, wn, wdi=None, wup=None, wdown=None):
        T = res.shape[0]
        xn = rms(res) * wn.reshape(HC, E)  # [T,4,E]
        xf = xn.reshape(T, HC * E)
        if wdi is not None:
            t = (xf @ wdi.T) / HC
            lo, inj = silu(t[:, :256]), t[:, 256:260]
        else:
            lo, inj = silu((xf @ wdown.T) / HC), None
        g = lo @ wup.T
        x = (xn * sig(g.reshape(T, HC, E))).mean(axis=1)
        return x.astype(np.float32), inj

    @staticmethod
    def combine(res, y, inj):
        return res + 2.0 * sig(inj)[:, :, None] * y[:, None, :]

    def ple(self, il, res, toks):
        w = self.w
        T = len(toks)
        eos = 248044
        rows = np.zeros((T, 16), dtype=np.int64)
        M = (1 << 64) - 1
        for i in range(T):
            ctx = [toks[i]]
            cut = False
            for s in (1, 2):
                tt = toks[i - s] if i - s >= 0 else -1
                cut = cut or tt < 0 or tt == eos
                ctx.append(eos if cut else tt)
            mix = (ctx[0] * w.ple_mult[0]) & M
            for n in (2, 3):
                mix = mix ^ ((ctx[n - 1] * w.ple_mult[n - 1]) & M)
                base = (n - 2) * 8
                for g in range(8):
                    h = base + g
                    rows[i, h] = mix % w.ple_vocab[h] + w.ple_off[h]
        emb = w.rows("per_layer_token_embd.weight", rows.reshape(-1)).reshape(T, 16 * 128)
        key = emb @ w.get(f"blk.{il}.ple_key.weight").T          # [T, 8192]
        value = emb @ w.get(f"blk.{il}.ple_value.weight").T      # [T, 2048]
        kn = rms(key.reshape(T, HC, E)) * w.get(f"blk.{il}.ple_norm_key.weight").reshape(HC, E)
        qn = rms(res) * w.get(f"blk.{il}.ple_norm_query.weight").reshape(HC, E)
        s = (kn * qn).sum(-1) / np.sqrt(E)                       # [T,4]
        gate = sig(np.sign(s) * np.sqrt(np.clip(np.abs(s), 1e-6, None)))
        gv = value[:, None, :] * gate[:, :, None]                # [T,4,E]
        nv = (rms(gv) * w.get(f"blk.{il}.ple_norm_conv.weight").reshape(HC, E)).reshape(T, HC * E)
        cw = w.get(f"blk.{il}.ple_conv1d.weight")                # [8192, 4]
        conv = np.zeros_like(nv)
        for k in range(4):
            sh = (3 - k) * 3
            if sh == 0:
                conv += cw[:, k] * nv
            elif sh < T:
                conv[sh:] += cw[:, k] * nv[:-sh]
        conv = silu(conv)
        self.save["ple_rows"] = rows
        self.save["ple_gate"] = gate
        return res + gv + conv.reshape(T, HC, E)

    def gdn(self, il, x):
        w = self.w
        T = x.shape[0]
        qkvz = x @ w.get(f"blk.{il}.attn_qkv_gate.weight").T     # [T, 12288]
        ba = x @ w.get(f"blk.{il}.ssm_beta_alpha.weight").T      # [T, 64]
        beta = sig(ba[:, :32])
        g = np.logaddexp(0, ba[:, 32:] + w.get(f"blk.{il}.ssm_dt.bias")) * w.get(f"blk.{il}.ssm_a")
        u = qkvz[:, :8192]
        cw = w.get(f"blk.{il}.ssm_conv1d.weight")                # [8192, 4]
        up = np.concatenate([np.zeros((3, 8192), np.float32), u], 0)
        c = sum(cw[:, k] * up[k:k + T] for k in range(4))
        a = silu(c)
        q = a[:, :2048].reshape(T, 16, 128)
        k = a[:, 2048:4096].reshape(T, 16, 128)
        v = a[:, 4096:8192].reshape(T, 32, 128)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + EPS)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + EPS)
        kh = np.arange(32) % 16
        S = np.zeros((32, 128, 128), np.float32)  # [h, i, j]
        o = np.zeros((T, 32, 128), np.float32)
        for t in range(T):
            K = k[t][kh]
            Q = q[t][kh]
            S *= np.exp(g[t])[:, None, None]
            sk = np.einsum("hij,hi->hj", S, K)
            d = (v[t] - sk) * beta[t][:, None]
            S += K[:, :, None] * d[:, None, :]
            o[t] = np.einsum("hij,hi->hj", S, Q) / np.sqrt(128.0)
        z = qkvz[:, 8192:].reshape(T, 32, 128)
        o = rms(o) * w.get(f"blk.{il}.ssm_norm.weight") * sig(z)
        y = o.reshape(T, 4096) @ w.get(f"blk.{il}.ssm_out.weight").T
        if il == 0:
            self.save.update(l0_qkvz=qkvz, l0_beta=beta, l0_g=g, l0_gdn_o=o, l0_state=S)
        return y.astype(np.float32)

    def qsa(self, il, x):
        w = self.w
        T = x.shape[0]
        pos = np.arange(T)
        Qf = (x @ w.get(f"blk.{il}.attn_q.weight").T).reshape(T, 16, 512)
        q, gate = Qf[:, :, :256], Qf[:, :, 256:]
        K = (x @ w.get(f"blk.{il}.attn_k.weight").T).reshape(T, 2, 256)
        V = (x @ w.get(f"blk.{il}.attn_v.weight").T).reshape(T, 2, 256)
        q = rope_neox(rms(q) * w.get(f"blk.{il}.attn_q_norm.weight"), pos[:, None])
        K = rope_neox(rms(K) * w.get(f"blk.{il}.attn_k_norm.weight"), pos[:, None])
        # indexer
        kraw = x @ w.get(f"blk.{il}.indexer.k_proj.weight").T                       # [T,128]
        iq = (x @ w.get(f"blk.{il}.indexer.q_proj.weight").T).reshape(T, 4, 128)
        iq = rope_neox(rms(iq) * w.get(f"blk.{il}.indexer.q_norm.weight"), pos[:, None])
        npool = T // 4
        kp = np.zeros((npool, 128), np.float32)
        for j in range(npool):
            m = kraw[4 * j:4 * j + 4].mean(0)
            kp[j] = rope_neox(rms(m) * w.get(f"blk.{il}.indexer.k_norm.weight"), np.array(4 * j))
        top_pools = self.topk_cells // 4
        o = np.zeros((T, 16, 256), np.float32)
        nsel = []
        for t in range(T):
            nv = (t + 1) // 4
            ntail = (t + 1) % 4
            tail = list(range(t - ntail + 1, t + 1))
            if nv > top_pools:
                sc = np.maximum(iq[t] @ kp[:nv].T, 0).sum(0) / np.sqrt(128.0)
                pools = np.argpartition(-sc, top_pools - 1)[:top_pools]
                cells = np.concatenate([(4 * pools[:, None] + np.arange(4)).reshape(-1), np.array(tail, dtype=np.int64)])
            else:
                cells = np.arange(t + 1)
            nsel.append(len(cells))
            for h in range(16):
                gkv = h // 8
                s = (K[cells, gkv] @ q[t, h]) / 16.0
                s = np.exp(s - s.max())
                s /= s.sum()
                o[t, h] = s @ V[cells, gkv]
        o = o * sig(gate)
        y = o.reshape(T, 4096) @ w.get(f"blk.{il}.attn_output.weight").T
        if il == 3:
            self.save.update(l3_q=q, l3_k=K, l3_v=V, l3_attn=o, l3_nsel=np.array(nsel))
        return y.astype(np.float32)

    def moe(self, il, x):
        w = self.w
        T = x.shape[0]
        r = x @ w.get(f"blk.{il}.ffn_gate_inp.weight").T            # [T,256]
        p = np.exp(r - r.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        sel = np.argsort(-p, axis=-1, kind="stable")[:, :8]
        ws = np.take_along_axis(p, sel, -1)
        ws = ws / np.maximum(ws.sum(-1, keepdims=True), 6.103515625e-5)
        y = np.zeros((T, E), np.float32)
        for e in np.unique(sel):
            tk, slot = np.nonzero(sel == e)
            xg = x[tk]
            g = xg @ w.expert(f"blk.{il}.ffn_gate_exps.weight", e).T
            u = xg @ w.expert(f"blk.{il}.ffn_up_exps.weight", e).T
            d = (silu(g) * u) @ w.expert(f"blk.{il}.ffn_down_exps.weight", e).T
            y[tk] += ws[tk, slot][:, None] * d
        sg = sig(x @ w.get(f"blk.{il}.ffn_gate_inp_shexp.weight"))
        sh = (silu(x @ w.get(f"blk.{il}.ffn_gate_shexp.weight").T) * (x @ w.get(f"blk.{il}.ffn_up_shexp.weight").T)) \
            @ w.get(f"blk.{il}.ffn_down_shexp.weight").T
        y += sg[:, None] * sh
        if il == 0:
            self.save.update(l0_router=r, l0_sel=sel, l0_selw=ws, l0_moe=y)
        return y

    # ---------------------------------------------------------------- forward
    def forward(self, toks, n_layers=40):
        w = self.w
        T = len(toks)
        t0 = time.time()
        e = w.rows("token_embd.weight", np.asarray(toks))
        res = np.repeat(e[:, None, :], HC, axis=1).astype(np.float32)
        layer_res = []
        for il in range(n_layers):
            if il == 1:
                res = self.ple(il, res, toks)
                self.save["l1_after_ple"] = res.copy()
            x, inj = self.hc_mix(res, w.get(f"blk.{il}.hc_attn_norm.weight"),
                                 wdi=w.get(f"blk.{il}.hc_attn_down_inject.weight"), wup=w.get(f"blk.{il}.hc_attn_up.weight"))
            if il == 0:
                self.save.update(l0_attn_x=x, l0_attn_inj=inj)
            y = self.gdn(il, x) if il % 4 != 3 else self.qsa(il, x)
            res = self.combine(res, y, inj)
            if il == 0:
                self.save.update(l0_attn_y=y, l0_res_mid=res.copy())
            x, inj = self.hc_mix(res, w.get(f"blk.{il}.hc_ffn_norm.weight"),
                                 wdi=w.get(f"blk.{il}.hc_ffn_down_inject.weight"), wup=w.get(f"blk.{il}.hc_ffn_up.weight"))
            if il == 0:
                self.save.update(l0_ffn_x=x, l0_ffn_inj=inj)
            y = self.moe(il, x)
            res = self.combine(res, y, inj)
            layer_res.append(res.copy())
            w.drop(f"blk.{il}.")
            print(f"[ref] layer {il:2d} done  t={time.time() - t0:6.1f}s  |res|={np.abs(res).mean():.4f}", flush=True)
        self.save["layer_res"] = np.stack(layer_res)  # [L, T, 4, E]
        x, _ = self.hc_mix(res, w.get("output_hc_norm.weight"), wdown=w.get("output_hc_down.weight"),
                           wup=w.get("output_hc_up.weight"))
        self.save["final_x"] = x
        # output head in chunks
        t = w.t["output.weight"]
        n = t.data.shape[0]
        logits = np.zeros((T, n), np.float32)
        for a in range(0, n, 16384):
            W = dequantize(t.data[a:a + 16384], t.tensor_type).astype(np.float32)
            logits[:, a:a + 16384] = x @ W.T
        print(f"[ref] logits done t={time.time() - t0:.1f}s", flush=True)
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", help="comma-separated token ids")
    ap.add_argument("--text", help="text to tokenise (qtok)")
    ap.add_argument("--out", default="ref.npz")
    ap.add_argument("--topk-cells", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=40)
    a = ap.parse_args()
    if a.ids:
        toks = [int(x) for x in a.ids.split(",")]
    else:
        from qtok import Tokenizer
        toks = Tokenizer().encode(a.text)
    print("[ref] tokens", toks, flush=True)
    w = Weights()
    R = Ref(w, topk_cells=a.topk_cells)
    logits = R.forward(toks, n_layers=a.layers)
    top = np.argsort(-logits, -1)[:, :10]
    R.save.update(tokens=np.array(toks), logits_last=logits[-1], top10=top,
                  top10_val=np.take_along_axis(logits, top, -1))
    np.savez_compressed(a.out, **R.save)
    try:
        from qtok import Tokenizer
        tk = Tokenizer()
        for i in range(len(toks)):
            print(f"  pos {i:3d} tok {toks[i]:6d} -> top1 {top[i, 0]:6d} {tk.decode([int(top[i, 0])])!r}")
    except Exception as ex:  # tokenizer files optional
        print("[ref] (no decode)", ex)
    print("[ref] saved", a.out)


if __name__ == "__main__":
    main()
