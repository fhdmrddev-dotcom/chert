"""Compare a chert --dump file with a ref.py npz: per-layer residual error and top-1 tokens."""
import sys

import numpy as np

L, V = 40, 248320


def main(npz, binf):
    r = np.load(npz)
    T = len(r["tokens"])
    raw = np.fromfile(binf, dtype=np.float32)
    per = L * 8192 + V
    n = raw.size // per
    raw = raw[: n * per].reshape(n, per)
    eres = raw[:, : L * 8192].reshape(n, L, 4, 2048)
    elog = raw[:, L * 8192:]
    rres = r["layer_res"]  # [L, T, 4, 2048]
    print(f"steps in dump: {n}, ref tokens: {T}")
    for il in range(L):
        errs = []
        for t in range(min(n, T)):
            a, b = eres[t, il].ravel(), rres[il, t].ravel()
            errs.append(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
        if il < 6 or il % 4 == 3 or il == L - 1 or max(errs) > 0.05:
            print(f"layer {il:2d}: rel err max {max(errs):.4f}  mean {np.mean(errs):.4f}  first {errs[0]:.4f}")
    rtop = r["top10"][:, 0]
    match = 0
    for t in range(min(n, T)):
        et = int(np.argmax(elog[t]))
        rl = r["logits_last"] if t == T - 1 else None
        ok = et == rtop[t]
        match += ok
        extra = ""
        if rl is not None:
            extra = f"  logit corr {np.corrcoef(elog[t], rl)[0, 1]:.5f}"
        print(f"pos {t:3d}: engine {et:6d}  ref {rtop[t]:6d} {'OK' if ok else '--'}{extra}")
    print(f"top-1 match {match}/{min(n, T)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
