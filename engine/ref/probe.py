"""Compare the Chert layer-0 probe (first token) with ref.py intermediates."""
import sys

import numpy as np


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)


def main(npz, probe):
    r = np.load(npz)
    p = np.fromfile(probe, dtype=np.float32)
    t = 0
    x_attn = p[0:2048]
    raw = p[2048:2048 + 260]
    y = p[2560:2560 + 2048]
    res_mid = p[4608:4608 + 8192]
    x_ffn = p[12800:12800 + 2048]
    raw_f = p[14848:14848 + 260]
    rl = p[15360:15360 + 257]
    mw = p[15872:15872 + 9]
    ids = p[15888:15888 + 8].view(np.int32)
    moe = p[15904:15904 + 9 * 2048].reshape(9, 2048)
    qkvz = p[34336:34336 + 12288]
    ba = p[46624:46624 + 64]
    go = p[46688:46688 + 4096]
    print("attn mix x      ", rel(x_attn, r["l0_attn_x"][t]))
    print("attn inj        ", raw[256:260] / 4, r["l0_attn_inj"][t])
    print("qkvz            ", rel(qkvz, r["l0_qkvz"][t]))
    print("beta            ", rel(1 / (1 + np.exp(-ba[:32])), r["l0_beta"][t]))
    print("gdn out (normed)", rel(go, r["l0_gdn_o"][t].ravel()))
    print("attn y          ", rel(y, r["l0_attn_y"][t]))
    print("res mid         ", rel(res_mid, r["l0_res_mid"][t].ravel()))
    print("ffn x           ", rel(x_ffn, r["l0_ffn_x"][t]))
    print("ffn inj         ", raw_f[256:260] / 4, r["l0_ffn_inj"][t])
    print("router          ", rel(rl[:256], r["l0_router"][t]))
    print("ids  engine", ids, " ref", r["l0_sel"][t])
    print("w    engine", np.round(mw, 4), " ref", np.round(r["l0_selw"][t], 4))
    y_moe = (mw[:8, None] * moe[:8]).sum(0) + mw[8] * moe[8]
    print("moe y           ", rel(y_moe, r["l0_moe"][t]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
