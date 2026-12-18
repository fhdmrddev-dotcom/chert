"""Compare two --nll files position by position: argmax agreement and log-prob differences."""
import sys

import numpy as np


def load(p):
    a = np.fromfile(p, dtype=np.float32).reshape(-1, 3)
    return a[:, 0], a[:, 1].view(np.int32), a[:, 2]


def main(pa, pb):
    la, aa, ma = load(pa)
    lb, ab, mb = load(pb)
    n = min(len(la), len(lb))
    la, aa, ma, lb, ab, mb = la[:n], aa[:n], ma[:n], lb[:n], ab[:n], mb[:n]
    agree = (aa == ab).mean() * 100
    d = np.abs(la - lb)
    # disagreements where the first run was confident (p(argmax) > 0.5): not near-ties
    conf = (np.exp(ma) > 0.5) & (aa != ab)
    print(f"{n} positions: NLL {-la.mean():.5f} vs {-lb.mean():.5f} (diff {(-lb.mean()) - (-la.mean()):+.5f}); "
          f"argmax agree {agree:.2f}%, confident flips {conf.sum()}; |d log p(next)| mean {d.mean():.4f} "
          f"p99 {np.percentile(d, 99):.4f} max {d.max():.3f}")
    for q in (4, 2):  # the same over the last quarter / half (the long-context part)
        s = n - n // q
        print(f"  last 1/{q}: NLL diff {(-lb[s:].mean()) - (-la[s:].mean()):+.5f}, argmax agree {(aa[s:] == ab[s:]).mean() * 100:.2f}%")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
