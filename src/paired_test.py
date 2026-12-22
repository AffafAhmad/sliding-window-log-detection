"""Paired hybrid-minus-fixed-count F1 on the 30 test seeds (ratio rule).
  python src\\paired_test.py      (reads results/test_results.csv)"""
import os, numpy as np, pandas as pd
d = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "test_results.csv"))
rng = np.random.default_rng(0)
for sc in ("bursty", "extreme", "masked"):
    g = d[(d.scenario == sc) & (d.rule == "ratio")].pivot(index="seed", columns="policy", values="f1")
    q = (g["hybrid-adaptive"] - g["fixed-count"]).values
    boot = rng.choice(q, (20000, len(q))).mean(1)
    flips = rng.choice([-1, 1], (200000, len(q)))
    p = (np.abs((flips * q).mean(1)) >= abs(q.mean()) - 1e-12).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{sc}: diff={q.mean():+.3f} sd={q.std(ddof=1):.3f} CI=[{lo:+.3f},{hi:+.3f}] p={p:.3f} "
          f"W/T/L={(q>0).sum()}/{(q==0).sum()}/{(q<0).sum()}")
