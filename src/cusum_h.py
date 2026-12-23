"""Fairness check: CUSUM's h grid stopped at 12 (its chosen value), while TRW could use a much higher
threshold. Retune CUSUM with h up to 40 on the varied-benign streams (same protocol). -> results/cusum_h_<sc>.csv"""
import itertools, os, sys
import numpy as np, pandas as pd
from experiments import RES, TEST_SEEDS
from baselines import Cusum, evaluate
from extra import stream

sc = sys.argv[1]
grid = list(itertools.product([0.05, 0.1, 0.2], [8, 12, 20, 28, 40]))
dev = [stream(sc, s, q, True) for s in range(100, 105) for q in (0, 3, 9)]
def key(g):
    rs = [evaluate(Cusum(*g), s, True) for s in dev]
    d = [r["mean_delay"] for r in rs if r["tp"]]
    return (round(float(np.mean([r["f1"] for r in rs])), 3), -float(np.mean(d)) if d else -1e9)
k, h = max(grid, key=key)
stream.cache_clear()
rows = []
for seed in TEST_SEEDS:
    for q in (0, 9):
        r = evaluate(Cusum(k, h), stream(sc, seed, q, True), True)
        rows.append(dict(scenario=sc, k=k, h=h, q=q, seed=seed, f1=r["f1"], recall=r["recall"], fp=r["fp"]))
    stream.cache_clear()
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, f"cusum_h_{sc}.csv"), index=False)
print(sc, "k", k, "h", h); print(df.groupby("q")[["f1", "recall", "fp"]].mean().round(3).to_string(), flush=True)
