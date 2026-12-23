"""Does a lower CUSUM reference value k resist dilution? h is tuned on the plain dev streams
for each fixed k; then all 30 test seeds are run plain and diluted. -> results/cusum_k.csv"""
import os
import numpy as np, pandas as pd
from experiments import RES, DEV_SEEDS, TEST_SEEDS, get_streams
from baselines import Cusum, GRIDS, evaluate
from robustness import transform
from synth import SCENARIOS

rows = []
for sc in SCENARIOS:
    dev = get_streams(sc, DEV_SEEDS)
    best = {}
    for k in (0.05, 0.1, 0.2, 0.3, 0.5):
        score = lambda h: (round(float(np.mean([evaluate(Cusum(k, h), s)["f1"] for s in dev])), 3), -h)
        best[k] = max(GRIDS["cusum"][2], key=score)
    for seed in TEST_SEEDS:
        stream = get_streams(sc, [seed])[0]
        for case in ("plain", "dilute-3", "dilute-9"):
            s = transform(stream, case, seed)
            for k, h in best.items():
                r = evaluate(Cusum(k, h), s, strict=True)
                rows.append(dict(scenario=sc, k=k, h=h, case=case, seed=seed, f1=r["f1"], recall=r["recall"], fp=r["fp"]))
    print("done", sc, flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "cusum_k.csv"), index=False)
print(df.groupby(["scenario", "k", "h", "case"])[["f1", "fp"]].mean().round(3).to_string())
