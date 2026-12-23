"""The retuned CUSUM (k=0.05) beyond its tolerance q* = 1/k - 1 = 19. -> results/beyond_<sc>.csv
  python beyond.py <scenario>"""
import os, sys
import pandas as pd
from experiments import RES, TEST_SEEDS, get_streams
from baselines import Cusum, evaluate
from robustness import transform

H = {"stable": 5, "bursty": 8, "extreme": 12, "masked": 8}   # chosen by retune.py
sc = sys.argv[1]
rows = []
for seed in TEST_SEEDS:
    st = get_streams(sc, [seed])[0]
    for q in (9, 14, 19, 29, 49):
        r = evaluate(Cusum(0.05, H[sc]), transform(st, f"dilute-{q}", seed), True)
        rows.append(dict(scenario=sc, q=q, seed=seed, f1=r["f1"], recall=r["recall"], fp=r["fp"]))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, f"beyond_{sc}.csv"), index=False)
print(sc); print(df.groupby("q")[["f1", "recall", "fp"]].mean().round(3).to_string())
