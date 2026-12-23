"""Sequential baselines on the testbed logs, leave-one-simulation-out, strict scoring.
  python src\\run_real_baselines.py "F:\\path\\to\\ait_extracted" """
import itertools, json, os, sys
import numpy as np, pandas as pd
from baselines import GRIDS, evaluate
from experiments import RES

FOLDS = ["santos", "rm", "fox", "harrison"]


def load(name):
    z = np.load(os.path.join(sys.argv[1], f"{name}_intranet.npz"), allow_pickle=False)
    return z["T"], z["K"], z["F"], [tuple(e) for e in json.loads(str(z["episodes"]))]


data = {f: load(f) for f in FOLDS}
rows = []
for held in FOLDS:
    for m, (cls, g1, g2) in GRIDS.items():
        best = None
        for a, b in itertools.product(g1, g2):
            rs = [evaluate(cls(a, b), data[f], True) for f in FOLDS if f != held]
            key = (round(float(np.mean([r["f1"] for r in rs])), 3), -float(np.mean([r["mean_delay"] for r in rs if r["tp"]] or [1e9])))
            if best is None or key > best[0]:
                best = (key, a, b)
        r = evaluate(cls(best[1], best[2]), data[held], True)
        r.update(fold=held, method=m, a=best[1], b=best[2])
        rows.append(r)
        print("done", held, m, best[1], best[2], flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "real_baselines.csv"), index=False)
print(df[["fold", "method", "a", "b", "tp", "fn", "fp", "fp_outside", "mean_delay"]].to_string(index=False))
