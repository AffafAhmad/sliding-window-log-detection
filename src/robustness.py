"""Harder attackers, with every method kept at its tuned setting (no re-tuning).
  dilute-q : each attack also sends q successful events per failure on the same key
  shared   : attacks come from ordinary benign keys (ranks 10..39) that keep their normal traffic
  python robustness.py <scenario>   -> results/robust_<scenario>.csv
  python robustness.py report"""
import json, os, sys, zlib
import numpy as np, pandas as pd
from experiments import RES, TEST_SEEDS, get_streams, make_det
from baselines import GRIDS, evaluate
from synth import SCENARIOS

CASES = ["plain", "dilute-1", "dilute-3", "dilute-9", "shared"]
WINDOWS = [(p, r) for p in ("fixed-count", "fixed-time", "hybrid-adaptive") for r in ("abs", "ratio")]


def transform(stream, case, seed):
    T, K, F, ep = stream
    if case.startswith("dilute"):
        q = int(case.split("-")[1])
        rng = np.random.default_rng(seed + 555 + q)
        ts, ks, fs = [T], [K], [F]
        for key, s, e, _ in ep:
            m = q * int((K == key).sum())
            ts.append(rng.uniform(s, e, m)); ks.append(np.full(m, key)); fs.append(np.zeros(m, dtype=bool))
        T, K, F = np.concatenate(ts), np.concatenate(ks), np.concatenate(fs)
        o = np.argsort(T, kind="stable")
        return T[o], K[o], F[o], ep
    if case == "shared":
        K = K.copy(); new = []
        for i, (key, s, e, cls) in enumerate(ep):
            K[K == key] = 10 + i
            new.append((10 + i, s, e, cls))
        return T, K, F, new
    return stream


def run(sc):
    dev = json.load(open(os.path.join(RES, f"dev_{sc}.json")))
    base = json.load(open(os.path.join(RES, f"base_{sc}.json")))
    path = os.path.join(RES, f"robust_{sc}.csv")
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {r["seed"] for r in rows}
    for seed in TEST_SEEDS:
        if seed in done:
            continue
        stream = get_streams(sc, [seed])[0]
        for case in CASES:
            s = transform(stream, case, seed)
            dets = [(f"{p}|{r}", make_det(p, dev[f"{p}|{r}"]["wp"], r, dev[f"{p}|{r}"]["rp"])) for p, r in WINDOWS]
            dets += [(n, GRIDS[n][0](c["a"], c["b"])) for n, c in base.items()]
            for name, d in dets:
                res = evaluate(d, s, strict=True)
                rows.append(dict(scenario=sc, case=case, method=name, seed=seed, f1=res["f1"],
                                 recall=res["recall"], fp=res["fp"], mean_delay=res["mean_delay"]))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(sc, "seed", seed, flush=True)


def report():
    df = pd.concat([pd.read_csv(os.path.join(RES, f"robust_{sc}.csv")) for sc in SCENARIOS])
    for col in ("f1", "recall", "fp"):
        print(f"\n=== {col}")
        print(df.pivot_table(index=["scenario", "method"], columns="case", values=col)[CASES].round(3).to_string())


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[1])
