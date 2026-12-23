"""Two extra studies in one run (resumable).
  orig : Threshold Random Walk (TRW, Jung et al. 2004) on the original streams
  vary : every detector when each benign key has its OWN failure probability, drawn from
         Beta(0.3, 14.7) (mean 0.02), instead of 2% for all but five keys at 10%
  python src\\extra.py            -> results/extra.csv
  python src\\extra.py --quick    two-minute smoke test (meaningless numbers)"""
import itertools, os, sys
from functools import lru_cache
from math import log
from multiprocessing import Pool
import numpy as np, pandas as pd
from experiments import RES, TEST_SEEDS, POLICIES, RULES, get_streams
from baselines import Base, evaluate
from robustness import transform
from synth import SCENARIOS
from retune import METHODS, SEQ, build

QUICK = "--quick" in sys.argv
TEST = [0, 1] if QUICK else list(TEST_SEEDS)
SC = ["stable"] if QUICK else list(SCENARIOS)
PARTS = os.path.join(RES, "extra_quick" if QUICK else "extra_parts")
P0, ETA0 = 0.03, 0.01                       # benign failure probability and lower threshold (fixed)
TRW_P1 = [0.05, 0.1, 0.2, 0.5, 0.8]         # assumed attacker failure probability (tuned)
TRW_ETA1 = [10, 99, 1e3, 1e4, 1e6]          # upper threshold (tuned)


class TRW(Base):
    """Sequential likelihood-ratio test on outcomes. Adapted for continuous monitoring: a key that is
    accepted as benign restarts at ratio 1; all events are used (the logs have no destination field)."""
    def __init__(self, p1, eta1):
        super().__init__()
        self.up, self.down = log(p1 / P0), log((1 - p1) / (1 - P0))
        self.hi, self.lo = log(eta1), log(ETA0)

    def process(self, t, key, f):
        v = self.s.get(key, 0.0) + (self.up if f else self.down)
        if v <= self.lo:
            v = 0.0; self.alerted.discard(key)
        self.s[key] = v
        if f and v >= self.hi and key not in self.alerted:
            self.alerted.add(key); self.alerts.append((t, key))


def make(method, a, b):
    return TRW(a, b) if method == "trw" else build(method, a, b)


@lru_cache(maxsize=None)
def stream(sc, seed, q, vary):
    T, K, F, ep = get_streams(sc, [seed])[0]
    if vary:
        rng = np.random.default_rng(seed + 9000)
        benign = ~np.isin(K, [e[0] for e in ep])
        prob = rng.beta(0.3, 14.7, int(K.max()) + 1)
        F = F.copy()
        F[benign] = rng.random(int(benign.sum())) < prob[K[benign]]
    s = (T, K, F, ep)
    return s if q == 0 else transform(s, f"dilute-{q}", seed)


def tune(sc, method, dev, qs, vary):
    if method == "trw":
        g1, g2 = TRW_P1, TRW_ETA1
    elif method in SEQ:
        g1, g2 = SEQ[method]
    else:
        policy, rule = method.split("|")
        g1, g2 = POLICIES[policy], RULES[rule]
    if QUICK:
        g1, g2, dev = g1[1:3], g2[1:3], dev[:1]
    best = None
    for a, b in itertools.product(g1, g2):
        rs = [evaluate(make(method, a, b), stream(sc, s, q, vary), True) for s in dev for q in qs]
        delays = [r["mean_delay"] for r in rs if r["tp"]]
        key = (round(float(np.mean([r["f1"] for r in rs])), 3), -float(np.mean(delays)) if delays else -1e9)
        if best is None or key > best[0]:
            best = (key, a, b)
    stream.cache_clear()
    return best[1], best[2]


def task(job):
    sc, method, old = job
    path = os.path.join(PARTS, f"{sc}_{method.replace('|', '_')}.csv")
    if os.path.exists(path):
        return path
    runs = []                                           # (study, setting, a, b, vary, q values)
    if method == "trw":
        a, b = tune(sc, method, [100, 101], (0,), False)
        runs.append(("orig", "tuned_plain", a, b, False, (0, 1, 3, 9)))
        old = tune(sc, method, list(range(100, 110)), (0, 3, 9), False)
        runs.append(("orig", "retuned", *old, False, (0, 1, 3, 9)))
    runs.append(("vary", "transferred", *old, True, (0, 9)))
    a, b = tune(sc, method, list(range(100, 105)), (0, 3, 9), True)
    runs.append(("vary", "retuned", a, b, True, (0, 9)))
    rows = []
    for seed in TEST:
        for study, setting, a, b, vary, qs in runs:
            for q in qs:
                r = evaluate(make(method, a, b), stream(sc, seed, q, vary), True)
                rows.append(dict(study=study, setting=setting, scenario=sc, method=method, a=a, b=b, q=q,
                                 seed=seed, f1=r["f1"], recall=r["recall"], fp=r["fp"], mean_delay=r["mean_delay"]))
        stream.cache_clear()
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    prev = pd.read_csv(os.path.join(RES, "retune_params.csv"))     # written by retune.py
    old = {(r.scenario, r.method): (r.a, r.b) for r in prev.itertuples()}
    def fix(method, ab):                                            # CSV turns integers into floats
        a, b = ab
        if method in ("cusum", "ewma", "decay"):
            return float(a), float(b)
        a = int(a)
        return a, (float(b))
    jobs = [(sc, m, None if m == "trw" else fix(m, old[(sc, m)])) for sc in SC for m in ["trw"] + METHODS]
    workers = max(1, min(4, (os.cpu_count() or 2) // 2))
    print(f"{len(jobs)} jobs on {workers} processes", flush=True)
    paths = []
    with Pool(workers) as pool:
        for i, p in enumerate(pool.imap_unordered(task, jobs), 1):
            paths.append(p)
            print(f"[{i}/{len(jobs)}] {os.path.basename(p)}", flush=True)
    df = pd.concat([pd.read_csv(p) for p in paths])
    out = os.path.join(PARTS if QUICK else RES, "extra.csv")
    df.to_csv(out, index=False)
    print(df.groupby(["study", "setting", "method", "q"]).f1.mean().unstack("q").round(3).to_string())
    print("\nSaved", out)
