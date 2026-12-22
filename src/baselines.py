"""Established per-key streaming baselines (no shared window), tuned with the same protocol.
  CUSUM : S = max(0, S + x - k) over the key's failure indicators x; alert if S >= h
  EWMA  : p = (1-l)p + l*x  (start p0=0.03); alert if p >= L and the key has >= 5 recent failures
  decay : c = c*exp(-dt/tau) + x  (leaky-bucket failure counter); alert if c >= theta
All are O(1) per event and keep O(number of keys) state.

  python baselines.py calibrate <scenario>     -> results/base_<scenario>.json
  python baselines.py test                     -> results/baselines.csv"""
import itertools, json, os, sys
from math import exp
import numpy as np, pandas as pd
from experiments import RES, DEV_SEEDS, TEST_SEEDS, get_streams
from synth import SCENARIOS
from evaluate import run_detector, score


class Base:
    n_resizes = max_expire_burst = 0

    def __init__(self):
        self.s, self.alerted, self.alerts = {}, set(), []

    @property
    def max_keys(self):
        return len(self.s)
    max_retained = max_keys          # state = one record per key, no events kept


class Cusum(Base):
    def __init__(self, k, h):
        super().__init__(); self.k, self.h = k, h

    def process(self, t, key, f):
        v = self.s.get(key, 0.0) + (1.0 if f else 0.0) - self.k
        if v <= 0.0:
            v = 0.0; self.alerted.discard(key)
        self.s[key] = v
        if f and v >= self.h and key not in self.alerted:
            self.alerted.add(key); self.alerts.append((t, key))


class Ewma(Base):
    """'Recent failures' = a count that resets when p falls back below L/2."""
    def __init__(self, lam, L):
        super().__init__(); self.lam, self.L = lam, L

    def process(self, t, key, f):
        p, n = self.s.get(key, (0.03, 0))
        p += self.lam * ((1.0 if f else 0.0) - p)
        if p < self.L / 2:
            n = 0; self.alerted.discard(key)
        n += 1 if f else 0
        self.s[key] = (p, n)
        if f and p >= self.L and n >= 5 and key not in self.alerted:
            self.alerted.add(key); self.alerts.append((t, key))


class Decay(Base):
    def __init__(self, tau, theta):
        super().__init__(); self.tau, self.theta = tau, theta

    def process(self, t, key, f):
        c, last = self.s.get(key, (0.0, t))
        c *= exp(-(t - last) / self.tau)
        if c < 1.0:
            self.alerted.discard(key)
        c += 1.0 if f else 0.0
        self.s[key] = (c, t)
        if f and c >= self.theta and key not in self.alerted:
            self.alerted.add(key); self.alerts.append((t, key))


GRIDS = {"cusum": (Cusum, [0.1, 0.2, 0.3, 0.5, 0.7], [2, 3, 5, 8, 12]),
         "ewma": (Ewma, [0.02, 0.05, 0.1, 0.2, 0.3], [0.2, 0.3, 0.4, 0.5, 0.7]),
         "decay": (Decay, [10, 30, 60, 120, 300], [5, 8, 10, 15, 20])}


def evaluate(det, stream, strict=False):
    T, K, F, ep = stream
    return score(det, ep, len(T), run_detector(det, T, K, F), strict)


def calibrate(sc):
    streams = get_streams(sc, DEV_SEEDS)
    out = {}
    for name, (cls, g1, g2) in GRIDS.items():
        best = None
        for a, b in itertools.product(g1, g2):
            rs = [evaluate(cls(a, b), s) for s in streams]
            key = (round(float(np.mean([r["f1"] for r in rs])), 3), -float(np.mean([r["mean_delay"] for r in rs if r["tp"]] or [1e9])))
            if best is None or key > best[0]:
                best = (key, dict(a=a, b=b, f1=key[0]))
        out[name] = best[1]
        print(sc, name, best[1], flush=True)
    json.dump(out, open(os.path.join(RES, f"base_{sc}.json"), "w"), indent=1)


def test():
    rows = []
    for sc in SCENARIOS:
        cfg = json.load(open(os.path.join(RES, f"base_{sc}.json")))
        for seed in TEST_SEEDS:
            stream = get_streams(sc, [seed])[0]
            for name, c in cfg.items():
                r = evaluate(GRIDS[name][0](c["a"], c["b"]), stream)
                r.update(scenario=sc, method=name, seed=seed, n_events=len(stream[0]))
                rows.append(r)
        print("done", sc, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "baselines.csv"), index=False)
    print(df.groupby(["scenario", "method"])[["f1", "precision", "recall", "recall_slow", "fp", "mean_delay", "max_keys"]].mean().round(3).to_string())


if __name__ == "__main__":
    calibrate(sys.argv[2]) if sys.argv[1] == "calibrate" else test()
