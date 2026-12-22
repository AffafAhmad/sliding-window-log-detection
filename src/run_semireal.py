"""Semi-real evaluation: REAL benign traffic + INJECTED labelled attack episodes.

Background = real AIT web-log stream(s) (.npz from ait_to_npz.py).  Any key that already has a labelled
episode is REMOVED from the background (so no real attack leaks in), then N episodes per rate class
(fast 1.0 / medium 0.3 / slow 0.1 failures/s, 600 s each) are injected at random times on fresh keys.
Calibrate on --dev background (2 injection seeds), test on --test backgrounds (--seeds injection seeds each).
  python run_semireal.py --dev santos_web.npz --test rm_web.npz --seeds 5
The paper must state clearly that the attacks are injected and only the benign traffic is real.
"""
import argparse, itertools, json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from experiments import POLICIES, RULES, make_det
from evaluate import run_detector, score
from synth import ATTACK_RATES

def load(p):
    z = np.load(p, allow_pickle=False)
    return z["T"], z["K"], z["F"], [tuple(e) for e in json.loads(str(z["episodes"]))], json.loads(str(z["meta"]))

def inject(T, K, F, episodes, seed, per_class=10, attack_len=600):
    rng = np.random.default_rng(seed)
    drop = {e[0] for e in episodes}
    if drop:
        keep = ~np.isin(K, list(drop)); T, K, F = T[keep], K[keep], F[keep]
    t0, t1 = float(T[0]), float(T[-1])
    nxt = int(K.max()) + 1 if len(K) else 0
    ts, ks, fs, eps = [T], [K], [F], []
    for cls, rate in ATTACK_RATES.items():
        for _ in range(per_class):
            s = rng.uniform(t0 + 600, t1 - attack_len - 600); e = s + attack_len
            m = rng.poisson(rate * attack_len)
            ts.append(np.sort(rng.uniform(s, e, m))); ks.append(np.full(m, nxt)); fs.append(np.ones(m, dtype=bool))
            eps.append((nxt, s, e, cls)); nxt += 1
    T2, K2, F2 = np.concatenate(ts), np.concatenate(ks), np.concatenate(fs)
    o = np.argsort(T2, kind="stable")
    return T2[o], K2[o], F2[o], eps

ap = argparse.ArgumentParser()
ap.add_argument("--dev", nargs="+", required=True); ap.add_argument("--test", nargs="+", required=True)
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--fast", action="store_true")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "semireal_results.csv"))
a = ap.parse_args()
dev_bg = [load(p) for p in a.dev]; test_bg = [(p, load(p)) for p in a.test]
dev = [inject(*b[:4], seed=100 + i * 7 + j) for i, b in enumerate(dev_bg) for j in range(2)]
rows = []
for policy, wgrid in POLICIES.items():
    for kind, rgrid in RULES.items():
        wg = wgrid[1:3] if a.fast else wgrid; rg = rgrid[1:3] if a.fast else rgrid
        best = None
        for wp, rp in itertools.product(wg, rg):
            f1s, mems = [], []
            for T, K, F, ep in dev:
                d = make_det(policy, wp, kind, rp)
                r = score(d, ep, len(T), run_detector(d, T, K, F)); f1s.append(r["f1"]); mems.append(r["max_retained"])
            key = (round(float(np.mean(f1s)), 3), -float(np.mean(mems)))
            if best is None or key > best[0]: best = (key, wp, rp)
        _, wp, rp = best
        for name, bg in test_bg:
            for sd in range(a.seeds):
                T, K, F, ep = inject(*bg[:4], seed=sd)
                d = make_det(policy, wp, kind, rp)
                r = score(d, ep, len(T), run_detector(d, T, K, F))
                r.update(background=os.path.basename(name), policy=policy, rule=kind, wp=wp, rp=rp, seed=sd, n_events=len(T))
                rows.append(r)
        print("done", policy, kind, wp, rp, flush=True)
df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
df.to_csv(a.out, index=False); print('saved', os.path.abspath(a.out))
pd.set_option("display.width", 200)
print(df.groupby(["policy", "rule"])[["f1", "precision", "recall", "recall_slow", "fp", "mean_delay", "max_retained"]].agg(["mean"]).round(3).to_string())
