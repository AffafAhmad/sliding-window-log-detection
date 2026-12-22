"""Calibrate on dev .npz streams, evaluate on test .npz streams (different simulations!).
  python run_real.py --dev fox_auth.npz --test harrison_auth.npz wilson_auth.npz [--fast]
"""
import argparse, itertools, json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from experiments import POLICIES, RULES, make_det
from evaluate import run_detector, score

def load(p):
    z = np.load(p, allow_pickle=False)
    return z["T"], z["K"], z["F"], [tuple(e) for e in json.loads(str(z["episodes"]))], json.loads(str(z["meta"]))

ap = argparse.ArgumentParser()
ap.add_argument("--dev", nargs="+", required=True); ap.add_argument("--test", nargs="+", required=True)
ap.add_argument("--fast", action="store_true", help="tiny grid (smoke test)")
ap.add_argument("--strict", action="store_true", help="count alerts on an attacker key outside its episode as false alarms (tuning and testing)")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "real_results.csv"))
a = ap.parse_args()
dev = [load(p) for p in a.dev]; test = [(p, load(p)) for p in a.test]
for p, d in zip(a.dev, dev):
    if not d[3]: sys.exit(f"dev stream {p} has no attack episodes -- cannot calibrate")
rows = []
for policy, wgrid in POLICIES.items():
    for kind, rgrid in RULES.items():
        wg = wgrid[1:3] if a.fast else wgrid; rg = rgrid[1:3] if a.fast else rgrid
        best = None
        for wp, rp in itertools.product(wg, rg):
            f1s, mems = [], []
            for T, K, F, ep, _ in dev:
                d = make_det(policy, wp, kind, rp)
                r = score(d, ep, len(T), run_detector(d, T, K, F), a.strict); f1s.append(r["f1"]); mems.append(r["max_retained"])
            key = (round(float(np.mean(f1s)), 3), -float(np.mean(mems)))
            if best is None or key > best[0]: best = (key, wp, rp)
        _, wp, rp = best
        for name, (T, K, F, ep, meta) in test:
            d = make_det(policy, wp, kind, rp)
            r = score(d, ep, len(T), run_detector(d, T, K, F), a.strict)
            r.update(stream=os.path.basename(name), policy=policy, rule=kind, wp=wp, rp=rp, n_events=len(T), n_episodes=len(ep), strict=a.strict)
            rows.append(r)
        print("done", policy, kind, wp, rp, flush=True)
df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
df.to_csv(a.out, index=False); print('saved', os.path.abspath(a.out))
pd.set_option("display.width", 200)
print(df.groupby(["stream", "policy", "rule"])[["f1", "precision", "recall", "fp", "fp_outside", "mean_delay", "max_retained"]].mean().round(3).to_string())
