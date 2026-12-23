"""Dilution-aware retuning of EVERY detector, with one protocol for all.
  dev : seeds 100-109, each plain, q=3 and q=9 (q successes per attack failure); maximise mean F1,
        ties broken by lower mean delay (same rule for every method)
  test: seeds 0-29, q = 0, 1, 3, 9  (q=1 is not used for tuning)
  python src\\retune.py            run (resumes if interrupted), then report
  python src\\retune.py --quick    two-minute smoke test (separate folder, meaningless numbers)
Writes results/retune.csv, results/retune_params.csv, paper/tables/retune.tex"""
import itertools, json, os, sys
from functools import lru_cache
from multiprocessing import Pool
import numpy as np, pandas as pd
from experiments import RES, TEST_SEEDS, POLICIES, RULES, get_streams, make_det
from baselines import GRIDS, evaluate
from robustness import transform
from synth import SCENARIOS

QUICK = "--quick" in sys.argv
DEV = [100] if QUICK else list(range(100, 110))
TEST = [0, 1] if QUICK else list(TEST_SEEDS)
DEV_Q, TEST_Q = (0, 3, 9), (0, 1, 3, 9)
SC = ["stable"] if QUICK else list(SCENARIOS)
PARTS = os.path.join(RES, "retune_quick" if QUICK else "retune_parts")
# low values added so the share-based detectors can trade false alarms for dilution tolerance
SEQ = {"cusum": ([0.05, 0.1, 0.2, 0.3, 0.5], [2, 3, 5, 8, 12]),
       "ewma": ([0.02, 0.05, 0.1, 0.2, 0.3], [0.1, 0.2, 0.3, 0.5, 0.7]),
       "decay": (GRIDS["decay"][1], GRIDS["decay"][2])}
WINDOW = [f"{p}|{r}" for p in POLICIES for r in RULES]
METHODS = list(SEQ) + WINDOW


def build(method, a, b):
    if method in SEQ:
        return GRIDS[method][0](a, b)
    policy, rule = method.split("|")
    return make_det(policy, a, rule, b)


@lru_cache(maxsize=None)
def stream(sc, seed, q):
    s = get_streams(sc, [seed])[0]
    return s if q == 0 else transform(s, f"dilute-{q}", seed)


def task(job):
    sc, method = job
    path = os.path.join(PARTS, f"{sc}_{method.replace('|', '_')}.csv")
    if os.path.exists(path):
        return path
    if method in SEQ:
        g1, g2 = SEQ[method]
    else:
        policy, rule = method.split("|")
        g1, g2 = POLICIES[policy], RULES[rule]
    if QUICK:
        g1, g2 = g1[1:3], g2[1:3]
    best = None
    for a, b in itertools.product(g1, g2):
        rs = [evaluate(build(method, a, b), stream(sc, s, q), True) for s in DEV for q in DEV_Q]
        delays = [r["mean_delay"] for r in rs if r["tp"]]
        key = (round(float(np.mean([r["f1"] for r in rs])), 3), -float(np.mean(delays)) if delays else -1e9)
        if best is None or key > best[0]:
            best = (key, a, b)
    stream.cache_clear()
    rows = []
    for seed in TEST:
        for q in TEST_Q:
            r = evaluate(build(method, best[1], best[2]), stream(sc, seed, q), True)
            rows.append(dict(scenario=sc, method=method, a=best[1], b=best[2], dev_f1=best[0][0], q=q, seed=seed,
                             f1=r["f1"], recall=r["recall"], fp=r["fp"], mean_delay=r["mean_delay"]))
        stream.cache_clear()
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def report(paths):
    df = pd.concat([pd.read_csv(p) for p in paths])
    df.to_csv(os.path.join(PARTS if QUICK else RES, "retune.csv"), index=False)
    par = df.groupby(["scenario", "method"])[["a", "b", "dev_f1"]].first()
    par.to_csv(os.path.join(PARTS if QUICK else RES, "retune_params.csv"))
    cell = df.groupby(["method", "scenario", "q"]).f1.mean()
    pd.set_option("display.width", 200)
    print("\n=== chosen parameters\n" + par.to_string())
    print("\n=== test F1\n" + cell.unstack("q").round(3).to_string())
    print("\n=== test false alerts\n" + df.groupby(["method", "scenario", "q"]).fp.mean().unstack("q").round(2).to_string())
    worst = cell.groupby("method").min().sort_values(ascending=False)
    print("\n=== worst-case mean F1 over all regimes and q\n" + worst.round(3).to_string())
    if not QUICK:
        names = {"cusum": "CUSUM", "ewma": "EWMA chart", "decay": "Decayed count"}
        label = lambda m: names.get(m) or (m.split("|")[0].replace("-adaptive", "").capitalize() + ", " + m.split("|")[1])
        lines = []
        for m in worst.index:
            vals = [f"{cell[(m, sc, q)]:.3f}" for sc in SC for q in (0, 9)]
            lines.append(f"{label(m)} & " + " & ".join(vals) + f" & {worst[m]:.3f}")
        with open(os.path.join(RES, "..", "paper", "tables", "retune.tex"), "w") as fh:
            fh.write(" \\\\\n".join(lines))


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    jobs = [(sc, m) for sc in SC for m in METHODS]
    workers = max(1, min(4, (os.cpu_count() or 2) // 2))
    print(f"{len(jobs)} jobs on {workers} processes", flush=True)
    paths = []
    with Pool(workers) as pool:
        for i, p in enumerate(pool.imap_unordered(task, jobs), 1):
            paths.append(p)
            print(f"[{i}/{len(jobs)}] {os.path.basename(p)}", flush=True)
    report(paths)
