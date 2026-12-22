"""Experiment driver.  Usage:
   python experiments.py calibrate <scenario>   # tune on dev seeds, save JSON
   python experiments.py test                    # evaluate tuned configs on test seeds
   python experiments.py ablate                  # ablation of the hybrid controller
   python experiments.py scale                   # runtime scaling (O(N) check)
"""
import sys, json, itertools, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from synth import make_stream, make_spray_stream, campaign_of_ip, SCENARIOS
from detectors import (AbsRule, RateNormRule, FixedCount, FixedTime,
                       SimpleAdaptive, HybridAdaptive)
from evaluate import run_detector, score

DUR = 7200
DEV_SEEDS = [100, 101]
TEST_SEEDS = list(range(30))
RES = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RES, exist_ok=True)

COUNT_GRID = [100, 300, 1000, 3000, 10000]
TIME_GRID = [10, 30, 60, 120, 300]
ABS_GRID = [5, 8, 10, 15, 20]
Z_GRID = [3, 4, 6, 8, 12]
HYB_FIXED = dict(T_min=60.0, T_max=300.0, W_max=8000)   # fixed a priori


def make_rule(kind, p):
    return AbsRule(p) if kind == "abs" else RateNormRule(z=p)


def make_det(policy, wp, kind, rp, **over):
    rule = make_rule(kind, rp)
    if policy == "fixed-count":
        return FixedCount(rule, wp)
    if policy == "fixed-time":
        return FixedTime(rule, wp)
    if policy == "simple-adaptive":
        return SimpleAdaptive(rule, wp)
    kw = dict(HYB_FIXED); kw.update(over)
    return HybridAdaptive(rule, wp, **kw)


POLICIES = {"fixed-count": COUNT_GRID, "fixed-time": TIME_GRID,
            "simple-adaptive": COUNT_GRID, "hybrid-adaptive": COUNT_GRID}
RULES = {"abs": ABS_GRID, "ratio": Z_GRID}


def get_streams(sc, seeds):
    return [make_stream(s, duration=DUR, **SCENARIOS[sc]) for s in seeds]


def calibrate(sc):
    streams = get_streams(sc, DEV_SEEDS)
    out = {}
    for policy, wgrid in POLICIES.items():
        for kind, rgrid in RULES.items():
            best = None
            for wp, rp in itertools.product(wgrid, rgrid):
                rs = []
                for T, K, F, ep in streams:
                    d = make_det(policy, wp, kind, rp)
                    rt = run_detector(d, T, K, F)
                    rs.append(score(d, ep, len(T), rt))
                f1 = round(float(np.mean([r["f1"] for r in rs])), 3)
                mem = float(np.mean([r["max_retained"] for r in rs]))
                key = (f1, -mem)
                if best is None or key > best[0]:
                    best = (key, dict(wp=wp, rp=rp, f1=f1, mem=mem))
            out[f"{policy}|{kind}"] = best[1]
            print(sc, policy, kind, best[1], flush=True)
    json.dump(out, open(os.path.join(RES, f"dev_{sc}.json"), "w"), indent=1)


def test():
    rows = []
    for sc in SCENARIOS:
        dev = json.load(open(os.path.join(RES, f"dev_{sc}.json")))
        streams = get_streams(sc, TEST_SEEDS)
        for name, cfg in dev.items():
            policy, kind = name.split("|")
            for seed, (T, K, F, ep) in zip(TEST_SEEDS, streams):
                d = make_det(policy, cfg["wp"], kind, cfg["rp"])
                rt = run_detector(d, T, K, F)
                s = score(d, ep, len(T), rt)
                s.update(scenario=sc, policy=policy, rule=kind, seed=seed,
                         wp=cfg["wp"], rp=cfg["rp"], n_events=len(T),
                         rule_state=d.rule.state_size())
                rows.append(s)
        print("done", sc, flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(RES, "test_results.csv"), index=False)


def ablate():
    import pandas as pd
    rows = []
    variants = {"full": {}, "no-hysteresis": dict(h=0.0),
                "no-smoothing": dict(alpha=1.0),
                "no-clamp": dict(T_min=1e-3, T_max=1e6),
                "no-cap": dict(W_max=10 ** 9)}
    for sc in SCENARIOS:
        dev = json.load(open(os.path.join(RES, f"dev_{sc}.json")))["hybrid-adaptive|ratio"]
        streams = get_streams(sc, TEST_SEEDS)
        for vn, over in variants.items():
            for seed, (T, K, F, ep) in zip(TEST_SEEDS, streams):
                d = make_det("hybrid-adaptive", dev["wp"], "ratio", dev["rp"], **over)
                rt = run_detector(d, T, K, F)
                s = score(d, ep, len(T), rt)
                s.update(scenario=sc, variant=vn, seed=seed)
                rows.append(s)
        print("ablate done", sc, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "ablation.csv"), index=False)


def scale():
    import pandas as pd
    rows = []
    for dur in [3600, 7200, 14400, 28800, 57600]:
        T, K, F, ep = make_stream(0, duration=dur, attack_len=600,
                                  **SCENARIOS["bursty"])
        for policy in POLICIES:
            wp = 1000 if policy != "fixed-time" else 60
            for kind, rp in (("abs", 10), ("ratio", 4)):
                best = 1e9
                for _ in range(3):
                    d = make_det(policy, wp, kind, rp)
                    best = min(best, run_detector(d, T, K, F))
                rows.append(dict(n_events=len(T), policy=policy, rule=kind,
                                 seconds=best, us_per_event=1e6 * best / len(T),
                                 total_expired=d.total_expired,
                                 resizes=d.n_resizes))
        print("scale", dur, len(T), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "scaling.csv"), index=False)


def _run_view(det, T, Kv, F, view):
    rt = run_detector(det, T, Kv, F)
    if view == "ip":
        det.alerts = [(t, campaign_of_ip(k)) for t, k in det.alerts]
    return rt


def spray():
    """Key granularity vs distributed campaigns: per-IP keys vs /28-subnet keys."""
    import pandas as pd
    dev = [make_spray_stream(s, duration=DUR) for s in DEV_SEEDS]
    test_streams = [make_spray_stream(s, duration=DUR) for s in TEST_SEEDS]
    rows = []
    for view in ("ip", "subnet"):
        vi = 1 if view == "ip" else 2
        for policy, wgrid in POLICIES.items():
            for kind, rgrid in RULES.items():
                best = None
                for wp, rp in itertools.product(wgrid, rgrid):
                    f1s, mems = [], []
                    for st in dev:
                        T, Kv, F, ep = st[0], st[vi], st[3], st[4]
                        d = make_det(policy, wp, kind, rp)
                        rt = _run_view(d, T, Kv, F, view)
                        r = score(d, ep, len(T), rt); f1s.append(r["f1"]); mems.append(r["max_retained"])
                    key = (round(float(np.mean(f1s)), 3), -float(np.mean(mems)))
                    if best is None or key > best[0]:
                        best = (key, wp, rp)
                _, wp, rp = best
                for seed, st in zip(TEST_SEEDS, test_streams):
                    T, Kv, F, ep = st[0], st[vi], st[3], st[4]
                    d = make_det(policy, wp, kind, rp)
                    rt = _run_view(d, T, Kv, F, view)
                    r = score(d, ep, len(T), rt)
                    r.update(view=view, policy=policy, rule=kind, seed=seed, wp=wp, rp=rp)
                    rows.append(r)
                print("spray", view, policy, kind, wp, rp, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "spray_results.csv"), index=False)


def signif():
    """Paired comparison hybrid vs fixed-count (ratio rule) on 30 fresh seeds."""
    import pandas as pd
    seeds = list(range(1000, 1030))
    rng = np.random.default_rng(0)
    rows = []
    for sc in ("bursty", "extreme", "masked"):
        dev = json.load(open(os.path.join(RES, f"dev_{sc}.json")))
        ch, cf = dev["hybrid-adaptive|ratio"], dev["fixed-count|ratio"]
        diffs, mh, mf = [], [], []
        for sd in seeds:
            T, K, F, ep = make_stream(sd, duration=DUR, **SCENARIOS[sc])
            dh = make_det("hybrid-adaptive", ch["wp"], "ratio", ch["rp"])
            df = make_det("fixed-count", cf["wp"], "ratio", cf["rp"])
            rh = score(dh, ep, len(T), run_detector(dh, T, K, F))
            rf = score(df, ep, len(T), run_detector(df, T, K, F))
            diffs.append(rh["f1"] - rf["f1"]); mh.append(rh["max_retained"]); mf.append(rf["max_retained"])
            del T, K, F, ep, dh, df
        d = np.array(diffs)
        hits = 0
        for _ in range(10):                       # 10 x 20k sign flips (low memory)
            fl = rng.choice(np.array([-1, 1], dtype=np.int8), size=(20000, len(d)))
            hits += int((np.abs((fl * d).mean(1)) >= abs(d.mean()) - 1e-12).sum())
        p = hits / 200000
        boot = np.array([rng.choice(d, len(d)).mean() for _ in range(5000)])
        rows.append(dict(scenario=sc, n=len(d), mean_diff=d.mean(), ci_lo=np.percentile(boot, 2.5),
                         ci_hi=np.percentile(boot, 97.5), p_signflip=p,
                         wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                         mem_hybrid=np.mean(mh), mem_count=np.mean(mf)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "signif.csv"), index=False)


def memory():
    """Peak Python heap (tracemalloc) per policy, ratio rule, masked scenario seed 0."""
    import tracemalloc, pandas as pd
    T, K, F, ep = make_stream(0, duration=DUR, **SCENARIOS["masked"])
    t_l, k_l, f_l = T.tolist(), K.tolist(), F.tolist()
    dev = json.load(open(os.path.join(RES, "dev_masked.json")))
    rows = []
    for policy in POLICIES:
        cfg = dev[f"{policy}|ratio"]
        d = make_det(policy, cfg["wp"], "ratio", cfg["rp"])
        tracemalloc.start()
        for t, k, f in zip(t_l, k_l, f_l):
            d.process(t, k, f)
        cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        rows.append(dict(policy=policy, wp=cfg["wp"], peak_MB=peak / 1e6, max_retained=d.max_retained))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "memory.csv"), index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "calibrate":
        calibrate(sys.argv[2])
    else:
        {"test": test, "ablate": ablate, "scale": scale, "spray": spray, "signif": signif, "memory": memory}[cmd]()
