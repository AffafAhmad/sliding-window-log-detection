"""Diagnose WHY detection delay differs between the absolute and ratio rules on a real stream.
  python src\\diag_real.py "F:\\...\\rm_intranet.npz"
Prints how the attacker key behaved BEFORE the first labelled attack event and when each rule alerted.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detectors import AbsRule, RateNormRule, FixedCount
z = np.load(sys.argv[1], allow_pickle=False)
T, K, F = z["T"], z["K"], z["F"]; eps = json.loads(str(z["episodes"]))
if not eps: sys.exit("no episodes in this file")
k, s, e, _ = eps[0]
mine = K == k
print(f"attacker key {k}: episode {s:.0f}..{e:.0f}  (duration {e-s:.0f}s)")
pre = mine & (T < s)
print(f"events of this key BEFORE the first labelled event: {int(pre.sum())}  (failures: {int((pre & F).sum())})")
if pre.any(): print(f"  earliest {s - T[pre][0]:.0f}s before episode start; last {s - T[pre][-1]:.1f}s before start")
inw = mine & (T >= s) & (T <= s + 60)
print(f"attacker events in first 60 s of the episode: {int(inw.sum())} (failures {int((inw & F).sum())})")
print(f"all keys: {len(np.unique(K))}; benign failures (non-attacker): {int((F & ~mine).sum())}")
for name, rule in (("abs theta=5", AbsRule(5)), ("ratio z=3", RateNormRule(z=3))):
    d = FixedCount(rule, 100)
    for t, kk, f in zip(T.tolist(), K.tolist(), F.tolist()): d.process(t, kk, f)
    mine_alerts = [t - s for t, kk in d.alerts if kk == k]
    other = [kk for t, kk in d.alerts if kk != k]
    print(f"{name:12s}: alerts on attacker at t-s = {[round(x,1) for x in mine_alerts[:3]]} ; false alerts on other keys: {len(other)}")
