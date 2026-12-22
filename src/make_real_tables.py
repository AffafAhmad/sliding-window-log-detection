"""Regenerate paper/tables/real.tex and semireal.tex from the leave-one-out CSVs.
  python src\\make_real_tables.py
Reads results/real_strict_loo_<fold>.csv and results/semireal_loo_<fold>.csv."""
import os
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R, TAB = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "tables")
FOLDS = ["santos", "rm", "fox", "harrison"]
PL = {"fixed-count": "Fixed-count", "fixed-time": "Fixed-time",
      "simple-adaptive": "Simple-adapt.", "hybrid-adaptive": "Hybrid (ours)"}
RL = {"abs": "abs.", "ratio": "ratio"}


def load(prefix):
    return pd.concat([pd.read_csv(os.path.join(R, f"{prefix}_{f}.csv")) for f in FOLDS])


def write(name, rows):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write(" \\\\\n".join(rows))
    print(f"--- {name}")
    print(" \\\\\n".join(rows))


real, semi = load("real_strict_loo"), load("semireal_loo")
rr, sr = [], []
for p in PL:
    for r in RL:
        g = real[(real.policy == p) & (real.rule == r)]
        delay = g.mean_delay.dropna()          # NaN = episode missed in that fold
        dm = f"{delay.mean():.0f} & {delay.max():.0f}" if len(delay) else "-- & --"
        rr.append(f"{PL[p]} & {RL[r]} & {int(g.tp.sum())}/{int(g.tp.sum() + g.fn.sum())} & {int(g.fp.sum())} & {dm}")
        s = semi[(semi.policy == p) & (semi.rule == r)]
        sr.append(f"{PL[p]} & {RL[r]} & {s.f1.mean():.3f} & {s.f1.min():.3f} & "
                  f"{s.recall_slow.mean():.2f} & {s.fp.mean():.2f} & {s.mean_delay.mean():.0f}")
write("real.tex", rr)
write("semireal.tex", sr)
