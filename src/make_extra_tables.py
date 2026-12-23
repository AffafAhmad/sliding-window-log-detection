"""Add TRW to base_f1.tex, robust.tex and retune.tex, and build vary.tex.
  python src\\make_extra_tables.py     (needs results/extra.csv, retune.csv, cusum_h_*.csv)"""
import os
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R, TAB = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "tables")
SC = ["stable", "bursty", "extreme", "masked"]
NAMES = {"cusum": "CUSUM", "ewma": "EWMA chart", "decay": "Decayed count", "trw": "TRW"}


def label(m):
    if m in NAMES:
        return NAMES[m]
    p, r = m.split("|")
    return p.replace("simple-adaptive", "Simple-adapt.").replace("hybrid-adaptive", "Hybrid").capitalize() + ", " + r


def rows_of(name):
    with open(os.path.join(TAB, name)) as fh:
        return [x.strip() for x in fh.read().split("\\\\") if x.strip() and not x.strip().startswith("TRW")]


def write(name, rows):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write(" \\\\\n".join(rows))


x = pd.read_csv(os.path.join(R, "extra.csv"))
plain = x[(x.method == "trw") & (x.setting == "tuned_plain")]
cells = [plain[(plain.scenario == s) & (plain.q == 0)].f1 for s in SC]
write("base_f1.tex", rows_of("base_f1.tex") + ["TRW & seq. & " + " & ".join(f"{c.mean():.3f}$\\pm${c.std():.3f}" for c in cells)])
g = plain.groupby(["scenario", "q"]).f1.mean()
write("robust.tex", rows_of("robust.tex") + ["TRW & " + " & ".join(f"{g[(s, q)]:.3f}" for s in SC[1:] for q in (0, 3, 9))])

trw = x[(x.method == "trw") & (x.setting == "retuned") & (x.study == "orig")]
g = trw.groupby(["scenario", "q"]).f1.mean()
old = rows_of("retune.tex")
row = "TRW & " + " & ".join(f"{g[(s, q)]:.3f}" for s in SC for q in (0, 9)) + f" & {g.min():.3f}"
write("retune.tex", old[:1] + [row] + old[1:])

# varied benign failure probabilities: retuned values, plus worst case with transferred settings
v = x[x.study == "vary"]
cell = v.groupby(["setting", "method", "scenario", "q"]).f1.mean()
wide = pd.concat([pd.read_csv(os.path.join(R, f"cusum_h_{s}.csv")) for s in SC]).groupby(["scenario", "q"]).f1.mean()
table = []
for m in v.method.unique():
    vals = cell["retuned"][m]
    table.append((vals.min(), label(m), vals, f"{cell['transferred'][m].min():.3f}"))
table.append((wide.min(), r"CUSUM, $h\le 40$", wide, "--"))
write("vary.tex", [f"{lab} & " + " & ".join(f"{vals[(s, q)]:.3f}" for s in SC for q in (0, 9)) + f" & {w:.3f} & {t}"
                   for w, lab, vals, t in sorted(table, key=lambda r: -r[0])])
print("updated base_f1.tex, robust.tex, retune.tex; wrote vary.tex")
