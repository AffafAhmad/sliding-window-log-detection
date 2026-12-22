"""Build figures (PDF) and LaTeX tables from results/*.csv -- no hand-copied numbers."""
import os, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figs")
TAB = os.path.join(os.path.dirname(__file__), "..", "paper", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
d = pd.read_csv(f"{R}/test_results.csv"); a = pd.read_csv(f"{R}/ablation.csv"); s = pd.read_csv(f"{R}/scaling.csv")
SC = ["stable", "bursty", "extreme", "masked"]
POL = ["fixed-count", "fixed-time", "simple-adaptive", "hybrid-adaptive"]
PL = {"fixed-count": "Fixed-count", "fixed-time": "Fixed-time", "simple-adaptive": "Simple-adapt.", "hybrid-adaptive": "Hybrid (ours)"}
RL = {"abs": "abs.", "ratio": "ratio"}
plt.rcParams.update({"font.size": 8, "figure.dpi": 150})

# Table 1: F1 mean±sd
rows = []
for p in POL:
    for rule in ("abs", "ratio"):
        cells = []
        for sc in SC:
            g = d[(d.scenario == sc) & (d.policy == p) & (d.rule == rule)].f1
            cells.append(f"{g.mean():.3f}$\\pm${g.std():.3f}")
        rows.append(f"{PL[p]} & {RL[rule]} & " + " & ".join(cells) + " \\\\")
open(f"{TAB}/main_f1.tex", "w").write("\n".join(rows).rstrip("\\ ").rstrip())

# Table 2: masked detail
rows = []
for p in POL:
    for rule in ("abs", "ratio"):
        g = d[(d.scenario == "masked") & (d.policy == p) & (d.rule == rule)]
        rows.append(f"{PL[p]} & {RL[rule]} & {g.precision.mean():.2f} & {g.recall.mean():.2f} & {g.recall_slow.mean():.2f} & "
                    f"{g.fp.mean():.1f} & {int(g.max_retained.mean()):,} & {g.us_per_event.mean():.2f} \\\\".replace(",", "\\,"))
open(f"{TAB}/masked_detail.tex", "w").write("\n".join(rows).rstrip("\\ ").rstrip())

# Table 3: ablation (extreme + masked)
rows = []
for v in ["full", "no-hysteresis", "no-smoothing", "no-clamp", "no-cap"]:
    cells = []
    for sc in ["extreme", "masked"]:
        g = a[(a.scenario == sc) & (a.variant == v)]
        cells += [f"{g.f1.mean():.3f}", f"{int(g.max_retained.mean())}".replace(",", ""), f"{round(g.resizes.mean())}"]
    rows.append(v.replace("-", "-") + " & " + " & ".join(cells) + " \\\\")
open(f"{TAB}/ablation.tex", "w").write("\n".join(rows).rstrip("\\ ").rstrip())

# Paired comparison hybrid-ratio vs fixed-count-ratio (same seeds)
out = []
for sc in SC:
    h = d[(d.scenario == sc) & (d.policy == "hybrid-adaptive") & (d.rule == "ratio")].sort_values("seed").f1.values
    f = d[(d.scenario == sc) & (d.policy == "fixed-count") & (d.rule == "ratio")].sort_values("seed").f1.values
    diff = h - f
    out.append(f"{sc}: mean diff (hybrid-fixedcount)={diff.mean():+.3f}, sd={diff.std(ddof=1):.3f}, wins/ties/losses={(diff>0).sum()}/{(diff==0).sum()}/{(diff<0).sum()}")
open(f"{R}/paired_hybrid_vs_count.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))


# ---- spraying (key granularity) table: ratio rule
sp = pd.read_csv(f"{R}/spray_results.csv")
rows = []
for view, vl in (("ip", "per-IP"), ("subnet", "subnet")):
    for pol in POL:
        g = sp[(sp.view == view) & (sp.policy == pol) & (sp.rule == "ratio")]
        rows.append(f"{vl} & {PL[pol]} & {g.f1.mean():.3f} & {g.precision.mean():.2f} & {g.recall.mean():.2f} & "
                    f"{g.fp.mean():.1f} & {g.mean_delay.mean():.0f} & {int(round(g.max_retained.mean()))} \\\\")
open(f"{TAB}/spray.tex", "w").write("\n".join(rows).rstrip("\\ ").rstrip())

# ---- significance table
sg = pd.read_csv(f"{R}/signif.csv"); rows = []
for _, r in sg.iterrows():
    rows.append(f"{r.scenario} & {r.mean_diff:+.3f} & [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {r.p_signflip:.2f} & "
                f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)} & {int(round(r.mem_hybrid))} & {int(round(r.mem_count))} \\\\")
open(f"{TAB}/signif.tex", "w").write("\n".join(rows).rstrip("\\ ").rstrip())

# ---- memory table (tracemalloc)
mm = pd.read_csv(f"{R}/memory.csv"); rows = []
for _, r in mm.iterrows():
    rows.append(f"{PL[r.policy]} & {int(r.max_retained)} & {r.peak_MB:.2f} \\\\")
open(f"{TAB}/memory.tex", "w").write("\n".join(rows).rstrip("\\ ").rstrip())
