"""Tables and figure for the sequential baselines and the dilution tests.
  python src\\make_robust_tables.py   (needs results/baselines.csv, robust_*.csv, cusum_k.csv)"""
import os
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R, TAB, FIG = (os.path.join(ROOT, *p) for p in (("results",), ("paper", "tables"), ("paper", "figs")))
SC = ["stable", "bursty", "extreme", "masked"]


def write(name, rows):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write(" \\\\\n".join(rows))


base = pd.read_csv(os.path.join(R, "baselines.csv"))
rows = []
for m, label in (("cusum", "CUSUM"), ("ewma", "EWMA chart"), ("decay", "Decayed count")):
    cells = []
    for sc in SC:
        s = base[(base.method == m) & (base.scenario == sc)].f1
        cells.append(f"{s.mean():.3f}$\\pm${s.std():.3f}")
    rows.append(f"{label} & seq. & " + " & ".join(cells))
write("base_f1.tex", rows)

rob = pd.concat([pd.read_csv(os.path.join(R, f"robust_{sc}.csv")) for sc in SC])
g = rob.groupby(["method", "scenario", "case"]).f1.mean()
METHODS = [("fixed-time|abs", "Fixed-time, abs."), ("decay", "Decayed count"), ("fixed-count|abs", "Fixed-count, abs."),
           ("hybrid-adaptive|abs", "Hybrid, abs."), ("fixed-count|ratio", "Fixed-count, ratio"),
           ("fixed-time|ratio", "Fixed-time, ratio"), ("hybrid-adaptive|ratio", "Hybrid, ratio"),
           ("cusum", "CUSUM"), ("ewma", "EWMA chart")]
write("robust.tex", [lab + " & " + " & ".join(f"{g[(m, sc, c)]:.3f}" for sc in ("bursty", "extreme", "masked")
                     for c in ("plain", "dilute-3", "dilute-9")) for m, lab in METHODS])

k = pd.read_csv(os.path.join(R, "cusum_k.csv"))
kg = k[k.scenario == "masked"].groupby(["k", "case"])[["f1", "fp"]].mean()
write("cusum_k.tex", [f"{v:g} & {1 / v - 1:.1f} & " + " & ".join(f"{kg.loc[(v, c)].f1:.3f}" for c in ("plain", "dilute-3", "dilute-9"))
                      + f" & {kg.loc[(v, 'plain')].fp:.1f}" for v in sorted(k.k.unique())])

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 4, figsize=(4.8, 1.8), sharey=True)
show = [("fixed-time|abs", "fixed-time abs.", "s", "-"), ("decay", "decayed count", "D", "-"),
        ("fixed-count|abs", "fixed-count abs.", "o", "-"), ("fixed-time|ratio", "fixed-time ratio", "s", "--"),
        ("cusum", "CUSUM", "^", "--"), ("ewma", "EWMA chart", "v", "--")]
cases = ["plain", "dilute-1", "dilute-3", "dilute-9"]
for ax, sc in zip(axs, SC):
    for m, lab, mk, ls in show:
        ax.plot(range(4), [g[(m, sc, c)] for c in cases], marker=mk, ms=3, lw=0.9, ls=ls, label=lab)
    ax.set_title(sc, fontsize=7); ax.set_xticks(range(4)); ax.set_xticklabels(["0", "1", "3", "9"])
    ax.set_xlabel("successes per failure")
axs[0].set_ylabel("episode F1")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.2))
plt.tight_layout(w_pad=0.3)
plt.savefig(os.path.join(FIG, "robust.pdf"), bbox_inches="tight")
print("wrote base_f1.tex, robust.tex, cusum_k.tex, robust.pdf")
