"""All paper figures (LNCS text width 4.8 in).  Run from project root:  python src/make_figures.py"""
import os, sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
R = os.path.join(HERE, "..", "results"); FIG = os.path.join(HERE, "..", "paper", "figs"); os.makedirs(FIG, exist_ok=True)
from synth import make_stream, make_spray_stream, SCENARIOS
from experiments import make_det
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 7, "axes.labelsize": 7,
    "axes.titlesize": 7.5, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.spines.top": False, "axes.spines.right": False, "grid.linewidth": 0.3, "grid.alpha": 0.5})
POL = ["fixed-count", "fixed-time", "simple-adaptive", "hybrid-adaptive"]
LAB = {"fixed-count": "Fixed-count (FC)", "fixed-time": "Fixed-time (FT)", "simple-adaptive": "Simple-adaptive (SA)", "hybrid-adaptive": "Hybrid (HY, ours)"}
COL = {"fixed-count": "#4C78A8", "fixed-time": "#F58518", "simple-adaptive": "#54A24B", "hybrid-adaptive": "#D62728"}
MK = {"fixed-count": "o", "fixed-time": "s", "simple-adaptive": "^", "hybrid-adaptive": "*"}
d = pd.read_csv(f"{R}/test_results.csv"); s = pd.read_csv(f"{R}/scaling.csv")
SC = ["stable", "bursty", "extreme", "masked"]

# ---- Fig: F1 by regime
fig, axs = plt.subplots(1, 4, figsize=(4.8, 1.75), sharey=True)
for ax, sc in zip(axs, SC):
    g = d[d.scenario == sc].groupby(["policy", "rule"]).f1.agg(["mean", "std"])
    for i, p in enumerate(POL):
        for j, (rule, hatch) in enumerate((("abs", "////"), ("ratio", None))):
            m, e = g.loc[(p, rule), "mean"], g.loc[(p, rule), "std"]
            ax.bar(i + (j - .5) * .4, m, .38, yerr=e, capsize=1.2, error_kw=dict(lw=.5), color=("white" if hatch else COL[p]),
                   edgecolor=COL[p], hatch=hatch, lw=.7)
    ax.set_title(sc); ax.set_xticks(range(4)); ax.set_xticklabels(["FC", "FT", "SA", "HY"]); ax.set_ylim(0, 1.08)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
axs[0].set_ylabel("episode F1")
fig.legend(handles=[Patch(facecolor="white", edgecolor="k", hatch="////", label="absolute rule"), Patch(facecolor="#888", edgecolor="k", label="ratio rule")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
plt.tight_layout(w_pad=0.3); plt.savefig(f"{FIG}/f1_by_scenario.pdf"); plt.close()

# ---- Fig: memory / quality trade-off
fig, axs = plt.subplots(1, 2, figsize=(4.8, 2.1))
for ax, sc in zip(axs, ["extreme", "masked"]):
    for p in POL:
        for rule in ("abs", "ratio"):
            g = d[(d.scenario == sc) & (d.policy == p) & (d.rule == rule)]
            ax.scatter(g.max_retained.mean(), g.f1.mean(), marker=MK[p], s=(55 if p == "hybrid-adaptive" else 24),
                       facecolors=("none" if rule == "abs" else COL[p]), edgecolors=COL[p], linewidths=.9, zorder=3)
    ax.set_xscale("log"); ax.set_xlabel("peak retained events (log scale)"); ax.set_title(sc); ax.grid(True)
axs[0].set_ylabel("episode F1 (mean)")
h = [Line2D([], [], marker=MK[p], ls="", color=COL[p], label=LAB[p], markersize=(7 if p == "hybrid-adaptive" else 4.5)) for p in POL]
h += [Line2D([], [], marker="o", ls="", mfc="none", color="k", label="absolute rule", markersize=4.5),
      Line2D([], [], marker="o", ls="", color="k", label="ratio rule", markersize=4.5)]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17))
plt.tight_layout(); plt.savefig(f"{FIG}/pareto.pdf"); plt.close()

# ---- Fig: scaling
fig, ax = plt.subplots(figsize=(3.0, 1.9))
for p in POL:
    g = s[(s.policy == p) & (s.rule == "ratio")].sort_values("n_events")
    ax.plot(g.n_events / 1000, g.seconds, marker=MK[p], color=COL[p], label=LAB[p], ms=(5 if p == "hybrid-adaptive" else 3.5), lw=1)
ax.set_xlabel("stream length (thousand events)"); ax.set_ylabel("run time (s)"); ax.grid(True); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{FIG}/scaling.pdf"); plt.close()

# ---- Fig: window dynamics in the 'extreme' regime (one stream, tuned configs)
def cfg(sc, pol):
    try: return json.load(open(f"{R}/dev_{sc}.json"))[f"{pol}|ratio"]
    except Exception: return dict(wp={"fixed-count": 10000, "fixed-time": 120, "hybrid-adaptive": 1000}[pol], rp=6)
T, K, F, eps = make_stream(1, duration=7200, **SCENARIOS["extreme"])
dets = {p: make_det(p, cfg("extreme", p)["wp"], "ratio", cfg("extreme", p)["rp"]) for p in ("fixed-count", "fixed-time", "hybrid-adaptive")}
STEP = 15.0; nxt = T[0]; tt, hor, mem = [], {p: [] for p in dets}, {p: [] for p in dets}
for t, k, f in zip(T.tolist(), K.tolist(), F.tolist()):
    for p, dd in dets.items(): dd.process(t, k, f)
    if t >= nxt:
        tt.append(t - T[0])
        for p, dd in dets.items():
            mem[p].append(len(dd.dq))
            hor[p].append(dd.T if p != "fixed-count" else (t - dd.dq[0][0]))
        nxt += STEP
tt = np.array(tt) / 60.0
bins = np.arange(0, 7201, 15); rate = np.histogram(T - T[0], bins)[0] / 15.0
fig, axs = plt.subplots(4, 1, figsize=(4.8, 4.0), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1.4, 1.4, .8], hspace=0.45))
axs[0].plot(bins[:-1] / 60, np.maximum(rate, .05), color="#444", lw=.6); axs[0].set_yscale("log"); axs[0].set_ylabel("arrivals/s")
axs[0].set_title("(a) arrival rate", loc="left", fontsize=6.5, pad=3)
for p in dets:
    axs[1].plot(tt, hor[p], color=COL[p], lw=(1.3 if p == "hybrid-adaptive" else .8), label=LAB[p])
axs[1].set_yscale("log"); axs[1].set_ylabel("window horizon (s)"); axs[1].set_title("(b) time span covered by the window", loc="left", fontsize=6.5, pad=3)
h_, l_ = axs[1].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03), handlelength=1.4, columnspacing=1.2)
for p in dets:
    axs[2].plot(tt, mem[p], color=COL[p], lw=(1.3 if p == "hybrid-adaptive" else .8))
axs[2].set_yscale("log"); axs[2].set_ylabel("retained events"); axs[2].set_title("(c) memory", loc="left", fontsize=6.5, pad=3)
CC = {"fast": "#8c564b", "medium": "#9467bd", "slow": "#17becf"}
for i, cls in enumerate(("fast", "medium", "slow")):
    axs[3].broken_barh([((e[1] - T[0]) / 60, (e[2] - e[1]) / 60) for e in eps if e[3] == cls], (i * 1.0, .8), facecolors=CC[cls])
axs[3].set_yticks([.4, 1.4, 2.4]); axs[3].set_yticklabels(["fast", "medium", "slow"]); axs[3].set_xlabel("time (minutes)")
axs[3].set_title("(d) attack episodes by rate class", loc="left", fontsize=6.5, pad=3)
for a in axs[:3]: a.grid(True, axis="y")
plt.savefig(f"{FIG}/dynamics.pdf"); plt.close()

# ---- Fig: why subnet keys help (one campaign)
T2, Kip, Ksub, F2, eps2 = make_spray_stream(0, duration=7200)
c0 = eps2[0]; s0, e0 = c0[1], c0[2]
m = (Kip >= 100000) & ((Kip - 100000) // 1000 == 0)
tc, kc = T2[m], Kip[m]
grid = np.arange(s0, e0 + 1, 2.0); W = 120.0
per_ip = {k: tc[kc == k] for k in np.unique(kc)}
mx = np.zeros(len(grid)); tot = np.zeros(len(grid))
for arr in per_ip.values():
    cnt = np.searchsorted(arr, grid, side="right") - np.searchsorted(arr, grid - W, side="right")
    mx = np.maximum(mx, cnt); tot += cnt
fig, ax = plt.subplots(figsize=(3.4, 1.9))
ax.plot(grid - s0, tot, color="#D62728", lw=1.2, label="subnet key (all 40 addresses)")
ax.plot(grid - s0, mx, color="#4C78A8", lw=1.2, label="busiest single address")
ax.axhline(5, color="k", ls="--", lw=.7); ax.text(150, 3.5, r"minimum count $c_{\min}=5$", fontsize=6)
ax.set_xlabel("seconds since campaign start"); ax.set_ylabel("failures in last 120 s"); ax.set_yscale("log")
ax.legend(frameon=False, loc="center right"); ax.grid(True)
plt.tight_layout(); plt.savefig(f"{FIG}/subnet_effect.pdf"); plt.close()
print("figures written to", FIG)