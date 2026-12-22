"""One-at-a-time sensitivity of the hybrid window's fixed parameters (ratio rule).
N_target and z stay at their tuned values; nothing here is used to re-tune.
Writes results/sensitivity.csv, paper/tables/sensitivity.tex, paper/figs/sensitivity.pdf."""
import json, os
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments import RES, DUR, TEST_SEEDS, HYB_FIXED, make_det
from synth import make_stream, SCENARIOS
from evaluate import run_detector, score

DEFAULT = dict(alpha=0.2, h=0.25, T_min=HYB_FIXED["T_min"], T_max=HYB_FIXED["T_max"], W_max=HYB_FIXED["W_max"])
VALUES = {"alpha": [0.05, 0.1, 0.2, 0.4, 0.8], "h": [0.0, 0.1, 0.25, 0.5, 1.0],
          "T_min": [15.0, 30.0, 60.0, 120.0], "T_max": [120.0, 300.0, 600.0, 1200.0],
          "W_max": [2000, 4000, 8000, 16000, 32000]}
TEX = {"alpha": r"$\alpha$", "h": r"$h$", "T_min": r"$T_{\min}$ (s)",
       "T_max": r"$T_{\max}$ (s)", "W_max": r"$W_{\max}$"}
SC = ["bursty", "extreme", "masked"]


def run():
    variants = [("default", None)] + [(p, v) for p, vs in VALUES.items() for v in vs if v != DEFAULT[p]]
    rows = []
    for sc in SC:
        cfg = json.load(open(os.path.join(RES, f"dev_{sc}.json")))["hybrid-adaptive|ratio"]
        for seed in TEST_SEEDS:
            T, K, F, ep = make_stream(seed, duration=DUR, **SCENARIOS[sc])
            for param, value in variants:
                over = dict(DEFAULT)
                if value is not None:
                    over[param] = value
                d = make_det("hybrid-adaptive", cfg["wp"], "ratio", cfg["rp"], **over)
                r = score(d, ep, len(T), run_detector(d, T, K, F))
                rows.append(dict(scenario=sc, param=param, value=value, seed=seed, f1=r["f1"],
                                 max_retained=r["max_retained"], resizes=r["resizes"]))
            print("sensitivity", sc, "seed", seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "sensitivity.csv"), index=False)
    return df


def report(df):
    base = df[df.param == "default"]
    out = []
    for p, vs in VALUES.items():
        for v in vs:
            g = base if v == DEFAULT[p] else df[(df.param == p) & (df.value == v)]
            row = dict(param=p, value=v, default=v == DEFAULT[p])
            for sc in SC:
                s = g[g.scenario == sc]
                row[f"f1_{sc}"], row[f"mem_{sc}"] = s.f1.mean(), s.max_retained.mean()
                row[f"res_{sc}"] = s.resizes.mean()
            out.append(row)
    t = pd.DataFrame(out)
    lines = []
    for _, r in t.iterrows():
        val = f"{r['value']:g}" + (r"$^\ast$" if r["default"] else "")
        cells = " & ".join(f"{r[f'f1_{sc}']:.3f} & {r[f'mem_{sc}']:.0f}" for sc in SC)
        lines.append(f"{TEX[r['param']]} & {val} & {cells}")
    root = os.path.join(RES, "..", "paper")
    with open(os.path.join(root, "tables", "sensitivity.tex"), "w") as fh:
        fh.write(" \\\\\n".join(lines))
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 5, figsize=(4.8, 1.7), sharey=True)
    names = {"alpha": r"$\alpha$", "h": r"$h$", "T_min": r"$T_{\min}$ (s)", "T_max": r"$T_{\max}$ (s)", "W_max": r"$W_{\max}$ (thousand)"}
    for ax, p in zip(axs, VALUES):
        s = t[t.param == p]
        labels = [f"{v/1000:g}" if p == "W_max" else f"{v:g}" for v in s["value"]]
        for sc, mk in zip(SC, ["o", "s", "^"]):
            ax.plot(range(len(s)), s[f"f1_{sc}"], marker=mk, ms=3, lw=0.9, label=sc)
        ax.axvline(list(s["default"]).index(True), color="gray", ls=":", lw=0.7)
        ax.set_xticks(range(len(s))); ax.set_xticklabels(labels, rotation=90); ax.set_xlabel(names[p])
    axs[0].set_ylabel("episode F1")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1))
    plt.tight_layout(w_pad=0.3)
    plt.savefig(os.path.join(root, "figs", "sensitivity.pdf"), bbox_inches="tight")
    plt.close()
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    report(run())
