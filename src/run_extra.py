"""Run all remaining synthetic experiments (30 test seeds + sensitivity) and pack the output.
  python src\\run_extra.py              (all steps)
  python src\\run_extra.py sensitivity make_report make_figures summary   (resume from a step)
Tuned parameters (results/dev_*.json) are NOT recalibrated."""
import os, shutil, subprocess, sys, zipfile
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
RES, PAPER = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper")
STEPS = ["test", "ablate", "spray", "sensitivity", "make_report", "make_figures", "summary"]


def backup():
    for src, name in ((RES, "results_8seeds"), (PAPER, "paper_8seeds")):
        dst = os.path.join(ROOT, name)
        if os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)
            print("backup:", dst)


def summary():
    d = pd.read_csv(os.path.join(RES, "test_results.csv"))
    print("\n=== test seeds:", d.seed.nunique())
    g = d.groupby(["scenario", "policy", "rule"])
    print(g[["f1", "precision", "recall", "recall_slow", "fp", "mean_delay"]].mean().round(3).to_string())
    print("\n=== F1 standard deviation");  print(g.f1.std().round(3).to_string())
    print("\n=== peak retained events (mean / median / max over seeds)")
    print(g.max_retained.agg(["mean", "median", "max"]).round(0).to_string())
    print("\n=== resizes (mean)"); print(g.resizes.mean().round(1).to_string())
    a = pd.read_csv(os.path.join(RES, "ablation.csv"))
    print("\n=== ablation")
    print(a.groupby(["scenario", "variant"])[["f1", "max_retained", "resizes"]].mean().round(3).to_string())
    s = pd.read_csv(os.path.join(RES, "spray_results.csv"))
    print("\n=== distributed campaigns")
    print(s[s.rule == "ratio"].groupby(["view", "policy"])[["f1", "precision", "recall", "fp", "mean_delay", "max_retained"]].mean().round(3).to_string())
    print("\n=== paired hybrid vs fixed-count")
    print(open(os.path.join(RES, "paired_hybrid_vs_count.txt")).read())


def pack():
    out = os.path.join(ROOT, "extra_results.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in (RES, os.path.join(PAPER, "tables"), os.path.join(PAPER, "figs")):
            for f in sorted(os.listdir(folder)):
                p = os.path.join(folder, f)
                if os.path.isfile(p):
                    z.write(p, os.path.relpath(p, ROOT))
    print("\nUPLOAD THIS FILE:", out)


if __name__ == "__main__":
    steps = sys.argv[1:] or STEPS
    backup()
    for step in steps:
        print(f"\n##### {step}", flush=True)
        if step == "summary":
            summary()
            continue
        script = {"make_report": "make_report.py", "make_figures": "make_figures.py",
                  "sensitivity": "sensitivity.py"}.get(step)
        cmd = [sys.executable, script] if script else [sys.executable, "experiments.py", step]
        subprocess.run(cmd, cwd=SRC, check=True)
    pack()
