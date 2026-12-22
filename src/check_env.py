"""Quick environment check + 10-second smoke test.  Run:  python src/check_env.py"""
import sys, importlib, os, time
print("Python", sys.version.split()[0])
if sys.version_info < (3, 10): sys.exit("Need Python 3.10+")
for m in ("numpy", "pandas", "matplotlib"):
    try: print(f"{m:11s}", importlib.import_module(m).__version__)
    except ImportError: sys.exit(f"MISSING {m}: run  pip install -r requirements.txt")
sys.path.insert(0, os.path.dirname(__file__))
from synth import make_stream
from detectors import HybridAdaptive, FixedCount, RateNormRule
from evaluate import run_detector, score
T, K, F, ep = make_stream(0, duration=3600)
for d in (FixedCount(RateNormRule(z=4), 1000), HybridAdaptive(RateNormRule(z=4), 1000)):
    t0 = time.time(); rt = run_detector(d, T, K, F); s = score(d, ep, len(T), rt)
    print(f"{d.name:16s} events={len(T)} F1={s['f1']:.2f} time={rt:.2f}s")
print("OK - environment works.")
