"""DAY-1 GATE: inspect an extracted AIT dataset.
  python inspect_ait.py --root "F:\\Semester 7\\DAA\\ait_extracted\\russellmitchell"
For every label file with a matching log: how many labelled lines are parseable login/HTTP-failure events with a source IP.
"""
import argparse, os, json, collections, sys
sys.path.insert(0, os.path.dirname(__file__))
from real_data import parse_auth_line, make_apache_parser, load_labels

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--year", type=int, default=2022)
a = ap.parse_args()
def find_root(r):
    for dp, dns, _ in os.walk(r):
        if "gather" in dns and "labels" in dns: return dp
    sys.exit("No folder containing both gather/ and labels/ found under " + r)
root = find_root(a.root); print("dataset root:", root)
apache = make_apache_parser(r"login|auth|signin", False, fail_4xx=True)
gather, labels = os.path.join(root, "gather"), os.path.join(root, "labels")

print("\n== LABEL FILES (every label file, with label-name counts) ==")
for dp, _, fns in os.walk(labels):
    for fn in sorted(fns):
        p = os.path.join(dp, fn); c = collections.Counter(); n = 0
        for ln in open(p, errors="replace"):
            try:
                o = json.loads(ln); n += 1
                for l in o.get("labels", []): c[l] += 1
            except Exception: pass
        print(f"{os.path.relpath(p, labels)}  lines={n}  {dict(c.most_common(6))}")

print("\n== GATHER LOG FILES THAT WE CAN PARSE (size, parse rate on first 3000 lines) ==")
for dp, _, fns in os.walk(gather):
    if "logs" not in dp.split(os.sep): continue
    for fn in sorted(fns):
        low = fn.lower()
        if not ("access" in low or "auth" in low): continue
        p = os.path.join(dp, fn); sz = os.path.getsize(p)
        if sz == 0: continue
        parser = parse_auth_line if "auth" in low else apache
        tot = ok = 0; sample = ""
        for line in open(p, errors="replace"):
            tot += 1
            if parser(line, a.year): ok += 1
            elif not sample: sample = line.strip()[:140]
            if tot >= 3000: break
        print(f"{sz/1e6:8.2f} MB {os.path.relpath(p, gather)}  parsed {ok}/{tot}" + (f"   unparsed sample: {sample}" if ok < tot and ok == 0 else ""))

print("\n== LABELLED LINES THAT ARE PARSEABLE FAILURE EVENTS WITH A SOURCE IP ==")
for dp, _, fns in os.walk(labels):
    for fn in sorted(fns):
        lp = os.path.join(dp, fn); rel = os.path.relpath(lp, labels); gp = os.path.join(gather, rel); low = fn.lower()
        if not os.path.exists(gp): print(rel, "-> no matching gather file"); continue
        parser = parse_auth_line if "auth" in low else (apache if "access" in low and "horde" not in low else None)
        lab = load_labels(lp)
        if parser is None: print(f"{rel}: labelled lines={len(lab)} (parser not supported for this log type)"); continue
        n_ok = n_fail = 0; ips = set()
        for i, line in enumerate(open(gp, errors="replace"), start=1):
            if i in lab:
                r = parser(line, a.year)
                if r:
                    n_ok += 1
                    if r[2]: n_fail += 1; ips.add(r[1])
        print(f"{rel}: labelled lines={len(lab)} parseable={n_ok} failure-events={n_fail} distinct attacker IPs={len(ips)} {sorted(ips)[:5]}")
