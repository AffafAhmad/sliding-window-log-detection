"""Convert AIT log file(s) (+ labels) into a compact .npz for run_real.py.

Easiest (auto-discovers rotated vhost logs and their label files):
  python ait_to_npz.py --kind apache --fail-4xx --root "F:\\ait_extracted\\russellmitchell" --host intranet_server \\
      --pattern "*access.log*" --sim-start "2022-01-21 00:00" --sim-end "2022-01-25 00:00" --out rm_intranet.npz
Or explicit single file:  --log <file> --labels <file>
"""
import argparse, json, numpy as np
from real_data import build_stream, parse_auth_line, make_apache_parser, parse_utc, discover

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["auth", "apache"], required=True)
ap.add_argument("--root"); ap.add_argument("--host"); ap.add_argument("--pattern", default="*access.log*")
ap.add_argument("--log"); ap.add_argument("--labels", default=None)
ap.add_argument("--year", type=int, default=2022)
ap.add_argument("--login-regex", default=None); ap.add_argument("--only-login", action="store_true")
ap.add_argument("--fail-4xx", action="store_true", help="apache: count every 4xx response as a failure")
ap.add_argument("--sim-start", default=None, help="e.g. \"2022-01-21 00:00\" (UTC)"); ap.add_argument("--sim-end", default=None)
ap.add_argument("--min-attack-events", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
parser = parse_auth_line if a.kind == "auth" else make_apache_parser(a.login_regex, a.only_login, a.fail_4xx)
if a.root and a.host:
    pairs = discover(a.root, a.host, a.pattern)
    if not pairs: raise SystemExit("no files matched under gather/%s/logs for pattern %s" % (a.host, a.pattern))
    for g, l in pairs: print("using", g, "| labels:", "yes" if l else "none")
    logs, labs = [g for g, _ in pairs], [l for _, l in pairs]
else:
    logs, labs = [a.log], [a.labels]
win = (parse_utc(a.sim_start), parse_utc(a.sim_end)) if a.sim_start and a.sim_end else None
st = build_stream(logs, labs, parser, a.year, a.min_attack_events, win)
np.savez_compressed(a.out, T=st["T"], K=st["K"], F=st["F"],
                    episodes=json.dumps(st["episodes"]), meta=json.dumps(st["meta"]))
print(json.dumps(st["meta"], indent=1))
if st["meta"]["n_episodes"] == 0:
    print("\nWARNING: no evaluable attacker keys (labelled failure events with a source IP).\n"
          "Try another host/log, or lower --min-attack-events, before running experiments.")
