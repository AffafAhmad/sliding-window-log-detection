"""Build a tiny AIT-like mock (sshd auth.log + JSON labels) to test the pipeline end-to-end."""
import os, json, random, sys
root = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
random.seed(seed)
os.makedirs(f"{root}/gather/srv/logs/auth", exist_ok=True); os.makedirs(f"{root}/labels/srv/logs/auth", exist_ok=True)
lines, labels = [], []
t = 0
atk = [(f"203.0.113.{i}", random.randint(20000, 60000)) for i in range(1, 7)]
events = []
for s in range(0, 86400, 2):
    if random.random() < 0.6:
        ip = f"10.0.0.{random.randint(1, 40)}"
        events.append((s, ip, random.random() < 0.03, False))
for ip, st in atk:
    for _ in range(80):
        events.append((st + random.randint(0, 900), ip, True, True))
events.sort()
for s, ip, fail, a in events:
    hh, mm, ss = s // 3600, (s % 3600) // 60, s % 60
    msg = f"Failed password for root from {ip} port 5555 ssh2" if fail else f"Accepted password for alice from {ip} port 5555 ssh2"
    lines.append(f"Jan 24 {hh:02d}:{mm:02d}:{ss:02d} srv sshd[100]: {msg}")
    if a: labels.append({"line": len(lines), "labels": ["attacker_vpn"], "rules": {}})
open(f"{root}/gather/srv/logs/auth/auth.log", "w").write("\n".join(lines) + "\n")
open(f"{root}/labels/srv/logs/auth/auth.log", "w").write("\n".join(json.dumps(l) for l in labels) + "\n")
print("mock written:", len(lines), "lines,", len(labels), "labelled")
