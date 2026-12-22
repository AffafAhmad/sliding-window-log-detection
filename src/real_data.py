"""Parsers and dataset builder for real labelled logs (AIT-style).

Labels follow the AIT-LDS v2 convention: one JSON object per labelled log line,
{"line": <1-based line number in the original log>, "labels": [...], "rules": {...}}.
Unlabelled lines are implicitly normal.  ALWAYS run inspect_ait.py first and check
that the parsers below match your files; adjust the regexes/--fail-rule if not.
"""
import re, json, calendar, datetime as dt
import numpy as np

MONTH = {m: i for i, m in enumerate(calendar.month_abbr) if m}
RE_SYSLOG_TS = re.compile(r"^([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d\d):(\d\d):(\d\d)\s")
RE_IP_FROM = re.compile(r"\bfrom\s+(\d{1,3}(?:\.\d{1,3}){3})\b")
RE_RHOST = re.compile(r"rhost=(\d{1,3}(?:\.\d{1,3}){3})")
RE_APACHE = re.compile(r'^(?:\S+:\d+ )?(\S+) \S+ \S+ \[([^\]]+)\] "(\S+) (\S+)[^"]*" (\d{3}) ')  # optional vhost:port prefix
FAIL_PAT = ("Failed password", "Failed publickey", "authentication failure")


def parse_auth_line(line, year):
    """sshd/PAM line -> (epoch, ip, is_failure) or None."""
    if "sshd" not in line and "pam_unix" not in line:
        return None
    m = RE_SYSLOG_TS.match(line)
    if not m:
        return None
    fail = any(p in line for p in FAIL_PAT)
    ok = "Accepted " in line
    if not (fail or ok):
        return None
    ipm = RE_IP_FROM.search(line) or RE_RHOST.search(line)
    if not ipm:
        return None
    mon, day, hh, mm, ss = m.groups()
    t = dt.datetime(year, MONTH[mon], int(day), int(hh), int(mm), int(ss),
                    tzinfo=dt.timezone.utc).timestamp()
    return t, ipm.group(1), fail


def make_apache_parser(login_regex=None, only_login=False, fail_4xx=False):
    lre = re.compile(login_regex) if login_regex else None

    def parse(line, year=None):
        m = RE_APACHE.match(line)
        if not m:
            return None
        ip, ts, method, path, status = m.groups()
        is_login = bool(lre and lre.search(path))
        if only_login and not is_login:
            return None
        t = dt.datetime.strptime(ts, "%d/%b/%Y:%H:%M:%S %z").timestamp()
        status = int(status)
        fail = (status in (401, 403)
                or (fail_4xx and 400 <= status < 500)
                or (is_login and method == "POST" and status not in (301, 302, 303)))
        return t, ip, fail
    return parse


def load_labels(path):
    lab = {}
    with open(path, "r", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                o = json.loads(ln)
            except json.JSONDecodeError:
                continue
            lab[int(o["line"])] = o.get("labels", [])
    return lab


def discover(root, host, pattern="*access.log*"):
    """Find gather/<host>/logs/**/<pattern> and its mirrored label file (may not exist)."""
    import fnmatch, os
    base = os.path.join(root, "gather", host, "logs")
    out = []
    for dp, _, fns in os.walk(base):
        for fn in sorted(fns):
            if fnmatch.fnmatch(fn, pattern) and "error" not in fn.lower():
                gp = os.path.join(dp, fn)
                lp = os.path.join(root, "labels", os.path.relpath(gp, os.path.join(root, "gather")))
                out.append((gp, lp if os.path.exists(lp) else None))
    return out


def build_stream(log_paths, label_paths, parser, year=2022, min_attack_events=3, window=None):
    """Merge one or more (log, label) file pairs into ONE chronological stream.
    Labels refer to line numbers of their own file.  Keys = source IPs -> ints."""
    if isinstance(log_paths, str):
        log_paths, label_paths = [log_paths], [label_paths]
    ip_id, ts, ks, fs, lab_flags = {}, [], [], [], []
    n_labeled_lines = 0
    for log_path, label_path in zip(log_paths, label_paths):
        labels = load_labels(label_path) if label_path else {}
        n_labeled_lines += len(labels)
        with open(log_path, "r", errors="replace") as fh:
            for i, line in enumerate(fh, start=1):
                r = parser(line, year)
                if r is None:
                    continue
                t, ip, f = r
                if window and not (window[0] <= t <= window[1]):
                    continue            # outside the simulation time (AIT recommends this)
                ts.append(t); ks.append(ip_id.setdefault(ip, len(ip_id))); fs.append(f)
                lab_flags.append(i in labels)
    T = np.array(ts); K = np.array(ks); F = np.array(fs, dtype=bool); L = np.array(lab_flags, dtype=bool)
    order = np.argsort(T, kind="stable")
    T, K, F, L = T[order], K[order], F[order], L[order]
    episodes, atk = [], {}
    for t, k, f, l in zip(T.tolist(), K.tolist(), F.tolist(), L.tolist()):
        if l and f:
            a = atk.setdefault(k, [t, t, 0]); a[1] = t; a[2] += 1
    for k, (s0, e0, n) in atk.items():
        if n >= min_attack_events:
            episodes.append((int(k), s0, e0, "real"))
    meta = dict(n_files=len(log_paths), n_events=int(len(T)), n_failures=int(F.sum()), n_keys=len(ip_id),
                n_labeled_lines=n_labeled_lines, n_labeled_parsed_events=int(L.sum()),
                n_labeled_failure_events=int((L & F).sum()), n_episodes=len(episodes),
                duration_s=float(T[-1] - T[0]) if len(T) else 0.0)
    return dict(T=T, K=K, F=F, episodes=episodes, meta=meta)


def parse_utc(s):
    """'2022-01-21 00:00' -> epoch seconds (UTC)."""
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp()
