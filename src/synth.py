"""Synthetic authentication-event stream with controlled ground truth.

Benign traffic: non-homogeneous Poisson arrivals (slow drift + sudden bursts),
Zipf-distributed account/source keys, low failure probability, plus a few
"noisy" keys (e.g. a NAT gateway or misconfigured service) with a high benign
failure probability -- the main source of false positives at high rates.

Attacks: brute-force episodes from dedicated attacker keys at fast / medium /
slow (low-and-slow) failure rates.  Ground truth = list of (key, start, end).
"""
import numpy as np

ATTACK_RATES = {"fast": 1.0, "medium": 0.3, "slow": 0.1}   # failures / second


def make_stream(seed, duration=4 * 3600, base_rate=3.0, n_users=800,
                n_noisy=5, p_fail=0.02, p_fail_noisy=0.10,
                n_bursts=4, burst_len=180, burst_factor=10.0,
                n_quiet=0, quiet_len=1800, quiet_factor=0.03,
                attacks_per_class=10, attack_len=600, mask_frac=0.0):
    rng = np.random.default_rng(seed)
    secs = np.arange(duration)

    # --- arrival-rate profile: slow drift + bursts -------------------------
    lam = base_rate * (1 + 0.5 * np.sin(2 * np.pi * secs / duration + rng.uniform(0, 6.28)))
    burst_starts = rng.integers(600, duration - burst_len - 600, n_bursts)
    for b in burst_starts:
        lam[b:b + burst_len] *= burst_factor

    for q in rng.integers(600, duration - quiet_len - 600, n_quiet):
        lam[q:q + quiet_len] *= quiet_factor

    counts = rng.poisson(lam)
    n = counts.sum()
    t = np.repeat(secs, counts) + rng.random(n)

    # --- benign keys (Zipf popularity) -------------------------------------
    w = 1.0 / np.arange(1, n_users + 1) ** 1.1
    w /= w.sum()
    keys = rng.choice(n_users, size=n, p=w)
    noisy = np.arange(2, 2 + n_noisy)             # reasonably popular keys
    pf = np.full(n_users, p_fail)
    pf[noisy] = p_fail_noisy
    fails = rng.random(n) < pf[keys]

    # --- attack episodes ----------------------------------------------------
    ev_t, ev_k = [t], [keys]
    ev_f = [fails]
    episodes = []
    aid = 0
    for cls, rate in ATTACK_RATES.items():
        for _ in range(attacks_per_class):
            start = rng.uniform(300, duration - attack_len - 300)
            if len(burst_starts) and rng.random() < mask_frac:
                # attacker hides inside a traffic burst ("burst-masked" attack)
                start = min(rng.choice(burst_starts) + rng.uniform(0, 30),
                            duration - attack_len - 10)
            end = start + attack_len
            m = rng.poisson(rate * attack_len)
            at = np.sort(rng.uniform(start, end, m))
            key = 10_000 + aid
            aid += 1
            ev_t.append(at)
            ev_k.append(np.full(m, key))
            ev_f.append(np.ones(m, dtype=bool))
            episodes.append((key, start, end, cls))

    T = np.concatenate(ev_t)
    K = np.concatenate(ev_k)
    F = np.concatenate(ev_f)
    order = np.argsort(T, kind="stable")
    return T[order], K[order], F[order], episodes


def attack_keys(episodes):
    return {e[0]: e for e in episodes}


# Pre-declared scenarios (regimes) used throughout the experiments.
SCENARIOS = {
    "stable":  dict(n_bursts=0, n_quiet=0),
    "bursty":  dict(n_bursts=4, burst_factor=10.0, n_quiet=0),
    "extreme": dict(n_bursts=4, burst_factor=30.0, n_quiet=2, quiet_factor=0.03),
    "masked":  dict(n_bursts=4, burst_len=600, burst_factor=15.0, n_quiet=0, mask_frac=0.6),
}


def make_spray_stream(seed, duration=7200, n_campaigns=8, ips_per=40,
                      rate_per_ip=0.02, camp_len=600, **kw):
    """Distributed (spraying-style) campaigns: each campaign uses `ips_per`
    source IPs from one subnet, each at a LOW per-IP failure rate, so no
    single IP looks suspicious but the subnet aggregate does.

    Returns T, K_ip, K_subnet, F, episodes  (episode key = campaign id 1000+c)
    Benign IPs are 0..799, benign subnet = ip//16; campaign IPs are
    100000 + c*1000 + j with subnet/campaign id 1000 + c.
    """
    kw = dict(SCENARIOS["bursty"], **kw)
    T, K, F, _ = make_stream(seed, duration=duration, attacks_per_class=0, **kw)
    rng = np.random.default_rng(seed + 7919)
    ts, ks, fs, episodes = [T], [K], [F], []
    for c in range(n_campaigns):
        start = rng.uniform(300, duration - camp_len - 300)
        episodes.append((1000 + c, start, start + camp_len, "spray"))
        for j in range(ips_per):
            m = rng.poisson(rate_per_ip * camp_len)
            ts.append(np.sort(rng.uniform(start, start + camp_len, m)))
            ks.append(np.full(m, 100000 + c * 1000 + j))
            fs.append(np.ones(m, dtype=bool))
    T2 = np.concatenate(ts); K2 = np.concatenate(ks); F2 = np.concatenate(fs)
    o = np.argsort(T2, kind="stable")
    T2, K2, F2 = T2[o], K2[o], F2[o]
    Ksub = np.where(K2 < 1000, K2 // 16, 1000 + (K2 - 100000) // 1000)
    return T2, K2, Ksub, F2, episodes


def campaign_of_ip(k):
    return 1000 + (k - 100000) // 1000 if k >= 100000 else k
