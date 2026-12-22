"""Sliding-window detectors for authentication-event streams.

Two orthogonal design axes are studied:

  WINDOW POLICY  -- which events are retained
      FixedCount, FixedTime, SimpleAdaptive, HybridAdaptive (proposed)

  ALERT RULE     -- how the retained events are turned into alerts
      AbsRule      : alert when failures(key) in window >= theta
      RateNormRule : alert when failures(key) in window significantly exceed
                     what the key's own long-run failure RATIO predicts
                     (O(1) per-key exponentially-decayed baseline)

All bookkeeping is O(1) per event (amortised): a deque of retained events,
dicts of per-key failure / event counts inside the window, and (for the
normalised rule) a per-key decayed baseline.
"""
from collections import deque
from math import exp, sqrt


# --------------------------------------------------------------------------
# Alert rules
# --------------------------------------------------------------------------
class AbsRule:
    """Baseline rule: failure count in window >= theta."""
    name = "abs"

    def __init__(self, theta):
        self.min_count = theta

    def fires(self, det, t, k, c):
        return True                      # min_count already checked by caller

    def observe(self, det, t, k, f):
        pass

    def state_size(self):
        return 0


class RateNormRule:
    """Rate-normalised rule.

    Per key we keep exponentially decayed counters (f, n) with time constant
    tau (seconds):  f = decayed #failures, n = decayed #events.  The key's
    long-run failure ratio is smoothed with a prior (p0, a):
            r_k = (f + a*p0) / (n + a)
    Expected failures in the current window = n_win(k) * r_k, so the
    expectation scales with the key's OWN traffic and a busy-but-benign key
    does not alert merely because overall traffic rose.  Alert when
            c >= min_count   and   (c - mu) / sqrt(mu + 1) >= z .
    The baseline is frozen while a key is suspicious (c >= min_count or
    alerted) so an attacker cannot poison its own baseline.
    Idle keys are pruned every `prune_every` events (amortised O(1)).
    """
    name = "ratio"

    def __init__(self, z=4.0, min_count=5, tau=3600.0, p0=0.03, a=20.0,
                 prune_every=50000):
        self.z, self.min_count, self.tau = z, min_count, tau
        self.p0, self.a = p0, a
        self.base = {}                   # key -> [f_decayed, n_decayed, last_t]
        self.prune_every, self._since = prune_every, 0
        self.max_base = 0

    def _ratio(self, k, t):
        s = self.base.get(k)
        if s is None:
            f = n = 0.0
        else:
            d = exp(-(t - s[2]) / self.tau)
            f, n = s[0] * d, s[1] * d
        return (f + self.a * self.p0) / (n + self.a)

    def fires(self, det, t, k, c):
        mu = det.nall[k] * self._ratio(k, t)
        return (c - mu) / sqrt(mu + 1.0) >= self.z

    def observe(self, det, t, k, f):
        if k in det.alerted or det.cnt.get(k, 0) >= self.min_count:
            return                       # frozen: suspected attacker
        s = self.base.get(k)
        if s is None:
            self.base[k] = [1.0 if f else 0.0, 1.0, t]
        else:
            d = exp(-(t - s[2]) / self.tau)
            s[0] = s[0] * d + (1.0 if f else 0.0)
            s[1] = s[1] * d + 1.0
            s[2] = t
        self._since += 1
        if self._since >= self.prune_every:
            self._since = 0
            if len(self.base) > self.max_base:
                self.max_base = len(self.base)
            cut = t - 3 * self.tau
            for kk in [kk for kk, v in self.base.items() if v[2] < cut]:
                del self.base[kk]

    def state_size(self):
        return max(self.max_base, len(self.base))


# --------------------------------------------------------------------------
# Window policies
# --------------------------------------------------------------------------
class WindowDetector:
    name = "base"

    def __init__(self, rule):
        self.rule = rule
        self.dq = deque()
        self.cnt = {}        # key -> failures inside window
        self.nall = {}       # key -> events inside window
        self.alerted = set()
        self.alerts = []     # (time, key)
        self.n_events = 0
        self.max_retained = 0
        self.max_keys = 0
        self.n_resizes = 0
        self.max_expire_burst = 0
        self.total_expired = 0

    def _push(self, t, k, f):
        self.dq.append((t, k, f))
        self.nall[k] = self.nall.get(k, 0) + 1
        if f:
            self.cnt[k] = self.cnt.get(k, 0) + 1

    def _pop(self):
        t, k, f = self.dq.popleft()
        n = self.nall[k] - 1
        if n:
            self.nall[k] = n
        else:
            del self.nall[k]
        if f:
            c = self.cnt[k] - 1
            if c:
                self.cnt[k] = c
            else:
                del self.cnt[k]
            if c < self.rule.min_count:
                self.alerted.discard(k)

    def _expire_older_than(self, cutoff):
        n = 0
        dq = self.dq
        while dq and dq[0][0] <= cutoff:
            self._pop()
            n += 1
        return n

    def _evaluate(self, t, k, f):
        rule = self.rule
        if f:
            c = self.cnt[k]
            if c >= rule.min_count and k not in self.alerted:
                if rule.fires(self, t, k, c):
                    self.alerted.add(k)
                    self.alerts.append((t, k))
        rule.observe(self, t, k, f)

    def _track(self, expired=0):
        self.n_events += 1
        if len(self.dq) > self.max_retained:
            self.max_retained = len(self.dq)
        if len(self.nall) > self.max_keys:
            self.max_keys = len(self.nall)
        if expired > self.max_expire_burst:
            self.max_expire_burst = expired
        self.total_expired += expired

    def process(self, t, k, f):
        raise NotImplementedError


class FixedCount(WindowDetector):
    """Baseline 1: always keep the last N events."""
    name = "fixed-count"

    def __init__(self, rule, N):
        super().__init__(rule)
        self.N = N

    def process(self, t, k, f):
        self._push(t, k, f)
        exp_ = 0
        while len(self.dq) > self.N:
            self._pop(); exp_ += 1
        self._evaluate(t, k, f)
        self._track(exp_)


class FixedTime(WindowDetector):
    """Baseline 2: keep events younger than T seconds (memory unbounded)."""
    name = "fixed-time"

    def __init__(self, rule, T):
        super().__init__(rule)
        self.T = T

    def process(self, t, k, f):
        e = self._expire_older_than(t - self.T)
        self._push(t, k, f)
        self._evaluate(t, k, f)
        self._track(e)


class SimpleAdaptive(WindowDetector):
    """Baseline 3: T = N_target / instantaneous rate (last M arrivals),
    recomputed on every event; no smoothing/hysteresis/clamps/cap."""
    name = "simple-adaptive"

    def __init__(self, rule, N_target, M=50):
        super().__init__(rule)
        self.N_target, self.M = N_target, M
        self.recent = deque()
        self.T = 60.0

    def process(self, t, k, f):
        r = self.recent
        r.append(t)
        if len(r) > self.M:
            r.popleft()
        if len(r) > 1 and r[-1] > r[0]:
            rate = (len(r) - 1) / (r[-1] - r[0])
            newT = min(max(self.N_target / rate, 1e-3), 1e6)
            if newT != self.T:
                self.n_resizes += 1
            self.T = newT
        e = self._expire_older_than(t - self.T)
        self._push(t, k, f)
        self._evaluate(t, k, f)
        self._track(e)


class HybridAdaptive(WindowDetector):
    """Proposed hybrid count/time window with controlled adaptation.

    rate_hat: per-tick EWMA of the arrival rate (gaps decayed in closed form).
    T* = clamp(N_target / rate_hat, T_min, T_max); applied only at tick
    boundaries and only if it moves by more than hysteresis h.
    Hard cap W_max on retained events bounds memory at any rate.
    """
    name = "hybrid-adaptive"

    def __init__(self, rule, N_target, T_min=30.0, T_max=300.0, W_max=5000,
                 alpha=0.2, h=0.25, tick=1.0):
        super().__init__(rule)
        self.N_target, self.T_min, self.T_max = N_target, T_min, T_max
        self.W_max, self.alpha, self.h, self.tick = W_max, alpha, h, tick
        self.T = min(max(60.0, T_min), T_max)
        self.rate = None
        self.tick_end = None
        self.bucket = 0

    def _update_rate(self, t):
        if self.tick_end is None:
            self.tick_end = t + self.tick
            return False
        if t < self.tick_end:
            return False
        m = int((t - self.tick_end) // self.tick) + 1
        sample = self.bucket / self.tick
        if self.rate is None:
            self.rate = sample
        else:
            a = self.alpha
            self.rate = (1 - a) * self.rate + a * sample
            if m > 1:
                self.rate *= (1 - a) ** (m - 1)
        self.bucket = 0
        self.tick_end += m * self.tick
        return True

    def process(self, t, k, f):
        if self._update_rate(t) and self.rate and self.rate > 0:
            target = min(max(self.N_target / self.rate, self.T_min), self.T_max)
            if abs(target - self.T) > self.h * self.T:
                self.T = target
                self.n_resizes += 1
        self.bucket += 1
        e = self._expire_older_than(t - self.T)
        self._push(t, k, f)
        while len(self.dq) > self.W_max:
            self._pop(); e += 1
        self._evaluate(t, k, f)
        self._track(e)
