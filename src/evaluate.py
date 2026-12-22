"""Run a detector over a stream and score it against ground truth."""
import time
import numpy as np


def run_detector(det, T, K, F):
    t_list, k_list, f_list = T.tolist(), K.tolist(), F.tolist()
    proc = det.process
    t0 = time.perf_counter()
    for t, k, f in zip(t_list, k_list, f_list):
        proc(t, k, f)
    dt = time.perf_counter() - t0
    return dt


def score(det, episodes, n_events, runtime, strict=False):
    """strict=True: an alert on an attacker key OUTSIDE its labelled episode is a
    false alarm. strict=False: such alerts are ignored (neither TP nor FP)."""
    ep = {e[0]: e for e in episodes}
    first_alert = {}
    fp = 0
    fp_outside = 0
    for (ta, k) in det.alerts:
        if k in ep:
            s, e = ep[k][1], ep[k][2]
            if s <= ta <= e:
                first_alert.setdefault(k, ta)
            else:
                fp_outside += 1
        else:
            fp += 1
    if strict:
        fp += fp_outside
    tp = len(first_alert)
    fn = len(ep) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    delays = [first_alert[k] - ep[k][1] for k in first_alert]
    per_class = {}
    for cls in ("fast", "medium", "slow"):
        ks = [k for k, e in ep.items() if e[3] == cls]
        per_class[cls] = (sum(1 for k in ks if k in first_alert) / len(ks)) if ks else float('nan')
    return dict(
        precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn, fp_outside=fp_outside,
        mean_delay=float(np.mean(delays)) if delays else float("nan"),
        throughput=n_events / runtime,
        us_per_event=1e6 * runtime / n_events,
        max_retained=det.max_retained, max_keys=det.max_keys,
        resizes=det.n_resizes, max_expire_burst=det.max_expire_burst,
        recall_fast=per_class["fast"], recall_medium=per_class["medium"],
        recall_slow=per_class["slow"],
    )
