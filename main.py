#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads every *.in file in MAKEFUN_INPUT_DIR (default /input): one JSON line
with "timestamps" (strictly increasing elapsed days) and "values" (positive
amplitudes). Writes one JSON line {"label": ..., "onset_time": ...} per case
to the matching *.out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (Python standard library only, deterministic):
  * inactive floor readings are separated from active readings with the
    largest gap in sorted log10 values, judged by how the two groups
    interleave in time (sprinkled / sandwiched / leading block + density);
  * isolated sensor glitches are removed (a reading far from both its
    neighbours and from its local median);
  * rules A/B/C of the brief decide insufficient_data;
  * the cleaned series is described by piecewise-linear segmentation
    (binary segmentation on log values, SSE gain vs a BIC-style penalty)
    plus Mann-Kendall trend tests per segment;
  * classification compares the baseline level (median of the first
    readings), the end level, and the peak level of sliding windows:
    a peak far above a recovered end is a spike, an elevated flat end
    is a step, an elevated end that is still rising is a rise;
  * onset is the segment boundary of the change: the first steep
    segment for a rise (with its short elevated predecessor), the first
    persistent level jump for a step, the spike segment for a spike.
"""

import json
import math
import os
import sys


def median(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return float("nan")
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def floor_split(t, v):
    """Split readings into inactive-floor (low) vs active (high).

    Returns (is_floor, threshold) where threshold is a log10 value; active
    readings are those with log10(value) > threshold. A split is a floor
    only when the time pattern says so: sprinkled low readings, a low
    block sandwiched in high readings, or a leading low block that is
    much lower and sparser than the high readings.
    """
    y = [math.log10(x) for x in v]
    n = len(y)
    if n < 5:
        return False, None
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    best = None
    for k in range(2, n - 2):
        g = sy[k + 1] - sy[k]
        if best is None or g > best[0]:
            best = (g, k)
    g, k = best
    if g < 0.15:
        return False, None
    thr = 0.5 * (sy[k] + sy[k + 1])
    low = [i for i in range(n) if y[i] <= thr]
    high = [i for i in range(n) if y[i] > thr]
    if len(low) < 3 or len(high) < 4:
        return False, None
    lowset = set(low)
    groups = [0 if i in lowset else 1 for i in range(n)]
    trans = sum(1 for a, b in zip(groups, groups[1:]) if a != b)
    ratio = median([v[i] for i in low]) / median([v[i] for i in high])
    runs = []
    s = 0
    for i in range(1, n + 1):
        if i == n or groups[i] != groups[s]:
            runs.append((groups[s], s, i - 1))
            s = i
    is_floor = False
    if trans >= 4:
        is_floor = True
    elif trans == 2:
        if runs[1][0] == 0:
            is_floor = True  # high-low-high: a floor block in the middle
        else:
            # low-high-low: a spike, or floor at both ends
            hs = t[runs[1][2]] - t[runs[1][1]]
            frac = hs / (t[-1] - t[0]) if t[-1] > t[0] else 0.0
            is_floor = frac >= 0.4 and ratio < 0.08
    elif trans == 1:
        lt = [t[i] for i in low]
        ht = [t[i] for i in high]
        lspan = max(lt[-1] - lt[0], 1e-9)
        hspan = max(ht[-1] - ht[0], 1e-9)
        ldens = len(lt) / lspan
        hdens = len(ht) / hspan
        is_floor = ratio < 0.1 and (ldens < 0.6 * hdens or ratio < 0.04)
    return is_floor, thr


def glitch_mask(y):
    """Mark isolated readings: far from the local median and from both
    immediate neighbours (so a genuine step, ramp or multi-reading spike
    is never flagged)."""
    n = len(y)
    bad = [False] * n
    for i in range(n):
        lo = max(0, i - 4)
        hi = min(n, i + 5)
        win = [y[j] for j in range(lo, hi) if j != i]
        if abs(y[i] - median(win)) <= 0.4:
            continue
        left_far = (i == 0) or abs(y[i] - y[i - 1]) > 0.35
        right_far = (i == n - 1) or abs(y[i] - y[i + 1]) > 0.35
        if left_far and right_far:
            bad[i] = True
    return bad


def theil_sen(ts, ys, m=80):
    """Median pairwise slope (log value per day) on a deterministic
    subsample of at most m points."""
    n = len(ts)
    if n < 2:
        return 0.0
    if n > m:
        step = n / m
        idx = sorted(set(int(j * step) for j in range(m)))
    else:
        idx = list(range(n))
    slopes = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if ts[j] > ts[i]:
                slopes.append((ys[j] - ys[i]) / (ts[j] - ts[i]))
    return median(slopes) if slopes else 0.0


def mk_z(ys, m=150):
    """Mann-Kendall Z for a monotone trend, on a deterministic subsample
    of at most m points (S is counted exactly on the subsample)."""
    n = len(ys)
    if n < 3:
        return 0.0
    if n > m:
        step = n / m
        idx = sorted(set(int(j * step) for j in range(m)))
        ys = [ys[i] for i in idx]
        n = len(ys)
    s = 0
    for a in range(n):
        for b in range(a + 1, n):
            if ys[b] > ys[a]:
                s += 1
            elif ys[b] < ys[a]:
                s -= 1
    var = n * (n - 1) * (2 * n + 5) / 18.0
    return s / math.sqrt(var) if var > 0 else 0.0


def segment(ct, cy, sigma):
    """Binary segmentation of log values; returns [(lo, hi), ...] index
    ranges, adjacent segments with near-equal levels merged."""
    n = len(cy)
    if n < 8:
        return [(0, n)]
    P = [0.0] * (n + 1)
    Q = [0.0] * (n + 1)
    for i, y in enumerate(cy):
        P[i + 1] = P[i] + y
        Q[i + 1] = Q[i] + y * y

    def sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = P[b] - P[a]
        return (Q[b] - Q[a]) - s * s / m

    min_seg = max(4, n // 500)
    sig2 = max(sigma * sigma, 1e-12)
    penalty = 3.5 * sig2 * math.log(max(n, 3))
    cuts = []

    def rec(lo, hi, depth):
        if depth >= 4 or hi - lo < 2 * min_seg:
            return
        base = sse(lo, hi)
        best_k, best_gain = -1, 0.0
        plo, qlo = P[lo], Q[lo]
        phi, qhi = P[hi], Q[hi]
        for k in range(lo + min_seg, hi - min_seg + 1):
            m1 = k - lo
            s1 = P[k] - plo
            e1 = (Q[k] - qlo) - s1 * s1 / m1
            m2 = hi - k
            s2 = phi - P[k]
            e2 = (qhi - Q[k]) - s2 * s2 / m2
            g = base - e1 - e2
            if g > best_gain:
                best_gain, best_k = g, k
        if best_k < 0 or best_gain <= penalty:
            return
        ml = (P[best_k] - P[lo]) / (best_k - lo)
        mr = (P[hi] - P[best_k]) / (hi - best_k)
        if abs(mr - ml) < 0.03:
            return
        cuts.append(best_k)
        rec(lo, best_k, depth + 1)
        rec(best_k, hi, depth + 1)

    rec(0, n, 0)
    cuts.sort()
    bounds = [0] + cuts + [n]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    def level(a, b):
        return median(cy[a:b])

    merged = [segs[0]]
    for s in segs[1:]:
        a0, b0 = merged[-1]
        mthr = max(0.05, 3.0 * sigma / math.sqrt(min(b0 - a0, s[1] - s[0])))
        if abs(level(a0, b0) - level(s[0], s[1])) < mthr:
            merged[-1] = (a0, s[1])
        else:
            merged.append(s)
    return merged


def seg_features(ct, cy, segs):
    out = []
    for (a, b) in segs:
        ys = cy[a:b]
        ts = ct[a:b]
        span = ts[-1] - ts[0] if len(ts) > 1 else 0.0
        out.append({
            "a": a, "b": b, "n": b - a,
            "t0": ts[0], "t1": ts[-1],
            "level": median(ys),
            "slope": theil_sen(ts, ys) if span >= 2.0 else 0.0,
            "mkz": mk_z(ys),
        })
    return out


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    pairs = sorted(zip(t, v))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    if any((not math.isfinite(x)) or x <= 0 for x in v):
        return "insufficient_data", None
    if any((not math.isfinite(x)) for x in t):
        return "insufficient_data", None

    is_floor, fthr = floor_split(t, v)
    if is_floor:
        act = [(t[i], v[i]) for i in range(n) if math.log10(v[i]) > fthr]
    else:
        act = list(zip(t, v))
    at = [a[0] for a in act]
    ay = [math.log10(a[1]) for a in act]
    # Rules A / B use active readings, glitches included.
    if len(act) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None

    bad = glitch_mask(ay)
    ct = [at[i] for i in range(len(at)) if not bad[i]]
    cy = [ay[i] for i in range(len(at)) if not bad[i]]
    cn = len(ct)
    if cn < 8:
        return "insufficient_data", None

    w0 = max(8, cn // 6)
    B = median(cy[:w0])
    E = median(cy[-w0:])
    diffs = [abs(cy[i + 1] - cy[i]) for i in range(cn - 1)]
    sig = median(diffs) / 0.9539 if diffs else 0.0
    thr = max(0.06, 5.0 * sig / math.sqrt(w0))
    # Baseline not establishable (an early departure contaminates it).
    if cn >= 12:
        m1 = median(cy[:6])
        m2 = median(cy[6:12])
        if abs(m2 - m1) > thr and m2 > m1:
            return "insufficient_data", None

    # Peak level over sliding 7-reading windows (median per window,
    # robust to a single glitchy reading inside the window).
    peak = -1e18
    pstep = 1 if cn <= 3000 else 3
    for i in range(0, cn, pstep):
        w = cy[i:i + 7]
        if len(w) >= 3:
            m = median(w)
            if m > peak:
                peak = m
    dE = E - B
    dP = peak - B

    # Is the end still rising? Slope over a window spanning >= 14 days.
    j = cn - 1
    while j > 0 and (ct[-1] - ct[j] < 14 or cn - j < 8):
        j -= 1
    if ct[-1] - ct[j] >= 7:
        ets = theil_sen(ct[j:], cy[j:])
        ez = mk_z(cy[j:])
    else:
        ets, ez = 0.0, 0.0
    rising = ets > 0.001 and ez > 2.0

    segs = seg_features(ct, cy, segment(ct, cy, sig))

    # Fallback onset: first window whose median departs from baseline
    # and stays departed (or a sustained, substantial elevated run).
    scan_onset = None
    scan_idx = None
    for i in range(w0, cn, pstep):
        w = cy[i:i + 7]
        if len(w) < 3 or median(w) - B <= thr:
            continue
        w2 = cy[i + 7:i + 14]
        ok2 = len(w2) >= 3 and median(w2) - B > thr * 0.5
        ok_spike = False
        if not ok2:
            run = []
            k = i
            while k < cn and cy[k] > B + thr * 0.5:
                run.append(k)
                k += 1
            if len(run) >= 4 and ct[run[-1]] - ct[run[0]] >= 1.5:
                if max(cy[r] for r in run) - B > 0.2 and i >= 6 and ct[i] - ct[0] >= 10:
                    ok_spike = True
        if ok2 or ok_spike:
            scan_idx = i
            break
    if scan_idx is not None:
        for j2 in range(max(0, scan_idx - 4), cn):
            if cy[j2] > B + thr * 0.5:
                w = cy[j2:j2 + 7]
                if len(w) >= 3 and median(w) - B > thr:
                    scan_onset = ct[j2]
                    scan_idx = j2
                    break
        if scan_onset is None:
            scan_onset = ct[scan_idx]

    # Classification: a spike (peak far above a recovered end) first.
    label = "no_change"
    if dP > thr and scan_onset is not None:
        sustained = any(s["level"] - B > thr and s["n"] >= 4
                        and (s["t1"] - s["t0"]) >= 1.5 for s in segs)
        if sustained and dE < 0.6 * dP and (peak - E) > thr:
            label = "spike_recovery"
    if label == "no_change" and dE > thr and scan_onset is not None:
        label = "sustained_rise" if rising else "step_stable"
    if label == "no_change":
        return "no_change", None

    # Onset from the segments, falling back to the scan.
    onset = None
    if label == "spike_recovery":
        for s in segs:
            if s["level"] - B > thr and s["n"] >= 4 and (s["t1"] - s["t0"]) >= 1.5:
                onset = s["t0"]
                break
    elif label == "step_stable":
        for idx in range(1, len(segs)):
            s = segs[idx]
            if s["level"] - B > thr:
                if all(x["level"] > B + thr * 0.5 for x in segs[idx:]):
                    onset = s["t0"]
                    break
    elif label == "sustained_rise":
        later = segs[1:]
        slopes = sorted(s["slope"] for s in later if s["slope"] > 0)
        med_slope = median(slopes) if slopes else 0.0
        sthr = max(0.0015, min(0.012, 0.4 * med_slope))
        for idx, s in enumerate(later):
            if s["slope"] > sthr and s["mkz"] > 1.0 and s["level"] > B + thr:
                onset = s["t0"]
                if idx > 0:
                    prev = later[idx - 1]
                    if (prev["level"] > B + thr * 0.5
                            and prev["level"] < s["level"]
                            and (prev["t1"] - prev["t0"]) <= 14):
                        onset = prev["t0"]
                break
    if onset is None:
        onset = scan_onset

    # Confirmation (rule A/B already passed): at least 6 active readings
    # strictly before onset spanning >= 10 days, at least 7 at/after
    # onset spanning >= 14 days; otherwise insufficient_data.
    pre = [a for a in at if a < onset]
    post = [a for a in at if a >= onset]
    if len(pre) < 6 or (pre[-1] - pre[0] if len(pre) > 1 else 0) < 10:
        return "insufficient_data", None
    if len(post) < 7 or (post[-1] - post[0] if len(post) > 1 else 0) < 14:
        return "insufficient_data", None
    # Rule C: a departure only at the very end with 2-5 elevated
    # readings and under 7 days from the midpoint to the last reading.
    oi = next((i for i in range(cn) if ct[i] == onset), None)
    if oi is not None:
        tail = [k for k in range(oi, cn) if cy[k] > B + thr * 0.5]
        if 2 <= len(tail) <= 5:
            t_last = at[-1]
            t_pre = pre[-1]
            t_first = ct[tail[0]]
            if t_last - 0.5 * (t_pre + t_first) < 7:
                return "insufficient_data", None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
        os.chmod(out_path, 0o644)
    return 0


if __name__ == "__main__":
    sys.exit(main())
