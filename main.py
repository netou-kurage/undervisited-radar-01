#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON (games with 14 days of daily visits) and writes
{"ranked": [...]} with at most 10 eligible game ids (visits < 25,000)
most likely to pass 100,000 total visits within the next 30 days.

Method (fitted offline on the 12 public practice snapshots):
  * Per game, fit a log-linear trend on its non-zero days only (launch
    ramps and one-day spikes no longer poison the slope), plus freshness
    features (recent 3-day vs earlier 11-day level, last day vs peak,
    days since peak) and engagement quality (favorites/visits, session
    length), with a separate interaction for brand-new games.
  * A logistic regression turns the features into a breakout probability.
  * The list length k (0..10) is chosen by maximising the exact expected
    rank-discounted score under independent Bernoulli probabilities
    (Poisson-binomial distribution of the total breakout count, with
    leave-one-out distributions for the top-10 picks).
  * A week-level gate outputs an empty list when the week looks like a
    no-breakout week: platform drift (established games' recent vs early
    daily visits) below 0.935, median eligible-game slope below -0.010,
    and at most 6 high-R2 growers.

Pure standard library, deterministic, no randomness.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on all 12 practice snapshots
# (2325 eligible games, 68 breakouts; L2 = 3.0; LOWO-validated).
# W[0] is the intercept, W[1..18] match the 18 features in
# `game_features`, in order.
W = [-6.143103, 1.149310, 1.025875, 0.149030, -1.095401, 0.464411, 0.252848, -0.216070, -0.694249, 0.378466, -0.367522, -0.211355, -0.020670, 0.466611, 0.058845, 0.606910, 0.062399, -0.058169, 0.185030]
MU = [4.749703, 0.015156, 0.384771, 3.323251, 0.052467, 13.898710, 3.572775, 0.643601, 0.852258, 4.568441, 0.120216, 0.409214, 1.082407, 0.249686, 0.677333, 0.390200, 0.066152, 0.170039]
SD = [1.494881, 0.077388, 0.335230, 1.562479, 0.029847, 7.748136, 1.581743, 0.814483, 0.287697, 1.663157, 0.195407, 0.299962, 0.187085, 0.805412, 0.269529, 0.336585, 0.205984, 0.522828]

WTS = [1.0 / math.log2(i + 2) for i in range(10)]  # rank weights
DEN = [sum(WTS[:m]) for m in range(11)]  # score denominators


def linreg(xs, ys):
    """Least-squares line y ~ a + b*x; returns (a, b, r2)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return a, b, r2


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def game_features(g, drift):
    """18 features for one eligible game, in the order W expects."""
    d = g["daily_visits"]
    n = len(d)
    v = g["visits"]
    nz_idx = [i for i, y in enumerate(d) if y > 0]
    nz = len(nz_idx)
    xs = list(range(n))
    ly = [math.log(y + 1) for y in d]
    _a, b, r2 = linreg(xs, ly)
    if nz >= 2:
        a3, b3, r2c = linreg(nz_idx, [math.log(d[i] + 1) for i in nz_idx])
        fit_nz = math.exp(a3 + b3 * (n - 1))
        # A slope from 2-3 points is mostly noise (R2=1.0 for 2 points by
        # construction): shrink it by its OLS design variance Sxx.
        mx_nz = sum(nz_idx) / nz
        sxx = sum((x - mx_nz) ** 2 for x in nz_idx)
        b3 = b3 * sxx / (sxx + 3.0)
        if nz < 3:
            r2c = 0.0
    else:
        b3, r2c = 0.0, 0.0
        fit_nz = float(d[-1]) if d else 0.0
    last3 = sum(d[-3:]) / 3.0 if n >= 3 else (sum(d) / n if n else 0.0)
    med3 = sorted(d[-3:])[1] if n >= 3 else (d[-1] if d else 0.0)
    med_all = sorted(d)[n // 2] if n else 0
    mxd = max(d) if d else 0
    spike = mxd / med_all if med_all else 0.0
    gap = 100000 - v
    need_nz = gap / (30.0 * fit_nz) if fit_nz > 0 else 99.0
    prev11 = sum(d[:11]) / 11.0 if n >= 11 else (sum(d) / n if n else 0.0)
    recency = last3 / prev11 if prev11 > 0 else 1.0
    last_over_max = d[-1] / mxd if mxd else 0.0
    days_since_max = (n - 1 - d.index(mxd)) if d else 0
    fav = g["favorites"] / v if v else 0.0
    sess = g["avg_session_min"]
    is_new = 1.0 if nz <= 4 else 0.0
    return [
        math.log(fit_nz + 1.0),
        clip(b3, -0.2, 0.6),
        r2c,
        math.log(max(need_nz, 0.05)),
        fav,
        sess,
        math.log(max(g["days_since_release"], 1)),
        math.log(spike) if spike > 0 else 0.0,
        nz / 14.0,
        math.log(med3 + 1.0),
        clip(b, -0.2, 0.6),
        r2,
        drift,
        math.log(max(recency, 0.05)),
        last_over_max,
        days_since_max / 14.0,
        is_new * fav * 10.0,
        is_new * sess / 10.0,
    ]


def predict_prob(feats):
    z = W[0]
    for wi, fi, mui, sdi in zip(W[1:], feats, MU, SD):
        z += wi * (fi - mui) / sdi
    z = clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


def week_stats(games):
    """Platform drift + eligible-game slope median + high-R2 grower count."""
    est = [g for g in games if g["visits"] >= 25000]
    drift = 1.0
    if est:
        n = len(est[0]["daily_visits"])
        tot = [sum(g["daily_visits"][t] for g in est) for t in range(n)]
        first7 = sum(tot[:7]) / 7.0
        last3 = sum(tot[-3:]) / 3.0
        drift = last3 / first7 if first7 else 1.0
    slopes = []
    r2hi = 0
    for g in games:
        if g["visits"] >= 25000:
            continue
        d = g["daily_visits"]
        nz_idx = [i for i, y in enumerate(d) if y > 0]
        if len(nz_idx) >= 2:
            _a, b3, r2c = linreg(nz_idx, [math.log(d[i] + 1) for i in nz_idx])
        else:
            b3, r2c = 0.0, 0.0
        slopes.append(b3)
        if r2c > 0.8 and b3 > 0.1:
            r2hi += 1
    slopes.sort()
    med_slope = slopes[len(slopes) // 2] if slopes else 0.0
    return drift, med_slope, r2hi


def poisson_binomial(ps, cap=40):
    """Distribution of the sum of independent Bernoulli(ps), truncated."""
    dist = [1.0]
    for p in ps:
        nd = [0.0] * min(len(dist) + 1, cap + 1)
        for m, pr in enumerate(dist):
            nd[m] += pr * (1.0 - p)
            if m + 1 < len(nd):
                nd[m + 1] += pr * p
        dist = nd
    return dist


def expected_scores(p_sorted):
    """Exact E[score(k)] for k = 0..10 under independent Bernoulli(p).

    For k = 0 the score is 1 iff no game breaks out.  For k >= 1, by
    linearity over the top-k picks, conditioning on pick j breaking out
    leaves the other games Poisson-binomial, which fixes the denominator
    given the total breakout count.
    """
    ps = list(p_sorted)
    top = ps[:10]
    loo = []
    for j in range(len(top)):
        loo.append(poisson_binomial(ps[:j] + ps[j + 1:]))
    full = poisson_binomial(ps)
    evs = [full[0] if full else 1.0]
    for k in range(1, 11):
        ev = 0.0
        for j in range(min(k, len(top))):
            pj = top[j]
            s = 0.0
            for m1, pr in enumerate(loo[j]):
                m = m1 + 1
                s += pr / DEN[max(k, min(m, 10))]
            ev += WTS[j] * pj * s
        evs.append(ev)
    return evs


def rank_games(snap):
    games = snap["games"]
    drift, med_slope, r2hi = week_stats(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        p = predict_prob(game_features(g, drift))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    ranked = [gid for _p, gid in scored]
    probs = [p for p, _gid in scored]
    # Tiny eligible pool (the brief's 2-game example): the week-level
    # statistics are meaningless with a handful of games, so fall back
    # to naming every game whose probability clears a low bar.
    if len(scored) <= 10:
        return [gid for p, gid in scored if p >= 0.15][:10]
    # No-breakout-week gate: all three week-level signals point to a
    # slower, weaker week than any breakout week in the practice set.
    if drift < 0.935 and med_slope < -0.010 and r2hi <= 6:
        return []
    evs = expected_scores(probs)
    k = max(range(1, 11), key=lambda i: evs[i])
    return ranked[:k]


def resolve_paths(argv):
    """Input path from argv[1] (or /input/*.in); output from argv[2]
    (or /output/<id>.out)."""
    in_path = None
    out_path = None
    if len(argv) > 1:
        cand = argv[1]
        if os.path.isdir(cand):
            ins = sorted(f for f in os.listdir(cand) if f.endswith(".in"))
            if ins:
                in_path = os.path.join(cand, ins[0])
        elif os.path.isfile(cand):
            in_path = cand
    if in_path is None:
        for base in ("/input", "input"):
            if os.path.isdir(base):
                ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
                if ins:
                    in_path = os.path.join(base, ins[0])
                    break
    if len(argv) > 2:
        out_path = argv[2]
    if out_path is None and in_path is not None:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", stem + ".out")
        if not os.path.isdir("/output"):
            out_path = os.path.join("output", stem + ".out")
    return in_path, out_path


def main(argv):
    in_path, out_path = resolve_paths(argv)
    if in_path is None or out_path is None:
        return 1
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_games(snap)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
