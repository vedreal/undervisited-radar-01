#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout games.

Reads one snapshot JSON from /input/<id>.in and writes a ranked shortlist
of at most 10 eligible game ids (visits < 25,000) to /output/<id>.out.

Method (fitted offline on the kit's 12 public practice snapshots):
  * per game, a logistic model over growth/quality features (log-linear
    daily-visits slope, recent-7-day slope, fit quality, favorites share,
    session length, age, projected 30-day visits vs the 100k target, ...),
    giving P(breakout);
  * the whole snapshot's week kind is read off the share of games whose
    second-half daily visits beat their first half (viral weeks drift up,
    quiet weeks are middling, dead weeks drift down). The week kind scales
    every game's probability: a dead week scales them to zero, so the
    program answers with an empty list, which is the only passing answer
    when nothing breaks out;
  * the list length (0..10) is chosen to maximise the expected checker
    score, where the number of breakouts is modelled as Poisson-binomial
    over the adjusted probabilities.

Fully deterministic: no network, no randomness, no clock, ties broken by
game id. Pure standard library.
"""

import json
import math
import os

# --- fitted logistic model (trained on the 12 public practice snapshots) ---
# Features, in order:
#   log_last, slope_r2, slope7, r2, fav, sess, log_age,
#   log_proj7_need, log_proj3_need, nz, rec37, last_over_max, accel
MU = [4.727516, 0.007483, 0.014552, 0.384775, 0.052467, 13.89871,
      3.572775, -3.10283, -3.237969, 11.931613, 1.182269, 0.677333,
      -0.000699]
SD = [1.571009, 0.065802, 0.143073, 0.335252, 0.029847, 7.748136,
      1.581743, 1.819615, 1.713063, 4.02776, 0.489785, 0.269529,
      0.108177]
# W[0] is the intercept; W[1:] are the feature weights.
W = [-5.766249, 0.733654, 0.935476, -0.672151, 0.001635, 0.394342,
     0.336475, -0.429971, 0.398559, 0.565068, 0.405996, 0.207316,
     0.755345, -0.214373]

# Week-kind probability multipliers, keyed by the share of games whose
# second-half daily visits exceed their first half (frac_up):
#   frac_up < 0.40 -> dead week, nothing breaks out
#   0.40..0.55     -> quiet week (2-4 breakouts)
#   0.55..0.75     -> normal week (4-8 breakouts)
#   >= 0.75        -> viral week (11-18 breakouts)
MULT_NOTHING = 0.0
MULT_QUIET = 0.6
MULT_NORMAL = 0.9
MULT_VIRAL = 1.7

# Checker score weights: rank i (0-based) earns 1 / log2(i + 2).
WGT = [1.0 / math.log2(i + 2) for i in range(10)]


def _logslope(days, offset=0):
    """Log-linear slope and R^2 of daily visits over the nonzero days."""
    xs = []
    ys = []
    for i, x in enumerate(days):
        if x > 0:
            xs.append(i + offset)
            ys.append(math.log(x))
    if len(xs) < 3:
        return 0.0, 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxy = 0.0
    sxx = 0.0
    syy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    slope = sxy / sxx if sxx else 0.0
    r2 = (sxy * sxy / (sxx * syy)) if sxx and syy else 0.0
    return slope, r2


def _projected(last, slope, horizon):
    """30-day visits if growth at `slope` lasts `horizon` days, then flattens."""
    if slope <= 0.001 or last <= 0:
        return last * 30.0
    total = 0.0
    for k in range(1, 31):
        total += last * math.exp(slope * min(k, horizon))
    return total


def game_features(g):
    d = g.get("daily_visits") or []
    visits = g.get("visits") or 0
    last = d[-1] if d else 0
    last3 = sum(d[-3:]) / 3.0 if d else 0.0
    last7 = sum(d[-7:]) / 7.0 if d else 0.0
    first7 = sum(d[:7]) / 7.0 if d else 0.0
    slope, r2 = _logslope(d)
    slope7, _r27 = _logslope(d[-7:])
    nz = sum(1 for x in d if x > 0)
    need = 100000 - visits
    fav = (g.get("favorites") or 0) / visits if visits else 0.0
    sess = g.get("avg_session_min") or 0.0
    proj7 = _projected(last, slope, 7)
    proj3 = _projected(last, slope, 3)
    rec37 = (last3 / last7) if last7 > 0 else 1.0
    last_over_max = (last / max(d)) if d and max(d) > 0 else 0.0
    return [
        math.log(last + 1),
        slope * max(r2, 0.0),
        slope7,
        r2,
        fav,
        sess,
        math.log(g.get("days_since_release") or 1),
        math.log(proj7 / need) if need > 0 else 0.0,
        math.log(proj3 / need) if need > 0 else 0.0,
        float(nz),
        rec37,
        last_over_max,
        slope7 - slope,
    ]


def breakout_prob(feats):
    z = W[0]
    for w, f, mu, sd in zip(W[1:], feats, MU, SD):
        z += w * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z) if z > -700 else 0.0
    return ez / (1.0 + ez)


def week_multiplier(games):
    """Share of games whose second-half daily visits beat their first half."""
    if not games:
        return MULT_NOTHING
    up = 0
    for g in games:
        d = g.get("daily_visits") or []
        h = len(d) // 2
        if sum(d[h:]) > sum(d[:h]):
            up += 1
    frac_up = up / len(games)
    if frac_up < 0.40:
        return MULT_NOTHING
    if frac_up < 0.55:
        return MULT_QUIET
    if frac_up < 0.75:
        return MULT_NORMAL
    return MULT_VIRAL


def choose_k(p_sorted):
    """List length 0..10 maximising the expected checker score.

    p_sorted: adjusted breakout probabilities, best first, for every
    eligible game. The breakout count is Poisson-binomial over them.
    """
    n = len(p_sorted)
    kmax = min(10, n)
    # Distribution of the number of breakouts among all eligible games.
    dist = [1.0]
    for p in p_sorted:
        nxt = [0.0] * (len(dist) + 1)
        for t, pr in enumerate(dist):
            nxt[t] += pr * (1.0 - p)
            nxt[t + 1] += pr * p
        dist = nxt
    cumw = [0.0]
    for wgt in WGT:
        cumw.append(cumw[-1] + wgt)
    best_k = 0
    best_es = dist[0]  # k = 0: score 1 iff nothing broke out, else 0.
    for k in range(1, kmax + 1):
        gain = 0.0
        for i in range(k):
            gain += p_sorted[i] * WGT[i]
        ideal = 0.0
        for t, pt in enumerate(dist):
            ideal += pt * cumw[max(k, min(t, 10))]
        es = gain / ideal if ideal > 0 else 0.0
        if es > best_es:
            best_es = es
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    mult = week_multiplier(games)
    scored = []
    for g in games:
        visits = g.get("visits")
        if visits is None or visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        p = breakout_prob(game_features(g))
        p_adj = p * mult
        if p_adj > 0.98:
            p_adj = 0.98
        scored.append((gid, p_adj))
    # Best first; game id breaks ties, so the order is deterministic.
    scored.sort(key=lambda item: (-item[1], item[0]))
    p_sorted = [p for _, p in scored]
    k = choose_k(p_sorted)
    return [gid for gid, _ in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        case = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(out_dir, case + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
