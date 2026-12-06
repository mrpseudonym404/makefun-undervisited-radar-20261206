#!/usr/bin/env python3
"""Undervisited Radar — exponential-projection ranker.

Reads one snapshot of Roblox game records and writes the (at most 10)
under-visited games (visits < 25000) most likely to pass 100,000 visits
within the next 30 days, most confident first — or an empty list on a
week where nothing breaks out.

Model (from the design dossier in README.md):
  per-game score S = log(proj) + 0.5*Q - penalties, where proj is a
  30-day exponential projection of the last-3-day level at a shrunk
  log-slope, Q is ONE latent quality factor (shrunk favourite rate and
  session length), and the penalties veto patterns that never break out
  in practice (fading, one-day wonders, stale spikes). A hard age gate
  excludes days_since_release >= 91. A platform-drift week-kind
  detector picks the list length (viral 10 / normal 5 / quiet 4) and
  empties the list on a no-breakout week — but only when BOTH drift
  signals agree.

Python 3.13, standard library only, no network, fully deterministic
(no randomness, no clock; ties break by game id ascending).

I/O: reads /input/<id>.in, writes /output/<id>.out. Also accepts
argv[1] argv[2], MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, or stdin
as a last-resort fallback.
"""

import json
import math
import os
import sys
from glob import glob
from statistics import median

# --- model constants (verified design; do not re-tune) ---
VISIT_CAP = 25000        # eligible iff visits < 25000
AGE_GATE = 91            # days_since_release >= 91 is never picked
G_PRIOR = 0.031          # prior log-slope for shrinkage
G_SHRINK_K = 5           # shrinkage weight for the slope
G_CAP = 0.30             # cap on the shrunk slope (no lower cap)
FAV_PRIOR = 0.052        # prior favourite rate
FAV_SHRINK_K = 50        # pseudo-visits for the favourite rate
ZF_SCALE = 0.025
ZS_CENTER = 13.9
ZS_SCALE = 8.0
Z_CLIP = 1.5
Q_WEIGHT = 0.5
PEN_HOLD_LOW = 1.0       # hold < 1.0 (fading)
PEN_HOLD_HIGH = 1.5      # hold >= 2.0 (one-day wonder)
PEN_MAXSHARE = 0.7       # maxshare >= 0.35
PEN_SPIKE = 2.0          # dsr >= 14 and spike >= 8 (stale spike)
HOLD_LOW = 1.0
HOLD_HIGH = 2.0
MAXSHARE_MIN = 0.35
SPIKE_MIN = 8
SPIKE_DSR_MIN = 14
# week-kind detector thresholds
EMPTY_DRIFT = -0.08
EMPTY_LOGSLOPE = -0.008
VIRAL_DRIFT = 0.15
VIRAL_MED_SLOPE = 0.045
NORMAL_MED_SLOPE = 0.035
NORMAL_FRAC_GROWING = 0.44
GROWING_SLOPE = 0.05
K_VIRAL = 10
K_NORMAL = 5
K_QUIET = 4
K_EMPTY = 0
PROJ_DAYS = 30


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def ols_slope(ys):
    """OLS slope of ys on x = 0..n-1. 0.0 if fewer than 2 points."""
    n = len(ys)
    if n < 2:
        return 0.0
    sx = n * (n - 1) / 2.0
    sxx = (n - 1) * n * (2 * n - 1) / 6.0
    sy = sum(ys)
    sxy = sum(i * y for i, y in enumerate(ys))
    denom = n * sxx - sx * sx
    if denom == 0.0:
        return 0.0
    return (n * sxy - sx * sy) / denom


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def game_score(g):
    """Per-game score S for one eligible game record."""
    daily = g["daily_visits"]
    dsr = g["days_since_release"]
    nact = min(dsr, len(daily))
    act = daily[-nact:] if nact > 0 else []
    # growth: OLS slope of log(v+1) over the active window, shrunk
    if nact >= 2:
        slope = ols_slope([math.log(v + 1) for v in act])
    else:
        slope = 0.0
    g_star = min((nact * slope + G_SHRINK_K * G_PRIOR) / (nact + G_SHRINK_K),
                 G_CAP)
    last3 = mean(act[-3:])
    last7 = mean(act[-7:])
    proj_sum = 0.0
    for t in range(1, PROJ_DAYS + 1):
        proj_sum += math.exp(g_star * t)
    proj = last3 * proj_sum
    # quality: ONE latent factor from shrunk favourite rate + session
    fav_star = (g["favorites"] + FAV_SHRINK_K * FAV_PRIOR) / (g["visits"] + FAV_SHRINK_K)
    zf = clip((fav_star - FAV_PRIOR) / ZF_SCALE, -Z_CLIP, Z_CLIP)
    zs = clip((g["avg_session_min"] - ZS_CENTER) / ZS_SCALE, -Z_CLIP, Z_CLIP)
    q = 0.6 * zf + 0.4 * zs
    # pattern penalties (vetoes on patterns that never break out)
    hold = last3 / max(last7, 0.5)
    maxshare = max(act) / max(sum(act), 1) if act else 0.0
    pen = 0.0
    if hold < HOLD_LOW:
        pen += PEN_HOLD_LOW
    if hold >= HOLD_HIGH:
        pen += PEN_HOLD_HIGH
    if maxshare >= MAXSHARE_MIN:
        pen += PEN_MAXSHARE
    if dsr >= SPIKE_DSR_MIN:
        rest = sorted(daily)[:-1]
        med = median(rest) if rest else 0.0
        if med > 0:
            spike = max(daily) / med
        else:
            spike = float("inf") if max(daily) > 0 else 0.0
        if spike >= SPIKE_MIN:
            pen += PEN_SPIKE
    return math.log(max(proj, 1.0)) + Q_WEIGHT * q - pen


def detect_kind(games, eligible):
    """Week kind from the snapshot alone (platform drift + slopes)."""
    established = [g for g in games if g["visits"] >= VISIT_CAP]
    width = max((len(g["daily_visits"]) for g in games), default=0)
    tot = [sum(g["daily_visits"][d] for g in established
               if d < len(g["daily_visits"]))
           for d in range(width)]
    if tot:
        first3 = mean(tot[:3])
        drift = (mean(tot[-3:]) - first3) / max(first3, 1.0)
        logslope = ols_slope([math.log(max(t, 1)) for t in tot])
    else:
        drift = 0.0
        logslope = 0.0
    slopes = []
    for g in eligible:
        window = g["daily_visits"][-7:]
        slopes.append(ols_slope([math.log(max(v, 1)) for v in window]))
    if slopes:
        med_slope = median(slopes)
        frac_growing = sum(1 for s in slopes if s > GROWING_SLOPE) / len(slopes)
    else:
        med_slope = 0.0
        frac_growing = 0.0
    if drift < EMPTY_DRIFT and logslope < EMPTY_LOGSLOPE:
        return "empty"
    if drift > VIRAL_DRIFT and med_slope > VIRAL_MED_SLOPE:
        return "viral"
    if med_slope > NORMAL_MED_SLOPE and frac_growing > NORMAL_FRAC_GROWING:
        return "normal"
    return "quiet"


def solve(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < VISIT_CAP]
    kind = detect_kind(games, eligible)
    k = {"empty": K_EMPTY, "viral": K_VIRAL,
         "normal": K_NORMAL, "quiet": K_QUIET}[kind]
    if k == 0:
        return []
    scored = [(game_score(g), g["id"]) for g in eligible
              if g["days_since_release"] < AGE_GATE]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = solve(snapshot)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def solve_dir(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ins = sorted(glob(os.path.join(in_dir, "*.in")))
    for in_path in ins:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        solve_file(in_path, os.path.join(out_dir, stem + ".out"))


def main(argv):
    if len(argv) >= 3:
        solve_file(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        with open(argv[1], "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        sys.stdout.write(json.dumps({"ranked": solve(snapshot)}) + "\n")
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if in_dir and out_dir:
        if os.path.isfile(in_dir):
            solve_file(in_dir, out_dir)
        else:
            solve_dir(in_dir, out_dir)
        return 0
    if os.path.isdir("/input"):
        solve_dir("/input", os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
        return 0
    data = sys.stdin.read()
    snapshot = json.loads(data)
    sys.stdout.write(json.dumps({"ranked": solve(snapshot)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
