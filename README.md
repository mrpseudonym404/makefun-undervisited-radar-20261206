# Undervisited Radar — exponential-projection ranker

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mrpseudonym404/makefun-undervisited-radar-20261206/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mrpseudonym404/makefun-undervisited-radar-20261206/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

**Bounty:** Undervisited Radar ($500, top 15) — rank the next Roblox breakout:
from one snapshot of game records, name the (at most 10) under-visited games
(`visits < 25000`) most likely to pass 100,000 visits within the next 30 days,
most confident first; name none on a week where nothing breaks out.

**Entrypoint:** `main.py` — Python 3.13, standard library only, no network,
fully deterministic (no randomness, no clock; ties break by game id ascending).
Reads `/input/<id>.in`, writes `/output/<id>.out` (also accepts `argv[1]
argv[2]`, `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, or stdin as a
last-resort fallback). Runtime ~10 ms per solve on the largest practice
input (285 games), ~40 ms including interpreter start — ~50× inside the
2 s cap.

## The model

### 1. Per-game score S (one formula)

For each eligible game, with `nact = min(days_since_release,
len(daily_visits))` and `act` = the last `nact` daily counts (pre-release
zeros excluded):

```
g    = OLS slope of log(v+1) on x = 0..nact-1 over act        (0.0 if nact < 2)
g*   = min((nact*g + 5*0.031) / (nact + 5), 0.30)             # shrink k=5 toward prior 0.031; cap 0.30, no lower cap
last3 = mean(act[-3:])     last7 = mean(act[-7:])
proj = last3 * sum_{t=1..30} exp(g* * t)                      # 30-day exponential projection
fav* = (favorites + 50*0.052) / (visits + 50)                 # shrunk favourite rate, k=50 pseudo-visits
zf   = clip((fav* - 0.052)/0.025, -1.5, +1.5)
zs   = clip((avg_session_min - 13.9)/8.0, -1.5, +1.5)
Q    = 0.6*zf + 0.4*zs                                        # ONE latent quality factor
hold = last3 / max(last7, 0.5)
maxshare = max(act) / max(sum(act), 1)
spike = max(daily_visits) / median(daily_visits minus ONE max day)   # full window, dsr >= 14 only

S = log(max(proj, 1)) + 0.5*Q
    - 1.0  if hold < 1.0
    - 1.5  if hold >= 2.0
    - 0.7  if maxshare >= 0.35
    - 2.0  if days_since_release >= 14 and spike >= 8
```

Games are ranked by S descending, ties by game id ascending.

**Why this shape.** The projection carries the growth signal; the quality
factor carries staying power (favourite rate and session length correlate
0.599, so they enter as one latent factor, not two competing terms — a
`log1p(last_day)` level term was tested and rejected: it double-counts what
the projection already encodes, and an `up_frac` term adds nothing on top
of S). The penalties are vetoes on *patterns that never break out in
practice*, not hard cut-offs: a game with an enormous projection can still
survive them. The stale-spike penalty fires where one huge day dominates
the 14-day window even when hold/maxshare look fine; it lifts mean DCG
0.662 → 0.687 and hurts no practice case, and holds at every penalty
weight in {1.0, 2.0, 3.0} (2.0 taken, the middle). Threshold 5 is worse
than 8 (0.676; it penalises genuine ramps).

**Known quirk (kept deliberately):** for `nact = 1`, maxshare is identically
1.0, so every age-1 game takes the −0.7 penalty. It is uniform within the
group (no reordering among them) and the verified numbers below include
this behaviour.

**Hard age gate:** `days_since_release >= 91` is never picked. Confirmed:
0/744 practice breakouts at age ≥ 91, including 0/77 with slope ≥ 0.10.
Removing the gate costs mean DCG 0.335 → 0.308 at fixed-10. No penalty
inside 31–90 (age 31–90 still breaks out at 4.7%) and no youth bonus
(an age ≤ 7 bonus was tested and adds nothing). Age ≥ 91 games are still
counted in the detector's eligible/established sets — the detector
definitions use visits only.

### 2. Week-kind detector (from the snapshot alone)

`established` = games with `visits >= 25000`.

```
tot[d]      = sum of daily_visits[d] over established games
drift_3v3   = (mean(tot[-3:]) - mean(tot[:3])) / max(mean(tot[:3]), 1)
logslope    = OLS slope of log(max(tot[d],1)) on x = 0..13
s7(g)       = OLS slope of log(max(v,1)) on x = 0..6 over g.daily_visits[-7:]
              (RAW last-7 window INCLUDING pre-release zeros — thresholds were tuned to this)
med_slope     = median of s7(g) over eligible games
frac_growing  = fraction of eligible games with s7(g) > 0.05

EMPTY (no-breakout) iff  drift_3v3 < -0.08  AND  logslope < -0.008
VIRAL   iff  drift_3v3 > 0.15  AND  med_slope > 0.045
NORMAL  iff  med_slope > 0.035 AND  frac_growing > 0.44
QUIET   otherwise
Order: EMPTY first, then VIRAL, then NORMAL, else QUIET.
```

The empty rule needs **both** platform signals to agree; if they
disagree, the week falls through to the kind rule (never empty on either
signal alone). Practice separation: no-breakout drift ∈ {−0.152, −0.118,
−0.135} vs every breakout week ≥ −0.016; no-breakout logslope ∈ {−0.0176,
−0.0121, −0.0111} vs every breakout week ≥ −0.0055. The double condition
fires on 3/3 no-breakout weeks and 0/9 breakout weeks. The detector
classifies kind 11/12 exactly (p06 normal→quiet, harmless).

### 3. List length

| kind | picks |
|---|---|
| viral | 10 |
| normal | 5 |
| quiet | 4 |
| no-breakout | 0 (empty list) |

The k-map was re-tuned against this ranker (the earlier 10/7/5 map was
tuned to a much weaker one, DCG 0.177, and its author warned optimal k
drops as the ranker sharpens): q4/n5 beats q3/n5 (keeps p01's rank-4 hit
and p06's rank-4 hit), q5/n5 and q5/n7 (p04: 0.51 vs 0.41 at k=7 — the
rank-10 hit does not pay for the denominator). Viral is always 10: the
denominator freezes at 10 when breakouts exceed 10, so every extra pick
is free.

**Rejected alternatives.** "Never empty": rejected — the evidence for it
was per-game rules only, which indeed cannot detect no-breakout weeks;
the platform-drift signal is a different signal class that separates
cleanly, and the stakes favour emptying (a no-breakout test is worth 5
pts, a false empty forfeits a 6-pt test; break-even needs only
P(no-breakout | signal) ≈ 0.16 vs the ≈0.68 implied by the separation).
`count(proj > 200k) < 10 → []`: rejected — its counts could not be
replicated from its stated formula, it is scale-sensitive (it fires on
the 2-game example ex1, which would zero the 4-point dev example), and
it adds nothing over the drift rule on practice.

## Evidence — measured on all 13 public examples (exact checker formula)

| case | kind (true / detected) | k | DCG |
|---|---|---|---|
| ex1 | example | 1 | **1.00** |
| p01 | quiet / quiet | 4 | 0.17 |
| p02 | quiet / quiet | 4 | 0.64 |
| p03 | quiet / quiet | 4 | 0.64 |
| p04 | normal / normal | 5 | 0.51 |
| p05 | quiet / quiet | 4 | 0.64 |
| p06 | normal / **quiet** | 4 | 0.29 |
| p07 | viral / viral | 10 | 0.71 |
| p08 | viral / viral | 10 | 0.94 |
| p09 | viral / viral | 10 | 0.75 |
| p10 | no-breakout | 0 | **1.00** |
| p11 | no-breakout | 0 | **1.00** |
| p12 | no-breakout | 0 | **1.00** |

- **Mean DCG over 12 practice cases: 0.690** (breakout weeks only: 0.586)
- **Pass @ 0.4: 10/12** (7/9 breakout weeks; all 3 no-breakout weeks)
- Pass @ 0.2: 11/12 (8/9 breakout; only p01 0.17 fails). Pass @ 0.6: 6/9 breakout weeks.
- Baseline for comparison: the same score S at fixed-10 with no empty
  rule: mean 0.335, pass @ 0.4 3/12. Empty rule alone (fixed-10): 0.585.
  The two levers stack: empty rule +0.25, k-map +0.05, spike penalty +0.025.

## Honest limits

1. **The empty rule rests on n=3 no-breakout weeks**, and its log-slope
   margin is thin (closest breakout week p06 at −0.0055 vs the −0.008
   threshold). A false empty on a hidden breakout week costs a whole
   6-pt test. Mitigation is the AND of two independent signals plus the
   disagree → quiet fallback — a false empty needs both platform drift
   < −0.08 (breakout weeks: ≥ −0.016) and log-slope < −0.008 at once.
2. **Quiet weeks are the weak spot.** Quiet mean is 0.51 (vs viral 0.80);
   p01-type weeks (only hit at rank 4–5) score 0.17 and p06-type weeks
   (normal misdetected as quiet) score 0.29. The k=4 choice balances
   these against the top-3-concentrated weeks, but it is tuned on 4
   quiet + 2 normal weeks.
3. **~31% of practice breakouts were flat at snapshot** (slope < 0.05)
   and are invisible to every growth signal; quality priors only partly
   cover them. The hold/maxshare/spike penalties rest on small cells
   (hold < 1: 0/72, hold ≥ 2: 0/63 breakouts); if the hidden generator's
   spike-fade mechanics differ slightly, they misfire — but they are
   penalties on S, never hard vetoes, so a game with an enormous
   projection can still survive them.
4. Constants were deliberately **not** re-tuned past plateaus
   (Q-weight 0.35/0.5/0.7 → 0.319/0.335/0.329; shrink k=3 → 0.302 vs
   k=5 → 0.335; spike weight 1–3 all equal): chasing the last 0.01 on
   68 breakouts would be overfitting. Rough hidden expectation if
   practice rates transfer: ≈ 85/100 — an optimistic point estimate,
   not a promise.
