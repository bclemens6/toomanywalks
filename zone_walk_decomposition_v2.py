"""
Phase 3 v2 — walk-rate decomposition with hitter swing decisions
separated from umpire/algorithm calls.

The previous version (zone_walk_decomposition.py) bucketed everything
non-location into a single "call effect," which technically includes
hitter swing-rate changes (a take must happen before an ump can call).
This version separates four primitives per (count, region) cell:

    shares             : pitcher's location distribution within the count
    swing_rate         : hitter's swing decision
    call rates         : ump/algo decision on takes — P(ball|take),
                          P(called_strike|take), P(hbp|take)
    swing-outcome rates: physics/contact given a swing — P(whiff|swing),
                          P(foul|swing), P(BIP|swing)

The cell outcome distribution {STRIKE, BALL, BIP, HBP, SAME} is then
derived from those primitives (STRIKE blends called strikes on takes
with whiffs and pre-2-strike fouls on swings; SAME is 2-strike fouls).

Counterfactual T-matrices swap one primitive at a time from 2025 to 2026,
holding the other three at 2025, and we measure the change in per-PA
walk probability from a 0-0 start.

We print:
  - 4-way decomposition: location, swing, call, swing-outcome
  - 3-way decomposition: behavior (= location + swing), call, swing-outcome
  - Top vs rest split inside the call effect (top regions = top_edge_in,
    just_above)
  - By-count contribution table (single-row swaps) for the 4-way

Because walk probability is nonlinear in T, the components don't sum
exactly to the total Δ — the leftover is reported as a residual.
"""

import numpy as np
import pandas as pd

# ---- geometry, files (parallel to previous scripts) ----------------------
HALF_PLATE  = (17 / 2) / 12
BALL_R      = (2.9 / 2) / 12
HALF_ZONE_W = HALF_PLATE + BALL_R
LEFT_EDGE   = -HALF_ZONE_W
RIGHT_EDGE  =  HALF_ZONE_W
INCH        = 1 / 12

DATA_2025 = r"C:\Users\benja\FanGraphs\all_pitches_2025.csv"
DATA_2026 = r"C:\Users\benja\FanGraphs\all_pitches_2026.csv"
GRID_OUT  = r"C:\Users\benja\FanGraphs\walk_decomp_v2_by_count.csv"

REGIONS_ORDER = [
    "heart",
    "top_edge_in", "bottom_edge_in",
    "inside_edge_in", "outside_edge_in",
    "just_above", "just_below",
    "just_inside", "just_outside",
    "corner_above_inside", "corner_above_outside",
    "corner_below_inside", "corner_below_outside",
    "far_outside",
]
TOP_REGIONS  = {"top_edge_in", "just_above"}
COUNTS       = [(b, s) for b in range(4) for s in range(3)]
COUNT_LABELS = [f"{b}-{s}" for (b, s) in COUNTS]

# ---- description buckets (matches the edited v1) -------------------------
DESC_BALL   = {"ball", "blocked_ball", "pitchout", "intent_ball"}
DESC_CS     = {"called_strike"}
DESC_HBP    = {"hit_by_pitch"}
DESC_WHIFF  = {"swinging_strike", "swinging_strike_blocked",
               "missed_bunt", "foul_tip"}
DESC_FOUL   = {"foul", "foul_bunt", "bunt_foul_tip"}
DESC_BIP    = {"hit_into_play", "hit_into_play_no_out",
               "hit_into_play_score"}

# ---- Markov state indexing ----------------------------------------------
N_TRANSIENT = 12
N_STATES    = 16
WALK_I, K_I, BIP_I, HBP_I = 12, 13, 14, 15

def _idx(b, s):
    return b * 3 + s

# Columns by component (used for mixing primitives between years)
COL_SHARES     = ["shares"]
COL_SWING      = ["swing_rate"]
COL_CALL       = ["ball_given_take", "cs_given_take", "hbp_given_take"]
COL_SWING_OUT  = ["whiff_given_swing", "foul_given_swing", "bip_given_swing"]

# ===========================================================================
# load + prep + region assignment (same as before)
# ===========================================================================
df25 = pd.read_csv(DATA_2025)
df26 = pd.read_csv(DATA_2026)

zones = (df26.dropna(subset=["sz_top", "sz_bot"])
              .groupby("batter")
              .agg(sz_top_26=("sz_top", "mean"),
                   sz_bot_26=("sz_bot", "mean")))

REQUIRED = ["plate_x", "plate_z", "description", "stand", "balls", "strikes"]

def prep(df):
    df = df.merge(zones, left_on="batter", right_index=True, how="inner")
    df = df.dropna(subset=REQUIRED + ["sz_top_26", "sz_bot_26"]).copy()
    df["balls"]   = df["balls"].astype(int)
    df["strikes"] = df["strikes"].astype(int)
    df = df[(df["balls"].between(0, 3)) & (df["strikes"].between(0, 2))]
    df["plate_x_m"] = np.where(df["stand"] == "L", -df["plate_x"], df["plate_x"])
    return df

df25 = prep(df25)
df26 = prep(df26)

def assign_region(df):
    px  = df["plate_x_m"].to_numpy()
    pz  = df["plate_z"].to_numpy()
    top = df["sz_top_26"].to_numpy() + BALL_R
    bot = df["sz_bot_26"].to_numpy() - BALL_R

    in_w = (px >= LEFT_EDGE) & (px <= RIGHT_EDGE)
    in_h = (pz >= bot)       & (pz <= top)

    bottom_edge_in  = in_w & (pz >= bot) & (pz <= bot + INCH)
    top_edge_in     = in_w & (pz <= top) & (pz >= top - INCH)
    inside_edge_in  = ((px >= LEFT_EDGE) & (px <= LEFT_EDGE + INCH) &
                       (pz >  bot + INCH) & (pz <  top - INCH))
    outside_edge_in = ((px <= RIGHT_EDGE) & (px >= RIGHT_EDGE - INCH) &
                       (pz >  bot + INCH) & (pz <  top - INCH))
    heart = (in_w & in_h
             & ~bottom_edge_in & ~top_edge_in
             & ~inside_edge_in & ~outside_edge_in)

    just_below   = in_w & (pz <  bot)        & (pz >= bot - INCH)
    just_above   = in_w & (pz >  top)        & (pz <= top + INCH)
    just_inside  = in_h & (px <  LEFT_EDGE)  & (px >= LEFT_EDGE  - INCH)
    just_outside = in_h & (px >  RIGHT_EDGE) & (px <= RIGHT_EDGE + INCH)

    strip_below   = (pz <  bot)        & (pz >= bot - INCH)
    strip_above   = (pz >  top)        & (pz <= top + INCH)
    strip_inside  = (px <  LEFT_EDGE)  & (px >= LEFT_EDGE  - INCH)
    strip_outside = (px >  RIGHT_EDGE) & (px <= RIGHT_EDGE + INCH)
    corner_below_inside  = strip_below & strip_inside
    corner_below_outside = strip_below & strip_outside
    corner_above_inside  = strip_above & strip_inside
    corner_above_outside = strip_above & strip_outside

    region = np.full(len(df), "far_outside", dtype=object)
    region[heart]                = "heart"
    region[bottom_edge_in]       = "bottom_edge_in"
    region[top_edge_in]          = "top_edge_in"
    region[inside_edge_in]       = "inside_edge_in"
    region[outside_edge_in]      = "outside_edge_in"
    region[just_below]           = "just_below"
    region[just_above]           = "just_above"
    region[just_inside]          = "just_inside"
    region[just_outside]         = "just_outside"
    region[corner_below_inside]  = "corner_below_inside"
    region[corner_below_outside] = "corner_below_outside"
    region[corner_above_inside]  = "corner_above_inside"
    region[corner_above_outside] = "corner_above_outside"
    return pd.Series(region, index=df.index)

df25["region"] = assign_region(df25)
df26["region"] = assign_region(df26)

# ===========================================================================
# per-pitch flags
# ===========================================================================
def flag(df):
    d = df.copy()
    d["count"]            = d["balls"].astype(str) + "-" + d["strikes"].astype(str)
    d["is_called_ball"]   = d["description"].isin(DESC_BALL)
    d["is_called_strike"] = d["description"].isin(DESC_CS)
    d["is_hbp"]           = d["description"].isin(DESC_HBP)
    d["is_whiff"]         = d["description"].isin(DESC_WHIFF)
    d["is_foul"]          = d["description"].isin(DESC_FOUL)
    d["is_bip"]           = d["description"].isin(DESC_BIP)
    d["is_swing"]         = d["is_whiff"] | d["is_foul"] | d["is_bip"]
    d["is_take"]          = ~d["is_swing"]
    # drop pitches that don't fall into any bucket (rare/unknown descriptions)
    keep = (d["is_called_ball"] | d["is_called_strike"] | d["is_hbp"] |
            d["is_whiff"] | d["is_foul"] | d["is_bip"])
    return d[keep]

df25 = flag(df25)
df26 = flag(df26)

# ===========================================================================
# primitives per (count, region) — with count-level fallbacks
# ===========================================================================
FULL_IDX = pd.MultiIndex.from_product([COUNT_LABELS, REGIONS_ORDER],
                                      names=["count", "region"])

def compute_primitives(df):
    g = df.groupby(["count", "region"])
    pitches = g.size()
    swings  = g["is_swing"].sum()
    takes   = pitches - swings

    cb  = g["is_called_ball"].sum()
    cs  = g["is_called_strike"].sum()
    hbp = g["is_hbp"].sum()
    wh  = g["is_whiff"].sum()
    fo  = g["is_foul"].sum()
    bip = g["is_bip"].sum()

    # within-count shares
    cnt_pitches = pitches.groupby(level="count").sum()
    shares = pitches / cnt_pitches.reindex(pitches.index, level="count")

    swing_rate = swings / pitches.replace(0, np.nan)

    take_safe  = takes.replace(0, np.nan)
    swing_safe = swings.replace(0, np.nan)

    prim = pd.DataFrame({
        "pitches":           pitches,
        "shares":            shares,
        "swing_rate":        swing_rate,
        "ball_given_take":   cb  / take_safe,
        "cs_given_take":     cs  / take_safe,
        "hbp_given_take":    hbp / take_safe,
        "whiff_given_swing": wh  / swing_safe,
        "foul_given_swing":  fo  / swing_safe,
        "bip_given_swing":   bip / swing_safe,
    }).reindex(FULL_IDX)
    prim["pitches"] = prim["pitches"].fillna(0).astype(int)
    prim["shares"]  = prim["shares"].fillna(0.0)

    # count-level fallbacks (averaged across regions in the count)
    cg = df.groupby("count")
    cnt_pit   = cg.size()
    cnt_swing = cg["is_swing"].sum()
    cnt_take  = cnt_pit - cnt_swing
    cnt_cb    = cg["is_called_ball"].sum()
    cnt_cs    = cg["is_called_strike"].sum()
    cnt_hbp   = cg["is_hbp"].sum()
    cnt_wh    = cg["is_whiff"].sum()
    cnt_fo    = cg["is_foul"].sum()
    cnt_bip   = cg["is_bip"].sum()

    cnt_rates = pd.DataFrame({
        "swing_rate":        cnt_swing / cnt_pit,
        "ball_given_take":   cnt_cb    / cnt_take.replace(0, np.nan),
        "cs_given_take":     cnt_cs    / cnt_take.replace(0, np.nan),
        "hbp_given_take":    cnt_hbp   / cnt_take.replace(0, np.nan),
        "whiff_given_swing": cnt_wh    / cnt_swing.replace(0, np.nan),
        "foul_given_swing":  cnt_fo    / cnt_swing.replace(0, np.nan),
        "bip_given_swing":   cnt_bip   / cnt_swing.replace(0, np.nan),
    })

    # Fill any NaN rate cells with the count-level value
    for col in cnt_rates.columns:
        fb = cnt_rates[col].reindex(prim.index.get_level_values("count")).values
        prim[col] = prim[col].fillna(pd.Series(fb, index=prim.index))

    return prim

prim_25 = compute_primitives(df25)
prim_26 = compute_primitives(df26)

# ===========================================================================
# build T-matrix from primitives
# ===========================================================================
def cell_outcome_dist(prim):
    """Per-cell outcome distribution {STRIKE, BALL, BIP, HBP, SAME}.
    Foul-on-2-strikes is SAME; foul on 0/1 strikes is STRIKE."""
    take = 1 - prim["swing_rate"]

    # vector of strikes per cell from the count label
    strikes = (pd.Series(prim.index.get_level_values("count"), index=prim.index)
                 .str.split("-").str[1].astype(int))
    is_2k = (strikes == 2).astype(float)
    pre2k = 1.0 - is_2k

    P_BALL   = take * prim["ball_given_take"]
    P_HBP    = take * prim["hbp_given_take"]
    P_BIP    = prim["swing_rate"] * prim["bip_given_swing"]
    P_STRIKE = (take * prim["cs_given_take"]
                + prim["swing_rate"] * (prim["whiff_given_swing"]
                                        + pre2k * prim["foul_given_swing"]))
    P_SAME   = prim["swing_rate"] * is_2k * prim["foul_given_swing"]

    out = pd.DataFrame({
        "STRIKE": P_STRIKE, "BALL": P_BALL, "BIP": P_BIP,
        "HBP":    P_HBP,    "SAME": P_SAME,
    })
    # Defensive renormalization for any tiny float drift
    out = out.div(out.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return out

def count_outcomes_from_prim(prim):
    cell = cell_outcome_dist(prim)
    weighted = cell.multiply(prim["shares"], axis=0)
    co = weighted.groupby(level="count").sum()
    co = co.div(co.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return co.reindex(COUNT_LABELS)

def build_T(co):
    T = np.zeros((N_STATES, N_STATES))
    for j in range(N_TRANSIENT, N_STATES):
        T[j, j] = 1.0
    for (b, s) in COUNTS:
        i   = _idx(b, s)
        p   = co.loc[f"{b}-{s}"]
        T[i, _idx(b, s + 1) if s < 2 else K_I]    += p["STRIKE"]
        T[i, _idx(b + 1, s) if b < 3 else WALK_I] += p["BALL"]
        T[i, BIP_I] += p["BIP"]
        T[i, HBP_I] += p["HBP"]
        T[i, i]     += p["SAME"]
    return T

def walk_prob(T, start=(0, 0)):
    Q = T[:N_TRANSIENT, :N_TRANSIENT]
    R = T[:N_TRANSIENT, N_TRANSIENT:]
    N = np.linalg.inv(np.eye(N_TRANSIENT) - Q)
    B = N @ R
    return B[_idx(*start), 0]

def T_from_prim(prim):
    return build_T(count_outcomes_from_prim(prim))

# ===========================================================================
# mix primitives across years
# ===========================================================================
def mix(prim_base, prim_alt, cols, region_filter=None):
    """Return a copy of prim_base with `cols` swapped in from prim_alt.
    If region_filter is a set of regions, only swap within those regions."""
    out = prim_base.copy()
    if region_filter is None:
        for c in cols:
            out[c] = prim_alt[c]
    else:
        mask = out.index.get_level_values("region").isin(region_filter)
        for c in cols:
            out.loc[mask, c] = prim_alt.loc[mask, c]
    return out

# ---- counterfactuals (2025 baseline; swap in 2026 for one component) -----
prim_loc       = mix(prim_25, prim_26, COL_SHARES)
prim_swing     = mix(prim_25, prim_26, COL_SWING)
prim_call      = mix(prim_25, prim_26, COL_CALL)
prim_swingout  = mix(prim_25, prim_26, COL_SWING_OUT)
prim_behavior  = mix(prim_25, prim_26, COL_SHARES + COL_SWING)   # 3-way

# call effect, top vs rest
non_top = set(REGIONS_ORDER) - TOP_REGIONS
prim_call_top  = mix(prim_25, prim_26, COL_CALL, region_filter=TOP_REGIONS)
prim_call_rest = mix(prim_25, prim_26, COL_CALL, region_filter=non_top)

T_25       = T_from_prim(prim_25)
T_26       = T_from_prim(prim_26)
T_loc      = T_from_prim(prim_loc)
T_swing    = T_from_prim(prim_swing)
T_call     = T_from_prim(prim_call)
T_swingout = T_from_prim(prim_swingout)
T_behavior = T_from_prim(prim_behavior)
T_calltop  = T_from_prim(prim_call_top)
T_callrest = T_from_prim(prim_call_rest)

W = lambda T: walk_prob(T)

w25, w26 = W(T_25), W(T_26)
dW_total = w26 - w25

dW_loc      = W(T_loc)      - w25
dW_swing    = W(T_swing)    - w25
dW_call     = W(T_call)     - w25
dW_swingout = W(T_swingout) - w25
dW_behavior = W(T_behavior) - w25
dW_calltop  = W(T_calltop)  - w25
dW_callrest = W(T_callrest) - w25

# ===========================================================================
# by-count single-row swap, 4-way
# ===========================================================================
def replace_row(T_base, T_alt, b, s):
    T = T_base.copy()
    T[_idx(b, s), :] = T_alt[_idx(b, s), :]
    return T

records = []
for (b, s) in COUNTS:
    cnt = f"{b}-{s}"
    records.append({
        "count":      cnt,
        "loc":        W(replace_row(T_25, T_loc,      b, s)) - w25,
        "swing":      W(replace_row(T_25, T_swing,    b, s)) - w25,
        "call":       W(replace_row(T_25, T_call,     b, s)) - w25,
        "swing_out":  W(replace_row(T_25, T_swingout, b, s)) - w25,
        "total":      W(replace_row(T_25, T_26,       b, s)) - w25,
    })
by_count = pd.DataFrame(records).set_index("count")
by_count.to_csv(GRID_OUT)

# ===========================================================================
# output
# ===========================================================================
print(f"Pitches analyzed : 2025 = {len(df25):>7,}    2026 = {len(df26):>7,}\n")

print("Walk rate per PA (Markov chain, starting from 0-0)")
print(f"  2025 : {w25:.4f}")
print(f"  2026 : {w26:.4f}")
print(f"  Δ    : {dW_total:+.5f}\n")

print("FOUR-WAY decomposition")
print(f"  Location       : {dW_loc:+.5f}   (where pitchers throw)")
print(f"  Swing decision : {dW_swing:+.5f}   (hitter take vs swing)")
print(f"  Call on takes  : {dW_call:+.5f}   (ump/algo ball/strike)")
print(f"  Swing outcomes : {dW_swingout:+.5f}   (whiff/foul/contact on swings)")
print(f"  Sum            : {(dW_loc+dW_swing+dW_call+dW_swingout):+.5f}")
print(f"  Residual       : {(dW_total - (dW_loc+dW_swing+dW_call+dW_swingout)):+.5f}\n")

print("THREE-WAY decomposition (behavior = location + swing)")
print(f"  Behavior       : {dW_behavior:+.5f}   (location + swing decision)")
print(f"  Call on takes  : {dW_call:+.5f}")
print(f"  Swing outcomes : {dW_swingout:+.5f}")
print(f"  Sum            : {(dW_behavior+dW_call+dW_swingout):+.5f}")
print(f"  Residual       : {(dW_total - (dW_behavior+dW_call+dW_swingout)):+.5f}\n")

top_label = ", ".join(sorted(TOP_REGIONS))
print(f"Call effect split (top = {top_label})")
print(f"  Call, top      : {dW_calltop:+.5f}   (zone reshape)")
print(f"  Call, rest     : {dW_callrest:+.5f}   (other ump vs algo)\n")

print("By-count contribution to Δ walk rate (single-row swap, 2025 baseline)")
print("Each cell: change in walk rate when ONLY this count's row is swapped\n")
display = by_count.copy()
display["abs_total"] = display["total"].abs()
display = display.sort_values("abs_total", ascending=False).drop(columns="abs_total")
print(display.round(5).to_string())
print()
print(f"By-count detail saved to: {GRID_OUT}")
