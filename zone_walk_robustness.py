"""
Robustness tests for the v2 walk-rate decomposition.

Re-runs the four-way decomposition under several alternative specs and
prints a side-by-side table of headline numbers.  All variants use the
same Markov-chain core; only the data slicing or region definition
changes.

Variants:
  baseline           : 1.0" edges, oneway batter filter, default top regions
  edge_1.5           : edges widened to 1.5" (every "within an inch" rule
                        becomes "within 1.5 inches")
  edge_2.0           : edges widened to 2.0"
  top+corners        : top regions expanded to include corner_above_inside
                        and corner_above_outside
  twoway_common      : both years restricted to batters who appear in both
                        (removes rookies / call-ups from 2026)
  no_far_outside     : drop the far_outside region entirely (since cb_rate
                        there is dominated by hitter selectivity)

For each variant we print:
  n_25, n_26, walk_25, walk_26, Δ,
  loc, swing, call, swing_out (4-way components),
  call_top, call_rest (call split).
"""

import numpy as np
import pandas as pd

# ---- geometry --------------------------------------------------------------
HALF_PLATE  = (17 / 2) / 12
BALL_R      = (2.9 / 2) / 12
HALF_ZONE_W = HALF_PLATE + BALL_R
LEFT_EDGE   = -HALF_ZONE_W
RIGHT_EDGE  =  HALF_ZONE_W
INCH_DEFAULT = 1 / 12

DATA_2025 = r"C:\Users\benja\FanGraphs\all_pitches_2025.csv"
DATA_2026 = r"C:\Users\benja\FanGraphs\all_pitches_2026.csv"
OUT_TABLE = r"C:\Users\benja\FanGraphs\walk_robustness_table.csv"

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
TOP_DEFAULT  = {"top_edge_in", "just_above"}
TOP_EXPANDED = TOP_DEFAULT | {"corner_above_inside", "corner_above_outside"}

DESC_BALL   = {"ball", "blocked_ball", "pitchout", "intent_ball"}
DESC_CS     = {"called_strike"}
DESC_HBP    = {"hit_by_pitch"}
DESC_WHIFF  = {"swinging_strike", "swinging_strike_blocked",
               "missed_bunt", "foul_tip"}
DESC_FOUL   = {"foul", "foul_bunt", "bunt_foul_tip"}
DESC_BIP    = {"hit_into_play", "hit_into_play_no_out",
               "hit_into_play_score"}

COUNTS       = [(b, s) for b in range(4) for s in range(3)]
COUNT_LABELS = [f"{b}-{s}" for (b, s) in COUNTS]

COL_SHARES    = ["shares"]
COL_SWING     = ["swing_rate"]
COL_CALL      = ["ball_given_take", "cs_given_take", "hbp_given_take"]
COL_SWING_OUT = ["whiff_given_swing", "foul_given_swing", "bip_given_swing"]

N_TRANSIENT = 12
N_STATES    = 16
WALK_I, K_I, BIP_I, HBP_I = 12, 13, 14, 15
def _idx(b, s):
    return b * 3 + s

# ---- data loaded once ------------------------------------------------------
RAW_25 = pd.read_csv(DATA_2025)
RAW_26 = pd.read_csv(DATA_2026)

# ===========================================================================
# variant-aware pipeline
# ===========================================================================
def prep_pair(common_batter):
    """Build the 2025 and 2026 frames, applying the chosen batter filter.
    Returns (df25, df26) with merged 2026 zone columns; region not yet set."""
    df25 = RAW_25.copy()
    df26 = RAW_26.copy()

    # zones: per-batter mean of 2026 sz_top/sz_bot
    zones = (df26.dropna(subset=["sz_top", "sz_bot"])
                  .groupby("batter")
                  .agg(sz_top_26=("sz_top", "mean"),
                       sz_bot_26=("sz_bot", "mean")))

    # one-way: 2025 must merge to a 2026 zone; 2026 unrestricted
    # two-way: both must come from the intersection of batter sets
    if common_batter == "twoway":
        common = set(df25["batter"]).intersection(df26["batter"])
        df25 = df25[df25["batter"].isin(common)]
        df26 = df26[df26["batter"].isin(common)]

    REQ = ["plate_x", "plate_z", "description", "stand", "balls", "strikes"]

    def prep(df):
        df = df.merge(zones, left_on="batter", right_index=True, how="inner")
        df = df.dropna(subset=REQ + ["sz_top_26", "sz_bot_26"]).copy()
        df["balls"]   = df["balls"].astype(int)
        df["strikes"] = df["strikes"].astype(int)
        df = df[(df["balls"].between(0, 3)) & (df["strikes"].between(0, 2))]
        df["plate_x_m"] = np.where(df["stand"] == "L",
                                   -df["plate_x"], df["plate_x"])
        return df

    return prep(df25), prep(df26)

def assign_region(df, edge):
    """Build the 14 mutually exclusive regions with a configurable edge size."""
    px  = df["plate_x_m"].to_numpy()
    pz  = df["plate_z"].to_numpy()
    top = df["sz_top_26"].to_numpy() + BALL_R
    bot = df["sz_bot_26"].to_numpy() - BALL_R

    in_w = (px >= LEFT_EDGE) & (px <= RIGHT_EDGE)
    in_h = (pz >= bot)       & (pz <= top)

    bottom_edge_in  = in_w & (pz >= bot) & (pz <= bot + edge)
    top_edge_in     = in_w & (pz <= top) & (pz >= top - edge)
    inside_edge_in  = ((px >= LEFT_EDGE) & (px <= LEFT_EDGE + edge) &
                       (pz >  bot + edge) & (pz <  top - edge))
    outside_edge_in = ((px <= RIGHT_EDGE) & (px >= RIGHT_EDGE - edge) &
                       (pz >  bot + edge) & (pz <  top - edge))
    heart = (in_w & in_h
             & ~bottom_edge_in & ~top_edge_in
             & ~inside_edge_in & ~outside_edge_in)

    just_below   = in_w & (pz <  bot)        & (pz >= bot - edge)
    just_above   = in_w & (pz >  top)        & (pz <= top + edge)
    just_inside  = in_h & (px <  LEFT_EDGE)  & (px >= LEFT_EDGE  - edge)
    just_outside = in_h & (px >  RIGHT_EDGE) & (px <= RIGHT_EDGE + edge)

    strip_below   = (pz <  bot)        & (pz >= bot - edge)
    strip_above   = (pz >  top)        & (pz <= top + edge)
    strip_inside  = (px <  LEFT_EDGE)  & (px >= LEFT_EDGE  - edge)
    strip_outside = (px >  RIGHT_EDGE) & (px <= RIGHT_EDGE + edge)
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
    keep = (d["is_called_ball"] | d["is_called_strike"] | d["is_hbp"] |
            d["is_whiff"] | d["is_foul"] | d["is_bip"])
    return d[keep]

# ---- primitives + Markov (verbatim from v2) -------------------------------
def compute_primitives(df, region_list):
    full_idx = pd.MultiIndex.from_product([COUNT_LABELS, region_list],
                                          names=["count", "region"])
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
    cnt_pitches = pitches.groupby(level="count").sum()
    shares = pitches / cnt_pitches.reindex(pitches.index, level="count")

    take_safe  = takes.replace(0, np.nan)
    swing_safe = swings.replace(0, np.nan)

    prim = pd.DataFrame({
        "pitches":           pitches,
        "shares":            shares,
        "swing_rate":        swings / pitches.replace(0, np.nan),
        "ball_given_take":   cb  / take_safe,
        "cs_given_take":     cs  / take_safe,
        "hbp_given_take":    hbp / take_safe,
        "whiff_given_swing": wh  / swing_safe,
        "foul_given_swing":  fo  / swing_safe,
        "bip_given_swing":   bip / swing_safe,
    }).reindex(full_idx)
    prim["pitches"] = prim["pitches"].fillna(0).astype(int)
    prim["shares"]  = prim["shares"].fillna(0.0)

    cg = df.groupby("count")
    cnt_pit   = cg.size()
    cnt_swing = cg["is_swing"].sum()
    cnt_take  = cnt_pit - cnt_swing
    cnt_rates = pd.DataFrame({
        "swing_rate":        cnt_swing / cnt_pit,
        "ball_given_take":   cg["is_called_ball"].sum()   / cnt_take.replace(0, np.nan),
        "cs_given_take":     cg["is_called_strike"].sum() / cnt_take.replace(0, np.nan),
        "hbp_given_take":    cg["is_hbp"].sum()           / cnt_take.replace(0, np.nan),
        "whiff_given_swing": cg["is_whiff"].sum()         / cnt_swing.replace(0, np.nan),
        "foul_given_swing":  cg["is_foul"].sum()          / cnt_swing.replace(0, np.nan),
        "bip_given_swing":   cg["is_bip"].sum()           / cnt_swing.replace(0, np.nan),
    })
    for col in cnt_rates.columns:
        fb = cnt_rates[col].reindex(prim.index.get_level_values("count")).values
        prim[col] = prim[col].fillna(pd.Series(fb, index=prim.index))
    return prim

def cell_outcome_dist(prim):
    take = 1 - prim["swing_rate"]
    strikes = (pd.Series(prim.index.get_level_values("count"), index=prim.index)
                 .str.split("-").str[1].astype(int))
    is_2k = (strikes == 2).astype(float)
    pre2k = 1.0 - is_2k
    out = pd.DataFrame({
        "STRIKE": take * prim["cs_given_take"]
                  + prim["swing_rate"] * (prim["whiff_given_swing"]
                                          + pre2k * prim["foul_given_swing"]),
        "BALL":   take * prim["ball_given_take"],
        "BIP":    prim["swing_rate"] * prim["bip_given_swing"],
        "HBP":    take * prim["hbp_given_take"],
        "SAME":   prim["swing_rate"] * is_2k * prim["foul_given_swing"],
    })
    return out.div(out.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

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
        i = _idx(b, s)
        p = co.loc[f"{b}-{s}"]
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
    return (N @ R)[_idx(*start), 0]

def T_from_prim(prim):
    return build_T(count_outcomes_from_prim(prim))

def mix(base, alt, cols, region_filter=None):
    out = base.copy()
    if region_filter is None:
        for c in cols:
            out[c] = alt[c]
    else:
        mask = out.index.get_level_values("region").isin(region_filter)
        for c in cols:
            out.loc[mask, c] = alt.loc[mask, c]
    return out

# ---- single variant runner -------------------------------------------------
def run_variant(label, edge=INCH_DEFAULT, top_regions=TOP_DEFAULT,
                common_batter="oneway", drop_regions=()):
    df25, df26 = prep_pair(common_batter)
    df25["region"] = assign_region(df25, edge)
    df26["region"] = assign_region(df26, edge)
    if drop_regions:
        df25 = df25[~df25["region"].isin(drop_regions)]
        df26 = df26[~df26["region"].isin(drop_regions)]
    df25 = flag(df25)
    df26 = flag(df26)

    region_list = [r for r in REGIONS_ORDER if r not in drop_regions]
    non_top = set(region_list) - top_regions

    p25 = compute_primitives(df25, region_list)
    p26 = compute_primitives(df26, region_list)

    T_25       = T_from_prim(p25)
    T_26       = T_from_prim(p26)
    T_loc      = T_from_prim(mix(p25, p26, COL_SHARES))
    T_swing    = T_from_prim(mix(p25, p26, COL_SWING))
    T_call     = T_from_prim(mix(p25, p26, COL_CALL))
    T_swo      = T_from_prim(mix(p25, p26, COL_SWING_OUT))
    T_calltop  = T_from_prim(mix(p25, p26, COL_CALL, region_filter=top_regions))
    T_callrest = T_from_prim(mix(p25, p26, COL_CALL, region_filter=non_top))

    w25, w26 = walk_prob(T_25), walk_prob(T_26)
    return {
        "variant":    label,
        "n_25":       len(df25),
        "n_26":       len(df26),
        "walk_25":    w25,
        "walk_26":    w26,
        "delta":      w26 - w25,
        "loc":        walk_prob(T_loc)      - w25,
        "swing":      walk_prob(T_swing)    - w25,
        "call":       walk_prob(T_call)     - w25,
        "swo":        walk_prob(T_swo)      - w25,
        "call_top":   walk_prob(T_calltop)  - w25,
        "call_rest":  walk_prob(T_callrest) - w25,
    }

# ===========================================================================
# run the variant battery
# ===========================================================================
variants = [
    ("baseline_1.0in",   {}),
    ("edge_1.5in",       {"edge": 1.5 / 12}),
    ("edge_2.0in",       {"edge": 2.0 / 12}),
    ("top+upper_corners", {"top_regions": TOP_EXPANDED}),
    ("twoway_common",    {"common_batter": "twoway"}),
    ("no_far_outside",   {"drop_regions": ("far_outside",)}),
]

rows = []
for label, kwargs in variants:
    rows.append(run_variant(label, **kwargs))

results = pd.DataFrame(rows).set_index("variant")
results.to_csv(OUT_TABLE)

# print sample sizes
print("Sample sizes per variant")
print(results[["n_25", "n_26"]].to_string())
print()

# print walk rates
print("Walk rates (per PA from 0-0)")
print(results[["walk_25", "walk_26", "delta"]].round(5).to_string())
print()

# print 4-way decomposition
print("Four-way decomposition")
print(results[["loc", "swing", "call", "swo"]].round(5).to_string())
print()

# print call split
print("Call effect split")
print(results[["call_top", "call_rest"]].round(5).to_string())
print()

# percentage attribution of delta to each component (relative stability check)
pct = results[["loc", "swing", "call", "swo"]].div(results["delta"], axis=0) * 100
print("Each component as % of Δ (rough stability indicator)")
print(pct.round(1).to_string())
print()

print(f"Full table saved to: {OUT_TABLE}")
