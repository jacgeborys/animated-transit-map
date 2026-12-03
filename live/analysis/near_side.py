"""
Step 7b' — NEAR-SIDE STOPS: how much of the platform dwell before a junction is really waiting for green?

A tram standing at a platform just before a signalised road junction is counted as "at platform" even when the
doors closed long ago and it is waiting for the light. That red time is missing from the junction figures in
corridors.py (those approaches were flagged `plat`, stop rate = lower bound). This script estimates it.

  * Near-side stop = GTFS stop whose shape reaches a ROAD junction (corridors.build_junctions, kind='junction')
    within -5 … NEAR_M m after the stop point. Pedestrian-only lights are left out (they usually give trams priority).
  * Comparison stops = no signal node of any kind from -5 to CLEAR_M m after the stop, not at a terminus. They give
    the normal boarding dwell, peak / off-peak separately. Preferred: a comparison post of the SAME stop group
    (stop_id[:4], e.g. Dw. Centralny 700210 for 700209) — hubs board much longer than ordinary stops. Otherwise the
    comparison stops of the same busyness band (quartile of trams/day at the stop). Column `baseline` says which.
  * Indicators per near-side stop (stop × junction, all lines pooled) — upper quantiles, not the mean:
      held_share  share of trams standing longer than the comparison p85 (no signal effect -> ~15 %)
      p75 / p85   vs the comparison p75 / p85 (the typical extra wait of a held tram)
      hidden_s    signal wait per tram = winsorised mean dwell (each stop capped at its own p90, so a rushing
                  passenger or a mishap counts at most as a long red) minus the comparison's winsorised mean
  * Signal lock (peak 7-9 and 15-18): times taken modulo a cycle of 60-150 s; bunching at one phase = Rayleigh n·R².
    Departures alone are not enough: arrivals already bunch behind the previous light, and regular headways
    (5, 10 min) are multiples of typical cycles. So lock = n·(R²_departures - R²_arrivals) at the cycle where
    departures bunch most — departures come out more regular than arrivals only if a light releases them.
    Threshold = 95th percentile of the same statistic at the comparison stops.
  * Per trip, hidden_s is spread over the trips in proportion to dwell above the comparison median
    -> _cache/nearside_runs_<date>.parquet, which corridors.py adds to the junction's waiting time.

Output: _output/nearside_<date>.csv (one row per near-side stop), _cache/nearside_runs_<date>.parquet
Usage:  py -3.11 live/analysis/near_side.py    (after network.py; before corridors.py)
"""

import numpy as np
import pandas as pd
import shapely

import ta_config as C
import ta_common as T
from corridors import build_junctions, compass, STEP
from signals import load_signals, SIG_SNAP_M

NEAR_M  = 60         # junction's first signal node at most this far after the stop point
CLEAR_M = 100        # comparison stop: no signal node at all within this distance after it
WINSOR_Q = 0.90
MIN_N   = 40         # passages a stop needs to be reported
CYCLES  = np.arange(60, 151)
PEAKS   = [(7, 9), (15, 18)]
BANDS   = 4          # busyness bands (quantiles of trams/day per stop)
MIN_GROUP_N = 60     # a same-group comparison post needs this many dwells (per peak / off-peak)


def wmean(v, q=WINSOR_Q):
    v = np.asarray(v, float)
    return np.minimum(v, np.quantile(v, q)).mean() if len(v) else np.nan


def _r2(t):
    ph = 2 * np.pi * t[:, None] / CYCLES[None, :]
    return np.cos(ph).mean(0) ** 2 + np.sin(ph).mean(0) ** 2


def lock_stat(g):
    """Departure lock beyond arrival lock: max over peak windows of n·(R²_dep - R²_arr) at the departures' best cycle."""
    best = (-np.inf, np.nan)
    for a, b in PEAKS:
        h = g[(g.dep_act >= a * 3600) & (g.dep_act < b * 3600)].dropna(subset=["dep_act", "arr_act"])
        if len(h) < 20:
            continue
        rd, ra = _r2(h.dep_act.to_numpy()), _r2(h.arr_act.to_numpy())
        k = int(np.argmax(rd))
        v = len(h) * (rd[k] - ra[k])
        if v > best[0]:
            best = (v, int(CYCLES[k]))
    return best


def classify(stops_by_shape, geoms, shape_stops, JS):
    """Class of every (shape, stop point m): 'near' (road junction's first signal node -5…NEAR_M m after the stop),
    'base' (no signal node of any kind within CLEAR_M m after it), 'other' (a signal within CLEAR_M m that is not a
    near-side road junction, e.g. pedestrian lights or a junction 60–100 m away), 'terminus' (first / last TERMINUS_M m)."""
    sig = load_signals()
    tree = shapely.STRtree(sig)
    rows = []
    for sid, ms in stops_by_shape.items():
        L = geoms[sid]
        near = tree.query(L, predicate="dwithin", distance=SIG_SNAP_M)
        sm = np.sort(shapely.line_locate_point(L, sig[near])) if len(near) else np.array([])
        stops = shape_stops.get(sid)
        if stops is None:
            continue
        js = JS[(JS.shape_id == sid) & (JS.kind == "junction")]
        for m in ms:
            nxt = sm[sm > m - 5]
            d_any = nxt[0] - m if len(nxt) else np.inf
            if m < stops[0] + C.TERMINUS_M or m > stops[-1] - C.TERMINUS_M:
                rows.append((sid, m, "terminus", -1, d_any))
                continue
            jj = js[(js.lo >= m - 5) & (js.lo <= m + NEAR_M)]
            if len(jj):
                r = jj.sort_values("lo").iloc[0]
                rows.append((sid, m, "near", int(r.j), r.lo - m))
            elif d_any > CLEAR_M:
                rows.append((sid, m, "base", -1, d_any))
            else:
                rows.append((sid, m, "other", -1, d_any))
    return pd.DataFrame(rows, columns=["shape_id", "m", "cls", "j", "d_sig"])


def main():
    trips, st, shp = T.load_gtfs()
    geoms = T.shape_lines(shp)
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet")
    ns["idx"] = np.rint(ns.m / STEP).astype(int)
    rep_trip = obs.groupby("shape_id").trip_id.first()
    stop_m = {k: g.m.to_numpy() for k, g in st[st.trip_id.isin(rep_trip.values)].groupby("trip_id")}
    shape_stops = {sid: stop_m[t] for sid, t in rep_trip.items()}
    J, JS, _ = build_junctions(ns, geoms, shape_stops)
    JS = JS.join(J[["kind", "name"]], on="j")

    pa = pd.read_parquet(C.CACHE / f"passages_{C.DATE}.parquet")
    pa = pa.merge(obs[["trip_id", "shape_id", "route_id", "places"]], on="trip_id")
    pa["places"] = pa.places.fillna(200)

    # ------------------------------------------------ classify every (shape, stop)
    cls = classify({sid: np.unique(g.m) for sid, g in pa.groupby("shape_id")}, geoms, shape_stops, JS)
    pa = pa.merge(cls[cls.cls.isin(["near", "base"])], on=["shape_id", "m"])
    pa = pa[pa.platform_stand_s.notna() & (pa.platform_stand_s > 0) & (pa.platform_stand_s < C.ANOMALY_MIN * 60)]
    pa["peak"] = T.peak(pa.dep_act)
    busy = pa.groupby("stop_id").size()
    edges = np.quantile(busy, np.linspace(0, 1, BANDS + 1)[1:-1])
    pa["band"] = np.searchsorted(edges, pa.stop_id.map(busy))
    print(f"stop passages: near-side {(pa.cls == 'near').sum():,}, comparison {(pa.cls == 'base').sum():,}")

    # ------------------------------------------------ comparison distributions: same stop group, else busyness band
    pa["grp"] = pa.stop_id.str[:4]
    base = pa[pa.cls == "base"]
    agg = dict(n="size", p50="median", p75=lambda v: v.quantile(.75), p85=lambda v: v.quantile(.85), wmean=wmean)
    B = base.groupby(["band", "peak"]).platform_stand_s.agg(**agg)
    print("comparison stops by busyness band (dwell s):\n", B.round(1).to_string())
    G = base.groupby(["grp", "peak"]).platform_stand_s.agg(**agg)
    G = G[G.n >= MIN_GROUP_N]
    near = pa[pa.cls == "near"].copy()
    kg = pd.MultiIndex.from_arrays([near.grp, near.peak])
    kb = pd.MultiIndex.from_arrays([near.band, near.peak])
    use_g = kg.isin(G.index)
    for c in ("p50", "p75", "p85", "wmean"):
        near["b_" + c] = np.where(use_g, G[c].reindex(kg).to_numpy(), B[c].reindex(kb).to_numpy())
    near["baseline"] = np.where(use_g, "same stop group", "busyness band")
    near["held"] = near.platform_stand_s > near.b_p85
    # conservative variant: busyness-band stops get at least hub-level boarding (90th pct of the group baselines)
    hub_w = base.groupby("grp").platform_stand_s.agg(["size", wmean]).query(f"size >= {2 * MIN_GROUP_N}")["wmean"].quantile(.9)
    near["b_wmean_low"] = np.where(use_g, near.b_wmean, np.maximum(near.b_wmean, hub_w))
    print(f"hub-level boarding for the conservative variant: {hub_w:.1f} s (winsorised mean)")

    # null distribution of the lock statistic at the comparison stops
    null = np.array([lock_stat(g)[0] for _, g in base.groupby("stop_id") if len(g) >= MIN_N])
    null = null[np.isfinite(null)]
    thr = np.quantile(null, 0.95)
    print(f"signal-lock threshold n·ΔR² = {thr:.1f} (95th pct of {len(null)} comparison stops)")

    # ------------------------------------------------ per near-side stop
    out, runs = [], []
    for (stop_id, j), g in near.groupby(["stop_id", "j"]):
        if len(g) < MIN_N:
            continue
        d = g.platform_stand_s.to_numpy()
        cap = np.quantile(d, WINSOR_Q)
        hidden = max(0.0, np.minimum(d, cap).mean() - g.b_wmean.mean())
        hidden_low = max(0.0, np.minimum(d, cap).mean() - g.b_wmean_low.mean())
        stat, cyc = lock_stat(g)
        w = np.clip(np.minimum(d, cap) - g.b_p50.to_numpy(), 0, None)
        per = w / w.sum() * hidden * len(g) if w.sum() > 0 else np.zeros(len(g))
        lf = np.where(g.peak, C.LOAD_FACTOR["peak"], C.LOAD_FACTOR["offpeak"])
        runs.append(pd.DataFrame({"shape_id": g.shape_id.to_numpy(), "j": j, "trip_id": g.trip_id.to_numpy(),
                                  "hidden_s": per, "held": g.held.to_numpy()}))
        L, m0 = geoms[g.shape_id.iat[0]], g.m.iat[0]
        p0, p1 = shapely.line_interpolate_point(L, [m0, m0 + 60])
        out.append({"stop_id": stop_id, "stop_name": g.stop_name.iat[0], "j": j, "junction": J.at[j, "name"],
                    "dir": compass(p1.x - p0.x, p1.y - p0.y),
                    "lines": " ".join(sorted(g.route_id.unique(), key=lambda x: (len(x), x))),
                    "d_signal_m": round(g.d_sig.median()), "trams": len(g),
                    "p50": g.platform_stand_s.median(), "p75": g.platform_stand_s.quantile(.75),
                    "p85": g.platform_stand_s.quantile(.85),
                    "baseline": g.baseline.mode().iat[0], "b_p50": g.b_p50.mean(), "b_p75": g.b_p75.mean(), "b_p85": g.b_p85.mean(),
                    "held_share": g.held.mean(), "peak_held_share": g.held[g.peak].mean() if g.peak.any() else np.nan,
                    "hidden_s": hidden, "hidden_s_low": hidden_low, "tram_h": hidden * len(g) / 3600,
                    "tram_h_low": hidden_low * len(g) / 3600,
                    "pax_h": (per * g.places.to_numpy() * lf).sum() / 3600,
                    "lock_stat": stat, "lock_cycle_s": cyc, "locked": stat > thr,
                    "x": J.at[j, "x"], "y": J.at[j, "y"]})
    N = pd.DataFrame(out).sort_values("pax_h", ascending=False)
    N["p75_excess"] = N.p75 - N.b_p75
    N["p85_excess"] = N.p85 - N.b_p85
    N.round(3).to_csv(C.OUT / f"nearside_{C.DATE}.csv", index=False)
    pd.concat(runs).to_parquet(C.CACHE / f"nearside_runs_{C.DATE}.parquet")

    print(f"\n{len(N)} near-side stops (≥ {MIN_N} trams). Signal wait hidden in platform dwell: {N.tram_h.sum():.0f} tram-h/day "
          f"(conservative {N.tram_h_low.sum():.0f}), "
          f"{N.pax_h.sum():,.0f} passenger-h/day; held share median {N.held_share.median():.0%}; "
          f"{N.locked.mean():.0%} locked to a signal cycle")
    print(N.baseline.value_counts().to_string())
    print(N.head(30)[["stop_name", "junction", "lines", "trams", "baseline", "p50", "p85", "b_p85", "held_share", "hidden_s",
                      "pax_h", "lock_stat", "lock_cycle_s"]].round(2).to_string())
    print("wrote", C.OUT / f"nearside_{C.DATE}.csv")


if __name__ == "__main__":
    main()
