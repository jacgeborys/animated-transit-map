"""
Bus step 5 — animation: how stuck the buses are, through the day (run with TA_MODE=bus, after bus_corridors.py).

  * the bus network = 80 m directional cells (same as the congestion map), drawn along the real bus path,
    offset to the right-hand side so both directions show
  * every frame = a Gaussian-weighted window CENTRED on the clock (sigma SIGMA_MIN = 15 min, +-45 min, ~1 h):
    each bus fades in and out of a stretch's average instead of jumping in/out at a window edge
  * colour = speed WITHOUT platform dwell relative to the pooled stretch's free flow, continuous ramp;
    when too few buses pass to measure, the last measured colour is HELD for up to HOLD_MIN, then grey
  * line width = buses per hour (same smoothing)
  * bottom strip: buses "standing in traffic" city-wide = excess time vs free flow per minute / 60

Output: _output/bus/anim/autobusy_korki_<view>.mp4 (+ stills with --stills)
Usage:  TA_MODE=bus py -3.11 live/analysis/bus_anim.py --view centre [--stills 8:00,12:00,17:00]
"""

import argparse
import json

import numpy as np
from scipy import sparse
from scipy.ndimage import convolve1d
import pandas as pd
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize, LinearSegmentedColormap

import ta_config as C
import ta_common as T
assert C.MODE == "bus", "run with TA_MODE=bus"
import pngs as P
from pngs import BG, INK, INK2, MUTED, RULE, NET, WATER, HEAD

CELL = 80
SIGMA_MIN = 15                 # Gaussian time weighting (min); kernel +-KH_MIN -> effectively ~1 h
KH_MIN = 45
CLOSE_MIN_SCHED_H = 4          # closure: >= this many buses/hour SCHEDULED ...
CLOSE_MAX_SHARE = 0.2          # ... but < 20 % of them observed ...
CLOSE_MIN_MIN = 30             # ... for >= 30 minutes, agreed by >= 60 % of the pooled neighbours
CLOSED_COL = "#4a4a47"
HOLD_MIN = 60                   # keep the last measured colour this long when no bus passes
STEP_MIN = 1
T0, T1 = 5 * 60, 23 * 60
MIN_BUSES_H = 3                # smoothed buses/hour needed to MEASURE a colour (below: hold the last one)
MIN_TRIPS_DAY = 40
REF_MIN_BUSES = 2              # buses an hour (pooled average) for that hour to count towards free flow
MAX_KMH = 90                   # GPS jump filter (was dm < 300 m: dropped 11 % of the distance, mostly normal 30-50 km/h driving)
OFFSET_M = 14                   # right-hand offset of each direction's line (thick lines: keep directions apart)
FPS = 30
FFMPEG = r"C:\ffmpeg\bin\ffmpeg.exe"
# speed as a share of free flow -> CONTINUOUS colour (same ramp as the PNG set). Discrete classes flickered:
# a stretch wobbling 69 % <-> 71 % jumped a whole class.
RATIO_NORM = Normalize(0.2, 1.0)
# stuck -> free: deep violet, purple, magenta, red, orange, yellow (broader than the PNG ramp, readable on grey)
RAMP_STUCK = LinearSegmentedColormap.from_list("stuck", ["#2a0b4f", "#5b1a8e", "#a1258f", "#e0435e", "#f7883a", "#fde36a"])
# line width (points) = LW_0 + LW_K * buses^LW_P (capped at LW_CAP): exponent > 0.5 -> few buses = hairline,
# busy trunks swell
LW_0, LW_K, LW_P, LW_CAP = 0.25, 0.085, 0.9, 300      # buses per HOUR; exponent 0.9 = close to proportional
NODATA = "#b9b9b5"
# frame colours (grey background)
A_BG, A_NET, A_WATER, A_RULE = "#c6c6c2", "#d9d9d5", "#a9bac6", "#b4b4b0"


def width(nb):
    return LW_0 + LW_K * np.power(np.clip(nb, 0, LW_CAP), LW_P)
VIEWS = {"centre": (637600, 487600, 4200), "city": None}


def prepare():
    """Spread every non-dwell GPS interval over the 10 m network samples it covers (its own shape), so each 80 m
    directional cell gets the time actually spent in it; then per (cell, minute): distance, time, bus passages."""
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    iv = pd.read_parquet(C.CACHE / f"intervals_{C.DATE}.parquet",
                         columns=["trip_id", "t0", "dt", "m", "dm", "kmh", "stand", "zone", "anomaly"])
    iv = iv[~iv.anomaly & (iv.kmh <= MAX_KMH) & (iv.zone != "terminus") & ~(iv.stand & (iv.zone == "platform"))]
    iv = iv.join(obs.set_index("trip_id").shape_id, on="trip_id")
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet", columns=["shape_id", "m", "x", "y", "heading", "street"])
    ns = ns[ns.shape_id.isin(set(obs.shape_id))].sort_values(["shape_id", "m"]).reset_index(drop=True)
    hs = (np.floor(((ns.heading.to_numpy() + 22.5) % 360) / 45)).astype(np.int64)
    ckey = (np.floor(ns.x.to_numpy() / CELL).astype(np.int64) * 100000 + np.floor(ns.y.to_numpy() / CELL).astype(np.int64)) * 8 + hs
    sh_codes, sh_uni = pd.factorize(ns.shape_id)
    start = pd.Series(np.arange(len(ns))).groupby(sh_codes).min().to_numpy()
    count = np.bincount(sh_codes)
    code = pd.Series(np.arange(len(sh_uni)), index=sh_uni)

    sc = iv.shape_id.map(code).to_numpy()
    ok = ~np.isnan(sc)
    iv = iv[ok]; sc = sc[ok].astype(np.int64)
    a0 = np.floor((iv.m.to_numpy() - iv.dm.to_numpy() / 2) / 10).astype(np.int64)
    n = np.maximum(np.ceil(iv.dm.to_numpy() / 10).astype(np.int64), 1)
    rep = np.repeat(np.arange(len(iv)), n)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)                 # 0..n-1 within each interval
    j = np.clip(a0[rep] + off, 0, count[sc][rep] - 1)
    row = start[sc][rep] + j
    frac = (off + 0.5) / n[rep]
    S = pd.DataFrame({"cell": ckey[row],
                      "minute": ((iv.t0.to_numpy()[rep] + iv.dt.to_numpy()[rep] * frac) // 60).astype(np.int32),
                      "dt": (iv.dt.to_numpy() / n)[rep].astype(np.float32),
                      "dm": (iv.dm.to_numpy() / n)[rep].astype(np.float32),
                      "trip": pd.factorize(iv.trip_id)[0][rep].astype(np.int32)})
    print(f"{len(iv):,} intervals -> {len(S):,} 10 m pieces")
    S["hour"] = S.minute // 60

    # cells with enough buses; everything below is per cell index k
    trips = S.groupby("cell").trip.nunique()
    good = trips[trips >= MIN_TRIPS_DAY].index
    cells = pd.DataFrame(index=good)
    cells["k"] = np.arange(len(cells))
    S = S[S.cell.isin(good)]
    S["k"] = S.cell.map(cells.k).to_numpy()
    nc = len(cells)

    # pool each cell with its neighbours along the bus routes (~240 m): 80 m alone is too noisy (single red lights)
    nsk = pd.Series(ckey).map(cells.k).to_numpy()
    nxt_k, nxt_s = np.roll(nsk, -1), np.roll(sh_codes, -1)
    e = (sh_codes == nxt_s) & ~np.isnan(nsk) & ~np.isnan(nxt_k) & (nsk != nxt_k)
    i0, i1 = nsk[e].astype(np.int64), nxt_k[e].astype(np.int64)
    W = sparse.coo_matrix((np.ones(2 * len(i0)), (np.r_[i0, i1], np.r_[i1, i0])), shape=(nc, nc)).tocsr()
    W.data[:] = 1.0
    W = W + sparse.identity(nc, format="csr")

    # free flow on the POOLED stretch: 2nd-4th fastest hours among hours with >= REF_MIN_BUSES buses (pooled average).
    # History: >= 60 s per 80 m cell alone dropped Okopowa / Al. Solidarnosci (faster = fewer seconds); then
    # >= 600 bus-metres dropped every other cell on 4-buses/h streets (Kinowa, Rydygiera) because the metres depend on
    # how much of the route happens to fall inside each 80 m grid square. Counting buses is geometry-free.
    hk = S.k.to_numpy() * 24 + S.hour.clip(0, 23).to_numpy()
    H_dm = W @ np.bincount(hk, weights=S.dm.to_numpy(), minlength=nc * 24).reshape(nc, 24)
    H_dt = W @ np.bincount(hk, weights=S.dt.to_numpy(), minlength=nc * 24).reshape(nc, 24)
    fp = S.sort_values("minute").drop_duplicates(["k", "trip"])             # one passage per bus and cell
    H_n = np.bincount(fp.k.to_numpy() * 24 + fp.hour.clip(0, 23).to_numpy(), minlength=nc * 24).reshape(nc, 24)
    H_n = (W @ H_n) / np.asarray(W.sum(1))                                  # buses per hour, averaged over the pool
    pace = np.where((H_n >= REF_MIN_BUSES) & (H_dm > 0), H_dt / np.maximum(H_dm, 1e-9), np.inf)
    ps = np.sort(pace, axis=1)
    ref = np.where(np.isfinite(ps[:, 3]), ps[:, 1:4].mean(axis=1), np.nan)   # needs >= 4 qualifying hours
    cells["ref_pace"] = ref
    print(f"{nc:,} cells with >= {MIN_TRIPS_DAY} buses/day, {np.isfinite(ref).sum():,} with a free-flow reference")

    mins = np.arange(T0 - KH_MIN, T1 + KH_MIN + 1)
    S = S[(S.minute >= mins[0]) & (S.minute <= mins[-1])]
    mi = (S.minute - mins[0]).to_numpy()
    nm = len(mins)
    flat = S.k.to_numpy() * nm + mi
    DM = np.bincount(flat, weights=S.dm.to_numpy(), minlength=nc * nm).reshape(nc, nm)
    DT = np.bincount(flat, weights=S.dt.to_numpy(), minlength=nc * nm).reshape(nc, nm)
    first = S.assign(mi=mi).sort_values("minute").drop_duplicates(["k", "trip"])   # one passage per bus and cell
    NB = np.bincount(first.k.to_numpy() * nm + first.mi.to_numpy(), minlength=nc * nm).reshape(nc, nm).astype(float)
    DMs, DTs = W @ DM, W @ DT                                               # bus count stays the cell's own
    rps = cells.ref_pace.to_numpy()                                         # pooled free-flow pace per cell
    EX = np.nan_to_num(DT - DM * rps[:, None])                              # excess s vs free flow, per minute (own cell)
    good = cells.index[np.isfinite(rps)]                                    # only these get drawn
    NBs = NB
    # geometry: each cell along its busiest shape's samples (+-1 sample so neighbouring cells join)
    runs = obs.groupby("shape_id").size()
    ns["cell"], ns["runs"] = ckey, ns.shape_id.map(runs).to_numpy()
    sel = ns[ns.cell.isin(good)]
    best = sel.sort_values("runs", ascending=False).drop_duplicates("cell").set_index("cell").shape_id
    sel = sel[sel.shape_id.to_numpy() == best.reindex(sel.cell).to_numpy()]
    paths = [None] * nc
    long_before = 0
    for (cell, sid), g in sel.groupby(["cell", "shape_id"]):
        # a route can pass the same cell twice (suburban loop coming back along the same road): use only the longest
        # contiguous run of its samples, or everything between the two visits gets drawn as this one cell (Zamienie)
        ix = g.index.to_numpy()
        runs = np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1)
        long_before += len(runs) > 1
        r = max(runs, key=len)
        p = ns.loc[max(r[0] - 1, 0): r[-1] + 1]
        p = p[p.shape_id == sid]
        hh = np.radians(p.heading.to_numpy())
        paths[cells.k[cell]] = np.column_stack([p.x.to_numpy() + np.cos(hh) * OFFSET_M, p.y.to_numpy() - np.sin(hh) * OFFSET_M])
    print(f"cells visited twice by their route (loop): {long_before:,} -> drawn as the longest run only")
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    SCH = sched_passages(ns, ckey, cells, mins)
    cs = pd.DataFrame({"cell": ckey, "street": ns.street.to_numpy()}).dropna()
    cells["street"] = cs.groupby(["cell", "street"]).size().reset_index().sort_values(0).drop_duplicates("cell", keep="last")         .set_index("cell").street.reindex(cells.index)
    return cells, mins, f32(DMs), f32(DTs), f32(NBs), f32(EX), paths, rps, f32(SCH), W


# background: OSM roads by hierarchy (1 motorway, 2 trunk, 3 primary, 4 secondary, 5 tertiary) so viewers can navigate
ROAD_STYLE = {1: (1.1, "#dcdcd8"), 2: (1.0, "#dcdcd8"), 3: (0.8, "#d8d8d4"), 4: (0.6, "#d5d5d1"), 5: (0.4, "#d1d1cd")}


def draw_roads(ax, bounds):
    import geopandas as gpd
    x0, y0, x1, y1 = bounds
    bb = gpd.GeoSeries([shapely.box(x0 - 500, y0 - 500, x1 + 500, y1 + 500)], crs=C.CRS).to_crs(4326).total_bounds
    r = gpd.read_file(C.OSM_ROADS, bbox=tuple(bb), columns=["hierarchy"]).to_crs(C.CRS)
    r = r[r.hierarchy.astype(float) <= 5]
    for h in sorted(ROAD_STYLE, reverse=True):                     # minor first, motorways on top
        lw, col = ROAD_STYLE[h]
        g = r[r.hierarchy.astype(float) == h].geometry
        lines = [np.asarray(l.coords) for geom in g for l in getattr(geom, "geoms", [geom])]
        ax.add_collection(LineCollection(lines, colors=col, linewidths=lw, capstyle="round", zorder=2))


def kernel():
    t = np.arange(-KH_MIN, KH_MIN + 1)
    w = np.exp(-0.5 * (t / SIGMA_MIN) ** 2)
    return (w / w.sum()).astype(np.float32)


def sched_passages(ns, ckey, cells, mins):
    """Scheduled bus passages per (cell, minute): every trip of the day, timetable interpolated along its shape."""
    from match_trips import sched_curve
    trips, st, _ = T.load_gtfs()
    shp_len = ns.groupby("shape_id").m.max() + 10
    last = st.groupby("trip_id").m.max()
    scale = (trips.set_index("trip_id").shape_id.map(shp_len) / last).clip(0.97, 1.03)
    st = st.assign(m=st.m * st.trip_id.map(scale))
    kk = pd.Series(ckey).map(cells.k).to_numpy()
    sh = ns.shape_id.to_numpy()
    chg = np.r_[True, (ckey[1:] != ckey[:-1]) | (sh[1:] != sh[:-1])]          # first sample of each cell run
    runs = pd.DataFrame({"shape_id": sh[chg], "m": ns.m.to_numpy()[chg], "k": kk[chg]}).dropna()
    rb = {s: g for s, g in runs.groupby("shape_id")}
    nm = len(mins)
    acc = np.zeros(len(cells) * nm)
    st_by = {t: g for t, g in st.groupby("trip_id")}
    for tr in trips[trips.shape_id.isin(rb)].itertuples():
        g = rb[tr.shape_id]
        xp, fp = sched_curve(st_by[tr.trip_id])
        t = np.interp(g.m.to_numpy(), xp, fp) // 60 - mins[0]
        ok = (t >= 0) & (t < nm)
        np.add.at(acc, g.k.to_numpy()[ok].astype(np.int64) * nm + t[ok].astype(np.int64), 1)
    return acc.reshape(len(cells), nm)


def raw_vehicles(cells, mins):
    """Distinct buses per minute in each cell's 80 m grid square from ALL raw GPS fixes (matched or not)."""
    fx = T.load_fixes()
    g = np.floor(fx.x.to_numpy() / CELL).astype(np.int64) * 100000 + np.floor(fx.y.to_numpy() / CELL).astype(np.int64)
    d = pd.DataFrame({"g": g, "mi": (fx.t.to_numpy() // 60).astype(np.int64) - mins[0], "veh": fx.veh.to_numpy()})
    d = d[(d.mi >= 0) & (d.mi < len(mins))].drop_duplicates(["g", "mi", "veh"])
    cg = cells.index.to_numpy() // 8                                        # cell key -> its grid square
    gi = pd.Series(np.arange(len(np.unique(cg))), index=np.unique(cg))
    d = d[d.g.isin(gi.index)]
    nm = len(mins)
    M = np.bincount(d.g.map(gi).to_numpy() * nm + d.mi.to_numpy(), minlength=len(gi) * nm).reshape(len(gi), nm)
    return M[gi.reindex(cg).to_numpy()].astype(np.float32)


def all_frames(DM, DT, NB, RP, mins, SCH, W, RAWV):
    """Smoothed ratio (held between buses) and buses/hour for every frame minute T0..T1: arrays (cells, frames)."""
    k = kernel()
    sm = lambda A: convolve1d(A, k, axis=1, mode="constant")
    dm, dt, nbh = sm(DM), sm(DT), sm(NB) * 60                              # nbh = weighted buses per hour
    f = (mins >= T0) & (mins <= T1)
    dm, dt, nbh = dm[:, f], dt[:, f], nbh[:, f]
    ok = (nbh >= MIN_BUSES_H) & (dt > 0) & (dm > 0) & np.isfinite(RP)[:, None]
    ratio = np.where(ok, dm / np.maximum(dt, 1e-9) * np.nan_to_num(RP)[:, None], np.nan).astype(np.float32)
    ratio = pd.DataFrame(ratio.T).ffill(limit=HOLD_MIN).to_numpy().T       # hold the last measured colour
    # closures: buses scheduled but (almost) none observed, on a stretch of neighbours, for >= CLOSE_MIN_MIN
    sch = sm(SCH)[:, f] * 60
    # ... and the RAW GPS must be empty too: in peak jams very late buses (> 25 min) go unmatched although they are
    # physically there (Krakowska, Wolczynska, Grojecka 24.11) - those are not closures. Real closure = no vehicles.
    raw = sm(RAWV)[:, f] * 60
    flag = (sch >= CLOSE_MIN_SCHED_H) & (nbh < CLOSE_MAX_SHARE * sch) & (raw < CLOSE_MAX_SHARE * sch)
    deg = np.asarray(W.sum(1)).ravel()
    flag &= (W @ flag.astype(np.float32)) / deg[:, None] >= 0.6
    gap = flag.mean(0) > 0.05                                               # network-wide -> GPS feed gap, not a closure
    flag[:, gap] = False
    closed = np.zeros_like(flag)
    for r in np.flatnonzero(flag.any(1)):
        x = flag[r].astype(np.int8)
        e = np.flatnonzero(np.diff(np.r_[0, x, 0]))
        for a0, a1 in zip(e[::2], e[1::2]):
            if a1 - a0 >= CLOSE_MIN_MIN:
                closed[r, a0:a1] = True
    ratio[closed] = np.nan
    return ratio, nbh, mins[f], closed


def log_closures(cells, CL, fmins):
    """Closed stretches merged per street & direction -> _output/bus/closures_<date>.csv."""
    rows = []
    for k in np.flatnonzero(CL.any(1)):
        e = np.flatnonzero(np.diff(np.r_[0, CL[k].astype(np.int8), 0]))
        for a0, a1 in zip(e[::2], e[1::2]):
            rows.append((cells.street.iloc[k], ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][cells.index[k] % 8],
                         int(fmins[a0]), int(fmins[a1 - 1]), k))
    if not rows:
        print("no closures detected"); return
    d = pd.DataFrame(rows, columns=["street", "dir", "t0", "t1", "k"])
    g = d.groupby(["street", "dir"]).agg(t0=("t0", "min"), t1=("t1", "max"), cells=("k", "nunique")).reset_index()
    g = g[g.cells >= 3].sort_values("cells", ascending=False)
    g["from"] = g.t0.map(lambda t: f"{t // 60}:{t % 60:02d}"); g["to"] = g.t1.map(lambda t: f"{t // 60}:{t % 60:02d}")
    g["km"] = (g.cells * CELL / 1000).round(1)
    g[["street", "dir", "from", "to", "km", "cells"]].to_csv(C.OUT / f"closures_{C.DATE}.csv", index=False)
    print(f"closures: {len(g)} street-directions")
    print(g[["street", "dir", "from", "to", "km"]].head(15).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="centre", choices=VIEWS)
    ap.add_argument("--stills", default="")
    a = ap.parse_args()

    cells, mins, DM, DT, NB, EX, paths, RP, SCH, W = prepare()
    keep = np.array([p is not None and len(p) >= 2 for p in paths])
    print(f"{len(cells):,} cells, {keep.sum():,} with a path; frames every {STEP_MIN} min")
    D = json.loads((C.OUT / f"corridors_{C.DATE}.json").read_text(encoding="utf-8"))

    # network-wide: buses 'standing' in traffic = excess s vs free flow per minute / 60
    stuck = EX.sum(0) / 60                       # signed sum: random +- noise cancels, real delay stays
    stuck_s = np.convolve(stuck, kernel(), mode="same")
    R, NBH, fmins, CL = all_frames(DM, DT, NB, RP, mins, SCH, W, raw_vehicles(cells, mins))
    log_closures(cells, CL, fmins)
    stuck_f = stuck_s[(mins >= T0) & (mins <= T1)]
    print(f"frames {len(fmins)}, coloured cells at 8:00: {np.isfinite(R[:, 180]).sum():,}")

    if VIEWS[a.view]:
        cx, cy, half = VIEWS[a.view]
        bounds = (cx - half, cy - half * 0.86, cx + half, cy + half * 0.86)
        lw_scale = 1.0
    else:
        allp = np.concatenate([p for p, k in zip(paths, keep) if k])
        x0, x1 = np.percentile(allp[:, 0], [2, 98]); y0, y1 = np.percentile(allp[:, 1], [2, 98])
        w = max(x1 - x0, (y1 - y0) / 0.86)
        bounds = ((x0 + x1) / 2 - w / 2, (y0 + y1) / 2 - w * 0.43, (x0 + x1) / 2 + w / 2, (y0 + y1) / 2 + w * 0.43)
        lw_scale = 0.7
    water = P.context_layers(bounds)

    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=A_BG)
    fig.text(0.06, 0.965, "Autobusy w korkach:\njeden dzień w Warszawie", fontsize=24, fontweight=800, family=HEAD,
             va="top", color=INK, linespacing=1.1)
    fig.text(0.06, 0.857, "Kolor = prędkość autobusu w porównaniu z jazdą bez korków w tym samym miejscu\n"
             "(bez postojów na przystankach), wygładzona w oknie ok. 1 godziny. Grubość = autobusy na godzinę.",
             fontsize=10.5, color=INK2, va="top", linespacing=1.45)
    cb = fig.add_axes([0.06, 0.776, 0.40, 0.009])
    cb.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=RAMP_STUCK, extent=[0.2, 1.0, 0, 1])
    cb.set_yticks([]); cb.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    cb.set_xticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8, color=INK2)
    cb.tick_params(length=0, pad=2)
    for sp in cb.spines.values():
        sp.set_visible(False)
    cb.set_title("prędkość wobec jazdy bez korków (ciemne = stoi)", fontsize=8.6, color=INK2, loc="left", pad=3)
    fig.text(0.56, 0.797, "autobusów na godzinę", fontsize=8.6, color=INK2, va="center")
    for j, n in enumerate((10, 50, 150)):                                   # width key
        x = 0.56 + j * 0.13
        w = width(n) * lw_scale
        fig.add_artist(plt.Line2D([x, x + 0.04], [0.78, 0.78], lw=w, color="#6f706c", solid_capstyle="butt",
                                  transform=fig.transFigure))
        fig.text(x + 0.047, 0.78, f"{n}", fontsize=8.3, color=INK2, va="center")
    clock = fig.text(0.94, 0.965, "", fontsize=30, fontweight=800, family=HEAD, ha="right", va="top", color=INK)

    ax = fig.add_axes([0.02, 0.175, 0.96, 0.575]); ax.set_aspect("equal"); ax.axis("off"); ax.set_facecolor(A_BG)
    if len(water):
        water.plot(ax=ax, color=A_WATER, linewidth=0, zorder=1)
    draw_roads(ax, bounds)
    segs = [p for p, k in zip(paths, keep) if k]
    idx = np.flatnonzero(keep)
    lc = LineCollection(segs, linewidths=0.5, colors=NODATA, capstyle="butt", zorder=3)
    ax.add_collection(lc)
    lcc = LineCollection([], linewidths=1.3 * lw_scale, colors=CLOSED_COL, linestyles=(0, (2, 1.6)), capstyle="butt", zorder=4)
    ax.add_collection(lcc)
    fig.add_artist(plt.Line2D([0.56, 0.60], [0.762, 0.762], lw=1.3, color=CLOSED_COL, linestyle=(0, (2, 1.6)),
                              transform=fig.transFigure))
    fig.text(0.607, 0.762, "brak autobusów mimo rozkładu (zamknięcie, objazd)", fontsize=8, color=INK2, va="center")
    ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3])

    sx = fig.add_axes([0.08, 0.065, 0.86, 0.075])
    tt = fmins / 60
    sx.fill_between(tt, stuck_f, color="#b59ac4", lw=0)
    sx.plot(tt, stuck_f, color="#5b1a8e", lw=1.2)
    cur = sx.axvline(T0 / 60, color=INK, lw=1.2)
    dot, = sx.plot([], [], "o", color=INK, ms=4)
    sx.set_xlim(T0 / 60, T1 / 60); sx.set_ylim(0, stuck_f.max() * 1.15)
    sx.set_xticks(range(6, 24, 2)); sx.set_xticklabels([f"{h}:00" for h in range(6, 24, 2)], fontsize=8)
    sx.tick_params(axis="y", labelsize=7.5, length=0); sx.tick_params(axis="x", length=0)
    for s in sx.spines.values():
        s.set_visible(False)
    sx.grid(axis="y", color=A_RULE, lw=0.5); sx.set_facecolor(A_BG)
    sx.set_title("Cała sieć: ile autobusów naraz „stoi” w korkach (strata czasu wobec jazdy bez korków)", fontsize=8.6,
                 color=INK2, loc="left", pad=4)
    fig.text(0.06, 0.012, "Dane: GPS autobusów ZTM, rozkład GTFS (mkuran.pl), OpenStreetMap · wtorek 24.11.2026",
             fontsize=7.4, color="#5d5e5a", va="bottom")

    nodata = np.array(matplotlib.colors.to_rgba(NODATA))

    def draw(i):
        ratio, nb, cl = R[idx, i], NBH[idx, i], CL[idx, i]
        has = ~np.isnan(ratio)
        col = np.where(has[:, None], RAMP_STUCK(RATIO_NORM(np.clip(np.nan_to_num(ratio, nan=1), 0.2, 1.0))), nodata)
        lw = np.where(cl, 0.0, np.where(has, width(nb) * lw_scale, 0.3 * lw_scale))
        lcc.set_segments([segs[j] for j in np.flatnonzero(cl)])
        # grey first, then thick before thin (busy trunks under the side streets), stuck last on top
        order = np.lexsort((-np.nan_to_num(ratio, nan=2), has))
        lc.set_segments([segs[j] for j in order]); lc.set_color(col[order]); lc.set_linewidth(lw[order])
        t = fmins[i]
        clock.set_text(f"{t // 60}:{t % 60:02d}")
        cur.set_xdata([t / 60, t / 60]); dot.set_data([t / 60], [stuck_f[i]])
        return lc, lcc, clock, cur, dot

    outdir = C.OUT / "anim"
    outdir.mkdir(parents=True, exist_ok=True)
    if a.stills:
        for s in a.stills.split(","):
            h, mm = map(int, s.split(":"))
            i = int(np.flatnonzero(fmins == h * 60 + mm)[0])
            draw(i)
            f = outdir / f"still_{a.view}_{h:02d}{mm:02d}.png"
            fig.savefig(f, dpi=135, facecolor=A_BG); print("  ", f.name)
        return
    frames = [int(np.flatnonzero(fmins == t)[0]) for t in range(T0, T1 + 1, STEP_MIN)]
    plt.rcParams["animation.ffmpeg_path"] = FFMPEG
    writer = animation.FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    out = outdir / f"autobusy_korki_{a.view}.mp4"
    anim = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(str(out), writer=writer, dpi=135, savefig_kwargs={"facecolor": A_BG})
    print("wrote", out, f"({len(frames)} frames, {len(frames) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
