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

Output: _output/bus/anim/autobusy_korki_<date>_<view>.mp4 (+ stills with --stills); TA_DATE, TA_T1 (see ta_config)
Usage:  TA_MODE=bus py -3.11 live/analysis/bus_anim.py --view centre [--stills 8:00,12:00,17:00]
"""

import argparse
import gc
import os
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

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
import pngs as P
from pngs import BG, INK, INK2, MUTED, RULE, NET, WATER, HEAD

CELL = 80
SIGMA_MIN = 15                 # Gaussian time weighting (min); kernel +-KH_MIN -> effectively ~1 h
KH_MIN = 45
CLOSE_MIN_SCHED_H = 4          # closure: >= this many buses/hour SCHEDULED ...
CLOSE_MAX_SHARE = 0.2          # ... but < 20 % of them observed ...
CLOSE_MIN_MIN = 30             # ... for >= 30 minutes, agreed by >= 60 % of the pooled neighbours
CLOSED_COL = "#ecece8"              # closed stretch: solid pale grey, lighter than the background = "switched off"
PLANNED_COL = "#d8d8d3"             # planned closure (timetable skips the street): quieter grey, thin
HOLD_MIN = 60                   # keep the last measured colour this long when no bus passes
STEP_MIN = 1
T0 = 5 * 60
# last frame (TA_T1=HH:MM for a day still being collected; default 23:00)
T1 = (lambda v: int(v.split(":")[0]) * 60 + int(v.split(":")[1]))(os.environ.get("TA_T1", "23:00"))
MIN_BUSES_H = 3                # smoothed buses/hour needed to MEASURE a colour (below: hold the last one)
MIN_TRIPS_DAY = 40
SCHED_MIN_H = 1.0              # default network: a cell is kept when >= 1 bus/hour is SCHEDULED through it (window avg)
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
LW_0, LW_K, LW_P, LW_CAP = 0.45, 0.066, 1.0, 300      # buses per HOUR; proportional (trunks ~15-20 % wider than ^0.9)
MEM_SHARE = float(os.environ.get("TA_MEM_SHARE", 0.4))              # chunks / blocks are sized to this share of the RAM free at that moment
NODATA = "#b9b9b5"
# frame colours (grey background)
A_BG, A_NET, A_WATER, A_RULE = "#c6c6c2", "#d9d9d5", "#a9bac6", "#b4b4b0"

# ---------------------------------------------------------------- theme: TA_THEME=dark -> near-black, jams GLOW
THEME = os.environ.get("TA_THEME", "grey").lower()
DARK = THEME == "dark"
SUFFIX = "_dark" if DARK else ""
K_WKEY, K_FOOT, K_FILL, K_LINE, K_CB = "#6f706c", "#5d5e5a", "#b59ac4", "#5b1a8e", "prędkość wobec jazdy bez korków (ciemne = stoi)"
GLOW_FROM = 0.75                                    # dark theme: glow starts below 75 % of free flow, full at 25 %
if DARK:
    # lightness RISES towards "stuck" (index 0 = stuck, as for the grey ramp): pale yellow ... deep indigo
    RAMP_STUCK = LinearSegmentedColormap.from_list("stuck_dark", ["#fff3c4", "#ffd35a", "#fb8a3c", "#e8475c", "#b02f8a",
                                                                  "#6a2c91", "#2c3170"])
    NODATA, CLOSED_COL, PLANNED_COL = "#2e3038", "#4b4e58", "#3a3c44"
    A_BG, A_NET, A_WATER, A_RULE = "#0e0f14", "#1d1f26", "#16202c", "#2a2c34"
    INK, INK2 = "#f1f1f3", "#b4b6be"
    K_WKEY, K_FOOT, K_FILL, K_LINE, K_CB = "#9a9ca5", "#7d808a", "#4a2346", "#ff6a7a", "prędkość wobec jazdy bez korków (jasne = stoi)"
    plt.rcParams.update({"text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})


def width(nb):
    return LW_0 + LW_K * np.power(np.clip(nb, 0, LW_CAP), LW_P)
AX_RATIO = 0.600 * 10 / (0.96 * 8)          # map axes height / width (figure 8 x 10 in)
# view -> (centre x, centre y, half width m, line-width scale); "mid" = centre extended north past Most Grota
VIEWS = {"centre": (637600, 487600, 4200, 1.0), "mid": (637600, 489140, 6471, 0.85), "city": None}


def avail_bytes():
    """Free RAM right now (psutil if present, else the Windows API)."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.ullAvailPhys)


def budget(bytes_per_unit, lo, hi):
    """How many units fit into MEM_SHARE of the RAM that is free NOW (re-checked before every chunk/block)."""
    return int(np.clip(avail_bytes() * MEM_SHARE / bytes_per_unit, lo, hi))


def add_flat(acc, idx, w=None):
    """acc.ravel()[idx] += w without a full-size temporary (bincount over the unique indices only)."""
    u, inv = np.unique(idx, return_inverse=True)
    acc.ravel()[u] += np.bincount(inv, weights=w).astype(acc.dtype) if w is not None else np.bincount(inv).astype(acc.dtype)


def expand(iv_c, sc_c, start, count, ckey):
    """GPS intervals -> 10 m pieces on their own shape: (cell key, minute, dt, dm, trip) arrays."""
    m, dm, t0, dt = iv_c.m.to_numpy(), iv_c.dm.to_numpy(), iv_c.t0.to_numpy(), iv_c.dt.to_numpy()
    a0 = np.floor((m - dm / 2) / 10).astype(np.int64)
    n = np.maximum(np.ceil(dm / 10).astype(np.int64), 1)
    rep = np.repeat(np.arange(len(iv_c)), n)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    row = start[sc_c][rep] + np.clip(a0[rep] + off, 0, count[sc_c][rep] - 1)
    minute = ((t0[rep] + dt[rep] * (off + 0.5) / n[rep]) // 60).astype(np.int32)
    return (ckey[row], minute, (dt / n)[rep].astype(np.float32), (dm / n)[rep].astype(np.float32),
            iv_c.trip.to_numpy()[rep])


def pool_matrix(ckey, sh_codes, cells):
    """Sparse (cell x cell) 0/1 matrix: each cell + its direct neighbours along any route (pooling ~3 cells)."""
    nc = len(cells)
    nsk = pd.Series(ckey).map(cells.k).to_numpy()
    nxt_k, nxt_s = np.roll(nsk, -1), np.roll(sh_codes, -1)
    e = (sh_codes == nxt_s) & ~np.isnan(nsk) & ~np.isnan(nxt_k) & (nsk != nxt_k)
    i0, i1 = nsk[e].astype(np.int64), nxt_k[e].astype(np.int64)
    W = sparse.coo_matrix((np.ones(2 * len(i0)), (np.r_[i0, i1], np.r_[i1, i0])), shape=(nc, nc)).tocsr()
    W.data[:] = 1.0
    return (W + sparse.identity(nc, format="csr")).astype(np.float32)


def angd(a, b):
    """Absolute angle difference (radians, 0..pi)."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def cell_paths(ns, ckey, cells, obs, good_drawn, offset=OFFSET_M, dup_m=12, extra_min=4, sched=None):
    """Geometry: each cell drawn along EVERY distinct track of the shapes through it (+-1 sample so neighbouring cells
    join), offset right. Returns per cell a list of polylines (or None).
    One shape per cell (the busiest) left gaps where that shape only clipped the 80 m square's corner while a quieter
    line ran straight through it (9.12: line 103 at Ostroroga drawn along 106/136, 157 at Muranowska along 116).
    Per (cell, shape) the longest contiguous run of samples (a loop can pass a cell twice); a run is a duplicate - and
    dropped - when its start, middle and end all lie within dup_m of a track already kept in that cell (another line on
    the same street). Only shapes with buses in the window count (observed runs, else `sched` = scheduled trips T0..T1;
    night-line shapes with none drew chords across Rondo ONZ). The cell's main track = its BUSIEST shape; a further
    track only when it runs >= extra_min samples (40 m) through the cell - turning arcs / corner clips of 1-3 samples,
    offset 14 m and extended by a sample each way, stuck out as "teeth" at junctions (Esperanto). They still count
    towards the cell's colour."""
    runs = obs.groupby("shape_id").size()
    ns["cell"], ns["runs"] = ckey, ns.shape_id.map(runs).fillna(0).to_numpy()
    if sched is not None:                                   # weight = observed runs, else scheduled trips in the window
        ns["runs"] = np.where(ns.runs > 0, ns.runs, ns.shape_id.map(sched).fillna(0) * 0.5)
    ii = np.flatnonzero((ns.cell.isin(good_drawn) & (ns.runs > 0)).to_numpy())   # kept cells, shapes with buses
    cl, sh = ckey[ii], ns.shape_id.to_numpy()[ii]
    brk = np.r_[True, (np.diff(ii) > 1) | (cl[1:] != cl[:-1]) | (sh[1:] != sh[:-1])]
    rid = np.cumsum(brk) - 1
    r0 = ii[brk]; r1 = ii[np.r_[np.flatnonzero(brk)[1:] - 1, len(ii) - 1]]
    R = pd.DataFrame({"cell": cl[brk], "shape_id": sh[brk], "i0": r0, "i1": r1, "n": r1 - r0 + 1,
                      "runs": ns.runs.to_numpy()[r0]})
    loops = int((R.groupby(["cell", "shape_id"]).size() > 1).sum())
    R = R.sort_values("n", ascending=False).drop_duplicates(["cell", "shape_id"])        # longest run per (cell, shape)
    R = R.sort_values(["cell", "runs", "n"], ascending=[True, False, False])         # busiest first
    X, Y, HD, SH = ns.x.to_numpy(), ns.y.to_numpy(), np.radians(ns.heading.to_numpy()), ns.shape_id.to_numpy()
    paths = [None] * len(cells)
    kpos = cells.k
    n_tracks = 0
    for cell, g in R.groupby("cell", sort=False):
        kept_pts = []
        out = []
        for j, (i0, i1) in enumerate(zip(g.i0.to_numpy(), g.i1.to_numpy())):
            if j and i1 - i0 + 1 < extra_min:                    # short extra = corner clip / turning arc
                continue
            # a short piece that is only a section of a TURN (the shape heads another way both before and after it,
            # e.g. the NW bit of 174's U-turn at Rondo ONZ) is not drawn - offset 14 m it became a stub
            if (i1 - i0 + 1 < extra_min and 0 < i0 and i1 + 1 < len(X) and SH[i0 - 1] == SH[i0] == SH[i1 + 1]
                    and angd(HD[i0 - 1], HD[i0]) > 0.6 and angd(HD[i1 + 1], HD[i1]) > 0.6):
                continue
            probe = np.array([[X[i0], Y[i0]], [X[(i0 + i1) // 2], Y[(i0 + i1) // 2]], [X[i1], Y[i1]]])
            if kept_pts:
                P_ = np.concatenate(kept_pts)
                d = np.sqrt(((probe[:, None, :] - P_[None, :, :]) ** 2).sum(-1)).min(1)
                if (d <= dup_m).all():
                    continue
            # +-1 sample so neighbouring cells join - but only a sample heading the same way (<= 45 deg): a sample
            # already on the next leg of a sharp turn, offset 14 m to ITS right, poked out (174's tip at Rondo ONZ)
            ext = [i for i, ref in ((i0 - 1, i0), (i1 + 1, i1)) if 0 <= i < len(X) and SH[i] == SH[i0]
                   and angd(HD[i], HD[ref]) <= np.pi / 4]
            sl = np.sort(np.r_[np.arange(i0, i1 + 1), ext]).astype(np.int64)
            kept_pts.append(np.column_stack([X[sl], Y[sl]]))
            hh = HD[sl]
            out.append(np.column_stack([X[sl] + np.cos(hh) * offset, Y[sl] - np.sin(hh) * offset]))
        paths[kpos[cell]] = out
        n_tracks += len(out)
    print(f"cells drawn: {sum(p is not None for p in paths):,}, tracks: {n_tracks:,}; "
          f"(cell, shape) pairs visiting a cell twice (loop): {loops:,} -> longest run only")
    return paths


def prepare():
    """Spread every non-dwell GPS interval over the 10 m network samples it covers (its own shape), so each 80 m
    directional cell gets the time actually spent in it; then per (cell, minute): distance, time, bus passages.
    Memory: intervals are expanded in chunks of whole trips (size from the RAM free at that moment) and added straight
    into the final tables; the 34 M pieces never exist at once."""
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    iv = pd.read_parquet(C.CACHE / f"intervals_{C.DATE}.parquet",
                         columns=["trip_id", "t0", "dt", "m", "dm", "kmh", "stand", "zone", "anomaly"])
    iv = iv[~iv.anomaly & (iv.kmh <= MAX_KMH) & (iv.zone != "terminus") & ~(iv.stand & (iv.zone == "platform"))]
    iv = iv[["trip_id", "t0", "dt", "m", "dm"]].join(obs.set_index("trip_id").shape_id, on="trip_id")
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet", columns=["shape_id", "m", "x", "y", "heading", "street"])
    ns = ns.sort_values(["shape_id", "m"]).reset_index(drop=True)          # every SCHEDULED shape (network.py)
    hs = (np.floor(((ns.heading.to_numpy() + 22.5) % 360) / 45)).astype(np.int64)
    ckey = (np.floor(ns.x.to_numpy() / CELL).astype(np.int64) * 100000 + np.floor(ns.y.to_numpy() / CELL).astype(np.int64)) * 8 + hs
    sh_codes, sh_uni = pd.factorize(ns.shape_id)
    start = pd.Series(np.arange(len(ns))).groupby(sh_codes).min().to_numpy()
    count = np.bincount(sh_codes)
    code = pd.Series(np.arange(len(sh_uni)), index=sh_uni)
    sc = iv.shape_id.map(code).to_numpy()
    iv = iv[~np.isnan(sc)].assign(sc=sc[~np.isnan(sc)].astype(np.int64))
    iv["trip"] = pd.factorize(iv.trip_id)[0].astype(np.int32)
    iv = iv.drop(columns=["trip_id", "shape_id"]).sort_values("trip").reset_index(drop=True)
    pieces = np.maximum(np.ceil(iv.dm.to_numpy() / 10), 1)
    cum = np.cumsum(pieces)
    trip_end = np.r_[np.flatnonzero(np.diff(iv.trip.to_numpy())) + 1, len(iv)]   # chunk boundaries = whole trips

    def chunks():
        i = 0
        while i < len(iv):
            per = budget(90, 2_000_000, 60_000_000)                     # ~90 B per 10 m piece while expanding
            base = cum[i - 1] if i else 0
            j = int(np.searchsorted(cum, base + per))
            j = int(trip_end[np.searchsorted(trip_end, max(j, i + 1))]) if j < len(iv) else len(iv)
            yield i, j
            i = j

    # pass 1: buses per cell (distinct trips) -> which cells are kept
    pairs, n_pieces, n_chunks = [], 0, 0
    for i, j in chunks():
        cell, _, _, _, trip = expand(iv.iloc[i:j], iv.sc.to_numpy()[i:j], start, count, ckey)
        pairs.append(np.unique(cell * 32768 + trip) // 32768)               # distinct (cell, bus); trips < 32768
        n_pieces += len(cell); n_chunks += 1
    cu, cn = np.unique(np.concatenate(pairs), return_counts=True)
    # a partial day (TA_T1 < 23:00) scales the threshold to the hours covered - with 40/day a 5-12 snapshot dropped
    # every street with < 40 buses by noon, default lines included (9.12)
    min_trips = max(8, round(MIN_TRIPS_DAY * min(1.0, (T1 - T0) / (23 * 60 - T0))))
    # the DEFAULT network comes from the timetable: a cell is kept when enough buses are SCHEDULED through it (first
    # departure T0..T1) or observed - a street whose buses failed to match (stale brigades, Okopowa 9.12) stays as a
    # white default line instead of vanishing; real no-shows are flagged by the closure detection
    trips_s, st_s, _ = T.load_gtfs()
    dep0 = st_s.groupby("trip_id").dep_s.min()
    trips_s = trips_s[trips_s.trip_id.map(dep0).between(T0 * 60, T1 * 60)]
    n_sh = trips_s.groupby("shape_id").size()
    sc_cells = pd.DataFrame({"cell": ckey, "shape_id": ns.shape_id.to_numpy()}).drop_duplicates()
    sc_cells["n"] = sc_cells.shape_id.map(n_sh).fillna(0)
    sched_n = sc_cells.groupby("cell").n.sum()
    # timetable threshold: 1 bus/hour on average over the window (with 40/day = 16 by noon, a 2/h line like 160 on
    # Al. Jana Pawla II between Rondo ONZ and Kino Femina - 15 / 14 trips - vanished where it runs alone)
    min_sched = max(4, round(SCHED_MIN_H * (T1 - T0) / 60))
    good = np.union1d(cu[cn >= min_trips], sched_n.index[sched_n >= min_sched].to_numpy())
    print(f"cells kept: {len(good):,} ({(cn >= min_trips).sum():,} by observed buses, "
          f"{(sched_n >= min_sched).sum():,} by >= {min_sched} scheduled ones)")
    cells = pd.DataFrame(index=pd.Index(good, name="cell"))
    cells["k"] = np.arange(len(cells))
    nc = len(cells)
    print(f"{len(iv):,} intervals -> {n_pieces:,} 10 m pieces in {n_chunks} chunk(s); {nc:,} cells >= {min_trips} buses/day")

    # pass 2: everything straight into the final (cell x minute) / (cell x hour) tables
    mins = np.arange(T0 - KH_MIN, T1 + KH_MIN + 1)
    nm = len(mins)
    DM = np.zeros((nc, nm), np.float32); DT = np.zeros((nc, nm), np.float32); NB = np.zeros((nc, nm), np.float32)
    H_dm = np.zeros((nc, 24)); H_dt = np.zeros((nc, 24)); H_n = np.zeros((nc, 24))
    for i, j in chunks():
        cell, minute, dt, dm, trip = expand(iv.iloc[i:j], iv.sc.to_numpy()[i:j], start, count, ckey)
        k = np.searchsorted(good, cell)
        ok = (k < nc) & (good[np.minimum(k, nc - 1)] == cell)
        k, minute, dt, dm, trip = k[ok], minute[ok], dt[ok], dm[ok], trip[ok]
        hour = np.clip(minute // 60, 0, 23)
        add_flat(H_dm, k * 24 + hour, dm); add_flat(H_dt, k * 24 + hour, dt)
        o = np.lexsort((minute, trip, k))                                   # first passage per (cell, bus)
        kk, tt, mm = k[o], trip[o], minute[o]
        first = np.r_[True, (kk[1:] != kk[:-1]) | (tt[1:] != tt[:-1])]
        add_flat(H_n, kk[first] * 24 + np.clip(mm[first] // 60, 0, 23))
        w = (minute >= mins[0]) & (minute <= mins[-1])
        flat = k[w].astype(np.int64) * nm + (minute[w] - mins[0])
        add_flat(DM, flat, dm[w]); add_flat(DT, flat, dt[w])
        wf = (mm[first] >= mins[0]) & (mm[first] <= mins[-1])
        add_flat(NB, kk[first][wf].astype(np.int64) * nm + (mm[first][wf] - mins[0]))
        del cell, minute, dt, dm, trip, k, hour, o, kk, tt, mm, flat
    del iv, pieces, cum
    gc.collect()

    # pool each cell with its neighbours along the bus routes (~240 m): 80 m alone is too noisy (single red lights)
    W = pool_matrix(ckey, sh_codes, cells)

    # free flow on the POOLED stretch: 2nd-4th fastest hours among hours with >= REF_MIN_BUSES buses (pooled average).
    # History: >= 60 s per 80 m cell alone dropped Okopowa / Al. Solidarnosci (faster = fewer seconds); then
    # >= 600 bus-metres dropped every other cell on 4-buses/h streets (Kinowa, Rydygiera) because the metres depend on
    # how much of the route happens to fall inside each 80 m grid square. Counting buses is geometry-free.
    H_dm, H_dt = W @ H_dm, W @ H_dt
    H_n = (W @ H_n) / np.asarray(W.sum(1))
    pace = np.where((H_n >= REF_MIN_BUSES) & (H_dm > 0), H_dt / np.maximum(H_dm, 1e-9), np.inf)
    ps = np.sort(pace, axis=1)
    rps = np.where(np.isfinite(ps[:, 3]), ps[:, 1:4].mean(axis=1), np.nan)   # needs >= 4 qualifying hours
    cells["ref_pace"] = rps
    print(f"{np.isfinite(rps).sum():,} cells with a free-flow reference")

    # city-wide excess per minute (own cells), then the pooled tables REPLACE the raw ones (no second copy kept)
    ex_tot = np.zeros(nm)
    rp0 = np.nan_to_num(rps).astype(np.float32)
    for b in range(0, nc, 4096):
        ex_tot += (DT[b:b + 4096] - DM[b:b + 4096] * rp0[b:b + 4096, None]).sum(0)
    DM = (W @ DM).astype(np.float32); gc.collect()
    DT = (W @ DT).astype(np.float32); gc.collect()

    # every kept cell is drawn; without a free-flow reference it simply stays in the default (no-data) colour
    paths = cell_paths(ns, ckey, cells, obs, cells.index, sched=n_sh)
    SCH = sched_passages(ns, ckey, cells, mins)
    cs = pd.DataFrame({"cell": ckey, "street": ns.street.to_numpy()}).dropna()
    cells["street"] = (cs.groupby(["cell", "street"]).size().reset_index().sort_values(0)
                       .drop_duplicates("cell", keep="last").set_index("cell").street.reindex(cells.index))
    return cells, mins, DM, DT, NB, ex_tot, paths, rps, SCH, W


# background: OSM roads by hierarchy (1 motorway, 2 trunk, 3 primary, 4 secondary, 5 tertiary) so viewers can navigate
ROAD_STYLE = {1: (1.1, "#dcdcd8"), 2: (1.0, "#dcdcd8"), 3: (0.8, "#d8d8d4"), 4: (0.6, "#d5d5d1"), 5: (0.4, "#d1d1cd")}
if DARK:
    ROAD_STYLE = {1: (1.1, "#2c2f38"), 2: (1.0, "#2c2f38"), 3: (0.8, "#262830"), 4: (0.6, "#22242b"), 5: (0.4, "#1f2127")}


def draw_roads(ax, bounds):
    import geopandas as gpd
    x0, y0, x1, y1 = bounds
    bb = gpd.GeoSeries([shapely.box(x0 - 500, y0 - 500, x1 + 500, y1 + 500)], crs=C.CRS).to_crs(4326).total_bounds
    r = gpd.read_file(C.OSM_ROADS, bbox=tuple(bb), columns=["hierarchy"]).to_crs(C.CRS)
    r = r[r.hierarchy.astype(float) <= 5]
    out = {}
    for h in sorted(ROAD_STYLE, reverse=True):                     # minor first, motorways on top
        lw, col = ROAD_STYLE[h]
        g = r[r.hierarchy.astype(float) == h].geometry
        lines = [np.asarray(l.coords) for geom in g for l in getattr(geom, "geoms", [geom])]
        out[h] = ax.add_collection(LineCollection(lines, colors=col, linewidths=lw, capstyle="round", zorder=2))
    return out


# delicate landscape under everything: greens (+ optionally buildings) from the OSM basemap, a hair off the background
BASEMAP = Path(r"D:\QGIS\osm_basemap\warsaw")
GREEN_LAYERS = ["forests", "parks", "grass", "meadow", "cemeteries", "allotments"]
BG_MODE = os.environ.get("TA_BG", "parks+bld")      # none | parks | parks+bld
GREEN_COL, BLD_COL = "#bac3b2", "#bebebb"
if DARK:
    GREEN_COL, BLD_COL = "#121c16", "#18191f"

# grey theme palettes; "now" = the old grey look (constants above), kept for reference
PALETTES = {"now": dict(bg=A_BG, water=A_WATER, rule=A_RULE, green=GREEN_COL, bld=BLD_COL, nodata=NODATA,
                        roads={h: c for h, (_, c) in ROAD_STYLE.items()}, ramp=RAMP_STUCK, fill=K_FILL, line=K_LINE)}
if not DARK:
    # spotlight (chosen 9.12 after ember / lava / rocket / plum / inferno / ice, see README): colour only where it
    # hurts - free flow a light warm neutral, slowdowns rose -> red -> near-black. Lightness monotonic (any colour
    # vision, greyscale). Stops: calm 80-100 %, red from ~60 % (ramp position = (ratio - 0.2) / 0.8).
    # Background #cfcec9 so the palest lines don't dissolve; unserved roads GRADED (motorway -> tertiary), all a hair
    # darker than the palest bus colour, so no plain road outshines a bus line; 0.2 pt WHITE edge under the bus lines
    # (a dark casing made every line a heavy tube).
    _STOPS = (0.0, 0.2, 0.4, 0.58, 0.76, 1.0)
    _SPOT = dict(bg="#cfcec9", rule="#c0c0bb", green="#c2cbb9", bld="#c9c8c3", nodata="#f1ebe6", water="#a9bdcb",
                 roads={1: "#e4e2dc", 2: "#e4e2dc", 3: "#dfded8", 4: "#dbdad5", 5: "#d6d5d0"}, closed="#8e8e89", planned="#adaca7",
                 ramp=LinearSegmentedColormap.from_list("spotlight", list(zip(_STOPS, [
                     "#1e0508", "#7a0f1d", "#d0262c", "#ec7462", "#ecd6cc", "#f1ebe6"]))),
                 fill="#f2b8ad", line="#b0122c", casing="#ffffff", casing_w=0.2)
    # halo: the dark theme's glow mechanism with each line's OWN colour pre-mixed into the background - free flow
    # (lighter than the background) glows, jams (darker) cast a soft shadow, mid values ~ background vanish.
    # Value = strength factor on the dark glow's alphas.
    # edge variants (9.12; the wide halo mixed into the grey looked dirty, a white/tinted edge hid any glow):
    # outline = white edge clearly OUTSIDE the line, lines at least min_lw pt so the rim can't swallow thin ones;
    # glow = no edge, thin glow in the line's own colour lightened (halo_tint); shade = no edge, thin shade in the
    # line's own colour, semi-transparent. halo_layers = (alpha, width x line, + pt) for the outer / inner ring; the
    # rings GROW with the line (x1.45 / x1.2 + a small fixed part) - a fixed +1.6 pt was 3x a side street and a hairline
    # on trunks. nodata = the free-flow colour: a stretch with no bus for an hour stays quietly white (no grey flicker)
    PALETTES.update({"spotlight": _SPOT,
                     "spotlight-outline": dict(_SPOT, casing_w=0.3, min_lw=0.7),
                     "spotlight-glow": dict(_SPOT, casing_w=0, halo=1.0, halo_tint=0.5,
                                            halo_layers=((0.45, 1.45, 0.8), (0.9, 1.2, 0.35))),
                     "spotlight-shade": dict(_SPOT, casing_w=0, halo=1.0, halo_tint=0.0,
                                             halo_layers=((0.12, 1.45, 0.8), (0.3, 1.2, 0.35)))})
# default: grey theme = spotlight with a thin glow in the line's own colour, lightened (chosen 9.12); dark keeps its glow ramp
PAL = os.environ.get("TA_PAL", "now" if DARK else "spotlight-glow")


def basemap_layers(fig, ax, bounds, want=("parks", "bld")):
    """Greens and buildings rendered ONCE into images (tens of thousands of polygons would otherwise be redrawn
    on every frame). Returns {"parks": AxesImage, "bld": AxesImage}, both added to ax and visible."""
    import geopandas as gpd
    from matplotlib.collections import PolyCollection
    x0, y0, x1, y1 = bounds
    bb = tuple(gpd.GeoSeries([shapely.box(x0 - 200, y0 - 200, x1 + 200, y1 + 200)], crs=C.CRS).to_crs(4326).total_bounds)
    fig.canvas.draw()
    ext = ax.get_window_extent()
    pw, ph = int(round(ext.width)) * 2, int(round(ext.height)) * 2        # 2x supersampled, smoothed down by imshow

    def polys(names):
        out = []
        for n in names:
            g = gpd.read_file(BASEMAP / f"{n}.gpkg", bbox=bb, columns=[]).to_crs(C.CRS).geometry
            g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])].clip(shapely.box(x0, y0, x1, y1))
            for geom in g:
                for p in getattr(geom, "geoms", [geom]):
                    if p.geom_type == "Polygon" and p.area > 30:
                        out.append(np.asarray(p.exterior.coords))
        return out

    def raster(pl, col):
        # black-on-white MASK -> alpha; colour set afterwards (a transparent canvas blends antialiased edges
        # towards white = bright outlines on the dark theme)
        f2 = plt.figure(figsize=(pw / 100, ph / 100), dpi=100, facecolor="white")
        a2 = f2.add_axes([0, 0, 1, 1]); a2.axis("off")
        a2.add_collection(PolyCollection(pl, facecolors="black", edgecolors="black", linewidths=0.3))
        a2.set_xlim(x0, x1); a2.set_ylim(y0, y1)
        f2.canvas.draw()
        m = 1 - np.asarray(f2.canvas.buffer_rgba())[:, :, 0].astype(np.float32) / 255
        plt.close(f2)
        img = np.empty(m.shape + (4,), np.float32)
        img[:, :, :3] = matplotlib.colors.to_rgb(col)
        img[:, :, 3] = m
        return img

    res = {}
    for key, names, col, z in (("parks", GREEN_LAYERS, GREEN_COL, 0.5), ("bld", ["buildings"], BLD_COL, 0.6)):
        if key not in want:
            continue
        pl = polys(names)
        res[key] = ax.imshow(raster(pl, col), extent=(x0, x1, y0, y1), origin="upper", zorder=z,
                             interpolation="antialiased")
        print(f"basemap {key}: {len(pl):,} polygons")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    return res


def set_bg(bgl, mode):
    if "parks" in bgl:
        bgl["parks"].set_visible(mode != "none")
    if "bld" in bgl:
        bgl["bld"].set_visible(mode == "parks+bld")


def fixed_clock(fig, x_right, y, kw):
    """Clock "HH:MM" in FIXED character slots (tabular figures by hand - matplotlib can't switch on the font's tnum):
    every character centred in its own cell, cells as wide as the widest digit, so nothing shifts as the minutes
    change; right edge at x_right; before 10:00 the hour-tens cell stays empty. Returns 5 Text artists."""
    r = fig.canvas.get_renderer()

    def w(txt):
        t = fig.text(0, 0, txt, ha="center", **kw)
        e = t.get_window_extent(r).width / fig.bbox.width
        t.remove()
        return e
    dw, cw = max(w(d) for d in "0123456789"), w(":")
    xs = [x_right - 3.5 * dw - cw, x_right - 2.5 * dw - cw, x_right - 2 * dw - cw / 2, x_right - 1.5 * dw,
          x_right - 0.5 * dw]
    return [fig.text(x, y, "", ha="center", **kw) for x in xs]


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
    acc = np.zeros((len(cells), nm), np.float32)
    st_by = {t: g for t, g in st.groupby("trip_id")}
    for tr in trips[trips.shape_id.isin(rb)].itertuples():
        g = rb[tr.shape_id]
        xp, fp = sched_curve(st_by[tr.trip_id])
        t = np.interp(g.m.to_numpy(), xp, fp) // 60 - mins[0]
        ok = (t >= 0) & (t < nm)
        add_flat(acc, g.k.to_numpy()[ok].astype(np.int64) * nm + t[ok].astype(np.int64))
    return acc


def raw_vehicles(cells, mins):
    """Distinct buses per minute per 80 m grid square from ALL raw GPS fixes (matched or not).
    Returns (M: grid squares x minutes, row index of each cell's square) - looked up per block, not copied per cell."""
    fx = pd.read_parquet(C.CACHE / f"{C.MODE}_fixes_{C.DATE}.parquet", columns=["veh", "t", "x", "y"])
    fx = fx[np.isfinite(fx.x.to_numpy()) & np.isfinite(fx.y.to_numpy())]          # a few fixes without a position
    veh = pd.factorize(fx.veh)[0].astype(np.int32)
    g = np.floor(fx.x.to_numpy() / CELL).astype(np.int64) * 100000 + np.floor(fx.y.to_numpy() / CELL).astype(np.int64)
    mi = (fx.t.to_numpy() // 60).astype(np.int64) - mins[0]
    del fx
    cg = cells.index.to_numpy() // 8                                        # cell key -> its grid square
    ug = np.unique(cg)
    pos = np.searchsorted(ug, g)
    ok = (mi >= 0) & (mi < len(mins)) & (pos < len(ug)) & (ug[np.minimum(pos, len(ug) - 1)] == g)
    gi, mi, veh = pos[ok], mi[ok], veh[ok]
    nm = len(mins)
    key = np.unique((gi * nm + mi) * 100000 + veh)                         # distinct (square, minute, bus)
    M = np.zeros((len(ug), nm), np.float32)
    add_flat(M, key // 100000)
    return M, np.searchsorted(ug, cg)


def all_frames(DM, DT, NB, RP, mins, SCH, W, RAW):
    """Smoothed ratio (held between buses), buses/hour and closures for every frame minute T0..T1.
    Computed in blocks of cells sized from the RAM free at that moment; outputs are float16 / bool."""
    M, gidx = RAW
    k = kernel()
    sm = lambda A: convolve1d(A, k, axis=1, mode="constant")
    f = (mins >= T0) & (mins <= T1)
    nc, nf = DM.shape[0], int(f.sum())
    R = np.full((nc, nf), np.nan, np.float16)
    NBH = np.zeros((nc, nf), np.float16)
    SCHH = np.zeros((nc, nf), np.float16)                                 # scheduled buses/hour (width of white lines)
    flag = np.zeros((nc, nf), bool)
    rp = np.nan_to_num(RP).astype(np.float32)
    b = 0
    while b < nc:
        B = budget(DM.shape[1] * 4 * 14, 512, nc)                          # ~14 float32 rows per cell in flight
        s = slice(b, min(b + B, nc))
        dm, dt, nbh = sm(DM[s])[:, f], sm(DT[s])[:, f], sm(NB[s])[:, f] * 60
        ok = (nbh >= MIN_BUSES_H) & (dt > 0) & (dm > 0) & np.isfinite(RP[s])[:, None]
        ratio = np.where(ok, dm / np.maximum(dt, 1e-9) * rp[s, None], np.nan).astype(np.float32)
        R[s] = pd.DataFrame(ratio.T).ffill(limit=HOLD_MIN).to_numpy().T   # hold the last measured colour
        NBH[s] = nbh
        # closures: buses scheduled but (almost) none observed - matched NOR in the raw GPS (very late buses in peak
        # jams go unmatched although physically there: Krakowska, Wolczynska, Grojecka 24.11 - not closures)
        sch = sm(SCH[s])[:, f] * 60
        SCHH[s] = sch
        raw = sm(M[gidx[s]])[:, f] * 60
        flag[s] = (sch >= CLOSE_MIN_SCHED_H) & (nbh < CLOSE_MAX_SHARE * sch) & (raw < CLOSE_MAX_SHARE * sch)
        del dm, dt, nbh, ok, ratio, sch, raw
        b = s.stop
    gc.collect()
    deg = np.asarray(W.sum(1)).ravel()
    f0 = flag.view(np.uint8).copy()                                         # neighbours judged on the ORIGINAL flags
    for b in range(0, nc, 8192):                                            # >= 60 % of the pooled neighbours agree
        s = slice(b, min(b + 8192, nc))
        flag[s] &= np.asarray(W[s] @ f0) / deg[s, None] >= 0.6
    del f0
    gap = flag.mean(0) > 0.05                                               # network-wide -> GPS feed gap, not a closure
    flag[:, gap] = False
    closed = np.zeros_like(flag)
    for r in np.flatnonzero(flag.any(1)):
        x = flag[r].astype(np.int8)
        e = np.flatnonzero(np.diff(np.r_[0, x, 0]))
        for a0, a1 in zip(e[::2], e[1::2]):
            if a1 - a0 >= CLOSE_MIN_MIN:
                closed[r, a0:a1] = True
    R[closed] = np.nan
    return R, NBH, mins[f], closed, SCHH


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


PLAN_REF = os.environ.get("TA_REF", "20261124")    # a typical weekday to compare today's timetable with
PLAN_MIN_H, PLAN_MIN_M = 4, 300                     # flag: >= 4 buses/h there on PLAN_REF, none today, >= 300 m long


def planned_closures():
    """Streets buses normally take but today's TIMETABLE skips (planned closure / diversion): cells with >= PLAN_MIN_H
    scheduled buses/hour on PLAN_REF and none today, kept as runs >= PLAN_MIN_M along a PLAN_REF shape (shorter ones
    are just slightly different shape geometry). 9.12: Krakowskie Przedmiescie (116/503 via pl. Pilsudskiego).
    Returns centrelines (no offset - one dashed line per street), duplicates of the other direction dropped."""
    if PLAN_REF == C.DATE or not (C.CACHE / f"net_samples_{PLAN_REF}.parquet").exists():
        return []

    def sched(date):
        ns = pd.read_parquet(C.CACHE / f"net_samples_{date}.parquet", columns=["shape_id", "m", "x", "y", "heading"])
        hs = (np.floor(((ns.heading.to_numpy() + 22.5) % 360) / 45)).astype(np.int64)
        ns["cell"] = (np.floor(ns.x.to_numpy() / CELL).astype(np.int64) * 100000
                      + np.floor(ns.y.to_numpy() / CELL).astype(np.int64)) * 8 + hs
        tr = pd.read_parquet(C.CACHE / f"trips_{date}.parquet")
        d0 = pd.read_parquet(C.CACHE / f"stop_times_{date}.parquet", columns=["trip_id", "dep_s"]).groupby("trip_id").dep_s.min()
        n = tr[tr.trip_id.map(d0).between(T0 * 60, T1 * 60)].groupby("shape_id").size()
        sc = ns[["cell", "shape_id"]].drop_duplicates()
        sc["n"] = sc.shape_id.map(n).fillna(0)
        return sc.groupby("cell").n.sum(), ns

    ref, ns = sched(PLAN_REF)
    today, _ = sched(C.DATE)
    lost = ref.index[(ref >= PLAN_MIN_H * (T1 - T0) / 60).to_numpy() & (ref.index.map(today).fillna(0).to_numpy() == 0)]
    s = ns.sort_values(["shape_id", "m"]).reset_index(drop=True)
    L = s.cell.isin(lost).to_numpy()
    run = np.cumsum(np.r_[True, (L[1:] != L[:-1]) | (s.shape_id.to_numpy()[1:] != s.shape_id.to_numpy()[:-1])])
    X, Y, M = s.x.to_numpy(), s.y.to_numpy(), s.m.to_numpy()
    out, kept = [], []
    for r in np.unique(run[L]):
        ii = np.flatnonzero(run == r)
        if M[ii[-1]] - M[ii[0]] < PLAN_MIN_M:
            continue
        P_ = np.column_stack([X[ii], Y[ii]])
        probe = P_[[0, len(P_) // 2, -1]]
        if kept and (np.sqrt(((probe[:, None] - np.concatenate(kept)[None]) ** 2).sum(-1)).min(1) <= 25).all():
            continue                                                    # same street, other direction / other line
        kept.append(P_); out.append(P_)
    print(f"planned closures vs {PLAN_REF}: {len(lost)} cells, {len(out)} stretch(es) >= {PLAN_MIN_M} m drawn")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="centre", choices=VIEWS)
    ap.add_argument("--stills", default="")
    ap.add_argument("--bgs", default="", help="stills only: background variants to compare, e.g. none,parks,parks+bld")
    ap.add_argument("--pals", default="", help="stills only: palettes to compare, e.g. now,bright,hot (PALETTES)")
    ap.add_argument("--workers", type=int, default=0, help="video: 0 = parallel, workers sized dynamically from free "
                                                           "RAM / CPUs; N = at most N; 1 = single process")
    ap.add_argument("--part", default="", help="internal: K/N = render block K of N from the saved frame state; "
                                               "prep = only compute + save that state")
    a = ap.parse_args()
    bgs = a.bgs.split(",") if a.bgs else [BG_MODE]
    pals = a.pals.split(",") if a.pals else [PAL]
    assert C.MODE == "bus", "run with TA_MODE=bus (trams: tram_anim.py)"

    state_f = C.CACHE / f"anim_state_{C.DATE}_{T1}.pkl"
    if a.workers != 1 and not a.stills and not a.part:
        return run_parallel(a, state_f)          # light parent: never holds the data itself
    if a.part == "prep":
        with open(state_f, "wb") as fh:
            pickle.dump(compute(), fh, protocol=5)
        return
    if a.part:                                   # worker: everything draw() needs was computed once by 'prep'
        with open(state_f, "rb") as fh:
            segs, idx, R, NBH, fmins, CL, SCHH, stuck_f, W = pickle.load(fh)
    else:
        segs, idx, R, NBH, fmins, CL, SCHH, stuck_f, W = compute()
    _render(a, bgs, pals, segs, idx, R, NBH, fmins, CL, SCHH, stuck_f, W)


PAR_BLOCKS, PAR_STAGGER = 20, 10                     # frame blocks (~55 frames each for 5-23 h); s between starts
PAR_RESERVE, PAR_PANIC = 1.5e9, 0.8e9                # RAM kept free when starting a worker / requeue below this


def run_parallel(a, state_f):
    """Video in parallel worker processes, sized DYNAMICALLY from what is observed (10.12):
    the frames are cut into ~PAR_BLOCKS contiguous blocks; one worker per block (renders it to its own mp4 with the same
    encoder settings), parts joined without re-encoding (ffmpeg concat, -c copy). A new worker starts only when
      free RAM - (what running workers will still grow to) >= PAR_RESERVE + per-worker peak,
    the peak being the largest worker RSS seen so far (1.8 GB until measured); at most cpu-2 at once, one start per
    PAR_STAGGER s so each new worker's memory shows up before the next decision. Free RAM < PAR_PANIC -> the newest
    worker is killed and its block requeued.
    The frame state is computed in its own process ('--part prep', ~5 GB peak, gone before workers start - the first
    try kept it in the parent while 6 workers loaded it: out of memory) and kept in _cache
    (anim_state_<date>_<T1>.pkl, ~0.4 GB) for re-renders; rebuilt when older than the intervals cache or this script."""
    import psutil
    src = [C.CACHE / f"intervals_{C.DATE}.parquet", Path(__file__)]
    if not state_f.exists() or state_f.stat().st_mtime < max(q.stat().st_mtime for q in src):
        print("computing frame state ...", flush=True)
        subprocess.run([sys.executable, __file__, "--view", a.view, "--part", "prep"], check=True)
    else:
        print("reusing", state_f.name, flush=True)
    outdir = C.OUT / "anim"
    outdir.mkdir(parents=True, exist_ok=True)
    nb = PAR_BLOCKS
    max_w = a.workers if a.workers > 1 else max(1, (os.cpu_count() or 4) - 2)
    part = lambda k: outdir / f"_part_{C.DATE}_{a.view}{SUFFIX}_{k:02d}.mp4"
    todo, running, done = list(range(nb)), {}, set()       # running: block -> (Popen, log, psutil.Process, start)
    peak, last_start, top, t0 = 1.8e9, 0.0, 0, time.time()

    def rss(pp):
        try:
            return pp.memory_info().rss
        except psutil.Error:
            return 0

    while todo or running:
        for k, (pr, log, pp, _) in list(running.items()):
            peak = max(peak, rss(pp))
            if pr.poll() is not None:
                log.close(); del running[k]
                if pr.returncode != 0:
                    raise SystemExit(f"block {k} failed - see {part(k).with_suffix('.log')}")
                done.add(k)
                print(f"  block {k:02d} done ({len(done)}/{nb}, {(time.time() - t0) / 60:.1f} min)", flush=True)
        free = psutil.virtual_memory().available
        if free < PAR_PANIC and len(running) > 1:              # too tight: give back the newest worker's memory
            k = max(running, key=lambda k_: running[k_][3])
            pr, log, _, _ = running.pop(k)
            pr.kill(); pr.wait(); log.close(); todo.insert(0, k)
            print(f"  low RAM ({free / 1e9:.1f} GB): block {k:02d} requeued, peak/worker {peak / 1e9:.1f} GB", flush=True)
        growing = sum(max(peak - rss(v[2]), 0) for v in running.values())
        if (todo and len(running) < max_w and time.time() - last_start >= PAR_STAGGER
                and free - growing >= PAR_RESERVE + peak):
            k = todo.pop(0)
            log = open(part(k).with_suffix(".log"), "w")
            pr = subprocess.Popen([sys.executable, __file__, "--view", a.view, "--part", f"{k}/{nb}"],
                                  stdout=log, stderr=subprocess.STDOUT)
            running[k] = (pr, log, psutil.Process(pr.pid), time.time())
            last_start = time.time()
            top = max(top, len(running))
        time.sleep(1)
    lst = outdir / f"_parts_{C.DATE}_{a.view}{SUFFIX}.txt"
    lst.write_text("".join(f"file '{part(k).name}'\n" for k in range(nb)), encoding="utf-8")
    out = outdir / f"autobusy_korki_{C.DATE}_{a.view}{SUFFIX}.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(out)], check=True)
    for k in range(nb):
        part(k).unlink(missing_ok=True); part(k).with_suffix(".log").unlink(missing_ok=True)
    lst.unlink(missing_ok=True)
    nfr = len(range(T0, T1 + 1, STEP_MIN))
    print("wrote", out, f"({nfr} frames, {nfr / FPS:.0f} s; up to {top} workers at once, "
                        f"peak {peak / 1e9:.1f} GB each, {(time.time() - t0) / 60:.1f} min)")


def compute():
    """Everything heavy (cells, frame tables, closures) -> what draw() needs."""
    cells, mins, DM, DT, NB, EX, paths, RP, SCH, W = prepare()
    # one polyline per distinct track; idx = its cell (a cell can have several tracks, all coloured alike)
    segs, idx = [], []
    for k_, pl in enumerate(paths):
        for q in pl or []:
            if len(q) >= 2:
                segs.append(q); idx.append(k_)
    idx = np.asarray(idx, np.int64)
    print(f"{len(cells):,} cells, {len(np.unique(idx)):,} with a path ({len(segs):,} tracks); frames every {STEP_MIN} min")

    # network-wide: buses 'standing' in traffic = excess s vs free flow per minute / 60
    stuck = EX / 60                       # signed sum: random +- noise cancels, real delay stays
    stuck_s = np.convolve(stuck, kernel(), mode="same")
    R, NBH, fmins, CL, SCHH = all_frames(DM, DT, NB, RP, mins, SCH, W, raw_vehicles(cells, mins))
    del DM, DT, NB, SCH; gc.collect()                                   # only R / NBH / CL are needed to draw
    log_closures(cells, CL, fmins)
    stuck_f = stuck_s[(mins >= T0) & (mins <= T1)]
    print(f"frames {len(fmins)}, coloured cells at 8:00: {np.isfinite(R[:, 180]).sum():,}")
    return segs, idx, R, NBH, fmins, CL, SCHH, stuck_f, W


def _render(a, bgs, pals, segs, idx, R, NBH, fmins, CL, SCHH, stuck_f, W):

    if VIEWS[a.view]:
        cx, cy, half, lw_scale = VIEWS[a.view]
        bounds = (cx - half, cy - half * AX_RATIO, cx + half, cy + half * AX_RATIO)
    else:
        allp = np.concatenate(segs)
        x0, x1 = np.percentile(allp[:, 0], [2, 98]); y0, y1 = np.percentile(allp[:, 1], [2, 98])
        w = max(x1 - x0, (y1 - y0) / AX_RATIO)
        bounds = ((x0 + x1) / 2 - w / 2, (y0 + y1) / 2 - w * AX_RATIO / 2, (x0 + x1) / 2 + w / 2, (y0 + y1) / 2 + w * AX_RATIO / 2)
        lw_scale = 0.7
    water = P.context_layers(bounds)

    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=A_BG)
    fig.text(0.06, 0.965, "Gdzie stoją\nwarszawskie autobusy", fontsize=24, fontweight=800, family=HEAD,
             va="top", color=INK, linespacing=1.1)
    fig.text(0.06, 0.884, C.day_label(cap=True),
             fontsize=10.5, color=INK2, va="top")
    cb = fig.add_axes([0.06, 0.814, 0.40, 0.009])
    cbim = cb.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=RAMP_STUCK, extent=[0.2, 1.0, 0, 1])
    cb.set_yticks([]); cb.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    cb.set_xticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8, color=INK2)
    cb.tick_params(length=0, pad=2)
    for sp in cb.spines.values():
        sp.set_visible(False)
    cb.set_title(K_CB, fontsize=8.6, color=INK2, loc="left", pad=3)
    fig.text(0.56, 0.835, "autobusów na godzinę", fontsize=8.6, color=INK2, va="center")
    key_edges = []
    for j, n in enumerate((10, 50, 150)):                                   # width key
        x = 0.56 + j * 0.13
        w = width(n) * lw_scale
        key_edges.append(fig.add_artist(plt.Line2D([x, x + 0.04], [0.818, 0.818], lw=w, color="none",
                                                    solid_capstyle="butt", transform=fig.transFigure)))
        key_edges[-1].base_w = w
        fig.add_artist(plt.Line2D([x, x + 0.04], [0.818, 0.818], lw=w, color=K_WKEY, solid_capstyle="butt",
                                  transform=fig.transFigure))
        fig.text(x + 0.047, 0.818, f"{n}", fontsize=8.3, color=INK2, va="center")
    clock = fixed_clock(fig, 0.94, 0.965, dict(fontsize=30, fontweight=800, family=HEAD, va="top", color=INK))

    ax = fig.add_axes([0.02, 0.175, 0.96, 0.600]); ax.set_aspect("equal"); ax.axis("off"); ax.set_facecolor(A_BG)
    n0 = len(ax.collections)
    if len(water):
        water.plot(ax=ax, color=A_WATER, linewidth=0, zorder=1)
    wcolls = ax.collections[n0:]
    roads = draw_roads(ax, bounds)
    lcg_out = LineCollection([], capstyle="round", zorder=2.8)            # dark theme: wide faint bloom ...
    lcg = LineCollection([], capstyle="round", zorder=2.9)                # ... and inner glow, under the lines
    ax.add_collection(lcg_out); ax.add_collection(lcg)
    bg_rgb = np.array(matplotlib.colors.to_rgb(A_BG))
    deg = np.asarray(W.sum(1)).ravel()
    Wn = sparse.diags((1 / deg).astype(np.float32)) @ W                  # row-normalised: average over route neighbours
    lc = LineCollection(segs, linewidths=0.5, colors=NODATA, capstyle="butt", zorder=3)
    ax.add_collection(lc)
    # casing: thin dark edge under ALL lines (pale free-flow lines stay crisp on a light background)
    lco = LineCollection([], capstyle="butt", zorder=2.95)
    ax.add_collection(lco)
    lcc = LineCollection([], linewidths=1.6 * lw_scale, colors=CLOSED_COL, capstyle="butt", zorder=4)
    ax.add_collection(lcc)
    lcc_key = fig.add_artist(plt.Line2D([0.56, 0.60], [0.800, 0.800], lw=1.6, color=CLOSED_COL,
                              transform=fig.transFigure))
    fig.text(0.607, 0.800, "brak autobusów mimo rozkładu (zamknięcie, objazd)", fontsize=8, color=INK2, va="center")
    # planned closure (today's timetable skips a street buses normally take): solid, quieter grey than an unplanned
    # one, thin, under the lines (dashes looked messy where the two directions / several lines overlap)
    plan = planned_closures()
    lcp = LineCollection(plan, linewidths=1.1 * lw_scale, colors=PLANNED_COL,
                         capstyle="butt", zorder=2.7)
    ax.add_collection(lcp)
    lcp_key = None
    if plan:
        lcp_key = fig.add_artist(plt.Line2D([0.56, 0.60], [0.786, 0.786], lw=1.1, color=PLANNED_COL, solid_capstyle="butt",
                                            transform=fig.transFigure))
        fig.text(0.607, 0.786, "dziś planowo bez autobusów (objazd)", fontsize=8, color=INK2, va="center")
    ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3])
    want = {"parks"} if any(b != "none" for b in bgs) else set()
    if any("bld" in b for b in bgs):
        want.add("bld")
    bgl = basemap_layers(fig, ax, bounds, want) if want else {}
    set_bg(bgl, bgs[0])

    sx = fig.add_axes([0.08, 0.065, 0.86, 0.075])
    tt = fmins / 60
    sfill = sx.fill_between(tt, stuck_f, color=K_FILL, lw=0)
    sline, = sx.plot(tt, stuck_f, color=K_LINE, lw=1.2)
    cur = sx.axvline(T0 / 60, color=INK, lw=1.2)
    dot, = sx.plot([], [], "o", color=INK, ms=4)
    sx.set_xlim(T0 / 60, T1 / 60); sx.set_ylim(0, stuck_f.max() * 1.15)
    hx = [h for h in range(6, 24, 2) if h * 60 <= T1]      # ticks beyond T1 would stretch the axis
    sx.set_xticks(hx); sx.set_xticklabels([f"{h}:00" for h in hx], fontsize=8)
    sx.set_xlim(T0 / 60, T1 / 60)
    sx.tick_params(axis="y", labelsize=7.5, length=0); sx.tick_params(axis="x", length=0)
    for s in sx.spines.values():
        s.set_visible(False)
    sx.grid(axis="y", color=A_RULE, lw=0.5); sx.set_facecolor(A_BG)
    sx.set_title("Cała sieć: ile autobusów naraz „stoi” w korkach (strata czasu wobec jazdy bez korków)", fontsize=8.6,
                 color=INK2, loc="left", pad=4)
    fig.text(0.06, 0.012, "Dane: GPS autobusów ZTM, rozkład GTFS (mkuran.pl), OpenStreetMap · " + C.day_label(),
             fontsize=7.4, color=K_FOOT, va="bottom")

    cur_pal = {}

    def apply_palette(name):
        """Recolour every static element + the ramp used by draw() (one run -> several palette stills)."""
        global RAMP_STUCK
        p = PALETTES[name]
        cur_pal.clear()                                          # no leftovers (halo, casing) from the previous palette
        cur_pal.update(p, nodata_rgba=np.array(matplotlib.colors.to_rgba(p["nodata"])))
        RAMP_STUCK = p["ramp"]
        fig.set_facecolor(p["bg"]); ax.set_facecolor(p["bg"]); sx.set_facecolor(p["bg"])
        for c in wcolls:
            c.set_facecolor(p["water"])
        for h, c in roads.items():
            c.set_color(p["roads"][h])
        for key in ("parks", "bld"):
            if key in bgl:
                arr = np.asarray(bgl[key].get_array()).copy()
                arr[:, :, :3] = matplotlib.colors.to_rgb(p["green" if key == "parks" else "bld"])
                bgl[key].set_data(arr)
        cbim.set_cmap(p["ramp"])
        sfill.set_color(p["fill"]); sline.set_color(p["line"])
        lcc.set_color(p.get("closed", CLOSED_COL)); lcc_key.set_color(p.get("closed", CLOSED_COL))
        lcp.set_color(p.get("planned", PLANNED_COL))
        if lcp_key is not None:
            lcp_key.set_color(p.get("planned", PLANNED_COL))
        for ke in key_edges:                                    # width key shows the same edge as the map lines
            ke.set_color(p.get("casing", "none")); ke.set_linewidth(ke.base_w + 2 * p.get("casing_w", 0) * lw_scale)
        sx.grid(axis="y", color=p["rule"], lw=0.5)

    apply_palette(pals[0])

    def draw(i):
        nodata = cur_pal["nodata_rgba"]
        ratio, nb, cl = R[idx, i].astype(np.float32), NBH[idx, i].astype(np.float32), CL[idx, i]
        has = ~np.isnan(ratio)
        col = np.where(has[:, None], RAMP_STUCK(RATIO_NORM(np.clip(np.nan_to_num(ratio, nan=1), 0.2, 1.0))), nodata)
        # no measured colour (yet): the default white line at the width of its SCHEDULED buses/hour, so the network
        # shows its real structure from the first frame instead of 0.45 pt hairlines
        lw = np.where(cl, 0.0, np.where(has, width(nb), width(SCHH[idx, i].astype(np.float32))) * lw_scale)
        if cur_pal.get("min_lw"):
            lw = np.where(lw > 0, np.maximum(lw, cur_pal["min_lw"] * lw_scale), 0)
        bgc = np.array(matplotlib.colors.to_rgb(cur_pal["bg"]))
        lcc.set_segments([segs[j] for j in np.flatnonzero(cl)])
        # grey first, then thick before thin (busy trunks under the side streets), stuck last on top
        order = np.lexsort((-np.nan_to_num(ratio, nan=2), has))
        lc.set_segments([segs[j] for j in order]); lc.set_color(col[order]); lc.set_linewidth(lw[order])
        cw = cur_pal.get("casing_w", 0)
        if cw:
            lo = lw[order]
            lco.set_segments([segs[j] for j in order])
            if "casing_tint" in cur_pal:                 # edge = the line's own colour, lightened (pink rim on red, ...)
                c3 = col[order, :3]
                lco.set_color(c3 + (1 - c3) * cur_pal["casing_tint"])
            else:
                lco.set_color(cur_pal["casing"])
            lco.set_linewidth(np.where(lo > 0, lo + 2 * cw * lw_scale, 0))
        else:
            lco.set_segments([])
        halo = cur_pal.get("halo", 0)
        if not DARK and not halo:
            lcg_out.set_segments([]); lcg.set_segments([])
        if DARK or halo:
            # continuous glow: strength AND colour are averaged along the route (2 passes over the pooled neighbours,
            # ~ +-240 m), drawn OPAQUE as colour pre-mixed with the background so overlapping halos of neighbouring
            # cells don't stack into beads
            rf = np.nan_to_num(R[:, i].astype(np.float32), nan=1.0)
            rf[CL[:, i]] = 1.0
            # dark: strength rises smoothly as speed drops; light halo: every line (its colour decides glow vs shadow)
            g = np.clip((GLOW_FROM - rf) / (GLOW_FROM - 0.25), 0, 1) if DARK else np.ones_like(rf)
            rs, gs = rf, g
            for _ in range(2):
                rs, gs = Wn @ rs, Wn @ gs
            gs, rs = gs[idx], rs[idx]
            gs = gs * np.clip(np.sqrt(nb / 40), 0.5, 1.0)                  # quiet side streets glow less than trunks
            if not DARK:                                    # light halo: each line's EXACT colour, every line
                rs, gs = rf[idx], np.ones(len(idx), np.float32)
            if DARK:
                show = np.flatnonzero((gs > 0.04) & ~cl)
                show = show[np.argsort(gs[show])]                           # strongest glow drawn last
                layers, bmix, k = ((lcg_out, 0.14, 3.2, 2.0), (lcg, 0.32, 1.9, 1.2)), bg_rgb, 1.0
            else:
                show = np.flatnonzero((gs > 0.04) & ~cl & has)
                show = show[np.argsort(-rs[show])]                          # glows first, shadows (jams) on top
                layers = tuple((lc_, ) + tuple(v) for lc_, v in zip(
                    (lcg_out, lcg), cur_pal.get("halo_layers", ((0.14, 3.2, 2.0), (0.32, 1.9, 1.2)))))
                bmix, k = bgc, halo
            gcol = RAMP_STUCK(RATIO_NORM(np.clip(rs[show], 0.2, 1.0)))[:, :3]
            sk = np.ones(len(show))                                         # per-line strength (glow vs shadow)
            if not DARK and "halo_tint" in cur_pal:
                # glow continues the tinted edge outwards: every line's own colour lightened, no shadows
                gcol = gcol + (1 - gcol) * cur_pal["halo_tint"]
            elif not DARK and "halo_white" in cur_pal:
                # glow of the LIGHT lines pushed towards white (mixing them with the grey bg looked dirty);
                # shadows of dark lines: own colour, weaker (halo_shadow; 0 = glow only)
                light = gcol @ np.array([0.2126, 0.7152, 0.0722]) > bgc @ np.array([0.2126, 0.7152, 0.0722])
                gcol = np.where(light[:, None], gcol + (1 - gcol) * cur_pal["halo_white"], gcol)
                sk = np.where(light, 1.0, cur_pal.get("halo_shadow", 0.0))
            for lcx, a, wmul, wadd in layers:
                aa = np.clip(k * a * gs[show] * sk, 0, 1)[:, None]
                lcx.set_segments([segs[j] for j in show])
                lcx.set_color(np.c_[bmix * (1 - aa) + gcol * aa, np.ones(len(show))])
                lcx.set_linewidth(np.maximum(lw[show], 0.6) * wmul + wadd)  # halo scales with the line
        t = fmins[i]
        for c_, ch in zip(clock, f"{t // 60:>2}:{t % 60:02d}"):
            c_.set_text(ch.strip())
        cur.set_xdata([t / 60, t / 60]); dot.set_data([t / 60], [stuck_f[i]])
        return (lcg_out, lcg, lc, lcc, *clock, cur, dot)

    outdir = C.OUT / "anim"
    outdir.mkdir(parents=True, exist_ok=True)
    if a.stills:
        for s in a.stills.split(","):
            h, mm = map(int, s.split(":"))
            i = int(np.flatnonzero(fmins == h * 60 + mm)[0])
            for pn in pals:
                apply_palette(pn)
                draw(i)
                for b in bgs:
                    set_bg(bgl, b)
                    btag = (f"_{pn}" if a.pals else "") + (f"_bg-{b.replace('+', '-')}" if a.bgs else "")
                    f = outdir / f"still_{C.DATE}_{a.view}{SUFFIX}{btag}_{h:02d}{mm:02d}.png"
                    fig.savefig(f, dpi=135, facecolor=cur_pal["bg"]); print("  ", f.name)
        return
    frames = [int(np.flatnonzero(fmins == t)[0]) for t in range(T0, T1 + 1, STEP_MIN)]
    if a.part:
        k, n = map(int, a.part.split("/"))
        frames = [int(f_) for f_ in np.array_split(frames, n)[k]]
    plt.rcParams["animation.ffmpeg_path"] = FFMPEG
    writer = animation.FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    out = outdir / f"autobusy_korki_{C.DATE}_{a.view}{SUFFIX}.mp4"
    if a.part:
        out = outdir / f"_part_{C.DATE}_{a.view}{SUFFIX}_{k:02d}.mp4"
    anim = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(str(out), writer=writer, dpi=135, savefig_kwargs={"facecolor": cur_pal["bg"]})
    print("wrote", out, f"({len(frames)} frames, {len(frames) / FPS:.0f} s)")


def peak_report():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        print(f"peak memory {getattr(mi, 'peak_wset', mi.rss) / 1e9:.2f} GB, free now {avail_bytes() / 1e9:.1f} GB")
    except Exception:
        pass


if __name__ == "__main__":
    main()
    peak_report()
