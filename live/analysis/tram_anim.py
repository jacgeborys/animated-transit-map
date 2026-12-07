"""
Tram animation: where trams lose time through the day - two causes drawn separately (tram mode, after
slow_running.py and near_side.py).

Trams rarely queue in traffic, so the bus idea (speed vs the stretch's own fastest hours) would show almost nothing:
the losses are there ALL DAY. Reference here = the IDEAL RUN of slow_running.py (50 km/h, curves, 15 km/h switch
zones, 1 m/s2 braking / pulling away at platforms), a fixed physical yardstick.

  * LINES (blue) = slow running: MOVING speed / RUN ideal on 80 m directional cells pooled with route neighbours
    (~240 m). Run ideal = static ideal also braking to 0 / pulling away at every halt THIS run made outside a
    platform (halt = interval < 5 km/h, or < HALT_KMH 12: with ~10 s GPS a red + a few metres of rolling averages
    above 5). So stop-and-go between lights (Marszałkowska) is not blue; restrictions (Most Gdański, Al.
    Jerozolimskie overpass) stay dark all day. Halt intervals themselves leave the ratio.
    -50...+100 m around platforms excluded (10 s GPS smears the dwell into the departure: 25-125 m after a stop
    reads ~60 % of ideal on every line, before the stop ~85-90 %); pooling fills those cells from neighbours.
  * RED BUBBLES = time lost at a signalised junction PER PASSING TRAM (smoothed sum of losses / smoothed passes):
    stand-stills charged to the first junction downstream (corridors.py rule) + red hidden in near-side platform
    dwell (near_side.py hidden_s) + crawl / braking / pulling away at those halts (run ideal - static ideal).
    Drawn from >= 6 trams/h; seconds written next to bubbles >= 45 s.
  * line width = trams per hour; Gaussian time smoothing centred on the clock as in bus_anim.py
  * bottom strip: city-wide trams waiting at lights vs "trams lost" to slow running (excess s per minute / 60)

Output: _output/anim/tramwaje_<view>.mp4 (+ stills with --stills)
Usage:  py -3.11 live/analysis/tram_anim.py --view centre|mid|city [--stills 8:00,12:30]
"""

import argparse
import gc

import numpy as np
import pandas as pd
from scipy.ndimage import convolve1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.transforms
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap

import ta_config as C
import ta_common as T
import bus_anim as BA
from bus_anim import add_flat, CELL, KH_MIN, SIGMA_MIN, T0, T1, HOLD_MIN, MAX_KMH, FPS, FFMPEG, VIEWS, AX_RATIO
import corridors as CO
import pngs as P
from pngs import INK, INK2

MIN_TRIPS_DAY = 40             # trams/day for a cell to be drawn
MIN_TRAMS_H = 3                # smoothed trams/hour needed to MEASURE a colour (below: hold the last one)
STOP_BEFORE, STOP_AFTER = 50, 100   # excluded from the speed ratio around platforms (GPS smear, see docstring)
SIGMA_J = 10                   # junction waiting: Gaussian sigma (min) - a bit livelier than the lines
OFFSET_M = 20                  # right-hand offset per direction (thinner lines than buses -> directions side by side)
RATIO_NORM = Normalize(0.3, 1.0)
# slow -> ideal: navy ... near-white (lightness rises monotonically; red is reserved for the signal circles)
RAMP_SLOW = LinearSegmentedColormap.from_list("slow", ["#0b1640", "#1c3d8c", "#2f78c4", "#7fb8e6", "#e6f3ff"])
LW_0, LW_K, LW_CAP = 0.4, 0.065, 80            # trams per HOUR -> points

HALT_KMH = 12                  # line interval slower than this = contains a stop / crawl (see prepare)
SIG_COL, SIG_EDGE = "#e3141b", "#5a0508"
BUBBLE_PT2_S = 3.0             # bubble area (pt^2) per second lost per passing tram (centre view)
BUBBLE_MIN_H = 6               # smoothed trams/hour through a junction needed to draw its bubble
BUBBLE_LABEL_S = 45            # write the seconds next to bubbles at least this big
N_LABELS = 14
NODATA = "#b9b9b5"
# static labels: (text, x, y, label offset in points) - the slow stretches from slow_running.py + top junctions
LABELS = [("Most Gdański\n20 km/h zamiast 50", 637165, 490236, (28, 4)),
          ("wiadukt Al. Jerozolimskich\n(Muzeum Narodowe – Most Poniatowskiego)\n28–30 km/h", 638750, 487290, (6, -46)),
          ("Rondo Dmowskiego", "Rondo Dmowskiego × Al. Jerozolimskie", None, (-70, -36)),   # name -> junction x, y
          ("Puławska × Rakowiecka", "Puławska × Rakowiecka × Goworka", None, (24, -14))]
A_BG, A_WATER, A_RULE = BA.A_BG, BA.A_WATER, BA.A_RULE


def width(n):
    return LW_0 + LW_K * np.clip(n, 0, LW_CAP)


def kernel(sigma):
    t = np.arange(-KH_MIN, KH_MIN + 1)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    return (w / w.sum()).astype(np.float32)


def spread_minutes(t0, dt, w, mins):
    """Split intervals [t0, t0 + dt] at minute boundaries -> (minute index, seconds * w / dt); w = weight per interval."""
    a, b = np.floor(t0 / 60).astype(np.int64), np.floor((t0 + dt - 1e-6) / 60).astype(np.int64)
    n = np.maximum(b - a + 1, 1)
    rep = np.repeat(np.arange(len(t0)), n)
    mi = a[rep] + np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    sec = np.clip(np.minimum(t0[rep] + dt[rep], (mi + 1) * 60) - np.maximum(t0[rep], mi * 60), 0, None)
    return rep, mi - mins[0], sec * (w / np.maximum(dt, 1e-9))[rep]


def prepare():
    trips, st, shp = T.load_gtfs()
    geoms = T.shape_lines(shp)
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    ivall = pd.read_parquet(C.CACHE / f"intervals_{C.DATE}.parquet",
                            columns=["trip_id", "t0", "dt", "m", "dm", "kmh", "stand", "zone", "anomaly"])
    ivall = ivall[~ivall.anomaly & (ivall.kmh <= MAX_KMH)].join(obs.set_index("trip_id").shape_id, on="trip_id")
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet", columns=["shape_id", "m", "x", "y", "heading", "street"])
    ns = ns[ns.shape_id.isin(set(obs.shape_id))].sort_values(["shape_id", "m"]).reset_index(drop=True)
    hs = (np.floor(((ns.heading.to_numpy() + 22.5) % 360) / 45)).astype(np.int64)
    ckey = (np.floor(ns.x.to_numpy() / CELL).astype(np.int64) * 100000 + np.floor(ns.y.to_numpy() / CELL).astype(np.int64)) * 8 + hs
    sh_codes, sh_uni = pd.factorize(ns.shape_id)
    start = pd.Series(np.arange(len(ns))).groupby(sh_codes).min().to_numpy()
    count = np.bincount(sh_codes)
    code = pd.Series(np.arange(len(sh_uni)), index=sh_uni)

    # ideal time per 10 m sample (slow_running.py) and whether the sample counts for the speed ratio
    rep_trip = obs.groupby("shape_id").trip_id.first()
    stop_m = {k: g.m.to_numpy() for k, g in st[st.trip_id.isin(rep_trip.values)].groupby("trip_id")}
    shape_stops = {sid: stop_m[t] for sid, t in rep_trip.items() if t in stop_m}
    bins = pd.read_parquet(C.CACHE / f"slowrun_bins_{C.DATE}.parquet", columns=["shape_id", "b", "t_ideal", "terminus"])
    bins = bins[bins.shape_id.isin(code.index)]
    c = code[bins.shape_id].to_numpy()
    b = bins.b.to_numpy()
    ok = b < count[c]
    IDL = np.full(len(ns), np.nan, np.float32)
    VALID = np.zeros(len(ns), bool)
    rows = start[c[ok]] + b[ok]
    IDL[rows] = bins.t_ideal.to_numpy()[ok]
    VALID[rows] = ~bins.terminus.to_numpy()[ok]
    for sid, sm in shape_stops.items():                           # cut the platform smear zone
        if sid not in code.index:
            continue
        r0 = start[code[sid]]
        mm = ns.m.to_numpy()[r0:r0 + count[code[sid]]]
        d = mm[:, None] + 5 - sm[None, :]
        VALID[r0:r0 + len(mm)] &= ~np.any((d >= -STOP_BEFORE) & (d <= STOP_AFTER), axis=1)
    VALID &= np.isfinite(IDL)
    print(f"ideal run on {bins.shape_id.nunique()} shapes; {VALID.mean():.0%} of samples count for the speed ratio")

    # junctions + line stand-stills charged to the first junction downstream (corridors.py rule; j = -1: none)
    J, JS, _ = CO.build_junctions(ns, geoms, shape_stops)
    ivall["tc"] = pd.factorize(ivall.trip_id)[0].astype(np.int64)
    # "halt" = stand-still OR an interval under HALT_KMH: with ~10 s GPS an interval mixing 10 s of red with a few
    # metres of rolling averages > 5 km/h and passes as "moving" (Marszałkowska Centrum - Pl. Konstytucji: 35 % of
    # the moving time is in intervals < 15 km/h). Steady restricted running (Most Gdański 20, switches ~18) stays above.
    stand = ivall[(ivall.stand | (ivall.kmh < HALT_KMH)) & (ivall.zone == "line") & ivall.shape_id.notna()]
    sj = np.full(len(stand), -1, np.int64)
    pos = pd.Series(np.arange(len(stand)), index=stand.index)
    for sid, js in JS.groupby("shape_id"):
        s = stand[stand.shape_id == sid]
        if s.empty:
            continue
        js = js.sort_values("lo")
        lo, hi = js.lo.to_numpy(), js.hi.to_numpy()
        kq = np.searchsorted(hi + CO.DOWN_M, s.m.to_numpy())
        okq = kq < len(js)
        k2 = np.where(okq, kq, 0)
        okq &= s.m.to_numpy() >= lo[k2] - CO.UPSTREAM_M
        sj[pos[s.index[okq]].to_numpy()] = js.j.to_numpy()[k2[okq]]
    stand = stand.assign(j=sj)
    skey = stand.tc.to_numpy() * 1e6 + stand.m.to_numpy()
    so = np.argsort(skey)
    skey, sjj = skey[so], sj[so]

    # moving intervals -> 10 m pieces (bus_anim.expand, plus the sample row for the ideal time)
    iv = ivall[~ivall.stand & (ivall.zone != "terminus")].copy()
    sc = iv.shape_id.map(code).to_numpy()
    iv = iv[~np.isnan(sc)].assign(sc=sc[~np.isnan(sc)].astype(np.int64))
    iv["trip"] = iv.tc.astype(np.int32)
    m, dm, t0, dt = iv.m.to_numpy(), iv.dm.to_numpy(), iv.t0.to_numpy(), iv.dt.to_numpy()
    a0 = np.floor((m - dm / 2) / 10).astype(np.int64)
    n = np.maximum(np.ceil(dm / 10).astype(np.int64), 1)
    rep = np.repeat(np.arange(len(iv)), n)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    scr = iv.sc.to_numpy()[rep]
    row = start[scr] + np.clip(a0[rep] + off, 0, count[scr] - 1)
    minute = ((t0[rep] + dt[rep] * (off + 0.5) / n[rep]) // 60).astype(np.int32)
    p_dt = (dt / n)[rep].astype(np.float32)
    p_dm = (dm / n)[rep].astype(np.float32)
    trip = iv.trip.to_numpy()[rep]
    cell = ckey[row]
    p_val = VALID[row]
    p_id = np.where(p_val, np.nan_to_num(IDL[row]) * p_dm / 10, 0).astype(np.float32)
    p_halt = ((iv.kmh.to_numpy() < HALT_KMH) & (iv.zone.to_numpy() == "line"))[rep]
    del rep, off, scr, a0, n
    print(f"{len(iv):,} moving intervals -> {len(cell):,} 10 m pieces")

    # RUN-SPECIFIC ideal: the static ideal stops only at platforms; a tram that halted at a red must also brake to 0
    # and pull away again there. Ideal speed of each piece is capped by sqrt(2 a d) from this run's halts (d = distance
    # to the next halt ahead / the last one behind). The extra time vs the static ideal = cost of that stop -> charged
    # to the halt's junction; the speed ratio uses the run ideal, so blue = slow WITHOUT a stop explaining it.
    # Pieces of the halt intervals themselves (crawl / stop mixed into one GPS interval) leave the ratio entirely.
    pk = trip.astype(np.int64) * 1e6 + ns.m.to_numpy()[row] + 5
    i = np.searchsorted(skey, pk)
    ia, ib = np.minimum(i, len(skey) - 1), np.maximum(i - 1, 0)
    d_a = np.where((i < len(skey)) & (skey[ia] // 1e6 == pk // 1e6), skey[ia] - pk, np.inf)
    d_b = np.where((i > 0) & (skey[ib] // 1e6 == pk // 1e6), pk - skey[ib], np.inf)
    v_lim = np.minimum(np.sqrt(2 * C.IDEAL_DEC * np.maximum(d_a, 2.5)), np.sqrt(2 * C.IDEAL_ACC * np.maximum(d_b, 2.5)))
    v_st = 10 / np.where(p_val, np.nan_to_num(IDL[row], nan=1.0), 1.0)
    t_run = np.where(p_val, p_dm / np.minimum(v_st, v_lim), 0).astype(np.float32)
    hj = np.where(d_a <= d_b, sjj[ia], sjj[ib])                             # the halt that constrains the piece
    pen = np.where(p_halt, p_dt - p_id, t_run - p_id)                         # charged to the junction
    gw = p_val & (hj >= 0) & (p_halt | (t_run > p_id + 1e-3))
    go = pd.DataFrame({"j": hj[gw], "mi": minute[gw], "s": pen[gw].astype(np.float64)})
    print(f"run ideal vs static ideal: +{(t_run - p_id)[p_val & ~p_halt].sum() / 3600:.0f} tram-h of braking / pulling "
          f"away at halts; halt pieces {p_halt.mean():.0%}")
    p_val = p_val & ~p_halt
    p_id = np.where(p_val, t_run, 0).astype(np.float32)
    del pk, i, ia, ib, d_a, d_b, v_lim, v_st, t_run, hj, pen, gw, row, p_halt

    cu, cn = np.unique(np.unique(cell * 32768 + trip) // 32768, return_counts=True)
    good = cu[cn >= MIN_TRIPS_DAY]
    cells = pd.DataFrame(index=pd.Index(good, name="cell"))
    cells["k"] = np.arange(len(cells))
    nc = len(cells)
    mins = np.arange(T0 - KH_MIN, T1 + KH_MIN + 1)
    nm = len(mins)
    k = np.searchsorted(good, cell)
    ok = (k < nc) & (good[np.minimum(k, nc - 1)] == cell)
    w = ok & (minute >= mins[0]) & (minute <= mins[-1])
    flat = k[w].astype(np.int64) * nm + (minute[w] - mins[0])
    DT = np.zeros((nc, nm), np.float32); DI = np.zeros((nc, nm), np.float32); NB = np.zeros((nc, nm), np.float32)
    add_flat(DT, flat, np.where(p_val[w], p_dt[w], 0)); add_flat(DI, flat, p_id[w])
    o = np.lexsort((minute[ok], trip[ok], k[ok]))                          # first passage per (cell, tram)
    kk, tt, mm = k[ok][o], trip[ok][o], minute[ok][o]
    first = np.r_[True, (kk[1:] != kk[:-1]) | (tt[1:] != tt[:-1])]
    wf = first & (mm >= mins[0]) & (mm <= mins[-1])
    add_flat(NB, kk[wf].astype(np.int64) * nm + (mm[wf] - mins[0]))
    # city-wide slow-running excess per minute (all pieces with an ideal, not only drawn cells)
    ex = np.zeros(nm)
    wv = p_val & (minute >= mins[0]) & (minute <= mins[-1])
    np.add.at(ex, minute[wv] - mins[0], (p_dt[wv] - p_id[wv]).astype(np.float64))
    del cell, minute, p_dt, p_dm, trip, p_val, p_id, k, ok, w, flat, o, kk, tt, mm
    gc.collect()
    print(f"{nc:,} cells >= {MIN_TRIPS_DAY} trams/day")

    W = BA.pool_matrix(ckey, sh_codes, cells)
    DT = (W @ DT).astype(np.float32); DI = (W @ DI).astype(np.float32)
    has_ideal = np.asarray(DI.sum(1)).ravel() > 0
    paths = BA.cell_paths(ns, ckey, cells, obs, cells.index, offset=OFFSET_M)

    # ---- time lost at each junction per minute: red on the track + red hidden in near-side platform dwell +
    #      braking / pulling away around those stand-stills; divided by the trams PASSING the junction
    sa = stand[stand.stand & (stand.j >= 0)]          # full time of real stand-stills; slow halts via their excess
    nr = pd.read_parquet(C.CACHE / f"nearside_runs_{C.DATE}.parquet")
    nr = nr[nr.hidden_s > 0].merge(JS[["shape_id", "j", "lo"]], on=["shape_id", "j"])
    ivt = ivall.sort_values(["trip_id", "t0"])
    tpos = {t: (g.m.to_numpy(), (g.t0 + g.dt / 2).to_numpy()) for t, g in ivt.groupby("trip_id")}
    nr["t_lo"] = [np.interp(lo, *tpos[t]) if t in tpos else np.nan for t, lo in zip(nr.trip_id, nr.lo)]
    nr = nr.dropna(subset=["t_lo"])
    wait = pd.concat([pd.DataFrame({"j": sa.j, "t0": sa.t0, "dt": sa.dt}),
                      pd.DataFrame({"j": nr.j, "t0": nr.t_lo - nr.hidden_s, "dt": nr.hidden_s})], ignore_index=True)
    print(f"lost at junctions: {sa.dt.sum() / 3600:.0f} tram-h standing on the track + {nr.hidden_s.sum() / 3600:.0f} h "
          f"at near-side platforms + {go.s.sum() / 3600:.0f} h crawling, braking, pulling away")
    # passes: every observed trip that runs through the junction window, at the time it reaches the junction
    ps = []
    jsb = {s: g for s, g in JS.groupby("shape_id")}
    for tr in obs[obs.shape_id.isin(jsb)].itertuples():
        if tr.trip_id not in tpos:
            continue
        g = jsb[tr.shape_id]
        g = g[(tr.m_first < g.lo - CO.UPSTREAM_M) & (tr.m_last > g.hi + CO.DOWN_M)]
        if len(g):
            ps.append(pd.DataFrame({"j": g.j.to_numpy(), "t": np.interp(g.lo.to_numpy(), *tpos[tr.trip_id])}))
    ps = pd.concat(ps, ignore_index=True)
    ju = np.sort(ps.j.unique())
    WJ = np.zeros((len(ju), nm), np.float32)
    NJ = np.zeros((len(ju), nm), np.float32)
    wait = wait[wait.j.isin(ju)]
    rep, mi, sec = spread_minutes(wait.t0.to_numpy(), wait.dt.to_numpy(), wait.dt.to_numpy(), mins)
    okm = (mi >= 0) & (mi < nm)
    add_flat(WJ, np.searchsorted(ju, wait.j.to_numpy()[rep[okm]]) * nm + mi[okm], sec[okm])
    go = go[go.j.isin(ju) & (go.mi >= mins[0]) & (go.mi <= mins[-1])]
    add_flat(WJ, np.searchsorted(ju, go.j.to_numpy()) * nm + (go.mi.to_numpy() - mins[0]), go.s.to_numpy())
    pm = (ps.t.to_numpy() // 60).astype(np.int64) - mins[0]
    okp = (pm >= 0) & (pm < nm)
    add_flat(NJ, np.searchsorted(ju, ps.j.to_numpy()[okp]) * nm + pm[okp])
    JX = J.loc[ju, ["x", "y", "name"]].reset_index()
    JX["s_tram"] = WJ.sum(1) / np.maximum(NJ.sum(1), 1)
    JX["trams"] = NJ.sum(1)
    return cells, mins, DT, DI, NB, ex, paths, has_ideal, WJ, NJ, JX


def frames(DT, DI, NB, has_ideal, mins):
    k = kernel(SIGMA_MIN)
    sm = lambda A: convolve1d(A, k, axis=1, mode="constant")
    f = (mins >= T0) & (mins <= T1)
    dt, di, nbh = sm(DT)[:, f], sm(DI)[:, f], sm(NB)[:, f] * 60
    ok = (nbh >= MIN_TRAMS_H) & (dt > 0) & (di > 0) & has_ideal[:, None]
    ratio = np.where(ok, di / np.maximum(dt, 1e-9), np.nan).astype(np.float32)
    R = pd.DataFrame(ratio.T).ffill(limit=HOLD_MIN).to_numpy().T.astype(np.float16)
    return R, nbh.astype(np.float16), mins[f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="centre", choices=VIEWS)
    ap.add_argument("--stills", default="")
    a = ap.parse_args()
    assert C.MODE == "tram", "tram mode only (unset TA_MODE)"

    cells, mins, DT, DI, NB, EX, paths, has_ideal, WJ, NJ, JX = prepare()
    R, NBH, fmins = frames(DT, DI, NB, has_ideal, mins)
    del DT, DI, NB; gc.collect()
    f = (mins >= T0) & (mins <= T1)
    kj = kernel(SIGMA_J)
    wj = convolve1d(WJ, kj, axis=1, mode="constant")[:, f]
    nj = convolve1d(NJ, kj, axis=1, mode="constant")[:, f]
    jw = np.where(nj * 60 >= BUBBLE_MIN_H, wj / np.maximum(nj, 1e-9), 0).clip(0)    # s lost per passing tram
    lights = convolve1d(WJ.sum(0), kernel(SIGMA_MIN), mode="constant")[f] / 60
    slow = np.convolve(EX / 60, kernel(SIGMA_MIN), mode="same")[f]
    keep = np.array([p is not None and len(p) >= 2 for p in paths])
    i8 = int(np.flatnonzero(fmins == 8 * 60)[0])
    print(f"cells drawn {keep.sum():,}, coloured at 8:00 {np.isfinite(R[keep, i8].astype(float)).sum():,}; "
          f"max s/tram at one junction {jw.max():.0f}; city-wide at 8:00: lights {lights[i8]:.0f}, slow {slow[i8]:.0f}")
    top = JX.assign(peak=jw.max(1)).sort_values("s_tram", ascending=False)
    print(top[top.trams >= 300].head(12)[["name", "trams", "s_tram", "peak"]].round(1).to_string(index=False))

    if VIEWS[a.view]:
        cx, cy, half, sc = VIEWS[a.view]
        bounds = (cx - half, cy - half * AX_RATIO, cx + half, cy + half * AX_RATIO)
    else:
        allp = np.concatenate([p for p, k in zip(paths, keep) if k])
        x0, x1 = np.percentile(allp[:, 0], [1, 99]); y0, y1 = np.percentile(allp[:, 1], [1, 99])
        wd = max(x1 - x0, (y1 - y0) / AX_RATIO) * 1.04
        bounds = ((x0 + x1) / 2 - wd / 2, (y0 + y1) / 2 - wd * AX_RATIO / 2, (x0 + x1) / 2 + wd / 2, (y0 + y1) / 2 + wd * AX_RATIO / 2)
        sc = 0.6
    water = P.context_layers(bounds)

    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=A_BG)
    fig.text(0.06, 0.965, "Gdzie tracą czas\nwarszawskie tramwaje", fontsize=24, fontweight=800, family=P.HEAD,
             va="top", color=INK, linespacing=1.1)
    fig.text(0.06, 0.884, "Wtorek 24.11.2026, cała doba w 36 sekund.", fontsize=10.5, color=INK2, va="top")
    cb = fig.add_axes([0.06, 0.832, 0.40, 0.009])
    cb.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=RAMP_SLOW, extent=[0.3, 1.0, 0, 1])
    cb.set_yticks([]); cb.set_xticks([0.3, 0.5, 0.7, 0.9])
    cb.set_xticklabels(["30%", "50%", "70%", "90%"], fontsize=8, color=INK2)
    cb.tick_params(length=0, pad=2)
    for sp in cb.spines.values():
        sp.set_visible(False)
    cb.set_title("prędkość jazdy wobec możliwej (ciemne = wolna jazda)", fontsize=8.6, color=INK2, loc="left", pad=3)
    fig.text(0.56, 0.853, "tramwajów na godzinę", fontsize=8.6, color=INK2, va="center")
    for j, nn in enumerate((5, 20, 40)):
        x = 0.56 + j * 0.13
        fig.add_artist(plt.Line2D([x, x + 0.04], [0.836, 0.836], lw=width(nn) * sc, color="#6f706c",
                                  solid_capstyle="butt", transform=fig.transFigure))
        fig.text(x + 0.047, 0.836, f"{nn}", fontsize=8.3, color=INK2, va="center")
    fig.text(0.06, 0.800, "strata na skrzyżowaniu, średnio na przejeżdżający tramwaj\n"
             "(czerwone światło na torze i przy peronie + hamowanie i ruszanie)",
             fontsize=8.6, color=INK2, va="center", linespacing=1.25)
    for j, nn in enumerate((15, 30, 60)):
        x = 0.63 + j * 0.105
        fig.add_artist(plt.Line2D([x], [0.800], marker="o", ms=np.sqrt(BUBBLE_PT2_S * sc * nn), mfc=SIG_COL,
                                  mec=SIG_EDGE, mew=0.6, ls="", alpha=0.85, transform=fig.transFigure))
        fig.text(x + 0.032, 0.800, f"{nn} s", fontsize=8.3, color=INK2, va="center")
    clock = fig.text(0.94, 0.965, "", fontsize=30, fontweight=800, family=P.HEAD, ha="right", va="top", color=INK)

    ax = fig.add_axes([0.02, 0.175, 0.96, 0.612]); ax.set_aspect("equal"); ax.axis("off"); ax.set_facecolor(A_BG)
    if len(water):
        water.plot(ax=ax, color=A_WATER, linewidth=0, zorder=1)
    BA.draw_roads(ax, bounds)
    segs = [p for p, k in zip(paths, keep) if k]
    idx = np.flatnonzero(keep)
    lc = LineCollection(segs, linewidths=0.5, colors=NODATA, capstyle="butt", zorder=3)
    ax.add_collection(lc)
    jin = ((JX.x >= bounds[0] - 200) & (JX.x <= bounds[2] + 200) & (JX.y >= bounds[1] - 200) & (JX.y <= bounds[3] + 200)).to_numpy()
    scat = ax.scatter(JX.x[jin], JX.y[jin], s=0, c=SIG_COL, edgecolors=SIG_EDGE, linewidths=0.6, alpha=0.85, zorder=5)
    jxy = JX[jin][["x", "y"]].to_numpy()
    halo2 = [matplotlib.patheffects.withStroke(linewidth=2.2, foreground=A_BG)]
    blabels = [ax.text(0, 0, "", fontsize=7.4 * max(sc, 0.8), fontweight=700, color=SIG_EDGE, va="center", ha="left",
                       zorder=6, path_effects=halo2, clip_on=True) for _ in range(N_LABELS)]
    halo = [matplotlib.patheffects.withStroke(linewidth=2.6, foreground=A_BG)]
    for txt, x, y, (ox, oy) in LABELS:
        if y is None:
            x, y = JX.loc[JX.name == x, ["x", "y"]].to_numpy()[0]
        if bounds[0] < x < bounds[2] and bounds[1] < y < bounds[3]:
            ax.annotate(txt, (x, y), xytext=(ox * sc, oy * sc), textcoords="offset points", fontsize=7.6 * max(sc, 0.8),
                        color=INK, fontweight=600, va="center", zorder=7, path_effects=halo,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=3))
    ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3])

    sx =fig.add_axes([0.08, 0.065, 0.86, 0.075])
    tt = fmins / 60
    sx.stackplot(tt, lights, slow.clip(0), colors=["#ee8a8c", "#8fb4dd"], lw=0)
    sx.plot(tt, lights, color=SIG_COL, lw=1.1)
    sx.plot(tt, lights + slow.clip(0), color="#1c3d8c", lw=1.1)
    cur = sx.axvline(T0 / 60, color=INK, lw=1.2)
    sx.set_xlim(T0 / 60, T1 / 60); sx.set_ylim(0, (lights + slow.clip(0)).max() * 1.15)
    sx.set_xticks(range(6, 24, 2)); sx.set_xticklabels([f"{h}:00" for h in range(6, 24, 2)], fontsize=8)
    sx.tick_params(axis="y", labelsize=7.5, length=0); sx.tick_params(axis="x", length=0)
    for s in sx.spines.values():
        s.set_visible(False)
    sx.grid(axis="y", color=A_RULE, lw=0.5); sx.set_facecolor(A_BG)
    sx.set_title("Cała sieć: ile tramwajów naraz traci czas — czerwone: czeka na zielone, niebieskie: wolna jazda",
                 fontsize=8.6, color=INK2, loc="left", pad=4)
    fig.text(0.06, 0.012, "Dane: GPS tramwajów ZTM, rozkład GTFS (mkuran.pl), OpenStreetMap · wtorek 24.11.2026 · "
             "jazda możliwa: 50 km/h, łuki, rozjazdy 15 km/h", fontsize=7.4, color="#5d5e5a", va="bottom")

    nodata = np.array(matplotlib.colors.to_rgba(NODATA))

    def draw(i):
        ratio, nb = R[idx, i].astype(np.float32), NBH[idx, i].astype(np.float32)
        has = ~np.isnan(ratio)
        col = np.where(has[:, None], RAMP_SLOW(RATIO_NORM(np.clip(np.nan_to_num(ratio, nan=1), 0.3, 1.0))), nodata)
        lw = np.where(has, width(nb) * sc, np.where(nb > 0.5, width(nb) * sc * 0.6, 0.3 * sc))
        order = np.lexsort((-np.nan_to_num(ratio, nan=2), has))           # grey first, slowest on top
        lc.set_segments([segs[j] for j in order]); lc.set_color(col[order]); lc.set_linewidth(lw[order])
        v = jw[jin, i]
        scat.set_sizes(BUBBLE_PT2_S * sc * np.minimum(v, 120))
        big = [b for b in np.argsort(-v)[:N_LABELS] if v[b] >= BUBBLE_LABEL_S]
        for tx, b in zip(blabels, big + [None] * N_LABELS):
            if b is None:
                tx.set_text("")
                continue
            r_m = np.sqrt(BUBBLE_PT2_S * sc * v[b]) / 2 + 2                     # radius in points + gap
            tx.set_position(jxy[b]); tx.set_text(f"{v[b]:.0f} s")
            tx.set_transform(ax.transData + matplotlib.transforms.ScaledTranslation(r_m / 72, 0, fig.dpi_scale_trans))
        t = fmins[i]
        clock.set_text(f"{t // 60}:{t % 60:02d}")
        cur.set_xdata([t / 60, t / 60])
        return lc, scat, clock, cur, *blabels

    outdir = C.OUT / "anim"
    outdir.mkdir(parents=True, exist_ok=True)
    if a.stills:
        for s in a.stills.split(","):
            h, mm = map(int, s.split(":"))
            draw(int(np.flatnonzero(fmins == h * 60 + mm)[0]))
            fo = outdir / f"tram_still_{a.view}_{h:02d}{mm:02d}.png"
            fig.savefig(fo, dpi=135, facecolor=A_BG); print("  ", fo.name)
        return
    fr = [int(np.flatnonzero(fmins == t)[0]) for t in range(T0, T1 + 1, BA.STEP_MIN)]
    plt.rcParams["animation.ffmpeg_path"] = FFMPEG
    writer = animation.FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    out = outdir / f"tramwaje_{a.view}.mp4"
    animation.FuncAnimation(fig, draw, frames=fr, blit=False).save(str(out), writer=writer, dpi=135,
                                                                   savefig_kwargs={"facecolor": A_BG})
    print("wrote", out, f"({len(fr)} frames, {len(fr) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
