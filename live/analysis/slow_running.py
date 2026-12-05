"""
Step 9 — SLOW RUNNING: where trams move slower than they could, and Garmin-style speed profiles.

The junction analysis (corridors.py) counts time trams STAND outside stops. This step looks at time lost while MOVING:
speed restrictions, worn track, switches, crawling up to a red light, cautious running.

Ideal run (per GTFS shape, 10 m bins)
  * a tram that stops only at platforms (never at a signal = perfect priority), up to IDEAL_VMAX_KMH on the straight,
    accelerating / braking at IDEAL_ACC / IDEAL_DEC, and slowing for curves to sqrt(IDEAL_LAT * radius)
    (radius from the shape's heading change over 40 m), and to SW_KMH from SW_BEFORE_M before to SW_AFTER_M after every
    track switch / crossing (switches.py). Standard forward / backward speed-envelope passes.
Real run (all GPS intervals of all trips on the shape, pooled)
  * each interval's time is spread over the 10 m bins it covers -> per bin and per tram: moving time (pooled pace, robust
    to GPS jitter), standing at the platform, standing elsewhere (lights, queues).
Time vs ideal, per bin and tram = dwell + standing elsewhere + (moving time - ideal time). The moving excess is
  * "slow running" outside +-STOP_ZONE_M of a platform,
  * "braking / pulling away" inside it (10 s GPS also smears part of the dwell into "moving" there).
Network ranking: slow-running bins of all shapes pooled on 20 m directional cells (8 headings); a cell is slow when the
  pooled moving speed is < 80 % of the ideal and it costs >= 0.3 s per tram; neighbouring slow cells -> stretches.
  Cause hint: signal node within 80 m ahead = "przed światłami" (crawling to a red), switch zone = "rozjazdy" (slower
  than even the 15 km/h limit), curve-limited ideal = "łuk", otherwise "prosty odcinek" (restriction, track, traffic).

Output: _cache/slowrun_bins_<date>.parquet   per shape x 10 m bin (for the profiles)
        _output/slow_running_<date>.csv       ranked stretches
        _output/png/tram/10_wolna_jazda.png       map + ranking
        _output/png/tram/11_profil_<section>.png speed vs distance profiles (SECTIONS below + the worst stretches)
Usage:  py -3.11 live/analysis/slow_running.py    (needs match_trips.py, network.py, corridors.py for the base map)
"""

import json

import numpy as np
import pandas as pd
import shapely
from sklearn.cluster import DBSCAN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import matplotlib.patheffects as pe

import ta_config as C
import ta_common as T
from signals import load_signals
from corridors import short, lf, COMPASS
from switches import load_switches, switch_positions, SW_BEFORE_M, SW_AFTER_M, SW_KMH
import pngs as P

BIN = 10
CELL = 20
MIN_RUNS = 15                 # shapes with fewer observed trips are skipped
SLOW_FRAC, SLOW_MIN_S = 0.8, 0.3
SIG_AHEAD_M = 80
# Garmin-style profiles: (title, line, from stop, to stop). The shape of that line with most runs containing both.
SECTIONS = [
    ("Al. Jerozolimskie i Most Poniatowskiego", "7", "Dw. Centralny", "Rondo Waszyngtona"),
    ("Al. Jerozolimskie i Most Poniatowskiego", "7", "Rondo Waszyngtona", "Dw. Centralny"),
    ("Al. Solidarności i Targowa", "26", "Okopowa", "Kijowska"),
    ("Al. Solidarności i Targowa", "26", "Kijowska", "Okopowa"),
    ("Grójecka", "7", "Pl. Zawiszy", "Banacha"),
    ("Grójecka", "7", "Banacha", "Pl. Zawiszy"),
    ("Trasa do Wilanowa (linie 14, 16)", "16", "Goworka", "Miasteczko Wilanów"),     # example of a good route
    ("Trasa do Wilanowa (linie 14, 16)", "16", "Miasteczko Wilanów", "Goworka"),
]
AUTO_PROFILES = 4             # + profiles around the worst slow stretches (busiest line, +-1.2 km)
C_DWELL, C_STOPZ, C_SIG, C_SLOW, C_IDEAL = "#cfd1d4", "#ffd166", "#6e0a2e", "#e63e6d", "#3aa08c"
C_SW, C_X = "#2f6fd0", "#f0a500"


# ============================================================================== ideal run
def sw_edges(n, sw_m):
    """Bool per bin edge: inside a switch zone [m - SW_BEFORE_M, m + SW_AFTER_M] (rounded to the 10 m edge grid)."""
    z = np.zeros(n, bool)
    for m in sw_m:
        z[max(int(np.rint((m - SW_BEFORE_M) / BIN)), 0):min(int(np.rint((m + SW_AFTER_M) / BIN)), n - 1) + 1] = True
    return z


def ideal_edges(L, heads, stops_m, sw_m=()):
    """Ideal speed (m/s) at every bin edge 0, BIN, 2*BIN ... and the curve limit there."""
    n = int(np.ceil(L.length / BIN)) + 1
    vmax = C.IDEAL_VMAX_KMH / 3.6
    h = np.interp(np.arange(n), np.arange(len(heads)), np.unwrap(np.radians(heads))) if len(heads) > 1 else np.zeros(n)
    # heading change over +-40 m (80 m chord): GTFS shapes leave the track in small S-wiggles (up to 12 m before Metro
    # Ratusz Arsenał) that over a 40 m chord read as R ~ 130 m curves (ideal 30 km/h on a straight track). Real tight
    # corners still come out (90 deg, R 25 m -> ~20 km/h instead of 14) and mostly sit in 15 km/h switch zones anyway.
    k = 4
    dth = np.abs(h[np.minimum(np.arange(n) + k, n - 1)] - h[np.maximum(np.arange(n) - k, 0)])
    radius = (2 * k * BIN) / np.maximum(dth, 1e-6)
    vcurve = np.sqrt(C.IDEAL_LAT * np.maximum(radius, 12))
    vcurve = pd.Series(vcurve).rolling(3, center=True, min_periods=1).min().to_numpy()
    lim = np.minimum(vmax, vcurve)
    lim[sw_edges(n, sw_m)] = np.minimum(lim[sw_edges(n, sw_m)], SW_KMH / 3.6)
    zero = np.clip(np.rint(np.asarray(stops_m) / BIN).astype(int), 0, n - 1)
    lim[zero] = 0
    lim[0] = lim[-1] = 0
    v = lim.copy()
    for i in range(1, n):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * C.IDEAL_ACC * BIN))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * C.IDEAL_DEC * BIN))
    return v, vcurve


def bin_times(v_edges):
    return 2 * BIN / np.maximum(v_edges[:-1] + v_edges[1:], 0.05)


# ============================================================================== build per-bin table
def build():
    trips, st, shp = T.load_gtfs()
    geoms = T.shape_lines(shp)
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    obs["places"] = obs.places.fillna(200)
    nruns = obs.shape_id.value_counts()
    shapes = nruns[nruns >= MIN_RUNS].index
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet")
    ns["idx"] = np.rint(ns.m / BIN).astype(int)
    iv = pd.read_parquet(C.CACHE / f"intervals_{C.DATE}.parquet")
    iv = iv[~iv.anomaly & (iv.dm < 250)].join(obs.set_index("trip_id")[["shape_id", "places"]], on="trip_id")
    iv = iv[iv.shape_id.isin(shapes)]
    print(f"{len(iv):,} intervals on {len(shapes)} shapes")

    # spread each interval's time over the bins it covers
    m0, dm, dt = iv.m.to_numpy(), iv.dm.to_numpy(), iv.dt.to_numpy()
    m1 = m0 + dm
    b0 = np.floor(m0 / BIN).astype(int)
    b1 = np.maximum(np.floor((m1 - 1e-6) / BIN).astype(int), b0)
    k = b1 - b0 + 1
    rep = np.repeat(np.arange(len(iv)), k)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
    b = b0[rep] + off
    ov = np.clip(np.minimum(m1[rep], (b + 1) * BIN) - np.maximum(m0[rep], b * BIN), 0, None)
    share = np.where(dm[rep] > 0.5, ov / np.maximum(dm[rep], 1e-9), 1.0)
    t = dt[rep] * share
    kind = np.where(~iv.stand.to_numpy(), 0, np.where(iv.zone.to_numpy() == "platform", 1, 2))[rep]
    paxf = (iv.places.to_numpy() * lf(iv.t0.to_numpy()))[rep]
    E = pd.DataFrame({"shape_id": iv.shape_id.to_numpy()[rep], "b": b, "ov": ov, "t": t, "kind": kind, "pov": ov * paxf})
    del rep, off, b, ov, share, t, kind, paxf
    E["t_move"] = np.where(E.kind == 0, E.t, 0.0)
    E["d_move"] = np.where(E.kind == 0, E.ov, 0.0)
    E["t_plat"] = np.where(E.kind == 1, E.t, 0.0)
    E["t_line"] = np.where(E.kind == 2, E.t, 0.0)
    B = E.groupby(["shape_id", "b"])[["ov", "pov", "t_move", "d_move", "t_plat", "t_line"]].sum().reset_index()
    del E
    print(f"{len(B):,} shape x bin rows")

    sig = load_signals()
    SWP = switch_positions(load_switches(), geoms, list(B.shape_id.unique()))
    rep_trip = obs.groupby("shape_id").trip_id.first()
    out = []
    for sid, g in B.groupby("shape_id"):
        L = geoms[sid]
        stops = st[st.trip_id == rep_trip[sid]]
        sm = stops.m.to_numpy()
        hs = ns[ns.shape_id == sid].sort_values("idx")
        swm, swk = SWP[sid]
        v, vcurve = ideal_edges(L, hs.heading.to_numpy(), sm, swm)
        nb = len(v) - 1
        g = g[(g.b >= 0) & (g.b < nb)].set_index("b").reindex(range(nb))
        g["shape_id"] = sid
        g["t_ideal"] = bin_times(v)
        g["v_ideal"] = (v[:-1] + v[1:]) / 2 * 3.6
        g["curve"] = np.minimum(vcurve[:-1], vcurve[1:]) * 3.6 < C.IDEAL_VMAX_KMH - 1
        z = sw_edges(nb + 1, swm)
        g["sw_zone"] = z[:-1] & z[1:]
        nodes = np.full(nb, "", dtype=object)
        for m, k in zip(swm, swk):
            nodes[min(int(m // BIN), nb - 1)] = "x" if k == "railway_crossing" or nodes[min(int(m // BIN), nb - 1)] == "x" else "s"
        g["sw_node"] = nodes
        g["runs"] = g.ov.fillna(0) / BIN
        g["paxf"] = g.pov / g.ov
        ok = g.d_move > 2 * BIN
        g["t_move_run"] = np.where(ok, BIN * g.t_move / g.d_move.where(ok), np.nan)
        g["t_plat_run"] = g.t_plat / g.runs.where(g.runs > 0)
        g["t_line_run"] = g.t_line / g.runs.where(g.runs > 0)
        c = (np.arange(nb) + 0.5) * BIN
        dstop = np.min(np.abs(c[:, None] - sm[None, :]), axis=1)
        g["stop_zone"] = dstop <= C.STOP_ZONE_M
        g["terminus"] = (c < sm[0] + C.TERMINUS_M) | (c > sm[-1] - C.TERMINUS_M)
        near = sig[shapely.distance(L, sig) <= 18]
        sigm = np.sort(shapely.line_locate_point(L, near)) if len(near) else np.array([])
        if len(sigm):
            j = np.searchsorted(sigm, c)
            ahead = np.where(j < len(sigm), sigm[np.minimum(j, len(sigm) - 1)] - c, np.inf)
            g["sig_ahead"] = ahead <= SIG_AHEAD_M
        else:
            g["sig_ahead"] = False
        g["excess"] = g.t_move_run - g.t_ideal
        g["slow_s"] = np.where(~g.stop_zone & ~g.terminus, g.excess, 0.0)
        g["stopz_s"] = np.where(g.stop_zone & ~g.terminus, g.excess, 0.0)
        idx = np.clip(np.arange(nb), 0, len(hs) - 1)
        g["x"], g["y"], g["heading"] = hs.x.to_numpy()[idx], hs.y.to_numpy()[idx], hs.heading.to_numpy()[idx]
        g["street"] = hs.street.to_numpy()[idx]
        out.append(g.reset_index())
    R = pd.concat(out, ignore_index=True)
    R["route_id"] = R.shape_id.map(obs.groupby("shape_id").route_id.first())
    R.to_parquet(C.CACHE / f"slowrun_bins_{C.DATE}.parquet")
    return R


# ============================================================================== network ranking
def rank(R):
    q = R[~R.stop_zone & ~R.terminus & R.t_move_run.notna() & (R.runs > 0)].copy()
    q["cx"], q["cy"] = np.floor(q.x / CELL).astype(int), np.floor(q.y / CELL).astype(int)
    q["hs"] = np.floor(((q.heading + 22.5) % 360) / 45).astype(int)
    # per (shape, cell): s per tram summed over its bins, trams = mean runs
    q["mv_tt"] = q.t_move_run * q.runs
    q["id_tt"] = q.t_ideal * q.runs
    q["d_tt"] = BIN * q.runs
    sc = q.groupby(["shape_id", "cx", "cy", "hs"]).agg(
        runs=("runs", "mean"), slow=("slow_s", "sum"), paxf=("paxf", "mean"), mv=("mv_tt", "sum"), idl=("id_tt", "sum"), d=("d_tt", "sum"),
        sig=("sig_ahead", "any"), curve=("curve", "any"), sw=("sw_zone", "any"), street=("street", "first"), route=("route_id", "first"))
    sc["lost_ts"] = sc.slow * sc.runs
    sc["lost_ps"] = sc.lost_ts * sc.paxf
    cell = sc.reset_index().groupby(["cx", "cy", "hs"]).agg(
        trams=("runs", "sum"), lost_ts=("lost_ts", "sum"), lost_ps=("lost_ps", "sum"), mv=("mv", "sum"), idl=("idl", "sum"), d=("d", "sum"),
        sig=("sig", "any"), curve=("curve", "any"), sw=("sw", "any"), street=("street", lambda v: v.mode().iat[0] if v.notna().any() else ""),
        lines=("route", lambda v: sorted(set(v), key=lambda x: (len(x), x))))
    cell["s_tram"] = cell.lost_ts / cell.trams
    cell["ratio"] = cell.idl / cell.mv                       # moving speed / ideal speed
    slow = cell[(cell.trams >= 60) & (cell.ratio < SLOW_FRAC) & (cell.s_tram >= SLOW_MIN_S)].reset_index()
    print(f"{len(slow)} slow 20 m cells")
    lab = DBSCAN(eps=CELL * 1.5, min_samples=1).fit_predict(np.column_stack([slow.cx * CELL, slow.cy * CELL, slow.hs * 1e6]))
    slow["grp"] = lab
    rows = []
    for gid, g in slow.groupby("grp"):
        if (g.d / g.trams).sum() < 60:
            continue
        hd = np.radians(g.hs.iat[0] * 45)
        order = np.argsort(g.cx * np.sin(hd) + g.cy * np.cos(hd))
        pts = [[(g.cx.iat[i] + .5) * CELL, (g.cy.iat[i] + .5) * CELL] for i in order]
        lines = sorted(set(sum(g.lines, [])), key=lambda x: (len(x), x))
        cause = ("przed światłami" if g.sig.mean() >= .5 else "rozjazdy" if g.sw.mean() >= .5 else
                 "łuk" if g.curve.mean() >= .5 else "prosty odcinek")
        rows.append({"street": short(g.street.mode().iat[0]) if g.street.astype(bool).any() else "?", "dir": COMPASS[g.hs.iat[0]],
                     "len_m": int(round((g.d / g.trams).sum(), -1)), "trams": int(g.trams.median()), "lines": " ".join(lines),
                     "kmh": round(g.d.sum() / g.mv.sum() * 3.6, 1),
                     "kmh_ideal": round(g.d.sum() / g.idl.sum() * 3.6, 1),
                     "s_per_tram": round(g.s_tram.sum(), 1), "tram_h": round(g.lost_ts.sum() / 3600, 2),
                     "pax_h": round(g.lost_ps.sum() / 3600, 0), "cause": cause,
                     "x": round(np.mean([p[0] for p in pts])), "y": round(np.mean([p[1] for p in pts])), "path": pts})
    S = pd.DataFrame(rows).sort_values("tram_h", ascending=False).reset_index(drop=True)
    S.drop(columns="path").to_csv(C.OUT / f"slow_running_{C.DATE}.csv", index=False)
    return S, cell


# ============================================================================== figures
def fmt_mmss(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def fig_map(S, R, D, water):
    tot = R[~R.terminus & (R.runs > 0)]
    slow_h = (tot.slow_s.clip(lower=0) * tot.runs).sum() / 3600
    line_h = (tot.t_line_run.fillna(0) * tot.runs).sum() / 3600
    fig = plt.figure(figsize=(8, 10))
    P.header(fig, "Gdzie tramwaje jadą wolno",
             f"Czas jazdy wolniejszej niż możliwa (bez postojów): ok. {P.pl_num(slow_h)} tramwajogodzin dziennie\n"
             f"poza otoczeniem przystanków (dla porównania: stanie na światłach i w korkach {P.pl_num(line_h)} h).\n"
             f"Wzorzec: {C.IDEAL_VMAX_KMH} km/h, ruszanie i hamowanie {C.IDEAL_ACC} m/s², łuki wg promienia toru,\n"
             f"rozjazdy i krzyżaki {SW_KMH} km/h (od {SW_BEFORE_M} m przed do {SW_AFTER_M} m za).", y=0.965)
    ax = fig.add_axes([0.02, 0.37, 0.96, 0.40])
    ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")
    top = S.head(15)
    vx0, vx1 = top.x.min() - 1500, top.x.max() + 1500
    vy0, vy1 = top.y.min() - 1100, top.y.max() + 1100
    if len(water):
        water.plot(ax=ax, color=P.WATER, linewidth=0, zorder=1)
    P.draw_net(ax, D, lw=1.4)
    norm = Normalize(0, 30)
    for r in S.head(60).iloc[::-1].itertuples():
        pth = np.array(r.path)
        w = 1.2 + 2.2 * np.sqrt(r.tram_h)
        ax.plot(pth[:, 0], pth[:, 1], color=P.RAMP(norm(r.s_per_tram)), lw=w, solid_capstyle="butt", zorder=4)
    used = []
    for i, r in top.iterrows():
        dx = 380 if any(np.hypot(r.x - ux, r.y - uy) < 650 for ux, uy in used) else -380
        used.append((r.x, r.y))
        ax.annotate(str(i + 1), (r.x, r.y), xytext=(r.x + dx, r.y + 340), fontsize=9, fontweight=700, color="white", ha="center",
                    va="center", bbox=dict(boxstyle="circle,pad=0.25", fc=P.INK, ec="none"),
                    arrowprops=dict(arrowstyle="-", color=P.INK, lw=0.6), zorder=8)
    ax.set_xlim(vx0, vx1); ax.set_ylim(vy0, vy1)
    ax.plot([vx1 - 1200, vx1 - 200], [vy0 + 250, vy0 + 250], color=P.INK2, lw=1.5, zorder=9)
    ax.text(vx1 - 700, vy0 + 330, "1 km", fontsize=8, ha="center", color=P.INK2, zorder=9)
    P.colorbar(fig, [0.06, 0.785, 0.3, 0.010], norm, "Strata na tramwaj, s", [0, 10, 20, 30])
    fig.text(0.42, 0.78, "grubość = tramwajogodziny dziennie", fontsize=8.5, color=P.INK2)
    # table
    y0 = 0.36
    hdr = [("", 0.06), ("Odcinek", 0.085), ("Linie", 0.40), ("Dł.", 0.555), ("Jazda / wzorzec", 0.615), ("s / tramw.", 0.765), ("h / dzień", 0.855)]
    for t, x in hdr:
        fig.text(x, y0, t, fontsize=8.2, color=P.MUTED, fontweight=600)
    for i, r in top.iterrows():
        yy = y0 - 0.019 * (i + 1)
        lines = r.lines if len(r.lines) <= 16 else r.lines[:15].rsplit(" ", 1)[0] + " …"
        cells = [(f"{i + 1}.", 0.06), (f"{r.street} {P.ARW[r['dir']]}", 0.085), (lines, 0.40), (f"{r.len_m} m", 0.555),
                 (f"{r.kmh:.0f} / {r.kmh_ideal:.0f} km/h", 0.615), (f"{r.s_per_tram:.0f}", 0.765), (P.pl_num(r.tram_h, 1), 0.855)]
        for t, x in cells:
            fig.text(x, yy, t, fontsize=8.4, color=P.INK)
        fig.text(0.92, yy, {"przed światłami": "●", "rozjazdy": "◆", "łuk": "◐", "prosty odcinek": "○"}[r.cause], fontsize=8.4, color=P.INK2)
    fig.text(0.06, y0 - 0.019 * 16 - 0.006,
             "● przed światłami (dojazd do czerwonego)   ◆ rozjazdy (poniżej 15 km/h)   ◐ łuk   "
             "○ prosty odcinek (ograniczenie, stan torów, ruch)", fontsize=7.6, color=P.INK2)
    P.footer(fig)
    P.save(fig, "10_wolna_jazda.png")


def pick_shape(R, obs, st, line, a, b):
    best = None
    for sid in obs[obs.route_id == line].shape_id.value_counts().index:
        t = obs[obs.shape_id == sid].trip_id.iat[0]
        s = st[st.trip_id == t]
        ia, ib = np.flatnonzero(s.stop_name == a), np.flatnonzero(s.stop_name == b)
        if len(ia) and len(ib) and ib[-1] > ia[0]:
            best = (sid, s.m.iat[ia[0]], s.m.iat[ib[-1]], s)
            break
    return best


def run_curves(iv_sid, lo, hi):
    grid = np.arange(lo, hi + 1, 25.0)
    out = []
    for _, q in iv_sid.groupby("trip_id"):
        q = q.sort_values("t0")
        if q.m.iat[0] > lo + 30 or (q.m + q.dm).iat[-1] < hi - 30:
            continue
        m = np.maximum.accumulate(np.r_[q.m.to_numpy(), (q.m + q.dm).iat[-1]])
        t = np.r_[q.t0.to_numpy(), q.t0.iat[-1] + q.dt.iat[-1]]
        tt = np.interp(grid, m, t)
        v = 50 / np.maximum(tt[2:] - tt[:-2], 0.5) * 3.6
        out.append((grid[1:-1], np.minimum(v, 75)))
    return out


def stretches_along(g, thr=0.12, col="slow_s", min_len=5):
    s = pd.Series(g[col].to_numpy()).rolling(5, center=True, min_periods=1).mean().to_numpy()
    on = s > thr
    res = []
    for k in np.split(np.arange(len(on)), np.flatnonzero(np.diff(on.astype(int)) != 0) + 1):
        if on[k[0]] and len(k) >= min_len:
            res.append((k[0], k[-1], g[col].to_numpy()[k].sum()))
    return sorted(res, key=lambda r: -r[2])


_NS = None


def nearside_baseline():
    """{stop_id: share of the platform dwell that is waiting for green} for near-side posts (near_side.py output):
    hidden_s / (baseline median + hidden_s). Applied as a share because the 10 s GPS pooling sees only ~60-75 % of the
    per-stop dwell near_side.py measures, so subtracting its baseline in seconds would hide most of the wait."""
    global _NS
    if _NS is None:
        f = C.OUT / f"nearside_{C.DATE}.csv"
        if f.exists():
            N = pd.read_csv(f, dtype={"stop_id": str}).groupby("stop_id")[["hidden_s", "b_p50"]].mean()
            _NS = (N.hidden_s / (N.b_p50 + N.hidden_s)).clip(0, 1).to_dict()
        else:
            _NS = {}
    return _NS


def fig_profile(R, iv, obs, st, title, line, a, b, fname):
    pk = pick_shape(R, obs, st, line, a, b)
    if pk is None:
        print("   no shape for", title, line, a, b)
        return
    sid, lo, hi, stops = pk
    # include the full dwell at the first and last stop of the section (+-60 m)
    g = R[(R.shape_id == sid) & (R.b * BIN >= lo - 60) & (R.b * BIN < hi + 60)].sort_values("b").reset_index(drop=True)
    g = g.fillna({"t_plat_run": 0, "t_line_run": 0, "slow_s": 0, "stopz_s": 0})
    # termini: layover / holding, not delay -> no dwell, waiting or losses there. Zone = first / last TERMINUS_M of the
    # route, extended to 250 m past the last platform carrying the start terminus name (loops with 2 platforms, e.g.
    # Banacha: trams hold at the loop exit) and from 150 m before the first platform with the end terminus name.
    cb = (g.b * BIN + BIN / 2).to_numpy()
    nm = stops.stop_name.to_numpy()
    t0 = stops.m.to_numpy()[nm == nm[0]].max() + 250
    t1 = stops.m.to_numpy()[nm == nm[-1]].min() - 150
    term = g.terminus.fillna(False).astype(bool).to_numpy() | (cb < t0) | (cb > t1)
    g.loc[term, ["t_plat_run", "t_line_run", "slow_s", "stopz_s"]] = 0.0
    g["t_move_run"] = g.t_move_run.fillna(g.t_ideal)
    x = (g.b * BIN + BIN / 2 - lo) / 1000
    real_t = g.t_move_run + g.t_plat_run + g.t_line_run
    sm = lambda a_: pd.Series(np.asarray(a_, float)).rolling(5, center=True, min_periods=1).sum().to_numpy()
    v_real = 5 * BIN / sm(real_t) * 3.6
    v_move = 5 * BIN / sm(g.t_move_run) * 3.6
    v_real[:2] = v_real[-2:] = v_move[:2] = v_move[-2:] = np.nan     # rolling-window edge effects
    runs = obs[obs.shape_id == sid]
    hd = runs.trip_headsign.mode().iat[0]
    # platform dwell at near-side stops: the part above a normal stop there is waiting for green -> counted as lights
    sp = stops[(stops.m >= lo - 1) & (stops.m <= hi + 1)].sort_values("m")
    stop_m, stop_ids = sp.m.to_numpy(), sp.stop_id.astype(str).to_numpy()
    c = (g.b * BIN + BIN / 2).to_numpy()
    dwell_ok = g.t_plat_run.to_numpy(float).copy()
    wait_pl = np.zeros(len(g))
    plat_waits = []
    for m, sid_ in zip(stop_m, stop_ids):
        if sid_ in nearside_baseline():
            k = np.flatnonzero(np.abs(c - m) <= 60)
            d = dwell_ok[k].sum()
            w = d * nearside_baseline()[sid_]
            if d > 0 and w > 0:
                wait_pl[k] = dwell_ok[k] * w / d
                dwell_ok[k] -= wait_pl[k]
                plat_waits.append((m, w))
    fig = plt.figure(figsize=(10 * max(1.0, (hi - lo) / 4500), 8))     # long sections wider (Wilanów 7.2 km -> 1.6x)
    fig.text(0.07, 0.972, title, fontsize=22, fontweight=800, family=P.HEAD, va="top", color=P.INK)
    fig.text(0.07, 0.918, f"{a} → {b}", fontsize=15, fontweight=700, family=P.HEAD, va="top", color=P.INK2)
    fig.text(0.07, 0.882, f"Linia {line} (kier. {hd}) · {len(runs)} przejazdów, wtorek 24.11.2026 · średni przejazd "
             f"{fmt_mmss(real_t.sum())}, wzorcowy {fmt_mmss(g.t_ideal.sum())}",
             fontsize=10.5, color=P.INK2, va="top")
    ax = fig.add_axes([0.07, 0.43, 0.88, 0.33])
    for xs, v in run_curves(iv[iv.trip_id.isin(runs.trip_id)], lo, hi)[::4]:
        ax.plot((xs - lo) / 1000, v, color=P.INK2, lw=0.5, alpha=0.12, zorder=2)
    ax.plot(x, g.v_ideal, color=C_IDEAL, lw=1.8, ls=(0, (4, 2)), zorder=4, label="wzorzec: tylko przystanki, bez świateł")
    ax.plot(x, v_move, color=C_SLOW, lw=1.1, alpha=.9, zorder=4, label="średnia prędkość jazdy (bez postojów)")
    ax.plot(x, v_real, color=P.INK, lw=2.2, zorder=5, label="średni przejazd (z postojami)")
    ax.fill_between(x, v_move, g.v_ideal, where=(g.slow_s > 0.05) & (v_move < g.v_ideal), color=C_SLOW, alpha=.18, lw=0, zorder=3)
    ymax = 70
    lab = stops[(stops.m >= lo - 1) & (stops.m <= hi + 1)].drop_duplicates("stop_name").reset_index(drop=True)
    span = (hi - lo) / 1000
    for i, r in enumerate(lab.itertuples()):
        xs = (r.m - lo) / 1000
        if i < len(lab) - 1 and (lab.m.iat[-1] - r.m) / 1000 < 0.06 * span and i > 0:
            ax.axvline(xs, color=P.RULE, lw=0.8, zorder=1)      # too close to the end label -> line only
            continue
        ax.axvline(xs, color=P.RULE, lw=0.8, zorder=1)
        end = xs > 0.93 * (hi - lo) / 1000
        ax.text(xs, ymax + 1, r.stop_name, rotation=35, fontsize=7.5, color=P.INK2, ha="right" if end else "left", va="bottom",
                rotation_mode="anchor" if end else "default")
    for s0, s1, lost in stretches_along(g)[:3]:
        k = s0 + np.argmin(v_move[s0:s1 + 1])
        xc = (x[s0] + x[s1]) / 2
        ax.annotate(f"−{lost:.0f} s", (xc, (v_move[k] + g.v_ideal.iat[k]) / 2), xytext=(xc, 56), fontsize=9.5, fontweight=700,
                    color=C_SLOW, ha="center", va="bottom", arrowprops=dict(arrowstyle="-", color=C_SLOW, lw=0.7), zorder=6,
                    path_effects=[pe.withStroke(linewidth=3.5, foreground=P.BG)])
    # switch / crossing zones: 15 km/h hard limit
    zz = g.sw_zone.fillna(False).to_numpy(bool)
    for k in np.split(np.arange(len(zz)), np.flatnonzero(np.diff(zz.astype(int)) != 0) + 1):
        if zz[k[0]]:
            ax.axvspan(x.iat[k[0]] - BIN / 2000, x.iat[k[-1]] + BIN / 2000, ymax=SW_KMH / ymax, color=C_SW, alpha=.13, lw=0, zorder=1)
    for kind, mk, col in (("s", "^", C_SW), ("x", "X", C_X)):
        q = g.sw_node == kind
        ax.plot(x[q], np.full(q.sum(), 2.2), ls="none", marker=mk, ms=5.5, mfc=col, mec=P.INK, mew=0.5, zorder=6)
    # waiting at lights (time, not visible as distance): standing on the track + red time at near-side platforms,
    # merged when < 150 m apart, labelled where it piles up
    ev = [(c[s0 + int(np.argmax(g.t_line_run.to_numpy()[s0:s1 + 1]))], st_s)
          for s0, s1, st_s in stretches_along(g, 0.12, "t_line_run", 1)] + plat_waits
    ev.sort()
    merged = []
    for m, w in ev:
        if merged and m - merged[-1][2] < 150:
            pm, pw, _ = merged[-1]
            merged[-1] = (pm if pw >= w else m, pw + w, m)
        else:
            merged.append((m, w, m))
    last, lvl = -1e9, 0
    for m, w, _ in merged:
        if w < 3:
            continue
        xc = (m - lo) / 1000
        lvl = (lvl + 1) % 3 if xc - last < 0.075 * (hi - lo) / 1000 else 0     # stagger labels that would overlap
        last = xc
        ax.annotate(f"czeka {w:.0f} s", (xc, 7), xytext=(xc, 18 + 8 * lvl), fontsize=8.5, fontweight=700, color=C_SIG, ha="center",
                    va="bottom", arrowprops=dict(arrowstyle="-|>", color=C_SIG, lw=0.8, mutation_scale=7), zorder=7,
                    path_effects=[pe.withStroke(linewidth=3.5, foreground=P.BG)])
    ax.set_ylim(0, ymax); ax.set_xlim(x.iat[0], x.iat[-1])
    ax.set_ylabel("km/h"); ax.grid(axis="y", color=P.RULE, lw=0.6)
    ax.tick_params(labelbottom=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h_, l_ = ax.get_legend_handles_labels()
    h_ += [Patch(color=C_SW, alpha=.25, lw=0), Line2D([], [], ls="none", marker="^", ms=5.5, mfc=C_SW, mec=P.INK, mew=.5),
           Line2D([], [], ls="none", marker="X", ms=5.5, mfc=C_X, mec=P.INK, mew=.5),
           Line2D([], [], ls="none", marker="$\\downarrow$", ms=7, color=C_SIG)]
    l_ += [f"limit {SW_KMH} km/h ({SW_BEFORE_M} m przed – {SW_AFTER_M} m za)", "rozjazd", "krzyżak", "czeka: na czerwonym (tor + przystanek)"]
    ax.legend(h_, l_, loc="upper left", fontsize=8, frameon=False, ncol=4, bbox_to_anchor=(0, -0.01))
    # time lost vs ideal, stop to stop: a section = from just before one stop (incl. its dwell and the red light right
    # after it) to just before the next; the last, narrow bar = the final stop of the section
    ax2 = fig.add_axes([0.07, 0.165, 0.88, 0.20])
    edges = np.r_[lo - 60, stop_m[1:] - 60, hi + 61]
    sec = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, len(edges) - 2)
    cols = {"dwell": dwell_ok, "stopz": g.stopz_s.to_numpy(float), "sig": g.t_line_run.to_numpy(float) + wait_pl,
            "slow": g.slow_s.to_numpy(float)}
    T_ = pd.DataFrame({k: np.bincount(sec, v, len(edges) - 1) for k, v in cols.items()}).clip(lower=0)
    parts = [("dwell", "zwykły postój na przystanku", C_DWELL), ("stopz", "hamowanie i ruszanie", C_STOPZ),
             ("sig", "czekanie na zielone (tor + przystanek)", C_SIG), ("slow", "wolna jazda", C_SLOW)]
    x0, x1 = (edges[:-1] - lo) / 1000, (edges[1:] - lo) / 1000
    gap = 0.012 * (x1[-1] - x0[0])
    base = np.zeros(len(T_))
    for k, lab, col in parts:
        ax2.bar(x0 + gap / 2, T_[k], width=(x1 - x0) - gap, bottom=base, align="edge", color=col, lw=0,
                label=f"{lab}: {fmt_mmss(T_[k].sum())}")
        base += T_[k].to_numpy()
    lost = T_[["stopz", "sig", "slow"]].sum(axis=1).to_numpy()
    for xa, xb, h, l_ in zip(x0, x1, base, lost):
        if l_ >= 3:
            ax2.text((xa + xb) / 2, h + base.max() * 0.03, f"+{l_:.0f} s", ha="center", va="bottom", fontsize=8.5,
                     fontweight=700, color=P.INK)
    ax2.set_xlim(x.iat[0], x.iat[-1]); ax2.set_ylim(0, max(base.max() * 1.4, 20))
    ax2.set_ylabel("s na tramwaj vs wzorzec"); ax2.set_xlabel("km od przystanku " + a)
    ax2.grid(axis="y", color=P.RULE, lw=0.6); ax2.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax2.spines[s_].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0, 1.08))
    fig.text(0.07, 0.012, "Szare linie: pojedyncze przejazdy (co czwarty). Czarna linia liczy też postoje (prędkość = odcinek / cały czas na nim), "
             "a „czeka” podaje czas na czerwonym.\nDolny wykres: o ile dłużej niż wzorzec jedzie średni tramwaj od przystanku do "
             "przystanku (pasek = postój na przystanku i światła tuż za nim + jazda do następnego; „+N s” = strata bez zwykłego postoju).\nWszystkie czasy to średnie na tramwaj (także te, które "
             "trafiły na zielone). Pętle i postój na nich pominięte; wzorzec staje tylko na przystankach.\n" + P.FOOT.split("\n")[0], fontsize=7.4, color=P.MUTED, va="bottom",
             linespacing=1.4)
    P.save(fig, fname)


def main():
    R = build()
    S, cell = rank(R)
    pd.set_option("display.width", 220)
    print(S.head(25).drop(columns="path").to_string())
    tot = R[~R.terminus & (R.runs > 0)]
    for col in ("t_plat_run", "t_line_run", "stopz_s", "slow_s"):
        print(f"{col:12s} {(tot[col].fillna(0) * tot.runs).sum() / 3600:7.0f} tram-h (signed)")
    print(f"slow_s>0     {(tot.slow_s.clip(lower=0) * tot.runs).sum() / 3600:7.0f} tram-h")

    D = json.loads((C.OUT / f"corridors_{C.DATE}.json").read_text(encoding="utf-8"))
    allp = np.concatenate([np.array(l) for l in D["net"]])
    water = P.context_layers((*allp.min(0), *allp.max(0)))
    print("writing", P.OUT)
    fig_map(S, R, D, water)

    trips, st, shp = T.load_gtfs()
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    iv = pd.read_parquet(C.CACHE / f"intervals_{C.DATE}.parquet", columns=["trip_id", "t0", "dt", "m", "dm", "anomaly"])
    iv = iv[~iv.anomaly]
    for old in P.OUT.glob("11_profil_*.png"):
        old.unlink()
    for title, line, a, b in SECTIONS:
        fig_profile(R, iv, obs, st, title, line, a, b, f"11_profil_{P.slug(title)}_{P.slug(a)}_{P.slug(b)}.png")
    # around the worst stretches: busiest line, nearest stops ~1.2 km either side
    done = 0
    for r in S.itertuples():
        if done >= AUTO_PROFILES:
            break
        sub = R[(np.hypot(R.x - r.x, R.y - r.y) < 30)]
        if sub.empty:
            continue
        hdg = r.dir
        sub = sub[sub.heading.map(lambda h: COMPASS[int(((h + 22.5) % 360) // 45)]) == hdg]
        if sub.empty:
            continue
        sid = sub.loc[sub.runs.idxmax(), "shape_id"]
        mc = sub[sub.shape_id == sid].b.mean() * BIN
        t = obs[obs.shape_id == sid].trip_id.iat[0]
        s = st[st.trip_id == t].reset_index(drop=True)
        ia = s.index[s.m <= mc - 1200]
        ib = s.index[s.m >= mc + 1200]
        a = s.stop_name.iat[ia[-1] if len(ia) else 0]
        b = s.stop_name.iat[ib[0] if len(ib) else len(s) - 1]
        line = obs[obs.shape_id == sid].route_id.iat[0]
        done += 1
        fig_profile(R, iv, obs, st, f"Wolny odcinek nr {r.Index + 1} ({r.street})", line, a, b,
                    f"11_profil_wolny_{r.Index + 1:02d}_{P.slug(r.street)}.png")


if __name__ == "__main__":
    main()
