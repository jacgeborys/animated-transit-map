"""
Race of two average trams (live GPS) over 3.5 km towards the centre: Grójecka vs Sobieskiego (real tracks on the city map, same scale).
Every wait before the lights leaves a red clot on the track, area = seconds; platform dwell = white dot.
    TA_DATE=20261209 py -3.11 tram_race.py [--stills] [--look frame|shade|outline|plain] [--start]
    -> _output/tram/anim/wyscig_<date>_<look>.mp4 / wyscig_still_<date>_<look>.png
Each tram is the AVERAGE of all trips in the window (--hours, default 7-9): mean moving time + mean wait at every place.
"""
import argparse, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot as plt
import bus_anim as BA
from signals import light_nodes
import ta_config as C
from social_style import bahnschrift

FFMPEG = r"C:\ffmpeg\bin\ffmpeg.exe"
L = 3500                                  # m raced
# street, reference shape, finish stop (the section starts L metres before it); the other shapes are aligned by nearest point
LANES = [("Grójecka", "0:23", "Pl. Zawiszy"), ("Sobieskiego", "0:161", "Spacerowa")]   # finish = ARRIVAL at this stop
START_TOL = 12                            # m: trips of other lines count when they pass this close to the start point
LIGHT_STOPS = {}                          # stop -> normal dwell, s: longer dwell = waiting for lights that near_side.py leaves out
CREEP_KMH, CREEP_MS = 10, 15 / 3.6        # platform interval slower than this contains a stop; rolling speed in it
SPEED, FPS, HOLD_S = 30, 30, 4            # 30 s of real time per second of video
BG, INK, INK2, RED, TRACK = "#cfcdc7", "#15171c", "#4c4f55", "#b3121d", "#f7f5f0"
K = 13                                    # clot area, pt^2 per second
Y0, Y1 = 0.150, 0.800                     # start / finish of the tracks (figure)
XL = (0.27, 0.73)
MAP_Y = (0.115, 0.838)                      # city map under each track (figure), rotated so that the street runs vertically
GAP = 0.006                               # half of the gap between the two maps
RED_S, AMBER_S, GREEN_S, FADE_S = 0.7, 0.5, 0.5, 0.35      # --start: traffic light, seconds of VIDEO (green = trams go)
LOOKS = ("frame", "shade", "outline", "plain")   # flat map + frame / soft shadows / thin contours / flat, no frame


HEAD = bahnschrift()
plt.rcParams["font.family"] = HEAD


def signal_clusters(g):
    """Positions (m along the reference shape) of the OSM signals on the track: [first node, last node], gaps <= 60 m merged."""
    from pyproj import Transformer
    e = light_nodes()
    X, Y = Transformer.from_crs(4326, C.CRS, always_xy=True).transform([q["lon"] for q in e], [q["lat"] for q in e])
    x, y, m = g.x.to_numpy(), g.y.to_numpy(), g.m.to_numpy()
    pos = sorted(m[d.argmin()] for d in (np.hypot(x - a, y - b) for a, b in zip(X, Y)) if d.min() < 18)
    out = []
    for v in pos:
        if out and v - out[-1][1] <= 60:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def load(hours):
    """The AVERAGE tram of each street: mean moving time per 10 m + mean wait at every stop and every set of lights, over
    all trips of the section starting within `hours`. Its total time = the mean of the trips."""
    c, D = C.CACHE, C.DATE
    ns = pd.read_parquet(c / f"net_samples_{D}.parquet")
    ob = pd.read_parquet(c / f"trips_obs_{D}.parquet", columns=["trip_id", "shape_id", "route_id"])
    iv = pd.read_parquet(c / f"intervals_{D}.parquet").merge(ob, on="trip_id")
    nr = pd.read_parquet(c / f"nearside_runs_{D}.parquet")
    pa = pd.read_parquet(c / f"passages_{D}.parquet", columns=["trip_id", "stop_name", "stop_sequence", "m"])
    mv = pd.read_csv(C.OUT / f"movements_{D}.csv").drop_duplicates("j").set_index("j")
    # standing seconds: all of a stand-still (< 5 km/h) + at platforms the standing part of a creeping interval (a short stop
    # split between two 10-15 s GPS gaps reads as 6-7 km/h: Kostrzewskiego "without a stop")
    iv["sd"] = np.where(iv.stand, iv.dt, np.where((iv.zone == "platform") & (iv.kmh < CREEP_KMH),
                                                  (iv.dt - iv.dm / CREEP_MS).clip(lower=0), 0.0))
    grid = np.arange(0, L + 1, 10.0)
    out = []
    for street, ref, last in LANES:
        g = ns[ns.shape_id == ref].sort_values("m")
        ref_t = pa[pa.trip_id.isin(ob[ob.shape_id == ref].trip_id)]
        m_ref = float(ref_t[ref_t.stop_name == last].m.iloc[0]) - L
        p0, p1 = (g.loc[(g.m - v).abs().idxmin(), ["x", "y"]].to_numpy(float) for v in (m_ref, m_ref + L))
        lights = [(a - m_ref, b - m_ref) for a, b in signal_clusters(g)]
        off = {}
        for s, q in ns[ns.shape_id.isin(iv.shape_id.unique())].groupby("shape_id"):
            d0, d1 = (np.hypot(q.x - p[0], q.y - p[1]).to_numpy() for p in (p0, p1))
            m = q.m.to_numpy()
            if d0.min() < START_TOL and d1.min() < 12 and abs(m[d1.argmin()] - m[d0.argmin()] - L) < 40:
                off[s] = m[d0.argmin()]
        stops = [(n, m - m_ref) for n, m in ref_t.drop_duplicates(["stop_name", "stop_sequence"])[["stop_name", "m"]].to_numpy()
                 if 0 < m - m_ref < L + 1]
        stops.sort(key=lambda q: q[1]); assert stops[-1][0] == last, stops
        sm = np.array([q[1] for q in stops])
        Ts, mov, waits, lines = [], [], [], []                        # waits: (kind, index, seconds, s x position)
        hid = np.zeros(len(stops))
        for t, q in iv[iv.shape_id.isin(off)].groupby("trip_id"):
            q = q.sort_values("t0"); o = off[q.shape_id.iloc[0]]
            ts = np.r_[q.t0.to_numpy(), q.t0.iloc[-1] + q.dt.iloc[-1]].astype(float)
            ms = np.maximum.accumulate(np.r_[(q.m - q.dm / 2).to_numpy(), q.m.iloc[-1] + q.dm.iloc[-1] / 2] - o)
            if ms[0] > -5 or ms[-1] < L + 5:
                continue
            ta, tb = np.interp([0, L], ms + np.arange(len(ms)) * 1e-6, ts)
            w = q[(q.t0 >= ta) & (q.t0 < tb)]
            if not hours[0] <= ta / 3600 < hours[1] or w.anomaly.any() or w.dt.max() > 40:
                continue
            sd = np.minimum(q.sd.to_numpy(), np.diff(ts))
            mc = np.r_[0, np.cumsum(np.diff(ts) - sd)]                # clock that stops while the tram stands
            mt = np.interp(grid, ms + np.arange(len(ms)) * 1e-6, mc); mt -= mt[0]
            mid = (q.m - o).to_numpy(); k = (sd > 0) & (mid >= 0) & (mid <= L)
            mov.append(mt); lines.append(q.route_id.iloc[0])
            dw = np.zeros(len(stops)); n0 = len(waits)
            for x, s, z in zip(mid[k], sd[k], q.zone.to_numpy()[k]):
                ahead = [i for i, (a, b) in enumerate(lights) if a - 150 <= x <= b]
                if z == "platform" or not ahead and np.min(np.abs(sm - x)) < 100:   # no lights ahead: the platform is
                    i = int(np.abs(sm - x).argmin())                                # really a bit further than the stop point
                    if i == len(sm) - 1:                      # dwell at the finish stop: the race ends on arrival
                        continue
                    dw[i] += s
                    waits.append(("stop", i, s, s * sm[i]))
                elif ahead:
                    waits.append(("light", ahead[0], s, s * x))
                else:
                    waits.append(("other", int(x // 100), s, s * x))
            Ts.append(mt[-1] + sum(v[2] for v in waits[n0:]))
            gs = ns[ns.shape_id == q.shape_id.iloc[0]]
            for z in nr[nr.trip_id == t].itertuples():                # part of the dwell = waiting for green (estimate)
                if z.j in mv.index:
                    x = gs.m.to_numpy()[np.hypot(gs.x - mv.x[z.j], gs.y - mv.y[z.j]).argmin()] - o
                    f = [i for i in range(len(stops)) if -30 <= x - sm[i] <= 110]
                    if f and f[-1] < len(stops) - 1:
                        hid[f[-1]] += min(max(z.hidden_s, 0), dw[f[-1]])
            for i, (nm_, _) in enumerate(stops[:-1]):
                if nm_ in LIGHT_STOPS:
                    hid[i] += max(dw[i] - LIGHT_STOPS[nm_], 0)
        n = len(Ts); W = pd.DataFrame(waits, columns=["kind", "i", "s", "sx"]).groupby(["kind", "i"]).sum()
        ev = []
        for (kind, i), v in W.iterrows():
            s = v.s / n; h = hid[i] / n if kind == "stop" else s if kind == "light" else 0
            ev.append([v.sx / v.s, s - h, h, kind])
        ev.sort()
        # the average run: mean moving time, with every mean wait inserted at its place
        M = np.mean(mov, axis=0); ts, ms, wait, k = [0.0], [0.0], 0.0, []
        for e in ev:
            tm = float(np.interp(e[0], grid, M)); f = (grid > ms[-1]) & (grid < e[0])
            ts += list(M[f] + wait) + [tm + wait, tm + wait + e[1] + e[2]]; ms += list(grid[f]) + [e[0], e[0]]
            if e[1] + e[2] >= 1.5 and e[3] != "other":        # no dots for waits that average ~0
                k.append([e[0], tm + wait, e[1], e[2], e[3]])
            wait += e[1] + e[2]
        f = grid > ms[-1]; ts += list(M[f] + wait); ms += list(grid[f])
        red, plat = sum(e[2] for e in ev), sum(e[1] for e in ev if e[3] == "stop")
        print(f"{street}: {n} trips {hours[0]}-{hours[1]} h, lines {sorted(set(lines))}; mean {np.mean(Ts):.0f} s (built {ts[-1]:.0f}), median "
              f"{np.median(Ts):.0f}, p10/p90 {np.percentile(Ts, [10, 90]).round()}; moving {M[-1]:.0f}, stops {plat:.0f}, lights "
              f"{red:.0f} (of it near-side estimate {hid.sum() / n:.0f}), other standing {ts[-1] - M[-1] - plat - red:.0f}")
        nm = {i: q[0] for i, q in enumerate(stops)}
        print("   ", " | ".join(f"{e[0]:.0f} m {min(stops, key=lambda q: abs(q[1] - e[0]))[0] if e[3] == 'stop' else e[3]} {e[1]:.0f}+{e[2]:.0f}" for e in ev))
        # map direction = the straight part (first 3.3 km): the bend at the finish would tilt the street off its bar
        pb = g.loc[(g.m - m_ref - 3300).abs().idxmin(), ["x", "y"]].to_numpy(float)
        p1 = p0 + (pb - p0) / np.hypot(*(pb - p0)) * L
        out.append(dict(street=street, T=ts[-1], ts=np.array(ts), ms=np.array(ms), ev=k, stops=stops, p0=p0, p1=p1, red=red,
                        gm=g.m.to_numpy() - m_ref, gxy=g[["x", "y"]].to_numpy(float)))
    return out


def city_map(r, i):
    """RGB image of the city under track i: water, greens, buildings and streets rotated so that the raced section is
    vertical, start and finish exactly under the ends of the track, same scale as the track (true to scale)."""
    import geopandas as gpd
    import shapely
    from matplotlib.collections import LineCollection, PolyCollection
    d = r["p1"] - r["p0"]; n = np.hypot(*d); u = d / n
    x0, x1 = (0, 0.5 - GAP) if i == 0 else (0.5 + GAP, 1)
    mx = 8 / 10 * L / (Y1 - Y0)                                      # metres per figure width
    my = L / (Y1 - Y0)
    a0, a1 = (x0 - XL[i]) * mx, (x1 - XL[i]) * mx                    # across / along the street, metres
    b0, b1 = (MAP_Y[0] - Y0) * my, (MAP_Y[1] - Y0) * my
    rot = lambda q: np.c_[(q - r["p0"]) @ [u[1], -u[0]], (q - r["p0"]) @ u]
    cor = np.array([r["p0"] + a * np.array([u[1], -u[0]]) + b * u for a in (a0, a1) for b in (b0, b1)])
    bb = tuple(gpd.GeoSeries([shapely.MultiPoint(cor).envelope.buffer(200)], crs=C.CRS).to_crs(4326).total_bounds)
    SP, look = BA._SPOT, r["look"]
    fig = plt.figure(figsize=((x1 - x0) * 8, (MAP_Y[1] - MAP_Y[0]) * 10), dpi=270, facecolor=SP["bg"])
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(a0, a1); ax.set_ylim(b0, b1)
    quad = shapely.MultiPoint(cor).convex_hull.buffer(50)

    def polys(g, col, z, amin=30, shift=(0, 0), **kw):
        g = g.to_crs(C.CRS).geometry
        g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])]
        g = g[g.intersects(quad)]
        ax.add_collection(PolyCollection([rot(np.asarray(q.exterior.coords)[:, :2]) + shift for m in g for q in getattr(m, "geoms", [m])
                                          if q.area > amin], facecolors=col, zorder=z, **{"linewidths": 0, **kw}))
    for f in BA.GREEN_LAYERS:
        polys(gpd.read_file(BA.BASEMAP / f"{f}.gpkg", bbox=bb, columns=[]), SP["green"], 1)
    w = gpd.read_file(C.OSM_ROADS.parent / "water.gpkg", bbox=bb).to_crs(C.CRS).geometry
    w = w[w.geom_type.isin(["Polygon", "MultiPolygon"]) & (w.area > 500) & w.intersects(quad)]
    if len(w):                                                       # with holes: a fort inside its moat is not water
        gpd.GeoSeries([shapely.transform(g, rot) for g in w]).plot(ax=ax, color=SP["water"], linewidth=0, zorder=2, aspect=None)
        ax.set_xlim(a0, a1); ax.set_ylim(b0, b1)
    if look in ("shade", "outline"):       # parks and water: a darker band inside their edge (atlas style)
        from matplotlib.colors import to_rgb
        from scipy.ndimage import gaussian_filter
        fig.canvas.draw(); px = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(float)
        sigma, k = (7, 0.30) if look == "shade" else (1.6, 0.55)
        ov = np.zeros((*px.shape[:2], 4))
        for key, dark in (("green", "#5f7a55"), ("water", "#3f6c8f")):
            m = (np.abs(px - np.array(to_rgb(SP[key])) * 255).max(axis=2) < 6).astype(float)
            a = m * (1 - gaussian_filter(m, sigma, mode="nearest")) * 2 * k
            ov[m > 0, :3] = to_rgb(dark); ov[..., 3] = np.maximum(ov[..., 3], np.clip(a, 0, 1))
        ax.imshow(ov, extent=(a0, a1, b0, b1), aspect="auto", zorder=2.5); ax.set_xlim(a0, a1); ax.set_ylim(b0, b1)
    bld = gpd.read_file(BA.BASEMAP / "buildings.gpkg", bbox=bb, columns=[])
    if look == "shade":                    # light from the upper left
        for d_, c_ in ((11, "#c3c1bb"), (6, "#b2b0aa")):
            polys(bld, c_, 2.8, shift=(d_, -d_))
    polys(bld, "#c6c4be" if look == "shade" else "#bfbdb7", 3,
          **(dict(linewidths=0.35, edgecolors="#9b9992") if look == "outline" else {}))
    rd = gpd.read_file(C.OSM_ROADS, bbox=bb, columns=["hierarchy"]).to_crs(C.CRS)
    h = rd.hierarchy.astype(float)
    if look == "outline":                  # casing under the main streets
        for lo, hi, lw in ((3, 4, 3.2), (0, 3, 4.0)):
            g = rd[(h > lo) & (h <= hi)].geometry
            ax.add_collection(LineCollection([rot(np.asarray(q.coords)[:, :2]) for m in g for q in getattr(m, "geoms", [m])],
                                             colors="#a9a7a0", linewidths=lw, capstyle="round", zorder=4))
    for lo, hi, lw, col in ((5, 99, 0.7, "#dedcd6"), (4, 5, 1.6, "#e2e0da"), (3, 4, 2.4, "#e6e4de"), (0, 3, 3.2, "#e9e7e2")):
        g = rd[(h > lo) & (h <= hi)].geometry
        ax.add_collection(LineCollection([rot(np.asarray(q.coords)[:, :2]) for m in g for q in getattr(m, "geoms", [m])],
                                         colors=col, linewidths=lw, capstyle="round", zorder=5))
    fig.canvas.draw()
    im = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig)
    print(f"map {r['street']}: {len(rd)} road pieces, hierarchy {h.value_counts().sort_index().to_dict()}")
    return im, (x0, x1, *MAP_Y)             # image, extent


mmss = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"


def slots(fig, ax, tpl, x, y, right, kw):
    """Text whose digits sit in FIXED cells as wide as the widest digit, so nothing moves while it counts. tpl = its
    longest form with 0 for every digit. Letters before the first digit are one static piece. Returns set(text)."""
    rr = fig.canvas.get_renderer()

    def w(s):
        q = ax.text(0, 0, s, **kw); e = q.get_window_extent(rr).width / fig.bbox.width; q.remove(); return e
    k = tpl.index("0"); head, tail = tpl[:k], tpl[k:]
    dw = max(w(d) for d in "0123456789")
    ws = [dw if c == "0" else w(c) for c in tail]
    hw = w(head.rstrip()) + 0.5 * dw if head else 0
    x0 = x - hw - sum(ws) if right else x
    if head:
        hd = ax.text(x0, y, head.rstrip(), ha="left", **{**kw, "va": "baseline"})
    arts, u = ([hd] if head else []), x0 + hw
    for c in ws:
        arts.append(ax.text(u + c / 2, y, "", ha="center", **{**kw, "va": "baseline"})); u += c
    q = ax.text(0, y, "0", **kw); bb = q.get_window_extent(rr); q.remove()      # baseline that centres the digits on y
    q = ax.text(0, y, "0", **{**kw, "va": "baseline"}); b2 = q.get_window_extent(rr); q.remove()
    for a_ in arts:
        a_.set_y(y + (bb.y0 - b2.y0) / fig.bbox.height)

    if head:
        arts = arts[1:]

    def put(s):
        s = s[k:]; assert len(s) == len(arts), s
        for a_, c in zip(arts, s):
            a_.set_text(c)
    put.arts = arts
    return put


def traffic_light(ax, on=True):
    """Start light in the middle of the page -> its artists, signal(seconds of video since green)."""
    from matplotlib.patches import FancyBboxPatch
    ly = (0.568, 0.490, 0.412)
    box = ax.add_patch(FancyBboxPatch((0.4625, 0.386), 0.075, 0.208, boxstyle="round,pad=0.02", mutation_aspect=0.8, fc="#1b1d22",
                                      ec="#ffffff", lw=2, zorder=20))
    glow, lamp = ([ax.scatter([0.5], [y], s=q, c="#3a3d44", linewidths=0, zorder=z) for y in ly] for q, z in ((3000, 21), (1900, 22)))
    light = [box, *glow, *lamp]

    def signal(v):
        """v = seconds of video since green; negative = red, then red + amber (Polish sequence)."""
        op = float(np.clip(1 - (v - GREEN_S) / FADE_S, 0, 1)) if on else 0
        lit = (v < 0, -AMBER_S <= v < 0, v >= 0)
        for a_, b_, y_, c in zip(glow, lamp, lit, ("#f0222f", "#ffb020", "#35c763")):
            a_.set_facecolor(c); a_.set_alpha(0.28 * op if y_ else 0)
            b_.set_facecolor(c if y_ else "#3a3d44"); b_.set_alpha(op)
        box.set_alpha(op)
    return light, signal


def figure(lanes):
    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(color=INK, va="center", zorder=9), **k})
    T(0.05, 0.980, "Wyścig tramwajów:\n3,5 km w stronę centrum", fontsize=26, fontweight=800, family=HEAD, va="top", linespacing=1.05)
    T(0.95, 0.975, lanes[0]["label"], fontsize=11, color=INK2, ha="right", va="top")
    halo = dict(path_effects=[matplotlib.patheffects.withStroke(linewidth=2.8, foreground="#d6d4ce")])
    for i, r in enumerate(lanes):
        im, ext = r["map"]
        ax.imshow(im, extent=ext, aspect="auto", zorder=0.5, interpolation="antialiased")
        if r["look"] != "plain":           # frame: the two maps read as separate
            xa, xb = (-0.02, ext[1]) if i == 0 else (ext[0], 1.02)          # outer side off the page
            ax.plot([xa, xb, xb, xa, xa], [ext[2], ext[2], ext[3], ext[3], ext[2]], color="#5d5c58", lw=1.1,
                    solid_joinstyle="miter", zorder=1.2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    def track(r, x):
        """Real track geometry in figure coordinates (same rotation and scale as city_map): f(metres) -> x, y."""
        u = (r["p1"] - r["p0"]) / np.hypot(*(r["p1"] - r["p0"])); q = r["gxy"] - r["p0"]; my = L / (Y1 - Y0)
        px, py = x + q @ [u[1], -u[0]] / (my * 0.8), Y0 + q @ u / my
        return lambda m: (np.interp(np.clip(m, 0, L), r["gm"], px), np.interp(np.clip(m, 0, L), r["gm"], py))
    GR = np.arange(0, L + 1, 10.0)
    dyn = []
    for i, (r, x) in enumerate(zip(lanes, XL)):
        s = -1 if i == 0 else 1; ha = "right" if i == 0 else "left"
        T((0.05, 0.95)[i], 0.862, r["street"], fontsize=22, fontweight=800, family=HEAD, ha="left" if i == 0 else "right")
        at = track(r, x)
        if r["look"] in ("frame", "shade"):   # soft shadow under the track
            for lw, al in ((17, 0.05), (14, 0.06), (11.5, 0.08)):
                qx, qy = at(GR); ax.plot(qx + 0.0015, qy - 0.0015, color="#000000", alpha=al, lw=lw, solid_capstyle="round", zorder=1.5)
        elif r["look"] == "outline":
            ax.plot(*at(GR), color="#77756f", lw=10.6, solid_capstyle="round", solid_joinstyle="round", zorder=1.5)
        ax.plot(*at(GR), color=TRACK, lw=9, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        for n, m in r["stops"]:
            qx, qy = at(m)
            ax.plot([qx + s * 0.010, qx + s * 0.022], [qy] * 2, color=INK2, lw=1, zorder=3)
            T(qx + s * 0.034, qy, n.replace(" 1920 r.", ""), fontsize=10, fontweight=600, ha=ha, **halo)
        done, = ax.plot([], [], color="#2b8d96", lw=5, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ev = sorted(r["ev"], key=lambda e: e[1])
        dots = []
        for e in ev:
            qx, qy = at(e[0])
            sc = [ax.scatter([qx], [qy], s=0, c=c, linewidths=lw, edgecolors="#ffffff", zorder=z)
                  for c, lw, z in ((RED, 0.7, 5), ("#ffffff", 0, 6))]
            dots.append((e, sc, T(qx - s * 0.045, qy, "", fontsize=11.5, fontweight=800, color=RED,
                                  ha="left" if i == 0 else "right", **halo)))
        head, = ax.plot([x], [Y0], marker="s", ms=13, color=INK, mec="#ffffff", mew=1.4, zorder=8)
        clock = slots(fig, ax, "00:00", 0.05 if i == 0 else 0.95, 0.080, i == 1,
                      dict(fontsize=34, fontweight=800, family=HEAD, color=INK, va="center", zorder=9))
        kw = dict(fontsize=14, fontweight=700, color=RED, va="center", zorder=9)
        lost = slots(fig, ax, "na światłach 0:00", 0.215 if i == 0 else 0.785, 0.0705, i == 1, kw)   # beside the clock, same baseline
        rings = [ax.scatter([0], [0], s=0, facecolors="none", edgecolors=INK, linewidths=2.5, zorder=7) for _ in range(2)]
        dyn.append((r, at, done, dots, head, clock, lost, rings))
    # gap to the winner: appears when the first tram arrives, counts until the second one does
    win, lose = sorted((int(r["T"]) for r in lanes)); k = int(lanes[1]["T"] > lanes[0]["T"])
    gx = 0.425 if k == 0 else 0.475
    plus = T(gx, 0.0745, "", fontsize=22, fontweight=700, ha="left" if k == 0 else "right")
    gap = slots(fig, ax, "0:00", gx + 0.021 if k == 0 else gx, 0.0745, k == 1,
                dict(fontsize=22, fontweight=700, color=INK, va="center", zorder=9))
    if k:
        plus.set_x(gx - 0.100)
    for xa, xb, xt in ((XL[0] + 0.02, 0.5 - GAP, 0.44), (0.5 + GAP, XL[1] - 0.02, 0.56)):
        ax.plot([xa, xb], [Y0, Y0], color=INK, lw=0.8, ls=(0, (3, 3)), zorder=1)
        T(xt, Y0 + 0.011, "start", fontsize=10, fontweight=700, ha="center", **halo)
    for x, c, t in ((0.06, RED, "na światłach"), (0.205, "#ffffff", "na przystanku")):
        ax.scatter([x], [0.026], s=65, c=c, edgecolors="#ffffff", linewidths=0.7, zorder=9); T(x + 0.014, 0.026, t, fontsize=10.5, color=INK2)
    T(0.95, 0.026, "Dane: GPS ZTM, OpenStreetMap; czas na światłach częściowo szacowany", fontsize=8, color=INK2, ha="right")

    light, signal = traffic_light(ax, lanes[0].get("start"))

    def draw(t):
        signal(t / SPEED); t = max(t, 0)
        on = t >= win
        plus.set_text("+" if on else ""); gap(mmss(min(int(t), lose) - win) if on else "    ")
        for r, at, done, dots, head, clock, lost, rings in dyn:
            for n, q in enumerate(rings):                    # arrival: two rings spreading from the finish stop
                f = (t - r["T"] - n * 12) / 36
                live = 0 <= f <= 1
                q.set_offsets([at(L)]); q.set_sizes([(18 + 62 * f) ** 2 if live else 0]); q.set_alpha((1 - f) if live else 0)
            tt = min(t, r["T"]); m = float(np.interp(tt, r["ts"], r["ms"]))
            done.set_data(*at(np.r_[GR[GR < m], m])); hx, hy = at(m); head.set_data([hx], [hy])
            red = 0
            for e, (s_red, s_wh), lab in dots:
                el = min(max(tt - e[1], 0), e[2] + e[3])
                w, q = min(el, e[2]), max(el - e[2], 0)
                red += q
                # platform: white core = normal dwell, ring around it = waiting for green
                s_wh.set_sizes([K * w]); s_red.set_sizes([K * q + (K * w if q else 0)])
                lab.set_text(f"{q:.0f} s" if q >= 5 and tt >= e[1] + e[2] + e[3] else "")   # once, when the wait ends
            clock(f"{int(tt) // 60:02d}:{int(tt) % 60:02d}"); lost(f"na światłach {mmss(red)}")
    moving = [*light, plus, *gap.arts] + [a_ for r, at, done, dots, head, clock, lost, rings in dyn
              for a_ in [done, head, *rings, *clock.arts, *lost.arts, *(q for d_ in dots for q in (*d_[1], d_[2]))]]
    return fig, draw, sorted(moving, key=lambda a_: a_.get_zorder())


def part(args):
    lanes, ts, fo = args
    return encode(*figure(lanes), ts, fo)


def encode(fig, draw, moving, ts, fo):
    """Frames at the times ts -> video part fo."""
    for a_ in moving:                         # static map + texts drawn once, only the moving parts per frame
        a_.set_animated(True)
    fig.canvas.draw(); bg = fig.canvas.copy_from_bbox(fig.bbox)
    w, h = (int(v) for v in fig.canvas.get_width_height())
    p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", fo], stdin=subprocess.PIPE)
    for t in ts:
        draw(t); fig.canvas.restore_region(bg)
        for a_ in moving:
            fig.draw_artist(a_)
        p.stdin.write(bytes(fig.canvas.buffer_rgba()))
    p.stdin.close()
    assert p.wait() == 0, fo
    return fo


def main():
    a = argparse.ArgumentParser(); a.add_argument("--stills", action="store_true")
    a.add_argument("--hours", default="7-9", help="trips starting the section between these hours")
    a.add_argument("--look", choices=LOOKS, default="frame", help="map finish")
    a.add_argument("--start", action="store_true", help="traffic light start (red, red + amber, green)")
    a.add_argument("--stats", action="store_true", help="print the figures only"); a = a.parse_args()
    lanes = load(tuple(map(int, a.hours.split("-"))))
    if a.stats:
        return
    d = f"{int(C.DATE[6:])}.{int(C.DATE[4:6])}.{C.DATE[:4]}"
    lanes[0]["label"] = "średni przejazd\n" + d + ", " + "–".join(f"{h}:00" for h in a.hours.split("-"))
    for r in lanes:
        r["look"], r["start"] = a.look, a.start
    with ProcessPoolExecutor(2) as ex:
        for r, m in zip(lanes, ex.map(city_map, lanes, (0, 1))):
            r["map"] = m
    end = max(r["T"] for r in lanes)
    out = C.OUT / "anim"; out.mkdir(parents=True, exist_ok=True)
    if a.stills:
        from PIL import Image
        fig, draw, _ = figure(lanes); ims = []
        for t in (min(r["T"] for r in lanes) * 0.6, end):
            draw(t); fig.canvas.draw(); ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        o = Image.new("RGB", (ims[0].width * 2, ims[0].height)); [o.paste(m, (n * m.width, 0)) for n, m in enumerate(ims)]
        o.save(out / f"wyscig_still_{C.DATE}_{a.look}.png"); return
    t0 = -round((RED_S + AMBER_S) * FPS) * SPEED / FPS if a.start else 0
    ts = np.arange(t0, end + HOLD_S * SPEED, SPEED / FPS)     # time runs on after the finish (rings); trams and clocks stop
    n = max(2, min(8, (os.cpu_count() or 4) // 2))       # ~0.3 GB each
    tmp = C.CACHE / "race_parts"; tmp.mkdir(exist_ok=True)
    with ProcessPoolExecutor(n) as ex:
        fs = list(ex.map(part, [(lanes, q, str(tmp / f"p{i}.mp4")) for i, q in enumerate(np.array_split(ts, n))]))
    lst = tmp / "list.txt"; lst.write_text("".join(f"file '{f}'\n" for f in fs).replace("\\", "/"), encoding="utf8")
    fo = out / f"wyscig_{C.DATE}_{a.look}{'_start' * a.start}.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(fo)], check=True)
    print(fo, f"{len(ts) / FPS:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
