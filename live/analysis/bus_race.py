"""
Race of the average bus with itself: Modlińska northbound, ramp from Trasa Toruńska -> stop Konwaliowa (1.1 km, new bus lane), before and after.
Left = 24.11.2026 (lane not yet open), right = 9.12.2026. Look, map, clocks and traffic light come from tram_race.py.
    py -3.11 bus_race.py [--still] [--stats] [--savings] [--hours 15-18]
    -> _output/bus/anim/wyscig_modlinska.mp4  |  --still: wyscig_modlinska_still.png (mid-race | finish)
    --509: only line 509 from Dyrekcja FSO (passes without stopping) -> Konwaliowa, 2.3 km -> wyscig_modlinska_509.mp4
Needs match_trips.py + network.py in bus mode for both days. All lines serving the finish stop post, average of the trips.
Trail colour = average speed on each 25 m piece, jam and lights included, dwell at the stop left out: yellow = fast, dark red = slow.
"""
import os
os.environ["TA_MODE"] = "bus"
import argparse, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.pyplot as plt
import ta_config as C
import tram_race as R

# date, reference shape (line 509, GTFS shape_id of that day), heading, bus lane open
DAYS = [("20261124", "3:111", "24 listopada", "przed buspasem", False), ("20261209", "3:1231", "9 grudnia", "z buspasem", True)]
M0, M1 = 12900, 14025             # m along the reference shape: ramp from Trasa Toruńska merges (12885) -> arriving at Konwaliowa (post at 14050;
                                  # buses stand from 20 m before it, so the dwell stays out)
POST = "101602"                   # finish stop post; line 211 turns off just before it (own post 101603, --savings only)
SHAPE_TOL = 25                    # m: other lines' shapes run up to 13 m beside the reference at the start (12 m lost line 186 on 9.12)
STOP = "Kanał Żerański"           # the only stop inside the section (some lines skip it); its dwell does not colour the trail
STEP = 25                         # m: length of one coloured piece
MAX_GAP = 60                      # s: longest GPS gap at the start / finish line
START, TITLE, LINES, NAME = "zjazd z Trasy\nToruńskiej", "Modlińska przed buspasem i z nim", None, "wyscig_modlinska"
R.SPEED = 15                      # seconds of real time per second of video
if "--509" in sys.argv:           # module level: the worker processes import this file again (same argv)
    M0, STOP, START, TITLE, LINES, NAME = 11720, "Żerań FSO", "Dyrekcja FSO", "509 przed buspasem i z nim", ["509"], "wyscig_modlinska_509"
    R.SPEED = 20
LANE_X = (max(12611 - M0, 0), 13976 - M0)       # m: bus lane Elektronowa -> Jana Kowalczyka
R.L = M1 - M0
LANE = "#a4eaf0"
CMAP = LinearSegmentedColormap.from_list("slow", ["#7a0016", "#d3151f", "#f4762a", "#ffb52e", "#ffe65a"])
NORM = Normalize(10, 45)           # km/h


def load(day, hours):
    D, ref, head, sub, lane = day; c = C.CACHE; L = R.L
    ns = pd.read_parquet(c / f"net_samples_{D}.parquet")
    g = ns[ns.shape_id == ref].sort_values("m")
    p0, p1 = (g.loc[(g.m - v).abs().idxmin(), ["x", "y"]].to_numpy(float) for v in (M0, M1))
    off = {}
    near = ns[(np.hypot(ns.x - p0[0], ns.y - p0[1]) < SHAPE_TOL)].shape_id.unique()
    for s, q in ns[ns.shape_id.isin(near)].groupby("shape_id"):
        d0, d1 = (np.hypot(q.x - p[0], q.y - p[1]).to_numpy() for p in (p0, p1)); m = q.m.to_numpy()
        if d1.min() < SHAPE_TOL and abs(m[d1.argmin()] - m[d0.argmin()] - L) < 40:       # also drops the opposite direction
            off[s] = m[d0.argmin()]
    ob = pd.read_parquet(c / f"trips_obs_{D}.parquet", columns=["trip_id", "shape_id", "route_id"])
    ps = pd.read_parquet(c / f"passages_{D}.parquet", columns=["trip_id", "stop_id"])
    both = set(ps.trip_id[ps.stop_id.astype(str) == POST])
    if LINES:
        both &= set(ob.trip_id[ob.route_id.isin(LINES)])
    ob = ob[ob.shape_id.isin(off) & ob.trip_id.isin(both)].set_index("trip_id"); ids = [("trip_id", "in", ob.index.tolist())]
    fx = pd.read_parquet(c / f"fixes_{D}.parquet", filters=ids, columns=["trip_id", "t", "m"])
    pa = pd.read_parquet(c / f"passages_{D}.parquet", filters=ids, columns=["trip_id", "stop_name", "m"])
    stop = pa[pa.stop_name == STOP].set_index("trip_id").m
    grid = np.linspace(0, L, round(L / STEP) + 1); run, dwell, Ts, lines, trips = [], [], [], [], []
    for t, q in fx.sort_values("t").groupby("trip_id"):
        o = off[ob.shape_id[t]]; ts = q.t.to_numpy(float); ms = np.maximum.accumulate(q.m.to_numpy(float)) - o
        if ms[0] >= 0 or ms[-1] <= L:
            continue
        i0, i1 = np.searchsorted(ms, 0), np.searchsorted(ms, L)
        if ts[i0] - ts[i0 - 1] > MAX_GAP or ts[i1] - ts[i1 - 1] > MAX_GAP or np.diff(ts[i0 - 1:i1 + 1]).max() > C.MAX_DT:
            continue
        at = lambda k, v: np.interp(v, [ms[k - 1], ms[k]], [ts[k - 1], ts[k]])
        ta, tb = at(i0, 0), at(i1, L)
        if not hours[0] <= ta / 3600 < hours[1]:
            continue
        ts, ms = np.r_[ta, ts[i0:i1], tb], np.r_[0, ms[i0:i1], L]
        dt, dm, mid = np.diff(ts), np.diff(ms), (ms[1:] + ms[:-1]) / 2
        sd = np.where(dm < C.STAND_KMH / 3.6 * dt, dt, 0.0)
        sm = stop.get(t, np.nan) - o; e = ms + np.arange(len(ms)) * 1e-6
        dw = np.where((mid >= sm - C.STOP_BEFORE_M) & (mid <= sm + C.STOP_AFTER_M), sd, 0.0)
        run.append(np.interp(grid, e, ts - ta)); dwell.append(np.interp(grid, e, np.r_[0, np.cumsum(dw)]))
        Ts.append(tb - ta); lines.append(ob.route_id[t]); trips.append((t, ta, tb - ta))
    n = len(Ts); M, W = np.mean(run, axis=0), np.mean(dwell, axis=0)      # mean time at every point of the section
    v = np.diff(grid) / np.diff(M - W) * 3.6
    print(f"{D}: {n} trips {hours[0]}-{hours[1]} h, mean {np.mean(Ts):.0f} s (built {M[-1]:.0f}), median {np.median(Ts):.0f}, p10/p90 "
          f"{np.percentile(Ts, [10, 90]).round()}; at the stop {W[-1]:.0f}; {L / np.mean(Ts) * 3.6:.1f} km/h; "
          f"lines {pd.Series(lines).value_counts().sort_index().to_dict()}")
    print("    km/h per piece:", *v.round().astype(int))
    return dict(street=head, sub=sub, lane=lane, T=M[-1], ts=M, ms=grid, v=v, p0=p0, p1=p1, look="frame", n=n, planned=len(both), trips=pd.DataFrame(trips, columns=["trip_id", "t", "s"]), lines=sorted(set(lines)),
                stop=float((stop - stop.index.map(ob.shape_id).map(off)).median()), gm=g.m.to_numpy() - M0, gxy=g[["x", "y"]].to_numpy(float))


def figure(lanes):
    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=R.BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(color=R.INK, va="center", zorder=9), **k})
    halo = dict(path_effects=[matplotlib.patheffects.withStroke(linewidth=2.8, foreground="#d6d4ce")])
    T(0.05, 0.980, "Wyścig autobusów:\n" + TITLE, fontsize=26, fontweight=800, va="top", linespacing=1.05)
    T(0.95, 0.975, lanes[0]["label"], fontsize=11, color=R.INK2, ha="right", va="top")
    GR = np.arange(0, R.L + 1, 4.0); dyn = []
    for i, (r, x) in enumerate(zip(lanes, R.XL)):
        im, ext = r["map"]; s = -1 if i == 0 else 1; ha = "right" if i == 0 else "left"; ho = "left" if i == 0 else "right"
        ax.imshow(im, extent=ext, aspect="auto", zorder=0.5, interpolation="antialiased")
        xa, xb = (-0.02, ext[1]) if i == 0 else (ext[0], 1.02)
        ax.plot([xa, xb, xb, xa, xa], [ext[2], ext[2], ext[3], ext[3], ext[2]], color="#5d5c58", lw=1.1, solid_joinstyle="miter", zorder=1.2)
        T((0.05, 0.95)[i], 0.862, f"{r['street']}, {r['sub']}", fontsize=17, fontweight=800, ha=ho)
        u = (r["p1"] - r["p0"]) / np.hypot(*(r["p1"] - r["p0"])); q = r["gxy"] - r["p0"]; my = np.hypot(*(r["p1"] - r["p0"])) / (R.Y1 - R.Y0)
        px, py = x + q @ [u[1], -u[0]] / (my * 0.8), R.Y0 + q @ u / my
        at = lambda m, r=r, px=px, py=py: (np.interp(np.clip(m, 0, R.L), r["gm"], px), np.interp(np.clip(m, 0, R.L), r["gm"], py))
        for lw, al in ((21, 0.05), (18, 0.06), (15.5, 0.08)):
            qx, qy = at(GR); ax.plot(qx + 0.0015, qy - 0.0015, color="#000000", alpha=al, lw=lw, solid_capstyle="round", zorder=1.5)
        ax.plot(*at(GR), color=R.TRACK, lw=13, solid_capstyle="round", zorder=2)
        if r["lane"]:
            ax.plot(*at(GR[(GR >= LANE_X[0]) & (GR <= LANE_X[1])]), color=LANE, lw=13, solid_capstyle="butt", zorder=2.1)
            if LANE_X[0] == 0:
                ax.plot(*at(GR[:4]), color=LANE, lw=13, solid_capstyle="round", zorder=2.1)
        for m, n_, w in ((0, START, 700), (r["stop"], STOP, 600), (R.L, "Konwaliowa", 700)):
            qx, qy = at(m); ax.plot([qx + s * 0.010, qx + s * 0.022], [qy] * 2, color=R.INK2, lw=1, zorder=3)
            T(qx + s * 0.034, qy, n_, fontsize=11, fontweight=w, ha=ha, **halo)
        done = ax.add_collection(LineCollection([], linewidths=7.5, capstyle="butt", zorder=3))
        hd, = ax.plot([x], [R.Y0], marker="s", ms=13, color=R.INK, mec="#ffffff", mew=1.4, zorder=8)
        clock = R.slots(fig, ax, "00:00", 0.05 if i == 0 else 0.95, 0.080, i == 1, dict(fontsize=34, fontweight=800, color=R.INK, va="center", zorder=9))
        mean = R.slots(fig, ax, "śr. 00 km/h", 0.215 if i == 0 else 0.785, 0.0705, i == 1, dict(fontsize=14, fontweight=700, color=R.INK, va="center", zorder=9))
        rings = [ax.scatter([0], [0], s=0, facecolors="none", edgecolors=R.INK, linewidths=2.5, zorder=7) for _ in range(2)]
        dyn.append((r, at, done, hd, clock, mean, rings))
    win, lose = sorted(int(r["T"]) for r in lanes); assert lanes[1]["T"] < lanes[0]["T"]      # gap shown beside the slower (left) clock
    kw = dict(fontsize=22, fontweight=700, color=R.INK, va="center", zorder=9)
    plus = T(0.405, 0.0745, "", **{k: v for k, v in kw.items() if k not in ("color", "va", "zorder")}); gap = R.slots(fig, ax, "0:00", 0.426, 0.0745, False, kw)
    T(0.05, 0.026, "prędkość", fontsize=10.5, color=R.INK2); T(0.137, 0.026, "10", fontsize=10.5, color=R.INK2)
    ax.imshow(CMAP(np.linspace(0, 1, 256))[None], extent=(0.162, 0.342, 0.020, 0.032), aspect="auto", zorder=9)
    T(0.350, 0.026, "45 km/h", fontsize=10.5, color=R.INK2)
    ax.plot([0.480, 0.505], [0.026] * 2, color=LANE, lw=7, solid_capstyle="round", zorder=9); T(0.520, 0.026, "buspas", fontsize=10.5, color=R.INK2)
    T(0.95, 0.026, "Dane: GPS ZTM, OpenStreetMap", fontsize=8, color=R.INK2, ha="right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    light, signal = R.traffic_light(ax)

    def draw(t):
        signal(t / R.SPEED); t = max(t, 0); on = t >= win
        plus.set_text("+" if on else ""); gap(R.mmss(min(int(t), lose) - win) if on else "    ")
        for r, at, done, hd, clock, mean, rings in dyn:
            for n, q in enumerate(rings):
                f = (t - r["T"] - n * 6) / 18; live = 0 <= f <= 1
                q.set_offsets([at(R.L)]); q.set_sizes([(18 + 62 * f) ** 2 if live else 0]); q.set_alpha((1 - f) if live else 0)
            tt = min(t, r["T"]); m = float(np.interp(tt, r["ts"], r["ms"])); hx, hy = at(m)
            hd.set_data([hx], [hy]); q = np.r_[GR[GR < m], m] if m > 0 else np.zeros(2)
            pts = np.column_stack(at(q)); done.set_segments(np.stack([pts[:-1], pts[1:] + (pts[1:] - pts[:-1]) * 0.3], axis=1)); done.set_color(CMAP(NORM(np.interp(q[:-1], (r["ms"][1:] + r["ms"][:-1]) / 2, r["v"]))))
            clock(f"{int(tt) // 60:02d}:{int(tt) % 60:02d}"); mean(f"śr. {m / tt * 3.6 if tt > 0 else 0:02.0f} km/h")
    moving = [*light, plus, *gap.arts] + [a for r, at, done, hd, clock, mean, rings in dyn
              for a in [done, hd, *rings, *clock.arts, *mean.arts]]
    return fig, draw, sorted(moving, key=lambda a: a.get_zorder())


def savings():
    """Time saved in one day (5-23 h) = sum over the hours of (mean 24.11 - mean 9.12) x trips of 9.12. Passengers = places of the
    planned bus type x LOAD_FACTOR: an ASSUMPTION, not a count. 95 % range = resampled trips (one day each: no day-to-day variation)."""
    global M1, POST
    rng = np.random.default_rng(1); parts = []
    for POST, M1 in ((POST, M1), ("101603", 13976))[:1 if LINES else 2]:            # 211 only up to Kowalczyka
        R.L = M1 - M0; a, b = (load(d, (5, 23)) for d in DAYS)
        ob = pd.read_parquet(C.CACHE / f"trips_obs_{DAYS[1][0]}.parquet", columns=["trip_id", "places"]).set_index("trip_id").places
        q = b["trips"]; q["pax"] = q.trip_id.map(ob).fillna(C.BUS_PLACES_DEFAULT) * np.where(
            [any(lo <= v / 3600 < hi for lo, hi in C.PEAK_HOURS) for v in q.t], C.LOAD_FACTOR["peak"], C.LOAD_FACTOR["offpeak"])
        f = b["planned"] / len(q)                                # trips lost to GPS gaps count too
        parts += [(h, x.s.to_numpy(), y.s.to_numpy(), len(y) * f, y.pax.sum() * f) for h in range(5, 23)
                  for x, y in [(a["trips"][a["trips"].t // 3600 == h], q[q.t // 3600 == h])] if len(x) and len(y)]
    def total(boot):
        m = (lambda v: rng.choice(v, len(v)).mean()) if boot else np.mean
        return np.array([(h, (m(x) - m(y)) * n / 3600, (m(x) - m(y)) * p / 3600) for h, x, y, n, p in parts])
    z = total(False); bs = np.array([total(True)[:, 1:].sum(0) for _ in range(1000)]); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    N, P = sum(q[3] for q in parts), sum(q[4] for q in parts)
    print(f"DAY: {N:.0f} buses, ~{P:.0f} passengers; saved {z[:, 1].sum():.1f} bus-h ({lo[0]:.1f}-{hi[0]:.1f}), ~{z[:, 2].sum():.0f} passenger-h ({lo[1]:.0f}-{hi[1]:.0f})")
    for a_, b_ in ((5, 7), (7, 9), (9, 14), (14, 15), (15, 18), (18, 19), (19, 23)):
        k = (z[:, 0] >= a_) & (z[:, 0] < b_); n, p = (sum(q[i] for q, u in zip(parts, k) if u) for i in (3, 4))
        print(f"  {a_:2}-{b_:2} h: {n:4.0f} buses, ~{p:5.0f} passengers, {z[k, 1].sum() * 3600 / n:+4.0f} s per bus, {z[k, 1].sum():5.2f} bus-h, {z[k, 2].sum():5.0f} passenger-h")


def part(args):
    return R.encode(*figure(args[0]), *args[1:])


def main():
    a = argparse.ArgumentParser(); a.add_argument("--still", action="store_true"); a.add_argument("--stats", action="store_true")
    a.add_argument("--509", action="store_true", help="line 509 only, Dyrekcja FSO -> Konwaliowa")
    a.add_argument("--savings", action="store_true", help="bus-hours and passenger-hours saved per day")
    a.add_argument("--hours", default="15-18"); a = a.parse_args()
    h = tuple(map(int, a.hours.split("-")))
    out = C.OUT / "anim"; out.mkdir(parents=True, exist_ok=True)
    if a.savings:
        return savings()
    lanes = [load(d, h) for d in DAYS]
    assert lanes[0]["lines"] == lanes[1]["lines"]
    if a.stats:
        return
    lanes[0]["label"] = f"średni przejazd {'linii 509' if LINES else str(len(lanes[0]['lines'])) + ' linii'},\n{h[0]}:00–{h[1]}:00"
    with ProcessPoolExecutor(2) as ex:
        for r, m in zip(lanes, ex.map(R.city_map, lanes, (0, 1))):
            r["map"] = m
    end = max(r["T"] for r in lanes)
    if a.still:
        from PIL import Image
        fig, draw, _ = figure(lanes); ims = []
        for t in (min(r["T"] for r in lanes) * 0.6, end + 60):
            draw(t); fig.canvas.draw(); ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        o = Image.new("RGB", (ims[0].width * 2, ims[0].height)); [o.paste(m, (n * m.width, 0)) for n, m in enumerate(ims)]
        o.save(out / f"{NAME}_still.png"); print(out / f"{NAME}_still.png"); return
    ts = np.arange(-round((R.RED_S + R.AMBER_S) * R.FPS) * R.SPEED / R.FPS, end + R.HOLD_S * R.SPEED, R.SPEED / R.FPS)
    n = max(2, min(6, (os.cpu_count() or 4) // 2)); tmp = C.CACHE / "race_parts"; tmp.mkdir(exist_ok=True)       # ~0.3 GB each
    for r in lanes:
        r["start"] = True
    with ProcessPoolExecutor(n) as ex:
        fs = list(ex.map(part, [(lanes, q, str(tmp / f"{NAME}_{i}.mp4")) for i, q in enumerate(np.array_split(ts, n))]))
    lst = tmp / f"list_{NAME}.txt"; lst.write_text("".join(f"file '{f}'\n" for f in fs).replace("\\", "/"), encoding="utf8")
    fo = out / f"{NAME}.mp4"
    subprocess.run([R.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(fo)], check=True)
    for f in [*fs, lst]:
        os.remove(f)
    print(fo, f"{len(ts) / R.FPS:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
