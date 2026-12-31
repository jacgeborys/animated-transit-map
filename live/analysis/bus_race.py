"""
Race of the average bus with itself: Modlińska northbound, the new bus-lane section (Elektronowa -> Kowalczyka, 1.3 km), before and after.
Left = 24.11.2026 (lane not yet open), right = 9.12.2026. Look, map, clocks and traffic light come from tram_race.py.
    py -3.11 bus_race.py [--still] [--stats] [--hours 15-18]
    -> _output/bus/anim/wyscig_modlinska.mp4  |  --still: wyscig_modlinska_still.png (mid-race | finish)
Needs match_trips.py + network.py in bus mode for both days. All trips of all lines on the section, average of the trips.
Red = standing (< 5 km/h) away from the stops: jam and lights together (GPS cannot tell them apart).
"""
import os
os.environ["TA_MODE"] = "bus"
import argparse, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.patheffects
import matplotlib.pyplot as plt
import ta_config as C
import tram_race as R

# date, reference shape (line 509, GTFS shape_id of that day), heading, bus lane open
DAYS = [("20261124", "3:111", "24 listopada", "przed buspasem", False), ("20261209", "3:1231", "9 grudnia", "z buspasem", True)]
M0, M1 = 12700, 13976             # m along the reference shape: 35 m past the stop Żerań FSO (Elektronowa) -> Jana Kowalczyka
SHAPE_TOL = 25                    # m: other lines' shapes run up to 13 m beside the reference at the start (12 m lost line 186 on 9.12)
STOP = "Kanał Żerański"           # the only stop inside the section; some lines do not serve it
BIN = 100                         # m: standing outside the stop is pooled per 100 m
MAX_GAP = 60                      # s: longest GPS gap at the start / finish line
R.L = M1 - M0
R.SPEED = 15                      # 15 s of real time per second of video
LANE = "#8fc1e8"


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
    ob = ob[ob.shape_id.isin(off)].set_index("trip_id"); ids = [("trip_id", "in", ob.index.tolist())]
    fx = pd.read_parquet(c / f"fixes_{D}.parquet", filters=ids, columns=["trip_id", "t", "m"])
    pa = pd.read_parquet(c / f"passages_{D}.parquet", filters=ids, columns=["trip_id", "stop_name", "m"])
    stop = pa[pa.stop_name == STOP].set_index("trip_id").m
    grid = np.arange(0, L + 1, 4.0); mov, waits, Ts, lines = [], [], [], []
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
        mt = np.r_[0, np.cumsum(dt - sd)]; mov.append(np.interp(grid, ms + np.arange(len(ms)) * 1e-6, mt))
        sm = stop.get(t, np.nan) - o
        for x, s in zip(mid[sd > 0], sd[sd > 0]):
            waits.append(("stop", 0, s, s * x) if sm - C.STOP_BEFORE_M <= x <= sm + C.STOP_AFTER_M else ("jam", int(x // BIN), s, s * x))
        Ts.append(tb - ta); lines.append(ob.route_id[t])
    n = len(Ts); W = pd.DataFrame(waits, columns=["kind", "i", "s", "sx"]).groupby(["kind", "i"]).sum()
    ev = sorted([v.sx / v.s, v.s / n, k == "jam"] for (k, _), v in W.iterrows())
    M = np.mean(mov, axis=0); ts, ms, w, k = [0.0], [0.0], 0.0, []
    for x, s, jam in ev:                                             # mean moving time + every mean wait at its place
        tm = float(np.interp(x, grid, M)) + w; f = (grid > ms[-1]) & (grid < x)
        ts += [*(M[f] + w), tm, tm + s]; ms += [*grid[f], x, x]; k.append((x, tm, s, jam)); w += s
    f = grid > ms[-1]; ts += [*(M[f] + w)]; ms += [*grid[f]]
    if ms[-1] < L:
        ts.append(M[-1] + w); ms.append(L)
    red = sum(e[2] for e in k if e[3])
    print(f"{D}: {n} trips {hours[0]}-{hours[1]} h, mean {np.mean(Ts):.0f} s (built {ts[-1]:.0f}), median {np.median(Ts):.0f}, p10/p90 "
          f"{np.percentile(Ts, [10, 90]).round()}; moving {M[-1]:.0f}, stop {w - red:.0f}, standing elsewhere {red:.0f}; "
          f"{L / np.mean(Ts) * 3.6:.1f} km/h; lines {pd.Series(lines).value_counts().sort_index().to_dict()}")
    print("   ", " | ".join(f"{e[0]:.0f} m {'jam' if e[3] else 'stop'} {e[2]:.0f}" for e in k))
    return dict(street=head, sub=sub, lane=lane, T=ts[-1], ts=np.array(ts), ms=np.array(ms), ev=k, p0=p0, p1=p1, look="frame", n=n,
                stop=float((stop - stop.index.map(ob.shape_id).map(off)).median()), gm=g.m.to_numpy() - M0, gxy=g[["x", "y"]].to_numpy(float))


def figure(lanes):
    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=R.BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(color=R.INK, va="center", zorder=9), **k})
    halo = dict(path_effects=[matplotlib.patheffects.withStroke(linewidth=2.8, foreground="#d6d4ce")])
    T(0.05, 0.980, "Wyścig autobusów:\nModlińska przed buspasem i z nim", fontsize=26, fontweight=800, va="top", linespacing=1.05)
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
        for lw, al in ((17, 0.05), (14, 0.06), (11.5, 0.08)):
            qx, qy = at(GR); ax.plot(qx + 0.0015, qy - 0.0015, color="#000000", alpha=al, lw=lw, solid_capstyle="round", zorder=1.5)
        ax.plot(*at(GR), color=LANE if r["lane"] else R.TRACK, lw=9, solid_capstyle="round", zorder=2)
        for m, n_, w in ((0, "Elektronowa", 700), (r["stop"], STOP, 600), (R.L, "Kowalczyka", 700)):
            qx, qy = at(m); ax.plot([qx + s * 0.010, qx + s * 0.022], [qy] * 2, color=R.INK2, lw=1, zorder=3)
            T(qx + s * 0.034, qy, n_, fontsize=11, fontweight=w, ha=ha, **halo)
        done, = ax.plot([], [], color="#2b8d96", lw=5, solid_capstyle="round", zorder=3); dots = []
        for e in r["ev"]:
            qx, qy = at(e[0])
            dots.append((e, ax.scatter([qx], [qy], s=0, c=R.RED if e[3] else "#ffffff", linewidths=0.7, edgecolors="#ffffff" if e[3] else R.INK2, zorder=5),
                         T(qx - s * 0.050, qy, "", fontsize=11.5, fontweight=800, color=R.RED, ha=ho, **halo)))
        hd, = ax.plot([x], [R.Y0], marker="s", ms=13, color=R.INK, mec="#ffffff", mew=1.4, zorder=8)
        clock = R.slots(fig, ax, "00:00", 0.05 if i == 0 else 0.95, 0.080, i == 1, dict(fontsize=34, fontweight=800, color=R.INK, va="center", zorder=9))
        lost = R.slots(fig, ax, "postój 0:00", 0.215 if i == 0 else 0.785, 0.0705, i == 1, dict(fontsize=14, fontweight=700, color=R.RED, va="center", zorder=9))
        rings = [ax.scatter([0], [0], s=0, facecolors="none", edgecolors=R.INK, linewidths=2.5, zorder=7) for _ in range(2)]
        dyn.append((r, at, done, dots, hd, clock, lost, rings))
    win, lose = sorted(int(r["T"]) for r in lanes); assert lanes[1]["T"] < lanes[0]["T"]      # gap shown beside the slower (left) clock
    kw = dict(fontsize=22, fontweight=700, color=R.INK, va="center", zorder=9)
    plus = T(0.405, 0.0745, "", **{k: v for k, v in kw.items() if k not in ("color", "va", "zorder")}); gap = R.slots(fig, ax, "0:00", 0.426, 0.0745, False, kw)
    for x, c, t in ((0.06, R.RED, "postój w korku i na światłach"), (0.345, "#ffffff", "na przystanku"), (0.505, LANE, "buspas")):
        ax.scatter([x], [0.026], s=65, c=c, edgecolors="#ffffff", linewidths=0.7, zorder=9); T(x + 0.014, 0.026, t, fontsize=10.5, color=R.INK2)
    T(0.95, 0.026, "Dane: GPS ZTM, OpenStreetMap", fontsize=8, color=R.INK2, ha="right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    light, signal = R.traffic_light(ax)

    def draw(t):
        signal(t / R.SPEED); t = max(t, 0); on = t >= win
        plus.set_text("+" if on else ""); gap(R.mmss(min(int(t), lose) - win) if on else "    ")
        for r, at, done, dots, hd, clock, lost, rings in dyn:
            for n, q in enumerate(rings):
                f = (t - r["T"] - n * 6) / 18; live = 0 <= f <= 1
                q.set_offsets([at(R.L)]); q.set_sizes([(18 + 62 * f) ** 2 if live else 0]); q.set_alpha((1 - f) if live else 0)
            tt = min(t, r["T"]); m = float(np.interp(tt, r["ts"], r["ms"])); hx, hy = at(m)
            done.set_data(*at(np.r_[GR[GR < m], m])); hd.set_data([hx], [hy]); red = 0
            for (x, t0, s, jam), sc, lab in dots:
                el = min(max(tt - t0, 0), s); red += el * jam; sc.set_sizes([R.K * el])
                lab.set_text(f"{s:.0f} s" if jam and s >= 5 and tt >= t0 + s else "")
            clock(f"{int(tt) // 60:02d}:{int(tt) % 60:02d}"); lost(f"postój {R.mmss(red)}")
    moving = [*light, plus, *gap.arts] + [a for r, at, done, dots, hd, clock, lost, rings in dyn
              for a in [done, hd, *rings, *clock.arts, *lost.arts, *(q for d in dots for q in d[1:])]]
    return fig, draw, sorted(moving, key=lambda a: a.get_zorder())


def part(args):
    return R.encode(*figure(args[0]), *args[1:])


def main():
    a = argparse.ArgumentParser(); a.add_argument("--still", action="store_true"); a.add_argument("--stats", action="store_true")
    a.add_argument("--hours", default="15-18"); a = a.parse_args()
    h = tuple(map(int, a.hours.split("-")))
    out = C.OUT / "anim"; out.mkdir(parents=True, exist_ok=True)
    lanes = [load(d, h) for d in DAYS]
    if a.stats:
        return
    lanes[0]["label"] = f"średni przejazd, {h[0]}:00–{h[1]}:00"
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
        o.save(out / "wyscig_modlinska_still.png"); print(out / "wyscig_modlinska_still.png"); return
    ts = np.arange(-round((R.RED_S + R.AMBER_S) * R.FPS) * R.SPEED / R.FPS, end + R.HOLD_S * R.SPEED, R.SPEED / R.FPS)
    n = max(2, min(6, (os.cpu_count() or 4) // 2)); tmp = C.CACHE / "race_parts"; tmp.mkdir(exist_ok=True)       # ~0.3 GB each
    for r in lanes:
        r["start"] = True
    with ProcessPoolExecutor(n) as ex:
        fs = list(ex.map(part, [(lanes, q, str(tmp / f"m{i}.mp4")) for i, q in enumerate(np.array_split(ts, n))]))
    lst = tmp / "list_modlinska.txt"; lst.write_text("".join(f"file '{f}'\n" for f in fs).replace("\\", "/"), encoding="utf8")
    fo = out / "wyscig_modlinska.mp4"
    subprocess.run([R.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(fo)], check=True)
    for f in [*fs, lst]:
        os.remove(f)
    print(fo, f"{len(ts) / R.FPS:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
