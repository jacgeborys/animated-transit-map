"""
"Escape" from Centrum: four average trams leave the lights at Centrum together (east, north, south, west); how far do they get
in 10 minutes? The mirror of tram_race_centrum.py; averages and map come from tram_race.py.
    TA_DATE=20261209 py -3.11 tram_race_out.py [--still] [--stats] [--hours 7-20]
    -> _output/tram/anim/ucieczka_<date>.mp4  |  --still: ucieczka_still_<date>.png (half time | end)
"""
import argparse, contextlib, io, os, pickle, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import psutil
import numpy as np
import pandas as pd
import matplotlib.patheffects
import matplotlib.pyplot as plt
import tram_race as R
import tram_race_centrum as RC          # sets START_TOL and LIGHT_STOPS (Hoża) for R.load
import ta_config as C

T_END = 600                     # s raced
OFF = 50                        # m past the stop point = just past the lights at Centrum (trams wait at 10-50 m in all four directions):
                                # clock and distance start here, so neither the stop nor the first red light counts
SHOW = 3800                     # m in every direction that set the middle of the map
LINES = {"Wschód": ["9", "24"], "Północ": ["18"], "Południe": ["4", "16", "18"], "Zachód": ["22", "24"]}     # white tracks: whole lines, to the map edge
# name, outbound reference shape (GTFS shape_id: check after a timetable change), a stop reached after T_END (sets the lines averaged),
# clock block: shift from the point reached at T_END (figure), align
LANES = [("Wschód", "0:19", "Kinowa", (0.03, 0.140, "right")), ("Północ", "0:233", "Park Traugutta", (0.218, 0.047, "left")),
         ("Południe", "0:232", "Dworkowa", (-0.04, 0.030, "right")), ("Zachód", "0:190", "Muzeum Powstania Warszawskiego", (-0.125, -0.132, "left"))]
RC.M_H = 9000                   # metres per figure height
K = 9                           # circle area, pt^2 per second
# stop names: x, y shift (figure), align. Horizontal on purpose: perpendicular to the track was tried, near-vertical and colliding on Al. Jerozolimskie
SIDE = {"Wschód": (0.004, -0.026, "left"), "Północ": (0.026, 0, "left"), "Południe": (0.026, 0, "left"), "Zachód": (-0.026, 0, "right")}
SIDE1 = {("Wschód", "Krucza"): (0.014, -0.024, "left"), ("Wschód", "Rondo Waszyngtona"): (0.0, 0.028, "right"),
         ("Wschód", "Park Skaryszewski"): (0.028, 0.027, "right"),
         ("Zachód", "Pl. Starynkiewicza"): (0.004, -0.026, "left"), ("Zachód", "Dw. Centralny"): (0.0, 0.030, "right")}


def lane(args):
    (name, ref, last, _), hours = args
    ob = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet", columns=["trip_id", "shape_id"])
    pa = pd.read_parquet(C.CACHE / f"passages_{C.DATE}.parquet", columns=["trip_id", "stop_name", "m"])
    q = pa[pa.trip_id.isin(ob[ob.shape_id == ref].trip_id)].drop_duplicates("stop_name").set_index("stop_name").m
    R.L = int(round(q[last] - q["Centrum"] - OFF)); R.LANES = [(name, ref, last)]; b = io.StringIO()
    with contextlib.redirect_stdout(b):
        r = R.load(hours)[0]
    assert r["T"] > T_END, f"{name}: {last} is reached before the end"
    r["reach"] = float(np.interp(T_END, r["ts"], r["ms"]))
    return r, b.getvalue() + f"    >> {name}: {r['reach']:.0f} m from the lights at Centrum after {T_END} s\n"


def whole_lines(lanes):
    """White base tracks: the full outbound route of every compared line; pieces already drawn by another line are left out."""
    from scipy.spatial import cKDTree
    ob = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet", columns=["trip_id", "shape_id", "route_id"])
    pa = pd.read_parquet(C.CACHE / f"passages_{C.DATE}.parquet", columns=["trip_id", "stop_name", "m"])
    ce = pa[pa.stop_name == "Centrum"].merge(ob, on="trip_id")
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet", columns=["shape_id", "m", "x", "y"])
    out, seen = [], np.empty((0, 2))
    for r, (name, *_) in zip(lanes, LANES):
        p = [np.interp(1000, r["gm"], r["gxy"][:, k]) for k in (0, 1)]           # 1 km out: tells the direction of a shape
        for line in LINES[name]:
            q = ce[ce.route_id == line]
            for sh in q.shape_id.value_counts().index:
                m0 = q[q.shape_id == sh].m.iloc[0]; g = ns[(ns.shape_id == sh) & (ns.m >= m0)].sort_values("m")
                if len(g) < 100 or np.hypot(np.interp(m0 + 1000 + OFF, g.m, g.x) - p[0], np.interp(m0 + 1000 + OFF, g.m, g.y) - p[1]) > 60:
                    continue
                xy = g[["x", "y"]].to_numpy(float)
                new = cKDTree(seen).query(xy)[0] > 12 if len(seen) else np.ones(len(xy), bool)
                cut = np.flatnonzero(np.diff(np.r_[False, new, False].astype(int)))
                out += [xy[max(a - 1, 0):b + 1] for a, b in zip(cut[::2], cut[1::2]) if b - a >= 4]
                seen = np.vstack([seen, xy]); print(f"{name} {line}: shape {sh}, {g.m.max() - m0:.0f} m, new {new.sum() * 10} m"); break
            else:
                raise SystemExit(f"no outbound shape for line {line} {name}")
    return out


def figure(lanes, base, im, mid, label):
    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=R.BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); MY = RC.MAP_Y
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(color=R.INK, va="center", zorder=9), **k})
    halo = dict(path_effects=[matplotlib.patheffects.withStroke(linewidth=2.8, foreground="#d6d4ce")])
    ax.imshow(im[0], extent=(0, 1, *MY), aspect="auto", zorder=0.5, interpolation="antialiased")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for y in MY:
        ax.plot([-0.02, 1.02], [y, y], color="#5d5c58", lw=1.1, zorder=1.2)
    T(0.045, 0.974, "Wyścigi tramwajów", fontsize=15, fontweight=700, color=R.RED)              # series name, episode, rule
    T(0.045, 0.941, "Wielka ucieczka z Centrum", fontsize=29, fontweight=800)
    T(0.045, 0.906, "w 10 minut", fontsize=15, fontweight=700)
    clock = R.slots(fig, ax, "00:00", 0.955, 0.950, True, dict(fontsize=34, fontweight=800, color=R.INK, va="center", zorder=9))
    T(0.955, 0.908, label, fontsize=10.5, color=R.INK2, ha="right")
    GR = np.arange(0, SHOW + 1500, 10.0)
    dyn, zero = [], []
    clip = plt.Rectangle((-0.05, MY[0]), 1.1, MY[1] - MY[0], transform=ax.transData)
    for q in base:
        qx, qy = 0.5 + (q[:, 0] - mid[0]) / (RC.M_H * 0.8), sum(MY) / 2 + (q[:, 1] - mid[1]) / RC.M_H
        for d, col, al, lw, z in ((0.0012, "#000000", 0.05, 12, 1.5), (0.0012, "#000000", 0.06, 10, 1.5), (0.0012, "#000000", 0.08, 8.5, 1.5),
                                  (0, R.TRACK, 1, 6.5, 2)):
            ax.plot(qx + d, qy - d, color=col, alpha=al, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)[0].set_clip_path(clip)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for r, (name, _, _, (bx, by, ha)) in zip(lanes, LANES):
        px, py = 0.5 + (r["gxy"][:, 0] - mid[0]) / (RC.M_H * 0.8), sum(MY) / 2 + (r["gxy"][:, 1] - mid[1]) / RC.M_H
        at = lambda m, px=px, py=py, g=r["gm"]: (np.interp(m, g, px), np.interp(m, g, py))
        named = set(); zero.append(at(0))
        for n, m in r["stops"]:
            if n in named or m > r["reach"] + 60:
                continue
            named.add(n); (dx, dy, h), (qx, qy) = SIDE1.get((name, n), SIDE[name]), at(m)
            T(qx + dx, qy + dy, RC.SHORT.get(n, n), fontsize=10, fontweight=600, ha=h, linespacing=1.0, **halo)
        done, = ax.plot([], [], color="#2b8d96", lw=4, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        dots = [(e, [ax.scatter(*[[v] for v in at(e[0])], s=0, c=c, linewidths=lw, edgecolors="#ffffff", zorder=z)
                     for c, lw, z in ((R.RED, 0.7, 5 + e[1] / 1000), ("#ffffff", 0, 5.0005 + e[1] / 1000))]) for e in sorted(r["ev"], key=lambda e: e[1])]
        host = {}                                  # short wait at lights by a stop -> widens the stop's red ring
        for i, (e, _) in enumerate(dots):
            near = [(abs(q[0] - e[0]), j) for j, (q, _) in enumerate(dots) if q[4] == "stop" and abs(q[0] - e[0]) <= 75]
            if e[4] == "light" and e[3] < 10 and near:
                host[i] = min(near)[1]
        head, = ax.plot([], [], marker="s", ms=11, color=R.INK, mec="#ffffff", mew=1.4, zorder=8)
        ex, ey = at(r["reach"]); x, y, right = min(ex + bx, 0.955), ey + by, ha == "right"
        T(x, y, name, fontsize=17, fontweight=800, ha=ha, **halo)
        km = R.slots(fig, ax, "0,0 km", x, y - 0.036, right, dict(fontsize=28, fontweight=800, color=R.INK, va="center", zorder=9, **halo))
        lost = R.slots(fig, ax, "na światłach 0:00", x, y - 0.066, right, dict(fontsize=11.5, fontweight=700, color=R.RED, va="center", zorder=9, **halo))
        rings = [ax.scatter([ex], [ey], s=0, facecolors="none", edgecolors=R.INK, linewidths=2.2, zorder=7) for _ in range(2)]
        dyn.append((r, at, done, dots, host, head, km, lost, rings))
    fx, fy = np.mean(zero, axis=0)
    T(fx - 0.030, fy + 0.034, "Centrum", fontsize=14, fontweight=800, ha="right", **halo)
    for x, c, t in ((0.055, R.RED, "na światłach"), (0.200, "#ffffff", "na przystanku")):
        ax.scatter([x], [0.022], s=65, c=c, edgecolors="#ffffff", linewidths=0.7, zorder=9); T(x + 0.014, 0.022, t, fontsize=10.5, color=R.INK2)
    T(0.955, 0.022, "Dane: GPS ZTM, OpenStreetMap; czas na światłach częściowo szacowany", fontsize=8, color=R.INK2, ha="right")

    light, signal = R.traffic_light(ax)

    def draw(t):
        signal(t / R.SPEED); after = t - T_END; t = min(max(t, 0), T_END); clock(f"{int(t) // 60:02d}:{int(t) % 60:02d}")
        for r, at, done, dots, host, head, km, lost, rings in dyn:
            for n, q in enumerate(rings):              # time is up: two rings spreading from every tram
                f = (after - n * 12) / 36; live = 0 <= f <= 1
                q.set_sizes([(16 + 56 * f) ** 2 if live else 0]); q.set_alpha((1 - f) if live else 0)
            m = float(np.interp(t, r["ts"], r["ms"])); sec = []
            done.set_data(*at(np.r_[GR[GR < m], m])); head.set_data(*[[v] for v in at(m)])
            for e, _ in dots:
                el = min(max(t - e[1], 0), e[2] + e[3]); sec.append([min(el, e[2]), max(el - e[2], 0)])
            red = sum(q for _, q in sec)
            for i, j in host.items():
                sec[j][1] += sec[i][1]; sec[i] = [0, 0]
            for (_, (s_red, s_wh)), (w, q) in zip(dots, sec):
                s_wh.set_sizes([K * w]); s_red.set_sizes([K * (q + w) if q else 0])
            km(f"{m / 1000:.1f} km".replace(".", ",")); lost(f"na światłach {R.mmss(red)}")
    moving = [*light, *clock.arts]
    for _, _, done, dots, _, head, km, lost, rings in dyn:
        moving += [done, head, *rings, *km.arts, *lost.arts, *(q for d in dots for q in d[1])]
    return fig, draw, sorted(moving, key=lambda q: q.get_zorder())


def part(args):
    fa, ts, fo = args
    return R.encode(*figure(*fa), ts, fo)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--stats", action="store_true", help="print the figures only")
    a.add_argument("--still", action="store_true", help="picture instead of the video")
    a.add_argument("--hours", default="7-20", help="trips leaving Centrum between these hours"); a = a.parse_args()
    t0 = time.time(); hours = tuple(map(int, a.hours.split("-")))
    src = [*(C.CACHE / f"{n}_{C.DATE}.parquet" for n in ("net_samples", "trips_obs", "intervals", "nearside_runs", "passages")),
           C.OUT / f"movements_{C.DATE}.csv", R.__file__, C.__file__]
    key = ([q[:3] for q in LANES], LINES, T_END, OFF, SHOW, R.START_TOL, R.LIGHT_STOPS, hours, RC.MAP_Y, RC.M_H, [os.path.getmtime(q) for q in src])
    pk = C.CACHE / f"race_out_{C.DATE}.pkl"; old = pickle.loads(pk.read_bytes()) if pk.exists() else (None,)
    if old[0] == key and not a.stats:
        _, lanes, base, mid, im = old
    else:
        n = int(np.clip((psutil.virtual_memory().available / 2**30 - 4) // 2, 1, len(LANES)))      # ~2 GB each, 4 GB stay free
        with ProcessPoolExecutor(n) as ex:
            lanes, txt = zip(*ex.map(lane, [(q, hours) for q in LANES]))
        print("".join(txt), f"averages {time.time() - t0:.0f} s, {n} processes")
        if a.stats:
            return
        q = np.vstack([r["gxy"][(r["gm"] >= -OFF) & (r["gm"] <= SHOW)] for r in lanes]); mid = (q.min(0) + q.max(0)) / 2
        im = RC.city(mid); base = whole_lines(lanes)
        pk.write_bytes(pickle.dumps((key, lanes, base, mid, im)))
    d = f"{int(C.DATE[6:])}.{int(C.DATE[4:6])}.{C.DATE[:4]}"
    fa = (lanes, base, im, mid, f"średni przejazd, {d}, " + "–".join(f"{h}:00" for h in hours))
    if not a.still:
        ts = np.arange(-round((R.RED_S + R.AMBER_S) * R.FPS) * R.SPEED / R.FPS, T_END + R.HOLD_S * R.SPEED, R.SPEED / R.FPS)
        n = int(np.clip((psutil.virtual_memory().available / 2**30 - 4) // 0.6, 1, min(8, (os.cpu_count() or 4) // 2)))
        fo = C.OUT / "anim" / f"ucieczka_{C.DATE}.mp4"
        with tempfile.TemporaryDirectory(dir=C.CACHE) as tmp:
            with ProcessPoolExecutor(n) as ex:
                fs = list(ex.map(part, [(fa, q, os.path.join(tmp, f"p{i}.mp4")) for i, q in enumerate(np.array_split(ts, n))]))
            lst = os.path.join(tmp, "list.txt")
            with open(lst, "w", encoding="utf8") as h:
                h.write("".join(f"file '{f}'\n" for f in fs).replace("\\", "/"))
            subprocess.run([R.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                            "-movflags", "+faststart", str(fo)], check=True)
        print(fo, f"{len(ts) / R.FPS:.0f} s of video, {n} processes, {time.time() - t0:.0f} s"); return
    fig, draw, _ = figure(*fa)
    from PIL import Image
    ims = []
    for t in (T_END / 2, T_END):
        draw(t); fig.canvas.draw(); ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
    o = Image.new("RGB", (ims[0].width * 2, ims[0].height)); [o.paste(m, (n * m.width, 0)) for n, m in enumerate(ims)]
    f = C.OUT / "anim" / f"ucieczka_still_{C.DATE}.png"; o.save(f); print(f, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
