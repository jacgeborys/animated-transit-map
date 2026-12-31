"""
Four-way race of average trams (live GPS) to the stop Centrum: 3 km from the east, north, south and west on ONE map.
Calculation, map and look come from tram_race.py (average trip, red = lights, white = normal dwell).
    TA_DATE=20261209 py -3.11 tram_race_centrum.py [--still] [--stats] [--hours 7-20]
    -> _output/tram/anim/wyscig_centrum_<date>.mp4  |  --still: wyscig_centrum_still_<date>.png (mid-race | finish)
"""
import argparse, contextlib, io, os, pickle, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import psutil
import numpy as np
import matplotlib.patheffects
import matplotlib.pyplot as plt
import tram_race as R
import ta_config as C

R.L = 3000                      # 15 + 18 and 22 + 24 share their whole track from here
R.START_TOL = 25                # 15 and 18 are 20 m apart at the start
# Hoża: median dwell 30 s at 7-9 h, 60 s at 9-19 h, departures locked to a 90 s cycle, lights just after the platform -> red
R.LIGHT_STOPS = {"Hoża": 30}
# name, reference shape (GTFS shape_id: check after a timetable change); clock block: x, y (figure), align
LANES = [("Wschód", "0:20", (0.955, 0.780, "right")), ("Północ", "0:232", (0.235, 0.845, "right")),
         ("Południe", "0:233", (0.955, 0.200, "right")), ("Zachód", "0:189", (0.045, 0.660, "left"))]
FINISH = "Centrum"
MAP_Y = (0.045, 0.885)          # map (figure)
M_H = 7600                      # metres per figure height
K = 9                           # circle area, pt^2 per second
# stop label: x, y shift from the stop (figure), align; default per lane, exceptions per stop
SIDE = {"Wschód": (0.004, -0.026, "left"), "Północ": (0.026, 0, "left"), "Południe": (0.026, 0, "left"), "Zachód": (0.026, -0.006, "left")}
SIDE1 = {("Wschód", "Rondo Waszyngtona"): (0.0, 0.028, "right"), ("Wschód", "Berezyńska"): (0.0, -0.026, "left"), ("Wschód", "Krucza"): (0.014, -0.024, "left"),
         ("Zachód", "Pl. Zawiszy"): (-0.026, 0, "right"), ("Zachód", "Pl. Starynkiewicza"): (0.004, -0.026, "left"), ("Zachód", "Dw. Centralny"): (0.034, 0.028, "right")}
SHORT = {"Muzeum Powstania Warszawskiego": "Muzeum\nPowstania", "Rondo Daszyńskiego": "Rondo\nDaszyńskiego"}


def lane(args):
    """tram_race.load() for one lane (own process); returns its printout too, so the lanes do not mix on screen."""
    one, hours = args; R.LANES = [one]; b = io.StringIO()
    with contextlib.redirect_stdout(b):
        q = R.load(hours)[0]
    return q, b.getvalue()


def place(lanes):
    q = np.vstack([r["gxy"][(r["gm"] >= 0) & (r["gm"] <= R.L)] for r in lanes])
    return (q.min(0) + q.max(0)) / 2


def city(mid):
    """tram_race.city_map() for one north-up map over the full page width."""
    R.GAP, R.XL, R.MAP_Y, R.Y0, R.Y1 = -0.5, (0.5, 0.5), MAP_Y, MAP_Y[0], MAP_Y[0] + R.L / M_H
    p0 = np.array([mid[0], mid[1] - (MAP_Y[1] - MAP_Y[0]) / 2 * M_H])
    return R.city_map(dict(p0=p0, p1=p0 + [0, R.L], look="frame", street="Centrum"), 0)


def figure(lanes, im, mid, label):
    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=R.BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(color=R.INK, va="center", zorder=9), **k})
    halo = dict(path_effects=[matplotlib.patheffects.withStroke(linewidth=2.8, foreground="#d6d4ce")])
    ax.imshow(im[0], extent=(0, 1, *MAP_Y), aspect="auto", zorder=0.5, interpolation="antialiased")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for y in MAP_Y:
        ax.plot([-0.02, 1.02], [y, y], color="#5d5c58", lw=1.1, zorder=1.2)
    T(0.045, 0.980, "Wyścig tramwajów:\n3 km do Centrum", fontsize=26, fontweight=800, va="top", linespacing=1.05)
    T(0.955, 0.975, label, fontsize=11, color=R.INK2, ha="right", va="top")
    yc = sum(MAP_Y) / 2
    GR = np.arange(0, R.L + 1, 10.0)
    dyn = []
    for r, (name, _, (bx, by, ha)) in zip(lanes, LANES):
        px, py = 0.5 + (r["gxy"][:, 0] - mid[0]) / (M_H * 0.8), yc + (r["gxy"][:, 1] - mid[1]) / M_H
        at = lambda m, px=px, py=py, g=r["gm"]: (np.interp(np.clip(m, 0, R.L), g, px), np.interp(np.clip(m, 0, R.L), g, py))
        for lw, al in ((12, 0.05), (10, 0.06), (8.5, 0.08)):
            qx, qy = at(GR); ax.plot(qx + 0.0012, qy - 0.0012, color="#000000", alpha=al, lw=lw, solid_capstyle="round", zorder=1.5)
        ax.plot(*at(GR), color=R.TRACK, lw=6.5, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        named = set()
        for n, m in r["stops"][:-1]:
            if n in named:                 # two platforms of one name (Pl. Zawiszy, 22 / 24): one label
                continue
            named.add(n)
            (dx, dy, h), (qx, qy) = SIDE1.get((name, n), SIDE[name]), at(m)
            T(qx + dx, qy + dy, SHORT.get(n, n), fontsize=10, fontweight=600, ha=h, linespacing=1.0, **halo)
        done, = ax.plot([], [], color="#2b8d96", lw=4, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        # the wait that starts last is drawn on top (z grows with its start time, < 1000 s)
        dots = [(e, [ax.scatter(*[[v] for v in at(e[0])], s=0, c=c, linewidths=lw, edgecolors="#ffffff", zorder=z)
                     for c, lw, z in ((R.RED, 0.7, 5 + e[1] / 1000), ("#ffffff", 0, 5.0005 + e[1] / 1000))]) for e in sorted(r["ev"], key=lambda e: e[1])]
        # a short wait at lights right by a stop: no dot of its own, it widens the red ring of the stop
        host = {}
        for i, (e, _) in enumerate(dots):
            near = [(abs(q[0] - e[0]), j) for j, (q, _) in enumerate(dots) if q[4] == "stop" and abs(q[0] - e[0]) <= 75]
            if e[4] == "light" and e[3] < 10 and near:
                host[i] = min(near)[1]
        head, = ax.plot([], [], marker="s", ms=11, color=R.INK, mec="#ffffff", mew=1.4, zorder=8)
        right = ha == "right"
        T(bx, by, name, fontsize=17, fontweight=800, ha=ha, **halo)
        clock = R.slots(fig, ax, "00:00", bx, by - 0.036, right, dict(fontsize=28, fontweight=800, color=R.INK, va="center", zorder=9, **halo))
        lost = R.slots(fig, ax, "na światłach 0:00", bx, by - 0.066, right, dict(fontsize=11.5, fontweight=700, color=R.RED, va="center", zorder=9, **halo))
        gx = bx + (-0.135 if right else 0.135)
        plus = T(gx - 0.056 if right else gx, by - 0.036, "", fontsize=16, fontweight=700, ha=ha, **halo)
        gap = R.slots(fig, ax, "0:00", gx if right else gx + 0.018, by - 0.036, right,
                      dict(fontsize=16, fontweight=700, color=R.INK, va="center", zorder=9, **halo))
        rings = [ax.scatter([0], [0], s=0, facecolors="none", edgecolors=R.INK, linewidths=2.2, zorder=7) for _ in range(2)]
        dyn.append((r, at, done, dots, host, head, clock, lost, plus, gap, rings))
    fx, fy = np.mean([d[1](R.L) for d in dyn], axis=0)
    T(fx - 0.022, fy + 0.030, FINISH, fontsize=14, fontweight=800, ha="right", **halo)
    for x, c, t in ((0.055, R.RED, "na światłach"), (0.200, "#ffffff", "na przystanku")):
        ax.scatter([x], [0.022], s=65, c=c, edgecolors="#ffffff", linewidths=0.7, zorder=9); T(x + 0.014, 0.022, t, fontsize=10.5, color=R.INK2)
    T(0.955, 0.022, "Dane: GPS ZTM, OpenStreetMap; czas na światłach częściowo szacowany", fontsize=8, color=R.INK2, ha="right")
    win = min(r["T"] for r in lanes)
    light, signal = R.traffic_light(ax)

    def draw(t):
        signal(t / R.SPEED); t = max(t, 0)
        for r, at, done, dots, host, head, clock, lost, plus, gap, rings in dyn:
            tt = min(max(t, 0), r["T"]); m = float(np.interp(tt, r["ts"], r["ms"]))
            done.set_data(*at(np.r_[GR[GR < m], m])); head.set_data(*[[v] for v in at(m)])
            sec = []                                  # [white, red] seconds so far at every wait
            for e, _ in dots:
                el = min(max(tt - e[1], 0), e[2] + e[3]); sec.append([min(el, e[2]), max(el - e[2], 0)])
            red = sum(q for _, q in sec)
            for i, j in host.items():
                sec[j][1] += sec[i][1]; sec[i] = [0, 0]
            for (_, (s_red, s_wh)), (w, q) in zip(dots, sec):
                s_wh.set_sizes([K * w]); s_red.set_sizes([K * (q + w) if q else 0])
            clock(f"{int(tt) // 60:02d}:{int(tt) % 60:02d}"); lost(f"na światłach {R.mmss(red)}")
            on = t >= win < r["T"]                     # live gap to the winner
            plus.set_text("+" if on else ""); gap(R.mmss(int(tt) - int(win)) if on else "    ")
            for n, q in enumerate(rings):              # arrival: two rings spreading from the finish
                f = (t - r["T"] - n * 12) / 36; live = 0 <= f <= 1
                q.set_offsets([at(R.L)]); q.set_sizes([(16 + 56 * f) ** 2 if live else 0]); q.set_alpha((1 - f) if live else 0)
    moving = list(light)
    for _, _, done, dots, _, head, clock, lost, plus, gap, rings in dyn:
        moving += [done, head, plus, *rings, *clock.arts, *lost.arts, *gap.arts, *(q for d in dots for q in d[1])]
    return fig, draw, sorted(moving, key=lambda q: q.get_zorder())


def part(args):
    fa, ts, fo = args
    return R.encode(*figure(*fa), ts, fo)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--stats", action="store_true", help="print the figures only")
    a.add_argument("--still", action="store_true", help="picture instead of the video")
    a.add_argument("--hours", default="7-20", help="trips starting the section between these hours"); a = a.parse_args()
    t0 = time.time()
    R.LANES = [(n, ref, FINISH) for n, ref, _ in LANES]
    # averages + map cached (20 s -> 2 s for layout work); recomputed when the data, scripts or lanes change
    src = [*(C.CACHE / f"{n}_{C.DATE}.parquet" for n in ("net_samples", "trips_obs", "intervals", "nearside_runs", "passages")),
           C.OUT / f"movements_{C.DATE}.csv", R.__file__, C.__file__]
    key = (R.LANES, R.L, R.START_TOL, R.LIGHT_STOPS, a.hours, MAP_Y, M_H, [os.path.getmtime(q) for q in src])
    pk = C.CACHE / f"race_centrum_{C.DATE}.pkl"
    old = pickle.loads(pk.read_bytes()) if pk.exists() else (None,)
    if old[0] == key and not a.stats:
        _, lanes, mid, im = old
    else:
        hours = tuple(map(int, a.hours.split("-")))
        n = int(np.clip((psutil.virtual_memory().available / 2**30 - 4) // 2, 1, len(LANES)))      # ~2 GB each, 4 GB stay free
        with ProcessPoolExecutor(n) as ex:
            lanes, txt = zip(*ex.map(lane, [(q, hours) for q in R.LANES]))
        print("".join(txt), f"averages {time.time() - t0:.0f} s, {n} processes")
        if a.stats:
            return
        mid = place(lanes); im = city(mid); pk.write_bytes(pickle.dumps((key, lanes, mid, im)))
    d = f"{int(C.DATE[6:])}.{int(C.DATE[4:6])}.{C.DATE[:4]}"
    fa = (lanes, im, mid, f"średni przejazd\n{d}, " + "–".join(f"{h}:00" for h in a.hours.split("-")))
    if not a.still:
        ts = np.arange(-round((R.RED_S + R.AMBER_S) * R.FPS) * R.SPEED / R.FPS, max(r["T"] for r in lanes) + R.HOLD_S * R.SPEED, R.SPEED / R.FPS)
        n = int(np.clip((psutil.virtual_memory().available / 2**30 - 4) // 0.6, 1, min(8, (os.cpu_count() or 4) // 2)))
        fo = C.OUT / "anim" / f"wyscig_centrum_{C.DATE}.mp4"
        with tempfile.TemporaryDirectory(dir=C.CACHE) as tmp:
            with ProcessPoolExecutor(n) as ex:
                fs = list(ex.map(part, [(fa, q, os.path.join(tmp, f"p{i}.mp4")) for i, q in enumerate(np.array_split(ts, n))]))
            lst = os.path.join(tmp, "list.txt")
            with open(lst, "w", encoding="utf8") as h:
                h.write("".join(f"file '{f}'\n" for f in fs).replace("\\", "/"))
            subprocess.run([R.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                            "-movflags", "+faststart", str(fo)], check=True)
        print(fo, f"{len(ts) / R.FPS:.0f} s of video, {n} processes, {time.time() - t0:.0f} s"); return
    from PIL import Image
    fig, draw, _ = figure(*fa); ims = []
    for t in (min(r["T"] for r in lanes) * 0.8, max(r["T"] for r in lanes)):
        draw(t); fig.canvas.draw(); ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
    o = Image.new("RGB", (ims[0].width * 2, ims[0].height)); [o.paste(m, (n * m.width, 0)) for n, m in enumerate(ims)]
    f = C.OUT / "anim" / f"wyscig_centrum_still_{C.DATE}.png"; o.save(f); print(f, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
