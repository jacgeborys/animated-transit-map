"""
Pair of static maps, one message each: "skrzyzowania" = circles (average wait at the lights per passing tram), "trasy" =
lines (seconds at the lights per tram and km). ALL waiting at lights = standing before them (GPS) + the
estimated wait for green at near-side platforms, as in tram_race.py. --gps = the first part only (files ..._gps.png; 44 % less).
    TA_DATE=20261209 py -3.11 tram_lights_pair.py [--themes white,white_bud,teal,light,dark] [--gps]
        -> _output/tram/png/<date>/pary_<skrzyzowania|trasy>_<theme>[_gps].png
Tone order of the white themes: streets lighter than the ground, tram lines darker (ground in the middle).
"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import ta_config as C
import bus_anim as BA
import pngs as P
from social_style import bahnschrift
from tram_lights_map import MAP_AX, STREETS, VIEW, prepare

K = 13                                    # circle area, pt^2 per second
MIN_S, MIN_TRAMS, LABEL_S = 2, 100, {False: 20, True: 30}    # circles: shortest wait drawn, least trams a day, number inside from
CLASSES = {5: [15, 30, 45, 60], 4: [20, 40, 60]}                          # s/km limits by number of colours in the ramp
WIDTHS = {5: [3.2, 4.0, 5.3, 6.7, 8.2], 4: [3.2, 4.6, 6.2, 8.0]}
# track = the line on the circle map; ramp = classes on the line map (calm -> worst)
# bg = page, map = ground of the map, bld = buildings (None: left out), dots = circle colour from 2 s to LABEL_S and more
WHITE = dict(bg="#faf8f5", map="#e8e5de", water="#b9d0df", green="#d3dfc8", road="#ffffff", ink="#15171c", ink2="#55585e", rule="#8d8b85",
             track="#2b3740", edge="#ffffff", dots=["#f4a698", "#e8574f", "#cf0a1c"], ring="#ffffff",
             ramp=["#b3c0c6", "#efad4e", "#e5692a", "#c8141f", "#520614"])      # strictly light -> dark
THEMES = {
    "white": WHITE,
    "white_bud": {**WHITE, "bld": "#dcd8cf"},
    "teal": dict(bg="#cfcdc7", water="#b4c4cf", green="#c6ccbe", road="#dbd9d3", ink="#15171c", ink2="#4c4f55", rule="#5d5c58",
                 track="#1f8490", edge="#f7f5f0", dot="#c4121f", ring="#ffffff", ramp=["#1f8490", "#f6b04a", "#dd2a2a", "#560816"]),
    "light": dict(bg="#f4f2ed", water="#cddce6", green="#e5eadd", road="#e2dfd8", ink="#15171c", ink2="#55585e", rule="#8d8b85",
                  track="#26323b", edge="#ffffff", dot="#e2182c", ring="#ffffff", ramp=["#98a5ab", "#f7a83c", "#e2262c", "#5b0717"]),
    "dark": dict(bg="#0f1522", water="#1a2c42", green="#13201f", road="#1f2938", ink="#f4f3ef", ink2="#a9b1bd", rule="#3b4658",
                 track="#22b8cc", edge="#0f1522", dot="#ff4256", ring="#0f1522", ramp=["#1c8696", "#ffd45c", "#ff8b33", "#ff3350"]),
}


def render(args):
    name, seg, J, near = args; S = THEMES[name]; nc = len(S["ramp"]); cls, wd = CLASSES[nc], WIDTHS[nc]
    HEAD = bahnschrift(); plt.rcParams["font.family"] = HEAD; out = []
    fig = plt.figure(figsize=(8, 10), dpi=200, facecolor=S["bg"]); ax = fig.add_axes(MAP_AX); ax.axis("off"); ax.set_aspect("equal")
    cx, cy, h = VIEW; w = h * (MAP_AX[2] * 8) / (MAP_AX[3] * 10); bd = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    ax.set_xlim(bd[0], bd[2]); ax.set_ylim(bd[1], bd[3])
    P.context_layers(bd).plot(ax=ax, color=S["water"], linewidth=0, zorder=1, aspect=None)
    ax.add_patch(plt.Rectangle((bd[0], bd[1]), w, h, color=S.get("map", S["bg"]), lw=0, zorder=0))
    white = "map" in S                                     # white streets need the middle class too, to read as a street grid
    for q, a in BA.draw_roads(ax, bd).items():
        a.set_color(S["road"]); a.set_visible(q <= (4 if white else 3))
        if white:
            a.set_linewidth({1: 3.0, 2: 2.6, 3: 1.8, 4: 0.9}.get(int(q), 0.5))
    for key, a in BA.basemap_layers(fig, ax, bd, ("parks", "bld") if S.get("bld") else ("parks",)).items():
        im = np.asarray(a.get_array()).copy(); im[:, :, :3] = to_rgb(S["green" if key == "parks" else "bld"]); a.set_data(im)
    ramp = LinearSegmentedColormap.from_list("dots", S["dots"] if "dots" in S else [S["dot"]] * 2)
    dot = lambda v: ramp((v - MIN_S) / (LABEL_S[near] - MIN_S))       # full colour exactly where the numbers start
    for y in (MAP_AX[1], MAP_AX[1] + MAP_AX[3]):
        fig.add_artist(plt.Line2D([0, 1], [y, y], color=S["rule"], lw=1.1, zorder=11))
    halo = [pe.withStroke(linewidth=3, foreground=S.get("map", S["bg"]))]
    for nm, x, y, off, ha in STREETS:
        ax.annotate(nm, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=12, fontweight=600, color=S["ink"],
                    path_effects=halo, zorder=9)
    fig.text(0.95, 0.975, f"{int(C.DATE[6:])}.{int(C.DATE[4:6])}.{C.DATE[:4]}, cały dzień", fontsize=11, color=S["ink2"], ha="right", va="top")
    fig.text(0.05, 0.025, "Dane: GPS ZTM, OpenStreetMap; " + ("czas na światłach częściowo szacowany" if near else "postój przed sygnalizacją"), fontsize=9, color=S["ink2"], va="center")
    lx = fig.add_axes([0, 0, 1, 1], zorder=10); lx.axis("off"); lx.set_xlim(0, 1); lx.set_ylim(0, 1)
    base = set(ax.get_children()) | set(lx.get_children())
    title = fig.text(0.05, 0.978, "", fontsize=27, fontweight=700, va="top", color=S["ink"], linespacing=1.05)
    L = [q["xy"] for q in seg]
    lines = lambda col, lw, z: ax.add_collection(LineCollection(L, colors=col, linewidths=lw, capstyle="round", joinstyle="round", zorder=z))

    def save(kind, t):
        title.set_text(t); C.PNG.mkdir(parents=True, exist_ok=True); fo = C.PNG / f"pary_{kind}_{name}{'_gps' * (not near)}.png"; fig.savefig(fo, facecolor=S["bg"]); out.append(str(fo))
        for a in [*ax.get_children(), *lx.get_children()]:
            if a not in base:
                a.remove()
    # 1. intersections
    lines(S["edge"], 5.0, 4); lines(S["track"], 3.4, 5)
    for r in J[(J.wait >= MIN_S) & (J.n >= MIN_TRAMS)].sort_values("wait").itertuples():          # biggest on top: numbers stay readable
        if bd[0] < r.x < bd[2] and bd[1] < r.y < bd[3]:
            ax.scatter([r.x], [r.y], s=K * r.wait, c=[dot(r.wait + 0.5)], alpha=1 if "dots" in S else 0.9, edgecolors=S["ring"], linewidths=0.8, zorder=7)
            if r.wait >= LABEL_S[near] - 0.5:
                ax.text(r.x, r.y, f"{r.wait:.0f}", color="#ffffff", fontsize=min(13, 6 + r.wait / 7), fontweight=700, ha="center",
                        va="center_baseline", zorder=8)
    lx.text(0.60, 0.940, "średni postój tramwaju, sekundy", fontsize=10.5, color=S["ink2"], va="center")
    for x, v in ((0.615, 5), (0.705, 20), (0.81, 40)):
        lx.scatter([x], [0.910], s=K * v, c=[dot(v)], edgecolors=S["ring"], linewidths=0.8)
        lx.text(x + 0.012 + np.sqrt(K * v) / 2 / 576, 0.910, str(v), fontsize=11, color=S["ink2"], va="center")
    save("skrzyzowania", "Czas na światłach\nna skrzyżowaniach")
    # 2. routes
    seg = sorted(seg, key=lambda q: np.nan_to_num(q["v"])); L[:] = [q["xy"] for q in seg]
    cl = np.digitize([np.nan_to_num(q["v"]) for q in seg], cls)
    lines(S["edge"], [wd[q] + 1.6 for q in cl], 4); lines([S["ramp"][q] for q in cl], [wd[q] for q in cl], 5)
    lx.text(0.60, 0.940, "sekundy postoju na 1 km trasy", fontsize=10.5, color=S["ink2"], va="center")
    for i, c in enumerate(S["ramp"]):
        lx.add_patch(plt.Rectangle((0.60 + i * 0.35 / nc, 0.914), 0.35 / nc, 0.012, color=c, lw=0))
        if i:
            lx.text(0.60 + i * 0.35 / nc, 0.903, str(cls[i - 1]), fontsize=10.5, color=S["ink2"], ha="center", va="center")
    save("trasy", "Czas na światłach\nna 1 km trasy")
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument("--themes", default="white,white_bud"); a.add_argument("--gps", action="store_true"); a = a.parse_args(); a.near = not a.gps
    seg, J, _, _ = prepare(near=a.near)
    print("s/km p50/75/90/95:", np.nanpercentile([q["v"] for q in seg], [50, 75, 90, 95]).round())
    print(J[J.n >= MIN_TRAMS].sort_values("wait", ascending=False).head(12)[["name", "n", "wait"]].round(0).to_string())
    print("classes:", np.bincount(np.digitize([np.nan_to_num(q["v"]) for q in seg], CLASSES[5])))
    th = a.themes.split(",")
    with ProcessPoolExecutor(min(3, len(th))) as ex:
        for f in ex.map(render, [(t, seg, J, a.near) for t in th]):
            print(*f, sep="\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
