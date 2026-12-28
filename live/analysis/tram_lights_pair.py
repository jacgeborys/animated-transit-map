"""
Pair of static maps, one message each: "skrzyzowania" = circles (average wait at the lights per passing tram), "trasy" =
lines (seconds at the lights per tram and km). Default: only standing BEFORE the lights by GPS. --near adds the estimated
wait for green at near-side platforms, as in tram_race.py (files ..._razem.png); without it 44 % of the time is missing.
    TA_DATE=20261209 py -3.11 tram_lights_pair.py [--themes teal,light,dark] [--near]
        -> _output/tram/png/<date>/pary_<skrzyzowania|trasy>_<theme>[_razem].png
Calm background on purpose: no buildings, main streets only.
"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
import ta_config as C
import bus_anim as BA
import pngs as P
from social_style import bahnschrift
from tram_lights_map import MAP_AX, STREETS, VIEW, prepare

K = 13                                    # circle area, pt^2 per second
MIN_S, MIN_TRAMS, LABEL_S = 2, 100, {False: 20, True: 30}    # circles: shortest wait drawn, least trams a day, number inside from
CLASSES, WIDTHS = {False: [15, 30, 45], True: [20, 40, 60]}, [3.2, 4.6, 6.2, 8.0]     # s/km without / with --near
# track = the line on the circle map; ramp = classes on the line map (calm -> worst)
THEMES = {
    "teal": dict(bg="#cfcdc7", water="#b4c4cf", green="#c6ccbe", road="#dbd9d3", ink="#15171c", ink2="#4c4f55", rule="#5d5c58",
                 track="#1f8490", edge="#f7f5f0", dot="#c4121f", ring="#ffffff", ramp=["#1f8490", "#f6b04a", "#dd2a2a", "#560816"]),
    "light": dict(bg="#f4f2ed", water="#cddce6", green="#e5eadd", road="#e2dfd8", ink="#15171c", ink2="#55585e", rule="#8d8b85",
                  track="#26323b", edge="#ffffff", dot="#e2182c", ring="#ffffff", ramp=["#98a5ab", "#f7a83c", "#e2262c", "#5b0717"]),
    "dark": dict(bg="#0f1522", water="#1a2c42", green="#13201f", road="#1f2938", ink="#f4f3ef", ink2="#a9b1bd", rule="#3b4658",
                 track="#22b8cc", edge="#0f1522", dot="#ff4256", ring="#0f1522", ramp=["#1c8696", "#ffd45c", "#ff8b33", "#ff3350"]),
}


def render(args):
    name, seg, J, near = args; cls = CLASSES[near]
    S = THEMES[name]; HEAD = bahnschrift(); plt.rcParams["font.family"] = HEAD; out = []
    fig = plt.figure(figsize=(8, 10), dpi=200, facecolor=S["bg"]); ax = fig.add_axes(MAP_AX); ax.axis("off"); ax.set_aspect("equal")
    cx, cy, h = VIEW; w = h * (MAP_AX[2] * 8) / (MAP_AX[3] * 10); bd = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    ax.set_xlim(bd[0], bd[2]); ax.set_ylim(bd[1], bd[3])
    P.context_layers(bd).plot(ax=ax, color=S["water"], linewidth=0, zorder=1, aspect=None)
    for q, a in BA.draw_roads(ax, bd).items():
        a.set_color(S["road"]); a.set_visible(q <= 3)
    for a in BA.basemap_layers(fig, ax, bd, ("parks",)).values():
        im = np.asarray(a.get_array()).copy(); im[:, :, :3] = to_rgb(S["green"]); a.set_data(im)
    for y in (MAP_AX[1], MAP_AX[1] + MAP_AX[3]):
        fig.add_artist(plt.Line2D([0, 1], [y, y], color=S["rule"], lw=1.1, zorder=11))
    halo = [pe.withStroke(linewidth=3, foreground=S["bg"])]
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
        title.set_text(t); C.PNG.mkdir(parents=True, exist_ok=True); fo = C.PNG / f"pary_{kind}_{name}{'_razem' * near}.png"; fig.savefig(fo, facecolor=S["bg"]); out.append(str(fo))
        for a in [*ax.get_children(), *lx.get_children()]:
            if a not in base:
                a.remove()
    # 1. intersections
    lines(S["edge"], 5.0, 4); lines(S["track"], 3.4, 5)
    for r in J[(J.wait >= MIN_S) & (J.n >= MIN_TRAMS)].sort_values("wait").itertuples():          # biggest on top: numbers stay readable
        if bd[0] < r.x < bd[2] and bd[1] < r.y < bd[3]:
            ax.scatter([r.x], [r.y], s=K * r.wait, c=S["dot"], alpha=0.9, edgecolors=S["ring"], linewidths=0.8, zorder=7)
            if r.wait >= LABEL_S[near] - 0.5:
                ax.text(r.x, r.y, f"{r.wait:.0f}", color="#ffffff", fontsize=min(13, 6 + r.wait / 7), fontweight=700, ha="center",
                        va="center_baseline", zorder=8)
    lx.text(0.60, 0.940, "średni postój tramwaju, sekundy", fontsize=10.5, color=S["ink2"], va="center")
    for x, v in ((0.615, 5), (0.705, 20), (0.81, 40)):
        lx.scatter([x], [0.910], s=K * v, c=S["dot"], edgecolors=S["ring"], linewidths=0.8)
        lx.text(x + 0.012 + np.sqrt(K * v) / 2 / 576, 0.910, str(v), fontsize=11, color=S["ink2"], va="center")
    save("skrzyzowania", "Czas na światłach\nna skrzyżowaniach")
    # 2. routes
    seg = sorted(seg, key=lambda q: np.nan_to_num(q["v"])); L[:] = [q["xy"] for q in seg]
    cl = np.digitize([np.nan_to_num(q["v"]) for q in seg], cls)
    lines(S["edge"], [WIDTHS[q] + 1.6 for q in cl], 4); lines([S["ramp"][q] for q in cl], [WIDTHS[q] for q in cl], 5)
    lx.text(0.60, 0.940, "sekundy postoju na 1 km trasy", fontsize=10.5, color=S["ink2"], va="center")
    for i, c in enumerate(S["ramp"]):
        lx.add_patch(plt.Rectangle((0.60 + i * 0.0875, 0.914), 0.0875, 0.012, color=c, lw=0))
        if i:
            lx.text(0.60 + i * 0.0875, 0.903, str(cls[i - 1]), fontsize=10.5, color=S["ink2"], ha="center", va="center")
    save("trasy", "Czas na światłach\nna 1 km trasy")
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument("--themes", default="teal,light,dark"); a.add_argument("--near", action="store_true"); a = a.parse_args()
    seg, J, _, _ = prepare(near=a.near)
    print("s/km p50/75/90/95:", np.nanpercentile([q["v"] for q in seg], [50, 75, 90, 95]).round())
    print(J[J.n >= MIN_TRAMS].sort_values("wait", ascending=False).head(12)[["name", "n", "wait"]].round(0).to_string())
    print("classes:", np.bincount(np.digitize([np.nan_to_num(q["v"]) for q in seg], CLASSES[a.near])))
    th = a.themes.split(",")
    with ProcessPoolExecutor(min(3, len(th))) as ex:
        for f in ex.map(render, [(t, seg, J, a.near) for t in th]):
            print(*f, sep="\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
