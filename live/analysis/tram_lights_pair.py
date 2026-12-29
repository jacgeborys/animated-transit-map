"""
Set of static maps, one message each: "skrzyzowania" = circles (average wait at the lights per passing tram), "lacznie" = circles (hours
a day of all trams together), "trasy" =
lines (seconds at the lights per tram and km, smooth along the track, colour + width). ALL waiting at lights = standing before them (GPS) + the
estimated wait for green at near-side platforms, as in tram_race.py. --gps = the first part only (files ..._gps.png; 44 % less).
    TA_DATE=20261209 py -3.11 tram_lights_pair.py [--gps]
        -> _output/tram/png/<date>/pary_<skrzyzowania|lacznie|trasy>_white[_gps].png
..._bez_linii = the two circle maps without the junctions where tram lines cross, join or split (grey rings there); same circle sizes.
..._kolory = both kinds on one map in two colours: tram crossings light grey and underneath, all other junctions red; only the size shows the value.
Also prints the stretches between tram crossings with the most hours at lights (chains of small waits no circle shows).
Tone order: streets lighter than the ground, tram lines darker (ground in the middle).
"""
import argparse, sys
import numpy as np
import pandas as pd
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
from tram_lights_map import MAP_AX, VIEW, prepare

K = 13                                    # circle area, pt^2 per second
MIN_S, MIN_TRAMS, LABEL_S = 2, 100, {False: 20, True: 30}    # circles: shortest wait drawn, least trams a day, number inside from
TOP, LW = 70, (2.8, 8.0)                   # line map: s/km where the colour scale ends; line width at 0 and at TOP
KIND = {True: "#b4b9bf", False: "#d10f1f"}  # two-colour maps: tram crossing / other junction
ALPHA = {True: 0.93, False: 0.78}                               # ... fill of their circles (rim and numbers stay solid)
LABEL_H2 = 5                               # the same without tram crossings
K_H, MIN_H, LABEL_H = 26, 0.3, 10          # total map: circle area per hour, smallest circle, number inside from (hours a day)
BEND_M = 120                              # street names follow the track smoothed by this much (gaussian sigma)
FS = 7.5                                  # street names, pt
# track = the line on the circle map; ramp = classes on the line map (calm -> worst)
# bg = page, map = ground of the map, dots = circle colour from 2 s to LABEL_S and more
S = dict(bg="#faf8f5", map="#e8e5de", water="#b9d0df", green="#d3dfc8", road="#ffffff", ink="#15171c", ink2="#55585e", rule="#8d8b85",
         track="#2b3740", edge="#ffffff", dots=["#f4a698", "#e8574f", "#cf0a1c"], ring="#ffffff",
         # cyan -> orange THROUGH pale aqua and cream: a direct mix of the two is a dirty grey
         # lightest -> darkest (L 85 -> 18); the pale end needs the dark outline on the light ground
         ramp=["#86e3f0", "#c9dfc0", "#fbc65c", "#ff9238", "#ea4630", "#c60f43", "#560a38"], outline="#6f8790")


# street names run along the track: point on it, side of the line (dx, dy)[, points closer (-) or further (+)]
NAMES = [("Grójecka", 634631, 483843, (-1, 1)), ("Marszałkowska", 637824, 485810, (1, 1)), ("Sobieskiego", 639812, 482555, (1, 1)),
         ("Targowa", 639320, 489135, (-1, -1)), ("Marymoncka", 633218, 493043, (1, 1)), ("Grochowska", 643423, 488333, (1, 1)),
         ("Al. Jerozolimskie", 638610, 487259, (-1, 1)), ("Al. Solidarności", 637680, 488735, (1, -1)),
         ("Wołoska", 636780, 482750, (-1, 0)), ("Jagiellońska", 637350, 491780, (1, 1)), ("Połczyńska", 631620, 485865, (1, -1)),
         ("Powstańców Śląskich", 630720, 486950, (1, 0)), ("Broniewskiego", 633800, 490825, (-1, -1)), ("Obozowa", 633090, 488582, (0, 1)),
         ("Puławska", 638340, 482600, (1, 0)), ("Okopowa", 634965, 488610, (-1, 0), -4)]


def street_names(ax, off, ptm, halo, dots=None):
    """Names bent along the tracks, off points beside the line: letter by letter on the smoothed track (BEND_M: only the rough
    curve, no wobble), on the straightest route through the point (others may turn off).
    dots = circles (x, y, radius in m): a name moves out from off only as far as it needs to clear them."""
    from scipy.ndimage import gaussian_filter1d
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet", columns=["shape_id", "m", "x", "y"]).sort_values(["shape_id", "m"])
    kw = dict(fontsize=FS, fontweight=600, color=S["ink"], ha="center", va="baseline", rotation_mode="anchor")
    rr = ax.figure.canvas.get_renderer(); px = ax.figure.dpi / 72

    def width(t):                                                        # points, trailing space counted
        a = ax.text(0, 0, t + ".", **kw); w = a.get_window_extent(rr).width / px; a.remove(); return w
    for nm, x, y, side, *extra in NAMES:
        w0 = width(""); ends = np.array([width(nm[:k]) - w0 + 0.3 * k for k in range(len(nm) + 1)]); half = ends[-1] / 2 * ptm
        d = np.hypot(ns.x - x, ns.y - y); near = ns.loc[d.groupby(ns.shape_id).idxmin()]; near = near[d[near.index] < d.min() + 30]
        ps = [ns.loc[(ns.shape_id == q.shape_id) & (ns.m - q.m).abs().le(half + 2 * BEND_M), ["x", "y"]].to_numpy() for q in near.itertuples()]
        p = max(ps, key=lambda v: np.hypot(*(v[-1] - v[0])))
        p = p if p[-1, 0] >= p[0, 0] else p[::-1]                        # read from left to right
        c = gaussian_filter1d(p, BEND_M / 10, axis=0, mode="nearest"); u = np.gradient(c, axis=0); u /= np.hypot(*u.T)[:, None]
        nrm = np.c_[-u[:, 1], u[:, 0]]; sg = 1 if nrm[len(c) // 2] @ side > 0 else -1; k0 = np.hypot(*(c - [x, y]).T).argmin()
        r = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]; mid = abs(r - r[k0]) < half
        push = max((((p - c) * nrm).sum(1) * sg)[mid].max(), 0)          # where the real track bulges towards the text
        base = c
        for o in np.arange(off, off + 14, 0.5) + sum(extra):
            c = base + sg * nrm * (o * ptm + push); r = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
            at = r[k0] - half + (ends[:-1] + ends[1:]) / 2 * ptm
            if dots is None:
                break
            q = np.c_[np.interp(at, r, c[:, 0]), np.interp(at, r, c[:, 1])]
            if (np.hypot(q[:, None, 0] - dots[None, :, 0], q[:, None, 1] - dots[None, :, 1]) - dots[None, :, 2]).min() > (0.5 * FS + 1) * ptm:
                break
        assert at[0] > 0 and at[-1] < r[-1], nm
        for fx, z in ((halo, 8.8), ([], 9)):                             # all halos first, or they would cut the next letter
            for ch, a in zip(nm, at):
                q, t = (np.array([np.interp(a, r, v[:, k]) for k in (0, 1)]) for v in (c, u))
                t = t / np.hypot(*t); q = q - np.array([-t[1], t[0]]) * 0.35 * FS * ptm
                ax.text(*q, ch, rotation=np.degrees(np.arctan2(t[1], t[0])), path_effects=fx, zorder=z, **kw)


def render(seg, J, near):
    heat = LinearSegmentedColormap.from_list("heat", S["ramp"])
    HEAD = bahnschrift(); plt.rcParams["font.family"] = HEAD; out = []
    fig = plt.figure(figsize=(8, 10), dpi=200, facecolor=S["bg"]); ax = fig.add_axes(MAP_AX); ax.axis("off"); ax.set_aspect("equal")
    cx, cy, h = VIEW; w = h * (MAP_AX[2] * 8) / (MAP_AX[3] * 10); bd = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    ax.set_xlim(bd[0], bd[2]); ax.set_ylim(bd[1], bd[3])
    P.context_layers(bd).plot(ax=ax, color=S["water"], linewidth=0, zorder=1, aspect=None)
    ax.add_patch(plt.Rectangle((bd[0], bd[1]), w, h, color=S["map"], lw=0, zorder=0))
    for q, a in BA.draw_roads(ax, bd).items():
        a.set_color(S["road"]); a.set_visible(q <= 4)
        a.set_linewidth({1: 3.0, 2: 2.6, 3: 1.8, 4: 0.9}.get(int(q), 0.5))
    for a in BA.basemap_layers(fig, ax, bd, ("parks",)).values():
        im = np.asarray(a.get_array()).copy(); im[:, :, :3] = to_rgb(S["green"]); a.set_data(im)
    ramp = LinearSegmentedColormap.from_list("dots", S["dots"])
    for y in (MAP_AX[1], MAP_AX[1] + MAP_AX[3]):
        fig.add_artist(plt.Line2D([0, 1], [y, y], color=S["rule"], lw=1.1, zorder=11))
    halo = [pe.Stroke(linewidth=2.2, foreground=S["map"])]
    fig.text(0.95, 0.975, f"{int(C.DATE[6:])}.{int(C.DATE[4:6])}.{C.DATE[:4]}, cały dzień", fontsize=11, color=S["ink2"], ha="right", va="top")
    fig.text(0.05, 0.025, "Dane: GPS ZTM, OpenStreetMap; " + ("czas na światłach częściowo szacowany" if near else "postój przed sygnalizacją"), fontsize=9, color=S["ink2"], va="center")
    lx = fig.add_axes([0, 0, 1, 1], zorder=10); lx.axis("off"); lx.set_xlim(0, 1); lx.set_ylim(0, 1)
    base = set(ax.get_children()) | set(lx.get_children())
    title = fig.text(0.05, 0.978, "", fontsize=27, fontweight=700, va="top", color=S["ink"], linespacing=1.05)
    L = [q["xy"] for q in seg]
    lines = lambda col, lw, z: ax.add_collection(LineCollection(L, colors=col, linewidths=lw, capstyle="round", joinstyle="round", zorder=z))

    def save(kind, t):
        title.set_text(t); title.set_fontsize(27); wd = title.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
        title.set_fontsize(27 * min(1, 0.535 / wd)); C.PNG.mkdir(parents=True, exist_ok=True); fo = C.PNG / f"pary_{kind}_white{'_gps' * (not near)}.png"; fig.savefig(fo, facecolor=S["bg"]); out.append(str(fo))
        for a in [*ax.get_children(), *lx.get_children()]:
            if a not in base:
                a.remove()
    # 1. intersections
    def circles(x, y, v, k, vmin, full, legend, ticks, rings=None, kind=None):
        """Circles with area k * v (pt^2), pale -> full red at `full` = where the numbers start; names and legend to match."""
        ok = (x > bd[0]) & (x < bd[2]) & (y > bd[1]) & (y < bd[3]); col = lambda q: ramp((q - vmin) / (full - vmin))
        street_names(ax, 9, w / 576, halo, np.c_[x, y, np.sqrt(k * v) / 2 * w / 576])
        lines(S["edge"], 5.0, 4); lines(S["track"], 3.4, 5)
        kd = np.full(len(x), None) if kind is None else kind
        for a, b, q, t in sorted(zip(x[ok], y[ok], v[ok], kd[ok]), key=lambda z: z[2]):          # biggest on top: numbers stay readable
            ax.scatter([a], [b], s=k * q, c=[col(q + 0.5) if t is None else (*to_rgb(KIND[bool(t)]), ALPHA[bool(t)])], edgecolors=S["ring"], linewidths=0.8, zorder=6.5 if t else 7)     # +0.5: 29.5 is shown as 30
            if round(q) >= full:
                ax.text(a, b, f"{q:.0f}", color=S["ink"] if t else "#ffffff", path_effects=[pe.withStroke(linewidth=1.6, foreground=KIND[True])] if t else [], fontsize=min(13, 6 + k * q / K / 7), fontweight=700, ha="center", va="center_baseline",
                        zorder=8)
        if kind is not None:                                             # colour key: a panel in the empty south-west corner of the map
            lx.add_patch(plt.Rectangle((0.035, 0.066), 0.405, 0.066, color=S["bg"], ec="none", lw=0))
            for yk, t, nm in ((0.1145, False, "zwykłe skrzyżowania"), (0.0835, True, "skrzyżowania linii tramwajowych")):
                lx.scatter([0.06], [yk], s=150, c=[(*to_rgb(KIND[t]), ALPHA[t])], edgecolors=S["ring"], linewidths=0.8)
                lx.text(0.083, yk, nm, fontsize=12.5, fontweight=600, color=S["ink"], va="center")
        if rings is not None:
            ring = dict(s=26, facecolors=S["map"], edgecolors="#7d8388", linewidths=1.3)
            ax.scatter(*rings.T, zorder=6, **ring); lx.scatter([0.615], [0.025], **ring)
            lx.text(0.632, 0.025, "skrzyżowanie linii tramwajowych (pominięte)", fontsize=9, color=S["ink2"], va="center")
        lx.text(0.60, 0.940, legend, fontsize=10.5, color=S["ink2"], va="center")
        for a, q in zip((0.615, 0.705, 0.81), ticks):
            lx.scatter([a], [0.910], s=k * q, **(dict(c=[col(q)], edgecolors=S["ring"], linewidths=0.8) if kind is None else dict(facecolors="none", edgecolors=S["ink2"], linewidths=1.2)))
            lx.text(a + 0.012 + np.sqrt(k * q) / 2 / 576, 0.910, str(q), fontsize=11, color=S["ink2"], va="center")
    q = J[(J.wait >= MIN_S) & (J.n >= MIN_TRAMS)]
    circles(*(q[c].to_numpy(float) for c in ("x", "y", "wait")), K, MIN_S, LABEL_S[near], "średni postój tramwaju, sekundy", (5, 20, 40))
    save("skrzyzowania", "Czas na światłach\nna skrzyżowaniach")
    q0 = q[~q.cross]; rg = q.loc[q.cross, ["x", "y"]].to_numpy(float)
    if near:
        circles(*(q0[c].to_numpy(float) for c in ("x", "y", "wait")), K, MIN_S, LABEL_S[near], "średni postój tramwaju, sekundy", (5, 20, 40), rg)
        save("skrzyzowania_bez_linii", "Czas na światłach\npoza skrzyżowaniami linii")
        circles(*(q[c].to_numpy(float) for c in ("x", "y", "wait")), K, MIN_S, LABEL_S[near], "średni postój tramwaju, sekundy", (5, 20, 40), kind=q.cross.to_numpy())
        save("skrzyzowania_kolory", "Czas na światłach\nna skrzyżowaniach")
    # 1b. the same junctions, all trams of the day together: tram_h of movements_<date>.csv = the hours quoted in the post
    if near:
        q = pd.read_csv(C.OUT / f"movements_{C.DATE}.csv").groupby("j").agg(x=("x", "first"), y=("y", "first"), h=("tram_h", "sum")); q = q[(q.h >= MIN_H) & q.index.isin(J.attrs["lit"])]
        circles(*(q[c].to_numpy(float) for c in ("x", "y", "h")), K_H, MIN_H, LABEL_H, "wszystkie tramwaje, godziny na dobę", (1, 5, 20))
        save("lacznie", "Łączny czas na światłach\nna skrzyżowaniach")
        circles(*(q[c].to_numpy(float) for c in ("x", "y", "h")), K_H, MIN_H, LABEL_H2, "wszystkie tramwaje, godziny na dobę", (1, 5, 20), kind=q.index.isin(J.attrs["cross"]))
        save("lacznie_kolory", "Łączny czas na światłach\nna skrzyżowaniach")
        q = q[~q.index.isin(J.attrs["cross"])]
        circles(*(q[c].to_numpy(float) for c in ("x", "y", "h")), K_H, MIN_H, LABEL_H2, "wszystkie tramwaje, godziny na dobę", (1, 5, 20), rg)
        save("lacznie_bez_linii", "Łączny czas na światłach\npoza skrzyżowaniami linii")
    # 2. routes
    street_names(ax, 11, w / 576, halo)
    P2 = np.concatenate([np.stack([q["xy"][:-1], q["xy"][1:]], 1) for q in seg])           # one little piece per 10 m of track
    v = np.concatenate([(q["smooth"][:-1] + q["smooth"][1:]) / 2 for q in seg]); f = np.clip(np.nan_to_num(v) / TOP, 0, 1)
    o = np.argsort(f); P2, f = P2[o], f[o]; lw = LW[0] + (LW[1] - LW[0]) * f
    ax.add_collection(LineCollection(P2, colors=S["outline"], linewidths=lw + 1.6, capstyle="round", zorder=4))
    ax.add_collection(LineCollection(P2, colors=heat(f), linewidths=lw, capstyle="round", zorder=5))
    lx.text(0.60, 0.944, "sekundy postoju na 1 km trasy", fontsize=10.5, color=S["ink2"], va="center")
    x = np.linspace(0.605, 0.945, 300); t = np.linspace(0, 1, 300)
    lx.add_collection(LineCollection(np.stack([np.c_[x[:-2], x[:-2] * 0 + 0.922], np.c_[x[2:], x[2:] * 0 + 0.922]], 1), colors=heat(t[1:-1]),
                                     linewidths=(LW[0] + (LW[1] - LW[0]) * t[1:-1]) * 1.25, capstyle="butt"))
    for k in (0, 20, 40, TOP):
        lx.text(0.605 + 0.34 * k / TOP, 0.905, f"{k}+" if k == TOP else str(k), fontsize=10.5, color=S["ink2"], ha="center", va="center")
    save("trasy", "Czas na światłach\nna 1 km trasy")
    return out


def stretches(J):
    """Hours at lights per stretch between tram crossings (crossings themselves left out). s = seconds per tram over the whole stretch."""
    from scipy.spatial import cKDTree
    m = pd.read_csv(C.OUT / f"movements_{C.DATE}.csv"); m = m[m.j.isin(J.attrs["lit"])]; m["est"] = m.plat_wait_s * m.trams / 3600
    q = m.groupby("j").agg(name=("name", "first"), x=("x", "first"), y=("y", "first"), h=("tram_h", "sum"), est=("est", "sum"), trams=("trams", "sum"))
    cr = q.index.isin(J.attrs["cross"]); print(f"at tram crossings {q.h[cr].sum():.0f} h ({cr.sum()} lights), elsewhere {q.h[~cr].sum():.0f} h ({(~cr).sum()})")
    q = q[~cr].copy(); q["s"] = q.h * 3600 / q.trams; E = J.attrs["edges"]
    D = np.array([cKDTree(e).query(q[["x", "y"]].to_numpy())[0] for e in E]); q["edge"] = D.argmin(0); q = q[D.min(0) < 60]
    g = q.groupby("edge").agg(h=("h", "sum"), est=("est", "sum"), s=("s", "sum"), lights=("h", "size"), trams=("trams", "median"),
                              top=("h", lambda v: " + ".join(q.name[v.nlargest(3).index])))
    g.insert(4, "km", [np.hypot(*np.diff(E[i], axis=0).T).sum() / 1000 for i in g.index])
    print(g.nlargest(14, "h").round(1).to_string(index=False))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--gps", action="store_true"); a = a.parse_args(); a.near = not a.gps
    seg, J, _, _ = prepare(near=a.near)
    print("s/km p50/75/90/95:", np.nanpercentile([q["v"] for q in seg], [50, 75, 90, 95]).round())
    print(J[J.n >= MIN_TRAMS].sort_values("wait", ascending=False).head(12)[["name", "n", "wait"]].round(0).to_string())
    if a.near:
        stretches(J)
    print(*render(seg, J, a.near), sep="\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
