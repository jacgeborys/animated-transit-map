"""
Static map "where trams stand at traffic lights": every stretch between tram junctions in ONE colour (seconds at lights per
tram and km, both directions together) + circles at the worst junctions (average wait per passing tram, number inside).
    TA_DATE=20261209 py -3.11 tram_lights_map.py [--pal ember,focus,cream,teal] [--stats]
        -> _output/tram/png/<date>/swiatla_odcinki_<palette>.png
Same stand-still rules as tram_race.py: a wait counts as lights only with a signal <= 150 m ahead; first / last 400 m of
every trip (loops, layover) are left out; near-side platform wait = estimate from nearside_runs.
"""
import argparse, sys
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import ta_config as C
import bus_anim as BA
import pngs as P
from signals import light_nodes
from social_style import bahnschrift

LIT_M = 80                 # a junction counts only with a real light on the track (<= 18 m) this close
TERM = 400                 # m at both ends of a trip left out
MIN_TRIPS = 15             # shapes with fewer trips a day (depot runs) are not used
NODE_M = 250               # branching points closer than this = one node
ARM_M = 100                # tram crossing = tracks leave the junction in >= 3 directions this far from its centre ...
ARM_SHARE = 0.02           # ... each used by at least this share of the trams
GROUP_M = 130              # signal groups closer than this = one junction
PART_M = 1700              # longer stretches are cut into equal parts of about this length
SMOOTH_M = 300             # smooth profile: gaussian sigma along the track
MIN_KM = 0.5               # a stretch shorter than this is divided by 0.5 km (one red light on 200 m is not a "chain")
CIRCLE_S = 30              # circles: junctions with at least this average wait, s per tram ...
CIRCLE_TRAMS = 200         # ... and at least this many trams a day
K = 12                     # circle size, pt^2 per second
CLASSES = [15, 30, 45, 60] # s/km class limits
VIEW = (637300, 486700, 16400)                      # centre x, y, height in m
MAP_AX = [0, 0.05, 1, 0.835]
BG, INK, INK2 = "#cfcdc7", "#15171c", "#4c4f55"
# light -> dark in every palette (colour-blind safe), except teal; focus = calm stretches step back, only the bad ones coloured
PALS = {"ember": ["#ffe9a8", "#fdbf57", "#f07f2e", "#cf2027", "#4f0712"],
        "focus": ["#f7f5f0", "#f7f5f0", "#f79a3e", "#d3222a", "#4f0712"],
        "cream": ["#fbf6ec", "#f7dccf", "#e88f7c", "#c22b30", "#6d0913"],
        "teal": ["#1f8a94", "#93c7c4", "#f0c4b2", "#d2453f", "#7a0a16"]}
WIDTHS = [3.4, 4.0, 5.2, 6.6, 7.6]         # pt per class: worse = thicker
CIRCLE = "#b3121d"
STREETS = [("Grójecka", 634900, 484350, (-14, 6), "right"), ("Marszałkowska", 637650, 485900, (13, 6), "left"),
           ("Sobieskiego", 639700, 482850, (13, 2), "left"), ("Targowa", 639500, 488570, (0, 0), "right"),
           ("Marymoncka", 633450, 492700, (13, 2), "left"), ("Grochowska", 643500, 488370, (0, 13), "center")]


def clusters(pos, gap=60):
    out = []
    for v in sorted(pos):
        if out and v - out[-1][-1] <= gap:
            out[-1].append(v)
        else:
            out.append([v])
    return [(q[0], q[-1]) for q in out]


def merge(xy, r):
    """Greedy single-linkage groups of points closer than r -> label per point."""
    from scipy.cluster.hierarchy import fcluster, linkage
    return fcluster(linkage(xy, "average"), r, "distance") if len(xy) > 1 else np.ones(len(xy), int)


def tram_crossings(mv, G, n):
    """Junction groups where tram lines cross, join or split: >= 3 track directions ARM_M away from any lights of the group."""
    from scipy.spatial import cKDTree
    T = {s: (cKDTree(g[["x", "y"]].to_numpy()), g[["x", "y"]].to_numpy()) for s, g in G.items()}; r = ARM_M // 10; out = set()
    for q in mv.itertuples():
        a, w = [], []
        for s, (t, xy) in T.items():
            d, k = t.query([q.x, q.y])
            if d < 45:
                for z in (k - r, k + r):
                    if 0 <= z < len(xy):
                        a.append(np.degrees(np.arctan2(*(xy[z] - [q.x, q.y]))) % 360); w.append(n[s])
        if not a:
            continue
        o = np.argsort(a); a, w = np.array(a)[o], np.array(w, float)[o]; gap = np.diff(np.r_[a, a[0] + 360]) > 35
        lab = np.r_[0, np.cumsum(gap)[:-1]]; lab[lab == lab[-1]] = lab[-1] if gap[-1] else 0
        if (np.bincount(lab, w) >= ARM_SHARE * w.sum()).sum() >= 3 and len(set(lab)) >= 3:
            out.add(q.grp)
    return out


def prepare(near=True):
    """near=False: only standing before the lights (GPS), without the estimated wait at near-side platforms."""
    from pyproj import Transformer
    c, D = C.CACHE, C.DATE
    ns = pd.read_parquet(c / f"net_samples_{D}.parquet").sort_values(["shape_id", "m"])
    ob = pd.read_parquet(c / f"trips_obs_{D}.parquet", columns=["trip_id", "shape_id"])
    iv = pd.read_parquet(c / f"intervals_{D}.parquet", columns=["trip_id", "dt", "m", "stand", "zone", "anomaly"])
    iv = iv[iv.stand & (iv.zone == "line") & ~iv.anomaly].merge(ob, on="trip_id")
    nr = pd.read_parquet(c / f"nearside_runs_{D}.parquet")
    st = pd.read_parquet(c / f"passages_{D}.parquet", columns=["trip_id", "m"]).merge(ob.drop_duplicates("shape_id"), on="trip_id")
    mv = pd.read_csv(C.OUT / f"movements_{D}.csv").drop_duplicates("j").set_index("j")
    # signal groups of one big junction (each direction can sit nearest to another one) -> one circle for both directions
    mv["grp"] = merge(mv[["x", "y"]].to_numpy(), GROUP_M); mv["w"] = pd.read_csv(C.OUT / f"movements_{D}.csv").groupby("j").tram_h.sum()
    top = mv.sort_values("w", ascending=False).drop_duplicates("grp").set_index("grp").name
    n = ob.shape_id.value_counts(); shapes = [s for s in n.index if n[s] >= MIN_TRIPS]
    G = {s: g for s, g in ns[ns.shape_id.isin(shapes)].groupby("shape_id")}
    e = light_nodes()
    SX = np.c_[Transformer.from_crs(4326, C.CRS, always_xy=True).transform([q["lon"] for q in e], [q["lat"] for q in e])]
    JX = mv[["x", "y"]].to_numpy()
    from scipy.spatial import cKDTree
    jT = cKDTree(JX)
    on = cKDTree(np.vstack([np.c_[g.x, g.y] for g in G.values()])).query(SX)[0] < 18
    mv["lit"] = cKDTree(SX[on]).query(JX)[0] <= LIT_M; lit = set(mv.grp[mv.lit])
    print(f"junctions without a traffic light, left out: {(~mv.lit).sum()} of {len(mv)}, {mv.w[~mv.lit].sum():.0f} tram-h; biggest: "
          + ", ".join(f"{r.name_} {r.w:.1f} h" for r in mv[~mv.lit].rename(columns={"name": "name_"}).nlargest(12, "w").itertuples()))

    # --- waits at lights: per shape a list of (m, seconds of all trips, junction)
    loss, passed, jl = defaultdict(list), defaultdict(float), defaultdict(float)
    ivs, nrs, sts = dict(list(iv.groupby("shape_id"))), dict(list(nr.groupby("shape_id"))), dict(list(st.groupby("shape_id")))
    dropped = 0
    for s, g in G.items():
        xy, m = g[["x", "y"]].to_numpy(), g.m.to_numpy(); a, b = TERM, m[-1] - TERM
        T = cKDTree(xy); d, k = T.query(SX); lights = clusters(m[k[d < 18]])
        mid = np.array([(u + v) / 2 for u, v in lights])
        jd, ji = jT.query(np.c_[np.interp(mid, m, xy[:, 0]), np.interp(mid, m, xy[:, 1])]) if len(mid) else ([], [])
        js = [mv.grp.iloc[i] if q < 100 and mv.grp.iloc[i] in lit else None for q, i in zip(jd, ji)]
        seen = set()
        for z, u in zip(js, mid):
            if z is not None and a < u < b and z not in seen:
                passed[z] += n[s]; seen.add(z)
        if s in ivs:
            q = ivs[s]; q = q[(q.m > a) & (q.m < b)]; x, t = q.m.to_numpy(), q.dt.to_numpy()
            idx = np.full(len(x), -1)
            for i in range(len(lights) - 1, -1, -1):
                idx[(x >= lights[i][0] - 150) & (x <= lights[i][1])] = i
            dropped += t[idx < 0].sum()
            for i in np.unique(idx[idx >= 0]):
                w = idx == i; loss[s].append((np.average(x[w], weights=t[w]), t[w].sum()))
                if js[i] in seen:
                    jl[js[i]] += t[w].sum()
        if near and s in nrs:
            for j, h in nrs[s].hidden_s.clip(lower=0).groupby(nrs[s].j).sum().items():
                if j in mv.index and h > 0 and mv.grp[j] in lit:
                    u = m[T.query(mv.loc[j, ["x", "y"]].to_numpy(float))[1]]
                    if a < u < b:
                        loss[s].append((u - 30, h)); z = mv.grp[j]; jl[z] += h
                        if z not in seen:
                            passed[z] += n[s]; seen.add(z)
    J = pd.DataFrame({"s": pd.Series(jl), "n": pd.Series(passed)}).dropna(); J["wait"] = J.s / J.n
    J = J.join(top).join(mv.groupby("grp")[["x", "y", "w"]].apply(lambda q: pd.Series(np.average(q[["x", "y"]], axis=0, weights=q.w + 1e-3), ["x", "y"])))

    # --- nodes: places where tram tracks branch (>= 3 directions 150 m away from a point of the network)
    A = np.vstack([np.c_[g.x, g.y] for g in G.values()]); u = np.unique((A // 40).astype(int), axis=0) * 40 + 20.0
    arms = [[] for _ in u]; uT = cKDTree(u)
    for g in G.values():
        xy = g[["x", "y"]].to_numpy(); d, near = cKDTree(xy).query(u)
        for i in np.flatnonzero(d < 45):
            for q in (near[i] - 15, near[i] + 15):
                if 0 <= q < len(xy):
                    v = xy[q] - xy[near[i]]; arms[i].append(np.degrees(np.arctan2(*v)))
    br = []
    for i, v in enumerate(arms):
        v = np.sort(np.array(v) % 360)
        if len(v) and (np.diff(np.r_[v, v[0] + 360]) > 35).sum() >= 3:
            br.append(u[i])
    br = np.array(br); lab = merge(br, NODE_M); nodes = np.array([br[lab == q].mean(0) for q in np.unique(lab)])
    ends = np.array([p for g in G.values() for p in g[["x", "y"]].to_numpy()[[0, -1]]])
    lab = merge(ends, 500); E = np.array([ends[lab == q].mean(0) for q in np.unique(lab)])
    nT, eT = cKDTree(nodes), cKDTree(E)

    # --- stretches: shapes cut at the nodes; both directions share a key
    S = {}
    for s, g in G.items():
        xy, m = g[["x", "y"]].to_numpy(), g.m.to_numpy()
        d, k = nT.query(xy); cuts = [(0, ("E", int(eT.query(xy[0])[1])))]
        i = 0
        while i < len(m):
            if d[i] < 130:
                r = i
                while r + 1 < len(m) and d[r + 1] < 130 and k[r + 1] == k[i]:
                    r += 1
                cuts.append((i + int(d[i:r + 1].argmin()), ("N", int(k[i])))); i = r + 1
            else:
                i += 1
        cuts.append((len(m) - 1, ("E", int(eT.query(xy[-1])[1]))))
        W = np.array(loss.get(s, [(0, 0)]), float)
        for (i0, k0), (i1, k1) in zip(cuts, cuts[1:]):
            if i1 - i0 < 8:
                continue
            rev = k0 > k1; mid = xy[(i0 + i1) // 2]; ln = m[i1] - m[i0]
            base = (min(k0, k1), max(k0, k1))
            var = next((q for q in S.setdefault(base, []) if np.hypot(*(q["mid"] - mid)) < 350 and abs(q["len"] - ln) < 500), None)
            if var is None:
                var = dict(mid=mid, len=ln, parts=max(1, round(ln / PART_M)), best=(0, None)); S[base].append(var)
                var["L"], var["T"], var["n"] = (np.zeros(var["parts"]) for _ in range(3))
            if n[s] > var["best"][0]:
                var["best"] = (n[s], xy[i0:i1 + 1][::-1] if rev else xy[i0:i1 + 1])
            for q in range(var["parts"]):
                f0, f1 = m[i0] + ln * q / var["parts"], m[i0] + ln * (q + 1) / var["parts"]
                z = var["parts"] - 1 - q if rev else q
                c0, c1 = max(f0, TERM), min(f1, m[-1] - TERM)
                var["n"][z] += n[s]
                if c1 > c0:
                    var["T"][z] += n[s] * max(c1 - c0, MIN_KM * 1000 if ln < MIN_KM * 1000 else 0) / 1000
                    var["L"][z] += W[(W[:, 0] > c0) & (W[:, 0] <= c1), 1].sum()
    edges = [v["best"][1] for q in S.values() for v in q]                 # whole stretches from one branching point to the next
    seg = []
    for v in (v for q in S.values() for v in q):
        xy = v["best"][1]; cut = np.linspace(0, len(xy) - 1, v["parts"] + 1).round().astype(int)
        for z in range(v["parts"]):
            seg.append(dict(xy=xy[cut[z]:cut[z + 1] + 1], v=v["L"][z] / v["T"][z] if v["T"][z] > 0 else np.nan, n=v["n"][z], km=v["len"] / v["parts"] / 1000))

    # --- smooth profile: seconds per km around every point (gaussian along the track), all trips of both directions.
    # Not rescaled near the ends of a route: that doubled one red light there and painted short terminus branches dark
    prof = {}
    for s, g in G.items():
        m = g.m.to_numpy(); W = np.array(loss.get(s, [(0, 0)]), float)
        ker = np.exp(-0.5 * ((m[:, None] - W[None, :, 0]) / SMOOTH_M) ** 2) / (SMOOTH_M / 1000 * np.sqrt(2 * np.pi))      # per km
        xy = g[["x", "y"]].to_numpy(); u = np.gradient(xy, axis=0); u /= np.maximum(np.hypot(*u.T), 1e-9)[:, None]
        prof[s] = (cKDTree(xy), u, ker @ W[:, 1] / n[s])
    for q in seg:
        xy = q["xy"]; u = np.gradient(xy, axis=0); u /= np.maximum(np.hypot(*u.T), 1e-9)[:, None]; a, b = np.zeros(len(xy)), np.zeros(len(xy))
        for s, (T, us, v) in prof.items():
            d, k = T.query(xy); ok = (d < 25) & (np.abs((u * us[k]).sum(1)) > 0.8)        # same street, not a crossing one
            a += ok * n[s] * v[k]; b += ok * n[s]
        q["smooth"] = np.where(b > 0, a / np.maximum(b, 1), np.nan)

    # --- streets (for the text): seconds at lights per tram-km
    num, den = defaultdict(float), defaultdict(float)
    for s, g in G.items():
        m, sn = g.m.to_numpy(), g.street.fillna("").to_numpy(); ok = (m > TERM) & (m < m[-1] - TERM)
        for k, q in pd.Series(sn[ok]).value_counts().items():
            den[k] += q * n[s] / 100
        for x, w in loss.get(s, []):
            num[sn[min(int(np.searchsorted(m, x)), len(m) - 1)]] += w
    R = pd.DataFrame({"s": pd.Series(num), "km": pd.Series(den)}).fillna(0); R["skm"] = R.s / R.km
    print(f"{len(G)} shapes, {len(nodes)} nodes, {len(seg)} stretches; at lights {sum(jl.values()) / 3600:.0f} tram-h; "
          f"standing with no light ahead, left out: {dropped / 3600:.0f} tram-h")
    J.attrs["lit"] = sorted(int(j) for j in mv.index[mv.lit])          # junctions (j) with a light
    cr = tram_crossings(mv, G, n) | set(mv.grp[nT.query(mv[["x", "y"]].to_numpy())[0] < ARM_M]); J["cross"] = J.index.isin(cr)
    J.attrs["cross"] = sorted(int(j) for j in mv.index[mv.grp.isin(cr)]); J.attrs["edges"] = edges
    return seg, J, R, nodes


def draw(seg, J, pals):
    HEAD = bahnschrift(); plt.rcParams["font.family"] = HEAD
    fig = plt.figure(figsize=(8, 10), dpi=200, facecolor=BG); ax = fig.add_axes(MAP_AX); ax.axis("off"); ax.set_aspect("equal")
    cx, cy, h = VIEW; w = h * (MAP_AX[2] * 8) / (MAP_AX[3] * 10); bd = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    ax.set_xlim(bd[0], bd[2]); ax.set_ylim(bd[1], bd[3]); ptm = w / 576                       # metres per point
    P.context_layers(bd).plot(ax=ax, color=BA._SPOT["water"], linewidth=0, zorder=1, aspect=None)
    for q, a in BA.draw_roads(ax, bd).items():
        a.set_color("#dad8d2"); a.set_linewidth(np.asarray(a.get_linewidth()) * 0.8)
    for key, a in BA.basemap_layers(fig, ax, bd, ("parks", "bld")).items():
        im = np.asarray(a.get_array()).copy(); im[:, :, :3] = matplotlib.colors.to_rgb(BA._SPOT["green" if key == "parks" else "bld"]); a.set_data(im)
    seg = sorted((q for q in seg if np.isfinite(q["v"])), key=lambda q: q["v"]); cl = np.digitize([q["v"] for q in seg], CLASSES)
    L = [q["xy"] for q in seg]
    ax.add_collection(LineCollection(L, colors="#77746c", linewidths=[WIDTHS[q] + 1.2 for q in cl], capstyle="round", joinstyle="round", zorder=4))
    main = ax.add_collection(LineCollection(L, linewidths=[WIDTHS[q] for q in cl], capstyle="round", joinstyle="round", zorder=5))
    # circles: biggest first; one that would touch a bigger one is left out (its stretch colour still shows it)
    kept = []
    for j, r in J[(J.wait >= CIRCLE_S) & (J.n >= CIRCLE_TRAMS)].sort_values("wait", ascending=False).iterrows():
        rad = np.sqrt(K * r.wait) / 2 * ptm
        if bd[0] + rad < r.x < bd[2] - rad and bd[1] + rad < r.y < bd[3] - rad and all(np.hypot(r.x - q.x, r.y - q.y) > 0.98 * (rad + z) for q, z in kept):
            kept.append((r, rad))
    for r, _ in kept:
        ax.scatter([r.x], [r.y], s=K * r.wait, c=CIRCLE, edgecolors="#ffffff", linewidths=1, zorder=7)
        ax.text(r.x, r.y, f"{r.wait:.0f}", color="#ffffff", fontsize=min(12, 6 + r.wait / 9), fontweight=800, ha="center", va="center_baseline", zorder=8)
    print(f"circles {len(kept)}: " + ", ".join(f"{r['name']} {r.wait:.0f}" for r, _ in kept))
    for y in (MAP_AX[1], MAP_AX[1] + MAP_AX[3]):              # frame lines, as in the race
        fig.add_artist(plt.Line2D([0, 1], [y, y], color="#5d5c58", lw=1.1, zorder=11))
    halo = [pe.withStroke(linewidth=3, foreground="#dcdad4")]
    for name, x, y, off, ha in STREETS:
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=12, fontweight=700, color=INK, path_effects=halo, zorder=9)
    fig.text(0.05, 0.978, "Gdzie tramwaje stoją\nna światłach", fontsize=27, fontweight=800, family=HEAD, va="top", color=INK, linespacing=1.05)
    fig.text(0.95, 0.975, f"{int(C.DATE[6:])}.{int(C.DATE[4:6])}.{C.DATE[:4]}, cały dzień", fontsize=11, color=INK2, ha="right", va="top")
    fig.text(0.05, 0.022, "Dane: GPS ZTM, OpenStreetMap; czas na światłach częściowo szacowany", fontsize=8.5, color=INK2, va="center")
    # legend
    x0, bw = 0.60, 0.07
    fig.text(x0, 0.944, "sekundy na światłach na 1 km", fontsize=10.5, color=INK2, va="center")
    sw = [fig.add_artist(plt.Rectangle((x0 + i * bw, 0.924), bw, 0.011, transform=fig.transFigure, linewidth=0)) for i in range(5)]
    tick = []
    for i, v in enumerate(CLASSES):
        tick.append(fig.text(x0 + (i + 1) * bw, 0.9145, str(v), fontsize=10, color=INK2, ha="center", va="center"))
    lx = fig.add_axes([0, 0, 1, 1], zorder=10); lx.axis("off"); lx.set_xlim(0, 1); lx.set_ylim(0, 1)
    lx.scatter([x0 + 0.018], [0.8985], s=K * 26, c=CIRCLE, edgecolors="#ffffff", linewidths=1)
    lx.text(x0 + 0.018, 0.8985, "40", color="#ffffff", fontsize=10, fontweight=800, ha="center", va="center_baseline")
    lx.text(x0 + 0.044, 0.8985, f"postój na skrzyżowaniu, s (od {CIRCLE_S})", fontsize=10.5, color=INK2, va="center")
    C.PNG.mkdir(parents=True, exist_ok=True); ims = []
    for p in pals:
        col = [matplotlib.colors.to_rgb(q) for q in PALS[p]]
        main.set_color([col[q] for q in cl])
        for a, q in zip(sw, col):
            a.set_facecolor(q)
        for i, a in enumerate(tick):                          # no limit between two classes of the same colour
            a.set_visible(col[i] != col[i + 1])
        fo = C.PNG / f"swiatla_odcinki_{p}.png"; fig.savefig(fo, facecolor=BG); print(fo)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--pal", default="ember,focus"); a.add_argument("--stats", action="store_true"); a = a.parse_args()
    seg, J, R, nodes = prepare()
    print(R[R.km > 300].sort_values("skm").skm.round(0).astype(int).to_dict())
    print("s/km per stretch p10/50/90:", np.nanpercentile([q["v"] for q in seg], [10, 50, 90]).round())
    print(J[J.n >= CIRCLE_TRAMS].sort_values("wait", ascending=False).head(16)[["name", "n", "wait"]].round(0).to_string())
    if not a.stats:
        draw(seg, J, a.pal.split(","))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
