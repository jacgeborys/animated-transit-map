"""
Two static maps of what WORKS for trams (companions of tram_lights_map.py):
  zielone  - signalled road junctions where trams almost never wait: green circle = % of trams passing without waiting
  tempo    - running speed along the network (waits at lights included, platform stops not) + places where the tram crosses a
             big road on another level (underpass / viaduct), ringed, with the speed there
    TA_DATE=20261209 py -3.11 tram_fast_maps.py [--maps zielone,tempo] [--stats]   -> _output/tram/png/<date>/{zielone,tempo}.png
"""
import argparse, sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import ta_config as C
import bus_anim as BA
import pngs as P
from tram_lights_map import GROUP_M, INK, INK2, BG, MAP_AX, MIN_TRIPS, TERM, VIEW, merge

GREEN_PASS, GREEN_WAIT = 0.90, 3.0       # green circle: >= 90 % of trams pass without waiting and the mean wait is < 3 s
GREEN_TRAMS = 300                        # ... of at least this many trams a day
SIGMA = 110                              # m, smoothing of the speed along the track
NEAR = 200                               # m around a crossing for its speed


def green():
    """Signalled ROAD junctions (kind = junction; pedestrian lights left out): share of trams that neither stand before the
    lights nor are held at a near-side platform (`held_rate`, an estimate), both directions together."""
    m = pd.read_csv(C.OUT / f"movements_{C.DATE}.csv"); m = m[m.kind == "junction"].copy()
    u = m.drop_duplicates("j")[["j", "x", "y"]]; m["grp"] = m.j.map(dict(zip(u.j, merge(u[["x", "y"]].to_numpy(), GROUP_M))))
    m["bad"] = m.trams * np.minimum(m.stop_rate + m.held_rate.where(m.plat, 0).fillna(0), 1); m["w"] = m.trams * m.stand_s
    # a group of several signal clusters: the trams pass them one after another -> waits add up, trams = the busiest cluster
    a = m.groupby(["grp", "j"]).agg(name=("name", "first"), x=("x", "first"), y=("y", "first"), n=("trams", "sum"), bad=("bad", "sum"), w=("w", "sum")).reset_index()
    g = a.groupby("grp").agg(n=("n", "max"), bad=("bad", "sum"), w=("w", "sum"), x=("x", "mean"), y=("y", "mean")).join(
        a.sort_values("n", ascending=False).drop_duplicates("grp").set_index("grp").name)
    g["ok"] = 1 - (g.bad / g.n).clip(upper=1); g["wait"] = g.w / g.n
    g = g[g.n >= GREEN_TRAMS]; g["green"] = (g.ok >= GREEN_PASS) & (g.wait < GREEN_WAIT)
    return g


def speed():
    c, D = C.CACHE, C.DATE
    ns = pd.read_parquet(c / f"net_samples_{D}.parquet").sort_values(["shape_id", "m"])
    ob = pd.read_parquet(c / f"trips_obs_{D}.parquet", columns=["trip_id", "shape_id"])
    iv = pd.read_parquet(c / f"intervals_{D}.parquet", columns=["trip_id", "dt", "m", "dm", "zone", "anomaly"])
    iv = iv[(iv.zone == "line") & ~iv.anomaly].merge(ob, on="trip_id")
    nr = pd.read_parquet(c / f"nearside_runs_{D}.parquet")
    mv = pd.read_csv(C.OUT / f"movements_{D}.csv").drop_duplicates("j").set_index("j")
    n = ob.shape_id.value_counts(); ivs, nrs = dict(list(iv.groupby("shape_id"))), dict(list(nr.groupby("shape_id")))
    X, S = [], []
    for s, g in ns.groupby("shape_id"):
        if n.get(s, 0) < MIN_TRIPS or s not in ivs:
            continue
        N = len(g); q = ivs[s]; q = q[(q.m > TERM) & (q.m < g.m.max() - TERM)]
        a = ((q.m - q.dm / 2) / 10).round().astype(int).clip(0, N - 1).to_numpy()              # each interval spread evenly
        b = np.maximum(((q.m + q.dm / 2) / 10).round().astype(int).clip(0, N).to_numpy(), a + 1)   # over the metres it covers
        ln = b - a; T, M = np.zeros(N + 1), np.zeros(N + 1)
        for A, v in ((T, q.dt.to_numpy() / ln), (M, q.dm.to_numpy() / ln)):
            np.add.at(A, a, v); np.add.at(A, b, -v)
        T, M = np.cumsum(T)[:N], np.cumsum(M)[:N]; xy = g[["x", "y"]].to_numpy()
        if s in nrs:                                                       # waiting for green hidden in the platform dwell
            tr = cKDTree(xy)
            for j, h in nrs[s].hidden_s.clip(lower=0).groupby(nrs[s].j).sum().items():
                if j in mv.index:
                    i = tr.query(mv.loc[j, ["x", "y"]].to_numpy(float))[1]
                    if TERM < i * 10 < g.m.max() - TERM:
                        T[i] += h
        X.append(xy); S.append(pd.DataFrame({"s": s, "n": n[s], "i": np.arange(N), "x": xy[:, 0], "y": xy[:, 1], "hd": g.heading.to_numpy(),
                                             "T": T, "M": M, "Ts": gaussian_filter1d(T, SIGMA / 10), "Ms": gaussian_filter1d(M, SIGMA / 10)}))
    Z = pd.concat(S, ignore_index=True)
    key = pd.factorize(pd.Series(list(zip((Z.x // 60).astype(int), (Z.y // 60).astype(int), (np.round((Z.hd % 180) / 45) % 4).astype(int)))))[0]
    Z["v"] = 3.6 * (np.bincount(key, Z.Ms) / np.maximum(np.bincount(key, Z.Ts), 1e-9))[key]
    Z.loc[np.bincount(key, Z.Ms)[key] < 5000, "v"] = np.nan
    return Z


def crossings(Z):
    """Places where tram track and a big road (hierarchy <= 5) cross on different OSM layers."""
    O = C.OSM_ROADS.parent; ll = gpd.GeoSeries.from_xy([628000, 646000], [476000, 499000], crs=C.CRS).to_crs(4326).total_bounds
    t = gpd.read_file(O / "trams.gpkg").to_crs(C.CRS); t = t[t.service.isna() | (t.service == "")]
    r = gpd.read_file(C.OSM_ROADS, bbox=tuple(ll)).to_crs(C.CRS); r = r[r.hierarchy.astype(float) <= 5]
    lay = lambda d: pd.to_numeric(d.layer, errors="coerce").fillna(0)
    t, r = t.assign(l=lay(t)), r.assign(rl=lay(r)).rename(columns={"name": "rn"})
    j = gpd.sjoin(t[["l", "geometry"]], r[["rl", "rn", "geometry"]], predicate="crosses")
    j = j[j.l != j.rl]; p = j.geometry.reset_index(drop=True).intersection(r.geometry.loc[j.index_right].reset_index(drop=True)).centroid
    j = pd.DataFrame({"x": p.x, "y": p.y, "rn": j.rn.to_numpy(), "under": (j.l < j.rl).to_numpy()}); j["k"] = merge(j[["x", "y"]].to_numpy(), 300)
    out = []; tr = cKDTree(Z[["x", "y"]])
    for _, q in j.groupby("k"):
        x, y = q.x.mean(), q.y.mean(); w = Z.iloc[tr.query_ball_point((x, y), NEAR)]
        if len(w):
            out.append(dict(x=x, y=y, under=q.under.mean() > 0.5, road=", ".join(q.rn.dropna().unique()[:3]), v=3.6 * w.M.sum() / w["T"].sum(), vmax=w.v.max()))
    return pd.DataFrame(out)


def base(dark):
    """Figure with water, streets, greens, buildings in the shared view of tram_lights_map.py."""
    S = dict(bg="#101318", water="#16202b", road="#1f242c", green="#121a18", bld="#171b21") if dark else \
        dict(bg=BG, water=BA._SPOT["water"], road="#dad8d2", green=BA._SPOT["green"], bld=BA._SPOT["bld"])
    fig = plt.figure(figsize=(8, 10), dpi=200, facecolor=S["bg"]); ax = fig.add_axes(MAP_AX); ax.axis("off"); ax.set_aspect("equal")
    cx, cy, h = VIEW; w = h * (MAP_AX[2] * 8) / (MAP_AX[3] * 10); bd = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    ax.set_xlim(bd[0], bd[2]); ax.set_ylim(bd[1], bd[3])
    P.context_layers(bd).plot(ax=ax, color=S["water"], linewidth=0, zorder=1, aspect=None)
    for a in BA.draw_roads(ax, bd).values():
        a.set_color(S["road"]); a.set_linewidth(np.asarray(a.get_linewidth()) * 0.8)
    for key, a in BA.basemap_layers(fig, ax, bd, ("parks", "bld")).items():
        im = np.asarray(a.get_array()).copy(); im[:, :, :3] = to_rgb(S["green" if key == "parks" else "bld"]); a.set_data(im)
    lx = fig.add_axes([0, 0, 1, 1], zorder=10); lx.axis("off"); lx.set_xlim(0, 1); lx.set_ylim(0, 1)
    return fig, ax, lx, bd, w / 576


def pieces(Z, col="v"):
    """Short track pieces without duplicates (all shapes, both directions, one piece per 14 m cell) and their values."""
    seen, seg, val = set(), [], []
    for _, q in Z.sort_values(["n", "s", "i"], ascending=[False, True, True]).groupby("s", sort=False):
        xy, v = q[["x", "y"]].to_numpy(), q[col].to_numpy()
        for i in range(0, len(q) - 1):
            k = (int(xy[i, 0] // 14), int(xy[i, 1] // 14))
            if k not in seen and np.isfinite(v[i]):
                seen.add(k); seg.append(xy[i:i + 3]); val.append(v[i])
    return seg, np.array(val)


def head(fig, title, ink, ink2, fs=24):
    fig.text(0.05, 0.978, title, fontsize=fs, fontweight=800, family=P.HEAD, va="top", color=ink, linespacing=1.05)
    fig.text(0.95, 0.975, f"{int(C.DATE[6:])}.{int(C.DATE[4:6])}.{C.DATE[:4]}, cały dzień", fontsize=9.5, color=ink2, ha="right", va="top")


def save(fig, name, bg):
    C.PNG.mkdir(parents=True, exist_ok=True); fo = C.PNG / f"{name}.png"; fig.savefig(fo, facecolor=bg); plt.close(fig); print(fo)


def draw_green(g, k, Z):
    G1, G2, RED = "#0f7a4a", "#ffffff", "#a8232c"
    fig, ax, lx, bd, ptm = base(False)
    seg, _ = pieces(Z.assign(one=1.0), "one")
    ax.add_collection(LineCollection(seg, colors="#8b8880", linewidths=4.4, capstyle="round", zorder=4))
    ax.add_collection(LineCollection(seg, colors="#fbf6ec", linewidths=3.4, capstyle="round", zorder=5))
    inside = lambda r, p=6: bd[0] + p * ptm < r.x < bd[2] - p * ptm and bd[1] + p * ptm < r.y < bd[3] - p * ptm
    bad = g[g.wait >= 25]; ax.scatter(bad.x, bad.y, s=34, c=RED, edgecolors="#ffffff", linewidths=0.7, zorder=6)
    s0 = 290; rad = np.sqrt(s0) / 2 * ptm; kept = []
    for r in g[g.green].sort_values("n", ascending=False).itertuples():
        if inside(r, 9) and all(np.hypot(r.x - q.x, r.y - q.y) > 1.9 * rad for q in kept):
            kept.append(r); ax.scatter([r.x], [r.y], s=s0, c=G1, edgecolors="#ffffff", linewidths=1, zorder=8)
            ax.text(r.x, r.y, f"{100 * r.ok:.0f}", color="#ffffff", fontsize=7.8, fontweight=800, ha="center", va="center_baseline", zorder=9)
    f = [r for r in k[k.free].itertuples() if inside(r)]
    ax.scatter([r.x for r in f], [r.y for r in f], s=62, c=G2, edgecolors=G1, linewidths=2.4, zorder=7)
    head(fig, "Gdzie tramwaje\nnie stoją na światłach", INK, INK2, 22)
    x0 = 0.60
    for y, s, c, e, lw, tx in ((0.930, 200, G1, "#ffffff", 1, "% tramwajów bez czekania"), (0.909, 62, G2, G1, 2.4, "tunel lub wiadukt"),
                               (0.889, 34, RED, "#ffffff", 0.7, "średnio ponad 25 s czekania")):
        lx.scatter([x0], [y], s=s, c=c, edgecolors=e, linewidths=lw); lx.text(x0 + 0.022, y, tx, fontsize=8.5, color=INK2, va="center")
    lx.text(x0, 0.930, "95", color="#ffffff", fontsize=6.6, fontweight=800, ha="center", va="center_baseline")
    fig.text(0.05, 0.022, "Dane: GPS ZTM, OpenStreetMap; czekanie na przystankach szacowane", fontsize=7, color=INK2, va="center")
    print(f"green {len(kept)} drawn of {g.green.sum()}; free crossings {len(f)}; red dots {len(bad)} of {len(g)} junctions")
    save(fig, "zielone", BG)


LABELS = [("Reduta Wolska", 632750, 486297, (2, -19), "left"), ("Trasa W-Z", 637374, 488641, (4, -16), "left"),
          ("Most Poniatowskiego", 639568, 487592, (8, -14), "left"), ("Rydygiera", 635157, 490028, (-14, 6), "right")]


def draw_speed(k, Z):
    ink, ink2, bgc = "#f4f1ea", "#a9adb5", "#101318"
    ramp = LinearSegmentedColormap.from_list("t", ["#6b0f1a", "#c22f3a", "#8a3fa0", "#3d6fe0", "#35c4f0", "#eafcff"]); N = Normalize(10, 45)
    fig, ax, lx, bd, ptm = base(True)
    seg, v = pieces(Z); o = np.argsort(v); seg = [seg[i] for i in o]; v = v[o]; col = ramp(N(v))
    glow = np.clip((v - 24) / 20, 0, 1)                             # only the fast parts shine
    f2 = plt.figure(figsize=(8 * MAP_AX[2], 10 * MAP_AX[3]), dpi=200, facecolor="black"); a2 = f2.add_axes([0, 0, 1, 1]); a2.axis("off")
    a2.add_collection(LineCollection(seg, colors=col[:, :3] * glow[:, None], linewidths=5, capstyle="butt"))
    a2.set_xlim(bd[0], bd[2]); a2.set_ylim(bd[1], bd[3]); f2.canvas.draw()
    im = np.asarray(f2.canvas.buffer_rgba())[:, :, :3].astype(np.float32) / 255; plt.close(f2)       # blurred copy = smooth glow
    im = sum(w * np.stack([gaussian_filter(im[:, :, c], s) for c in range(3)], 2) for s, w in ((6, 0.9), (18, 1.3)))
    al = im.max(2); ax.imshow(np.dstack([im / np.maximum(al, 1e-4)[:, :, None], al.clip(0, 0.85)]), extent=(bd[0], bd[2], bd[1], bd[3]), zorder=4)
    ax.set_xlim(bd[0], bd[2]); ax.set_ylim(bd[1], bd[3])
    ax.add_collection(LineCollection(seg, colors=col, linewidths=3.2, capstyle="round", zorder=5))
    f = k[k.free]; ax.scatter(f.x, f.y, s=46, facecolors="none", edgecolors="#ffffff", linewidths=1.4, zorder=8)
    halo = [pe.withStroke(linewidth=3, foreground=bgc)]
    for name, x, y, off, ha in LABELS:
        r = k.iloc[np.hypot(k.x - x, k.y - y).argmin()]
        ax.annotate(f"{name} {r.vmax:.0f} km/h", (r.x, r.y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=9, fontweight=700,
                    color=ink, path_effects=halo, zorder=9)
    head(fig, "Gdzie tramwaje\npędzą", ink, ink2); x0, w = 0.60, 0.35
    lx.imshow(ramp(np.linspace(0, 1, 256))[None], extent=[x0, x0 + w, 0.923, 0.932], aspect="auto"); lx.set_xlim(0, 1); lx.set_ylim(0, 1)
    lx.text(x0, 0.943, "km/h, bez postoju na przystankach", fontsize=8.5, color=ink2, va="center")
    for q in (10, 20, 30, 40):
        lx.text(x0 + w * (q - 10) / 35, 0.914, str(q), fontsize=8, color=ink2, ha="center", va="center")
    lx.scatter([x0 + 0.008], [0.893], s=46, facecolors="none", edgecolors="#ffffff", linewidths=1.4); lx.text(x0 + 0.026, 0.893, "tunel lub wiadukt", fontsize=8.5, color=ink2, va="center")
    fig.text(0.05, 0.022, "Dane: GPS ZTM, OpenStreetMap", fontsize=7, color=ink2, va="center")
    save(fig, "tempo", bgc)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--maps", default="zielone,tempo"); a.add_argument("--stats", action="store_true"); a = a.parse_args()
    g, Z = green(), speed(); k = crossings(Z)
    # a crossing counts as free only if no lights with a real wait sit within 150 m (Rondo Czterdziestolatka: the road flies
    # over, the trams still wait below); lights within 220 m of a free crossing are its slip roads -> ring, not green circle
    D = np.hypot(k.x.to_numpy()[:, None] - g.x.to_numpy(), k.y.to_numpy()[:, None] - g.y.to_numpy())
    k["free"] = np.where(D < 150, g.wait.to_numpy(), 0).max(1) < 5
    g["green"] &= ~(D[k.free.to_numpy()] < 220).any(0)
    print(f"speed p10/50/90 {np.nanpercentile(Z.v, [10, 50, 90]).round()}; free crossings:")
    print(k[k.free].sort_values("vmax").round(0).to_string())
    if not a.stats:
        for m in a.maps.split(","):
            draw_green(g, k, Z) if m == "zielone" else draw_speed(k, Z)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); pd.set_option("display.width", 200); main()
