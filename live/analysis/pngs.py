"""
Step 8 — Polish PNG set for sharing (no claude.ai login needed). Reads the outputs of corridors.py.

  01_mapa_skrzyzowania.png      city map, worst junction movements as arrows (colour = s per tram, size = passenger-h)
  02_ranking_skrzyzowan.png     top junctions: passenger-hours per day, seconds per passenger, per year
  03_skrz_NN_<name>.png         one per junction: zoomed diagram over OSM streets, movement table
  04_ranking_korytarzy.png      minutes per km: moving / platforms / standing elsewhere, per street
  05_pasma_predkosci.png        every corridor as a strip coloured by speed, same zero (city-centre end)
  06_godziny_<street>.png       hour x distance speed grid for selected corridors
  07_mapa_szczyt.png            network speed in the morning peak
  08_pojemnosc_vs_predkosc.png  peak capacity against speed per corridor & direction
  09_przystanki_przed_skrzyzowaniem.png  near-side stops: dwell vs comparison stops, signal wait hidden in it (near_side.py)

Colour ramp for graded values: yellow -> orange -> pink -> red -> burgundy ("red = worse"), similar to CARTO SunsetDark / cmocean matter.
Output: _output/png/tram/   Usage: py -3.11 live/analysis/pngs.py
"""

import json
import re

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, FancyBboxPatch, Rectangle

import ta_config as C

OUT = C.PNG                     # _output/png/tram (or png/bus with TA_MODE=bus)
RAMP = LinearSegmentedColormap.from_list("ylpkrd", ["#fff1a8", "#ffd166", "#ffa06b", "#f9718f", "#e63e6d", "#b5174b", "#6e0a2e"])
BG, INK, INK2, MUTED, RULE, NET, ROAD, WATER = "#f6f5f3", "#16181c", "#43474f", "#878b93", "#dedfdc", "#c9cbc8", "#e3e3e0", "#d7e3ec"
GREY_NB, GREY_ED = "#cfd0cd", "#9a9c98"     # fig 09: estimated normal dwell (neighbouring post / similar stops)
C_MOVE, C_PLAT, C_LOST = "#cfd1d4", "#3aa08c", "#e63e6d"
C_LANE = "#2f6fdb"              # existing bus lanes (bus charts)
HEAD = ["Montserrat", "Segoe UI Symbol"]
BODY = ["Inter 18pt", "Segoe UI", "Segoe UI Symbol"]
plt.rcParams.update({"font.family": BODY, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": RULE, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
PL = {"N": "pn.", "NE": "pn.-wsch.", "E": "wsch.", "SE": "pd.-wsch.", "S": "pd.", "SW": "pd.-zach.", "W": "zach.", "NW": "pn.-zach."}
ARW = {"N": "↑", "NE": "↗", "E": "→", "SE": "↘", "S": "↓", "SW": "↙", "W": "←", "NW": "↖"}
BUS = C.MODE == "bus"
FOOT = (f"Dane: GPS {'autobusów' if BUS else 'tramwajów'} ZTM, rozkład GTFS (mkuran.pl), OpenStreetMap · wtorek 24.11.2026\n"
        "Godziny pasażerów = szacunek (napełnienie 50% miejsc w szczycie, 25% poza nim"
        + ("; pojemność wg typu autobusu z rozkładu)" if BUS else ")"))
DAYS = 250                      # working days per year, for the yearly figure
# display names for junctions people know by another name (headers, file names, lists)
NAMES = {
    "Rondo Czterdziestolatka × Al. Jana Pawła II": "Rondo Czterdziestolatka (Dworzec Centralny)",
    "Rondo Dmowskiego × Al. Jerozolimskie": "Rondo Dmowskiego (Centrum)",
    "Pl. Unii Lubelskiej × Boya-Żeleńskiego": "Plac Unii Lubelskiej",
}


def disp(name):
    return NAMES.get(name, name)


def pl_num(v, d=0):
    s = f"{v:,.{d}f}".replace(",", " ").replace(".", ",")
    return s


def slug(s):
    t = s.lower()
    for a, b in zip("ąćęłńóśźż ×.", "acelnoszz__ "):
        t = t.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:60]


def parse_move(label):
    """'Puławska SE→N' -> (Puławska, SE, Puławska, N); 'A (W) → B (N)' -> (A, W, B, N)."""
    if " → " in label:
        a, b = label.split(" → ")
        ma, mb = re.match(r"(.*) \((\w+)\)$", a), re.match(r"(.*) \((\w+)\)$", b)
        return ma[1], ma[2], mb[1], mb[2]
    w = label.split(" ")
    i, o = w[-1].split("→")
    st = " ".join(w[:-1])
    return st, i, st, o


def move_pl(label):
    a, ai, b, bo = parse_move(label)
    return f"{a} {ARW[bo]}" if a == b else f"{a} → {b} {ARW[bo]}"


def wrap_move(t, n=24):
    """Break a long 'A → B ↑' after the arrow so it stays inside its stat column."""
    return t.replace(" → ", " →\n", 1) if len(t) > n else t


def header(fig, title, sub=None, y=0.965):
    fig.text(0.06, y, title, fontsize=25, fontweight=800, family=HEAD, va="top", color=INK, linespacing=1.1)
    if sub:
        fig.text(0.06, y - 0.04 * (title.count(chr(10)) + 1) - 0.012, sub, fontsize=11.5, color=INK2, va="top", linespacing=1.45)


def footer(fig):
    fig.text(0.06, 0.016, FOOT, fontsize=7.6, color=MUTED, va="bottom", linespacing=1.4)


def colorbar(fig, rect, norm, label, ticks, fmt=lambda v: f"{v:g}", cmap=RAMP, reverse=False):
    ax = fig.add_axes(rect)
    g = np.linspace(0, 1, 256)[None, :]
    ax.imshow(g[:, ::-1] if reverse else g, aspect="auto", cmap=cmap, extent=[norm.vmin, norm.vmax, 0, 1])
    ax.set_yticks([]); ax.set_xticks(ticks); ax.set_xticklabels([fmt(t) for t in ticks], fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.set_title(label, fontsize=9.5, color=INK2, loc="left", pad=4)
    if reverse:
        ax.invert_xaxis()
    return ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("  ", name)


# ======================================================================================= data
def load():
    D = json.loads((C.OUT / f"corridors_{C.DATE}.json").read_text(encoding="utf-8"))
    M = pd.read_csv(C.OUT / f"movements_{C.DATE}.csv")
    M["name"] = M.name.map(disp)
    for dg in D["diagrams"]:
        dg["name"] = disp(dg["name"])
    J = M.groupby(["j", "name"]).agg(tram_h=("tram_h", "sum"), pax_h=("pax_h", "sum"), trams=("trams", "sum"),
                                     x=("x", "first"), y=("y", "first")).reset_index()
    J["s_per_pax"] = J.tram_h * 3600 / J.trams
    worst = M[M.trams >= 50].sort_values("stand_s", ascending=False).drop_duplicates("j").set_index("j")
    J["worst_s"] = J.j.map(worst.stand_s)
    J["worst_mv"] = J.j.map(worst.movement)
    J = J.sort_values("pax_h", ascending=False).reset_index(drop=True)
    return D, M, J


def context_layers(bounds, buffer=300):
    x0, y0, x1, y1 = bounds
    bb = gpd.GeoSeries([shapely.box(x0 - buffer, y0 - buffer, x1 + buffer, y1 + buffer)], crs=C.CRS).to_crs(4326).total_bounds
    osm = C.OSM_ROADS.parent
    water = gpd.read_file(osm / "water.gpkg", bbox=tuple(bb)).to_crs(C.CRS)
    water = water[water.geometry.area > 20000] if len(water) else water
    return water


# ======================================================================================= 01 map
def draw_net(ax, D, lw=0.9, color=NET):
    ax.add_collection(LineCollection([np.array(l) for l in D["net"]], colors=color, linewidths=lw, capstyle="round", zorder=2))


def arrow_patch(ax, x1, y1, ux, uy, L, w, color, z=5):
    nx, ny = -uy, ux
    hl, hw = min(L * .45, w * 2.2), w * 1.9
    bx, by = x1 - ux * L, y1 - uy * L
    hx, hy = x1 - ux * hl, y1 - uy * hl
    pts = [(bx + nx * w / 2, by + ny * w / 2), (hx + nx * w / 2, hy + ny * w / 2), (hx + nx * hw / 2, hy + ny * hw / 2), (x1, y1),
           (hx - nx * hw / 2, hy - ny * hw / 2), (hx - nx * w / 2, hy - ny * w / 2), (bx - nx * w / 2, by - ny * w / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white", linewidth=0.8, zorder=z))


def fig_map(D, J, water):
    T = D["totals"]
    fig = plt.figure(figsize=(8, 10))
    header(fig, f"Tramwaje stoją na światłach\n{pl_num(T['junction_h'])} godzin dziennie",
           f"To ok. {pl_num(T['junction_pax_h'] / 1000)} tys. godzin pasażerów w jeden dzień roboczy.\n"
           f"Strzałki: kierunki przejazdu, które tracą najwięcej czasu.", y=0.965)
    ax = fig.add_axes([0.02, 0.29, 0.96, 0.49])
    ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")
    # zoom: the ten costliest junctions + margin
    top = J.head(10)
    vx0, vx1 = top.x.min() - 1300, top.x.max() + 1300
    vy0, vy1 = top.y.min() - 1100, top.y.max() + 1100
    inside = lambda x, y: vx0 + 300 < x < vx1 - 300 and vy0 + 300 < y < vy1 - 300
    if len(water):
        water.plot(ax=ax, color=WATER, linewidth=0, zorder=1)
    draw_net(ax, D, lw=1.6)
    arr = sorted([r for r in D["arrows"][:45] if inside(r["x1"], r["y1"])], key=lambda r: r["pax_h"])
    norm = Normalize(0, 80)
    for r in arr:
        ux, uy = r["x1"] - r["x0"], r["y1"] - r["y0"]
        n = np.hypot(ux, uy) or 1
        s = np.sqrt(r["pax_h"] / 100)
        arrow_patch(ax, r["x1"], r["y1"], ux / n, uy / n, 170 + 120 * s, 40 + 32 * s, RAMP(norm(r["stand_s"])))
    # the smoothest busy junction movements in view, teal
    best, seen = [], set()
    for r in D.get("best_arrows", []):
        if inside(r["x1"], r["y1"]) and r["stop_rate"] < 0.05 and r["name"] not in seen and len(best) < 4:
            best.append(r); seen.add(r["name"])
    for k, r in enumerate(best):
        ux, uy = r["x1"] - r["x0"], r["y1"] - r["y0"]
        n = np.hypot(ux, uy) or 1
        arrow_patch(ax, r["x1"], r["y1"], ux / n, uy / n, 330, 95, C_PLAT, z=6)
    used, marks = [], []
    for i, r in top.iterrows():
        dx = 420 if any(np.hypot(r.x - ux, r.y - uy) < 700 for ux, uy in used) else -420
        used.append((r.x, r.y))
        marks += [(r.x + dx, r.y + 380), (r.x, r.y)]
        ax.annotate(str(i + 1), (r.x, r.y), xytext=(r.x + dx, r.y + 380), fontsize=9.5, fontweight=700, color="white", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="none"), arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), zorder=8)
    for k, r in enumerate(best):                       # teal letter on the side clearest of the numbered markers
        cands = [(r["x1"] + ox, r["y1"] + oy) for ox, oy in ((330, -330), (-330, -330), (330, 330), (-330, 330))]
        cands = [c for c in cands if vy0 + 400 < c[1] < vy1 - 450] or cands
        tx, ty = max(cands, key=lambda c: min(np.hypot(c[0] - mx, c[1] - my) for mx, my in marks))
        marks.append((tx, ty))
        ax.annotate("ABCD"[k], (r["x1"], r["y1"]), xytext=(tx, ty), fontsize=8.5, fontweight=700, color="white",
                    ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.25", fc=C_PLAT, ec="none"),
                    arrowprops=dict(arrowstyle="-", color=C_PLAT, lw=0.6), zorder=8)
    ax.set_xlim(vx0, vx1); ax.set_ylim(vy0, vy1)
    ax.plot([vx1 - 1200, vx1 - 200], [vy0 + 250, vy0 + 250], color=INK2, lw=1.5, zorder=9)
    ax.text(vx1 - 700, vy0 + 330, "1 km", fontsize=8, ha="center", color=INK2, zorder=9)
    # legend lists
    lx, ly = 0.06, 0.235
    fig.text(lx, ly + 0.03, "Najdroższe skrzyżowania (godzin pasażerów dziennie)", fontsize=9.5, fontweight=600, color=INK2)
    for i, r in top.iterrows():
        col, row = i // 5, i % 5
        fig.text(lx + col * 0.46, ly - row * 0.020, f"{i + 1}. {r['name']} — {pl_num(r.pax_h)}", fontsize=8.6, color=INK)
    if best:
        by = ly - 5 * 0.020 - 0.012
        fig.text(lx, by, "Przykłady płynnego przejazdu (ruchliwe, prawie nikt nie staje)", fontsize=9.5, fontweight=600, color=C_PLAT)
        for k, r in enumerate(best):
            col, row = k % 2, k // 2
            fig.text(lx + col * 0.46, by - 0.024 - row * 0.020,
                     f"{'ABCD'[k]}. {disp(r['name'])} {ARW[parse_move(r['label'])[3]]} — {r['trams']} tramw., staje {r['stop_rate'] * 100:.0f}%",
                     fontsize=8.6, color=INK)
    colorbar(fig, [0.06, 0.79, 0.3, 0.010], norm, "Średnie czekanie na tramwaj, s", [0, 20, 40, 60, 80])
    fig.text(0.42, 0.785, "wielkość strzałki = łączny czas pasażerów", fontsize=8.5, color=INK2)
    footer(fig)
    save(fig, "01_mapa_skrzyzowania.png")


# ======================================================================================= 02 ranking
def fig_ranking(J):
    top = J.head(15).iloc[::-1]
    fig = plt.figure(figsize=(8, 10))
    k = J.iloc[0]
    header(fig, "15 skrzyżowań, które\nzabierają pasażerom najwięcej czasu",
           f"{k['name']}: ok. {pl_num(k.pax_h)} godzin pasażerów dziennie,\n"
           f"≈ {pl_num(k.pax_h * DAYS / 1000)} tys. godzin rocznie.")
    ax = fig.add_axes([0.42, 0.07, 0.36, 0.66])
    norm = Normalize(0, 60)
    y = np.arange(len(top))
    ax.barh(y, top.pax_h, color=[RAMP(norm(v)) for v in top.s_per_pax], height=0.68, edgecolor="none")
    ax.set_yticks(y); ax.set_yticklabels(top["name"], fontsize=9.5)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xticks([]);
    for s in ax.spines.values():
        s.set_visible(False)
    for yi, r in zip(y, top.itertuples()):
        ax.text(r.pax_h + 15, yi, f"{pl_num(r.pax_h)} h", va="center", fontsize=9.5, fontweight=600)
    ax.set_xlim(0, top.pax_h.max() * 1.25)
    # side columns
    ax2 = fig.add_axes([0.80, 0.07, 0.18, 0.66], sharey=ax); ax2.axis("off")
    for yi, r in zip(y, top.itertuples()):
        ax2.text(0.05, yi + 0.12, f"{r.s_per_pax:.0f} s", fontsize=10, fontweight=700, va="center")
        ax2.text(0.05, yi - 0.25, f"maks. {r.worst_s:.0f} s", fontsize=7.5, color=MUTED, va="center")
    ax.text(0, len(top) - 0.2, "godzin pasażerów dziennie", fontsize=9, color=INK2, transform=ax.transData, va="bottom")
    ax2.text(0.05, len(top) - 0.2, "na pasażera", fontsize=9, color=INK2, va="bottom")
    colorbar(fig, [0.06, 0.79, 0.3, 0.010], norm, "Średnio sekund czekania na pasażera", [0, 20, 40, 60])
    footer(fig)
    save(fig, "02_ranking_skrzyzowan.png")


# ======================================================================================= 03 junction focus
def offset(p, o):
    p = np.asarray(p, float)
    a = np.vstack([p[:1], p[:-1]]); b = np.vstack([p[1:], p[-1:]])
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])[:, None]; n[n == 0] = 1
    d /= n
    o = np.asarray(o, float).reshape(-1, 1) if np.ndim(o) else o
    return p + np.column_stack([d[:, 1], -d[:, 0]]) * o          # right-hand side, north-up coordinates


def to_circle(path, rc):
    """Clip a junction path (screen coords, y down) to the circle of radius rc, extending a short end straight out."""
    p = np.asarray(path, float)
    r = np.hypot(p[:, 0], p[:, 1])
    inside = np.flatnonzero(r <= rc)
    if len(inside) < 2:
        return path
    i0, i1 = inside[0], inside[-1]
    q = p[i0:i1 + 1].tolist()
    for end in (0, 1):
        a, b = (np.array(q[1]), np.array(q[0])) if end == 0 else (np.array(q[-2]), np.array(q[-1]))
        d = b - a; d /= (np.hypot(*d) or 1)
        # step outward to the circle: solve |b + t d| = rc
        bd, bb = b @ d, b @ b
        t = -bd + np.sqrt(max(bd * bd - bb + rc * rc, 0))
        pt = (b + d * t).tolist()
        if end == 0:
            q.insert(0, pt)
        else:
            q.append(pt)
    return q


def lane_offsets(moves, pt_m, base=5.0, gap=4.5, blend=45.0):
    """Parallel 'lanes': movements sharing an entry arm (or an exit arm) sit side by side, left turns inside.
    Returns {index: per-vertex offset in metres}, moving from the entry slot to the exit slot around the junction centre."""
    info = []
    for i, m in enumerate(moves):
        p = np.asarray(m["path"], float) * [1, -1]
        a, ai, b, bo = parse_move(m["label"])
        vin, vout = p[min(3, len(p) - 1)] - p[0], p[-1] - p[max(0, len(p) - 4)]
        turn = vin[0] * vout[1] - vin[1] * vout[0]                 # > 0 = left turn (north-up)
        info.append({"i": i, "p": p, "w": (2.2 + m["trams"] / 60) * pt_m, "in": (a, ai), "out": (b, bo),
                     "turn": turn / ((np.hypot(*vin) * np.hypot(*vout)) or 1)})
    def slots(key):
        off = {}
        groups = {}
        for f in info:
            groups.setdefault(f[key], []).append(f)
        for g in groups.values():
            acc = base
            for f in sorted(g, key=lambda f: -f["turn"]):             # left turns innermost
                off[f["i"]] = acc + f["w"] / 2
                acc += f["w"] + gap
        return off
    o_in, o_out = slots("in"), slots("out")
    out = {}
    for f in info:
        p = f["p"]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        sc = s[np.argmin(np.hypot(p[:, 0], p[:, 1]))]               # closest to the junction centre
        t = np.clip((s - (sc - blend)) / (2 * blend), 0, 1)
        t = t * t * (3 - 2 * t)                                     # smooth step
        out[f["i"]] = o_in[f["i"]] * (1 - t) + o_out[f["i"]] * t
    return out


def fig_junction(dg, rank, M, roads, water):
    cx, cy, R = dg["x"], dg["y"], 260
    moves = sorted(({**m, "path": to_circle(m["path"], 175)} for m in dg["moves"]), key=lambda m: -m["pax_h"])
    tot_trams = sum(m["trams"] for m in moves)
    s_pp = dg["tram_h"] * 3600 / tot_trams
    w = max(moves, key=lambda m: m["stand_s"] if m["trams"] >= 50 else 0)
    fig = plt.figure(figsize=(8, 10))
    fig.text(0.06, 0.965, f"#{rank} · skrzyżowanie", fontsize=10, color=MUTED, va="top", fontweight=600)
    fig.text(0.06, 0.94, dg["name"], fontsize=24 if len(dg["name"]) < 30 else 19, fontweight=800, family=HEAD, va="top")
    stats = [(f"{pl_num(dg['pax_h'])} h", "pasażerów traci\ntu dziennie"),
             (f"{s_pp:.0f} s", "średnio na pasażera\n(każdy przejazd)"),
             (f"{w['stand_s']:.0f} s", "najgorszy kierunek:\n" + wrap_move(move_pl(w["label"]))),
             (f"{pl_num(tot_trams)}", "tramwajów dziennie\nprzez skrzyżowanie")]
    for i, (big, small) in enumerate(stats):
        x = 0.06 + i * 0.23
        fig.text(x, 0.875, big, fontsize=19, fontweight=800, family=HEAD, color=RAMP(0.82) if i < 3 else INK, va="top")
        fig.text(x, 0.835, small, fontsize=8.6, color=INK2, va="top", linespacing=1.35)
    ax = fig.add_axes([0.06, 0.355, 0.88, 0.43])
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-R - 40, R + 40); ax.set_ylim(-R + 10, R - 10)
    clip = shapely.Point(cx, cy).buffer(R + 120)
    if len(water):
        wv = water[water.intersects(clip)]
        if len(wv):
            wv.translate(-cx, -cy).plot(ax=ax, color=WATER, linewidth=0, zorder=0)
    rv = roads[roads.intersects(clip)]
    for g, hier in zip(rv.geometry, rv.hierarchy.astype(float)):
        for part in getattr(g, "geoms", [g]):
            xy = np.asarray(part.coords) - [cx, cy]
            ax.plot(xy[:, 0], xy[:, 1], color=ROAD, lw=11 if hier <= 3 else 7 if hier <= 5 else 4, solid_capstyle="round", zorder=1)
    for t in dg["tracks"]:
        t = np.asarray(t, float); ax.plot(t[:, 0], -t[:, 1], color=NET, lw=3.2, solid_capstyle="round", zorder=2)
    norm = Normalize(0, 80)
    pt_m = (2 * R + 80) / (0.88 * 8 * 72)                   # metres per point
    lanes = lane_offsets(moves, pt_m)
    for k in sorted(range(len(moves)), key=lambda k: -moves[k]["trams"]):
        m = moves[k]
        p = np.asarray(m["path"], float); p[:, 1] *= -1
        if len(p) < 3:
            continue
        lw = 2.2 + m["trams"] / 60
        p = offset(p, lanes[k])
        col = RAMP(norm(m["stand_s"]))
        w_m = lw * pt_m
        hl, hw = 1.8 * w_m + 12, 2.1 * w_m + 5
        # walk back hl metres along the path from the tip -> base of the head; shaft ends exactly there
        seg = np.hypot(*np.diff(p, axis=0).T)
        back = np.concatenate([[0], np.cumsum(seg[::-1])])          # distance from the tip, vertex by vertex (reversed)
        k = min(np.searchsorted(back, hl), len(p) - 1)
        a_, b_ = p[len(p) - k], p[len(p) - k - 1] if k < len(p) else p[0]
        f = (hl - back[k - 1]) / (seg[len(p) - k - 1] or 1) if k >= 1 else 0
        base = a_ + (b_ - a_) * min(max(f, 0), 1)
        d = p[-1] - base; d /= (np.hypot(*d) or 1)
        n = np.array([-d[1], d[0]])
        shaft = np.vstack([p[:len(p) - k], base])
        ext = np.vstack([shaft, base + d * min(2.0, hl * .3)])       # tuck the shaft 2 m into the head (hides the seam)
        ax.plot(shaft[:, 0], shaft[:, 1], color="white", lw=lw + 2.5, solid_capstyle="butt", solid_joinstyle="round", zorder=3)
        ax.add_patch(Polygon([p[-1], base + n * hw / 2, base - n * hw / 2], facecolor=col, edgecolor="white", lw=1.2,
                             joinstyle="miter", zorder=4))
        ax.plot(ext[:, 0], ext[:, 1], color=col, lw=lw, solid_capstyle="butt", solid_joinstyle="round", zorder=5)
    # arm labels
    arms = []
    for m in moves:
        a, ai, b, bo = parse_move(m["label"])
        for pt, name in ((m["path"][0], f"{a} {PL[ai]}"), (m["path"][-1], f"{b} {PL[bo]}")):
            q = np.array([pt[0], -pt[1]], float)
            if not any(np.hypot(*(q - z)) < 80 for z, _ in arms):
                arms.append((q, name))
    for q, name in arms:
        r = np.hypot(*q) or 1
        k = min(1, (R - 30) / r)
        t = q * k + q / r * 22
        ha = "center" if abs(t[0]) < 60 else ("right" if t[0] > 0 else "left")
        ax.text(t[0], t[1], name, fontsize=10, fontweight=700, color=INK, ha=ha, va="center", zorder=7,
                bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.85))
    ax.plot([R - 60, R - 10], [-R + 25, -R + 25], color=INK2, lw=1.5)
    ax.text(R - 35, -R + 32, "50 m", fontsize=8, ha="center", color=INK2)
    ax.text(-R - 30, R - 30, "N ↑", fontsize=9, color=INK2)
    # movement table
    y = 0.275
    cols = [0.06, 0.47, 0.68, 0.79, 0.90]
    for x, h, ha in zip(cols, ["Kierunek", "Linie", "Staje", "Czeka", "Godz. pas."], ["left", "left", "right", "right", "right"]):
        fig.text(x + (0.06 if ha == "right" else 0), y, h.upper(), fontsize=7.8, color=MUTED, fontweight=600, ha=ha)
    for m in moves[:7]:
        y -= 0.026
        fig.patches.append(FancyBboxPatch((cols[0], y - 0.002), 0.012, 0.014, boxstyle="round,pad=0,rounding_size=0.002",
                                          transform=fig.transFigure, fc=RAMP(norm(m["stand_s"])), ec="none"))
        fig.text(cols[0] + 0.02, y, move_pl(m["label"]), fontsize=9.5, fontweight=600)
        fig.text(cols[1], y, " ".join(m["lines"]), fontsize=9.2, color=INK2)
        fig.text(cols[2] + 0.06, y, f"{m['stop_rate'] * 100:.0f}%", fontsize=9.5, ha="right")
        fig.text(cols[3] + 0.06, y, f"{m['stand_s']:.0f} s", fontsize=9.5, ha="right", fontweight=700)
        if m.get("plat_wait_s", 0) >= 3:
            fig.text(cols[3] + 0.062, y + 0.004, "*", fontsize=9, color=INK2, ha="left")
        fig.text(cols[4] + 0.06, y, pl_num(m["pax_h"]), fontsize=9.5, ha="right")
    fig.text(0.06, y - 0.027, "Staje = odsetek tramwajów zatrzymanych przed skrzyżowaniem (poza przystankiem). Czeka = średnio na każdy tramwaj.",
             fontsize=7.8, color=MUTED)
    if any(m.get("plat_wait_s", 0) >= 3 for m in moves[:7]):
        fig.text(0.06, y - 0.045, "* w tym czekanie na zielone na przystanku tuż przed skrzyżowaniem (szacunek: postój dłuższy niż na "
                 "przystankach bez świateł)", fontsize=7.8, color=MUTED)
    colorbar(fig, [0.06, 0.335, 0.3, 0.007], norm, "Czekanie na tramwaj, s", [0, 20, 40, 60, 80])
    fig.text(0.42, 0.33, "grubość strzałki = liczba tramwajów na dobę", fontsize=8.5, color=INK2)
    footer(fig)
    save(fig, f"03_skrz_{rank:02d}_{slug(dg['name'])}.png")


# ======================================================================================= corridors
def corr_frame(D):
    rows = []
    for c in D["corridors"]:
        ds = c["dirs"]
        runs = sum(d["runs"] for d in ds.values())
        mk = {k: sum(d["min_per_km"][k] * d["runs"] for d in ds.values()) / runs for k in ("moving", "platform", "line")}
        rows.append({"c": c, "street": c["street"], "runs": runs, **mk,
                     "kmh": sum(d["avg_kmh"] * d["runs"] for d in ds.values()) / runs,
                     "lines": sorted({l for d in ds.values() for l in d["lines"]}, key=lambda x: (len(x), x))})
    return pd.DataFrame(rows).sort_values("kmh", ascending=False).reset_index(drop=True)


def fig_corr_rank(CF):
    fig = plt.figure(figsize=(8, 10))
    f, s = CF.iloc[0], CF.iloc[-1]
    header(fig, f"{f.street} {f.kmh:.0f} km/h,\n{s.street} {s.kmh:.0f} km/h",
           ("Średnia prędkość autobusu na ulicy (z postojami). Czerwone = stanie poza\nprzystankiem: światła i korki — "
            "to odzyskują buspas i priorytet." if BUS else
            "Średnia prędkość tramwaju na ulicy (z postojami). Czerwone = stanie poza\nprzystankiem: światła i korki — "
            "to da się odzyskać priorytetem."))
    ax = fig.add_axes([0.30, 0.06, 0.56, 0.70])
    y = np.arange(len(CF))[::-1]
    left = np.zeros(len(CF))
    for k, col, lab in (("moving", C_MOVE, "jazda"), ("platform", C_PLAT, "przystanki"), ("line", C_LOST, "stanie poza przystankiem")):
        ax.barh(y, CF[k] - 0.02, left=left, color=col, height=0.66, label=lab, edgecolor="none")
        left = left + CF[k].to_numpy()
    for yi, r in zip(y, CF.itertuples()):
        ax.text(r.moving + r.platform + r.line + 0.06, yi, f"{r.kmh:.1f} km/h", va="center", fontsize=8.6, fontweight=600)
    ax.set_yticks(y); ax.set_yticklabels(CF.street, fontsize=9)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlim(0, (CF.moving + CF.platform + CF.line).max() * 1.2)
    ax.set_xlabel("minut na kilometr", fontsize=9)
    ax.xaxis.set_label_position("top"); ax.xaxis.tick_top(); ax.tick_params(axis="x", labelsize=8.5, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(-0.7, len(CF) - 0.3)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.05, 0.825), ncol=3, frameon=False, fontsize=9.5)
    footer(fig)
    save(fig, "04_ranking_korytarzy.png")


def smooth(a, k=5):
    a = np.array([np.nan if v is None else v for v in a], float)
    out = np.full_like(a, np.nan)
    h = k // 2
    for i in range(len(a)):
        w = a[max(0, i - h): i + h + 1]
        w = w[~np.isnan(w)]
        if len(w) and not np.isnan(a[i]):
            out[i] = w.mean()
    return out


SPEED_NORM = Normalize(6, 32)


def speed_col(v):
    return RAMP(1 - SPEED_NORM(np.clip(v, 6, 32)))


def fig_strips(CF):
    fig = plt.figure(figsize=(8, 10))
    header(fig, f"Kilometr po kilometrze:\ngdzie {'autobus' if BUS else 'tramwaj'} zwalnia",
           "Każda ulica od strony centrum (0 km). Górny pasek: jazda od centrum, dolny: do centrum.\n"
           "Prędkość z postojami, uśredniona na 250 m.")
    ax = fig.add_axes([0.27, 0.06, 0.70, 0.70])
    CS = CF.iloc[::-1].reset_index(drop=True)            # fastest at the top
    maxL = max(c["len_m"] for c in CS.c)
    for i, r in CS.iterrows():
        c = r.c
        for k, dy in (("out", 0.06), ("in", -0.36)):
            d = c["dirs"].get(k)
            if not d:
                continue
            v = smooth(d["speed"])
            for b, sp in enumerate(v):
                ax.add_patch(plt.Rectangle((b * 50 / 1000, i + dy), 0.05, 0.30, color=NET if np.isnan(sp) else speed_col(sp), lw=0))
        stops = (c["dirs"].get("out") or c["dirs"]["in"])["stops"]
        for _, s in stops:
            ax.plot([s / 1000] * 2, [i - 0.42, i - 0.38], color=INK2, lw=0.6)
    ax.set_yticks(range(len(CS))); ax.set_yticklabels([f"{r.street}  {r.kmh:.0f} km/h" for r in CS.itertuples()], fontsize=8.6)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlim(0, maxL / 1000 + 0.05); ax.set_ylim(-0.6, len(CS) - 0.3)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", labelsize=8.5, length=0)
    ax.set_xticks(range(int(maxL // 1000) + 1)); ax.set_xticklabels([f"{k} km" for k in range(int(maxL // 1000) + 1)])
    for sp in ax.spines.values():
        sp.set_visible(False)
    colorbar(fig, [0.06, 0.80, 0.32, 0.010], SPEED_NORM, "Prędkość, km/h  (kreski pod paskiem = przystanki)", [6, 12, 18, 24, 32], reverse=True)
    footer(fig)
    save(fig, "05_pasma_predkosci.png")


def fig_hours(c, grid_key="grid", fname=None, sub=None):
    ks = [k for k in ("out", "in") if k in c["dirs"]]
    fig = plt.figure(figsize=(8, 10))
    d0 = c["dirs"][ks[0]]
    header(fig, f"{c['street']}: prędkość\ngodzina po godzinie",
           sub or "Każda kratka to 100 m torów w jednej godzinie. Pionowe pasy = miejsca wolne przez cały dzień\n"
                  "(światła, przystanki), plamy w szczycie = korki.")
    for bi, k in enumerate(ks):
        d = c["dirs"][k]
        ax = fig.add_axes([0.14, (0.515 if BUS else 0.50) - bi * 0.36, 0.82, 0.22])
        g = np.array([[np.nan if v is None else v for v in row] for row in d[grid_key]], float)
        nb = g.shape[1]
        ax.imshow(np.where(np.isnan(g), np.nan, 1 - SPEED_NORM(np.clip(g, 6, 32))), cmap=RAMP, vmin=0, vmax=1, aspect="auto",
                  extent=[0, nb / 10, d["hours"][-1] + 1, d["hours"][0]], interpolation="nearest")
        ax.set_facecolor("#e9e9e6")
        ax.set_yticks(range(6, 24, 2)); ax.set_yticklabels([f"{h}:00" for h in range(6, 24, 2)], fontsize=8)
        ax.tick_params(length=0)
        ax.set_xticks([]);
        for sp in ax.spines.values():
            sp.set_visible(False)
        lab = f"od centrum (na {PL[c['out_compass']]})" if k == "out" else "do centrum"
        ln = d["lines"] if len(d["lines"]) <= 12 else d["lines"][:11] + [f"+{len(d['lines']) - 11}"]   # buses: many lines
        ax.set_title(f"{lab} · {d['avg_kmh']:.1f} km/h · linie {' '.join(ln)}", fontsize=10.5, fontweight=700, loc="left", color=INK, pad=6)
        last = -9
        y0 = d["hours"][-1] + 1
        if "lane" in d:                         # buses: existing bus lane (OSM) as a blue band right under the grid
            for b, v in enumerate(d["lane"]):
                if v >= 0.5:
                    ax.add_patch(Rectangle((b / 10, y0 + 0.15), 0.1, 0.5, color=C_LANE, lw=0, clip_on=False))
            y0 += 0.8
        for n, s in d["stops"]:
            x = s / 1000
            ax.plot([x, x], [y0, y0 + 0.4], color=INK2, lw=0.7, clip_on=False)
            if x - last > 0.12:
                ax.text(x, y0 + 0.8, n, rotation=55, fontsize=7.4, ha="right", va="top", color=INK2, rotation_mode="anchor")
                last = x
        ax.set_ylim(d["hours"][-1] + 1, d["hours"][0]); ax.set_xlim(0, nb / 10)
    colorbar(fig, [0.06, 0.79, 0.32, 0.010], SPEED_NORM, "Prędkość, km/h", [6, 12, 18, 24, 32], reverse=True)
    if any("lane" in c["dirs"][k] for k in ks):
        fig.patches.append(Rectangle((0.45, 0.7965), 0.035, 0.008, color=C_LANE, transform=fig.transFigure, figure=fig))
        fig.text(0.495, 0.8005, "istniejący buspas (OSM), pasek pod siatką", fontsize=9.5, color=INK2, va="center")
    footer(fig)
    save(fig, fname or f"06_godziny_{slug(c['street'])}.png")


def fig_peak_map(D, water):
    fig = plt.figure(figsize=(8, 10))
    i0 = D["slots"].index(15)
    mids = [4, 7.5, 10.5, 13.5, 16.5, 19.5, 23, 27.5, 33, 40]
    segs, cols, sp = [], [], []
    for a in D["anim"]:
        ch = [a[3][i] for i in (i0, i0 + 1) if a[3][i] != "-"]
        if not ch:
            continue
        v = np.mean([mids[int(x)] for x in ch])
        h = np.radians(a[2] * 45); dx, dy = np.sin(h) * 40, np.cos(h) * 40
        x, y = (a[0] + .5) * D["cell"], (a[1] + .5) * D["cell"]
        segs.append([(x - dx, y - dy), (x + dx, y + dy)]); sp.append(v)
    order = np.argsort(sp)[::-1]
    header(fig, "Poranny szczyt 7:30–8:30:\nprędkość tramwajów", "Co 80 m torów, bez postoju na przystankach. Czerwone = poniżej 12 km/h.")
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.73]); ax.set_aspect("equal"); ax.axis("off")
    if len(water):
        water.plot(ax=ax, color=WATER, linewidth=0, zorder=1)
    draw_net(ax, D, lw=0.6)
    ax.add_collection(LineCollection([segs[k] for k in order], colors=[speed_col(sp[k]) for k in order],
                                     linewidths=[3.2 if sp[k] < 13 else 2.0 for k in order], capstyle="butt", zorder=3))
    allp = np.concatenate([np.array(l) for l in D["net"]])
    ax.set_xlim(allp[:, 0].min() - 300, allp[:, 0].max() + 300); ax.set_ylim(allp[:, 1].min() - 300, allp[:, 1].max() + 300)
    colorbar(fig, [0.06, 0.81, 0.32, 0.010], SPEED_NORM, "Prędkość, km/h", [6, 12, 18, 24, 32], reverse=True)
    footer(fig)
    save(fig, "07_mapa_szczyt.png")


def fig_scatter(D):
    rows = []
    for c in D["corridors"]:
        for k, d in c["dirs"].items():
            rows.append({"street": c["street"], "k": k, "x": d["peak_places_h"], "y": d["avg_kmh"], "pax": d["pax_h_signal"],
                         "line": d["min_km_signal"]})
    P = pd.DataFrame(rows)
    fig = plt.figure(figsize=(8, 10))
    header(fig, "Najwięcej ludzi wiozą\nnajwolniejsze ulice",
           "Kropka = ulica w jednym kierunku. Wielkość = godziny pasażerów stracone na światłach\n"
           "(także na przystanku tuż przed skrzyżowaniem). Prawy dolny róg: tu priorytet\ndla tramwajów pomoże najwięcej osobom.")
    ax = fig.add_axes([0.12, 0.10, 0.82, 0.60])
    norm = Normalize(0, 1.4)
    ax.scatter(P.x, P.y, s=20 + P.pax * 0.7, c=[RAMP(norm(v)) for v in P.line], edgecolor="white", lw=1.2, alpha=0.95, zorder=3)
    lab = pd.concat([P.sort_values("pax", ascending=False).head(9), P[P.street.isin(["Światowida", "Sobieskiego"]) & (P.k == "in")],
                     P[P.street.isin(["Targowa", "Woronicza"])]]).drop_duplicates(["street", "k"])
    # the crowded big-and-slow group: numbers inside the dots + a key in the empty upper right
    crowd = lab[(lab.x > 8500) & (lab.y < 17.5)].sort_values("pax", ascending=False)
    lab = lab.drop(crowd.index)
    key_y = 0.97
    ax.text(0.70, key_y, "NAJWIĘCEJ GODZIN NA ŚWIATŁACH", transform=ax.transAxes, fontsize=7.6, color=MUTED, fontweight=600, va="top")
    for n, r in enumerate(crowd.itertuples(), 1):
        ax.text(r.x, r.y, str(n), ha="center", va="center", fontsize=8.5, fontweight=800, color="white", zorder=6)
        ax.text(0.70, key_y - 0.035 * n, f"{n}  {r.street} {'↗' if r.k == 'out' else '↙'} · {pl_num(r.pax)} h",
                transform=ax.transAxes, fontsize=8.8, fontweight=600, va="top", color=INK)
    ax.set_ylim(P.y.min() - 1.1, ax.get_ylim()[1])
    placed = []
    fig.canvas.draw()
    dots = [(ax.transData.transform((x, y)), np.sqrt(20 + p * 0.7) / 2 * fig.dpi / 72) for x, y, p in zip(P.x, P.y, P.pax)]
    for r in lab.sort_values("y", ascending=False).itertuples():
        base = 9 + np.sqrt(20 + r.pax * 0.7) / 2
        # twin direction of the same street just above -> label this one below
        below = bool(((P.street == r.street) & (P.k != r.k) & (P.y > r.y) & (P.y - r.y < 1.5) & ((P.x - r.x).abs() < 800)).any())
        own = ax.transData.transform((r.x, r.y))
        cands = sorted(((dx, sg * (base + dy)) for dy in range(0, 140, 7) for dx in (0, -45, 45, -90, 90) for sg in (1, -1)),
                       key=lambda c: np.hypot(c[0], c[1]) + ((4 if c[1] < 0 else 0) if not below else (0 if c[1] < 0 else 60)))
        fallback = None
        abox = ax.get_window_extent()
        for dx, off in cands:
            t = ax.annotate(f"{r.street} {'↗' if r.k == 'out' else '↙'}", (r.x, r.y), xytext=(dx, off), textcoords="offset points",
                            ha="center", va="bottom" if off > 0 else "top", fontsize=8.8, fontweight=600, zorder=5,
                            arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=0, shrinkB=2) if (abs(off) > base + 4 or dx) else None,
                            bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.85))
            bb = t.get_window_extent(fig.canvas.get_renderer()).expanded(1.05, 1.15)
            ok = (abox.x0 <= bb.x0 and bb.x1 <= abox.x1 + 40 and abox.y0 <= bb.y0 and bb.y1 <= abox.y1 + 30
                  and not any(bb.overlaps(q) for q in placed))
            if ok:
                clear = True
                for (cx, cy), rad in dots:
                    if abs(cx - own[0]) < 1 and abs(cy - own[1]) < 1:
                        continue
                    nx, ny = min(max(cx, bb.x0), bb.x1), min(max(cy, bb.y0), bb.y1)
                    if np.hypot(nx - cx, ny - cy) < rad:
                        clear = False; break
                if clear:
                    if fallback:
                        fallback[0].remove()
                    placed.append(bb); fallback = None; break
                if fallback is None:
                    fallback = (t, bb); continue
            t.remove()
        if fallback:
            placed.append(fallback[1])
    ax.set_xlabel("miejsc na godzinę w porannym szczycie (najbardziej obciążony odcinek)", fontsize=9.5)
    ax.set_ylabel("średnia prędkość, km/h", fontsize=9.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: pl_num(v)))
    ax.grid(color=RULE, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    colorbar(fig, [0.06, 0.765, 0.3, 0.010], norm, "Czekanie na światłach, min/km", [0, 0.5, 1, 1.4], fmt=lambda v: pl_num(v, 1))
    fig.text(0.42, 0.76, "↗ od centrum   ↙ do centrum", fontsize=8.5, color=INK2)
    footer(fig)
    save(fig, "08_pojemnosc_vs_predkosc.png")


# ======================================================================================= 09 near-side stops
def fig_nearside():
    f = C.OUT / f"nearside_{C.DATE}.csv"
    if not f.exists():
        print("   (no nearside csv - run near_side.py)")
        return
    N = pd.read_csv(f, dtype={"stop_id": str})
    top = N.sort_values("pax_h", ascending=False).head(15).iloc[::-1].reset_index(drop=True)
    fig = plt.figure(figsize=(8, 10.4))
    header(fig, "Przystanek przed skrzyżowaniem:\ntramwaj stoi, bo ma czerwone",
           f"Na {len(N)} przystankach tuż przed skrzyżowaniem tramwaje stoją dłużej, niż trwa\n"
           f"wymiana pasażerów. Łącznie ok. {pl_num(N.tram_h_low.sum())}–{pl_num(N.tram_h.sum())} godzin tramwajów dziennie\n"
           f"(≈ {pl_num(N.pax_h.sum() / 1000, 1)} tys. godzin pasażerów) — doliczone w rankingu skrzyżowań.")
    ax = fig.add_axes([0.40, 0.115, 0.34, 0.565])
    norm = Normalize(0, 60)
    y = np.arange(len(top))
    xmax = 130
    for yi, r in zip(y, top.itertuples()):
        nb = r.baseline == "same stop group"
        ax.plot([0, r.p50], [yi, yi], color=RULE, lw=0.8, zorder=0)
        ax.barh(yi, r.b_p85 - r.b_p50, left=r.b_p50, height=0.42, color=GREY_NB if nb else "none",
                edgecolor=GREY_ED, hatch=None if nb else "/////", lw=0.6 if not nb else 0, zorder=1)
        ax.plot([r.p50, min(r.p85, xmax)], [yi, yi], color="white", lw=9.5, solid_capstyle="round", zorder=2)
        ax.plot([r.p50, min(r.p85, xmax)], [yi, yi], color=RAMP(norm(r.hidden_s)), lw=7, solid_capstyle="round", zorder=3)
        ax.plot([r.p75], [yi], marker="|", ms=8, mew=1.8, color="white", zorder=4)
        if nb:   # own baseline from the stop's other post -> say so (Dw. Centralny: big interchange, long normal stop)
            why = "\n(duży węzeł przesiadkowy, długie wsiadanie)" if r.b_p50 >= 25 else ""
            ax.text(r.b_p50, yi - 0.30, f"wzorzec: drugi słupek przystanku, mediana {r.b_p50:.0f} s{why}", fontsize=6.6,
                    color=INK2, va="top", ha="left", zorder=5, linespacing=1.25)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.7, len(top) - 0.3)
    ax.set_xticks([0, 30, 60, 90, 120]); ax.set_xticklabels(["0", "30", "60", "90", "120 s"], fontsize=8.5)
    ax.tick_params(axis="x", length=3, pad=3, color=INK)
    for xv in (30, 60, 90, 120):
        ax.axvline(xv, color=RULE, lw=0.6, zorder=0)
    ax.set_yticks([])
    for k_, s in ax.spines.items():
        s.set_visible(k_ in ("left", "bottom"))
        s.set_color(INK); s.set_linewidth(1.0)
    for yi, r in zip(y, top.itertuples()):
        ax.text(-0.04, yi + 0.17, f"{r.stop_name} {ARW.get(r.dir, '')}", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=9.6, fontweight=700)
        jn = disp(r.junction)
        jn = jn if len(jn) <= 34 else jn[:33] + "…"
        ax.text(-0.04, yi - 0.22, f"przed: {jn} · {r.lines}", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=6.9, color=MUTED)
    ax2 = fig.add_axes([0.76, 0.115, 0.22, 0.565], sharey=ax); ax2.axis("off")
    for yi, r in zip(y, top.itertuples()):
        ax2.text(0.02, yi, f"{r.held_share * 100:.0f}%", fontsize=9.6, va="center")
        ax2.text(0.36, yi, f"+{r.hidden_s:.0f} s", fontsize=9.6, va="center", fontweight=700)
        ax2.text(1.0, yi, pl_num(r.pax_h), fontsize=9.6, va="center", ha="right")
    for x, t, ha in ((0.02, "stoi za\ndługo", "left"), (0.36, "czeka\n(śr.)", "left"), (1.0, "godz. pas.\n/ dobę", "right")):
        ax2.text(x, len(top) - 0.35, t.upper(), fontsize=6.8, color=MUTED, fontweight=600, va="bottom", ha=ha, linespacing=1.2)
    ax.text(0, len(top) - 0.35, "POSTÓJ NA PRZYSTANKU, s", fontsize=6.8, color=MUTED, fontweight=600, va="bottom")
    # key
    kx, ky = 0.06, 0.785
    fig.patches.append(FancyBboxPatch((kx, ky), 0.05, 0.011, boxstyle="round,pad=0,rounding_size=0.005",
                                      transform=fig.transFigure, fc=RAMP(0.75), ec="none"))
    fig.text(kx + 0.06, ky + 0.0055, "ten przystanek (kreska = 75. perc.)", fontsize=8.3, color=INK2, va="center")
    fig.text(kx, ky - 0.016, "SZACOWANY ZWYKŁY POSTÓJ (BEZ ŚWIATEŁ):", fontsize=6.8, color=MUTED, fontweight=600, va="center")
    fig.patches.append(Rectangle((kx, ky - 0.036), 0.05, 0.011, transform=fig.transFigure, fc=GREY_NB, ec="none"))
    fig.text(kx + 0.06, ky - 0.0305, "wg sąsiedniego słupka bez świateł", fontsize=8.3, color=INK2, va="center")
    fig.patches.append(Rectangle((kx, ky - 0.054), 0.05, 0.011, transform=fig.transFigure, fc="none", ec=GREY_ED,
                                 hatch="/////", lw=0.6))
    fig.text(kx + 0.06, ky - 0.0485, "wg podobnie obłożonych przystanków bez świateł", fontsize=8.3, color=INK2, va="center")
    fig.text(kx, ky - 0.068, "paski: od mediany do 85. percentyla postoju", fontsize=7.6, color=MUTED, va="center")
    colorbar(fig, [0.60, 0.765, 0.34, 0.008], norm, "Czekanie na zielone, s na tramwaj", [0, 20, 40, 60])
    fig.text(0.06, 0.087,"Stoi za długo = odsetek tramwajów stojących dłużej niż 85% postojów na porównywalnych przystankach bez świateł\n"
             "(spodziewane ok. 15%). Czeka = średnia nadwyżka postoju; najdłuższe 10% postojów przycięte (spóźnieni pasażerowie, awarie).",
             fontsize=7.2, color=MUTED, va="top", linespacing=1.4)
    footer(fig)
    save(fig, "09_przystanki_przed_skrzyzowaniem.png")


def main():
    D, M, J = load()
    allp = np.concatenate([np.array(l) for l in D["net"]])
    bounds = (*allp.min(0), *allp.max(0))
    water = context_layers(bounds)
    bb = gpd.GeoSeries([shapely.box(*bounds).buffer(400)], crs=C.CRS).to_crs(4326).total_bounds
    roads = gpd.read_file(C.OSM_ROADS, bbox=tuple(bb)).to_crs(C.CRS)
    roads = roads[roads.hierarchy.astype(float) <= 7]
    print("writing", OUT)
    fig_map(D, J, water)
    fig_ranking(J)
    rank = {r.j: i + 1 for i, r in J.iterrows()}
    for old in OUT.glob("03_skrz_*.png"):          # ranks / names change between runs -> drop stale cards
        old.unlink()
    for dg in sorted(D["diagrams"], key=lambda d: rank.get(d["j"], 99)):
        fig_junction(dg, rank.get(dg["j"], 99), M, roads, water)
    CF = corr_frame(D)
    fig_corr_rank(CF)
    fig_strips(CF)
    for name in ("Puławska", "Grójecka", "Targowa", "Al. Solidarności", "Marszałkowska", "Sobieskiego", "Światowida"):
        c = next((c for c in D["corridors"] if c["street"].startswith(name)), None)
        if c:
            fig_hours(c)
    fig_peak_map(D, water)
    fig_scatter(D)
    fig_nearside()


if __name__ == "__main__":
    main()
