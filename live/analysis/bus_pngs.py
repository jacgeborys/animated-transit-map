"""
Bus step 4 — Polish PNG set for buses (run with TA_MODE=bus, after bus_corridors.py). Same look as the tram set.

  04_ranking_korytarzy.png       minutes per km: moving / platforms / standing elsewhere, busiest bus corridors
  05_pasma_predkosci.png         every corridor as a strip coloured by speed (city-centre end = 0)
  06_godziny_<street>.png        hour x distance speed WITHOUT platform dwell, corridors with the most congestion;
                                 blue band = existing bus lane (OSM)
  12_mapa_korki.png              city map: bus-hours lost to congestion per day (vs free flow) + existing bus lanes
  12_mapa_korki_centrum.png      the same, zoomed on the centre
  13_kandydaci_buspasy.png       stretches slow in the peak, ranked by bus-hours lost / day, with/without a bus lane

Output: _output/png/bus/    Usage: TA_MODE=bus py -3.11 live/analysis/bus_pngs.py
"""

import json

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

import ta_config as C
assert C.MODE == "bus", "run with TA_MODE=bus"
import pngs as P
from pngs import plt, header, footer, colorbar, save, slug, pl_num, RAMP, INK, INK2, MUTED, RULE, NET, WATER, C_LANE, PL, ARW

N_RANK = 40                 # corridors in the ranking / strips (busiest by buses/day)
N_HOURS = 14                # hour grids for the most congested corridors
N_CAND = 25
LOST_NORM = Normalize(0, 1.5)  # bus-h lost per day per 80 m cell
MIN_LOST = 0.1                 # cells drawn on the map
LANE_MAP = "#8fb3ee"           # existing bus lanes on the maps: light, under the congestion


def load():
    return json.loads((C.OUT / f"corridors_{C.DATE}.json").read_text(encoding="utf-8"))


def rank_label(street, n=34):
    """'Puławska: Sójki – Mysiadło' -> 'Puławska · Mysiadło' (ranking / strip labels must fit the left column)."""
    base, _, part = street.partition(": ")
    lab = f"{base} · {part.split(' – ')[-1]}" if part else base
    return lab if len(lab) <= n else lab[:n - 1] + "…"


def lost_col(v):
    return RAMP(LOST_NORM(np.clip(v, LOST_NORM.vmin, LOST_NORM.vmax)))


def fig_map(D, water, bounds, fname, title, sub):
    fig = plt.figure(figsize=(8, 10))
    header(fig, title, sub)
    ax = fig.add_axes([0.02, 0.065, 0.96, 0.695]); ax.set_aspect("equal"); ax.axis("off")
    if len(water):
        water.plot(ax=ax, color=WATER, linewidth=0, zorder=1)
    P.draw_net(ax, D, lw=0.5)
    ax.add_collection(LineCollection([np.array(l) for l in D["lanes"]], colors=LANE_MAP, linewidths=1.3, capstyle="round", zorder=3))
    cells = [c for c in D["cells"] if c[5] >= MIN_LOST]
    cells.sort(key=lambda c: c[5])
    segs, cols, lws = [], [], []
    for ax_, ay_, hs, pk, ref, lost, trips, lane in cells:
        h = np.radians(hs * 45); dx, dy = np.sin(h) * D["cell"] / 2, np.cos(h) * D["cell"] / 2
        nx, ny = np.cos(h) * 9, -np.sin(h) * 9                    # right-hand side offset: two directions side by side
        x, y = (ax_ + .5) * D["cell"] + nx, (ay_ + .5) * D["cell"] + ny
        segs.append([(x - dx, y - dy), (x + dx, y + dy)])
        cols.append(lost_col(lost)); lws.append(1.8 + 3.2 * min(lost, LOST_NORM.vmax) / LOST_NORM.vmax)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lws, capstyle="butt", zorder=4))
    x0, y0, x1, y1 = bounds
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    colorbar(fig, [0.06, 0.775, 0.32, 0.010], LOST_NORM, "Godziny autobusów stracone na dobę, na 80 m ulicy",
             [0, 0.5, 1, 1.5], fmt=lambda v: pl_num(v, 1) + ("+" if v == LOST_NORM.vmax else ""))
    fig.legend(handles=[Line2D([], [], color=LANE_MAP, lw=2.5, label="istniejący buspas (OSM)")],
               loc="upper left", bbox_to_anchor=(0.52, 0.805), frameon=False, fontsize=9.5)
    footer(fig)
    save(fig, fname)


def fig_candidates(D):
    CA = pd.DataFrame(D["candidates"])
    CA = CA[CA.lost_bus_h > 0].sort_values("lost_bus_h", ascending=False).head(N_CAND).reset_index(drop=True)
    tot = pd.DataFrame(D["candidates"])
    nolane = tot[tot.lane_share < 0.5]
    fig = plt.figure(figsize=(8, 10.5))
    header(fig, "Gdzie buspas da najwięcej:\nkorki na trasach autobusów",
           f"Odcinki, na których w szczycie autobus jedzie wyraźnie wolniej niż poza nim\n"
           f"(bez postojów na przystankach). Pasek = godziny autobusów stracone w ciągu dnia.\n"
           f"Bez buspasu: {len(nolane)} odcinków, razem {pl_num(nolane.lost_bus_h.sum())} h autobusów na dobę.", y=0.97)
    ax = fig.add_axes([0.47, 0.065, 0.36, 0.64])
    y = np.arange(len(CA))[::-1]
    has = CA.lane_share >= 0.5
    ax.barh(y, CA.lost_bus_h, color=np.where(has, C_LANE, P.C_LOST), height=0.68, edgecolor="none")
    xmax = CA.lost_bus_h.max()
    for yi, r in zip(y, CA.itertuples()):
        ax.text(r.lost_bus_h + xmax * 0.02, yi + 0.12, f"{r.lost_bus_h:.0f} h", va="center", fontsize=8.4, fontweight=700)
        ax.text(r.lost_bus_h + xmax * 0.02, yi - 0.26, f"{r.ref_kmh:.0f}→{r.peak_kmh:.0f} km/h · {r.peak_tph:.0f}/h",
                va="center", fontsize=6.6, color=INK2)
    labs = [f"{r.street.split(':')[0]} {ARW.get(r.compass, '')}  {pl_num(r.len_m / 1000, 1)} km" for r in CA.itertuples()]
    subs = [f"{r['from']} → {r['to']}" if r["to"] else r["from"] for _, r in CA.iterrows()]
    ax.set_yticks(y); ax.set_yticklabels([""] * len(y))
    for yi, a, b in zip(y, labs, subs):
        ax.text(-0.02, yi + 0.13, a, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.6, fontweight=600)
        ax.text(-0.02, yi - 0.25, b if len(b) < 46 else b[:44] + "…", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=6.8, color=INK2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, xmax * 1.45); ax.set_ylim(-0.7, len(CA) - 0.3)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", labelsize=8, length=0)
    ax.set_xlabel("godziny autobusów straconych na dobę", fontsize=8.6); ax.xaxis.set_label_position("top")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.6); ax.set_axisbelow(True)
    fig.legend(handles=[Patch(color=P.C_LOST, label="brak buspasu"), Patch(color=C_LANE, label="jest buspas (OSM) — a i tak korek")],
               loc="upper left", bbox_to_anchor=(0.05, 0.80), ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.06, 0.758,"pod paskiem: prędkość bez korków → w szczycie · autobusów na godzinę w szczycie (7–9)",
             fontsize=8, color=INK2)
    P.FOOT = (P.FOOT.split("\n")[0] + "\nBez korków = średnia z 2.–4. najszybszej godziny dnia na danym odcinku; szczyt = 7–9 i 15–18. "
              "Buspasy: OpenStreetMap (stan z analizy buspasów).")
    footer(fig)
    save(fig, "13_kandydaci_buspasy.png")


def main():
    D = load()
    allp = np.concatenate([np.array(l) for l in D["net"]])
    water = P.context_layers((*allp.min(0), *allp.max(0)))
    print("writing", P.OUT)
    CF = P.corr_frame(D)
    busiest = CF.sort_values("runs", ascending=False).head(N_RANK)
    CF = CF[CF.index.isin(busiest.index)].reset_index(drop=True)
    CF["street"] = CF.street.map(rank_label)
    P.fig_corr_rank(CF)
    P.fig_strips(CF)
    for old in P.OUT.glob("06_godziny_*.png"):
        old.unlink()
    cong = sorted(D["corridors"], key=lambda c: -sum(d["lost_bus_h"] for d in c["dirs"].values()))
    for c in cong[:N_HOURS]:
        lost = sum(d["lost_bus_h"] for d in c["dirs"].values())
        base, _, part = c["street"].partition(": ")          # "Al. Jerozolimskie: A – B" -> title + part in the subtitle
        P.fig_hours({**c, "street": base}, grid_key="grid_nd", fname=f"06_godziny_{slug(c['street'])}.png",
                    sub=((f"{part} · kratka = 100 m × 1 godzina, bez postojów na przystankach.\n" if part else
                          "Każda kratka to 100 m ulicy w jednej godzinie, bez postojów na przystankach.\n") +
                         f"Pionowe pasy = światła przez cały dzień, plamy w szczycie = korki ({lost:.0f} h autobusów/dobę)."))
    # maps: whole network core and centre
    cx = np.array([(c[0] + .5) * D["cell"] for c in D["cells"] if c[5] >= MIN_LOST])
    cy = np.array([(c[1] + .5) * D["cell"] for c in D["cells"] if c[5] >= MIN_LOST])
    x0, x1 = np.percentile(cx, [1, 99]); y0, y1 = np.percentile(cy, [1, 99])
    w, h = x1 - x0, y1 - y0
    if h / w < 0.73 * 10 / (0.96 * 8):                         # keep the axes' aspect, pad the short side
        h2 = w * 0.73 * 10 / (0.96 * 8); y0, y1 = (y0 + y1) / 2 - h2 / 2, (y0 + y1) / 2 + h2 / 2
    else:
        w2 = h / (0.73 * 10 / (0.96 * 8)); x0, x1 = (x0 + x1) / 2 - w2 / 2, (x0 + x1) / 2 + w2 / 2
    tot = D["totals"]["lost_bus_h_cells"]
    fig_map(D, water, (x0 - 500, y0 - 500, x1 + 500, y1 + 500), "12_mapa_korki.png",
            "Gdzie korki zabierają\nautobusom czas",
            f"Strata w porównaniu z jazdą bez korków (najszybsze godziny dnia), bez postojów na przystankach.\n"
            f"Razem ok. {pl_num(tot)} godzin autobusów na dobę. Jasnoniebieskie linie = buspas już jest.")
    cxm, cym, half = 637600, 487600, 4200
    fig_map(D, water, (cxm - half, cym - half * 0.95, cxm + half, cym + half * 0.95), "12_mapa_korki_centrum.png",
            "Centrum: gdzie korki\nzabierają autobusom czas",
            "Strata w porównaniu z jazdą bez korków (najszybsze godziny dnia), bez postojów na przystankach.\n"
            "Obie strony ulicy osobno (ruch prawostronny). Jasnoniebieskie linie = buspas już jest.")
    fig_candidates(D)


if __name__ == "__main__":
    main()
