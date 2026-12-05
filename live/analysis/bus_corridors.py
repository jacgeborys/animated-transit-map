"""
Bus step 3 — bus CORRIDORS, congestion by hour and bus-lane candidates (run with TA_MODE=bus).

Corridors (line-agnostic: a bus lane belongs to a street, not to a line)
  * every bus shape sampled every 10 m with the OSM street it runs on (network.py)
  * buses/day through each 50 m cell of a street, per travel direction (all lines) -> keep >= CORR_MIN_BUSES / 2
    (per direction: on dual carriageways the two directions fall in different cells)
  * the kept cells of one street are split into spatially separate parts (DBSCAN 60 m), parts >= 1.2 km;
    reference = longest observed shape run inside the part, 0 = end nearer PKiN
  * every interval of every line on that part is placed on the reference (distance s, outbound / inbound)

Congestion = what a bus lane can win back
  * time WITHOUT platform dwell (moving + standing away from stops), per 100 m bin, per hour
  * free-flow pace of a bin = mean of the 2nd-4th fastest hours (hours with >= REF_MIN_DT s of observed time)
  * lost time = sum over intervals of dt - dm x free-flow pace, per (bin, hour), negatives clipped to 0
    -> bus-hours / day; passenger-hours with the load-factor assumption (ta_config) and the planned bus size
  * dwell at stops is left out: busier stops in the peak are not something a lane fixes
  * existing bus lanes: bus_lanes/_output/bus_lane_need.gpkg (layer bus_dir, bus_lane = 1; OSM, oriented in
    travel direction) matched to the bus samples within LANE_SNAP_M and +-40 degrees

Bus-lane candidates: per corridor direction, runs of 100 m bins where the PEAK pace is >= CAND_MIN_S_KM slower
than free flow (3-bin smoothing), >= CAND_MIN_LEN m, ranked by bus-hours lost per day.

Output: _output/bus/corridors_<date>.json (for bus_pngs.py), corridors_<date>.csv, bus_lane_candidates_<date>.csv
Usage:  TA_MODE=bus py -3.11 live/analysis/bus_corridors.py    (after match_trips.py and network.py in bus mode)
"""

import json

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from sklearn.cluster import DBSCAN

import ta_config as C
import ta_common as T
from corridors import short, compass, lf, CENTRE, COMPASS

assert C.MODE == "bus", "run with TA_MODE=bus"

STEP = 10
CORR_MIN_BUSES = 500           # buses/day through a 50 m street cell, both directions: >= 250 in the bus's own direction
REF_GAP = 20                   # reference run may bridge 200 m where the street is less busy (lines turning off)
CORR_MIN_LEN = 1200
BIN_M = 50
GRID_M = 100
REF_MIN_DT = 300               # s of observed (non-dwell) time an hour-bin needs to define free flow
CAND_MIN_S_KM = 30             # peak slower than free flow by >= 30 s per km
CAND_MIN_LEN = 300
CELL = 80                      # map cells
LANE_SNAP_M = 20
LANES_GPKG = C.ROOT / "bus_lanes" / "_output" / "bus_lane_need.gpkg"
HOURS = list(range(5, 24))


def lane_points():
    """Existing bus lanes as 5 m points with travel heading."""
    g = gpd.read_file(LANES_GPKG, layer="bus_dir")
    g = g[g.bus_lane == 1].to_crs(C.CRS)
    xs, ys, hs = [], [], []
    for L in g.geometry:
        for part in getattr(L, "geoms", [L]):
            if part.length < 1:
                continue
            m = np.arange(0, part.length, 5.0)
            a = shapely.line_interpolate_point(part, np.maximum(m - 3, 0))
            b = shapely.line_interpolate_point(part, np.minimum(m + 3, part.length))
            p = shapely.line_interpolate_point(part, m)
            xs.append(shapely.get_x(p)); ys.append(shapely.get_y(p))
            hs.append(np.degrees(np.arctan2(shapely.get_x(b) - shapely.get_x(a), shapely.get_y(b) - shapely.get_y(a))) % 360)
    lines = [[[round(x), round(y)] for x, y in shapely.get_coordinates(shapely.simplify(L, 5))] for L in g.geometry
             for L in getattr(L, "geoms", [L])]
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(hs), lines


def on_lane(x, y, h, LP):
    """True where a point with travel heading h has an existing bus lane in the same direction nearby."""
    lx, ly, lh, _ = LP
    tree = shapely.STRtree(shapely.points(lx, ly))
    ip, il = tree.query(shapely.points(x, y), predicate="dwithin", distance=LANE_SNAP_M)
    dh = np.abs((np.asarray(h)[ip] - lh[il] + 180) % 360 - 180)
    hit = np.zeros(len(x), bool)
    hit[ip[dh < 40]] = True
    return hit


def free_flow(df, keys):
    """Free-flow pace (s/m) per key: mean of the 2nd-4th fastest qualifying hours of non-dwell time."""
    h = df.groupby(keys + ["hour"]).agg(dm=("dm", "sum"), dt=("dt", "sum"))
    h = h[(h.dt >= REF_MIN_DT) & (h.dm > 0)]
    h["pace"] = h.dt / h.dm
    h = h.sort_values("pace")
    r = h.groupby(level=keys).pace.apply(lambda v: v.iloc[1:4].mean() if len(v) >= 4 else np.nan)
    return r.dropna().rename("ref_pace")


def stretch_compass(ref, s0, s1, out):
    a = shapely.line_interpolate_point(ref, s0); b = shapely.line_interpolate_point(ref, min(s1, ref.length))
    dx, dy = shapely.get_x(b) - shapely.get_x(a), shapely.get_y(b) - shapely.get_y(a)
    return compass(dx, dy) if out else compass(-dx, -dy)


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    trips, st, shp = T.load_gtfs()
    geoms = T.shape_lines(shp)
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    obs["places"] = obs.places.fillna(C.BUS_PLACES_DEFAULT)
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet")
    ns["idx"] = np.rint(ns.m / STEP).astype(int)
    iv = pd.read_parquet(C.CACHE / f"intervals_{C.DATE}.parquet")
    iv = iv[~iv.anomaly & (iv.kmh <= 90)].join(   # GPS jumps only; dm < 300 m dropped 11 % of distance (fast stretches)
        obs.set_index("trip_id")[["shape_id", "route_id", "places"]], on="trip_id")
    iv["idx"] = np.rint((iv.m + iv.dm / 2) / STEP).astype(int)
    print(f"{len(iv):,} intervals, {obs.trip_id.nunique():,} observed bus trips")

    rep_trip = obs.groupby("shape_id").trip_id.first()
    st_sh = st[st.trip_id.isin(rep_trip.values)].merge(rep_trip.rename("trip_id").reset_index(), on="trip_id")
    LP = lane_points()
    print(f"existing bus lanes: {len(LP[3])} pieces")

    # ===================================================================== corridors
    nt = obs.groupby("shape_id").size()
    ns["runs"] = ns.shape_id.map(nt).fillna(0)
    ns["cx"], ns["cy"] = np.floor(ns.x / 50).astype(int), np.floor(ns.y / 50).astype(int)
    named = ns[ns.street.notna() & (ns.runs > 0)]
    named = named.assign(hq=(np.floor(((named.heading + 45) % 360) / 90)).astype(int))   # travel direction, 4 sectors
    k = ["street", "cx", "cy", "hq"]
    dens = named.drop_duplicates(k + ["shape_id"]).groupby(k).runs.sum()            # buses/day in this direction
    named = named.join(dens.rename("dens"), on=k)
    busy = named[named.dens >= CORR_MIN_BUSES / 2]

    ns_by_shape = {k: g for k, g in ns.groupby("shape_id")}
    corridors, parts = [], []
    for street, g in busy.groupby("street"):
        cl = DBSCAN(eps=60, min_samples=3).fit_predict(g[["x", "y"]].to_numpy())
        for c in set(cl) - {-1}:
            gc = g[cl == c]
            best, blen = None, 0
            for sid, h in gc.groupby("shape_id"):
                ix = h.idx.to_numpy()
                for run in np.split(ix, np.flatnonzero(np.diff(ix) > REF_GAP) + 1):   # gaps <= REF_GAP samples bridged
                    sh = ns_by_shape[sid]
                    r = sh[(sh.idx >= run[0]) & (sh.idx <= run[-1])]
                    if len(r) < 2:
                        continue
                    # cut at the point farthest from the start: a line running out and back along the street
                    # (terminus loop) must not become one reference that folds onto itself
                    d = np.hypot(r.x.to_numpy() - r.x.iloc[0], r.y.to_numpy() - r.y.iloc[0])
                    k = int(d.argmax())
                    if d[k] > blen:
                        blen, best = d[k], r.iloc[:k + 1]
            if best is None or blen < CORR_MIN_LEN * 0.9:
                continue
            ref = shapely.linestrings(best[["x", "y"]].to_numpy())
            d0 = np.hypot(best.x.iloc[0] - CENTRE[0], best.y.iloc[0] - CENTRE[1])
            d1 = np.hypot(best.x.iloc[-1] - CENTRE[0], best.y.iloc[-1] - CENTRE[1])
            if d1 < d0:
                ref = shapely.reverse(ref)
            gs = ns[ns.street == street]                    # all samples of the street near this part (not only busy cells)
            p = shapely.points(gs.x, gs.y)
            dist = shapely.distance(ref, p)
            s = shapely.line_locate_point(ref, p)
            t1 = shapely.line_interpolate_point(ref, np.minimum(s + 5, ref.length))
            t0 = shapely.line_interpolate_point(ref, np.maximum(s - 5, 0))
            tang = np.degrees(np.arctan2(shapely.get_x(t1) - shapely.get_x(t0), shapely.get_y(t1) - shapely.get_y(t0))) % 360
            dh = (gs.heading.to_numpy() - tang + 180) % 360 - 180
            ok = (dist < 30) & (np.abs(np.abs(dh) - 90) > 45) & (s > 1) & (s < ref.length - 1)
            cid = len(corridors)
            parts.append(pd.DataFrame({"shape_id": gs.shape_id.to_numpy()[ok], "idx": gs.idx.to_numpy()[ok], "s": s[ok],
                                       "out": np.abs(dh[ok]) < 90, "cid": cid, "x": gs.x.to_numpy()[ok],
                                       "y": gs.y.to_numpy()[ok], "heading": gs.heading.to_numpy()[ok]}))
            st_pt, end_pt = shapely.get_point(ref, 0), shapely.get_point(ref, -1)
            mid = shapely.line_interpolate_point(ref, ref.length / 2)
            corridors.append({"cid": cid, "street": short(street), "street_full": street, "len_m": ref.length, "ref": ref,
                              "out_compass": compass(shapely.get_x(end_pt) - shapely.get_x(st_pt),
                                                     shapely.get_y(end_pt) - shapely.get_y(st_pt)),
                              "mid": (shapely.get_x(mid), shapely.get_y(mid))})
    CS = pd.concat(parts).drop_duplicates(["shape_id", "idx"])
    CS["lane"] = on_lane(CS.x.to_numpy(), CS.y.to_numpy(), CS.heading.to_numpy(), LP)
    cdf = pd.DataFrame(corridors)
    print(f"{len(cdf)} corridors")

    ivc = iv[iv.zone != "terminus"].merge(CS[["shape_id", "idx", "s", "out", "cid"]], on=["shape_id", "idx"])
    ivc["kind"] = np.where(~ivc.stand, "moving", np.where(ivc.zone == "platform", "platform", "line"))
    ivc["hour"] = (ivc.t0 // 3600).astype(int)
    ivc["bin"] = (ivc.s // BIN_M).astype(int)
    ivc["gb"] = (ivc.s // GRID_M).astype(int)
    ivc["pax_s"] = ivc.dt * ivc.places * lf(ivc.t0)
    nd = ivc[ivc.kind != "platform"].copy()                          # no platform dwell
    ref = free_flow(nd, ["cid", "out", "gb"])
    nd = nd.join(ref, on=["cid", "out", "gb"])
    nd["excess"] = nd.dt - nd.dm * nd.ref_pace
    nd["pax_excess"] = nd.excess * nd.places * lf(nd.t0)
    hb = nd.groupby(["cid", "out", "gb", "hour"]).agg(dm=("dm", "sum"), dt=("dt", "sum"), ex=("excess", "sum"),
                                                     pex=("pax_excess", "sum"), ref_pace=("ref_pace", "first"))
    hb["ex"] = hb.ex.clip(lower=0)
    hb["pex"] = hb.pex.where(hb.ex > 0, 0).clip(lower=0)

    stops_s = st_sh.copy()
    stops_s["idx"] = np.rint(stops_s.m / STEP).astype(int)
    stops_s = stops_s.merge(CS[["shape_id", "idx", "s", "out", "cid"]], on=["shape_id", "idx"])
    # streets with several parts: "Street: first stop – last stop" (stops along the outbound direction)
    for street, g in cdf.groupby("street"):
        if len(g) > 1:
            for i in g.index:
                sp = stops_s[stops_s.cid == cdf.at[i, "cid"]].groupby("stop_name").s.median().sort_values()
                if len(sp) >= 2:
                    cdf.at[i, "street"] = f"{street}: {sp.index[0]} – {sp.index[-1]}"
                else:
                    mx, my = cdf.at[i, "mid"]
                    cdf.at[i, "street"] = f"{street} ({compass(mx - CENTRE[0], my - CENTRE[1])})"
    lane_bins = CS.assign(gb=(CS.s // GRID_M).astype(int)).groupby(["cid", "out", "gb"]).lane.mean()

    out_c, cands = [], []
    for c in cdf.itertuples():
        q = ivc[ivc.cid == c.cid]
        if q.empty:
            continue
        nb, ng = int(np.ceil(c.len_m / BIN_M)), int(np.ceil(c.len_m / GRID_M))
        dirs = {}
        for o, qd in q.groupby("out"):
            runs = qd.trip_id.nunique()
            if runs < 100:
                continue
            day = qd[(qd.hour >= 6) & (qd.hour < 21)]
            gb = day.groupby("bin").agg(dm=("dm", "sum"), dt=("dt", "sum"))
            gp = day[T.peak(day.t0)].groupby("bin").agg(dm=("dm", "sum"), dt=("dt", "sum"))
            sp = lambda gg: [None if (b not in gg.index or gg.dt[b] < 120) else round(gg.dm[b] / gg.dt[b] * 3.6, 1) for b in range(nb)]

            def grid(df):
                hm = df.groupby(["hour", "gb"]).agg(dm=("dm", "sum"), dt=("dt", "sum"))
                return [[None if ((h, b) not in hm.index or hm.dt[(h, b)] < 60) else round(hm.dm[(h, b)] / hm.dt[(h, b)] * 3.6, 1)
                         for b in range(ng)] for h in HOURS]

            pk = qd[(qd.t0 >= 7 * 3600) & (qd.t0 < 9 * 3600)].drop_duplicates(["trip_id", "bin"])
            pk = pk.groupby("bin").agg(n=("trip_id", "size"), places=("places", "sum")).sort_values("n").iloc[-1]
            split = qd.groupby("kind").dt.sum()
            km = qd.dm.sum() / 1000
            stp = stops_s[(stops_s.cid == c.cid) & (stops_s.out == o)].groupby("stop_name").s.median().sort_values()
            # congestion per 100 m bin
            h = hb.loc[(c.cid, o)] if (c.cid, o) in hb.index.droplevel([2, 3]) else None
            ref_kmh, peak_kmh, lost_s, lost_pax, pk_s_km = [None] * ng, [None] * ng, [0.0] * ng, [0.0] * ng, [None] * ng
            if h is not None:
                for b, hh in h.groupby(level=0):
                    if b >= ng:
                        continue
                    hh = hh.droplevel(0)
                    rp = hh.ref_pace.iloc[0]
                    if np.isnan(rp):
                        continue
                    ref_kmh[b] = round(3.6 / rp, 1)
                    pkh = hh[hh.index.isin([7, 8, 15, 16, 17])]
                    if pkh.dt.sum() >= 120 and pkh.dm.sum() > 0:
                        pace = pkh.dt.sum() / pkh.dm.sum()
                        peak_kmh[b] = round(3.6 / pace, 1)
                        pk_s_km[b] = round((pace - rp) * 1000, 1)
                    lost_s[b] = round(float(hh.ex.sum()), 0)
                    lost_pax[b] = round(float(hh.pex.sum()), 0)
            lane = [round(float(lane_bins.get((c.cid, o, b), 0)), 2) for b in range(ng)]
            lost_h = sum(lost_s) / 3600
            dirs["out" if o else "in"] = {
                "runs": int(runs), "lines": sorted(qd.route_id.unique().tolist(), key=lambda x: (len(x), x)),
                "speed": sp(gb), "speed_peak": sp(gp),
                "grid": grid(qd), "grid_nd": grid(qd[qd.kind != "platform"]), "hours": HOURS,
                "min_per_km": {k: round(split.get(k, 0) / 60 / km, 3) for k in ("moving", "platform", "line")},
                "avg_kmh": round(km / (split.sum() / 3600), 1),
                "peak_tph": round(pk.n / 2, 1), "peak_places_h": int(pk.places / 2),
                "ref_kmh": ref_kmh, "peak_kmh": peak_kmh, "peak_s_km": pk_s_km, "lost_s": lost_s, "lost_pax_s": lost_pax,
                "lost_bus_h": round(lost_h, 1), "lost_pax_h": round(sum(lost_pax) / 3600, 0), "lane": lane,
                "lane_share": round(float(np.mean(lane)), 2),
                "stops": [[n, round(v, 0)] for n, v in stp.items()],
            }
            # ---- candidate stretches
            v = np.array([np.nan if x is None else x for x in pk_s_km], float)
            vs = pd.Series(v).rolling(3, center=True, min_periods=2).mean().to_numpy()
            hot = np.nan_to_num(vs, nan=0) >= CAND_MIN_S_KM
            b = 0
            while b < ng:
                if not hot[b]:
                    b += 1
                    continue
                e = b
                while e + 1 < ng and (hot[e + 1] or (e + 2 < ng and hot[e + 2])):
                    e += 1
                L = (e - b + 1) * GRID_M
                if L >= CAND_MIN_LEN:
                    s0, s1 = b * GRID_M, (e + 1) * GRID_M
                    before = stp[stp <= s0 + 50]
                    after = stp[stp >= s1 - 50]
                    names = (before.index[-1] if len(before) else (stp.index[0] if len(stp) else "?"),
                             after.index[0] if len(after) else (stp.index[-1] if len(stp) else "?"))
                    if not o:
                        names = names[::-1]
                    if names[0] == names[1]:
                        names = (f"przy {names[0]}", "")
                    rk = [x for x in ref_kmh[b:e + 1] if x]
                    pkk = [x for x in peak_kmh[b:e + 1] if x]
                    # speeds over the stretch: harmonic (time-weighted)
                    hm = lambda a: round(len(a) / sum(1 / x for x in a), 1) if a else None
                    cands.append({"cid": c.cid, "street": c.street, "dir": "out" if o else "in",
                                  "compass": stretch_compass(c.ref, s0, s1, o),
                                  "s0": s0, "s1": s1, "len_m": L, "from": names[0], "to": names[1],
                                  "ref_kmh": hm(rk), "peak_kmh": hm(pkk),
                                  "peak_s_per_bus": round(float(np.nansum(v[b:e + 1])) / 10, 0),
                                  "lost_bus_h": round(sum(lost_s[b:e + 1]) / 3600, 1),
                                  "lost_pax_h": round(sum(lost_pax[b:e + 1]) / 3600, 0),
                                  "peak_tph": round(pk.n / 2, 1), "lane_share": round(float(np.mean(lane[b:e + 1])), 2),
                                  "lines": " ".join(dirs["out" if o else "in"]["lines"])})
                b = e + 1
        if not dirs:
            continue
        out_c.append({"cid": c.cid, "street": c.street, "len_m": round(c.len_m), "out_compass": c.out_compass,
                      "geom": [[round(x), round(y)] for x, y in shapely.get_coordinates(shapely.simplify(c.ref, 15))],
                      "dirs": dirs})

    crow = []
    for c in out_c:
        for dname, d in c["dirs"].items():
            crow.append({"corridor": c["street"], "dir": dname, "len_km": c["len_m"] / 1000, "runs": d["runs"],
                         "lines": " ".join(d["lines"]), "avg_kmh": d["avg_kmh"],
                         **{f"min_km_{k}": v for k, v in d["min_per_km"].items()},
                         "peak_tph": d["peak_tph"], "lost_bus_h": d["lost_bus_h"], "lost_pax_h": d["lost_pax_h"],
                         "lane_share": d["lane_share"]})
    CT = pd.DataFrame(crow).sort_values("lost_bus_h", ascending=False)
    CT.to_csv(C.OUT / f"corridors_{C.DATE}.csv", index=False)
    print(CT.head(40).to_string())
    CA = pd.DataFrame(cands).sort_values("lost_bus_h", ascending=False)
    CA.to_csv(C.OUT / f"bus_lane_candidates_{C.DATE}.csv", index=False)
    print(f"\n{len(CA)} candidate stretches\n", CA.head(30).drop(columns=["lines", "cid"]).to_string())

    # ===================================================================== map cells (80 m, per heading sector)
    ivn = iv[(iv.zone != "terminus") & ~(iv.stand & (iv.zone == "platform"))].copy()
    ivn["hs"] = (np.floor(((ivn.heading + 22.5) % 360) / 45)).astype(int)
    xm = ivn.x + np.sin(np.radians(ivn.heading)) * ivn.dm / 2
    ym = ivn.y + np.cos(np.radians(ivn.heading)) * ivn.dm / 2
    ivn["ax"], ivn["ay"] = np.floor(xm / CELL).astype(int), np.floor(ym / CELL).astype(int)
    ivn["hour"] = (ivn.t0 // 3600).astype(int)
    keys = ["ax", "ay", "hs"]
    rf = free_flow(ivn, keys)
    ivn = ivn.join(rf, on=keys)
    ivn["excess"] = ivn.dt - ivn.dm * ivn.ref_pace
    ch = ivn.groupby(keys + ["hour"]).agg(ex=("excess", "sum")).clip(lower=0).groupby(level=keys).ex.sum() / 3600
    pkv = ivn[ivn.hour.isin([7, 8, 15, 16, 17])].groupby(keys).agg(dm=("dm", "sum"), dt=("dt", "sum"))
    allc = ivn.groupby(keys).agg(trips=("trip_id", "nunique"), ref_pace=("ref_pace", "first"))
    allc = allc[(allc.trips >= 60) & allc.ref_pace.notna()].join(pkv).join(ch.rename("lost_h"))
    allc = allc[allc.dt >= 120]
    cx = (allc.index.get_level_values(0) + .5) * CELL
    cy = (allc.index.get_level_values(1) + .5) * CELL
    allc["lane"] = on_lane(cx.to_numpy(), cy.to_numpy(), allc.index.get_level_values(2).to_numpy() * 45.0, LP)
    cells = [[int(k[0]), int(k[1]), int(k[2]), round(r["dm"] / r["dt"] * 3.6, 1), round(3.6 / r["ref_pace"], 1),
              round(float(r["lost_h"]), 2), int(r["trips"]), int(r["lane"])] for k, r in allc.iterrows()]
    print(f"{len(cells)} map cells, lost {allc.lost_h.sum():.0f} bus-h/day in them")

    net = [[[round(x), round(y)] for x, y in shapely.get_coordinates(shapely.simplify(geoms[sid], 20))]
           for sid in obs.shape_id.value_counts().index]
    data = {"date": C.DATE, "mode": "bus", "cell": CELL, "corridors": out_c, "cells": cells, "net": net, "lanes": LP[3],
            "candidates": CA.round(2).to_dict("records"),
            "totals": {"lost_bus_h_corr": round(float(CT.lost_bus_h.sum()), 0), "lost_bus_h_cells": round(float(allc.lost_h.sum()), 0),
                       "n_corridors": len(out_c), "bus_trips": int(obs.trip_id.nunique())},
            "load_factor": C.LOAD_FACTOR}
    (C.OUT / f"corridors_{C.DATE}.json").write_text(json.dumps(data, default=lambda o: o.item() if hasattr(o, "item") else str(o),
                                                              ensure_ascii=False), encoding="utf-8")
    print("wrote", C.OUT / f"corridors_{C.DATE}.json")


if __name__ == "__main__":
    main()
