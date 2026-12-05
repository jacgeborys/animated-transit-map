"""
Validation map for near_side.py: every tram stop post coloured by how near_side.classify() sees it.

  red    near-side      a ROAD junction's first signal node is -5…60 m after the stop (dwell may hide a red phase)
  green  comparison     no signal node of any kind within 100 m after the stop (the baseline pool)
  grey   other          a signal within 100 m that is not a near-side road junction (ped. lights, junction 60-100 m on)
  white  terminus       first / last 150 m of the route, ignored
A post served by several routes can get different classes (e.g. one line turns before the junction): it is drawn with
the "worst" class (near > other > comparison > terminus) and the popup lists every route.
Thin red line = stop -> the junction's first signal node. Signal dots: dark = road junction, light = pedestrian crossing.

Output: _output/nearside_map_<date>.html  (standalone Leaflet page, Esri / OSM background switcher; open in a browser)
Usage:  py -3.11 live/analysis/nearside_map.py      (after network.py; near_side.py for the stats in the popups)
"""

import json

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

import ta_config as C
import ta_common as T
from corridors import build_junctions, STEP, J_SNAP
from signals import load_signals
from near_side import classify, NEAR_M, CLEAR_M

RANK = {"near": 3, "other": 2, "base": 1, "terminus": 0}


def to_ll(x, y):
    p = gpd.GeoSeries(shapely.points(x, y), crs=C.CRS).to_crs(4326)
    return np.round(p.y.to_numpy(), 6), np.round(p.x.to_numpy(), 6)


def main():
    trips, st, shp = T.load_gtfs()
    geoms = T.shape_lines(shp)
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet")
    ns["idx"] = np.rint(ns.m / STEP).astype(int)
    rep_trip = obs.groupby("shape_id").trip_id.first()
    S = st[st.trip_id.isin(rep_trip.values)].merge(rep_trip.rename("trip_id").reset_index(), on="trip_id")
    shape_stops = {sid: g.m.to_numpy() for sid, g in S.groupby("shape_id")}
    J, JS, _ = build_junctions(ns, geoms, shape_stops)
    JS = JS.join(J[["kind", "name"]], on="j")

    cls = classify({sid: np.unique(m) for sid, m in shape_stops.items()}, geoms, shape_stops, JS)
    S = S.merge(cls, on=["shape_id", "m"], how="left")
    S["route_id"] = S.shape_id.map(obs.groupby("shape_id").route_id.first())
    S["n_trips"] = S.shape_id.map(obs.shape_id.value_counts())
    pts = [shapely.line_interpolate_point(geoms[s], m) for s, m in zip(S.shape_id, S.m)]
    S["x"], S["y"] = shapely.get_x(pts), shapely.get_y(pts)
    # first signal node of the near-side junction, for the connector line
    lo = JS.set_index(["shape_id", "j"]).lo
    S["jx"], S["jy"] = np.nan, np.nan
    k = S.cls == "near"
    jp = [shapely.line_interpolate_point(geoms[s], lo[(s, j)]) for s, j in zip(S.shape_id[k], S.j[k].astype(int))]
    S.loc[k, "jx"], S.loc[k, "jy"] = shapely.get_x(jp), shapely.get_y(jp)

    nsf = C.OUT / f"nearside_{C.DATE}.csv"
    stats = pd.read_csv(nsf, dtype={"stop_id": str}).set_index(["stop_id", "j"]) if nsf.exists() else None

    feats = []
    for sid_, g in S.groupby("stop_id"):
        g = g.assign(r=g.cls.map(RANK)).sort_values(["r", "n_trips"], ascending=False)
        top = g.iloc[0]
        lat, lon = to_ll([g.x.mean()], [g.y.mean()])
        routes = []
        for c, h in g.groupby("cls", sort=False):
            lines = " ".join(sorted(set(h.route_id), key=lambda v: (len(v), v)))
            d = h.d_sig.min()
            extra = f", sygnalizacja {d:.0f} m dalej" if np.isfinite(d) and d < 500 else ""
            if c == "near":
                extra += f" — {J.at[int(h.j.iat[0]), 'name']}"
            routes.append(f"<b>{c}</b>: {lines}{extra}")
        pop = f"<b>{top.stop_name}</b> <span style='color:#888'>{sid_}</span><br>" + "<br>".join(routes)
        if top.cls == "near" and stats is not None and (sid_, int(top.j)) in stats.index:
            r = stats.loc[(sid_, int(top.j))]
            pop += (f"<hr>postój mediana {r.p50:.0f} s (wzorzec {r.b_p50:.0f} s, {r.baseline})<br>"
                    f"stoi za długo {r.held_share * 100:.0f}% · czeka +{r.hidden_s:.0f} s / tramwaj")
        f = {"lat": float(lat[0]), "lon": float(lon[0]), "c": top.cls, "mixed": bool(g.cls.nunique() > 1), "p": pop}
        if top.cls == "near":
            jl, jo = to_ll([top.jx], [top.jy])
            f["j"] = [float(jl[0]), float(jo[0])]
        feats.append(f)

    sig = load_signals()
    allpts = shapely.points(ns.x, ns.y)
    keep = np.unique(shapely.STRtree(allpts).query(sig, predicate="dwithin", distance=J_SNAP)[0])
    sx, sy = shapely.get_x(sig[keep]), shapely.get_y(sig[keep])
    # which signal nodes belong to a road junction: nearest junction centroid of kind 'junction' within 60 m
    jr = J[J.kind == "junction"]
    d = np.hypot(sx[:, None] - jr.x.to_numpy()[None, :], sy[:, None] - jr.y.to_numpy()[None, :]).min(1) if len(jr) else np.full(len(sx), 1e9)
    la, lo_ = to_ll(sx, sy)
    sigs = [[float(a), float(b), int(dd < 60)] for a, b, dd in zip(la, lo_, d)]

    counts = pd.Series([f["c"] for f in feats]).value_counts().to_dict()
    html = TEMPLATE.replace("__STOPS__", json.dumps(feats, ensure_ascii=False)).replace("__SIGS__", json.dumps(sigs)) \
        .replace("__COUNTS__", json.dumps(counts)).replace("__NEAR__", str(NEAR_M)).replace("__CLEAR__", str(CLEAR_M)) \
        .replace("__DATE__", f"{C.DATE[6:]}.{C.DATE[4:6]}.{C.DATE[:4]}")
    out = C.OUT / f"nearside_map_{C.DATE}.html"
    out.write_text(html, encoding="utf-8")
    print(counts, "->", out)


TEMPLATE = """<!doctype html><html lang="pl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Przystanki przed światłami</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body{margin:0;height:100%;font:13px/1.4 system-ui,'Segoe UI',sans-serif;background:#f6f5f3;color:#16181c}
#map{position:absolute;inset:0}
.panel{position:absolute;z-index:1000;top:10px;right:10px;background:#fff;padding:10px 12px;border-radius:8px;
 box-shadow:0 1px 6px rgba(0,0,0,.2);max-width:300px}
.panel h1{font-size:15px;margin:0 0 6px}
.panel label{display:flex;align-items:center;gap:6px;margin:3px 0;cursor:pointer}
.dot{width:12px;height:12px;border-radius:50%;border:1.5px solid #16181c;flex:none}
.note{color:#666;font-size:11.5px;margin-top:6px}
</style></head><body><div id="map"></div>
<div class="panel"><h1>Przystanki a sygnalizacja · __DATE__</h1>
<label><input type="checkbox" data-c="near" checked><span class="dot" style="background:#e63e6d"></span>przed skrzyżowaniem (światła −5…__NEAR__ m za przystankiem) <span id="n-near"></span></label>
<label><input type="checkbox" data-c="base" checked><span class="dot" style="background:#3aa08c"></span>porównawczy (brak świateł do __CLEAR__ m) <span id="n-base"></span></label>
<label><input type="checkbox" data-c="other" checked><span class="dot" style="background:#9a9da3"></span>inne (światła bliżej niż __CLEAR__ m, ale nie skrzyżowanie tuż za) <span id="n-other"></span></label>
<label><input type="checkbox" data-c="terminus"><span class="dot" style="background:#fff"></span>pętla / koniec trasy <span id="n-terminus"></span></label>
<label><input type="checkbox" id="sig" checked><span class="dot" style="background:#16181c;width:7px;height:7px"></span>sygnalizacja (ciemna = skrzyżowanie, jasna = przejście)</label>
<div class="note">Kolor = najgorsza klasa wśród linii na tym słupku; obwódka przerywana = linie różnie sklasyfikowane. Czerwona kreska: przystanek → pierwszy sygnalizator skrzyżowania. Kliknij przystanek po szczegóły.</div></div>
<script>
const S=__STOPS__, G=__SIGS__, N=__COUNTS__;
const COL={near:'#e63e6d',base:'#3aa08c',other:'#9a9da3',terminus:'#ffffff'};
const map=L.map('map',{preferCanvas:true}).setView([52.2297,21.0122],13);
const BG={'Mapa (Esri)':L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'&copy; Esri, OpenStreetMap'}),'Szara (Esri)':L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}',{maxZoom:16,attribution:'&copy; Esri'}),'Satelita (Esri)':L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'&copy; Esri'}),'OpenStreetMap':L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap'})};BG['Mapa (Esri)'].addTo(map);L.control.layers(BG,null,{position:'bottomleft'}).addTo(map);
const groups={};
for(const c of Object.keys(COL)){groups[c]=L.layerGroup();const e=document.getElementById('n-'+c);if(e)e.textContent='('+(N[c]||0)+')';}
const sigL=L.layerGroup().addTo(map);
for(const [a,b,j] of G) L.circleMarker([a,b],{radius:2.6,weight:0,fillOpacity:.9,fillColor:j?'#16181c':'#a8abb0'}).addTo(sigL);
for(const s of S){
  if(s.j) L.polyline([[s.lat,s.lon],s.j],{color:'#e63e6d',weight:2,opacity:.8}).addTo(groups[s.c]);
  L.circleMarker([s.lat,s.lon],{radius:6,color:'#16181c',weight:1.5,dashArray:s.mixed?'2 2':null,fillColor:COL[s.c],fillOpacity:.95})
   .bindPopup(s.p).addTo(groups[s.c]);
}
for(const c of ['terminus','base','other','near']) if(c!=='terminus') groups[c].addTo(map);
document.querySelectorAll('input[data-c]').forEach(i=>i.onchange=()=>i.checked?groups[i.dataset.c].addTo(map):map.removeLayer(groups[i.dataset.c]));
document.getElementById('sig').onchange=e=>e.target.checked?sigL.addTo(map):map.removeLayer(sigL);
</script></body></html>"""


if __name__ == "__main__":
    main()
