"""
Track switches and track-track crossings ("rozjazdy", "krzyżaki") on the tram network.

Rule (from a tram professional, taken as a hard limit for now): max 15 km/h from SW_BEFORE_M before to SW_AFTER_M after
each switch / crossing. slow_running.py caps its ideal run there and marks the zones in the speed profiles.

Sources, merged:
  * tagged  - OSM nodes railway=switch / railway=railway_crossing on railway=tram ways (fetch_switches.py -> _cache/switches.json)
  * geometry - points where the OSM tram tracks (osm_basemap/warsaw/railways.gpkg) branch or cross but no tagged node lies
               within 15 m (OSM tagging is ~77 % complete).
Tagged railway_crossing nodes are kept only where tracks really cross: >= 4 tram-track arms at the node (counted from the
tram ways' node lists in switches.json). 10 of 237 had only 2 arms = a crosswalk on a plain track tagged by mistake.
(Checked once against the 24.11 Poland extract: none of the kept ones lies on a footway / crosswalk way.)
A switch is assigned to a shape when it lies within SW_SNAP_M of it AND no more than 1 m farther than from the nearest
tram shape (GTFS shapes run 1-2 m off the OSM track; the parallel track of the other direction is ~3.5 m away).
Direction: some GTFS shapes use ONE line for both directions (e.g. Grójecka: 0.0 m apart), so distance cannot tell the
tracks apart. Then the OSM tracks decide: trams run on the right, so if the paired parallel track lies 2.8-4.3 m to the
LEFT of the switch (seen in the direction of travel), the switch is on this direction's track; if it lies to the RIGHT,
it is on the opposite track and dropped. Both / neither side (junctions, single track) -> kept.

Usage: py -3.11 live/analysis/switches.py     -> _output/switches_map_<date>.html (validation map)
"""

import json

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

import ta_config as C

TRACKS = r"D:\QGIS\osm_basemap\warsaw\railways.gpkg"
SW_BEFORE_M, SW_AFTER_M, SW_KMH = 3, 30, 15
SW_SNAP_M = 4.0
# Manual removals (lat, lon, why) - any switch / crossing within 15 m is dropped. Add field-checked cases here.
EXCLUDE = [
    (52.23226, 21.02324, "Al. Jerozolimskie by Muzeum Narodowe: switch gone (local check 12.2026); only in the Aug basemap geometry"),
]


def _geometric(tagged):
    r = gpd.read_file(TRACKS)
    t = r[r.railway == "tram"].to_crs(C.CRS)
    parts = list(shapely.get_parts(shapely.line_merge(shapely.union_all(t.geometry.values))))
    tree = shapely.STRtree(parts)
    cand = []
    for p in parts:
        for c in (p.coords[0][:2], p.coords[-1][:2]):
            pt = shapely.Point(c)
            hit = tree.query(pt, predicate="dwithin", distance=0.3)
            if len(hit) >= 3 or any(shapely.distance(shapely.boundary(parts[h]), pt) > 0.3 for h in hit):
                cand.append((*c, "switch"))
    pi, pj = tree.query(parts, predicate="crosses")
    for a, b in zip(pi, pj):
        if a < b:
            for q in shapely.get_parts(shapely.intersection(parts[a], parts[b])):
                if q.geom_type == "Point":
                    cand.append((q.x, q.y, "railway_crossing"))
    g = pd.DataFrame(cand, columns=["x", "y", "kind"]).round({"x": 1, "y": 1}).drop_duplicates(["x", "y"])
    tp = shapely.points(tagged.x, tagged.y)
    tr = shapely.STRtree(tp)
    far = np.array([len(tr.query(shapely.Point(x, y), predicate="dwithin", distance=15)) == 0 for x, y in zip(g.x, g.y)])
    return g[far].assign(src="geometry")


def load_switches():
    """DataFrame x, y (EPSG:2180), kind ('switch' | 'railway_crossing'), src ('tagged' | 'geometry'), osm_id."""
    el = json.loads((C.CACHE / "switches.json").read_text(encoding="utf-8"))["elements"]
    deg = {}
    for w in (e for e in el if e["type"] == "way"):
        n = w["nodes"]
        for i, x in enumerate(n):
            deg[x] = deg.get(x, 0) + (2 if 0 < i < len(n) - 1 or n[0] == n[-1] else 1)
    d = [e for e in el if e["type"] == "node" and (e["tags"]["railway"] != "railway_crossing" or deg.get(e["id"], 0) >= 4)]
    p = gpd.GeoSeries(gpd.points_from_xy([e["lon"] for e in d], [e["lat"] for e in d]), crs=4326).to_crs(C.CRS)
    tagged = pd.DataFrame({"x": p.x.round(1), "y": p.y.round(1), "kind": [e["tags"]["railway"] for e in d],
                           "src": "tagged", "osm_id": [e["id"] for e in d]})
    SW = pd.concat([tagged, _geometric(tagged)], ignore_index=True)
    if EXCLUDE:
        ex = gpd.GeoSeries(gpd.points_from_xy([e[1] for e in EXCLUDE], [e[0] for e in EXCLUDE]), crs=4326).to_crs(C.CRS)
        d = np.min(np.hypot(SW.x.to_numpy()[:, None] - ex.x.to_numpy()[None, :], SW.y.to_numpy()[:, None] - ex.y.to_numpy()[None, :]), axis=1)
        SW = SW[d > 15].reset_index(drop=True)
    return SW


_TRK = None


def _tracks():
    global _TRK
    if _TRK is None:
        r = gpd.read_file(TRACKS)
        _TRK = shapely.union_all(r[r.railway == "tram"].to_crs(C.CRS).geometry.values)
        shapely.prepare(_TRK)
    return _TRK


def _own_track(L, m, p):
    """False if the switch p (at m along L) sits on the opposite-direction track (paired track found to its right only)."""
    a, b = shapely.line_interpolate_point(L, max(m - 3, 0)), shapely.line_interpolate_point(L, min(m + 3, L.length))
    dx, dy = b.x - a.x, b.y - a.y
    n = np.hypot(dx, dy)
    if n == 0:
        return True
    lx, ly = -dy / n, dx / n                                   # unit normal to the left of travel
    off = np.array([2.8, 3.3, 3.8, 4.3])
    probe = lambda sgn: bool((shapely.distance(shapely.points(p.x + sgn * off * lx, p.y + sgn * off * ly), _tracks()) < 0.7).any())
    left, right = probe(1), probe(-1)
    return not (right and not left)


def switch_positions(SW, geoms, shape_ids):
    """{shape_id: (sorted m along the shape, kinds)} for switches the trams of that shape actually pass."""
    pts = shapely.points(SW.x, SW.y)
    allL = shapely.union_all([geoms[s] for s in shape_ids])
    dmin = shapely.distance(pts, allL)
    tree = shapely.STRtree(pts)
    out = {}
    for sid in shape_ids:
        L = geoms[sid]
        idx = tree.query(L, predicate="dwithin", distance=SW_SNAP_M)
        idx = idx[shapely.distance(pts[idx], L) <= dmin[idx] + 1.0]
        m = shapely.line_locate_point(L, pts[idx])
        own = np.array([_own_track(L, mm, pp) for mm, pp in zip(m, pts[idx])], bool)
        idx, m = idx[own], m[own]
        o = np.argsort(m)
        out[sid] = (m[o], SW.kind.to_numpy()[idx][o])
    return out


def main():
    import ta_common as T
    SW = load_switches()
    trips, st, shp = T.load_gtfs()
    geoms = T.shape_lines(shp)
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    sids = obs.shape_id.unique()
    pts = shapely.points(SW.x, SW.y)
    SW["on_route"] = shapely.distance(pts, shapely.union_all([geoms[s] for s in sids])) <= SW_SNAP_M
    print(SW.groupby(["src", "kind"]).on_route.agg(["size", "sum"]))
    ll = gpd.GeoSeries(pts, crs=C.CRS).to_crs(4326)
    feats = [[round(a, 6), round(b, 6), k == "railway_crossing", s == "tagged", bool(o), int(i) if pd.notna(i) else 0]
             for a, b, k, s, o, i in zip(ll.y, ll.x, SW.kind, SW.src, SW.on_route, SW.osm_id)]
    html = TEMPLATE.replace("__F__", json.dumps(feats)).replace("__DATE__", f"{C.DATE[6:]}.{C.DATE[4:6]}.{C.DATE[:4]}")
    out = C.OUT / f"switches_map_{C.DATE}.html"
    out.write_text(html, encoding="utf-8")
    print("->", out)


TEMPLATE = """<!doctype html><html lang="pl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Rozjazdy i krzyżaki</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body{margin:0;height:100%;font:13px/1.4 system-ui,'Segoe UI',sans-serif}#map{position:absolute;inset:0}
.panel{position:absolute;z-index:1000;top:10px;right:10px;background:#fff;padding:10px 12px;border-radius:8px;
box-shadow:0 1px 6px rgba(0,0,0,.2);max-width:290px}.panel h1{font-size:15px;margin:0 0 6px}
.k{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px;border:1.5px solid #16181c}</style>
</head><body><div id="map"></div><div class="panel"><h1>Rozjazdy i krzyżaki · __DATE__</h1>
<div><span class="k" style="background:#2f6fd0"></span>rozjazd (OSM railway=switch)</div>
<div><span class="k" style="background:#f0a500"></span>krzyżak (OSM railway=railway_crossing)</div>
<div><span class="k" style="background:#fff;border-style:dashed"></span>obwódka przerywana = brak tagu w OSM,<br>wykryte z geometrii torów</div>
<div style="color:#666;font-size:11.5px;margin-top:6px">Wyblakłe = poza trasami liniowymi (zajezdnie, tory techniczne).
Na trasach liczone jako limit 15 km/h od 3 m przed do 30 m za punktem.</div></div>
<script>const F=__F__;const map=L.map('map',{preferCanvas:true}).setView([52.2297,21.0122],13);
const BG={'Mapa (Esri)':L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'&copy; Esri, OpenStreetMap'}),'Szara (Esri)':L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}',{maxZoom:16,attribution:'&copy; Esri'}),'Satelita (Esri)':L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'&copy; Esri'}),'OpenStreetMap':L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap'})};BG['Mapa (Esri)'].addTo(map);L.control.layers(BG,null,{position:'bottomleft'}).addTo(map);
for(const [a,b,x,t,o,id] of F)L.circleMarker([a,b],{radius:5,color:'#16181c',weight:1.3,dashArray:t?null:'2 2',
 fillColor:x?'#f0a500':'#2f6fd0',fillOpacity:o?.95:.25,opacity:o?1:.3}).bindPopup((x?'krzyżak':'rozjazd')+(t?' · <a target=_blank href="https://www.openstreetmap.org/node/'+id+'">węzeł OSM '+id+'</a>':' (z geometrii torów, brak tagu)')).addTo(map);
</script></body></html>"""


if __name__ == "__main__":
    main()
