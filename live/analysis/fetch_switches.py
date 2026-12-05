"""
Download track switches and track-track crossings ("krzyżaki") from OSM for Warsaw once -> _cache/switches.json.
Trams must pass these at <= 15 km/h (from 3 m before to 30 m after), so slow_running.py treats them as hard speed
limits in the ideal run and labels them in the speed profiles. Only nodes on railway=tram ways (no metro / rail switches).
The tram ways' node lists come along (out skel) so switches.py can count track arms per node: a railway_crossing
with < 4 arms is a mis-tagged crosswalk, not tracks crossing. Delete the file to refresh.

Usage: py -3.11 live/analysis/fetch_switches.py
"""

import json

import requests

import ta_config as C
from fetch_signals import MIRRORS, BBOX

Q = f"""[out:json][timeout:180];
way["railway"="tram"]({BBOX})->.t;
.t out skel;
node(w.t)["railway"~"^(switch|railway_crossing)$"];
out body;"""


def main():
    f = C.CACHE / "switches.json"
    C.CACHE.mkdir(exist_ok=True)
    for url in MIRRORS:
        try:
            r = requests.post(url, data={"data": Q}, timeout=300, headers={"User-Agent": "transit-analysis-script"})
            r.raise_for_status()
            data = r.json()
            break
        except Exception as e:
            print(f"{url}: {e}")
    else:
        raise SystemExit("all Overpass mirrors failed")
    n = sum(e["type"] == "node" for e in data["elements"])
    print(f"{n} nodes, {len(data['elements']) - n} tram ways, OSM data as of {data.get('osm3s', {}).get('timestamp_osm_base')}")
    f.write_text(json.dumps(data), encoding="utf-8")
    print(f"Saved {f}")


if __name__ == "__main__":
    main()
