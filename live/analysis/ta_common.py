"""Shared loaders for the tram analysis (cached as parquet in _cache/)."""

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

import ta_config as C


def gtfs_dir():
    """Newest feed whose calendar_dates covers DATE (a newer feed may not reach back to an older analysed day, and an
    older one has stale brigades: 9.12 with the 24.11 feed matched 15 of 68 line-180 trips)."""
    dirs = sorted((d for d in C.RAW_DIR.glob("warsaw_gtfs_*") if d.is_dir() and "with" not in d.name), reverse=True)
    for d in dirs:
        f = d / "calendar_dates.txt"
        if f.exists() and any(line.startswith(C.DATE + ",") for line in open(f, encoding="utf-8")):
            return d
    return dirs[0]


def hms(s: pd.Series) -> np.ndarray:
    p = s.str.split(":", expand=True).astype(int)
    return (p[0] * 3600 + p[1] * 60 + p[2]).to_numpy()


def fleet_lookup(numbers: pd.Series, fleet_type: pd.Series = None) -> pd.DataFrame:
    if C.MODE == "bus":         # buses: planned GTFS fleet_type ("G-np18m" ...) -> places (assumption, ta_config.BUS_PLACES)
        ft = fleet_type.fillna("").astype(str)
        return pd.DataFrame({"model": ft.replace("", "unknown"),
                             "places": ft.str[:1].map(C.BUS_PLACES).fillna(C.BUS_PLACES_DEFAULT).astype(float),
                             "length_m": np.nan}, index=numbers.index)
    n = pd.to_numeric(numbers, errors="coerce")
    out = pd.DataFrame({"model": "unknown", "places": np.nan, "length_m": np.nan}, index=numbers.index)
    for lo, hi, typ, places, length, _ in C.FLEET:
        k = n.between(lo, hi)
        out.loc[k, ["model", "places", "length_m"]] = typ, places, length
    return out


def load_gtfs():
    """Tram trips of the day, their stop_times (sec since midnight, m along shape) and shapes (EPSG:2180)."""
    C.CACHE.mkdir(parents=True, exist_ok=True)
    f_trips, f_st, f_shp = (C.CACHE / f"{n}_{C.DATE}.parquet" for n in ("trips", "stop_times", "shapes"))
    if f_trips.exists() and f_st.exists() and f_shp.exists():
        return pd.read_parquet(f_trips), pd.read_parquet(f_st), pd.read_parquet(f_shp)

    g = gtfs_dir()
    iso = f"{C.DATE[:4]}-{C.DATE[4:6]}-{C.DATE[6:]}"
    routes = pd.read_csv(g / "routes.txt", dtype=str)
    trams = set(routes.loc[routes.route_type == ("3" if C.MODE == "bus" else "0"), "route_id"])
    trips = pd.read_csv(g / "trips.txt", dtype=str)
    # services running on DATE from calendar_dates (a later day can reuse an earlier date's service id, e.g. 9.12 ->
    # "2026-12-02:PcS"; the old prefix test on the service id found no trips then). Same trips for 24.11.
    cd = pd.read_csv(g / "calendar_dates.txt", dtype=str)
    services = set(cd.loc[(cd.date == C.DATE) & (cd.exception_type == "1"), "service_id"])
    trips = trips[trips.service_id.isin(services) & trips.route_id.isin(trams)].copy()
    if trips.empty:
        raise SystemExit(f"{g.name} has no {C.MODE} trips on {iso}")
    keep = set(trips.trip_id)
    st = pd.concat(ch[ch.trip_id.isin(keep)] for ch in pd.read_csv(
        g / "stop_times.txt", dtype={"trip_id": str, "stop_id": str}, chunksize=2_000_000,
        usecols=["trip_id", "stop_sequence", "stop_id", "arrival_time", "departure_time", "shape_dist_traveled"]))
    st["arr_s"], st["dep_s"] = hms(st.arrival_time), hms(st.departure_time)
    st["m"] = st.shape_dist_traveled.astype(float) * 1000
    st = st.drop(columns=["arrival_time", "departure_time", "shape_dist_traveled"]).sort_values(["trip_id", "stop_sequence"])

    stops = pd.read_csv(g / "stops.txt", dtype={"stop_id": str})
    st = st.merge(stops[["stop_id", "stop_name", "street_name"]], on="stop_id", how="left")

    shp = pd.read_csv(g / "shapes.txt", dtype={"shape_id": str})
    shp = shp[shp.shape_id.isin(set(trips.shape_id))].sort_values(["shape_id", "shape_pt_sequence"])
    xy = gpd.points_from_xy(shp.shape_pt_lon, shp.shape_pt_lat, crs=4326).to_crs(C.CRS)
    shp = pd.DataFrame({"shape_id": shp.shape_id.to_numpy(), "x": xy.x, "y": xy.y})

    e = st.groupby("trip_id").agg(start_s=("dep_s", "first"), end_s=("arr_s", "last"),
                                  first_stop=("stop_name", "first"), last_stop=("stop_name", "last"), n_stops=("stop_id", "size"))
    trips = trips.join(e, on="trip_id")
    trips = trips[["trip_id", "route_id", "shape_id", "trip_headsign", "direction_id", "block_short_name",
                   "fleet_type", "start_s", "end_s", "first_stop", "last_stop", "n_stops"]]
    trips.to_parquet(f_trips); st.to_parquet(f_st); shp.to_parquet(f_shp)
    return trips, st, shp


def shape_lines(shp: pd.DataFrame) -> dict:
    return {sid: shapely.linestrings(g[["x", "y"]].to_numpy()) for sid, g in shp.groupby("shape_id")}


def load_fixes() -> pd.DataFrame:
    """Tram GPS fixes of the day: line, brigade, vehicle, t (sec since midnight), x, y.
    Cached; rebuilt when the collector's CSV has grown since (a sidecar .src keeps its size - the file's mtime is not
    updated on Windows while collect.py keeps it open). 9.12: the midday extract was silently reused at 19:45."""
    f = C.CACHE / f"{C.MODE}_fixes_{C.DATE}.parquet"
    src = C.LIVE_DATA / f"positions_{C.DATE}.csv"
    stamp = f.with_suffix(".src")
    size = str(src.stat().st_size)
    if f.exists() and stamp.exists() and stamp.read_text() == size:
        return pd.read_parquet(f)
    cols = ["vehicle_type", "Lines", "Brigade", "VehicleNumber", "Lat", "Lon", "gps_time"]
    df = pd.concat(c[c.vehicle_type == ("Bus" if C.MODE == "bus" else "Tram")] for c in pd.read_csv(
        src, usecols=cols, dtype=str, chunksize=2_000_000, on_bad_lines="skip"))
    df["gps_time"] = pd.to_datetime(df.gps_time, errors="coerce")
    df = df.dropna(subset=["gps_time", "Lat", "Lon"])
    day0 = pd.Timestamp(f"{C.DATE[:4]}-{C.DATE[4:6]}-{C.DATE[6:]}")
    pts = gpd.points_from_xy(df.Lon.astype(float), df.Lat.astype(float), crs=4326).to_crs(C.CRS)
    out = pd.DataFrame({"line": df.Lines.to_numpy(), "brigade": df.Brigade.to_numpy(), "veh": df.VehicleNumber.to_numpy(),
                        "t": (df.gps_time - day0).dt.total_seconds().to_numpy(), "x": pts.x, "y": pts.y})
    out = out.drop_duplicates(["veh", "t"]).sort_values(["veh", "t"]).reset_index(drop=True)
    C.CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(f)
    stamp.write_text(size)
    return out


def peak(t_s) -> np.ndarray:
    h = np.asarray(t_s) / 3600
    return np.any([(h >= a) & (h < b) for a, b in C.PEAK_HOURS], axis=0)


def clock(s) -> str:
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}"
