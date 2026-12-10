"""
Settings for the tram time-loss analysis (live GPS vs GTFS timetable).

Everything that is an ASSUMPTION (not measured) is marked as such — change it here and re-run
priority_scenarios.py / report.py; the measured tables do not depend on it.
"""

import os
from pathlib import Path

DATE = os.environ.get("TA_DATE", "20261124")   # positions_<DATE>.csv in live/data/ (TA_DATE=YYYYMMDD for another day)
_DOW = ["poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela"]


def day_label(cap=False) -> str:
    """"wtorek 24.11.2026" for DATE (animation subtitles and footers)."""
    import datetime as _dt
    d = _dt.date(int(DATE[:4]), int(DATE[4:6]), int(DATE[6:]))
    w = _DOW[d.weekday()]
    return f"{w.capitalize() if cap else w} {d.day}.{d.month}.{d.year}"

ROOT       = Path(__file__).resolve().parents[2]
LIVE_DATA  = ROOT / "live" / "data"
RAW_DIR    = ROOT / "data" / "raw"
HERE       = Path(__file__).resolve().parent
# MODE: "tram" (default) or "bus" - set with the environment variable TA_MODE=bus.
# Bus runs keep their own cache / outputs so the tram results are never overwritten.
MODE       = os.environ.get("TA_MODE", "tram").lower()
assert MODE in ("tram", "bus"), MODE
CACHE      = HERE / "_cache" / ("bus" if MODE == "bus" else "")
OUT        = HERE / "_output" / MODE                # one folder per mode: _output/tram, _output/bus
PNG        = OUT / "png"                            # shareable PNG sets: _output/tram/png, _output/bus/png
OSM_ROADS  = Path(r"D:\QGIS\mapy_warszawy_misc\data\osm\roads.shp")
CRS        = 2180                       # PL-1992, metres

# ---------------------------------------------------------------- matching GPS -> scheduled trip
OFF_SHAPE_M   = 40      # fix must be this close to the trip's shape
EARLY_S       = 300     # a trip may be observed up to 5 min before its schedule ...
LATE_S        = 2700 if MODE == "bus" else 1500   # ... and up to 25 min after (buses 45: peak jams make
                                                 #     some > 25 min late; dropping them hid the worst delays)
BACKTRACK_M   = 30      # fixes moving backwards along the trip by more than this are dropped

# ---------------------------------------------------------------- classifying stand-stills
STAND_KMH     = 5.0     # interval speed below this = standing
MAX_DT        = 90      # s; longer gaps between fixes break the trace
STOP_BEFORE_M = 50      # standing within [stop - 50 m, stop + 25 m] counts as "at the platform"
STOP_AFTER_M  = 25
TERMINUS_M    = 150     # first / last 150 m of a trip = terminus loop (layover, regulation), excluded
ANOMALY_MIN   = 8       # single stand-stills longer than this = breakdown / held / incident, reported apart

# ---------------------------------------------------------------- places (junctions)
CELL_M        = 40      # stand-stills are pooled across lines on this grid, per travel heading
HEADINGS      = 8       # 45° heading sectors -> each direction of a junction approach is separate
SAMPLE_M      = 10      # step when counting how many vehicles passed a cell
MIN_PASSES    = 60      # a place needs at least this many passing trams in the day to be ranked

PEAK_HOURS    = [(7, 9), (15, 18)]

# ---------------------------------------------------------------- fleet  (measured inputs: tramwar.pl, read 26.11.2026)
# fleet-number range -> type, places (nominal capacity as given on tramwar.pl), length m, runs as 2-car set
# NOTE: tramwar.pl mixes capacity norms between types (some 5 pax/m², some older norms) — treat as ±15 %.
# 105N-family sets: the GPS reports one car number; capacity = 2 cars x 97 (5 pax/m², tw105na.html).
FLEET = [
    # lo,   hi,   type,          places, length_m, set
    (1001, 2073, "105N (set)",   194,   27.0,  True),
    (2074, 2135, "105N2k/2000",  200,   27.9,  True),   # 123+132 on the page (older norm) scaled to ~5 pax/m²
    (2136, 2165, "123N (set)",   194,   28.6,  True),
    (3001, 3030, "116Na",        215,   24.05, False),
    (3101, 3115, "120N",         211,   31.82, False),
    (3116, 3295, "120Na Swing",  201,   30.12, False),
    (3501, 3506, "120Na DUO",    200,   30.12, False),
    (3601, 3650, "128N Jazz",    215,   29.7,  False),
    (3801, 3830, "134N Jazz",    132,   19.3,  False),
    (4001, 4020, "142N",         162,   23.42, False),
    (4101, 4118, "141N",         240,   32.9,  False),
    (4201, 4285, "140N",         240,   32.9,  False),
]

# ---------------------------------------------------------------- ASSUMPTIONS (scenario inputs)
LOAD_FACTOR      = {"peak": 0.50, "offpeak": 0.25}   # share of nominal places occupied — NOT measured
PRIORITY_EFFECT  = 0.70     # places.py only: share of stand-still time a working priority would remove
TARGET_STOP_RATE = 0.10     # scenario: every signal brought to the level of the good ones on the Wilanów line (2-12 %)
NEARSIDE_IN_JUNCTIONS = True  # corridors.py adds near_side.py's platform signal wait to the junctions (estimate)
ACCEL_PENALTY_S  = 8        # extra seconds a stop-and-go costs beyond standing still (braking + accelerating)
VALUE_OF_TIME_PLN_H = 25    # passenger value of time, PLN per hour (order of magnitude, for illustration)

# ---------------------------------------------------------------- IDEAL RUN (slow_running.py) — ASSUMPTIONS
# The reference a real run is compared with: a tram that stops only at platforms, never at signals (perfect priority).
IDEAL_VMAX_KMH = 50       # line speed on a straight, clear track (Warsaw street running; some separate tracks allow 60)
IDEAL_ACC      = 1.0      # m/s², acceleration with standing passengers (modern trams 1.0–1.3)
IDEAL_DEC      = 1.0      # m/s², service braking
IDEAL_LAT      = 0.6      # m/s², lateral acceleration in curves -> v = sqrt(0.6 * radius) (R 25 m -> 14 km/h)
STOP_ZONE_M    = 100      # +- this around a platform = braking / pulling away (10 s GPS smears dwell into "moving")

# ---------------------------------------------------------------- BUSES (TA_MODE=bus) — ASSUMPTIONS
# Places per bus by the PLANNED GTFS fleet_type prefix (vehicle numbers are not mapped for buses).
# Typical ZTM vehicles, nominal capacity (Solaris Urbino 18 / 12, mini) — order of magnitude, +-15 %.
BUS_PLACES = {"G": 150, "H": 135, "M": 95, "L": 85, "K": 55}
BUS_PLACES_DEFAULT = 100
