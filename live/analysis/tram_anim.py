"""
Tram animation: where trams lose time, as a "violin" along every street (tram mode, after slow_running.py and
near_side.py).

Trams rarely queue in traffic, so the bus idea (speed vs the stretch's own fastest hours) would show almost nothing:
the losses are there ALL DAY. Reference = what a tram could do under perfect LOCAL conditions: the ideal run of
slow_running.py (50 km/h, curves, 15 km/h switch zones, 1 m/s2 braking / pulling away at platforms).

  * Each direction gets a band on its own (right-hand) side of the track; band width = seconds lost per tram per
    100 m (Gaussian time smoothing centred on the clock, sigma 15 min; 80 m cells pooled with route neighbours).
    Two causes stacked outward from the track:
      - BLUE (inner) = slow rolling: moving time minus the RUN ideal. Run ideal = static ideal that also brakes to 0
        and pulls away (sqrt(2 a d)) at every halt THIS run made outside a platform, so stop-and-go between lights
        (Marszałkowska) is not "slow rolling"; restrictions (Most Gdański, Al. Jerozolimskie overpass) are.
      - RED (outer) = stops: standing outside platforms (drawn where the tram stood -> queues before lights), the
        red hidden in near-side platform dwell (near_side.py hidden_s, at the platform), crawl inside halt intervals
        and the braking / pulling away at halts (run ideal - static ideal).
    Halt = interval < 5 km/h OR < HALT_KMH 12 (with ~10 s GPS a red + a few metres of rolling averages > 5 km/h).
    Stand-still episodes > 8 min = incidents, left out (one breakdown would draw a giant bulge).
    -50...+100 m around platforms: no slow-rolling measure (10 s GPS smears the dwell into the departure: 25-125 m
    after a stop reads ~60 % of ideal on every line); pooling fills those cells from neighbours.
  * thin grey line = the tram network; bottom strip: city-wide trams losing time (stops vs slow rolling, s / 60)

Output: _output/tram/anim/tramwaje_<view>.mp4 (+ stills with --stills)
Usage:  py -3.11 live/analysis/tram_anim.py --view centre|mid|city [--stills 8:00,12:30]
"""

import argparse
import gc
import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import convolve1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap

import ta_config as C
import ta_common as T
import bus_anim as BA
from bus_anim import add_flat, KH_MIN, SIGMA_MIN, T0, T1, HOLD_MIN, MAX_KMH, FPS, FFMPEG, VIEWS, AX_RATIO
import corridors as CO
import pngs as P
from pngs import INK, INK2

MIN_TRIPS_DAY = 40             # trams/day for a cell to be drawn
MIN_TRAMS_H = 3                # smoothed trams/hour needed to MEASURE a cell (below: hold the last value)
STOP_BEFORE, STOP_AFTER = 50, 100   # no slow-rolling measure around platforms (GPS smear, see docstring)
HALT_KMH = 8                   # line interval slower than this = contains a stop / crawl (red; was 12 until 10.12)
RUN_HALT_KMH = 5               # ... slower than this = a (near) stand-still: the run ideal brakes / pulls away there
# how lost time is split (TA_SPLIT, 10.12 trial):
#   model  - the rules above (halts < HALT_KMH, run ideal brakes around stand-stills, near-side platform red)
#   obsN   - OBSERVED only: red = GPS shows the tram standing (< N m between two fixes ~10 s apart) outside a
#            platform; blue = all other lost time vs the static ideal. No thresholds on speed, no braking
#            attribution, no near-side estimate. A stop shorter than the fix interval reads as slow movement.
#   one    - obs5 total drawn in ONE colour (no cause split)
SPLIT = os.environ.get("TA_SPLIT", "obs15")          # obs15 chosen 10.12
OBS = SPLIT != "model"
STAND_M = 5.0 if SPLIT == "one" else (float(SPLIT[3:]) if SPLIT.startswith("obs") else None)
INCIDENT_S = 8 * 60            # stand-still episodes longer than this = incidents, not drawn
TERMINUS_ANIM_M = 400          # first / last 400 m of a trip = terminus (C.TERMINUS_M 150 left layover queues for
                               # the loop 150-400 m out as red bulges: Banacha 6 tram-h/day; 10.12)
NEARSIDE_BACK_M = 30           # near-side platform red drawn this far before the junction's first signal
MIN_VALID_SHARE = 0.25         # slow rolling needs this share of the cell's distance outside platform zones
# band width styles (--styles to compare in stills). "now" = linear 0.30 pt per s/100 m per band, dark track.
# "spot" (10.12, spotlight): width of the TOTAL loss through a soft knee  w = W * (v - K (1 - exp(-v / K))):
# ~v^2 / 2K below K (small everyday losses fade out), ~W (v - K) above (real problems keep their rank but bulge less),
# capped; split between the red / blue bands in proportion; white track centreline for sharpness, bands start at its edge
STYLES = {"now": dict(w=0.30, knee=0, cap=12, per_band=True, net="#3f403d", net_lw=0.5, gap=0.7),
          "spot": dict(w=0.28, knee=3, cap=14, per_band=False, net="#ffffff", net_lw=1.5, gap=0.7),
          # proportional: width linear in s/100 m -> band AREA = seconds one tram loses on the stretch
          "lin": dict(w=0.22, knee=0, cap=40, per_band=False, net="#ffffff", net_lw=1.0, gap=0.5),
          # TA_METRIC=pace: width linear in s per 100 m of travel -> band AREA = time one tram takes for the stretch
          "pace": dict(w=0.15, knee=0, cap=30, per_band=False, net="#ffffff", net_lw=1.0, gap=0.5, pw="pace"),
          # speed-map variants (TA_METRIC=pace, --styles pace,speed,flat,flat2,freq); colour = speed in all
          "speed": dict(w=0.12, knee=0, cap=30, per_band=False, net="#ffffff", net_lw=1.0, gap=0.5, pw="speed"),
          "flat": dict(w=2.0, knee=0, cap=30, per_band=False, net="#ffffff", net_lw=1.0, gap=0.5, pw="flat"),
          "flat2": dict(w=2.4, knee=0, cap=30, per_band=False, net="none", net_lw=0, gap=0.15, pw="flat"),
          "freq": dict(w=0.12, knee=0, cap=30, per_band=False, net="#ffffff", net_lw=1.0, gap=0.5, pw="freq")}
for _pal in ("spotlight", "magma", "plasma", "viridis", "coral-teal", "mint-coral", "rdylbu-light", "magma-blue",
             "magma-blue2", "magma-blue3",
             "lin-rocket", "lin-magma", "lin-mako", "lin-navy", "lin-cividis", "lin-viridis"):
    STYLES[f"speed-{_pal}"] = dict(STYLES["speed"], pal=_pal)                  # --styles speed-magma,...
for _pal in ("rocket", "mako", "inferno", "ocean", "aurora", "dusk", "red-violet-blue", "red-amber-blue",
             "red-grey-blue"):
    STYLES[f"speed-rich-{_pal}"] = dict(STYLES["speed"], pal=f"rich-{_pal}", outline="#efeee9", outline_w=1.1)
# chosen speed map (10.12): red (slow) -> violet -> light blue (fast), bands 1.4x wider than "speed"
STYLES["speed-violet"] = dict(STYLES["speed-rich-red-violet-blue"], w=0.168, outline_w=2.0,   # 1.4x; outline ~1 pt
                              net_lw=1.1)                                    # white track 1.1x
# 11.12 (request from a tram operator): width = trams per hour, colour = speed, traffic-light green-yellow-red
STYLES["speed-kursy"] = dict(STYLES["speed-violet"], pw="freq", pal="red-yellow-green", w=0.20)
# legend per speed-map variant: title, explanation, width-key values, unit
PACE_TXT = {"pace": ("Czas przejazdu 100 m, na każdy tramwaj", "grubość = sekundy na 100 m; z postojami na światłach\n"
                     "i w korku, bez postoju na przystankach.\n", (10, 30, 60), "s"),
            "speed": ("Prędkość tramwajów", "grubość i kolor = prędkość (km/h); z postojami na\n"
                      "światłach i w korku, bez postoju na przystankach.\n", (10, 30, 50), "km/h"),
            "flat": ("Prędkość tramwajów", "kolor = prędkość (km/h); z postojami na światłach\n"
                     "i w korku, bez postoju na przystankach.\n", (), ""),
            "freq": ("Prędkość i liczba tramwajów", "kolor = prędkość; grubość = tramwajów na godzinę;\n"
                     "z postojami na światłach, bez postoju na przystankach.\n", (10, 20, 40), "/h")}
# TA_METRIC (10.12): "loss" = time lost vs the ideal run (default); "pace" = how long a tram takes per 100 m (all
# time except standing at platforms - dwell is passengers, not traffic), coloured by the speed it implies
METRIC = os.environ.get("TA_METRIC", "loss")
PACE = METRIC == "pace"
# diverging speed scale (RdYlBu, colour-blind safe): red = slow, pale yellow ~ 20 km/h, blue = fast
RAMP_SPEED = LinearSegmentedColormap.from_list("speed", ["#a50026", "#e0462f", "#f98e52", "#f6d48b", "#b5d8e6",
                                                         "#6aa7cf", "#2c6aae", "#1b3d87"])
NORM_SPEED = Normalize(5, 60)                                                 # km/h; 9.12 8:00: p10 17, p50 32, p90 53 -
                                                                              # with 5-50, 15 % of the track sat at the top colour
# speed palettes to compare (slow -> fast; 10.12): fast sections are the WIDE ones in the 'speed' variant, so the
# fast end is light and the strong colours stay on the slow spots
_cm = lambda name, a, b: LinearSegmentedColormap.from_list(name, matplotlib.colormaps[name](np.linspace(a, b, 9)))
SPEED_PALS = {
    "rdylbu": RAMP_SPEED,
    "spotlight": LinearSegmentedColormap.from_list("spotl", ["#3d0610", "#7a0f1d", "#d0262c", "#ec7462", "#ecd6cc", "#f6f1ec"]),
    "magma": _cm("magma", 0.05, 0.97),
    "plasma": _cm("plasma", 0.0, 0.93),
    "viridis": _cm("viridis", 0.0, 1.0),
    "coral-teal": LinearSegmentedColormap.from_list("ct", ["#9b1d20", "#e4572e", "#f3a712", "#e9e4c7", "#a6d3c8", "#6fb7ad"]),
    "mint-coral": LinearSegmentedColormap.from_list("mc", ["#b3001b", "#ff5e5b", "#ffb997", "#f6e7cb", "#c4e6da", "#e3f3ec"]),
    "rdylbu-light": LinearSegmentedColormap.from_list("rl", ["#a50026", "#e0462f", "#f98e52", "#f6d48b", "#e0ecf1", "#b9d7e8", "#8dbbdb"]),
    # magma's dark end for slow, very light blue for fast (10.12)
    "magma-blue": LinearSegmentedColormap.from_list("mb", ["#0b0524", "#3b0f70", "#8c2981", "#de4968", "#f7a37c",
                                                            "#efdcd6", "#d9ebf7", "#c4e2f6"]),
    "magma-blue2": LinearSegmentedColormap.from_list("mb2", ["#0b0524", "#3b0f70", "#8c2981", "#d6456b", "#c9b8d8",
                                                              "#cfe5f6", "#bfe0f7"]),
    # magma-blue3: lightness rises steadily (L* 3 -> 95), lighter than the background (#cfcec9, L* 82.7) from ~31 km/h;
    # six blue steps 23-40 km/h (magma-blue: pale blush at 35 km/h lighter than its blue end -> flat, broken top)
    "magma-blue3": LinearSegmentedColormap.from_list("mb3", [((v - 5) / 35, c) for v, c in [
        (5, "#0c0625"), (8, "#2b0b55"), (11, "#5f1974"), (14, "#a4316f"), (17, "#d24e65"), (20, "#dd7665"),
        (23, "#a29cdf"), (26, "#9ab6ee"), (29, "#99ccf4"), (32, "#a9dbf7"), (36, "#c6e8fa"), (40, "#e2f3fd")]]),
    # LINEAR lightness (10.12): L* 5 (slowest) -> 70 (fastest), equal steps per km/h; the fastest colour stays darker
    # than the background (L* 82.7), so every band reads as a shadow deepening as trams slow down (LCh paths,
    # sRGB-clipped chroma)
    "lin-rocket": LinearSegmentedColormap.from_list("lin-rocket", ['#120c28', '#2a143d', '#4a154d', '#6e0d57', '#8f025a', '#ad0a5b', '#c91b58', '#db3a59', '#e55a63', '#ee766f', '#f58f7e']),
    "lin-magma": LinearSegmentedColormap.from_list("lin-magma", ['#030e30', '#171947', '#33205d', '#532470', '#78247a', '#9c247a', '#be2976', '#d83b6c', '#e95660', '#f47357', '#f99052']),
    "lin-mako": LinearSegmentedColormap.from_list("lin-mako", ['#00112a', '#001f3e', '#002d53', '#033c67', '#014d79', '#005e87', '#017095', '#0c83a1', '#0296ad', '#0faab6', '#40bcba']),
    "lin-navy": LinearSegmentedColormap.from_list("lin-navy", ['#001221', '#002037', '#022f4a', '#003e61', '#064d76', '#045d8d', '#006ea4', '#0c7fb9', '#3390c9', '#57a1d4', '#74b2df']),
    "lin-cividis": LinearSegmentedColormap.from_list("lin-cividis", ['#001221', '#012135', '#012f48', '#1f3d52', '#364b5b', '#4d5a64', '#476e77', '#48827c', '#5e9476', '#88a268', '#bdab62']),
    "lin-viridis": LinearSegmentedColormap.from_list("lin-viridis", ['#020840', '#001b4d', '#002b5b', '#023c6a', '#024e72', '#016178', '#05737c', '#05877e', '#089b7d', '#3ead74', '#6cbd68']),
    # rich-*: lightness linear L* 5 -> 79 (fastest just below the background, L* 82.7), more hues on the way;
    # drawn with a light outline (style key 'outline')
    "rich-rocket": LinearSegmentedColormap.from_list("rich-rocket", ['#120c28', '#2c163f', '#4e1a51', '#75175d', '#9a1663', '#ba2165', '#d93165', '#ee4f69', '#f87176', '#ff9088', '#ffb0a2']),
    "rich-mako": LinearSegmentedColormap.from_list("rich-mako", ['#00112a', '#002141', '#013159', '#024371', '#025685', '#066a96', '#017fa8', '#0494b7', '#09abc4', '#4abfca', '#73d3d1']),
    "rich-inferno": LinearSegmentedColormap.from_list("rich-inferno", ['#00102e', '#0b1a55', '#3b1d6e', '#710e77', '#9e0068', '#c40753', '#e02946', '#ef523b', '#f57831', '#f39c33', '#eebd44']),
    "rich-ocean": LinearSegmentedColormap.from_list("rich-ocean", ['#001127', '#00223b', '#02334e', '#014560', '#08596f', '#016d7e', '#028387', '#09998c', '#33af84', '#76c078', '#b1cf71']),
    "rich-aurora": LinearSegmentedColormap.from_list("rich-aurora", ['#00112a', '#001f4a', '#0e2a70', '#36358a', '#703891', '#9f3b92', '#c6448a', '#e2587f', '#f57375', '#fb9471', '#fbb578']),
    "rich-dusk": LinearSegmentedColormap.from_list("rich-dusk", ['#001320', '#01223c', '#02305e', '#203c82', '#5b4391', '#8c4899', '#b65099', '#d66093', '#ef758e', '#fd918f', '#ffb19d']),
    # red -> blue, lightness linear L* 22 (dark but still red) -> 79
    "rich-red-violet-blue": LinearSegmentedColormap.from_list("rich-red-violet-blue", ['#6b0e18', '#840b29', '#9e073d', '#b60556', '#be2e7c', '#bf4ca2', '#b669c4', '#a486df', '#939ff1', '#83b7f8', '#87ccf7']),
    "rich-red-amber-blue": LinearSegmentedColormap.from_list("rich-red-amber-blue", ['#6f0312', '#860b17', '#9d141a', '#b41e1e', '#be3e1d', '#c6571e', '#c77133', '#c08a5a', '#aba584', '#a8b8b0', '#83cdf0']),
    # traffic-light ramp (11.12): dark red (slow) -> orange -> yellow (~28 km/h, lightest) -> green (fast)
    "red-yellow-green": LinearSegmentedColormap.from_list("ryg", [(0.0, "#7a0910"), (0.15, "#c4231c"), (0.30, "#ec6a1e"),
                                                                  (0.42, "#f5b81c"), (0.55, "#e3d43a"), (0.70, "#8fc03d"),
                                                                  (0.85, "#3f9a35"), (1.0, "#16642a")]),
    "rich-red-grey-blue": LinearSegmentedColormap.from_list("rich-red-grey-blue", ['#700015', '#821425', '#932435', '#a43347', '#ab4964', '#a16783', '#978093', '#9892ae', '#92a6c5', '#8eb9de', '#82cdf5']),
}
STYLE = "spot"


def band_w(v, st):
    """pt (centre view, before wk / sc) for v seconds lost per 100 m."""
    v = np.asarray(v, np.float32)
    k = st["knee"]
    x = v - k * (1 - np.exp(-v / k)) if k else v
    return np.minimum(np.maximum(x, 0) * st["w"], st["cap"])
COL_STOP, COL_SLOW = "#e8101a", "#1d5fe0"
# a short intensity ramp per cause (not a full scale): bright -> deep as the loss per 100 m grows
RAMP_STOP = LinearSegmentedColormap.from_list("stop", ["#ff3a2e", "#e8101a", "#a5000c", "#5c0006"])
RAMP_SLOW = LinearSegmentedColormap.from_list("slow", ["#4f8dff", "#1d5fe0", "#0b2b86"])
NORM_STOP, NORM_SLOW = Normalize(4, 40), Normalize(2, 12)                 # s per 100 m

COL_NET = "#3f403d"            # track centrelines, drawn above the bands
TURN_DEG = 30                  # a cell whose track turns more than this = turning curve at a junction: no band
SMOOTH_SAMPLES = 3             # slow-rolling band smoothed along the track, Gaussian sigma in 10 m samples (+-3 sigma)
STOP_UPSTREAM_SAMPLES, STOP_DOWNSTREAM_SAMPLES = 8, 2.5   # stops: smoothed back along the approach (queue), barely forward
CELL = 40                      # m; finer than the bus 80 m: a wait before a light must not spill past the junction
# line groups (--group): one corridor's lines alone, no crossing clutter -> wider bands
GROUPS = {"marszalkowska": ("Marszałkowską", ["4", "15", "16", "18"]),
          "jerozolimskie": ("Al. Jerozolimskie", ["7", "9", "22", "24", "25"]),
          "jp2": ("Al. Jana Pawła II", ["10", "11", "17", "19", "33"]),
          "solidarnosci": ("Al. Solidarności", ["13", "20", "23", "26"])}
GROUP_W = 1.6                  # band width factor in group mode
# trams: centre view reaches ~400 m further south than the bus one (Puławska × Rakowiecka, Grójecka × Banacha area)
TVIEWS = dict(VIEWS, centre=(637600, 487400, 4460, 1.0))
# layout (10.12): map full width and 79 % of the height (Warsaw is vertical; was 0.96 x 0.592 under a tall header)
MAP_AX = [0.0, 0.118, 1.0, 0.792]
if PACE:                       # speed map: no bottom chart (10.12) - the map takes its place
    MAP_AX = [0.0, 0.03, 1.0, 0.88]
# static labels: (text, x or junction name, y or None, label offset in points)
LABELS = [("Most Gdański\n20 km/h zamiast 50", 637165, 490236, (-20, -46)),   # over the river S of the bridge
          ("wiadukt Al. Jerozolimskich\n28–30 km/h", 638750, 487290, (6, -36)),
          # NE quadrant between Marszałkowska (north arm) and Al. Jerozolimskie (east arm): no track under the text
          ("Rondo Dmowskiego", "Rondo Dmowskiego × Al. Jerozolimskie", None, (10, 46))]
# same light look as the bus map (bus_anim spotlight palette): background, graded roads, water, parks, buildings
SP = BA._SPOT
# streets one step greyer than on the bus map (closer to the background): the white tracks stand out more
TRAM_ROADS = {1: "#dcdad4", 2: "#dcdad4", 3: "#d8d7d1", 4: "#d5d4cf", 5: "#d2d1cc"}
A_BG, A_WATER, A_RULE = SP["bg"], SP["water"], SP["rule"]


def kernel(sigma):
    t = np.arange(-KH_MIN, KH_MIN + 1)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    return (w / w.sum()).astype(np.float32)


def spread_minutes(t0, dt, mins):
    """Split intervals [t0, t0 + dt] at minute boundaries -> (interval index, minute index, seconds)."""
    a, b = np.floor(t0 / 60).astype(np.int64), np.floor((t0 + dt - 1e-6) / 60).astype(np.int64)
    n = np.maximum(b - a + 1, 1)
    rep = np.repeat(np.arange(len(t0)), n)
    mi = a[rep] + np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    sec = np.clip(np.minimum(t0[rep] + dt[rep], (mi + 1) * 60) - np.maximum(t0[rep], mi * 60), 0, None)
    return rep, mi - mins[0], sec


def prepare(lines=None):
    trips, st, shp = T.load_gtfs()
    geoms = T.shape_lines(shp)
    obs = pd.read_parquet(C.CACHE / f"trips_obs_{C.DATE}.parquet")
    if lines:
        obs = obs[obs.route_id.astype(str).isin(lines)]
        print(f"lines {' '.join(lines)}: {len(obs):,} trips on {obs.shape_id.nunique()} shapes")
    ivall = pd.read_parquet(C.CACHE / f"intervals_{C.DATE}.parquet",
                            columns=["trip_id", "t0", "dt", "m", "dm", "kmh", "stand", "zone", "anomaly", "episode"])
    ivall = ivall[~ivall.anomaly & (ivall.kmh <= MAX_KMH)].join(obs.set_index("trip_id").shape_id, on="trip_id")
    # near a loop GPS cannot tell layover / regulation from delay: treat the trip's first / last TERMINUS_ANIM_M as
    # terminus (neither standing nor slow rolling drawn there)
    se = st.groupby("trip_id").m.agg(["min", "max"])
    m0_, m1_ = ivall.trip_id.map(se["min"]).to_numpy(), ivall.trip_id.map(se["max"]).to_numpy()
    near_end = (ivall.m.to_numpy() <= m0_ + TERMINUS_ANIM_M) | (ivall.m.to_numpy() >= m1_ - TERMINUS_ANIM_M)
    ivall.loc[near_end, "zone"] = "terminus"
    if OBS:                                     # standing = the tram did not move (beyond GPS jitter) between fixes
        ivall["stand"] = ivall.dm.to_numpy() < STAND_M
    ns = pd.read_parquet(C.CACHE / f"net_samples_{C.DATE}.parquet", columns=["shape_id", "m", "x", "y", "heading", "street"])
    ns = ns[ns.shape_id.isin(set(obs.shape_id))].sort_values(["shape_id", "m"]).reset_index(drop=True)
    hs = (np.floor(((ns.heading.to_numpy() + 22.5) % 360) / 45)).astype(np.int64)
    ckey = (np.floor(ns.x.to_numpy() / CELL).astype(np.int64) * 100000 + np.floor(ns.y.to_numpy() / CELL).astype(np.int64)) * 8 + hs
    sh_codes, sh_uni = pd.factorize(ns.shape_id)
    start = pd.Series(np.arange(len(ns))).groupby(sh_codes).min().to_numpy()
    count = np.bincount(sh_codes)
    code = pd.Series(np.arange(len(sh_uni)), index=sh_uni)

    def row_of(shape_ids, m):
        """net-sample row of (shape, distance along it); -1 where the shape is not in the network."""
        c = shape_ids.map(code).to_numpy()
        ok = ~np.isnan(c)
        ci = np.where(ok, c, 0).astype(np.int64)
        r = start[ci] + np.clip(np.floor(np.asarray(m) / 10).astype(np.int64), 0, count[ci] - 1)
        return np.where(ok, r, -1)

    # ideal time per 10 m sample (slow_running.py) and whether the sample gets a slow-rolling measure
    rep_trip = obs.groupby("shape_id").trip_id.first()
    stop_m = {k: g.m.to_numpy() for k, g in st[st.trip_id.isin(rep_trip.values)].groupby("trip_id")}
    shape_stops = {sid: stop_m[t] for sid, t in rep_trip.items() if t in stop_m}
    bins = pd.read_parquet(C.CACHE / f"slowrun_bins_{C.DATE}.parquet", columns=["shape_id", "b", "t_ideal", "terminus"])
    bins = bins[bins.shape_id.isin(code.index)]
    c = code[bins.shape_id].to_numpy()
    b = bins.b.to_numpy()
    ok = b < count[c]
    IDL = np.full(len(ns), np.nan, np.float32)
    VALID = np.zeros(len(ns), bool)
    rows = start[c[ok]] + b[ok]
    IDL[rows] = bins.t_ideal.to_numpy()[ok]
    VALID[rows] = ~bins.terminus.to_numpy()[ok]
    for sid, sm in shape_stops.items():                           # cut the platform smear zone
        if sid not in code.index:
            continue
        r0 = start[code[sid]]
        mm = ns.m.to_numpy()[r0:r0 + count[code[sid]]]
        d = mm[:, None] + 5 - sm[None, :]
        VALID[r0:r0 + len(mm)] &= ~np.any((d >= -STOP_BEFORE) & (d <= STOP_AFTER), axis=1)
    VALID &= np.isfinite(IDL)
    print(f"ideal run on {bins.shape_id.nunique()} shapes; {VALID.mean():.0%} of samples get a slow-rolling measure")

    # halts (for the run ideal) and stand-stills (drawn where they happen), incidents out
    ivall["tc"] = pd.factorize(ivall.trip_id)[0].astype(np.int64)
    ep = ivall[ivall.stand].groupby(["tc", "episode"]).dt.sum()
    inc = ivall.set_index(["tc", "episode"]).index.isin(ep.index[ep > INCIDENT_S]) & ivall.stand.to_numpy()
    print(f"incidents (stand-stills > {INCIDENT_S // 60} min): {ivall.dt[inc].sum() / 3600:.0f} tram-h left out")
    ivall = ivall[~inc]
    # run ideal brakes / pulls away only around REAL (near) stand-stills: with every < 12 km/h interval counted,
    # creeping through a junction (Marszałkowska x Senatorska, 12-15 km/h) dragged ~100 m of braking + pulling
    # away into red on either side, though no tram stopped there (10.12)
    halts = ivall[(ivall.stand | (ivall.kmh < RUN_HALT_KMH)) & (ivall.zone == "line") & ivall.shape_id.notna()]
    if OBS:
        halts = halts.iloc[:0]                  # no braking / pulling-away attribution
    skey = np.sort(halts.tc.to_numpy() * 1e6 + halts.m.to_numpy())

    # moving intervals -> 10 m pieces (as bus_anim.expand) + static and run ideal per piece
    iv = ivall[~ivall.stand & (ivall.zone != "terminus")].copy()
    sc = iv.shape_id.map(code).to_numpy()
    iv = iv[~np.isnan(sc)].assign(sc=sc[~np.isnan(sc)].astype(np.int64))
    m, dm, t0, dt = iv.m.to_numpy(), iv.dm.to_numpy(), iv.t0.to_numpy(), iv.dt.to_numpy()
    a0 = np.floor((m - dm / 2) / 10).astype(np.int64)
    n = np.maximum(np.ceil(dm / 10).astype(np.int64), 1)
    rep = np.repeat(np.arange(len(iv)), n)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    scr = iv.sc.to_numpy()[rep]
    row = start[scr] + np.clip(a0[rep] + off, 0, count[scr] - 1)
    minute = ((t0[rep] + dt[rep] * (off + 0.5) / n[rep]) // 60).astype(np.int32)
    p_dt = (dt / n)[rep].astype(np.float32)
    p_dm = (dm / n)[rep].astype(np.float32)
    trip = iv.tc.to_numpy()[rep]
    p_val = VALID[row]
    p_id = np.where(p_val, np.nan_to_num(IDL[row]) * p_dm / 10, 0).astype(np.float32)
    p_halt = ((iv.kmh.to_numpy() < (0 if OBS else HALT_KMH)) & (iv.zone.to_numpy() == "line"))[rep]
    del rep, off, scr, a0, n
    skey = skey if len(skey) else np.array([-1e18])            # obs: no halts -> run ideal = static ideal
    pk = trip * 1e6 + ns.m.to_numpy()[row] + 5
    i = np.searchsorted(skey, pk)
    ia, ib = np.minimum(i, len(skey) - 1), np.maximum(i - 1, 0)
    d_a = np.where((i < len(skey)) & (skey[ia] // 1e6 == pk // 1e6), skey[ia] - pk, np.inf)
    d_b = np.where((i > 0) & (skey[ib] // 1e6 == pk // 1e6), pk - skey[ib], np.inf)
    v_lim = np.minimum(np.sqrt(2 * C.IDEAL_DEC * np.maximum(d_a, 2.5)), np.sqrt(2 * C.IDEAL_ACC * np.maximum(d_b, 2.5)))
    v_st = 10 / np.where(p_val, np.nan_to_num(IDL[row], nan=1.0), 1.0)
    t_run = np.where(p_val, p_dm / np.minimum(v_st, v_lim), 0).astype(np.float32)
    del pk, i, ia, ib, d_a, d_b, v_lim, v_st
    # loss per piece: stops (halt crawl vs static ideal, braking / pulling away = run - static) and slow rolling
    l_stop = np.where(p_val, np.where(p_halt, p_dt - p_id, t_run - p_id), 0).astype(np.float32)
    l_slow = np.where(p_val & ~p_halt, p_dt - t_run, 0).astype(np.float32)
    d_val = np.where(p_val & ~p_halt, p_dm, 0).astype(np.float32)
    cell = ckey[row]
    print(f"{len(iv):,} moving intervals -> {len(cell):,} 10 m pieces; braking / crawl at halts {l_stop.sum() / 3600:.0f} "
          f"tram-h, slow rolling {l_slow.sum() / 3600:.0f} tram-h")

    cu, cn = np.unique(np.unique(cell * 32768 + trip) // 32768, return_counts=True)
    good = cu[cn >= MIN_TRIPS_DAY]
    cells = pd.DataFrame(index=pd.Index(good, name="cell"))
    cells["k"] = np.arange(len(cells))
    nc = len(cells)
    mins = np.arange(T0 - KH_MIN, T1 + KH_MIN + 1)
    nm = len(mins)

    def kidx(cl):
        k = np.searchsorted(good, cl)
        return np.where((k < nc) & (good[np.minimum(k, nc - 1)] == cl), k, -1)

    k = kidx(cell)
    w = (k >= 0) & (minute >= mins[0]) & (minute <= mins[-1])
    flat = k[w].astype(np.int64) * nm + (minute[w] - mins[0])
    tabs = {n_: np.zeros((nc, nm), np.float32) for n_ in ("D", "DV", "LS", "LW", "NB", "T")}
    add_flat(tabs["D"], flat, p_dm[w]); add_flat(tabs["DV"], flat, d_val[w])
    add_flat(tabs["T"], flat, p_dt[w])                                     # moving time (pace metric)
    add_flat(tabs["LS"], flat, l_stop[w]); add_flat(tabs["LW"], flat, l_slow[w])
    ok = k >= 0
    o = np.lexsort((minute[ok], trip[ok], k[ok]))                          # first passage per (cell, tram)
    kk, tt, mm = k[ok][o], trip[ok][o], minute[ok][o]
    first = np.r_[True, (kk[1:] != kk[:-1]) | (tt[1:] != tt[:-1])]
    wf = first & (mm >= mins[0]) & (mm <= mins[-1])
    add_flat(tabs["NB"], kk[wf].astype(np.int64) * nm + (mm[wf] - mins[0]))
    del cell, minute, p_dt, p_dm, trip, p_val, p_id, p_halt, t_run, l_stop, l_slow, d_val, k, w, flat, o, kk, tt, mm, row
    gc.collect()

    # standing outside platforms, at the place the tram stood
    sl = ivall[ivall.stand & (ivall.zone == "line") & ivall.shape_id.notna()]
    r = row_of(sl.shape_id, sl.m.to_numpy())
    sk = np.where(r >= 0, kidx(ckey[np.maximum(r, 0)]), -1)
    rep, mi, sec = spread_minutes(sl.t0.to_numpy(), sl.dt.to_numpy(), mins)
    okm = (sk[rep] >= 0) & (mi >= 0) & (mi < nm)
    add_flat(tabs["LS"], sk[rep][okm].astype(np.int64) * nm + mi[okm], sec[okm])
    print(f"standing outside platforms: {sl.dt.sum() / 3600:.0f} tram-h ({sec[okm].sum() / 3600:.0f} h on drawn cells)")
    # near-side platform red: at the platform just before the junction, just before the tram reaches it
    J, JS, _ = CO.build_junctions(ns, geoms, shape_stops)
    nr = pd.read_parquet(C.CACHE / f"nearside_runs_{C.DATE}.parquet")
    nr = nr[(nr.hidden_s > 0) & nr.trip_id.isin(set(obs.trip_id))].merge(JS[["shape_id", "j", "lo"]], on=["shape_id", "j"])
    ivt = ivall[ivall.trip_id.isin(set(nr.trip_id))].sort_values(["trip_id", "t0"])
    tpos = {t: (g.m.to_numpy(), (g.t0 + g.dt / 2).to_numpy()) for t, g in ivt.groupby("trip_id")}
    nr["t_lo"] = [np.interp(lo, *tpos[t]) if t in tpos else np.nan for t, lo in zip(nr.trip_id, nr.lo)]
    nr = nr.dropna(subset=["t_lo"])
    r = row_of(nr.shape_id, (nr.lo - NEARSIDE_BACK_M).to_numpy())
    nk = np.where(r >= 0, kidx(ckey[np.maximum(r, 0)]), -1)
    rep, mi, sec = spread_minutes((nr.t_lo - nr.hidden_s).to_numpy(), nr.hidden_s.to_numpy(), mins)
    okm = (nk[rep] >= 0) & (mi >= 0) & (mi < nm)
    if not OBS:                                 # near-side red is an estimate, not an observation
        add_flat(tabs["LS"], nk[rep][okm].astype(np.int64) * nm + mi[okm], sec[okm])
    print(f"near-side platform red: {nr.hidden_s.sum() / 3600:.0f} tram-h")

    strip = (tabs["LS"].sum(0), tabs["LW"].sum(0), tabs["D"].sum(0), tabs["T"].sum(0))   # city-wide, before pooling
    # pool ONLY the slow-rolling tables (GPS pace is noisy). Standing time sits where the tram stood - pooling
    # spread a wait before a light ~200 m past the junction (Rakowiecka E of Al. Niepodległości 8.12: eastbound
    # trams wait 18 s/tram WEST of it, ~0 s on the 50-350 m east of it, yet a bulge showed there)
    Wm = BA.pool_matrix(ckey, sh_codes, cells)
    tabs["Dp"] = (Wm @ tabs["D"]).astype(np.float32)
    for n_ in ("DV", "LW"):
        tabs[n_] = (Wm @ tabs[n_]).astype(np.float32)
    geo = track_geometry(ns, ckey, sh_codes, cells, obs)
    return cells, mins, tabs, strip, geo, J


def track_geometry(ns, ckey, sh_codes, cells, obs):
    """Drawing geometry along the tracks (built once):
      * each cell = its samples on its busiest shape + the shape's next sample -> pieces join exactly, no overlap
        (the old +-1 sample paths overlapped 10 m at every border: darker seams, steps)
      * normals from the shape heading smoothed over +-30 m along the shape (no kinks at cell borders)
      * point widths = Gaussian average (sigma 40 m, +-100 m) of the cell values ALONG THE SAME SHAPE -> continuous
        edges; sparse (points x cells) matrix M, so a frame is one matrix product
      * turning curves (heading change > TURN_DEG within the cell) get no band: their loss shows on the straight
        approaches, and the curves of every turning movement piled up into notched 'rosettes' at junctions."""
    N = len(ns)
    kk = pd.Series(ckey).map(cells.k).fillna(-1).astype(np.int64).to_numpy()
    runs = ns.shape_id.map(obs.groupby("shape_id").size()).fillna(0).to_numpy()
    d = pd.DataFrame({"k": kk, "runs": runs, "row": np.arange(N)})
    d = d[d.k >= 0]
    best = d.sort_values("runs", ascending=False).drop_duplicates("k").set_index("k").row
    best_sh = pd.Series(sh_codes[best.to_numpy()], index=best.index)
    sel = d[sh_codes[d.row.to_numpy()] == best_sh.reindex(d.k).to_numpy()]
    # smoothed travel direction per sample (within its shape)
    h = np.radians(ns.heading.to_numpy())
    sm = lambda v: pd.Series(v).groupby(sh_codes).transform(lambda s: s.rolling(7, center=True, min_periods=1).mean()).to_numpy()
    dx, dy = sm(np.sin(h)), sm(np.cos(h))
    ln = np.maximum(np.hypot(dx, dy), 1e-9)
    dx, dy = dx / ln, dy / ln
    # reliability of that direction: where a loop doubles back within +-30 m the averaged heading nearly cancels
    # (ln -> 0) and the normalised normal points anywhere - wide bands shot out as 'nails' at termini (10.12)
    rel = np.clip((ln - 0.6) / 0.35, 0, 1)
    hx, hy = np.sin(h), np.cos(h)                                         # raw heading for the curve radius
    rows, ks = [], []
    for k, g in sel.groupby("k"):
        ix = g.row.to_numpy()
        r = max(np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1), key=len)
        if r[-1] + 1 < N and sh_codes[r[-1] + 1] == sh_codes[r[-1]]:
            r = np.r_[r, r[-1] + 1]
        if len(r) >= 2:
            rows.append(r); ks.append(k)
    ks = np.array(ks)
    turning = np.zeros(len(cells), bool)
    for k, r in zip(ks, rows):
        turning[k] = np.degrees(np.arccos(np.clip(dx[r[0]] * dx[r[-1]] + dy[r[0]] * dy[r[-1]], -1, 1))) > TURN_DEG
    R = np.concatenate(rows)
    npt = np.array([len(r) for r in rows])
    pc = np.repeat(np.arange(len(rows)), npt)                               # piece index of every point
    def smoother(sig_ahead, sig_behind):
        """Sparse (points x cells) weighted average along the same shape: a point takes cell values from samples
        AHEAD of it (downstream, off > 0) with sigma sig_ahead and from samples behind with sig_behind (samples)."""
        ii, jj, ww = [], [], []
        for off in range(-int(3 * sig_behind), int(3 * sig_ahead) + 1):
            nb = R + off
            ok = (nb >= 0) & (nb < N)
            nb = np.where(ok, nb, 0)
            ok &= (sh_codes[nb] == sh_codes[R]) & (kk[nb] >= 0) & ~turning[np.maximum(kk[nb], 0)] & ~turning[ks[pc]]
            sg = sig_ahead if off > 0 else sig_behind
            ii.append(np.flatnonzero(ok)); jj.append(kk[nb][ok]); ww.append(np.full(ok.sum(), np.exp(-0.5 * (off / sg) ** 2)))
        M = sparse.coo_matrix((np.concatenate(ww), (np.concatenate(ii), np.concatenate(jj))), shape=(len(R), len(cells))).tocsr()
        return (sparse.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1e-9)) @ M).astype(np.float32)

    print(f"geometry: {len(rows):,} pieces, {len(R):,} points, {turning[ks].sum():,} turning curves without a band")
    # local curve radius per point (m) from the smoothed heading change over +-1 sample: the band may not reach out
    # further than this - wider offsets fold over at tight bends into "nails" (termini loops, Y junctions; 10.12)
    X_, Y_ = ns.x.to_numpy(), ns.y.to_numpy()
    rp = np.where((R > 0) & (sh_codes[np.maximum(R - 1, 0)] == sh_codes[R]), R - 1, R)
    rn = np.where((R + 1 < N) & (sh_codes[np.minimum(R + 1, N - 1)] == sh_codes[R]), R + 1, R)
    turn = np.arccos(np.clip(hx[rp] * hx[rn] + hy[rp] * hy[rn], -1, 1))
    Rc = np.hypot(X_[rn] - X_[rp], Y_[rn] - Y_[rp]) / np.maximum(turn, 1e-6)
    return {"Rc": Rc.astype(np.float32), "rel": rel[R].astype(np.float32),
            "P": np.column_stack([ns.x.to_numpy()[R], ns.y.to_numpy()[R]]),
            "N": np.column_stack([dy[R], -dx[R]]),                          # right-hand normal of the travel direction
            "npt": npt, "pc": pc,
            # slow rolling: symmetric. Stops: UPSTREAM only - a wait at a light tapers back along the approach like
            # a queue and ends at the stop line instead of spilling past the junction (Rakowiecka, 8.12)
            "M_slow": smoother(SMOOTH_SAMPLES, SMOOTH_SAMPLES),
            "M_stop": smoother(STOP_UPSTREAM_SAMPLES, STOP_DOWNSTREAM_SAMPLES)}


def frames(tabs, mins):
    """s lost per tram per 100 m: stops (LS / all distance) and slow rolling (LW / distance with a measure)."""
    k = kernel(SIGMA_MIN)
    sm = lambda A: convolve1d(A, k, axis=1, mode="constant")
    f = (mins >= T0) & (mins <= T1)
    D, Dp, DV, LS, LW, NB, TM = (sm(tabs[n])[:, f] for n in ("D", "Dp", "DV", "LS", "LW", "NB", "T"))
    meas = (NB * 60 >= MIN_TRAMS_H) & (D > 0)
    hold = lambda A: pd.DataFrame(A.T).ffill(limit=HOLD_MIN).fillna(0).to_numpy().T.clip(0).astype(np.float16)
    # per 100 m of track: at least one full cell per tram - a loop cell trams only clip (or stand in) has almost no
    # moving distance, and LS / D exploded there (Nowe Bemowo 279 s/100 m from 1.4 h/day of standing; 10.12)
    stop = hold(np.where(meas, 100 * LS / np.maximum(D, NB * CELL), np.nan))
    slow = hold(np.where(meas & (DV >= MIN_VALID_SHARE * Dp), 100 * LW / np.maximum(DV, 1e-9), np.nan))
    if PACE:                                    # s per 100 m of travel: moving + standing outside platforms
        # moving part from its own time / distance (consistent); the one-cell-per-tram floor only for standing
        # time - on the moving part it inflated speeds where trams only clip a cell (31 km/h read as 126; 10.12)
        pace = hold(np.where(meas, 100 * TM / np.maximum(D, 1e-9) + 100 * LS / np.maximum(D, NB * CELL), np.nan))
        return pace, hold(np.where(meas, NB * 60, np.nan)), mins[f]     # 2nd slot: trams/hour (freq variant)
    return stop, slow, mins[f]


PT_K = 40                       # bubble area, pt^2 per tram-hour standing per day (centre view; x sc^2)
PT_MIN_H = 0.25                 # signals with less are left out
PT_LABELS = {"centre": 8, "mid": 8, "city": 10}
PT_LABEL_UP = ("Rondo Czterdziestolatka",)   # labels kept ABOVE their bubble (right one clashed with Rondo Dmowskiego)
PT_LINE, PT_PLAT = "#9e0a14", "#f2a08f"
PT_ALPHA = 0.5                  # slightly see-through: tracks and neighbours show under a bubble
PT_CITY_ZOOM = 0.8              # city view of the stops map: 80 % of the network-fitted width


def points_map(fig, ax, a, sc, bounds, t_title, t_expl, swatch_art, wkeys, clock, lc_net, tx, ty, kw, PP):
    """11.12: traffic signals as bubbles, area = tram-hours standing there per day (all trams, 9.12).
    Dark core = standing at the signal outside a platform (GPS, observed); light ring = extra wait at a near-side
    platform beyond a normal dwell (near_side.py estimate). From corridors.py movements_<date>.csv."""
    M = pd.read_csv(C.OUT / f"movements_{C.DATE}.csv")
    M["h_line"] = M.trams * M.stand_line_s / 3600
    M["h_plat"] = M.trams * M.plat_wait_s.fillna(0) / 3600
    G = (M.groupby("j").agg(name=("name", "first"), x=("x", "first"), y=("y", "first"), line=("h_line", "sum"),
                            plat=("h_plat", "sum")).assign(tot=lambda d: d.line + d.plat))
    G = G[(G.tot >= PT_MIN_H) & G.x.between(bounds[0], bounds[2]) & G.y.between(bounds[1], bounds[3])]
    G = G.sort_values("tot", ascending=False)
    k = PT_K * sc ** 2
    lc_net.set_color("#ffffff"); lc_net.set_linewidth(1.5 * max(sc, 0.8))
    ax.scatter(G.x, G.y, s=k * G.tot, c=PT_PLAT, edgecolors="#ffffff", linewidths=0.6, zorder=7, alpha=PT_ALPHA)
    ax.scatter(G.x, G.y, s=k * G.line, c=PT_LINE, linewidths=0, zorder=7.1, alpha=PT_ALPHA)
    print(f"points: {len(G)} signals >= {PT_MIN_H} h; total {G.tot.sum():.0f} tram-h/day "
          f"(at the signal {G.line.sum():.0f}, at near-side platforms {G.plat.sum():.0f})")
    # labels: biggest first, first free position of right / left / above / below (estimated text boxes, pt)
    mpp = (bounds[2] - bounds[0]) / (MAP_AX[2] * 8 * 72)
    halo = [matplotlib.patheffects.withStroke(linewidth=2.6, foreground=A_BG)]
    fs = 6.0 * max(sc, 0.85)
    # small labels set OFF the network with a leader line (11.12): candidates around each bubble at 3 distances x 8
    # directions; cost = track points covered + bubbles covered + other labels + legend box + distance
    GX, GY = (G.x.to_numpy() - bounds[0]) / mpp, (G.y.to_numpy() - bounds[1]) / mpp
    GR = np.sqrt(k * G.tot.to_numpy() / np.pi)
    wmax, hmax = (bounds[2] - bounds[0]) / mpp, (bounds[3] - bounds[1]) / mpp
    TP = (PP - [bounds[0], bounds[1]]) / mpp
    TP = TP[(TP[:, 0] > -50) & (TP[:, 0] < wmax + 50) & (TP[:, 1] > -50) & (TP[:, 1] < hmax + 50)]
    fy = lambda v: (v - MAP_AX[1]) / MAP_AX[3] * hmax                     # figure y -> map pt
    leg = (0, fy(ty + 0.013 - 0.145), 0, fy(ty + 0.013))
    leg = ((tx - 0.015) * wmax, leg[1], (tx - 0.015 + 0.415) * wmax, leg[3])
    ov = lambda b, o: max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1]))
    def bub_cost(b):                            # area of each bubble's bounding square inside the box
        lo_x, hi_x = np.maximum(b[0], GX - GR), np.minimum(b[2], GX + GR)
        lo_y, hi_y = np.maximum(b[1], GY - GR), np.minimum(b[3], GY + GR)
        return float((np.clip(hi_x - lo_x, 0, None) * np.clip(hi_y - lo_y, 0, None)).sum())
    boxes, leaders = [], []
    TOP = G.head(PT_LABELS[a.view])
    TX, TY = (TOP.x.to_numpy() - bounds[0]) / mpp, (TOP.y.to_numpy() - bounds[1]) / mpp
    TR, TJ = np.sqrt(k * TOP.tot.to_numpy() / np.pi), TOP.index.to_numpy()

    def _cross(s1, s2):                         # proper intersection of two segments
        o = lambda a_, b_, c_: np.sign((b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0]))
        p1, p2, p3, p4 = s1[:2], s1[2:], s2[:2], s2[2:]
        return o(p1, p2, p3) * o(p1, p2, p4) < 0 and o(p3, p4, p1) * o(p3, p4, p2) < 0
    for jj, r in TOP.iterrows():
        nm = r["name"].split(" × ")[0] if r["name"].startswith("Rondo ") else r["name"]   # roundabouts: own name only
        txt = f"{r.tot:.0f} h"                  # hours only (11.12): names dropped, the legend says "godziny na dobę"
        w_ = 0.5 * fs * max(len(l_) for l_ in txt.split("\n")) + 2; h_ = 2.3 * fs + 2
        rad = np.sqrt(k * r.tot / np.pi)
        px, py = (r.x - bounds[0]) / mpp, (r.y - bounds[1]) / mpp
        best = None
        up = any(k_ in r["name"] for k_ in PT_LABEL_UP)
        for L in ((10, 22, 36, 52, 70) if up else (10, 22, 36, 52)):
            for ang in (range(45, 136, 15) if up else range(0, 360, 30)):
                ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                dx, dy = (rad + L) * ca, (rad + L) * sa
                ha = "left" if ca > 0.3 else "right" if ca < -0.3 else "center"
                va = "bottom" if sa > 0.3 else "top" if sa < -0.3 else "center"
                x0 = px + dx - (w_ if ha == "right" else w_ / 2 if ha == "center" else 0)
                y0 = py + dy - (h_ / 2 if va == "center" else 0 if va == "bottom" else h_)
                b = (x0, y0, x0 + w_, y0 + h_)
                ntr = int(((TP[:, 0] > b[0]) & (TP[:, 0] < b[2]) & (TP[:, 1] > b[1]) & (TP[:, 1] < b[3])).sum())
                # the label must read as its OWN bubble's: no other labelled bubble nearer to the text anchor,
                # and no leader crossing a leader already drawn
                ax_, ay_ = px + dx, py + dy
                near_other = bool((np.hypot(TX - ax_, TY - ay_) - TR < np.hypot(dx, dy) - rad)[TJ != jj].any())
                seg = (px, py, ax_, ay_)
                crosses = any(_cross(seg, o) for o in leaders)
                cost = (40 * ntr + bub_cost(b) + 1000 * sum(ov(b, o) for o in boxes) + 10 * ov(b, leg) + 3 * L
                        + 1e5 * (near_other + crosses)
                        + 1e7 * (b[0] < 0 or b[2] > wmax or b[1] < 0 or b[3] > hmax))
                if best is None or cost < best[0]:
                    best = (cost, b, dx, dy, ha, va)
        _, b, dx, dy, ha, va = best
        boxes.append(b); leaders.append((px, py, px + dx, py + dy))
        ax.annotate(txt, (r.x, r.y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fs,
                    color=INK, fontweight=600, linespacing=1.1, zorder=8, path_effects=halo,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1.5, shrinkB=rad + 0.5))
    # header + legend
    for c_ in clock:
        c_.set_text("")
    for t_ in fig.texts:
        if t_.get_text().startswith("Jak szybko"):
            t_.set_text("Gdzie tramwaje stoją\nna światłach")
    fig.text(0.95, 0.982, "cały dzień", fontsize=24, fontweight=800, family=P.HEAD, ha="right", va="top", color=INK)
    for art in swatch_art:
        art.set_visible(False)
    for _, ln, tx_ in wkeys:
        ln.set_visible(False); tx_.set_visible(False)
    t_title.set_text("Postój tramwajów na światłach, godziny na dobę")
    t_expl.set_text("Suma dla wszystkich tramwajów, pole koła = czas.\n"
                    "Ciemne: postój przed sygnalizacją (GPS).\n"
                    "Jasne: dłuższy postój na przystanku tuż przed\nskrzyżowaniem w oczekiwaniu na zielone (szacunek).")
    yk = ty - 0.100
    kax = fig.add_axes([0, 0, 1, 1], zorder=20)          # key bubbles above the legend box (figure coords)
    kax.set_xlim(0, 1); kax.set_ylim(0, 1); kax.axis("off")
    for j_, hv in enumerate((1, 5, 20)):
        xk = tx + 0.02 + j_ * 0.095
        kax.scatter([xk], [yk], s=k * hv, c=PT_LINE, linewidths=0, alpha=PT_ALPHA)
        fig.text(xk + np.sqrt(k * hv / np.pi) / 576 + 0.008, yk, f"{hv} h", fontsize=7.6, **dict(kw, va="center"))
    C.PNG.mkdir(parents=True, exist_ok=True)
    fo = C.PNG / f"postoje_swiatla_{a.view}.png"
    fig.savefig(fo, dpi=135, facecolor=A_BG); print("  ", fo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="centre", choices=TVIEWS)
    ap.add_argument("--stills", default="")
    ap.add_argument("--group", default=None, choices=GROUPS)
    ap.add_argument("--styles", default="", help="stills only: band styles to compare, e.g. now,spot (STYLES)")
    ap.add_argument("--static", default="", help="speed map (TA_METRIC=pace): one image averaged over a window, "
                                                 "e.g. 5:00-23:00 -> _output/tram/png/<date>/predkosc_<view>_05-23.png")
    ap.add_argument("--points", action="store_true", help="map of traffic signals sized by tram standing time per day "
                                                          "(movements_<date>.csv) -> png/<date>/postoje_swiatla_<view>.png")
    a = ap.parse_args()
    if a.points:
        a.static = a.static or "5:00-23:00"
    # speed map default (10.12): width = speed, inferno with lightness linear L* 5 -> 79, light outline
    styles = a.styles.split(",") if a.styles else ["speed-violet" if PACE else STYLE]
    st = dict(STYLES[styles[0]])
    assert C.MODE == "tram", "tram mode only (unset TA_MODE)"

    gname, glines = GROUPS[a.group] if a.group else (None, None)
    wk = GROUP_W if a.group else 1.0
    tag = f"{a.group}_" if a.group else ""
    cells, mins, tabs, (sl_tot, sw_tot, d_tot, t_tot), geo, J = prepare(glines)
    S_STOP, S_SLOW, fmins = frames(tabs, mins)
    if a.static:                                # one image: totals over the window, not a smoothed minute
        assert PACE, "--static is for the speed map (TA_METRIC=pace)"
        (h0, m0_), (h1, m1_) = (map(int, x.split(":")) for x in a.static.split("-"))
        w0, w1 = h0 * 60 + m0_, h1 * 60 + m1_
        cw = (mins >= w0) & (mins < w1)
        TMs, LSs, Ds, NBs = (tabs[n][:, cw].sum(1) for n in ("T", "LS", "D", "NB"))
        hours = (w1 - w0) / 60
        ok = NBs >= MIN_TRAMS_H * hours                    # at least MIN_TRAMS_H trams/hour on average
        ok &= Ds > 0
        pace = np.where(ok, 100 * TMs / np.maximum(Ds, 1e-9) + 100 * LSs / np.maximum(Ds, NBs * CELL), 0)
        S_STOP, S_SLOW = pace[:, None].astype(np.float16), (NBs / hours)[:, None].astype(np.float16)
        print(f"static {a.static}: {ok.sum():,} cells; speed p10/p50/p90 "
              f"{np.percentile(360 / pace[ok], [10, 50, 90]).round(1)} km/h; trams/h p10/p50/p90/max "
              f"{np.percentile(NBs[ok] / hours, [10, 50, 90, 100]).round(1)}")
    del tabs; gc.collect()
    f = (mins >= T0) & (mins <= T1)
    k15 = kernel(SIGMA_MIN)
    st_stop = np.convolve(sl_tot / 60, k15, mode="same")[f]
    st_slow = np.convolve(sw_tot / 60, k15, mode="same")[f].clip(0)
    i8 = min(int(np.flatnonzero(fmins == 8 * 60)[0]), S_STOP.shape[1] - 1)
    q = lambda A: np.percentile(A[:, i8].astype(float), [50, 90, 99, 100]).round(1)
    print(f"s/100 m at 8:00 p50/p90/p99/max  stops {q(S_STOP)}  slow {q(S_SLOW)}; "
          f"city-wide at 8:00: stops {st_stop[i8]:.0f}, slow {st_slow[i8]:.0f} trams")

    tr = MAP_AX[3] * 10 / (MAP_AX[2] * 8)                                  # map height / width
    if TVIEWS[a.view]:
        cx, cy, half, sc = TVIEWS[a.view]                                  # same width as before, taller
        bounds = (cx - half, cy - half * tr, cx + half, cy + half * tr)
    else:
        # fitted to the WHOLE tram network + 300 m (percentiles 1-99 cut the line ends off)
        (x0, y0), (x1, y1) = geo["P"].min(0), geo["P"].max(0)
        wd = max(x1 - x0 + 600, (y1 - y0 + 600) / tr)
        if a.points:                                                      # stops map: zoomed in (11.12)
            wd *= PT_CITY_ZOOM
        bounds = ((x0 + x1) / 2 - wd / 2, (y0 + y1) / 2 - wd * tr / 2, (x0 + x1) / 2 + wd / 2, (y0 + y1) / 2 + wd * tr / 2)
        sc = 0.6
    mpp = (bounds[2] - bounds[0]) / (MAP_AX[2] * 8 * 72)                    # metres per point on the map
    water = P.context_layers(bounds)

    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=A_BG)
    # compact header (10.12): title left, clock + date stacked right; explanation + keys moved into a box ON the map
    ttl = "Jak szybko jadą" if PACE else "Gdzie tracą czas"
    fig.text(0.05, 0.982, f"{ttl}\nlinie {', '.join(glines)}" if a.group else f"{ttl}\nwarszawskie tramwaje",
             fontsize=20, fontweight=800, family=P.HEAD, va="top", color=INK, linespacing=1.05)
    # fixed character slots (as bus_anim): right-aligned text changed width every minute and the hour jumped
    clock = BA.fixed_clock(fig, 0.95, 0.982, dict(fontsize=28, fontweight=800, family=P.HEAD, va="top", color=INK))
    fig.text(0.95, 0.928, (f"Tramwaje przez {gname} · " if a.group else "") + C.day_label(cap=True), fontsize=9.5,
             color=INK2, ha="right", va="top")

    ax = fig.add_axes(MAP_AX); ax.set_aspect("equal"); ax.axis("off"); ax.set_facecolor(A_BG)

    # legend box ON the map, in whichever corner covers the fewest track points (figure coords)
    # flush into the corner (an inset box left an empty strip at the edge while covering a line further in)
    lw_, lh_ = 0.415, 0.145
    m0, m1 = MAP_AX[1], MAP_AX[1] + MAP_AX[3]
    corners = [(0, m0), (1 - lw_, m0), (0, m1 - lh_), (1 - lw_, m1 - lh_)]

    def covered(c):
        fx = lambda u: bounds[0] + (u - MAP_AX[0]) / MAP_AX[2] * (bounds[2] - bounds[0])
        fy = lambda v: bounds[1] + (v - MAP_AX[1]) / MAP_AX[3] * (bounds[3] - bounds[1])
        inside = lambda P_: ((P_[:, 0] > fx(c[0])) & (P_[:, 0] < fx(c[0] + lw_)) &
                             (P_[:, 1] > fy(c[1])) & (P_[:, 1] < fy(c[1] + lh_)))
        # a covered label (anchor or its text) weighs like 1000 track points
        return int(inside(geo["P"]).sum()) + 1000 * int(inside(label_pts).sum())

    label_pts = []
    for _, x, y, (ox, oy) in ([] if a.group or a.view == "city" or a.static else LABELS):
        if y is None:
            x, y = J.loc[J.name == x, ["x", "y"]].to_numpy()[0]
        for f_ in (0, 0.5, 1, 1.5, 2.5):                                    # anchor -> along the text block
            label_pts.append((x + (ox * sc + 20 * f_) * mpp * (f_ > 0), y + oy * sc * mpp * (f_ > 0)))
    label_pts = np.array(label_pts, float).reshape(-1, 2)
    lx, ly = min(corners, key=covered)
    fig.add_artist(matplotlib.patches.FancyBboxPatch((lx, ly), lw_, lh_, boxstyle="square,pad=0",
                                                     transform=fig.transFigure, facecolor=A_BG, alpha=0.9,
                                                     edgecolor="none", zorder=8))
    tx, ty = lx + 0.015, ly + lh_ - 0.013
    kw = dict(color=INK2, va="top", zorder=9, transform=fig.transFigure)
    t_title = fig.text(tx, ty, "Czas przejazdu 100 m, na każdy tramwaj" if PACE else "Sekundy straty na 100 m, na każdy tramwaj",
                       fontsize=8.2, fontweight=700, **dict(kw, color=INK))
    t_expl = fig.text(tx, ty - 0.017, ("z postojami na światłach i w korku, bez postoju\nna przystankach; kolor = prędkość.\n"
                              if PACE else "wobec idealnego przejazdu: 50 km/h z uwzględnieniem\nłuków, rozjazdów i "
                              "hamowania na przystankach.\n") + "Każdy kierunek po prawej stronie toru.",
             fontsize=7.3, linespacing=1.25, **kw)
    keys = {"model": [(RAMP_STOP, "zatrzymania: czerwone światła, hamowanie i ruszanie"),
                      (RAMP_SLOW, "wolna jazda: ograniczenia prędkości, wleczenie się")],
            "one": [(RAMP_STOP, "strata czasu: im grubiej i ciemniej, tym więcej")]}
    keys = keys.get(SPLIT, [(RAMP_STOP, "postój poza przystankiem (GPS: tramwaj stoi)"),
                            (RAMP_SLOW, "wolniejsza jazda (tramwaj się porusza)")])
    if PACE:
        keys = [(RAMP_SPEED, "prędkość: od 5 km/h i mniej do 60 km/h")]
    swatches, swatch_art = [], []
    for j, (ramp, lab) in enumerate(keys):
        y = ty - 0.073 - j * 0.0165
        for q in range(4):                                                  # light -> deep swatch
            swatches.append((j, q))
            swatch_art.append(fig.add_artist(plt.Line2D([tx + q * 0.009, tx + 0.009 + q * 0.009], [y, y], lw=5, color=ramp(q / 3),
                                      solid_capstyle="butt", transform=fig.transFigure, zorder=9)))
        swatch_art.append(fig.text(tx + 0.045, y, lab, fontsize=7.6, **dict(kw, va="center")))
    wkeys = []
    yk = ty - 0.073 - 2 * 0.0165 - 0.004
    for j, nn in enumerate((10, 30, 60) if PACE else (5, 10, 20)):
        x = tx + j * 0.075
        wkeys.append((nn, fig.add_artist(plt.Line2D([x, x + 0.03], [yk, yk], lw=1, color="#5d5e5a", zorder=9,
                                                    solid_capstyle="butt", transform=fig.transFigure))))
        wkeys[-1] = wkeys[-1] + (fig.text(x + 0.035, yk, f"{nn} s", fontsize=7.6, **dict(kw, va="center")),)
    if len(water):
        water.plot(ax=ax, color=A_WATER, linewidth=0, zorder=1)
    for h, c in BA.draw_roads(ax, bounds).items():
        c.set_color(TRAM_ROADS[h])
    bgl = BA.basemap_layers(fig, ax, bounds, ("parks", "bld"))           # rasterised once
    for key, col in (("parks", SP["green"]), ("bld", SP["bld"])):
        arr = np.asarray(bgl[key].get_array()).copy()
        arr[:, :, :3] = matplotlib.colors.to_rgb(col)
        bgl[key].set_data(arr)
    PP, NN, npt, pc_id = geo["P"], geo["N"], geo["npt"], geo["pc"]
    cut = np.cumsum(npt)[:-1]
    npc = len(npt)
    # tracks ON TOP of the bands: each direction's band visibly grows out of its own track, also inside a bulge
    lc_net = LineCollection(np.split(PP, cut), capstyle="butt", zorder=6)
    ax.add_collection(lc_net)

    def apply_style(name):
        st.clear(); st.update(STYLES[name])
        lc_net.set_color(st["net"]); lc_net.set_linewidth(st["net_lw"] * max(sc, 0.8))
        pw = st.get("pw")
        if PACE:                                # palette of this style on the legend swatch
            for (j_, q_), art in zip(swatches, swatch_art[:len(swatches)]):
                art.set_color(SPEED_PALS[st.get("pal", "rdylbu")](q_ / 3))
        if PACE and pw in PACE_TXT or pw == "flat":
            ttl_, expl_, vals_, unit_ = PACE_TXT["flat" if pw == "flat" else pw]
            t_title.set_text(ttl_); t_expl.set_text(expl_ + "Każdy kierunek po prawej stronie toru.")
            for j_, (nn, ln, tx_) in enumerate(wkeys):
                show = j_ < len(vals_)
                ln.set_visible(show); tx_.set_visible(show)
                if show:
                    ln.set_linewidth(float(band_w(vals_[j_], st)) * wk * sc); tx_.set_text(f"{vals_[j_]} {unit_}")
            return
        for nn, ln, _ in wkeys:
            ln.set_linewidth(float(band_w(nn, st)) * wk * sc)

    apply_style(styles[0])
    # thin edge in the face colour closes the hairline seams between neighbouring pieces (opaque: no darker seams)
    pc_band = PolyCollection([], linewidths=0.3, zorder=4)
    ax.add_collection(pc_band)
    # light outline: the same polygons underneath, stroked wider in a colour lighter than the background - only the
    # outer half of the stroke shows (no seams between band pieces)
    pc_out = PolyCollection([], zorder=3.95)
    ax.add_collection(pc_out)
    halo = [matplotlib.patheffects.withStroke(linewidth=2.6, foreground=A_BG)]
    for txt, x, y, (ox, oy) in ([] if a.group or a.view == "city" or a.static else LABELS):
        if y is None:
            x, y = J.loc[J.name == x, ["x", "y"]].to_numpy()[0]
        if bounds[0] < x < bounds[2] and bounds[1] < y < bounds[3]:
            ax.annotate(txt, (x, y), xytext=(ox * sc, oy * sc), textcoords="offset points", fontsize=7.6 * max(sc, 0.8),
                        color=INK, fontweight=600, va="center", zorder=7, path_effects=halo,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=3))
    ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3])

    sx = fig.add_axes([0.07, 0.044, 0.88, 0.05])
    tt = fmins / 60
    if PACE:                                    # city-wide mean speed without platform dwell
        sp_ = 3.6 * np.convolve(d_tot, k15, mode="same")[f] / np.maximum(np.convolve(t_tot + sl_tot, k15, mode="same")[f], 1)
        st_stop, st_slow = sp_, np.zeros_like(sp_)
        sx.fill_between(tt, sp_, color=SPEED_PALS["rich-red-violet-blue"](0.92), lw=0)
    elif SPLIT == "one":
        sx.fill_between(tt, st_slow + st_stop, color="#f08a8e", lw=0)
    else:
        sx.stackplot(tt, st_slow, st_stop, colors=["#8fb0ee", "#f08a8e"], lw=0)
        sx.plot(tt, st_slow, color=COL_SLOW, lw=1.1)
    sx.plot(tt, st_slow + st_stop, color=SPEED_PALS["rich-red-violet-blue"](0.45) if PACE else COL_STOP, lw=1.1)
    cur = sx.axvline(T0 / 60, color=INK, lw=1.2)
    sx.set_xlim(T0 / 60, T1 / 60); sx.set_ylim(0, (st_stop + st_slow).max() * 1.15)
    sx.set_xticks(range(6, 24, 2)); sx.set_xticklabels([f"{h}:00" for h in range(6, 24, 2)], fontsize=7.5)
    sx.tick_params(axis="y", labelsize=7, length=0, pad=2); sx.tick_params(axis="x", length=0, pad=2)
    for s in sx.spines.values():
        s.set_visible(False)
    sx.grid(axis="y", color=A_RULE, lw=0.5); sx.set_facecolor(A_BG)
    sub = {"model": " (czerwone: zatrzymania, niebieskie: wolna jazda)", "one": ""}.get(
        SPLIT, " (czerwone: postój poza przystankiem, niebieskie: wolniejsza jazda)")
    what = ": średnia prędkość tramwajów, km/h (bez postoju na przystankach)" if PACE else ": ile tramwajów naraz traci czas" + sub
    sx.set_visible(not PACE)                    # speed map: no bottom chart
    sx.set_title((f"Linie {', '.join(glines)}" if a.group else "Cała sieć") + what,
                 fontsize=8, color=INK2, loc="left", pad=3)
    fig.text(0.05, 0.006, "Dane: GPS tramwajów ZTM, rozkład GTFS (mkuran.pl), OpenStreetMap · " + C.day_label() + " · "
             "bez awarii > 8 min", fontsize=7.4, color="#5d5e5a", va="bottom")

    edge = lambda off_pt: np.split(PP + NN * (off_pt * mpp)[:, None], cut)

    def draw(i):
        vs = geo["M_slow"] @ S_SLOW[:, i].astype(np.float32)                            # s/100 m per point, smoothed along track
        vr = geo["M_stop"] @ S_STOP[:, i].astype(np.float32)
        if PACE:                                # one band: pace, smoothed symmetrically along the track
            # smooth ONLY over cells with data: no-data cells (pace 0) averaged in made pace -> 0 and speed -> huge
            # where the data ends - wide pale "nails" tapering into termini (10.12)
            sc_ = S_STOP[:, i].astype(np.float32)
            hc_ = (sc_ > 0.5).astype(np.float32)
            den_ = geo["M_slow"] @ hc_
            has_p = den_ > 0.3
            pace_p = np.where(has_p, (geo["M_slow"] @ (sc_ * hc_)) / np.maximum(den_, 1e-6), 0)
            pw = st.get("pw", "pace")
            if pw == "speed":                   # width = speed (fast sections thick)
                vr = np.where(has_p, 360 / np.maximum(pace_p, 1e-3), 0)
            elif pw == "flat":                  # constant width: just coloured lines
                vr = has_p.astype(np.float32)
            elif pw == "freq":                  # width = trams per hour
                vr = np.where(has_p, geo["M_slow"] @ S_SLOW[:, i].astype(np.float32), 0)
            else:                               # width = time per 100 m (slow sections thick)
                vr = pace_p
            vs = np.zeros_like(vs)
        elif SPLIT == "one":                    # one colour: the whole loss in the red band
            vr, vs = np.clip(vr, 0, None) + np.clip(vs, 0, None), np.zeros_like(vs)
        if st["per_band"]:
            ws, wr = band_w(vs, st) * wk * sc, band_w(vr, st) * wk * sc
        else:                                   # knee on the TOTAL loss, split red / blue in proportion
            vt = np.clip(vs, 0, None) + np.clip(vr, 0, None)
            wt = band_w(vt, st) * wk * sc
            ws = wt * np.clip(vs, 0, None) / np.maximum(vt, 1e-6)
            wr = wt - ws
        # no offset beyond 90 % of the local curve radius (no folded-over spikes at tight bends)
        lim = np.maximum(0.9 * geo["Rc"] / mpp - st["gap"] * max(sc, 0.8), 0)
        f_ = np.minimum(1, lim / np.maximum(ws + wr, 1e-6)) * geo["rel"]
        ws, wr = ws * f_, wr * f_
        cs = np.bincount(pc_id, ws, npc) / npt; cr = np.bincount(pc_id, wr, npc) / npt
        g = st["gap"] * max(sc, 0.8)
        e0, e1, e2 = edge(g + 0 * ws), edge(g + ws), edge(g + ws + wr)
        col_s = RAMP_SLOW(NORM_SLOW(np.bincount(pc_id, vs, npc) / npt))
        col_r = RAMP_STOP(NORM_STOP(np.bincount(pc_id, vr, npc) / npt))
        if PACE:                                # colour = speed implied by the piece's mean pace
            col_r = SPEED_PALS[st.get("pal", "rdylbu")](NORM_SPEED(360 / np.maximum(np.bincount(pc_id, pace_p, npc) / npt, 1e-3)))
        # biggest bands first (underneath): a thin crossing band stays visible on top of a junction bulge;
        # each piece = its blue band then its red band, one collection so the order holds across both colours
        verts, cols = [], []
        for j in np.argsort(-(cs + cr)):
            if cs[j] + cr[j] <= 0.02:
                break
            if cs[j] > 0.02:
                verts.append(np.concatenate([e0[j], e1[j][::-1]])); cols.append(col_s[j])
            if cr[j] > 0.02:
                verts.append(np.concatenate([e1[j], e2[j][::-1]])); cols.append(col_r[j])
        cols = np.array(cols).reshape(-1, 4)
        pc_band.set_verts(verts); pc_band.set_facecolor(cols); pc_band.set_edgecolor(cols)
        if st.get("outline"):
            pc_out.set_verts(verts); pc_out.set_facecolor(st["outline"]); pc_out.set_edgecolor(st["outline"])
            pc_out.set_linewidth(st.get("outline_w", 1.0))
        else:
            pc_out.set_verts([])
        t = fmins[i]
        for c_, ch in zip(clock, f"{t // 60:>2}:{t % 60:02d}"):
            c_.set_text(ch.strip())
        cur.set_xdata([t / 60, t / 60])
        return (pc_band, *clock, cur)

    outdir = C.OUT / "anim"
    outdir.mkdir(parents=True, exist_ok=True)
    if a.points:
        apply_style(styles[0])
        points_map(fig, ax, a, sc, bounds, t_title, t_expl, swatch_art, wkeys, clock, lc_net, tx, ty, kw, PP)
        return
    if a.static:
        apply_style(styles[0])
        draw(0)
        for c_ in clock:                                # the window instead of a clock
            c_.set_text("")
        fig.text(0.95, 0.982, f"{h0}:{m0_:02d}–{h1}:{m1_:02d}", fontsize=24, fontweight=800, family=P.HEAD,
                 ha="right", va="top", color=INK)
        C.PNG.mkdir(parents=True, exist_ok=True)
        sfx = "_kursy" if st.get("pw") == "freq" else ""
        fo = C.PNG / f"predkosc{sfx}_{tag}{a.view}_{h0:02d}-{h1:02d}.png"
        fig.savefig(fo, dpi=135, facecolor=A_BG); print("  ", fo)
        return
    if a.stills:
        for s in a.stills.split(","):
            h, mm = map(int, s.split(":"))
            for sn in styles:
                apply_style(sn)
                draw(int(np.flatnonzero(fmins == h * 60 + mm)[0]))
                stag = f"_{sn}" if a.styles else ""
                stag += f"_{SPLIT}" if "TA_SPLIT" in os.environ else ""
                fo = outdir / f"tram_still_{C.DATE}_{tag}{'pace_' if PACE else ''}{a.view}{stag}_{h:02d}{mm:02d}.png"
                fig.savefig(fo, dpi=135, facecolor=A_BG); print("  ", fo.name)
        return
    fr = [int(np.flatnonzero(fmins == t)[0]) for t in range(T0, T1 + 1, BA.STEP_MIN)]
    plt.rcParams["animation.ffmpeg_path"] = FFMPEG
    writer = animation.FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    out = outdir / f"tramwaje_{C.DATE}_{tag}{'predkosc_' if PACE else ''}{a.view}.mp4"
    animation.FuncAnimation(fig, draw, frames=fr, blit=False).save(str(out), writer=writer, dpi=135,
                                                                   savefig_kwargs={"facecolor": A_BG})
    print("wrote", out, f"({len(fr)} frames, {len(fr) / FPS:.0f} s)")


def _peak():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        print(f"peak memory {getattr(mi, 'peak_wset', mi.rss) / 1e9:.2f} GB, free now {BA.avail_bytes() / 1e9:.1f} GB")
    except Exception:
        pass


if __name__ == "__main__":
    main()
    _peak()
