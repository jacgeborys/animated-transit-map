# Tram time-loss analysis (`live/analysis/`)

Live GPS (`live/data/positions_<date>.csv`) tied trip-by-trip to the GTFS timetable of the same day.
Answers: where and **in which direction** trams stand still, whether a corridor has working signal priority,
how far reality is from the timetable, which tram models ran, and what working priority would save
(tram-hours, passenger-hours, trams freed in the peak).

**Output layout (10.12.2026):** one folder per mode - `_output/tram/` (all tram CSV/HTML/GPKG, `anim/`, `png/`) and
`_output/bus/` (same: `anim/`, `png/`, corridors, closures). `ta_config.OUT` = `_output/<mode>`, `PNG` = `OUT/png/<date>` (undated PNG names: a 9.12 slow_running run overwrote the
24.11 set - restored from git, sets now `png/20261124/`, `png/20261209/`).
Paths below written as `_output/<file>` for trams mean `_output/tram/<file>`. Caches stay `_cache/` (tram) and
`_cache/bus/`.

Run with **Python 3.11** (`py -3.11`; the default `python` on this machine is 3.8 with an old pandas). Order:

| # | Script | Output | Time |
|---|--------|--------|------|
| 0 | edit `ta_config.py` → `DATE` | | |
| 1 | `match_trips.py` | `_cache/fixes,intervals,passages,trips_obs_<date>.parquet` (+ GTFS/fix caches) | ~3 min |
| 2 | `places.py` | `_output/places_<date>.gpkg/.csv`: stand-still places per travel heading | ~2 min |
| 3 | `fetch_signals.py` (once) → `signals.py` | `_cache/signals.json`; `_output/signals_<date>.csv/.gpkg`: stop rate per line/dir/signal | ~3 min |
| 4 | `priority_scenarios.py` | `_output/priority_lines_<date>.csv`, `priority_approaches_<date>.csv` | <1 min |
| 5 | `timetable.py` | `_output/tt_segments/headways/models/delay_profile_<date>.csv` | ~1 min |
| 6 | `report.py` | `_output/tram_report_<date>.html` (standalone page from `report_template.html`) | <1 min |

## Method in one paragraph
Live data carries line + brigade; GTFS `block_short_name` is the brigade. Each fix is projected onto every trip of that
brigade scheduled around that time (on the trip's own shape) and assigned to the trip with the most consistent lateness —
that separates the two directions on a shared street (97 % of fixes, 6,914 / 7,139 trips matched on 24.11.2026).
Intervals between fixes are classified: moving / standing at a platform (−50 m…+25 m) / standing elsewhere / terminus
(first & last 150 m); stand-stills > 8 min are incidents. **Stop rate** at a signal approach (OSM signal nodes ≤ 18 m from
the route, 90 m approach) = share of passing trams that stood still there. Fixed-time signal ≈ red share (40–70 %);
working priority ≈ 5–20 %. Approaches with a platform inside hide the red phase in the dwell → flagged, lower bound.

## Fleet
`ta_config.FLEET`: fleet-number ranges → type, places, length (tramwar.pl / pl.wikipedia, read 26.11.2026). 105N-family
and 123N run as 2-car sets but report one car number → 2 × 97 places. tramwar.pl mixes capacity norms (±15 %).
GTFS `fleet_type` is the *planned* type; actual type comes from the vehicle number.

## Assumptions (only affect step 4 + report)
`LOAD_FACTOR` (50 % peak / 25 % off-peak — not measured), `TARGET_STOP_RATE` 10 % (level of the good Wilanów signals),
`ACCEL_PENALTY_S` 8 s per avoided stop. (Money values - `VALUE_OF_TIME_PLN_H` - are no longer shown anywhere: too speculative.) Passenger-hours scale linearly with the load factor.

## Findings, Tue 24.11.2026 (04:27–23:12)
- 5,050 tram-hours in service: 66 % moving, 24 % at platforms, **9 % (467 h) standing elsewhere**; share 8 % off-peak → 10 % peak.
- Worst places: Rakowiecka × Puławska (N), Grójecka × Banacha (both dirs), Targowa × Cyryla i Metodego, Okopowa × Solidarności,
  Rondo ONZ, Rondo Czterdziestolatka, Pl. Zawiszy, Goworka × Puławska (N), Marszałkowska (Hoża → Pl. Unii).
- One-direction-only junctions: Al. Solidarności (Wola-Ratusz) 95 % vs 1 %, Puławska at Niedźwiedzia/Dworkowa N 91 % vs S 6 %,
  Banacha × Grójecka, Grochowska, Jagiellońska, Marynarska × Postępu.
- Wilanów (Goworka – Miasteczko Wilanów): priority works on most of Sobieskiego / Al. Rzeczypospolitej (2–12 % stop rate);
  bad: Goworka × Puławska northbound (~80 %, 40+ s/tram), Belwederska × Spacerowa/Gagarina (55–60 % both ways),
  Św. Bonifacego (43–58 %), Witosa (20–25 %).
- Scenario (all signals → 10 %): 192 tram-h/day, ~13.6k passenger-h/day, 13.8 trams of peak cycle time
  (≈ 1 each on lines 17, 1, 16, 9; 3–4 whole brigades). Many lines already run 1–7 min/round trip behind the timetable in the peak.
- Timetable too tight: Dworkowa → Goworka (4, 10, 18: 2 min planned, 4.3 real), Muranowska → Muranów (15, 18: 1 → 3 min).
- Mean excess waiting time from irregular headways +0.4 min; worst 19, 23, 20.
- Tram model barely matters for dwell (all within ~2 s of the stop median). 232 of 1,825 trips planned for 105N sets ran with low-floor trams.

Report: https://claude.ai/artifact/Wrj38hkTvnX8opgUAxGT7w (private artifact) — standalone copy `_output/tram_report_<date>.html`.

## Part 2 — junction movements, corridors, animated map (`network.py` → `corridors.py` → `report_corridors.py`)
| # | Script | Output | Time |
|---|--------|--------|------|
| 7a | `network.py` | `_cache/net_samples_<date>.parquet`: every shape every 10 m with the OSM street it runs on (±120 m mode) | ~10 s |
| 7a½ | `near_side.py` | `_output/nearside_<date>.csv`, `_cache/nearside_runs_<date>.parquet`: signal wait hidden in near-side platform dwell (Part 2b) | ~1 min |
| 7b | `corridors.py` | `_output/corridors_<date>.json`, `movements_<date>.csv`, `corridors_<date>.csv`, `slow_<date>.csv` | ~1 min |
| 7c | `report_corridors.py` | `_output/tram_corridors_<date>.html` (from `report_corridors_template.html`) | <1 s |

- **Movements**: OSM signals ≤ 18 m from tram tracks, DBSCAN 45 m → 505 junctions. Entry/exit arm = street + compass 100 m before/after.
  A line stand-still is charged to the first junction downstream within 120 m (no double counting). 410 of 467 line-standing h fall there.
- **Corridors**: streets with > 600 tram-km/day, parts ≥ 1.2 km; 0 = end nearer PKiN; speed in 50 m bins, hour × 100 m grid.
  Peak capacity = busiest 50 m section, distinct trams 07–09 ÷ 2 × places.
- **Slow stretches**: 40 m directional cells, p85 moving speed < 25 km/h, > 70 m from stops; lost time vs 35 km/h.
- **Map**: 80 m directional cells × 30 min, speed without platform dwell; arrows = top 60 movements.

- **Complexes** (`COMPLEXES` in corridors.py): signal groups the 45 m clustering splits but trams cross as one junction are merged
  explicitly — Puławska × Rakowiecka × Goworka, Dw. Wileński (Targowa × Al. Solidarności), Rondo Radosława (4 groups). Checked all
  top-40 junctions for neighbours < 200 m; the rest are minor pedestrian crossings or mid-block signals (Marszałkowska) — not merged.

Findings: costliest junction Puławska × Rakowiecka × Goworka (~1,590 passenger-h/day); worst relation there Puławska straight
northbound: 93 % of trams stop, 98 s each (Goworka → Puławska N: 41 s). Then Grójecka × Banacha, Dw. Wileński, Rondo Kercelak
(all movements 76–95 % stop). Worst single movement elsewhere: Rakowiecka (W) → Al. Niepodległości (N) 97 % stop, 89 s/tram. Corridors: Światowida 24–25 km/h, Sobieskiego 21–23,
Puławska 15–16, Grójecka 14–15, Targowa 12 (slowest). Puławska's slow spots are the same all day (signals, not traffic).
Report: https://claude.ai/artifact/9zjp4u1NUADTCoFtG8784f (private) — standalone `_output/tram_corridors_<date>.html`.

## Part 2b — near-side stops: red time hidden in the platform dwell (`near_side.py`)
Run **after `network.py`, before `corridors.py`** (`py -3.11 near_side.py`, ~1 min) → `_output/nearside_<date>.csv`,
`_cache/nearside_runs_<date>.parquet`. `corridors.py` then adds the estimate to each junction movement
(`ta_config.NEARSIDE_IN_JUNCTIONS = True`; set False for line-only figures). Junction building now lives in
`corridors.build_junctions()` (shared by both scripts); clusters are `kind = junction` (road signal / tram level crossing
+ two named roads) or `crossing` (pedestrian lights — ignored here, they usually give trams priority).

- **Near-side stop** = road junction's first signal node −5…60 m after the stop point. **Comparison stops** = no signal node
  of any kind within 100 m after the stop. Baseline = comparison post of the same stop group (`stop_id[:4]`) when it has
  ≥ 60 dwells, else the comparison stops of the same busyness quartile; peak / off-peak separately.
- Indicators look at the upper part of the dwell distribution, not the mean: `held_share` = trams standing longer than the
  baseline p85 (≈ 15 % if the light does nothing), stop p75/p85 vs baseline p75/p85. `hidden_s` = winsorised mean dwell
  (each stop capped at its own p90 → rushing passengers / mishaps count at most as a long red) minus the baseline's.
  `hidden_s_low` = conservative variant giving busyness-band stops at least hub-level boarding (18.5 s).
- **Signal lock**: peak departures and arrivals mod a 60–150 s cycle (Rayleigh n·R²); lock = departure bunching minus
  arrival bunching at the departures' best cycle (raw departure bunching is inflated by upstream lights and regular
  headways). Threshold = 95th pct at comparison stops (2.8). Supporting evidence only — actuated signals don't lock.
- **Validation map**: `py -3.11 nearside_map.py` → `_output/nearside_map_<date>.html` (Leaflet; Esri street / grey / satellite or OSM background, switcher bottom-left): every stop post
  coloured near-side / comparison / other / terminus via the same `near_side.classify()`, line to the junction's first signal,
  popups with dwell stats. 24.11: 221 near, 141 comparison, 190 other, 78 terminus posts.
- Junction cards: "Czeka" includes the platform wait (marked *); "Staje" stays the line-only stop rate.

Findings 24.11.2026: 218 near-side stops; **300–322 tram-h/day** (≈ 22.7k passenger-h) of platform dwell is signal wait;
median held share 44 %, 56 % of stops locked to a cycle (mostly 110–120 s). Junction total rises 410 → 731 tram-h/day.
New top of the ranking: Rondo Dmowskiego (Centrum, +61 s/tram northbound), Rondo Czterdziestolatka (Dw. Centralny),
Al. Solidarności × Al. Jana Pawła II (Kino Femina, +50…67 s, held 91–99 %); Wawelska × Grójecka enters at #8
(Wawelska stop +47 / +38 s). Paired examples: Dw. Centralny 30 s median at the far-side post vs 75 s at the near-side one;
Rondo Radosława 20 s vs 40 s.

## Part 3 — Polish PNG set for sharing (`pngs.py`)
`py -3.11 pngs.py` (~15 s, after `corridors.py`) → `_output/tram/png/`: 01 map of the worst junction movements, 02 junction ranking
(passenger-h/day, s per passenger, per year; no money values), 03 one card per top-16 junction (zoomed diagram over OSM streets +
movement table), 04 corridor ranking (min/km split), 05 speed strips per corridor from the city-centre end, 06 hour × distance
grids (Puławska, Grójecka, Targowa, Al. Solidarności, Marszałkowska, Sobieskiego, Światowida), 07 morning-peak speed map,
08 capacity vs speed, 09 near-side stops (dwell vs comparison, signal wait per tram; grey = ESTIMATED normal dwell: solid =
neighbouring post of the same stop without lights, hatched = similarly busy stops without lights; zero axis drawn). Graded colours use a yellow → orange → pink → red → burgundy ramp (red = worse); fonts Montserrat + Inter.
Yearly figures = day × 250 working days (assumption, like the load factor).
- 01 is zoomed to the ten costliest junctions; teal arrows A–D = smoothest busy movements through *road* junctions
  (`corridors.py` → `best_arrows`: ≥ `BEST_MIN_TRAMS` 250 trams/day, least waiting, one per junction; pedestrian
  crossings excluded). Best on 24.11: Grójecka × Niemcewicza (617 trams, 0 % stop), Słomińskiego × Zakroczymska, Obozowa.
- 08 colour/size = time **at the lights** (line stand-stills charged to a junction + near-side platform wait; corridor
  fields `min_km_signal`, `pax_h_signal`), not all standing outside stops. Crowded big dots are numbered with a key.
- Display names: `pngs.NAMES` (e.g. "Rondo Dmowskiego (Centrum)", "Rondo Czterdziestolatka (Dworzec Centralny)",
  "Plac Unii Lubelskiej") — used in headers, lists and card file names.
- If a PNG is open in a viewer, Windows locks it (Errno 22): render to a temp folder (`pngs.OUT = Path(...)`) and copy.

## Part 4 — slow running + Garmin-style speed profiles (`slow_running.py`)
`py -3.11 slow_running.py` (~25 s, after `corridors.py`) → `_output/slow_running_<date>.csv`, `_cache/slowrun_bins_<date>.parquet`,
`_output/tram/png/10_wolna_jazda.png` (map + top-15 ranking), `_output/tram/png/11_profil_*.png` (speed vs distance profiles).

- **Ideal run** per shape (10 m bins): stops only at platforms (perfect signal priority), ≤ `IDEAL_VMAX_KMH` 50, accel/brake
  `IDEAL_ACC/DEC` 1.0 m/s², curves ≤ √(`IDEAL_LAT` 0.6 × radius) from the shape's heading change over 80 m (±40 m;
  over 40 m GTFS-shape wiggles off the track - up to 12 m before Metro Ratusz Arsenał - read as R≈130 m curves; checked
  against OSM track radii, the remaining dips there are the real S-bend at Pl. Bankowy, R≈110-240 m). Profiles of long
  sections are drawn wider (width ∝ length above 4.5 km). All ASSUMPTIONS
  in `ta_config.py`. (0.8 m/s² made the stop zones come out faster than ideal → real trams brake/accelerate ≥ 1 m/s².)
  **Switches / track crossings ("rozjazdy", "krzyżaki")**: hard limit 15 km/h from 3 m before to 30 m after (rule from a tram
  professional; `switches.py` SW_*). Sources: OSM nodes `railway=switch|railway_crossing` on `railway=tram` ways
  (`fetch_switches.py` → `_cache/switches.json`, 1,027 nodes) + branch/crossing points of the OSM tram tracks in
  `D:\QGIS\osm_basemap\warsaw
ailways.gpkg` with no tagged node within 15 m (OSM tagging covers only ~77 %; every such point has
  ≥ 3 track arms within 12 m, i.e. real). Assigned to a shape within 4 m and ≤ 1 m farther than the nearest shape (other
  direction's track is ~3.5 m away). On routes: 358 tagged switches, 209 crossings, 197 untagged switches. Tagged crossings need ≥ 4 tram-track arms at the node (10 crosswalks mis-tagged as railway_crossing dropped). Field-checked removals: `switches.EXCLUDE` (Muzeum Narodowe switch, gone). Check them on
  `py -3.11 switches.py` → `_output/switches_map_<date>.html`. Real moving speed in the zones: median 17.6 km/h vs 32 elsewhere
  (10 s GPS blends the 33 m zone with its surroundings) — consistent with the limit.
- **Real run**: every GPS interval's time spread over the bins it covers, pooled over all trips of the shape → per bin and tram:
  moving time (pooled pace — robust to GPS jitter; single-run 25 m speeds spike to 70+ km/h), platform dwell, standing elsewhere.
- Gap to ideal = dwell + standing elsewhere + moving excess; moving excess = **slow running** outside ±`STOP_ZONE_M` 100 m of a
  platform, "braking / pulling away" inside (10 s GPS smears part of the dwell into moving there, so it is not ranked).
- **Ranking**: slow-running bins pooled on 20 m directional cells; slow cell = moving speed < 80 % of ideal and ≥ 0.3 s/tram;
  neighbours → stretches ≥ 60 m. Cause hint: signal node ≤ 80 m ahead = "przed światłami" (crawl to a red / queue — partly also
  stand-still smeared by 10 s GPS), switch zone = "rozjazdy" (slower than even 15 km/h; none in the top list), curve-limited ideal = "łuk", else "prosty
  odcinek" (restriction, track, traffic).
- **Profiles** (`SECTIONS` + the 4 worst stretches): x = distance (stops/dips stay at the same place for every run, so many runs
  overlay; on a time axis each run would be stretched differently). Top: grey single runs, black = average run incl. stops,
  pink = average moving speed, dashed teal = ideal. Bottom: cumulative loss vs ideal split dwell / stop zones / lights / slow
  running — a steep rise = where time goes; the end values add up to real − ideal. Standing at lights is time, not distance:
  the black line includes it (speed = 10 m / all time spent there) and "stoi N s" labels mark where it piles up (≥ 3 s/tram).
  Blue bands = switch zones (15 km/h), ▲ switch, ✕ crossing.
  Red time at near-side platforms is moved from "dwell" to lights as a SHARE: hidden_s / (baseline + hidden_s) from
  near_side.py × the profile's platform time (10 s GPS pooling sees only ~60-75 % of the per-stop dwell near_side.py
  measures, so subtracting the baseline in seconds hid most of the wait, e.g. Centrum W 3 s instead of ~25 s).
  Each section includes the full dwell at its first and last stop (±60 m), e.g. Dw. Centralny W at the end of line 7's.
  Previously:
  "czeka N s" labels = track standing + platform red, merged within 150 m. Bottom panel = **stop-to-stop bars** (section =
  just after one stop → just after the next, incl. its dwell): normal dwell (grey) + braking/pulling away + waiting for green +
  slow running, "+N s" = avoidable loss. Sections are anchored AT stops: a bar = dwell + red light right after the stop +
  run to the next stop (so e.g. the 46 s wait at Sobieskiego counts for Sobieskiego → Oś Królewska, not the section before).
  (Replaced the cumulative area chart, which hid where the time went.)
  All figures are means per tram (trams that got a green count as 0). Termini excluded in the profiles: first/last
  `TERMINUS_M`, extended to 250 m past the last platform with the start terminus name (2-platform loops such as Banacha)
  and from 150 m before the first platform with the end terminus name. Labels use a halo, no boxes.
  Sections also include Goworka ↔ Miasteczko Wilanów (line 16; 14 shares it) as a "good route" reference: 19:03 vs 13:10 ideal,
  2:40 of it waiting for green (Sobieskiego 41 s).
- **Switch direction**: some GTFS shapes are one line for both directions (Grójecka: 0.0 m apart), so `switches._own_track()`
  checks on which side the paired parallel OSM track lies (right-hand running): track on the left = this direction's switch,
  on the right = opposite track, dropped. E.g. the Pl. Narutowicza – Wawelska switch now counts northbound only.

Findings 24.11.2026: slow running outside stop zones ≈ 295 tram-h/day (425 before the switch limit; the difference sat in
junction throats), vs standing at lights/queues 415 h. Top of the ranking unchanged: Dywizjonu 303, Al. Jerozolimskie overpass,
Most Gdański.
Worst: Puławska S at Rakowiecka (18 km/h, 38 s/tram), **Dywizjonu 303 W Koło → Marynin** (800 m at 22 km/h on a straight,
71 s/tram — looks like a restriction), Pułkowa / Al. Wittek (lines 2 6 17), Targowa at Dw. Wileński, **Most Gdański both ways at
20 km/h** (restriction), **Al. Jerozolimskie W: overpass west of the Most Poniatowskiego stop** (500 m at 28 km/h, −29 s/tram on
line 7; the bridge itself is fast, ~45 km/h). Line 7 Rondo Waszyngtona → Dw. Centralny: 9:29 real vs 6:17 ideal (5:46 before
the switch limit).

## Part 5 — buses: corridors, congestion by hour, bus-lane candidates (`TA_MODE=bus`)
Same matching as the trams, separate files: `ta_config.MODE` comes from the environment variable `TA_MODE` (default
`tram`); bus runs use `_cache/bus/`, `_output/bus/` and `_output/bus/png/` (tram PNGs live in `_output/tram/png/`).
Bash: `TA_MODE=bus py -3.11 <script>`; PowerShell: `$env:TA_MODE='bus'; py -3.11 <script>`.

| # | Script | Output | Time |
|---|--------|--------|------|
| B1 | `match_trips.py` | `_cache/bus/*.parquet` (6.9 M fixes, 1,715 buses; buses may be up to 45 min late - `LATE_S`, trams 25) | ~12 min |
| B2 | `network.py` | `_cache/bus/net_samples_<date>.parquet` | ~5 min |
| B3 | `bus_corridors.py` | `_output/bus/corridors_<date>.json/.csv`, `bus_lane_candidates_<date>.csv` | ~2 min |
| B4 | `bus_pngs.py` | `_output/bus/png/`: 04, 05, 06 (14 most congested), 12 maps, 13 candidates | ~1 min |
| B5 | `bus_anim.py --view centre\|mid\|city` | `_output/bus/anim/autobusy_korki_<date>_<view>.mp4` (4:5; `--stills 8:00,17:00` for test PNGs) | ~8–10 min |

- **Bus size** (places) from the PLANNED GTFS `fleet_type` (`G-np18m` 150, `H-el18m` 135, `M-np12m` 95, `L-el12m` 85,
  `K-np8-10m` 55; `ta_config.BUS_PLACES`, assumption). Planned type = actual on every trip on 24.11 (crosstab diagonal).
- **Corridors are line-agnostic** (a bus lane belongs to a street): buses/day per 50 m cell of a named street *per travel
  direction* (4 heading sectors) ≥ 250 (= `CORR_MIN_BUSES` / 2); per-direction because on dual carriageways the two
  directions fall in different cells (a both-way threshold dropped Puławska, Górczewska, Żwirki i Wigury...). Parts
  ≥ 1.2 km (DBSCAN 60 m). Reference = longest shape run along the part, bridging ≤ 200 m gaps (`REF_GAP`), **cut at the
  point farthest from its start** — otherwise a line running out and back along a street (terminus loop) folded the
  reference onto itself (Al. Jerozolimskie came out as a 5 km loop, one direction only). Streets in several parts are
  named "Street: first stop – last stop". 57 corridors, ~122 km of street on 24.11.
- **Congestion** = time WITHOUT platform dwell (a lane does not shorten boarding). Free flow per 100 m bin & direction
  = mean pace of the 2nd–4th fastest hours (hour-bins with ≥ 300 s observed). Lost time = Σ (dt − dm × free-flow pace)
  per (bin, hour), clipped at 0 → bus-h/day. Map cells: same on 80 m directional cells.
- **Existing bus lanes**: `bus_lanes/_output/bus_lane_need.gpkg` layer `bus_dir`, `bus_lane = 1` (OSM-only lanes, geometry
  oriented in travel direction), matched to bus samples within 20 m and ±40°. Refresh the bus-lane pipeline first if OSM changed.
- **Candidates**: 100 m bins with peak (7–9, 15–18) pace ≥ 30 s/km slower than free flow (3-bin smoothing), runs ≥ 300 m.
- Hour grids (06) show speed without dwell; a blue band under the grid = existing bus lane.
- **Animation** (`bus_anim.py`): every non-dwell GPS interval (<= 90 km/h) is spread over the 10 m network samples
  it covers (its own shape; 34 M pieces) -> per 80 m directional cell and minute: distance, time, bus passages
  (interval midpoints alone left most cells empty). Cells with >= 40 buses/day are pooled with their neighbours along
  the routes (~240 m, sparse adjacency W). Free flow = 2nd-4th fastest hours of the POOLED stretch among hours with
  >= 2 buses (pooled average, `REF_MIN_BUSES`) -> all 35.8k cells drawn. (A bus-metres threshold dropped every other
  cell on 4-buses/h streets - Kinowa, Rydygiera - because metres depend on how a route crosses the 80 m grid.)
  Cells a route passes twice (loops, 861) are drawn along the longest contiguous run only (was: the whole loop as one
  cell, e.g. near Zamienie). Background = OSM roads hierarchy 1-5 (motorway ... tertiary), not the bus shapes. Frame every 1 min, 5:00-23:00 at 30 fps (1,081 frames,
  36 s). **Time smoothing (7.12)**: Gaussian weights centred on the clock (sigma 15 min, +-45 min, ~1 h) instead of a
  hard trailing 30-min window — a bus fades in/out of a stretch's average instead of flipping it at a window edge, and
  the 8:00 peak shows at 8:00 (a trailing 1 h window would lag 30 min). A colour is measured with >= 3 smoothed
  buses/hour (`MIN_BUSES_H`); below that the last measured colour is HELD up to 60 min (`HOLD_MIN`), then grey.
  Flicker per minute, old -> new: mean colour change 0.94 -> 0.29 pp, jumps > 5 pp 5.4 % -> 0.1 % of stretches,
  grey<->colour switches 1.7 % -> 0.1 %; coloured share 71 -> 79 %. Trade-off: 10-15 min incidents get spread over ~1 h. Colour = speed / free-flow speed, continuous ramp 20-100 %, deep violet -> purple ->
  magenta -> red -> orange -> yellow on a grey background (lightness rises monotonically, L* 11 -> 90, also under
  protan/deutan/tritan simulation - colour-blind safe). Width (pt) = 0.25 + 0.085 * (buses/hour)^0.9 (cap 300;
  city view x0.7): near-proportional, so trunks visibly swell in the peaks. Directions offset 14 m.
  Bottom strip = city-wide buses "standing in traffic" = SIGNED sum of excess s per minute / 60 (clipping per
  cell-minute summed noise: ~2x too high). 24.11: ~330 at 8:00 and 16:30, ~90 at noon.
  **Gaps fixed 6.12** (Okopowa, Al. Solidarnosci/W-Z bridge were missing): (1) free flow per 80 m cell needed
  >= 60 s per hour -> half the cells on moderately busy streets failed, faster ones more often; now pooled + metres;
  (2) colour needed >= 4 buses / window -> hid 4-6 buses/h streets; now 2; (3) `dm < 300 m` dropped 11 % of the
  distance driven (normal 30-50 km/h with 20-40 s between fixes) -> replaced by `kmh <= 90`, also in
  bus_corridors.py (charts: candidates 92 -> 96, without lane 277 -> 303 bus-h/day, top 5 unchanged).
  **Closures (7.12)**: scheduled passages per cell & minute from GTFS (every trip, timetable interpolated along its
  shape); closed = >= 4 buses/h scheduled, < 20 % of them matched AND < 20 % as distinct vehicles in the RAW GPS of
  the 80 m square, >= 30 min, >= 60 % of pooled neighbours agree, network-wide flags > 5 % = feed gap. Drawn as a
  solid pale-grey line ("brak autobusów mimo rozkładu"), logged to `_output/bus/closures_<date>.csv`. Without the raw-GPS test it
  flagged 44 "closures", mostly peak-hour streets where buses WERE there but unmatched (> 25 min late). 24.11: one
  event - Al. Ujazdowskie + Belwederska both ways 11:56-14:09 (~3 km); buses queue at its northern end.
  The Trasa W-Z tunnel has no GPS (stays grey).
  **Memory (7.12)**: a render was killed by the OS for low RAM. Now: intervals are expanded in chunks of whole trips
  straight into the final tables (34.8 M pieces never in RAM at once); frames / closures are computed in blocks of
  cells; chunk and block sizes = `TA_MEM_SHARE` (default 0.4) of the RAM free at that moment, re-checked before each
  one (more free RAM -> bigger chunks). Pooled tables replace the raw ones, float32 throughout, frame arrays float16,
  raw-GPS presence kept per 80 m square. Peak: 5.4 GB with 10 GB free (1 chunk), 2.3 GB with TA_MEM_SHARE=0.05
  (7 chunks) - identical output, same ~1 min prep. Each run prints its peak. **Al. Ujazdowskie 12:00-14:00 on 24.11: no raw GPS at all** while the
  timetable ran normally and the city-wide feed was fine; lines 116/180/503 drove a few hundred m west -> closure +
  detour (KPRM). Fixes > 40 m off the scheduled shape are unmatched, so detours show as the street going empty, and
  their extra time is not counted. Drawing detours would need map-matching to OSM roads instead of GTFS shapes. MP4s are git-ignored (~26 MB each); `FFMPEG` as in live/animate_live.py.
- `corridors.short()` no longer drops "Prymasa" (was "Al. Tysiąclecia"); tram outputs pick it up on the next tram run.

Matching window 7.12: buses up to 45 min late (was 25): matched fixes 89 -> 91 %, trips >= 80 % covered 24,569 -> 24,965;
only 0.09 % of fixes sit at 40-45 min (no wrong-trip pile-up). The 25 min cap had dropped the worst-delayed buses at
peak hotspots (Krakowska, Wolczynska, Grojecka) - their delay was missing from the congestion figures.

Findings 24.11.2026: 95 candidate stretches, 80 of them (45.1 km, 315 bus-h/day) without a bus lane. Top:
**Al. Prymasa Tysiąclecia southbound Metro Młynów → Armatnia** (25 bus-h/day; Modlińska NW Żerań FSO → Ekspresowa
entered the top 6 at 10.8 bus-h/day once late buses were kept; queue before Wolska / Kasprzaka at 2–6 km/h 7–10 and 15–18, 25–45 km/h off-peak — check a second
day for roadworks), Al. Armii Ludowej W (has a lane, still 18 → 10 km/h), Al. Jerozolimskie W Muzeum Narodowe →
Pl. Starynkiewicza (lane on most of it), Żwirki i Wigury S, Bitwy Warszawskiej 1920 r. SE, Targowa NW, Światowida.
Known gaps: one weekday only; northbound Al. Prymasa Tysiąclecia mid-section runs on a differently named OSM way (no data there).

## Part 6 — congestion animation (`bus_anim.py`) and how to do the same for trams

**Run (buses):** `TA_MODE=bus [TA_THEME=dark] py -3.11 bus_anim.py --view centre|mid|city [--stills 8:00,12:30]` (dark = near-black, jams glow, files `*_dark`; the version posted by MJN) (mid = centre extended north to Most Grota, 12.9 x 10.1 km)
**Look of the grey theme (8.-9.12.2026, current):**
- Background `TA_BG=none|parks|parks+bld` (default `parks+bld`, both themes): forests, parks, grass, meadow, cemeteries,
  allotments + buildings from `D:\QGIS\osm_basemap\warsaw`, one shade off the background (grey #c2cbb9 / #c9c8c3,
  dark #121c16 / #18191f). Drawn ONCE into an image (`basemap_layers`; ~34k green + ~49k building polygons in the mid
  view would slow every frame) via a black-on-white mask -> alpha (a transparent canvas gave white edge halos on dark).
- Palette `TA_PAL` (`PALETTES`, default `spotlight-glow` (chosen 9.12); `now` = the old grey look, kept for reference):
  `spotlight` ramp - colour only where it hurts: free flow light warm #f1ebe6, slowdowns rose -> red -> near-black;
  lightness monotonic (checked under deutan/protan/tritan simulation and greyscale); stops keep 80-100 % calm and
  start red at ~60 %. Background #cfcec9; unserved OSM roads graded (#e4e2dc motorway ... #d6d5d0 tertiary), all a hair
  darker than the palest bus colour; closures mid-grey #8e8e89; 0.2 pt WHITE edge under every bus line (`casing`,
  `casing_w`, LineCollection `lco`, also on the legend's width key).
- **Edge variants** (9.12, compare at 8:00): `spotlight-outline` (white edge 0.3 pt clearly outside, lines >= 0.7 pt via
  `min_lw` so the rim can't swallow ~1 px lines), `spotlight-glow` (no white edge; thin glow in the line's own colour
  lightened, `halo_tint` 0.5), `spotlight-shade` (no white edge; thin shade in the line's own colour, semi-transparent).
  `halo_layers` = (alpha, width x line, + pt) outer/inner ring; the light-theme halo uses each line's EXACT colour (not
  route-averaged). Halo is drawn UNDER line and edge, so it only shows outwards. Dropped: wide halo mixed into the grey
  (dirty), white-pushed glow, edge tinted in the line colour (lines blended into each other).
- Thinnest lines thicker: `LW_0` 0.25 -> 0.45 pt, no-data 0.3 -> 0.45.
- Glow rings grow with the line (`halo_layers` x1.45 / x1.2 + 0.8 / 0.35 pt; a fixed +1.6 pt was 3x a side street
  and a hairline on trunks). No bus for an hour (after the 60 min hold) = thin line in the FREE-FLOW colour, not grey
  (`nodata` #f1ebe6) - no grey/colour flicker on quiet streets in the morning and evening.
- **Other days (9.12):** `TA_DATE=YYYYMMDD` (default 20261124) for every script; GTFS services of the day come from
  `calendar_dates.txt` (9.12 runs under service "2026-12-02:PcS" - the old service-id prefix test found no trips).
  `TA_T1=HH:MM` ends the animation early for a day still being collected (9.12: data snapshot at midday). Subtitle
  and footer show the date from `ta_config.day_label()` ("cała doba w 36 sekund" dropped: not 24 h, and the
  length is visible anyway); file names carry the date. Older outputs: `_output/bus/anim/archive_20261209/`.
  For a new day: `TA_MODE=bus TA_DATE=... ` match_trips -> network -> bus_corridors -> bus_anim.
  **Planned closures** (`planned_closures`): cells with >= 4 scheduled buses/h on a typical weekday (`TA_REF`,
  default 20261124) and none in today's timetable, kept as runs >= 300 m along the reference shapes (shorter = shape
  geometry noise), drawn exactly like an unplanned closure (scheduled but no buses: same grey #8e8e89, same width)
  under ONE legend entry "wyjątkowo brak autobusów (zamknięcie, objazd)" (two greys + two legend rows - dashed, then
  lighter grey - were too much). 9.12: Krakowskie Przedmieście (116/503 via pl. Piłsudskiego).
  The raw-fix extract `_cache/{mode}_fixes_{date}.parquet` is rebuilt when the collector's CSV has grown (size kept in
  a `.src` sidecar; mtime is useless while collect.py holds the file open) - on 9.12 the midday extract was silently
  reused for a 19:30 render, so nothing measured after 12:15 appeared.
  **Parallel video** (10.12, default): `bus_anim.py --view mid` - a `--part prep` child computes the frame state
  once (~5 GB peak, then exits) into `_cache/bus/anim_state_<date>_<T1 min>.pkl` (~0.4 GB, reused while newer than the
  intervals cache and the script); the frames are cut into 20 blocks, one worker each (`--part K/20`), started
  dynamically: only when free RAM minus what running workers will still grow to covers the largest observed
  worker peak + 4 GB, max cpu-2 at once, 10 s apart; free RAM < 2.5 GB -> newest worker killed, block requeued
  (1.5 / 0.8 GB let the Claude Code low-memory guard kill the run). Resumes: blocks whose log says "wrote" are skipped.
  Parts joined by ffmpeg concat without re-encoding. `--workers N` caps it, `--workers 1` = old single process. Single process: ~45 min for 5-23 h. First
  try kept the data in the parent while 6 workers loaded it -> killed for low memory.
  A partial day scales `MIN_TRIPS_DAY` (40 buses/day per cell) to the hours covered (9.12 5-12 h: 16) - with 40 the
  midday snapshot kept 15k of ~36k cells and whole streets (default lines included) vanished.
- **Default network from the timetable (9.12):** `network.py` (bus mode) samples EVERY scheduled shape of the day, and
  `bus_anim.prepare` keeps a cell when enough buses are SCHEDULED through it (first departure T0..T1) or observed;
  every kept cell is drawn (no free-flow reference = default colour). Before, a cell needed observed buses AND a
  reference, so a street whose buses failed to match vanished (Okopowa 9.12). GPS only colours the network; no-shows
  are greyed by the closure detection. `ta_common.gtfs_dir()` picks the newest feed whose calendar_dates covers
  DATE: 9.12 with the 24.11 feed had stale brigades (line 180: 15 of 68 trips matched; fresh feed: 68/68, 91 % of
  fixes). Download a fresh feed (`core/gtfs_downloader.py`) for every new day.
- **Every track drawn (9.12):** `cell_paths` drew a cell along ONE shape (the busiest); where that shape only clipped
  the 80 m square's corner while a quieter line ran straight through it, the quieter line had a gap (103 at
  Ostroroga drawn along 106/136, 157 at Muranowska along 116). Now every distinct track of the cell's shapes is a
  polyline of its own (duplicates = start, middle and end within 12 m of a kept track are dropped): 40,964 tracks for
  38,752 cells; `idx` maps each polyline to its cell. Trunk lines 10 % thicker: `LW_K` 0.06 -> 0.066.
  Then "teeth" at junctions (Esperanto): turning arcs / corner clips of 1-3 samples got their own offset stub, and
  night-line shapes with no bus in the window drew chords (Rondo ONZ). Now only shapes with buses in the window count
  (observed runs, else scheduled T0..T1), the main track = busiest shape, extras only when >= 40 m through the cell
  (`extra_min` 4) and not within 12 m of a kept track (`dup_m`; 25 m changed nothing). Rondo ONZ keeps a chord: the
  shapes of 106/174/178 really cross the roundabout 15-22 m from its centre. 39,908 tracks for 38,752 cells.
  Sharp turns (174's U-turn at Rondo ONZ): the +-1 joining sample is added only when it heads the same way (<= 45 deg;
  a sample already on the next leg, offset 14 m to ITS right, poked out), and a short piece (< 40 m) that is only a
  section of a turn (the shape heads another way before AND after it) is not drawn: 671 cells lose their stub.
- **Timetable threshold + white widths (9.12):** the default network keeps a cell when >= 1 bus/hour is SCHEDULED on
  average over the window (`SCHED_MIN_H`; 7 trips for 5-12:15, 18 for a full day) - with the 40/day GPS threshold a
  2/h line (160 on Al. Jana Pawla II between Rondo ONZ and Kino Femina, 15 / 14 trips) vanished where it runs alone.
  53,910 cells (was ~39k). The observed threshold (`MIN_TRIPS_DAY`) still decides nothing about drawing. White
  (no-data) lines are drawn at the width of their SCHEDULED buses/hour (`SCHH` from `all_frames`), not 0.45 pt, so the
  network shows its structure from the first frame.
- Clock in fixed character slots (`fixed_clock`, 9.12): right-aligned proportional digits changed width every minute and the
  hours jumped; now each character is centred in a cell as wide as the widest digit (tabular figures by hand).
- Compare in one run: `--stills 8:00,17:00 --pals spotlight,spotlight-halo [--bgs none,parks,parks+bld]` ->
  `still_<view>[_dark]_<palette>[_bg-<variant>]_HHMM.png` (`apply_palette` recolours everything and clears the previous
  palette's settings first).
- Tried and dropped (8.-9.12): old violet -> yellow ramp (pale yellow free flow = brightest thing on the map, eye goes
  to empty streets); `hot` amber -> slate (grey mud at 85-95 %, free flow darker than 85 %); `ember` burgundy -> sand
  (good, but less sharp); `lava`, `rocket`, `plum`, `inferno`, `ice`; a DARK casing (every line a heavy "tube"); a red
  "heat haze" around jams and fading quiet streets by bus volume (a jam on a quiet street faded too); brighter bg #dfded9
  (pale lines dissolved).
- Dark theme (`TA_THEME=dark`) keeps its own glow ramp (`now` palette): the glow is its "edge" - jams emit light - and a
  white rim on near-black would look like neon and fight it.
(PowerShell: `$env:TA_MODE='bus'`). Needs `match_trips.py` + `network.py` in bus mode. ~1 min prep + ~8–10 min render
per view → `_output/bus/anim/autobusy_korki_<date>_<view>.mp4` (git-ignored) and `still_<date>_<view>_HHMM.png`. Optional
`TA_MEM_SHARE` (default 0.4 of free RAM). Method, parameters and every fix so far: Part 5, "Animation".

What a frame shows (final state 7.12.2026):
- 80 m directional cells along the real routes (right-hand offset 14 m), pooled with route neighbours (~240 m)
- colour = speed without platform dwell / the stretch's free flow (2nd–4th fastest hours with ≥ 2 vehicles/h),
  continuous violet → yellow ramp on grey (colour-blind safe), Gaussian smoothing σ 15 min centred on the clock,
  colour held ≤ 60 min between vehicles; width = vehicles/hour (near-proportional)
- closures (timetable vs matched vs raw GPS, Part 5) drawn as a **solid pale-grey** line (`CLOSED_COL #ecece8`,
  lighter than the background = "switched off"); legend "brak autobusów mimo rozkładu (zamknięcie, objazd)"
- background: OSM roads hierarchy 1–5; bottom strip: city-wide vehicles "standing in traffic" (signed excess / 60)

## Part 7 — tram animation: time lost along every street (`tram_anim.py`, 7–8.12.2026)
**Run:** `py -3.11 tram_anim.py --view centre|mid|city [--group marszalkowska|jerozolimskie|jp2|solidarnosci] [--stills 8:00,12:30]` (tram mode = TA_MODE unset). Needs
`match_trips.py`, `network.py`, `near_side.py`, `slow_running.py` (its `slowrun_bins_` cache). ~30 s prep, ~5–10 min
render → `_output/tram/anim/tramwaje_<view>.mp4` (git-ignored), stills `tram_still_<view>_HHMM.png`.
Shares `pool_matrix()`, `cell_paths()`, `draw_roads()`, smoothing constants and the frame layout with `bus_anim.py`.
**Spotlight look (10.12):** `STYLES["spot"]` (default; `--styles now,spot` renders both as stills): band width from the
TOTAL loss through a soft knee w = 0.28 * (v - 3 (1 - exp(-v/3))) pt, cap 14 (2 s/100 m: 0.6 -> 0.15 pt; 10: 3.0 -> 2.0;
40: 12 -> 10.4), split red/blue in proportion - everyday losses fade, real problems keep their rank but bulge less;
white 0.9 pt track centreline on top, bands start at its edge. Files carry the date: `tramwaje_<date>_<view>.mp4`,
`tram_still_<date>_<view>[_style]_HHMM.png`. 9.12: 97 % of fixes matched, 6,868 / 7,160 trips observed.
Same light look as the bus map: `bus_anim._SPOT` background / graded roads / water + parks and buildings
(`basemap_layers`, rasterised once); white track 1.0 pt. `--view city` is fitted to the WHOLE tram network + 300 m
(min/max; the old 1-99 percentile cut line ends off). ~2.2 GB RAM per render: two views at a time with ~9 GB free.
**Layout (10.12):** compact header (title 20 pt left; clock + date stacked right), map full width x 79 % of the height
(`MAP_AX`; was 0.96 x 0.592 - Warsaw is vertical: same width, ~1 km more north and south in centre), explanation +
keys in a box ON the map, placed automatically in the corner covering the fewest track points (a covered label counts
1000; 9.12: centre bottom-left, mid / city top-right); slim timeline. Text: "Sekundy straty na 100 m, na każdy tramwaj
- wobec idealnego przejazdu: 50 km/h z uwzględnieniem łuków, rozjazdów i hamowania na przystankach"; viaduct label
without "Muzeum Narodowe - Most Poniatowskiego". City view: no place labels. Legend box flush in its corner (square);
streets one step greyer than the bus map (`TRAM_ROADS`, tracks already pure white). White track 1.5 pt in the loss
map (`spot`, 10.12; gap 0.7 so bands still start at its edge).
**Red vs blue fix (10.12):** red (stops) = standing outside platforms + intervals < `HALT_KMH` 8 km/h (was 12) + the
braking / pulling away of the run ideal, which now brakes only around real (near) stand-stills (< `RUN_HALT_KMH`
5 km/h; before every < 12 km/h interval did). Marszałkowska Pl. Bankowy -> Królewska (no stop, gentle curves: ideal
34-42 km/h, real 25-30, creeping 12-15 km/h past the Senatorska / Pl. Bankowy junction) was drawn mostly red although
trams barely stand there (~3 s/tram); now mostly blue. City-wide 9.12: red 175 -> 106 tram-h/day, blue 207 -> 277.
**`TA_SPLIT` (10.12, default `obs15`):** `model` (rules above) | `obsN` = observed only: red = GPS shows the tram standing
(< N m between fixes ~10 s apart) outside a platform, blue = all other loss vs the static ideal, no speed thresholds,
no braking attribution, no near-side estimate | `one` = obs5 total in one colour. 9.12 totals (tram-h/day): model
red ~820 (425 standing + 106 crawl/braking + ~290 near-side estimate) / blue 277; obs15 420 / 385; obs5 323 / 438;
one 761. Stills `tram_still_<date>_<view>_<split>_HHMM.png`. Clock in fixed character slots (`bus_anim.fixed_clock`). Labels: Most Gdański, viaduct, Rondo Dmowskiego (NE of the junction, off the tracks); Puławska x Rakowiecka dropped.
**Termini (10.12):** bulges at loops were artifacts. (1) Loss per 100 m divided by the distance trams MOVED in the
cell - a loop cell trams only clip or stand in has almost none (Nowe Bemowo 279 s/100 m from 1.4 h/day): now divided
by at least one cell length (40 m) per tram passing. (2) Layover queues 150-400 m from the loop (Banacha 6 tram-h/day)
sat outside `C.TERMINUS_M` 150: the animation treats each trip's first / last `TERMINUS_ANIM_M` 400 m as terminus.
What remains is real: Banacha = the Grójecka x Banacha / Bitwy Warszawskiej junction 250-550 m NW of the loop
(through lines 9, 15, 1 stand ~55 s per trip); Nowe Bemowo = the junction next to the loop (lines 26, 28).
**Static speed map (10.12, final):** speed barely changes through the day, so the speed map is ONE image per view:
`TA_METRIC=pace py -3.11 tram_anim.py --view centre|mid|city --static 5:00-23:00` -> `_output/tram/png/<date>/
predkosc_<view>_05-23.png` (totals over the window per cell: moving time / distance + standing outside platforms per
100 m; 7-19 gave practically the same picture). Speed bug fixed the same day: the one-cell-per-tram distance floor
(meant for standing time) was also applied to the moving part and inflated speeds where trams only clip a cell (31
km/h read as 126; p90 103 km/h) - now only standing time gets the floor; 9.12 p10/p50/p90 14 / 29 / 44 km/h. The
speed VIDEOS rendered before the fix (`tramwaje_20261209_predkosc_*.mp4`) overstate speeds at such cells.
**Trips variant (11.12, asked by a tram operator):** `--styles speed-kursy` = width = trams per hour (0.20 pt per
tram/h, average over the window), colour = speed on a traffic-light ramp `red-yellow-green` (dark red 5 km/h ->
yellow ~28-35 -> green 60). Rendered for the whole day and the morning peak: `--static 5:00-23:00` and
`--static 7:00-9:00` -> `predkosc_kursy_<view>_05-23.png` / `_07-09.png`. 9.12 trams/h per direction p50/p90/max:
day 17 / 28 / 44, peak 22 / 37 / 59 (0.30 pt per tram/h made the peak bands overlap). FINAL = the peak (07-09)
images; static maps carry no Most Gdański / viaduct / Rondo Dmowskiego labels (11.12).
**Signal points map (11.12):** `TA_METRIC=pace py -3.11 tram_anim.py --view centre|mid|city --points` ->
`png/<date>/postoje_swiatla_<view>.png` (`points_map()`): every signal cluster from `movements_<date>.csv`
(corridors.py, incl. pedestrian-light `crossing`s) with >= 0.25 tram-h/day, bubble AREA = tram-hours standing per day
(`PT_K` 40 pt² per h x sc²); dark core = standing at the signal outside platforms (GPS), light ring = extra wait at a
near-side platform (near_side.py `plat_wait_s`, an estimate). Top 8 (city 10) labelled in small type (6 pt) with leader lines, placed (12 directions x 4 distances) by least
cover of track points, bubbles, other labels and the legend box; no crossing leaders, no label nearer another
labelled bubble than its own; Rondo Czterdziestolatka forced above (`PT_LABEL_UP`); labels = hours only (no names, 11.12); was: least overlap with
bubbles >= 1 h and other labels. 9.12 centre: 500 tram-h/day (286 at signals, 214 at near-side platforms); top Rondo
Czterdziestolatka 27 h, Rondo Dmowskiego 25, Dw. Wileński 20, Rondo Kercelak 20. Bubbles alpha 0.5 (`PT_ALPHA`), city
view zoomed to 80 % of the network-fitted width (`PT_CITY_ZOOM`).
"Nails" at termini fixed the same day: the per-point speed smoothing (+-100 m along the track) averaged no-data cells
(fewer than 3 trams/h, pace 0) into the pace, so pace -> 0 and speed -> 100+ km/h where data ends: wide pale bands
tapering into the loops (Marymont, Sielce). Now a weighted average over cells WITH data only (no band below 30 %
coverage). Also: band offset capped at 90 % of the local curve radius and faded where the smoothed heading cancels
(loops doubling back) - safeguards, not the cause.
**Proportional widths / speed map (10.12):** `--styles lin` = width linear in s/100 m (0.22 pt, cap 40) -> band area =
seconds ONE tram loses on the stretch (the default `spot` knee shrinks small losses, ~-3 s/100 m, and caps at 14 pt).
`TA_METRIC=pace` = "Jak szybko jadą": width = seconds a tram needs per 100 m (moving + standing outside platforms;
platform dwell left out), linear 0.15 pt -> band area = time one tram takes for the stretch; colour = the implied speed
on a diverging RdYlBu scale (red <= 5 km/h, pale yellow ~20, blue >= 40); bottom strip = city-wide mean speed
without dwell (~22 km/h on 9.12). Files `tram_still_<date>_pace_<view>_HHMM.png`, `tramwaje_<date>_predkosc_<view>.mp4`.
Bands are per tram, not weighted by frequency (a busy and a quiet line with the same delay look alike).
Speed-map variants (`TA_METRIC=pace --styles pace,speed,flat,flat2,freq`, colour = speed in all): `pace` width = s per
100 m (slow thick), `speed` width = km/h (fast outer sections thick), `flat` constant 2 pt band beside the white track,
`flat2` the same without the white centreline (plain coloured lines), `freq` width = trams per hour.
Speed palettes (`SPEED_PALS`, slow -> fast, fast end light because fast = wide in `speed`): `--styles speed-<pal>` with
spotlight, magma, plasma, viridis, coral-teal, mint-coral, rdylbu-light, magma-blue (magma dark end -> peach -> very
light blue), magma-blue2 (via lilac), magma-blue3 (lightness rising steadily L* 3 -> 95, six blue steps 23-40 km/h, lighter than
the background L* 82.7 from ~31 km/h; magma-blue crossed at ~28 but its pale blush at 35 km/h was lighter than its
blue end) (default rdylbu = heavy dark blue). 9.12 8:00 median pace 9 s/100 m = 40 km/h: half the network sits at the
top of the 5-40 km/h scale -> scale now 5-50 km/h. `lin-<pal>` (rocket, magma, mako, navy, cividis, viridis): lightness
LINEAR in speed, L* 5 (slowest, near-black) -> 70 (fastest, still darker than the background L* 82.7), LCh hue paths.
`rich-<pal>` (rocket, mako, inferno, ocean, aurora, dusk): L* 5 -> 79 (just below the background), more hues, light
outline #efeee9 (same polygons underneath, stroked 1.1 pt: only the outer half shows, no seams). Chosen: speed map =
`speed-rich-inferno` (default with TA_METRIC=pace), videos `tramwaje_<date>_predkosc_<view>.mp4`. Also
`rich-red-violet-blue`, `rich-red-amber-blue`, `rich-red-grey-blue`: L* 22 (dark but still red) -> 79 light blue.
CHOSEN (10.12): `speed-violet` = red-violet-blue, bands 0.168 pt per km/h (1.4x), outline 2.0 (~1 pt visible), white track 1.1 pt; no bottom chart, map axes [0, 0.03, 1, 0.88] (
overlaps at Dw. Gdański), colour range 5-60 km/h (9.12 8:00:
p10 17, p50 32, p90 53 km/h; with 5-50 15 % of the track sat at the top colour) - default with TA_METRIC=pace.

Why not the bus method: trams lose time to signals and restrictions ALL DAY, so "speed vs the stretch's fastest
hours" would normalise Most Gdański away. Reference = perfect LOCAL conditions: the ideal run of `slow_running.py`
(50 km/h, curves, 15 km/h switch zones, 1 m/s² braking / pulling away at platforms).

**Current version (8.12.2026): "violin" along every street.** Each direction gets a band on its own right-hand side
of the track (thin grey line = network); width = **seconds lost per tram per 100 m** (0.3 pt per s/100 m, cap 12 pt,
city view ×0.6), widths smoothed along the track (see Geometry below), so
junctions swell and slow stretches run as long bands. Two causes stacked outward, strong colours:
- **blue, inner = slow rolling**: moving time − the **run-specific ideal** (static ideal that ALSO brakes to 0 and pulls
  away, √(2·a·d), at every halt THAT run made outside a platform). Normalised by the distance that has a measure.
- **red, outer = stops**: standing outside platforms drawn WHERE the tram stood (queue before the light), near-side
  platform red (`nearside_runs` hidden_s) at 30 m before the junction's first signal, crawl inside halt intervals and
  braking / pulling away at halts (run ideal − static ideal). Normalised by all distance driven in the cell.
- Halt = interval < 5 km/h OR < `HALT_KMH` 12 km/h — with ~10 s GPS a red + a few metres of rolling averages > 5 km/h
  (Marszałkowska Centrum – Pl. Konstytucji: 35 % of "moving" time in intervals < 15 km/h). Real restrictions stay
  above (Most Gdański 20, switch zones ~18).
- Platform smear zone −50…+100 m has no slow-rolling measure (measured 24.11: 25–125 m after a stop reads ~60 % of
  ideal on every line — 10 s GPS spreads the dwell into the departure; before it 85–90 %); a cell needs ≥ 25 % of its
  distance measured (`MIN_VALID_SHARE`). Only the 71 shapes with ≥ 15 runs have an ideal run.
- Stand-still episodes > 8 min = incidents, left out (0 h on 24.11 - match_trips already drops them).
- 80 m cells pooled with route neighbours, σ 15 min, value held ≤ 60 min without trams (< 3/h).
- Geometry (8.12, `track_geometry()`): each 80 m cell is drawn along its busiest shape's samples + that shape's
  next sample (pieces join exactly; the old +-1 sample paths overlapped 10 m -> darker seams and steps). Band width
  per POINT = Gaussian average (sigma 40 m, `SMOOTH_SAMPLES`) of the cell values along the same shape (sparse matrix,
  one product per frame), normals from the shape heading smoothed +-30 m -> continuous, smooth edges. Turning curves
  (heading change > `TURN_DEG` 40 deg inside the cell; 37 cells) get no band - their loss shows on the straight
  approaches, and the curves of every turning movement had piled up into notched "rosettes" at junctions.
- Look: opaque fills (alpha caused darker seams), drawn biggest first (a thin crossing band stays on top of a
  junction bulge; each piece blue then red), dark track centrelines (`COL_NET`) ABOVE the bands so every band grows
  out of its own track. Directions are NEVER merged. Short intensity ramps, not a full scale: red #ff3a2e -> #5c0006
  over 4-40 s/100 m, blue #4f8dff -> #0b2b86 over 2-12 s/100 m. Tried and dropped: light outlines on the outer edge
  (white arcs inside junction blobs).
- Centre view for trams (`TVIEWS`) reaches ~400 m further south than the bus one (637600, 487400, half 4460).
- **Placement of stops (8.12, Rakowiecka E of Al. Niepodległości):** a bulge showed on the 50-350 m east of the
  junction although trams stand there ~0 s/tram (eastbound wait 18 s/tram WEST of it, westbound 7 s in the 50 m east
  of it). Cause: stop losses were pooled with route neighbours (+-80 m cells) AND smoothed along the track -> spilled
  ~200 m past the junction. Now: `CELL` 40 m for trams; stop tables (D, LS, NB) are NOT pooled (only slow rolling DV,
  LW is; its validity check uses pooled distance `Dp`); stops are smoothed UPSTREAM along the shape (sigma 80 m back,
  25 m forward: `STOP_UPSTREAM_SAMPLES`, `STOP_DOWNSTREAM_SAMPLES`) -> teardrops that close at the stop line, like a
  queue; slow rolling stays symmetric (`SMOOTH_SAMPLES` 30 m). Tried: upstream 60 m / forward 10 m = sharp "shark
  fins"; no pooling + symmetric 30 m = thin thorns. `TURN_DEG` 30 (shorter cells turn less each; 70 curves).
- **Line groups** (`--group marszalkowska|jerozolimskie|jp2|solidarnosci`, `GROUPS`): only those lines' trips
  (4 15 16 18 / 7 9 22 24 25 / 10 11 17 19 33 / 13 20 23 26), bands x1.6 (`GROUP_W`), no static labels, title
  "linie ...", strip = those lines only. Output `tramwaje_<group>_<view>.mp4`, stills `tram_still_<group>_...`.
  A crossing line of another group is simply not drawn, so each corridor reads without junction clutter.
- Halt = interval < 5 km/h OR < `HALT_KMH` 12 km/h — with ~10 s GPS a red + a few metres of rolling averages > 5 km/h
  (Marszałkowska Centrum – Pl. Konstytucji: 35 % of "moving" time in intervals < 15 km/h). Real restrictions stay
  above (Most Gdański 20, switch zones ~18).
- Platform smear zone −50…+100 m has no slow-rolling measure (measured 24.11: 25–125 m after a stop reads ~60 % of
  ideal on every line — 10 s GPS spreads the dwell into the departure; before it 85–90 %); a cell needs ≥ 25 % of its
  distance measured (`MIN_VALID_SHARE`). Only the 71 shapes with ≥ 15 runs have an ideal run.
- Stand-still episodes > 8 min = incidents, left out (0 h on 24.11 - match_trips already drops them).
- 80 m cells pooled with route neighbours, σ 15 min, value held ≤ 60 min without trams (< 3/h).
- Look (8.12): cell values averaged with route neighbours twice per frame (1/4, 1/2, 1/4; `SMOOTH_PASSES`), smoothstep
  taper between cells, thin same-colour polygon edges (no hairline seams). Short intensity ramps, not a full scale:
  red #ff3a2e → #5c0006 over 4–40 s/100 m, blue #4f8dff → #0b2b86 over 2–12 s/100 m (junctions read deep dark red).
- 24.11 totals: standing outside platforms 467 tram-h, near-side red 322, braking / crawl at halts 184, slow rolling
  159. At 8:00 per cell (s/100 m) stops p50 0.8 / p90 13 / p99 40, slow p50 0.9 / p90 3 / p99 7 - lights dominate.
- Bottom strip stacked: trams losing time to stops (~73 at 8:00) and slow rolling (~13).
- Static labels (`LABELS`): Most Gdański, Al. Jerozolimskie overpass, Rondo Dmowskiego, Puławska × Rakowiecka.

Earlier versions (git history): v1 blue speed-ratio lines vs the static ideal + red circles = trams waiting at a
junction (favoured busy junctions; painted Marszałkowska navy because stops at reds read as slow running); v2 bubbles =
s lost per passing tram (day means 24.11: Al. Solidarności × JPII 59 s, Grójecka × Banacha 58, Al. Reymonta ×
Broniewskiego 55, Puławska × Rakowiecka 53, Dw. Wileński 52) + lines vs the run ideal.
- Not done for trams: closure detection (bus Part 5).
- Side note: `slow_running.build()` treats `iv.m` as the interval START (m0 = m, m1 = m + dm), but `match_trips`
  stores the MIDPOINT → its per-bin times sit ~dm/2 (≈ 40 m at speed) downstream. Ideal times are unaffected.
  The smear-zone measurement above came from those bins, so the true after-stop zone is probably shorter than 100 m
  (tram_anim.py itself uses the midpoint correctly). Fixing slow_running would shift its rankings slightly — not done yet.

**Race of two trams (23.12, `tram_race.py`):** `TA_DATE=20261209 py -3.11 tram_race.py [--stills|--stats] [--hours 7-9] [--look frame|shade|outline|plain]` (~35 s)
-> `_output/tram/anim/wyscig_<date>_<look>.mp4` (4:5, 30x speed) / `wyscig_still_<date>_<look>.png`. Grójecka vs Sobieskiego, 3.5 km towards
the centre, ending on ARRIVAL at the stops Pl. Zawiszy / Spacerowa (dwell at the finish stop not counted), just past the lights
of the big junction before them.
- **Average tram** (default 7-9 h; was one median trip): mean moving time per 10 m + mean wait at every stop / set of
  lights over all trips; total = mean of the trips. Circles, area = seconds: red = lights (standing before them by GPS +
  near-side platform wait, an estimate from `nearside_runs`), white = normal dwell.
- 9.12 mean: 7-9 h 929 s vs 585 s (lights 256 vs 66, stops 187 vs 119, moving 485 vs 399; 28 / 38 trips); 10-14 h 860 vs
  559; 7-20 h 883 vs 570. So the gap is there all day; ~190 of the 340 s are lights, the rest stops (8 vs 6) and slower running.
- Only line 9 on Grójecka (the others leave the common track at pl. Zawiszy), lines 14 and 16 on Sobieskiego.
- **Stand-still fixes (race only, not in match_trips):** a short dwell split between two 10-15 s GPS gaps reads as 6-7 km/h,
  above `STAND_KMH` -> counted as no stop (Kostrzewskiego); platform intervals < 10 km/h now give their standing part.
  Idzikowskiego inbound: trams stand 35-65 m past the GTFS stop point, outside the platform zone, so the dwell was booked as
  "lights" although no signal is ahead -> such stand-stills now belong to the stop. Same bias may sit in other maps.
- Tracks follow the real GTFS shape (`track()`) on the real city map (`city_map()`), both rotated so the street runs roughly
  vertically, same scale. Texts minimal;
  counters in fixed digit cells (`slots()`), so they never jump. Not posted yet.
- `--start` (28.12) = traffic light start, 1.2 s: red, red + amber, green = trams and clocks go; writes `..._start.mp4`.
- Finish: two rings when a tram arrives; from the first arrival a live gap counter ("+5:44") next to the slower clock.
- Shared font code: `social_style.py` (also used by `tram_lights_map.py`).
- Layout is for phones: 4:5, map as tall as possible, no text below 10 pt except the source line.
- **Look (28.12):** `--look frame` (default) = flat map to the page edges, thin frame lines, soft shadow
  under the track only; `shade` (too busy, kept for later) = soft building / track shadows + darker inner band on parks and water; `outline` =
  thin contours; both framed too; `plain` = the old flat map. Font: Bahnschrift (DIN, road signs) instead of Montserrat + Inter.
  It is a variable font and matplotlib sees only its default weight, so `bahnschrift()` cuts static weights into `_cache/fonts`
  (Microsoft font, never commit). National Geographic's own font is Geograph (Klim, paid).

**Four-way race to Centrum (31.12, `tram_race_centrum.py`):** `TA_DATE=20261209 py -3.11 tram_race_centrum.py [--still] [--stats] [--hours 7-20]` (~50 s, ~35 s from cache)
-> `_output/tram/anim/wyscig_centrum_<date>.mp4` (30 s, 30x, traffic light start, live gaps to the winner); `--still` -> `wyscig_centrum_still_<date>.png` (mid-race | finish). 3 km from each side on one north-up map; calculation, map and look from `tram_race.py`.
- 9.12, 7-20 h: east (Al. Waszyngtona, 9 24) 8:26, north (15 18) 11:07, south (4 16 18) 12:28, west (Okopowa, 22 24) 12:30. South = west, a tie.
- 3 km (was 3.5): 15 + 18 and 22 + 24 then share the whole track. At 3.5 km: 9:39 / 13:07 / 13:50 / 15:25 (22) or 15:53 (9, Grójecka).
- **Hoża northbound is a wait for lights, not boarding:** median dwell 30 s at 7-9 h, 60 s at 9-19 h, 30 s later; departures locked to a 90 s cycle;
  lights 4-54 m past the platform. `near_side.py` leaves out pedestrian-type lights, so it was white. Race: dwell above 30 s = red (`LIGHT_STOPS`).
  The published light maps still miss it (not corrected there).
- Lines 22 / 24 have TWO stops Pl. Zawiszy; `tram_race.load()` merged them by name, now kept apart (first race unchanged, checked).
- Lights < 10 s within 75 m of a stop widen its red ring instead of a dot of their own; of overlapping circles the one that appeared last is on top.
- Next: rerun with January 2027 data (user: trams on the Most Poniatowskiego overpass now run faster).
  A new day needs its positions file and the whole match pipeline; check the shape_ids in `LANES`, they change with the timetable.

**"Escape" from Centrum (31.12, `tram_race_out.py`):** `TA_DATE=20261209 py -3.11 tram_race_out.py [--still] [--stats] [--hours 7-20]` -> `_output/tram/anim/ucieczka_<date>.mp4` (25 s, 30x, traffic light start) / `ucieczka_still_<date>.png`.
Four average trams leave the lights at Centrum together; how far in 10 minutes. The user wants the stress on Marszałkowska / Puławska and no Sobieskiego again.
- 9.12, 7-20 h: east (9 24) 3.7 km, north (18) 2.8, west (22 24) 2.5, south (4 16 18) 2.1. Lights 0:39 / 1:46 / 1:59 / 2:48.
- Why outbound and short: Centrum -> Pl. Unii Lubelskiej is the slowest 2 km of the network (~11 km/h, median of all stretches 18); 3 km 12, 5 km 13 km/h.
- Hoża southbound: median dwell ~60 s all day, even at 21-23 h, 90 s cycle, lights up to 43 m past the stop -> dwell above 30 s = lights, as northbound.
- Title (user's, after "Szybcy i wściekli"): "Stojący na światłach i wściekli: / Ucieczka z Centrum w 10 min"; two equal lines as in the other races.
- White tracks = the whole routes of all compared lines (`LINES`), cut at the map edge.
- Start = just past the lights at Centrum (50 m past the stop point; trams wait at 10-50 m in all directions), user's rule: neither the stop
  nor the first red counts. It was 30 m, which charged the west 26 s.

**Static city map "Gdzie tramwaje stoją na światłach" (23.12, `tram_lights_map.py`):** `TA_DATE=20261209 py -3.11
tram_lights_map.py [--pal ember,focus,cream,teal] [--stats]` (~25 s) -> `_output/tram/png/<date>/swiatla_odcinki_<palette>.png`. Companion of the race.
- Lines: network cut where tracks branch (long stretches into ~1.7 km parts), one solid colour each = seconds at lights per
  tram and km, both directions together, whole day, 5 classes (15/30/45/60 s/km). A stretch < 0.5 km counts as 0.5 km.
- **Look (28.12):** `focus` (recommended) = stretches < 30 s/km white and thin, the rest orange -> red -> near-black; `ember` =
  all classes coloured. Both light -> dark and thicker = worse, so they work for colour-blind readers; `teal` does not.
- Circles with the number inside: average wait per passing tram at junctions >= 30 s (was 25; too many circles) and >= 200 trams/day; signal groups
  < 130 m apart = one junction; a circle that would touch a bigger one is left out.
- Same rules as the race: a wait is "lights" only with a signal <= 150 m ahead, first / last 400 m of each trip left out
  (no more red terminus loops), near-side platform wait is an estimate. 9.12: 577 tram-h at lights; worst Al. Reymonta x
  Broniewskiego 53 s, Al. Wilanowska x Al. Rzeczypospolitej 52 s (southbound stop Sobieskiego: median dwell 90 s whether the
  tram is early or late -> lights, not timetable holding), Grójecka x Banacha 46, Wawelska x Grójecka 45.

**Map pair "Czas na światłach" (28.12, `tram_lights_pair.py`):** `TA_DATE=20261209 py -3.11 tram_lights_pair.py [--gps]` (~15 s) -> `_output/tram/png/<date>/pary_<skrzyzowania[_kolory]|lacznie[_kolory]|trasy>_white[_gps].png`. One message
per map: circles = average wait per tram at each junction, lines = seconds per km.
- Counts ALL waiting at lights incl. the near-side platform estimate, like the race. `--gps` = standing before the lights only: 44 % of
  the time is gone (577 -> 323 tram-h), Wawelska / Dickensa nearly vanish. These two maps replace
  `swiatla_odcinki_*` (`tram_lights_map.py` stays for its `prepare()`); teal, dark, light and building variants dropped.
- Background = three tone steps: white streets < warm grey ground < dark tram lines; no buildings
  (tried: only texture at this scale). Circles pale -> full red at 30 s = where the numbers start.
- **Lines = smooth profile (28.12, replaced classes and 1 km pieces):** `seg["smooth"]` in `prepare()`: waits spread along the track with a
  gaussian (`SMOOTH_M` 300 m), all trips, both directions, only tracks running parallel. One 52 s junction peaks at ~70 s/km. Not
  rescaled at route ends (that painted short terminus branches dark). Colour cyan -> cream -> orange -> crimson -> plum
  (chosen to go with the posted bus map; cream in between, a direct cyan-orange mix is a dirty grey), from ICY cyan so that
  it runs lightest -> darkest, with a thin slate outline (without it the pale lines fade into the ground), width grows too;
  scale ends at 70 s/km (`TOP`).
- Sobieskiego: 18-20 s/km on the raced part (Grójecka 69). South of it the dark spot = Al. Wilanowska x Al. Rzeczypospolitej (52 s, stop
  Sobieskiego), almost all of it the ESTIMATED platform wait southbound (~80 s per tram) -> check on site before quoting it.
- Street names bend along the smoothed track, letter by letter (`street_names()`, `BEND_M`, points in `NAMES`, size `FS`); on the circle map each name moves out only as far as it must to clear the circles.
- `lacznie` (28.12, for the comments under the post) = hours a day of all trams per junction, from `movements_<date>.csv` (`tram_h`), the
  source of the hours quoted in the post: Centralny 27, Centrum 25, Dw. Wilenski and Kercelak 20. The other maps leave out route ends,
  depot runs and rare variants, so wait x trams gives ~10 % less there (Kercelak 18 h). Do not add the two up or quote a city total.
- **Real lights only (28.12):** `signals.json` also holds plain crossings of the tracks (tram_level_crossing / tram_crossing) without a
  signal, e.g. at stop Stare Miasto. `signals.is_light()` filters them in `prepare()`, the pair and the race; a junction needs a light
  on the track within 80 m (`LIT_M`). 107 of 472 junctions left out, 14 tram-h (2 %).
  Lights that exist but are missing in OSM go to `signals.MISSING_IN_OSM` (Nocznickiego x Wolczynska, confirmed by the user).
  The other big ones left out were checked by the user (29.12) and are right: Pl. Zbawiciela, Pl. Politechniki, Rakowiecka, Marynarska,
  Starzynskiego x Most Gdanski, Annopol, Targowa x 11 Listopada have no tram lights; trams have priority, slow down, sometimes let a car pass.
  Race: 1 s less at lights per street, times unchanged. NOT filtered yet: `movements_<date>.csv` itself and the older analyses / maps.
- **Tram crossings (29.12, after colleagues' comments: priority is harder there):** junctions where tram lines cross, join or split
  (`tram_crossings()` in `tram_lights_map.py`: tracks leave in >= 3 directions 100 m away, or lights
  < 100 m from a branching point). A version leaving them out (`_bez_linii`) was dropped for `_kolory`.
  Never word it as "where priority is possible": that was not checked. Lost time is not the same as time that can be saved.
- **`..._kolory` (29.12, for a general audience):** both kinds on one map: tram crossings orange with dark numbers, drawn under the red ones (user's choice; blue read as "good", dark grey stood out more than red, light grey was too weak), all other junctions red (`KIND`), one solid
  colour each, only the size shows the value; key in the south-west corner. Hours map: numbers from 5 h. Chosen for the post; order: skrzyzowania_kolory, trasy, lacznie_kolory (comment).
- Split: tram crossings 344 h a day (72 lights), elsewhere 297 h (293 lights). The script prints the worst stretches between crossings.
  Marszalkowska Centrum - Pl. Zbawiciela 19 h, 69 s per tram on 1.1 km, 4 of 19 h estimated; on to Goworka 16 h, 39 s. Together 35 h, 108 s:
  more than any single junction. Wawelska x Grojecka (18 h) is almost all (15.7 h) estimated platform wait.
- **Hours -> trips of line 16 (29.12):** one full trip Piaski - Wilanow = 1.3 h of a tram (timetable 57-59 min + break; start to start
  75 min on average). Marszalkowska (Pl. Bankowy - Pl. Unii) without tram crossings: 39 h a day (25 h of it GPS, the rest estimated), 126 s per
  tram = ~30 trips (~20 from the GPS part). Targowa only 5 h = ~4 trips: 37 h there are at tram crossings. All non-crossing lights 297 h =
  ~230 trips, but more than half (161 h) estimated. UPPER LIMIT: assumes no waiting at all; real priority gives less.
- Whole day here vs 7-9 h towards the centre in the race, so numbers differ (Dickensa 31 vs 51 s).

**What works for trams (24.12, `tram_fast_maps.py`):** `TA_DATE=20261209 py -3.11 tram_fast_maps.py [--maps zielone,tempo] [--stats]`
(~40 s) -> `_output/tram/png/<date>/zielone.png`, `tempo.png`. Same view as `tram_lights_map.py`.
- `zielone`: green circle = % of trams passing a signalled ROAD junction without waiting (neither standing before the lights nor
  held at a near-side platform, an estimate): >= 90 %, mean wait < 3 s, >= 300 trams/day. Ring = the tram crosses a big road on
  another level (OSM layers differ) and no lights with a wait >= 5 s sit within 150 m; small red dot = mean wait >= 25 s.
  It shows the EFFECT, not the cause: signal priority, a green wave or a long tram phase look the same in GPS -> never call it
  "priorytet" without the city's list. Waits shorter than the 10-15 s GPS gap can be missed.
- `tempo` (dark, fast stretches glow): speed outside platform zones, waits at lights included, both directions, smoothed 110 m.
  Labels = the fastest point within 200 m of the crossing.
- Underpasses barely raise the SPEED around them (median 25 km/h within 200 m vs 22 at busy at-grade junctions) because stops sit
  right next to them; the gain is the missing wait: Reduta Wolska (Wolska / Kasprzaka / Redutowa) 0.6 s per tram.

**Bus race, Modlińska before / after the bus lane (31.12, `bus_race.py`):** `py -3.11 bus_race.py [--still] [--stats] [--savings] [--hours 15-18]` (~20 s)
-> `_output/bus/anim/wyscig_modlinska.mp4` (21 s, 15x, traffic light start) / `wyscig_modlinska_still.png`. Same 1.1 km twice: 24.11 left, 9.12 right.
- Lane: northbound (towards Legionowo), Elektronowa -> Kowalczyka (RDC, radiokolor). Exact opening date NOT found; Miejski Reporter 27.11: "oficjalnie
  nie został oddany", drivers already avoided it -> the 24.11 jam may be partly caused by the marked, still closed lane.
- Section (user's choice): where the ramp from Trasa Toruńska merges (12885 m) -> arriving at stop Konwaliowa, 1.1 km, 10 lines. Only 211 is out
  (turns off to its own Konwaliowa post). Starting at the stop Żerań FSO would drop 186 326 518 705 735, which join from the ramp.
- 15-18 h: 4:00 -> 2:20 (105 / 108 trips; 17 -> 29 km/h); worst hour 16-17: 4:09 -> 2:22. Lane drawn to Kowalczyka, 49 m before the end.
- `--savings`, 5-23 h, incl. 211 up to Kowalczyka: 696 buses/day northbound, 7.3 bus-h/day saved (95 % 6.5-8.0, trip sampling only), 5.9 of them at 14-19 h
  (240 buses, 67-96 s each); ~364 passenger-h/day, ~12,000 passengers at 14-19 h. Passengers = places x LOAD_FACTOR (assumed 50 % peak / 25 %), NOT counted.
- `--509` -> `wyscig_modlinska_509.mp4` (30 s, 20x): line 509 only, passing Dyrekcja FSO -> arriving at Konwaliowa, 2.3 km. 15-18 h 8:16 -> 5:41
  (22 / 23 trips, 95 % CI of the difference -197 to -114 s); ramp merge -> Konwaliowa gives 97 s of it, 47 s come from before Żerań FSO, outside the lane
  (median there only -15 s: a few very slow trips). Saved 1.9 bus-h/day (1.4-2.3) = about two one-way trips of 509. Not additive to the 7.3 bus-h.
- North of Kowalczyka the speeds did not change (checked to Białołęka Ratusz), so the lane is not drawn further; OSM had no northbound lane on 31.12.
- Controls 15-18 h (first version of the section, all lines): Kowalczyka -> Ekspresowa +3 s, southbound -3 s (no change); but Ekspresowa -> Białołęka Ratusz, outside the lane, -49 s:
  days differ by themselves. One day each (Tue / Wed): needs more days before a firm claim.
- Shapes of other lines run up to 13 m beside the reference: a 12 m tolerance silently dropped line 186 on 9.12 only (`SHAPE_TOL` 25).
- Trail colour (user's wish, instead of the tram race's dots) = average speed per 25 m incl. jam and lights, without stop dwell; 10-45 km/h,
  yellow fast -> dark red slow. Not plasma: its slow end is purple-blue, close to the blue bus lane.

## Next
Buses: a second weekday (+ Saturday) to separate one-off works from daily congestion; bus junction movements / signal
waits like the tram part 2.
Trams: a full week incl. Saturday; before/after around a junction retune; ZTM stop-level
boardings instead of the load-factor assumption.
