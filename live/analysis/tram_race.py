"""
Race of two REAL trams over 3 km towards the centre: Grójecka vs Sobieskiego (straightened tracks, same scale).
Every wait before the lights leaves a red clot on the track, area = seconds; platform dwell = white dot.
    TA_DATE=20261209 py -3.11 tram_race.py [--stills]     -> _output/tram/anim/wyscig_<date>.mp4 / wyscig_still_<date>.png
The runs are not hand-picked: the trip closest to the day's median on total time, platform time and light time.
"""
import argparse, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ta_config as C
import pngs as P

FFMPEG = r"C:\ffmpeg\bin\ffmpeg.exe"
L = 3000                                  # m raced
H0, H1 = 7, 20                            # trips starting the section between these hours
# street, reference shape, start of the section on that shape (m); the other shapes are aligned by nearest point
LANES = [("Grójecka", "0:23", 3150, "od PKP Rakowiec do Ratusza Ochoty"),
         ("Sobieskiego", "0:161", 2620, "od Św. Bonifacego do Dolnej")]
SPEED, FPS, HOLD_S = 30, 30, 4            # 30 s of real time per second of video
BG, INK, INK2, RED, PALE, TRACK = "#cfcdc7", "#15171c", "#4c4f55", "#b3121d", "#e8837a", "#f7f5f0"
K = 12                                    # clot area, pt^2 per second
Y0, Y1 = 0.215, 0.765                     # start / finish of the tracks (figure)
XL = (0.36, 0.64)


def load():
    c, D = C.CACHE, C.DATE
    ns = pd.read_parquet(c / f"net_samples_{D}.parquet")
    ob = pd.read_parquet(c / f"trips_obs_{D}.parquet", columns=["trip_id", "shape_id", "route_id"])
    iv = pd.read_parquet(c / f"intervals_{D}.parquet").merge(ob, on="trip_id")
    nr = pd.read_parquet(c / f"nearside_runs_{D}.parquet")
    pa = pd.read_parquet(c / f"passages_{D}.parquet")
    mv = pd.read_csv(C.OUT / f"movements_{D}.csv").drop_duplicates("j").set_index("j")
    out = []
    for street, ref, m_ref, sub in LANES:
        g = ns[ns.shape_id == ref].sort_values("m")
        p0, p1 = (g.loc[(g.m - v).abs().idxmin(), ["x", "y"]].to_numpy(float) for v in (m_ref, m_ref + L))
        off = {}
        for s, q in ns[ns.shape_id.isin(iv.shape_id.unique())].groupby("shape_id"):
            d0, d1 = (np.hypot(q.x - p[0], q.y - p[1]).to_numpy() for p in (p0, p1))
            m = q.m.to_numpy()
            if d0.min() < 8 and d1.min() < 8 and abs(m[d1.argmin()] - m[d0.argmin()] - L) < 30:
                off[s] = m[d0.argmin()]
        runs = []
        for t, q in iv[iv.shape_id.isin(off)].groupby("trip_id"):
            q = q.sort_values("t0"); o = off[q.shape_id.iloc[0]]
            ts = np.r_[q.t0.to_numpy(), q.t0.iloc[-1] + q.dt.iloc[-1]].astype(float)
            ms = np.r_[(q.m - q.dm / 2).to_numpy(), q.m.iloc[-1] + q.dm.iloc[-1] / 2] - o
            ms = np.maximum.accumulate(ms)
            if ms[0] > -20 or ms[-1] < L + 20:
                continue
            a, b = np.searchsorted(ms, 0, "right"), np.searchsorted(ms, L)
            ta = np.interp(0, ms[a - 1:a + 1], ts[a - 1:a + 1]); tb = np.interp(L, ms[b - 1:b + 1], ts[b - 1:b + 1])
            if not H0 <= ta / 3600 < H1 or q.anomaly.any() or np.diff(ts[a - 1:b + 1]).max() > 40:
                continue
            q = q[(q.t0 >= ta) & (q.t0 < tb)]
            ev = []                       # waits: [m, start, seconds normal, seconds red, kind]
            st = q[q.stand & (q.zone == "line")]
            for _, e in st.groupby((st.t0.diff().gt(45) | st.m.diff().gt(60)).cumsum()):
                ev.append([e.m.mean() - o, e.t0.iloc[0] - ta, 0.0, float(e.dt.sum()), "line"])
            gs = ns[ns.shape_id == q.shape_id.iloc[0]]
            hid = {}
            for r in nr[nr.trip_id == t].itertuples():
                if r.j in mv.index:
                    hid[gs.m.to_numpy()[np.hypot(gs.x - mv.x[r.j], gs.y - mv.y[r.j]).argmin()] - o] = max(r.hidden_s, 0)
            ps = q[q.stand & (q.zone == "platform")]
            stops = pa[(pa.trip_id == t) & (pa.m - o).between(0, L)]
            for sm in stops.m - o:
                e = ps[(ps.m - o - sm).between(-60, 40)]
                if e.empty:
                    continue
                d = float(e.dt.sum())
                h = min(sum(v for k, v in hid.items() if -30 <= k - sm <= 110), d)
                ev.append([sm, e.t0.iloc[0] - ta, d - h, h, "platform"])
            runs.append(dict(trip=t, line=q.route_id.iloc[0], t0=ta, T=tb - ta, ts=ts - ta, ms=ms, ev=ev,
                             stops=list(zip(stops.stop_name, stops.m - o)),
                             plat=sum(e[2] for e in ev), hid=sum(e[3] for e in ev if e[4] == "platform"),
                             red=sum(e[3] for e in ev if e[4] == "line")))
        R = pd.DataFrame(runs)
        X = R[["T", "plat", "hid", "red"]]
        med = X.median()
        R["score"] = 2 * (X["T"] - med["T"]).abs() + (X[["plat", "hid", "red"]] - med[["plat", "hid", "red"]]).abs().sum(axis=1)
        b = R.loc[R.score.idxmin()].to_dict()
        print(f"{street}: {len(R)} trips; medians {med.round().to_dict()}; T p10/p90 {X['T'].quantile([.1, .9]).round().tolist()}")
        print(f"   chosen {b['trip']} {b['t0'] / 3600:.2f} h  T {b['T']:.0f} platform {b['plat']:.0f} "
              f"near-side red {b['hid']:.0f} red {b['red']:.0f}")
        print("   ", [[round(v) if not isinstance(v, str) else v for v in e] for e in sorted(b["ev"], key=lambda e: e[1])])
        b.update(street=street, sub=sub)
        out.append(b)
    return out


mmss = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"


def figure(lanes):
    fig = plt.figure(figsize=(8, 10), dpi=135, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(color=INK, va="center", zorder=9), **k})
    T(0.05, 0.965, "Wyścig tramwajów:\n3 km w stronę centrum", fontsize=23, fontweight=800, family=P.HEAD, va="top", linespacing=1.05)
    T(0.95, 0.96, C.day_label(cap=True) + "\nprawdziwe, typowe kursy", fontsize=9.5, color=INK2, ha="right", va="top")
    yy = lambda m: Y0 + np.clip(m, 0, L) / L * (Y1 - Y0)
    dyn = []
    for i, (r, x) in enumerate(zip(lanes, XL)):
        s = -1 if i == 0 else 1; ha = "right" if i == 0 else "left"
        T(x + s * 0.31, 0.853, r["street"], fontsize=17, fontweight=800, family=P.HEAD, ha="left" if i == 0 else "right")
        T(x + s * 0.31, 0.828, f"linia {r['line']}, start {int(r['t0'] // 3600)}:{int(r['t0'] % 3600 // 60):02d}\n{r['sub']}\n{len(r['stops'])} przystanków",
          fontsize=8, color=INK2, ha="left" if i == 0 else "right", va="top", linespacing=1.3)
        ax.plot([x, x], [Y0, Y1], color=TRACK, lw=9, solid_capstyle="round", zorder=2)
        for n, m in r["stops"]:
            ax.plot([x + s * 0.010, x + s * 0.022], [yy(m)] * 2, color=INK2, lw=1, zorder=3)
            T(x + s * 0.052, yy(m), n, fontsize=8, ha=ha, color=INK2)
        done, = ax.plot([x, x], [Y0, Y0], color="#2b8d96", lw=5, solid_capstyle="round", zorder=3)
        ev = sorted(r["ev"], key=lambda e: e[1])
        dots = []
        for e in ev:
            sc = [ax.scatter([x], [yy(e[0])], s=0, c=c, linewidths=lw, edgecolors="#ffffff", zorder=z)
                  for c, lw, z in ((RED if e[4] == "line" else PALE, 0.7, 5), ("#ffffff", 0, 6))]
            dots.append((e, sc, T(x - s * 0.045, yy(e[0]), "", fontsize=8.5, fontweight=700, color=RED,
                                  ha="left" if i == 0 else "right")))
        head, = ax.plot([x], [Y0], marker="s", ms=13, color=INK, mec="#ffffff", mew=1.4, zorder=8)
        clock = T(0.05 if i == 0 else 0.95, 0.135, "", fontsize=30, fontweight=800, family=P.HEAD, ha="left" if i == 0 else "right")
        lost = T(0.05 if i == 0 else 0.95, 0.098, "", fontsize=10.5, fontweight=700, color=RED, ha="left" if i == 0 else "right")
        dyn.append((r, x, done, dots, head, clock, lost))
    for y, t in ((Y0, "start"), (Y1, "3 km")):
        ax.plot([XL[0] + 0.02, XL[1] - 0.02], [y, y], color=INK2, lw=0.6, ls=(0, (3, 3)), zorder=1)
        T(0.5, y + 0.011, t, fontsize=8, color=INK2, ha="center")
    for x, c, t in ((0.06, RED, "postój przed światłami (GPS)"), (0.35, PALE, "czekanie na zielone na przystanku (szacunek)"),
                    (0.755, "#ffffff", "zwykły postój na przystanku")):
        ax.scatter([x], [0.058], s=55, c=c, edgecolors="#ffffff", linewidths=0.7, zorder=9); T(x + 0.014, 0.058, t, fontsize=7.4, color=INK2)
    T(0.05, 0.026, f"Pole koła = czas. Kursy najbliższe medianie z godz. {H0}–{H1}. Dane: GPS tramwajów ZTM, rozkład GTFS (mkuran.pl), OpenStreetMap",
      fontsize=7, color=INK2)

    def draw(t):
        for r, x, done, dots, head, clock, lost in dyn:
            tt = min(t, r["T"]); m = float(np.interp(tt, r["ts"], r["ms"]))
            done.set_ydata([Y0, yy(m)]); head.set_ydata([yy(m)])
            red = 0
            for e, (s_red, s_wh), lab in dots:
                el = min(max(tt - e[1], 0), e[2] + e[3])
                w, q = min(el, e[2]), max(el - e[2], 0)
                red += q
                # platform: white core = normal dwell, ring around it = waiting for green
                s_wh.set_sizes([K * w]); s_red.set_sizes([K * q + (K * w if q else 0)])
                lab.set_text(f"{q:.0f} s" if q >= 8 else "")
            clock.set_text(mmss(tt)); lost.set_text(f"w tym na światłach {mmss(red)}")
    return fig, draw


def part(args):
    lanes, ts, fo = args
    fig, draw = figure(lanes)
    w, h = (int(v) for v in fig.canvas.get_width_height())
    p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", fo], stdin=subprocess.PIPE)
    for t in ts:
        draw(t); fig.canvas.draw(); p.stdin.write(bytes(fig.canvas.buffer_rgba()))
    p.stdin.close()
    assert p.wait() == 0, fo
    return fo


def main():
    a = argparse.ArgumentParser(); a.add_argument("--stills", action="store_true"); a = a.parse_args()
    lanes = load(); end = max(r["T"] for r in lanes)
    out = C.OUT / "anim"; out.mkdir(parents=True, exist_ok=True)
    if a.stills:
        from PIL import Image
        fig, draw = figure(lanes); ims = []
        for t in (min(r["T"] for r in lanes) * 0.6, end):
            draw(t); fig.canvas.draw(); ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        o = Image.new("RGB", (ims[0].width * 2, ims[0].height)); [o.paste(m, (n * m.width, 0)) for n, m in enumerate(ims)]
        o.save(out / f"wyscig_still_{C.DATE}.png"); return
    ts = np.r_[np.arange(0, end, SPEED / FPS), np.full(HOLD_S * FPS, end)]
    n = max(2, min(8, (os.cpu_count() or 4) // 2))       # ~0.3 GB each
    tmp = C.CACHE / "race_parts"; tmp.mkdir(exist_ok=True)
    with ProcessPoolExecutor(n) as ex:
        fs = list(ex.map(part, [(lanes, q, str(tmp / f"p{i}.mp4")) for i, q in enumerate(np.array_split(ts, n))]))
    lst = tmp / "list.txt"; lst.write_text("".join(f"file '{f}'\n" for f in fs).replace("\\", "/"), encoding="utf8")
    fo = out / f"wyscig_{C.DATE}.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(fo)], check=True)
    print(fo, f"{len(ts) / FPS:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
