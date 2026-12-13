#!/usr/bin/env python3
"""
Mono record: L/R channel timing, phase and horizontal tracking error  (Streamlit)

A mono record carries the same signal in both channels, so any systematic
difference between L and R is channel skew: timing, phase, level.

Sign convention (everything is R minus L, positive = R LEADS):
    phase          = arg(R * conj(L))                 positive -> R leads in phase
    time           = t_L - t_R                        positive -> R arrives earlier
    tracking error = same sign as time and phase      positive -> R leads
    for a pure time offset:  phase = +360 * f * time

Method: per block, Welch cross-spectrum (Hann, 50 % overlap, 8192 points).
  * time:   coherence-weighted PHAT cross-correlation, 16x upsampled, parabolic peak
  * phase:  band-summed cross-spectrum in octave bands 250 Hz ... 8 kHz
  * level:  R/L power ratio
The file is read block by block with soundfile, so a 30 minute 48 kHz side needs
only a few tens of MB of working memory for the audio.

Tracking error model (experimental, see the "Method and limits" box in the app):
the two groove-wall contact points are w apart across the stylus.  A horizontal
tracking error d rotates that axis, displacing the contact points by w*sin(d)
ALONG the groove, so the channels read the same modulation w*sin(d)/v apart in
time (v = groove speed at that radius).  Hence sin(d) = lead * v / w.
Sign: the geometric error is drawn with the textbook sign (positive beyond the outer
null, negative between the nulls, positive inside the inner null) and a positive
error is taken to mean R leads.  That coupling was set from measured data, it is
not derived from first principles: the geometry fit's k must come out positive.
If it is negative, tick "Reverse geometry sign" (left-hand arm, swapped wiring).
Radius vs time is taken as linear between the two radii you enter (constant
groove pitch).  Optional: the tonearm geometry curve is overlaid and
measured = offset + k * geometric is fitted.
"""
import gc
import io
import os
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy import signal

# ---------------------------------------------------------------- constants
SCRIPT_NAME = "mono_lp_channel_timing"
REV = 1
APP_NAME = "Mono record channel timing"
BASE_FONT = 13
BANDS = [250, 500, 1000, 2000, 4000, 8000]          # octave band centres, Hz
NPERSEG = 8192
UP = 16                                             # cross-correlation upsampling

BG, FG, SUB, GRID = "#1e1e1e", "#efefef", "#9c9c9c", "#3a3a3a"
BLUE, ORANGE = "#338ced", "#e76624"
BAND_COLORS = ["#2a5f9e", "#2f74c0", "#338ced", "#5ea6f2", "#8dbff6", "#bcd7f7"]  # 250 Hz -> 8 kHz


# ---------------------------------------------------------------- DSP core
def csd_block(l, r, fs):
    kw = dict(window="hann", nperseg=NPERSEG, noverlap=NPERSEG // 2)
    f, pxy = signal.csd(l, r, fs, **kw)
    _, pxx = signal.welch(l, fs, **kw)
    _, pyy = signal.welch(r, fs, **kw)
    return f, pxy, pxx, pyy


def coherence(pxy, pxx, pyy):
    return np.abs(pxy) ** 2 / np.maximum(pxx * pyy, 1e-30)


def gcc_delay(f, pxy, coh, fs, fmin, fmax, maxlag):
    """Delay t_R - t_L in seconds (positive = R later). Caller flips sign."""
    m = (f >= fmin) & (f <= fmax)
    w = np.zeros_like(pxy)
    w[m] = coh[m] * pxy[m] / np.maximum(np.abs(pxy[m]), 1e-30)
    n = NPERSEG * UP
    spec = np.zeros(n // 2 + 1, dtype=complex)
    spec[: len(w)] = w
    cc = np.fft.irfft(spec, n=n)
    fs_up = fs * UP
    k = int(maxlag * fs_up)
    idx = np.arange(-k, k + 1)
    seg = cc[idx % n]
    i = int(np.argmax(seg))
    off = 0.0
    if 0 < i < len(seg) - 1:                         # parabolic refinement
        a, b, c = seg[i - 1], seg[i], seg[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
    return (idx[i] + off) / fs_up


def arm_geometry(r_mm, L, D, beta_deg):
    """Pivoted-arm horizontal tracking error (right-hand pivot, record CCW).
    Returns (error [deg], textbook error [deg]); both have the textbook sign:
    positive beyond the outer null, negative between the nulls, positive inside
    the inner null."""
    r = np.asarray(r_mm, float)
    beta = np.radians(beta_deg)
    x = (r ** 2 + D ** 2 - L ** 2) / (2 * D)
    y = -np.sqrt(np.maximum(r ** 2 - x ** 2, 0))
    S = np.stack([x, y], 1)
    s = (np.array([D, 0.0]) - S) / L                      # stylus -> pivot
    er = S / r[:, None]
    et = np.stack([-er[:, 1], er[:, 0]], 1)               # groove motion (CCW)
    alpha = np.arcsin(np.clip(r / (2 * L) + (L ** 2 - D ** 2) / (2 * L * r), -1, 1)) - beta
    best = None
    for sg in (1, -1):                                    # offset-angle direction
        c, sn = np.cos(sg * beta), np.sin(sg * beta)
        a_ = np.stack([c * s[:, 0] - sn * s[:, 1], sn * s[:, 0] + c * s[:, 1]], 1)
        u = np.stack([-a_[:, 1], a_[:, 0]], 1)            # lateral axis of cartridge
        u *= np.where(np.sum(u * er, 1) < 0, -1.0, 1.0)[:, None]   # outward = R wall
        dg = np.arctan2(np.sum(u * et, 1), np.sum(u * er, 1))
        err = np.max(np.abs(np.abs(dg) - np.abs(alpha)))
        if best is None or err < best[0]:
            best = (err, dg)
    return np.degrees(best[1]), np.degrees(alpha)


def geo_error(r_mm, P):
    """Geometric tracking error in the textbook sign, which is taken to mean R leads
    (see module docstring). 'Reverse geometry sign' flips it for a left-hand arm
    or swapped channel wiring."""
    sign = -1.0 if P.get("flip_geo") else 1.0
    return sign * arm_geometry(r_mm, P["eff_length"], P["pivot_spindle"], P["offset_angle"])[0]


def analyse(path, P, progress=None):
    """Block-wise analysis of a stereo file on disk. Returns a result dict."""
    with sf.SoundFile(path) as fh:
        fs, nfr, nch = fh.samplerate, fh.frames, fh.channels
        if nch < 2:
            raise ValueError("The file must be stereo (two channels).")
        i0 = int(P["start"] * fs)
        i1 = nfr if P["end"] <= 0 else min(nfr, int(P["end"] * fs))
        n = int(P["block"] * fs)
        nb = (i1 - i0) // n
        if nb < 1:
            raise ValueError("Analysed span is shorter than one block.")
        rows, acc_xy, acc_xx, acc_yy, f_axis = [], 0, 0, 0, None
        maxlag = P["max_lag_us"] * 1e-6
        for b in range(nb):
            fh.seek(i0 + b * n)
            d = fh.read(n, dtype="float64", always_2d=True)
            l, r = d[:, 0], d[:, 1]
            del d
            rms_db = 20 * np.log10(max(np.sqrt(np.mean((l ** 2 + r ** 2) / 2)), 1e-12))
            if progress:
                progress.progress((b + 1) / nb, text=f"Block {b + 1} / {nb}")
            if rms_db < P["silence_db"]:
                continue
            f, pxy, pxx, pyy = csd_block(l, r, fs)
            f_axis = f
            coh = coherence(pxy, pxx, pyy)
            m = (f >= P["fmin"]) & (f <= P["fmax"])
            coh_bb = float(np.sum(coh[m] * pxx[m]) / np.sum(pxx[m]))
            row = {"time_s": P["start"] + (b + 0.5) * P["block"], "level_dbfs": rms_db,
                   "coh": coh_bb,
                   "level_R_minus_L_db": 10 * np.log10(np.sum(pyy[m]) / np.sum(pxx[m]))}
            ok = coh_bb >= P["min_coh"]
            # positive = R leads (sign flipped from t_R - t_L)
            row["time_lead_us"] = (-gcc_delay(f, pxy, coh, fs, P["fmin"], P["fmax"], maxlag) * 1e6
                                   if ok else np.nan)
            for fc in BANDS:
                bm = (f >= fc / np.sqrt(2)) & (f < fc * np.sqrt(2))
                bc = float(np.sum(coh[bm] * pxx[bm]) / np.sum(pxx[bm])) if np.any(bm) else 0.0
                row[f"phase_{fc}"] = (np.degrees(np.angle(np.sum(pxy[bm])))
                                      if bc >= P["min_coh"] else np.nan)
            rows.append(row)
            if ok:
                acc_xy, acc_xx, acc_yy = acc_xy + pxy, acc_xx + pxx, acc_yy + pyy
            del l, r
        gc.collect()
    if not rows:
        raise ValueError("No block above the silence threshold.")

    # radius and tracking error per block
    t0 = P["t_outer"]
    t1 = P["t_inner"] if P["t_inner"] > 0 else i1 / fs
    w = P["contact_width_um"] * 1e-6
    for r_ in rows:
        r_["radius_mm"] = P["r_outer"] + (P["r_inner"] - P["r_outer"]) * (r_["time_s"] - t0) / (t1 - t0)
        v = 2 * np.pi * r_["radius_mm"] * 1e-3 * P["rpm"] / 60
        sd = (r_["time_lead_us"] - P["static_offset_us"]) * 1e-6 * v / w
        r_["track_err_deg"] = (np.degrees(np.arcsin(sd))
                               if np.isfinite(sd) and abs(sd) <= 1 else np.nan)
        if P["use_arm"]:
            r_["track_err_geo_deg"] = float(geo_error([r_["radius_mm"]], P)[0])

    spec = None
    if not np.isscalar(acc_xy):
        spec = (f_axis, np.degrees(np.angle(acc_xy)), coherence(acc_xy, acc_xx, acc_yy))
    return {"rows": rows, "spec": spec, "fs": fs, "duration": nfr / fs, "t1": t1}


def summarise(res, P):
    rows = res["rows"]
    t = np.array([r["time_s"] for r in rows])
    dly = np.array([r["time_lead_us"] for r in rows])
    rad = np.array([r["radius_mm"] for r in rows])
    te = np.array([r["track_err_deg"] for r in rows])
    good = np.isfinite(dly)
    S = {"n_blocks": len(rows), "n_good": int(good.sum())}
    if good.sum():
        S.update(median=float(np.median(dly[good])), mean=float(dly[good].mean()),
                 std=float(dly[good].std()), mn=float(dly[good].min()), mx=float(dly[good].max()),
                 samples=float(np.median(dly[good]) * 1e-6 * res["fs"]))
        if good.sum() > 2:
            S["drift"] = float(np.polyfit(t[good], dly[good], 1)[0] * 60)
    S["bands"] = []
    for fc in BANDS:
        ph = np.array([r[f"phase_{fc}"] for r in rows])
        if np.isfinite(ph).any():
            S["bands"].append((fc, float(np.nanmedian(ph)), float(np.nanstd(ph))))
    S["table"] = []
    if np.isfinite(te).any():
        for rt in np.linspace(P["r_outer"], P["r_inner"], 6):
            j = int(np.argmin(np.abs(rad - rt)))
            if np.isfinite(te[j]):
                S["table"].append((rad[j], te[j], rows[j].get("track_err_geo_deg", np.nan)))
    if P["use_arm"] and good.sum() > 2:
        gd = np.array([r["track_err_geo_deg"] for r in rows])
        w = P["contact_width_um"] * 1e-6
        pred = w * np.sin(np.radians(gd)) / (2 * np.pi * rad * 1e-3 * P["rpm"] / 60) * 1e6
        A = np.stack([np.ones(good.sum()), pred[good]], 1)
        (c0, k), *_ = np.linalg.lstsq(A, dly[good], rcond=None)
        S["fit"] = (float(c0), float(k), float(k * P["contact_width_um"]),
                    float((dly[good] - A @ np.array([c0, k])).std()))
    return S


# ---------------------------------------------------------------- plotting
def make_fig(res, P, fname):
    rows, spec = res["rows"], res["spec"]
    t = np.array([r["time_s"] for r in rows])
    dly = np.array([r["time_lead_us"] for r in rows])
    rad = np.array([r["radius_mm"] for r in rows])
    te = np.array([r["track_err_deg"] for r in rows])
    plt.rcParams.update({"font.size": BASE_FONT, "axes.edgecolor": GRID, "axes.labelcolor": SUB,
                         "xtick.color": SUB, "ytick.color": SUB, "text.color": FG,
                         "axes.facecolor": BG, "figure.facecolor": BG})
    fig = plt.figure(figsize=(14, 14))
    gs = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.22, top=0.90, bottom=0.07,
                          left=0.07, right=0.97)
    ax = [[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
          [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]]
    axt = fig.add_subplot(gs[2, :])

    def style(x, title, xl, yl):
        x.set_title(title, loc="left", fontsize=BASE_FONT, color=FG)
        x.set_xlabel(xl)
        x.set_ylabel(yl)
        x.grid(True, color=GRID, lw=0.8)
        x.set_axisbelow(True)
        for s_ in ("top", "right"):
            x.spines[s_].set_visible(False)

    x = ax[0][0]
    x.plot(t, dly, color=BLUE, lw=1.6)
    if np.isfinite(dly).any():
        x.axhline(np.nanmedian(dly), color=SUB, lw=1, ls="--")
    x.axhline(0, color=GRID, lw=1.4)
    style(x, "Time R − L  (positive = R leads)", "time (s)", "µs")
    x.invert_xaxis()
    if P.get("ylim_time"):
        x.set_ylim(*P["ylim_time"])

    x = ax[0][1]
    for fc, c in zip(BANDS, BAND_COLORS):
        ph = np.array([r_[f"phase_{fc}"] for r_ in rows])
        x.plot(t, ph, color=c, lw=1.4)
        v = np.isfinite(ph)
        if v.any():
            x.text(t[v][0], ph[v][0], f"{fc / 1000:g} k " if fc >= 1000 else f"{fc} ",
                   color=FG, fontsize=BASE_FONT - 4, va="center", ha="right")
    x.axhline(0, color=GRID, lw=1.4)
    style(x, "Phase R − L by octave band  (positive = R leads)", "time (s)", "degrees")
    x.invert_xaxis()
    lo, hi = x.get_xlim()
    x.set_xlim(lo, hi - 0.05 * abs(lo - hi))
    if P.get("ylim_phase"):
        x.set_ylim(*P["ylim_phase"])

    if spec is not None:
        f, ph, coh = spec
        m = (f >= 100) & (f <= 16000)
        x = ax[1][0]
        x.semilogx(f[m], ph[m], color=BLUE, lw=1.3)
        x.axhline(0, color=GRID, lw=1.4)
        style(x, "Record-average phase R − L", "frequency (Hz)", "degrees")
        x = ax[1][1]
        x.semilogx(f[m], coh[m], color=BLUE, lw=1.3)
        x.axhline(P["min_coh"], color=SUB, lw=1, ls="--")
        x.set_ylim(0, 1.02)
        style(x, "Record-average coherence", "frequency (Hz)", "γ²")

    axt.plot(rad, te, color=BLUE, lw=1.6, marker="o", ms=3.5)
    if np.isfinite(te).any():
        j = int(np.nanargmax(rad))
        axt.text(rad[j], te[j], "from time offset ", color=FG, fontsize=BASE_FONT - 3,
                 va="bottom", ha="right")
    if P["use_arm"]:
        rr = np.linspace(P["r_inner"], P["r_outer"], 200)
        g = geo_error(rr, P)
        axt.plot(rr, g, color=ORANGE, lw=1.6)
        axt.text(rr[0], g[0], " arm geometry", color=FG, fontsize=BASE_FONT - 3, va="center")
    axt.axhline(0, color=GRID, lw=1.4)
    axt.set_xlim(60, 150)
    if P.get("ylim_track"):
        axt.set_ylim(*P["ylim_track"])
    style(axt, "Horizontal tracking error vs groove radius  (positive = R leads)",
          "groove radius (mm)", "degrees")

    desc = (f"{P['rpm']:.2f} rpm · r {P['r_outer']:g} → {P['r_inner']:g} mm · "
            f"block {P['block']:g} s · {P['fmin']:g}–{P['fmax']:g} Hz · "
            f"contact width {P['contact_width_um']:g} µm"
            + (f" · arm L={P['eff_length']:g} P2S={P['pivot_spindle']:g} β={P['offset_angle']:g}°"
               if P["use_arm"] else ""))
    fig.suptitle(f"{fname}\n{desc}", fontsize=BASE_FONT, color=FG, y=0.975)
    fig.text(0.01, 0.01, f"{APP_NAME} · {SCRIPT_NAME} app.py REV{REV}",
             fontsize=BASE_FONT - 4, color=SUB)
    return fig


def csv_bytes(res, kind):
    out = io.StringIO()
    if kind == "blocks":
        cols = list(res["rows"][0].keys())
        out.write(",".join(cols) + "\n")
        for r_ in res["rows"]:
            out.write(",".join(f"{r_.get(c, float('nan')):.5g}" for c in cols) + "\n")
    else:
        f, ph, coh = res["spec"]
        out.write("freq_hz,phase_deg,coherence\n")
        for a, b, c in zip(f, ph, coh):
            out.write(f"{a:.2f},{b:.3f},{c:.4f}\n")
    return out.getvalue().encode()


# ---------------------------------------------------------------- UI
def main():
    st.set_page_config(page_title=APP_NAME, layout="wide")
    st.title(APP_NAME)
    st.caption(f"{SCRIPT_NAME}  ·  app.py REV{REV}  ·  L/R time, phase and horizontal tracking "
               f"error from a mono test record  ·  R − L, positive = R leads")

    def yrange(label, lo, hi, key):
        """Optional fixed Y range for one plot; returns (min, max) or None for auto."""
        if not st.checkbox(f"Fixed Y range: {label}", key=key + "_on"):
            return None
        c1, c2 = st.columns(2)
        a = c1.number_input("min", value=lo, step=0.5, key=key + "_lo")
        b = c2.number_input("max", value=hi, step=0.5, key=key + "_hi")
        return (a, b) if b > a else None

    with st.sidebar:
        st.header("Record")
        rpm_choice = st.selectbox("Speed", ["33.33 rpm", "45 rpm", "78 rpm", "custom"])
        rpm = {"33.33 rpm": 100 / 3, "45 rpm": 45.0, "78 rpm": 78.26}.get(rpm_choice)
        if rpm is None:
            rpm = st.number_input("rpm", 10.0, 120.0, 33.33, 0.01)
        r_outer = st.number_input("Groove radius at outer time (mm)", 30.0, 160.0, 144.0, 0.5)
        r_inner = st.number_input("Groove radius at inner time (mm)", 30.0, 160.0, 64.0, 0.5)
        t_outer = st.number_input("File time at outer radius (s)", 0.0, 100000.0, 0.0, 1.0)
        t_inner = st.number_input("File time at inner radius (s)  [0 = end of analysed span]",
                                  0.0, 100000.0, 0.0, 1.0)
        st.header("Analysis")
        block = st.number_input("Block length (s)", 2.0, 120.0, 20.0, 1.0)
        start = st.number_input("Analyse from (s)", 0.0, 100000.0, 0.0, 1.0)
        end = st.number_input("Analyse to (s)  [0 = end of file]", 0.0, 100000.0, 0.0, 1.0)
        contact_w = st.number_input("Contact width across groove (µm)", 5.0, 80.0, 25.0, 0.5,
                                    help="Distance between the two groove-wall contact points. "
                                         "About 25 µm for a 0.7 mil tip in a 90° groove.")
        static_off = st.number_input("Known static channel offset (µs, positive = R leads)",
                                     -50.0, 50.0, 0.0, 0.1,
                                     help="E.g. measured with a loopback test. Subtracted before "
                                          "the tracking angle is computed.")
        with st.expander("Advanced"):
            fmin = st.number_input("Delay band low (Hz)", 50.0, 5000.0, 300.0, 50.0)
            fmax = st.number_input("Delay band high (Hz)", 1000.0, 20000.0, 8000.0, 500.0)
            min_coh = st.slider("Minimum coherence", 0.5, 0.99, 0.80, 0.01)
            silence_db = st.number_input("Silence threshold (dBFS)", -120.0, -20.0, -60.0, 1.0)
            max_lag = st.number_input("Maximum delay searched (µs)", 50.0, 2000.0, 500.0, 50.0)
        st.header("Tonearm geometry (optional)")
        use_arm = st.checkbox("Overlay arm geometry and fit")
        eff_len = st.number_input("Effective length (mm)", 150.0, 400.0, 239.39, 0.01)
        p2s = st.number_input("Pivot to spindle (mm)", 150.0, 400.0, 222.10, 0.01)
        beta = st.number_input("Offset angle (deg)", 0.0, 40.0, 22.98, 0.01)
        flip_geo = st.checkbox("Reverse geometry sign",
                               help="Tick if the fitted scale k comes out negative "
                                    "(left-hand arm, swapped channel wiring).")
        st.header("Plot Y ranges")
        ylim_track = yrange("tracking error (deg)", -5.0, 5.0, "yt")
        ylim_time = yrange("time R − L (µs)", -10.0, 10.0, "ytm")
        ylim_phase = yrange("band phase (deg)", -10.0, 10.0, "yph")

    P = dict(rpm=rpm, r_outer=r_outer, r_inner=r_inner, t_outer=t_outer, t_inner=t_inner,
             block=block, start=start, end=end, contact_width_um=contact_w,
             static_offset_us=static_off, fmin=fmin, fmax=fmax, min_coh=min_coh,
             silence_db=silence_db, max_lag_us=max_lag, use_arm=use_arm,
             eff_length=eff_len, pivot_spindle=p2s, offset_angle=beta, flip_geo=flip_geo,
             ylim_track=ylim_track, ylim_time=ylim_time, ylim_phase=ylim_phase)

    up = st.file_uploader("Stereo recording of a MONO record (WAV or FLAC)", type=["wav", "flac"])
    with st.expander("Method and limits"):
        st.markdown(
            "**Convention.** Everything is R minus L and positive means R leads: "
            "phase = arg(R·conj(L)), time = t_L − t_R, and for a pure time offset "
            "phase = +360·f·time.\n\n"
            "**Time and phase** are measured from the L/R cross-spectrum of each block, "
            "weighted by coherence. Blocks with low coherence (silence, clicks, run-out) are skipped.\n\n"
            "**Tracking error (experimental model).** The two groove-wall contact points are "
            "about 25 µm apart across the stylus. A horizontal tracking error d rotates that axis "
            "and shifts the contact points by w·sin d along the groove, so the channels read "
            "the same modulation w·sin d / v apart in time (v = groove speed at that radius). "
            "The angle shown is sin d = time · v / w. It assumes that all of the L/R "
            "time difference comes from tracking geometry. Azimuth error, cartridge and "
            "electronic differences, and your sound card add to it. The fitted offset shows the "
            "part that does not follow the arm geometry, and a fitted scale far from 1 means the "
            "model or the contact width is wrong.\n\n"
            "**Radius vs time** is assumed linear between the two radii you enter (constant groove "
            "pitch). Real records vary the pitch with the programme, so the radius can be off by a "
            "millimetre or two.\n\n"
            "**Geometry sign.** The tracking error is drawn with the textbook sign (positive beyond "
            "the outer null, negative between the nulls, positive inside the inner null), and a "
            "positive error is taken to mean R leads. This coupling was set from measured data and "
            "is not derived from first principles. The fitted scale k should be positive; if it is "
            "negative, tick *Reverse geometry sign*. A very small angle gives a very small delay: "
            "5° at r = 100 mm is only about 6 µs.")

    if up is None:
        st.info("Upload a stereo recording of a mono record, enter the groove radius at the "
                "start and end of the analysed span, and press Analyse.")
        return
    st.write(f"**{up.name}** · {up.size / 1e6:.1f} MB")
    if not st.button("Analyse", type="primary"):
        return

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(up.name)[1] or ".wav",
                                         delete=False) as fh:
            shutil.copyfileobj(up, fh, length=8 * 1024 * 1024)
            tmp = fh.name
        bar = st.progress(0.0, text="Analysing")
        res = analyse(tmp, P, bar)
        bar.empty()
    except Exception as e:                                  # noqa: BLE001
        st.error(f"Analysis failed: {e}")
        return
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)

    S = summarise(res, P)
    st.subheader(f"{up.name}  ·  {SCRIPT_NAME} REV{REV}")
    st.caption(f"{res['fs']} Hz, {res['duration']:.1f} s, {S['n_blocks']} blocks of {P['block']:g} s "
               f"used, {S['n_good']} with coherence ≥ {P['min_coh']:g}")
    if "median" in S:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Median time (R leads +)", f"{S['median']:+.2f} µs",
                  f"{S['samples']:+.3f} samples", delta_color="off")
        c2.metric("Spread (std)", f"{S['std']:.2f} µs", f"{S['mn']:+.2f} … {S['mx']:+.2f}",
                  delta_color="off")
        c3.metric("Drift across span", f"{S.get('drift', float('nan')):+.3f} µs/min")
        ph1k = [b for b in S["bands"] if b[0] == 1000]
        c4.metric("Phase @ 1 kHz", f"{ph1k[0][1]:+.2f}°" if ph1k else "n/a")

    fig = make_fig(res, P, up.name)
    st.pyplot(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close("all")

    left, right = st.columns(2)
    with left:
        st.markdown("**Phase R − L by octave band (median over the span)**")
        st.table([{"band (Hz)": b[0], "median (deg)": f"{b[1]:+.2f}", "std (deg)": f"{b[2]:.2f}"}
                  for b in S["bands"]])
    with right:
        st.markdown("**Tracking error vs radius (positive = R leads)**")
        tab = []
        for rr_, m_, g_ in S["table"]:
            row = {"radius (mm)": f"{rr_:.1f}", "measured (deg)": f"{m_:+.2f}"}
            if P["use_arm"]:
                row["geometric (deg)"] = f"{g_:+.2f}"
            tab.append(row)
        st.table(tab)
        if "fit" in S:
            c0, k, weff, rms = S["fit"]
            st.write(f"Fit: measured = offset + k · geometric. Offset **{c0:+.2f} µs**, "
                     f"k **{k:.2f}** (effective contact width {weff:.1f} µm), "
                     f"residual rms {rms:.2f} µs.")

    d1, d2, d3 = st.columns(3)
    stem = os.path.splitext(up.name)[0]
    d1.download_button("Plot (PNG)", buf.getvalue(), f"{stem}_timing.png", "image/png")
    d2.download_button("Per-block data (CSV)", csv_bytes(res, "blocks"), f"{stem}_blocks.csv",
                       "text/csv")
    if res["spec"] is not None:
        d3.download_button("Average spectrum (CSV)", csv_bytes(res, "spectrum"),
                           f"{stem}_spectrum.csv", "text/csv")
    st.caption(f"{APP_NAME} · {SCRIPT_NAME} app.py REV{REV}")
    del res, fig, buf
    gc.collect()


if __name__ == "__main__":
    main()
