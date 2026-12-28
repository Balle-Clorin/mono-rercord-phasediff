"""
Mono record: L/R channel timing, phase and horizontal tracking error  (Streamlit)

A mono record carries the same signal in both channels, so any systematic
difference between L and R is channel skew: timing, phase, level.

Sign convention (everything is R minus L, positive = R LEADS):
    phase          = arg(R * conj(L))                 positive -> R leads in phase
    time           = t_L - t_R                        positive -> R arrives earlier
    tracking error = same sign as time and phase      positive -> R leads
    for a pure time offset:  phase = +360 * f * time

Automatic estimator (no mode switch: music, pink noise or a single tone):
per block, Welch cross-spectrum of L and R (Hann, 50 % overlap, 8192 points).
  1. coarse time: GCC with maximum-likelihood weights g2/(1-g2) (g2 = coherence),
     searched within +-max-lag, parabolic peak;
  2. fine time: weighted least-squares fit of the residual phase vs frequency through
     the origin, each bin weighted by 2*n_eff*g2/(1-g2) (inverse phase variance).
     Bins with a strong, coherent signal dominate, noise-only bins count for almost
     nothing, so a single tone, pink noise or music all give one estimate.
  The same weights give the estimate's standard error sigma, and a block is only
  accepted if its sigma is below --max-sigma and its signal match is above --min-coh.
  3. phase per octave band (time plot) and per third-octave band (record average).
A pure tone is unambiguous only within half a period (+-500 us at 1 kHz, +-159 us at
3.15 kHz); tones above about 5 kHz are not reliable.
The file is read block by block with soundfile, so a 30 minute 48 kHz side needs only
a few tens of MB of working memory for the audio.

Frequency sweep mode (REV8): the instantaneous frequency is tracked frame by frame from the signal itself
(a constant lead-in tone such as 1 kHz is recognised automatically, no sweep law is assumed).  Only the
fundamental is measured, so harmonics cannot disturb the phase.  Phase R-L and the time lead
(phase / (360 f)) are shown against frequency; a pure delay is a straight phase line through the origin
(constant lead), a fixed phase error is a constant phase (lead falling as 1/f).  Optional delay compensation
subtracts 360*f*delay (a known static offset, or a robust fit, optionally with a constant phase term).

Tracking error model (experimental, see the "Method and limits" box in the app):
the two groove-wall contact points are w apart across the stylus.  A horizontal
tracking error d rotates that axis, displacing the contact points by w*sin(d)
ALONG the groove, so the channels read the same modulation w*sin(d)/v apart in
time (v = groove speed at that radius).  Hence sin(d) = lead * v / w.
Sign: the geometric error is drawn with the textbook sign (positive beyond the outer
null, negative between the nulls, positive inside the inner null) and a positive
error is taken to mean R leads.  That coupling was set from measured data, it is
not derived from first principles: if the measured curve runs opposite to the theoretical one,
tick "Reverse geometry sign" (left-hand arm, swapped wiring).
Radius vs time is taken as linear between the two radii you enter (constant
groove pitch).  Optional: the tonearm geometry curve is overlaid and, on request, its geometry
parameters are fitted to the measured tracking angle (contact width and static offset stay as set in the sidebar
unless "Also fit the static offset" is ticked).
"""
import base64
import gc
import io
import os
import shutil
import tempfile
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy import signal

# ---------------------------------------------------------------- constants
SCRIPT_NAME = "mono_lp_channel_timing"
REV = 8          # REV8: frequency sweep mode (tracked frequency, phase and lead against frequency, delay compensation); REV7: fit the manual arm curve to the data (static offset only fitted on request); REV6: two arm-geometry curves, SME V optimal and manual; REV5: robust phase fit, harmonic and distortion bins are rejected; REV4: optional smoothing of the tracking-error plot; REV3: record presets; REV2: level-weighted estimator
RECORD_PRESETS = {                       # name: (outer radius mm, inner radius mm)
    "AP Ellington Masterpieces, side 1": (144.0, 64.0),
    "Sperling 1 kHz": (146.0, 57.5),
    "ClearAudio Trackability 3150 Hz": (127.0, 69.0),
}
def theory_at(r, T):
    """Theoretical tracking error (deg) at radius r (mm) by linear interpolation; NaN outside the table range."""
    if T is None or not np.isfinite(r) or r < T[0][0] or r > T[0][-1]:
        return float("nan")
    return float(np.interp(r, T[0], T[1]))


SWEEP_PRESETS = {                        # frequency sweep tracks: name: (outer radius mm, inner radius mm)
    "ClearAudio TRS-1007, track 3: 1 kHz pilot + sweep 20 Hz - 20 kHz (in phase)": (132.0, 127.0),
    "ClearAudio TRS-1007, track 4: 1 kHz pilot + sweep 20 Hz - 20 kHz (out of phase)": (126.0, 120.5),
}
CUSTOM_RECORD = "Custom (enter radii)"
APP_NAME = "Mono record channel timing"
BASE_FONT = 13
BANDS = [250, 500, 1000, 2000, 4000, 8000]          # octave band centres, Hz
THIRDS = 1000.0 * 10 ** (np.arange(-13, 13) / 10)   # third-octave centres 50 Hz ... 15.8 kHz
NPERSEG = 8192
UP = 16                                             # cross-correlation upsampling

BG, FG, SUB, GRID = "#1e1e1e", "#efefef", "#9c9c9c", "#3a3a3a"
BLUE, ORANGE = "#338ced", "#e76624"
GREEN = "#5fbf6a"
# Theoretical optimal geometry, SME V: effective length, pivot to spindle (overhang 17.80), offset angle
SME_V = dict(name="SME V", eff_length=233.15, pivot_spindle=215.35, offset_angle=23.64)
BAND_COLORS = ["#2a5f9e", "#2f74c0", "#338ced", "#5ea6f2", "#8dbff6", "#bcd7f7"]  # 250 Hz -> 8 kHz


# ---------------------------------------------------------------- DSP core
def csd_block(l, r, fs):
    kw = dict(window="hann", nperseg=NPERSEG, noverlap=NPERSEG // 2)
    f, pxy = signal.csd(l, r, fs, **kw)
    _, pxx = signal.welch(l, fs, **kw)
    _, pyy = signal.welch(r, fs, **kw)
    return f, pxy, pxx, pyy


def band_phase(f, pxy, pxx, pyy, fc, half_width):
    """Phase R-L (deg, positive = R leads) and signal match of one band."""
    bm = (f >= fc / half_width) & (f < fc * half_width)
    if not np.any(bm):
        return np.nan, 0.0
    sxy, sxx, syy = np.sum(pxy[bm]), np.sum(pxx[bm]), np.sum(pyy[bm])
    return float(np.degrees(np.angle(sxy))), float(np.abs(sxy) ** 2 / max(sxx * syy, 1e-30))


def estimate_lead(f, pxy, pxx, pyy, fs, n_seg, P):
    """Time lead of R over L (positive = R earlier) from one block's cross-spectrum.
    Works for music, noise and a single tone; returns (lead_s, sigma_s, signal_match, level_db)."""
    m = (f >= P["fmin"]) & (f <= P["fmax"])
    g2 = np.clip(np.abs(pxy) ** 2 / np.maximum(pxx * pyy, 1e-30), 0.0, 0.9995)
    amp = (pxx * pyy) ** 0.5                                # level weighting: a bin that stands out
    logA = np.log(np.maximum(amp, 1e-30))                   # from its spectral neighbourhood (a tone,
    cs = np.concatenate([[0.0], np.cumsum(logA)])           # a strong partial) outvotes broadband
    ii = np.arange(len(f))                                  # coherent junk (clicks, harmonics), while a
    hh = np.maximum(3, (0.25 * ii).astype(int))             # smooth music spectrum stays unweighted
    lo_, hi_ = np.clip(ii - hh, 0, len(f) - 1), np.clip(ii + hh, 0, len(f) - 1)
    amp = np.exp(P.get("amp_exp", 1.0) * (logA - (cs[hi_ + 1] - cs[lo_]) / (hi_ - lo_ + 1)))
    ml = g2 / (1.0 - g2) * amp                                   # maximum-likelihood weight
    # 1. coarse: GCC with ML weights, unit-magnitude phase, searched within +-max-lag
    C = np.where(m, ml, 0.0) * pxy / np.maximum(np.abs(pxy), 1e-30)
    n = NPERSEG * UP
    spec = np.zeros(n // 2 + 1, dtype=complex)
    spec[: len(C)] = C
    cc = np.fft.irfft(spec, n=n)
    k = int(P["max_lag_us"] * 1e-6 * fs * UP)
    idx = np.arange(-k, k + 1)
    seg = cc[idx % n]
    i = int(np.argmax(seg * (1.0 - 0.02 * np.abs(idx) / max(k, 1))))   # tiny prior to zero lag
    off = 0.0
    if 0 < i < len(seg) - 1:
        a_, b_, c_ = seg[i - 1], seg[i], seg[i + 1]
        den = a_ - 2 * b_ + c_
        off = 0.5 * (a_ - c_) / den if den != 0 else 0.0
    tau0 = ((idx[i] + off) / (fs * UP)) * -1.0             # GCC gives t_R - t_L; lead = -that
    # 2. fine: weighted LS of the residual phase vs frequency through the origin
    wi = 2.0 * 0.75 * n_seg * g2 / (1.0 - g2) * amp              # inverse phase variance per bin
    d = np.angle(pxy * np.exp(-2j * np.pi * f * tau0))
    den = np.sum(wi[m] * f[m] ** 2)
    if den <= 0:
        return np.nan, np.inf, 0.0, np.nan
    # robust: bins whose phase disagrees with the consensus delay (harmonic/tracking distortion
    # products, which are not a common signal in L and R) are down-weighted (Tukey biweight)
    sd_bin = 1.0 / np.sqrt(np.maximum(wi, 1e-12))                 # phase std per bin (rad)
    cut = np.maximum(5.0 * sd_bin, np.radians(20.0))
    # starting point: the delay that the largest total weight of bins agrees with
    # (the GCC peak can sit on a strong distortion harmonic instead of the fundamental)
    mi = np.where(m)[0]
    mi = mi[np.argsort(wi[mi])[::-1][:1500]]
    cand = np.arange(-P["max_lag_us"], P["max_lag_us"] + 1e-9, 0.5) * 1e-6 - tau0
    rr = np.angle(np.exp(1j * (d[mi][None, :] - 2 * np.pi * f[mi][None, :] * cand[:, None])))
    sc = np.sum(wi[mi][None, :] * (1.0 - np.clip(np.abs(rr) / cut[mi][None, :], 0, 1) ** 2) ** 2, axis=1)
    delta = float(cand[int(np.argmax(sc))])
    r0 = np.angle(np.exp(1j * (d - 2 * np.pi * f * delta)))
    wr = wi * (1.0 - np.clip(np.abs(r0) / cut, 0.0, 1.0) ** 2) ** 2
    for _ in range(8):
        den_r = np.sum(wr[m] * f[m] ** 2)
        if den_r <= 0:
            break
        new_delta = float(np.sum(wr[m] * d[m] * f[m]) / (2 * np.pi * den_r))
        r = np.angle(np.exp(1j * (d - 2 * np.pi * f * new_delta)))
        u = np.clip(np.abs(r) / cut, 0.0, 1.0)
        wr = wi * (1.0 - u ** 2) ** 2
        if abs(new_delta - delta) < 1e-10:
            delta = new_delta
            break
        delta = new_delta
    den = np.sum(wr[m] * f[m] ** 2)
    if den <= 0:
        return np.nan, np.inf, 0.0, np.nan
    lead = tau0 + delta
    sigma = 1.0 / (2 * np.pi * np.sqrt(den))
    match = float(np.sum(pxx[m] * g2[m]) / max(np.sum(pxx[m]), 1e-30))
    level = float(10 * np.log10(max(np.sum(pyy[m]), 1e-30) / max(np.sum(pxx[m]), 1e-30)))
    return lead, float(sigma), match, level


def smooth_curve(y, n, kind="median"):
    """Running median or mean over n blocks (odd). NaN-aware; the window shrinks symmetrically
    at the two ends so the end points are not pulled inwards. n <= 1 returns y unchanged."""
    y = np.asarray(y, dtype=float)
    n = int(n)
    if n <= 1:
        return y
    h, out = n // 2, np.full_like(y, np.nan)
    f = np.nanmedian if kind == "median" else np.nanmean
    for i in range(len(y)):
        if not np.isfinite(y[i]):
            continue
        k = min(h, i, len(y) - 1 - i)
        seg = y[i - k:i + k + 1]
        out[i] = f(seg[np.isfinite(seg)])
    return out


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


def arm_nulls(L, D, beta_deg):
    """Groove radii (mm) where the textbook tracking error is zero."""
    r = np.linspace(40, 160, 2401)
    a = arm_geometry(r, L, D, beta_deg)[1]
    idx = np.where(np.sign(a[:-1]) * np.sign(a[1:]) < 0)[0]
    return [float(r[i] - a[i] * (r[i + 1] - r[i]) / (a[i + 1] - a[i])) for i in idx]


def geo_error(r_mm, P, arm="manual"):
    """Geometric tracking error in the textbook sign, which is taken to mean R leads
    (see module docstring). 'Reverse geometry sign' flips it for a left-hand arm
    or swapped channel wiring."""
    sign = -1.0 if P.get("flip_geo") else 1.0
    if arm == "sme":
        return sign * arm_geometry(r_mm, SME_V["eff_length"], SME_V["pivot_spindle"], SME_V["offset_angle"])[0]
    return (sign * arm_geometry(r_mm, P["eff_length"], P["pivot_spindle"], P["offset_angle"])[0]
            + float(P.get("angle_offset_deg", 0.0)))


def geo_err_params(r_mm, L, D, beta, flip=False, dang=0.0):
    """Geometric tracking error (deg, sign as geo_error) for explicit arm parameters, plus a constant angle offset."""
    return (-1.0 if flip else 1.0) * arm_geometry(r_mm, L, D, beta)[0] + dang


NULL_WINDOWS = ((55.0, 90.0), (100.0, 145.0))      # plausible inner / outer null radii (mm)


def closed_nulls(L, D, beta_deg):
    """Null radii of the textbook error: r = L sin(b) +- sqrt(D^2 - L^2 cos^2(b)); None if there are none."""
    b = np.radians(beta_deg)
    disc = D ** 2 - (L * np.cos(b)) ** 2
    if disc < 0:
        return None
    return L * np.sin(b) - np.sqrt(disc), L * np.sin(b) + np.sqrt(disc)


def fit_arm(rad, lead_us, P, free=("overhang", "angle"), fit_offset=True, plausible=True, fit_dang=False):
    """Fit arm geometry to the measured tracking angle IN DEGREES (the plotted quantity).
    measured angle = asin((lead - c0) * v / w),  model = geometric error E(r; L, D, beta).
    free: any of 'overhang' (pivot to spindle D), 'angle' (offset angle), 'length' (effective length).
    The contact width w is taken from the settings and stays fixed. c0 is the static offset in us
    (fitted when fit_offset, otherwise the value given). Residuals are squared (least squares).
    fit_dang: also fit a constant angle offset dang (deg), the sum of cartridge and record HTA error, added to
    the geometric curve.  It is degenerate with the offset angle (a different offset angle shifts the whole curve
    by a constant), so the caller must not free both.
    Returns dict(L, D, beta, offset_us, dang, rms_deg, rms0_deg, sd, n, nulls, edge, plausible) or None."""
    from scipy.optimize import least_squares
    rad, lead_us = np.asarray(rad, float), np.asarray(lead_us, float)
    ok = np.isfinite(rad) & np.isfinite(lead_us)
    if ok.sum() < 6 or (not free and not fit_offset and not fit_dang):
        return None
    r, y = rad[ok], lead_us[ok]
    v = 2 * np.pi * r * 1e-3 * P["rpm"] / 60
    w = P["contact_width_um"] * 1e-6
    flip = bool(P.get("flip_geo"))
    L0, D0, B0, static0 = P["eff_length"], P["pivot_spindle"], P["offset_angle"], P["static_offset_us"]
    dang0 = float(P.get("angle_offset_deg", 0.0))
    geo = lambda rr, L, D, B, dg=0.0: geo_err_params(rr, L, D, B, flip, dg)

    def unpack(x):
        i, L, D, B = 0, L0, D0, B0
        if "length" in free:
            L = x[i]; i += 1
        if "overhang" in free:
            D = L - x[i]; i += 1
        elif "length" in free:
            D = D0 - (L0 - L)
        if "angle" in free:
            B = x[i]; i += 1
        dg = dang0
        if fit_dang:
            dg = x[i]; i += 1
        return L, D, B, (x[i] if fit_offset else static0), dg

    def meas_deg(c0):
        return np.degrees(np.arcsin(np.clip((y - c0) * 1e-6 * v / w, -1.0, 1.0)))

    def penalty(L, D, B):
        if not plausible:
            return 0.0
        nl = closed_nulls(L, D, B)
        if nl is None:
            return 5.0
        (a1, b1), (a2, b2) = NULL_WINDOWS
        n1, n2 = nl
        return 0.05 * (max(0, a1 - n1) + max(0, n1 - b1) + max(0, a2 - n2) + max(0, n2 - b2))   # deg per mm

    def resid(x):
        L, D, B, c0, dg = unpack(x)
        return np.append(meas_deg(c0) - geo(r, L, D, B, dg), penalty(L, D, B))

    names = [f for f in ("length", "overhang", "angle") if f in free]
    lo, hi, base = [], [], []
    if "length" in free:
        lo.append(150.0); hi.append(400.0); base.append(L0)
    if "overhang" in free:
        lo.append(0.0); hi.append(45.0); base.append(L0 - D0)
    if "angle" in free:
        lo.append(5.0); hi.append(45.0); base.append(B0)
    if fit_dang:
        lo.append(-15.0); hi.append(15.0); base.append(dang0)
    if fit_offset:
        lo.append(-30.0); hi.append(30.0); base.append(static0)
    starts = []
    for ov in ((None,) + ((5, 12, 18, 25, 32) if "overhang" in free else ())):
        for b in ((None,) + ((12, 18, 24, 30, 36) if "angle" in free else ())):
            x = list(base)
            j = 1 if "length" in free else 0
            if "overhang" in free:
                if ov is not None:
                    x[j] = ov
                j += 1
            if "angle" in free and b is not None:
                x[j] = b
            starts.append(np.array(x, float))
    best = None
    for x0 in starts:
        for c_start in ((x0[-1],) if not fit_offset else (x0[-1], 3.0, 7.0)):
            xs = x0.copy()
            if fit_offset:
                xs[-1] = c_start
            try:
                sol = least_squares(resid, np.clip(xs, lo, hi), bounds=(lo, hi))
            except Exception:
                continue
            if np.all(np.isfinite(sol.fun)) and (best is None or sol.cost < best.cost):
                best = sol
    if best is None:
        return None
    L, D, B, c0, dg = unpack(best.x)
    rms = float(np.sqrt(np.mean(best.fun[:-1] ** 2)))
    r0 = resid(np.array(base))[:-1]
    pn = names + (["dang"] if fit_dang else []) + (["offset"] if fit_offset else [])
    try:
        cov = rms ** 2 * np.linalg.inv(best.jac[:-1].T @ best.jac[:-1])
        sd = {n_: float(np.sqrt(max(cov[i, i], 0.0))) for i, n_ in enumerate(pn)}
    except np.linalg.LinAlgError:
        sd = {n_: float("nan") for n_ in pn}
    edge = [n_ for n_, xv, l, h in zip(pn, best.x, lo, hi) if abs(xv - l) < 1e-3 or abs(xv - h) < 1e-3]
    return dict(L=float(L), D=float(D), beta=float(B), offset_us=float(c0), dang=float(dg), fit_dang=bool(fit_dang),
                rms_deg=rms, sd=sd,
                rms0_deg=float(np.sqrt(np.mean(r0 ** 2))), n=int(ok.sum()), edge=edge,
                nulls=list(closed_nulls(L, D, B) or ()), plausible=bool(plausible))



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
        n_seg = 1 + (n - NPERSEG) // (NPERSEG // 2)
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
            lead, sigma, match, level = estimate_lead(f, pxy, pxx, pyy, fs, n_seg, P)
            ok = (match >= P["min_match"]) and np.isfinite(sigma) and (sigma * 1e6 <= P["max_sigma_us"])
            row = {"time_s": P["start"] + (b + 0.5) * P["block"], "level_dbfs": rms_db,
                   "coh": match, "level_R_minus_L_db": level,
                   "time_lead_us": lead * 1e6 if ok else np.nan, "sigma_us": sigma * 1e6}
            for fc in BANDS:
                ph, bc = band_phase(f, pxy, pxx, pyy, fc, np.sqrt(2))
                row[f"phase_{fc}"] = ph if bc >= P["min_coh"] else np.nan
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
            r_["track_err_sme_deg"] = float(geo_error([r_["radius_mm"]], P, "sme")[0])

    arm_fit = None
    if P["use_arm"] and P.get("fit_arm"):
        arm_fit = fit_arm([r_["radius_mm"] for r_ in rows], [r_["time_lead_us"] for r_ in rows], P,
                          P.get("fit_free", ("overhang", "angle")), P.get("fit_offset", True),
                          P.get("fit_plausible", True), P.get("fit_dang", False))
        if arm_fit:
            Pf = {**P, "eff_length": arm_fit["L"], "pivot_spindle": arm_fit["D"],
                  "offset_angle": arm_fit["beta"], "angle_offset_deg": arm_fit["dang"]}
            if P.get("fit_offset", True):
                Pf["static_offset_us"] = arm_fit["offset_us"]
            for r_ in rows:
                v = 2 * np.pi * r_["radius_mm"] * 1e-3 * P["rpm"] / 60
                sd = (r_["time_lead_us"] - Pf["static_offset_us"]) * 1e-6 * v / w
                r_["track_err_deg"] = (np.degrees(np.arcsin(sd))
                                       if np.isfinite(sd) and abs(sd) <= 1 else np.nan)
                r_["track_err_geo_deg"] = float(geo_error([r_["radius_mm"]], Pf)[0])

    spec = None
    if not np.isscalar(acc_xy):
        ph3, co3 = [], []
        for fc in THIRDS:
            ph, bc = band_phase(f_axis, acc_xy, acc_xx, acc_yy, fc, 2 ** (1 / 6))
            ph3.append(ph)
            co3.append(bc)
        spec = (THIRDS.copy(), np.array(ph3), np.array(co3))
    return {"rows": rows, "spec": spec, "fs": fs, "duration": nfr / fs, "t1": t1, "arm_fit": arm_fit}


def eff_params(res, P):
    """P with the fitted arm geometry and static offset substituted, when an arm fit was made."""
    f = res.get("arm_fit")
    if not f:
        return P
    Pf = {**P, "eff_length": f["L"], "pivot_spindle": f["D"], "offset_angle": f["beta"],
          "angle_offset_deg": f["dang"]}
    if P.get("fit_offset", True):
        Pf["static_offset_us"] = f["offset_us"]
    return Pf


def summarise(res, P):
    P = eff_params(res, P)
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
    sg = np.array([r["sigma_us"] for r in rows])
    if good.any():
        S["sigma_med"] = float(np.median(sg[good]))
    for fc in BANDS:
        ph = np.array([r[f"phase_{fc}"] for r in rows])
        if np.isfinite(ph).any():
            S["bands"].append((fc, float(np.nanmedian(ph)), float(np.nanstd(ph))))
    S["table"] = []
    if np.isfinite(te).any():
        for rt in np.linspace(P["r_outer"], P["r_inner"], 6):
            j = int(np.argmin(np.abs(rad - rt)))
            if np.isfinite(te[j]):
                S["table"].append((rad[j], te[j], rows[j].get("track_err_geo_deg", np.nan),
                                   rows[j].get("track_err_sme_deg", np.nan)))
    return S


# ---------------------------------------------------------------- plotting
def show_fig(fig):
    """Show the figure at exactly the page width. The figure is rendered at its own size (no
    'tight' bounding box, which made the page wider than the screen when a header line was long)
    and the browser scales the picture to the column."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    # plain HTML so the width rule works in every Streamlit version (st.image changed its width options)
    st.markdown(f'<img src="data:image/png;base64,{b64}" '
                'style="width:100%;max-width:100%;height:auto;display:block;">', unsafe_allow_html=True)


def make_fig(res, P, fname):
    fitted = bool(res.get("arm_fit"))
    P = eff_params(res, P)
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
    sg = np.array([r_["sigma_us"] for r_ in rows])
    x.plot(t, dly, color=BLUE, lw=1.6)
    x.fill_between(t, dly - sg, dly + sg, color=BLUE, alpha=0.25, lw=0)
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
    style(x, "Phase R − L by octave band  (positive = R leads)", "time (s)", "phase degrees")
    x.invert_xaxis()
    lo, hi = x.get_xlim()
    x.set_xlim(lo, hi - 0.05 * abs(lo - hi))
    if P.get("ylim_phase"):
        x.set_ylim(*P["ylim_phase"])

    if spec is not None:
        f, ph, coh = spec
        x = ax[1][0]
        x.semilogx(f, np.where(coh >= P["min_coh"], ph, np.nan), color=BLUE, lw=1.6, marker="o", ms=4)
        x.axhline(0, color=GRID, lw=1.4)
        x.set_xlim(40, 20000)
        style(x, "Record-average phase R − L, third-octave bands  (positive = R leads)",
              "frequency (Hz)", "phase degrees")
        x = ax[1][1]
        x.semilogx(f, coh, color=BLUE, lw=1.6, marker="o", ms=4)
        x.axhline(P["min_coh"], color=SUB, lw=1, ls="--")
        x.set_ylim(0, 1.02)
        x.set_xlim(40, 20000)
        style(x, "Record-average signal match per band", "frequency (Hz)", "γ²")

    sn = int(P.get("smooth_n", 1))
    if sn > 1:
        tes = smooth_curve(te, sn, P.get("smooth_kind", "median"))
        axt.plot(rad, te, color=BLUE, lw=0, marker="o", ms=3, alpha=0.35)       # raw blocks, faint
        axt.plot(rad, tes, color=BLUE, lw=2.2)                                   # smoothed
        lab = f"from time offset, {P.get('smooth_kind', 'median')} of {sn} blocks "
    else:
        tes, lab = te, "from time offset "
        axt.plot(rad, te, color=BLUE, lw=1.6, marker="o", ms=3.5)
    if np.isfinite(tes).any():
        j = int(np.nanargmax(rad))
        axt.text(rad[j], tes[j], lab, color=FG, fontsize=BASE_FONT - 3,
                 va="bottom", ha="right")
    if P["use_arm"]:
        rr = np.linspace(P["r_inner"], P["r_outer"], 200)
        axt.plot(rr, geo_error(rr, P, "sme"), color=GREEN, lw=1.6, ls="--",
                 label=f"Optimal, {SME_V['name']} ({SME_V['eff_length']:g} / {SME_V['pivot_spindle']:g} / {SME_V['offset_angle']:g}°)")
        axt.plot(rr, geo_error(rr, P), color=ORANGE, lw=1.6,
                 label=f"{'Fitted' if fitted else 'Manual'} ({P['eff_length']:.2f} / {P['pivot_spindle']:.2f} / {P['offset_angle']:.2f}°)"
                       + (f" {P['angle_offset_deg']:+.2f}° offset" if P.get("angle_offset_deg") else ""))
        if P.get("angle_offset_deg"):
            axt.plot(rr, geo_error(rr, {**P, "angle_offset_deg": 0.0}), color=ORANGE, lw=1.4, ls=":",
                     label=f"same geometry without the {P['angle_offset_deg']:+.2f}° offset")
    if P["use_arm"]:
        axt.legend(loc="lower right", fontsize=BASE_FONT - 4, facecolor=BG, edgecolor=GRID,
                   labelcolor=FG, framealpha=0.9)
    axt.axhline(0, color=GRID, lw=1.4)
    axt.set_xlim(min(60.0, P["r_inner"] - 2.5), max(150.0, P["r_outer"] + 2.5))
    if P.get("ylim_track"):
        axt.set_ylim(*P["ylim_track"])
    style(axt, "Horizontal tracking error vs groove radius  (positive = R leads)",
          "groove radius (mm)", "angle degrees")

    rec = P.get("record_name")
    desc = ((f"{rec} · " if rec and rec != CUSTOM_RECORD else "")
            + f"{P['rpm']:.2f} rpm · r {P['r_outer']:g} → {P['r_inner']:g} mm · "
            f"block {P['block']:g} s · "
            + f"{P['fmin']:g}–{P['fmax']:g} Hz · "
            + f"contact width {P['contact_width_um']:g} µm"
            + (f" · arm L={P['eff_length']:.2f} P2S={P['pivot_spindle']:.2f} β={P['offset_angle']:.2f}°"
               + (f" · angle offset {P['angle_offset_deg']:+.2f}°" if P.get("angle_offset_deg") else "")
               if P["use_arm"] else ""))
    desc = desc.replace(" · arm L=", "\narm L=")
    desc = "\n".join(textwrap.fill(x_, 120, break_long_words=False) for x_ in desc.split("\n"))
    fig.suptitle(f"{fname}\n{desc}", fontsize=BASE_FONT, color=FG, y=0.985)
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
        out.write("band_centre_hz,phase_deg,signal_match\n")
        for a, b, c in zip(f, ph, coh):
            out.write(f"{a:.1f},{b:.3f},{c:.4f}\n")
    return out.getvalue().encode()


# ---------------------------------------------------------------- sweep mode
OCTAVE_TABLE = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]


def _peak_pos(y3):
    """Sub-bin position (-0.5 ... +0.5 around the centre point) of a peak from three points."""
    d = y3[0] - 2.0 * y3[1] + y3[2]
    if d >= 0 or y3[1] < max(y3[0], y3[2]):
        return 0.0
    return float(np.clip(0.5 * (y3[0] - y3[2]) / d, -0.5, 0.5))


def _wrap_deg(x):
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def _ref_delay(f, ph_deg, max_lag_us):
    """Delay (s) that the largest share of (f, phase) points agrees with; used only to choose the
    2*pi branch of every phase, so that phase can be unwrapped without following the sweep."""
    phr = np.radians(ph_deg)
    cand = np.arange(-max_lag_us, max_lag_us + 1e-9, 0.25) * 1e-6
    sc = np.empty(len(cand))
    for i in range(0, len(cand), 100):
        c = cand[i:i + 100]
        sc[i:i + 100] = np.cos(phr[None, :] - 2 * np.pi * f[None, :] * c[:, None]).sum(axis=1)
    tau = float(cand[int(np.argmax(sc))])
    for _ in range(5):
        r = np.angle(np.exp(1j * (phr - 2 * np.pi * f * tau)))
        tau += float(np.sum(f * r) / (2 * np.pi * np.sum(f * f)))
    return tau


def fit_delay(f, ph_deg, with_const):
    """Robust (Tukey) line fit  phase = phi0 + 360*f*tau  to unwrapped phase.  Returns tau in us,
    phi0 in degrees (0 if not fitted), formal 1-sigma of both, rms residual in degrees, n."""
    x = 360.0 * f * 1e-6                                       # degrees per us
    A = np.column_stack([np.ones_like(x), x]) if with_const else x[:, None]
    w = np.ones(len(x))
    coef = np.zeros(A.shape[1])
    s = 1.0
    for _ in range(12):
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(A * sw[:, None], ph_deg * sw, rcond=None)[0]
        r = ph_deg - A @ coef
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.3)
        u = np.clip(np.abs(r) / (4.685 * s), 0.0, 1.0)
        w = (1.0 - u ** 2) ** 2
    r = ph_deg - A @ coef
    dof = max(float(np.sum(w)) - A.shape[1], 1.0)
    s2 = float(np.sum(w * r ** 2)) / dof
    try:
        cov = np.linalg.inv(A.T @ (A * w[:, None])) * s2
        sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        sd = np.full(A.shape[1], np.nan)
    tau, sd_tau = float(coef[-1]), float(sd[-1])
    phi0, sd_phi0 = (float(coef[0]), float(sd[0])) if with_const else (0.0, 0.0)
    rms = float(np.sqrt(np.sum(w * r ** 2) / max(np.sum(w), 1e-12)))
    return dict(tau_us=tau, sd_tau_us=sd_tau, phi0=phi0, sd_phi0=sd_phi0, rms_deg=rms, n=int(np.sum(w > 0.05)),
                with_const=bool(with_const))


def find_tone_runs(t, f, hop_s, min_len=10, tol=0.008, f_min=200.0):
    """Runs of consecutive frames at one constant frequency (a lead-in tone), as index ranges.
    The tolerance (0.8 %) lets a tone through that wobbles once per revolution from an off-centre record.
    Below f_min the frequency resolution is too coarse to tell a tone from a slow sweep."""
    runs, i, n = [], 0, len(f)
    while i < n:
        j, lo, hi = i, f[i], f[i]
        while j + 1 < n and (t[j + 1] - t[j]) < 2.5 * hop_s:
            lo2, hi2 = min(lo, f[j + 1]), max(hi, f[j + 1])
            if (hi2 - lo2) > tol * 0.5 * (hi2 + lo2):
                break
            lo, hi, j = lo2, hi2, j + 1
        if j - i + 1 >= min_len and 0.5 * (lo + hi) >= f_min:
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def analyse_sweep(path, P, progress=None):
    """Track the instantaneous frequency of a mono sweep (and any constant lead-in tone) frame by frame
    and measure the L/R phase at that frequency.  Only the fundamental is measured, so harmonics
    cannot disturb the result.  Phase = arg(R conj L), positive = R leads; lead = phase / (360 f)."""
    with sf.SoundFile(path) as fh:
        fs, nfr, nch = fh.samplerate, fh.frames, fh.channels
        if nch < 2:
            raise ValueError("The file must be stereo (two channels).")
        i0 = int(P["start"] * fs)
        i1 = nfr if P["end"] <= 0 else min(nfr, int(P["end"] * fs))
        nseg = int(P["sw_nseg"])
        hop = nseg // 2
        nf = (i1 - i0 - nseg) // hop + 1
        if nf < 10:
            raise ValueError("The analysed span is too short for the chosen window.")
        win = signal.get_window("hann", nseg)
        df = fs / nseg
        nbin = nseg // 2 + 1
        klo = max(2, int(np.ceil(P["sw_flo"] / df)))
        khi = min(nbin - 3, int(min(P["sw_fhi"], 0.45 * fs) / df))
        cols, f_prev, G = [], None, 64
        for g0 in range(0, nf, G):
            g1 = min(nf, g0 + G)
            need = (g1 - g0 - 1) * hop + nseg
            fh.seek(i0 + g0 * hop)
            d = fh.read(need, dtype="float64", always_2d=True)
            if d.shape[0] < need:
                break
            W = np.lib.stride_tricks.sliding_window_view(d, nseg, axis=0)[::hop][:g1 - g0]
            lw, rw = W[:, 0, :], W[:, 1, :]
            rms = np.sqrt(np.mean((lw ** 2 + rw ** 2) / 2, axis=1))
            X = np.fft.rfft(lw * win, axis=1)
            Y = np.fft.rfft(rw * win, axis=1)
            pxx, pyy = X.real ** 2 + X.imag ** 2, Y.real ** 2 + Y.imag ** 2
            pxy = np.conj(X) * Y
            del W, lw, rw, d
            for j in range(g1 - g0):
                k = g0 + j
                rms_db = 20 * np.log10(max(rms[j], 1e-12))
                s = pxx[j] + pyy[j]
                seg = s[klo:khi + 1]
                kp = klo + int(np.argmax(seg))
                prom = 10 * np.log10(max(s[kp], 1e-30) / max(np.median(seg), 1e-30))
                if rms_db < P["silence_db"] or prom < P["sw_prom"] or kp <= klo + 1 or kp >= khi - 1:
                    continue
                kf = kp + _peak_pos(np.log(np.maximum(s[kp - 1:kp + 2], 1e-30)))
                f0 = kf * df
                move = 0.0 if f_prev is None else min(0.15, abs(f0 - f_prev) / f0)
                f_prev = f0
                hw = max(4, int(np.ceil(max(P["sw_band"], 2.0 * move) * kf)))
                a, b = max(1, kp - hw), min(nbin, kp + hw + 1)
                sxy, sxx, syy = pxy[j, a:b].sum(), pxx[j, a:b].sum(), pyy[j, a:b].sum()
                match = float(abs(sxy) ** 2 / max(sxx * syy, 1e-30))
                if match < P["sw_match"]:
                    continue
                cols.append((i0 / fs + (k * hop + nseg / 2) / fs, f0, float(np.degrees(np.angle(sxy))), match,
                             float(10 * np.log10(max(syy, 1e-30) / max(sxx, 1e-30))), float(prom), float(rms_db)))
            if progress:
                progress.progress(min(1.0, g1 / nf), text=f"Frame {g1} / {nf}")
    if len(cols) < 10:
        raise ValueError("Too few usable frames. Lower the minimum prominence or signal match, "
                         "or check the analysed span and the silence threshold.")
    a = np.array(cols)
    lnf = np.log(a[:, 1])
    keep = np.ones(len(a), dtype=bool)
    for i in range(len(a)):                              # consistent with the frames before or after it?
        before, after = lnf[max(0, i - 5):i], lnf[i + 1:i + 6]
        seen, fits = False, False
        for nb in (before, after):
            if len(nb) >= 3:
                seen = True
                fits = fits or abs(lnf[i] - np.median(nb)) < 0.3
        if seen and not fits:
            keep[i] = False
    n_dropped = int((~keep).sum())
    a = a[keep]
    if len(a) < 10:
        raise ValueError("Too few usable frames after removing frames that do not follow the frequency track.")
    hop_s = hop / fs

    # automatic trim: the track starts where the 1 kHz pilot tone is first detected and lasts a set time
    trim = None
    if P.get("sw_trim", True):
        runs0 = find_tone_runs(a[:, 0], a[:, 1], hop_s)
        pil = [r_ for r_ in runs0 if 800.0 <= np.median(a[r_[0]:r_[1] + 1, 1]) <= 1250.0] or runs0[:1]
        if pil:
            t_start = float(a[pil[0][0], 0])
            t_end = t_start + float(P.get("sw_len", 60.0))
            sel = (a[:, 0] >= t_start) & (a[:, 0] <= t_end)
            if sel.sum() >= 10:
                trim = (t_start, min(t_end, i1 / fs), int((~sel).sum()))
                a = a[sel]
    t, f, ph0, match, lev, prom, rmsd = (a[:, i] for i in range(7))

    # constant-frequency lead-in tones
    tone = np.zeros(len(t), dtype=bool)
    runs = find_tone_runs(t, f, hop_s)
    for i_, j_ in runs:
        tone[i_:j_ + 1] = True

    # out-of-phase track (vertical modulation): R is 180 degrees from L, which is not a delay
    pol = P.get("sw_pol", "auto")
    if pol == "auto":
        bp = (f >= 250) & (f <= 2000)
        if bp.sum() < 5:
            bp = f < 4000
        if bp.sum() < 5:
            bp = np.ones(len(f), dtype=bool)
        inverted = bool(abs(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ph0[bp])))))) > 90.0)
    else:
        inverted = pol == "inverted"
    if inverted:
        ph0 = _wrap_deg(ph0 + 180.0)

    # choose the 2*pi branch of every phase from one reference delay (no sequential unwrapping)
    fit_band = (f >= P["sw_fit_lo"]) & (f <= P["sw_fit_hi"]) & ~tone
    if fit_band.sum() < 5:
        fit_band = ~tone if (~tone).sum() >= 5 else np.ones(len(t), dtype=bool)
    tau0 = _ref_delay(f[fit_band], ph0[fit_band], P["max_lag_us"])
    ph = 360.0 * f * tau0 + _wrap_deg(ph0 - 360.0 * f * tau0)           # degrees, unwrapped
    lead = ph / (360.0 * f) * 1e6                                        # us, positive = R leads

    # delay (phase slope) compensation
    mode = P["sw_comp"]
    fit = None
    if mode == "fit":
        fit = fit_delay(f[fit_band], ph[fit_band], P["sw_const"])
        tau_c = fit["tau_us"]
    elif mode == "static":
        tau_c = float(P["static_offset_us"])
    else:
        tau_c = 0.0
    ph_c = ph - 360.0 * f * tau_c * 1e-6
    lead_c = ph_c / (360.0 * f) * 1e6

    # radius and tracking angle (same model as the block mode)
    t0 = P["t_outer"] if (P["t_outer"] > 0 or trim is None) else trim[0]
    t1 = P["t_inner"] if P["t_inner"] > 0 else (trim[1] if trim else i1 / fs)
    rad = P["r_outer"] + (P["r_inner"] - P["r_outer"]) * (t - t0) / (t1 - t0)
    v = 2 * np.pi * rad * 1e-3 * P["rpm"] / 60
    if fit:   # HTA error that corresponds to the fitted delay, at the median radius of the fit frames
        r_fit = float(np.median(rad[fit_band]))
        s_fit = (fit["tau_us"] - P["static_offset_us"]) * 1e-6 * (2 * np.pi * r_fit * 1e-3 * P["rpm"] / 60) \
            / (P["contact_width_um"] * 1e-6)
        fit["radius"] = r_fit
        fit["ang"] = float(np.degrees(np.arcsin(s_fit))) if abs(s_fit) <= 1.0 else float("nan")
    sd_ = (lead - P["static_offset_us"]) * 1e-6 * v / (P["contact_width_um"] * 1e-6)
    ang = np.where(np.abs(sd_) <= 1.0, np.degrees(np.arcsin(np.clip(sd_, -1, 1))), np.nan)

    # smoothed copies (sweep frames only; tone frames stay raw)
    n_s = int(P["sw_smooth"])
    idx = np.where(~tone)[0]

    def sm(y):
        out = np.full(len(y), np.nan)
        out[idx] = smooth_curve(y[idx], n_s, "median")
        return out

    # lead-in tone summaries
    tones = []
    for i_, j_ in runs:
        sl = slice(i_, j_ + 1)
        tones.append(dict(t0=float(t[i_]), t1=float(t[j_]), f=float(np.median(f[sl])), n=j_ - i_ + 1,
                          phase=float(np.median(ph[sl])), lead=float(np.median(lead[sl])),
                          lead_sd=float(np.std(lead[sl])), radius=float(np.mean(rad[sl])),
                          ang=float(np.median(ang[sl])) if np.isfinite(ang[sl]).any() else float("nan")))

    # octave table from the sweep frames
    table = []
    for fc in OCTAVE_TABLE:
        mk = (~tone) & (f >= fc / 2 ** (1 / 6)) & (f < fc * 2 ** (1 / 6))
        if mk.sum() >= 2:
            table.append(dict(f=fc, n=int(mk.sum()), phase=float(np.median(ph[mk])), lead=float(np.median(lead[mk])),
                              phase_c=float(np.median(ph_c[mk])), lead_c=float(np.median(lead_c[mk])),
                              radius=float(np.mean(rad[mk])),
                              ang=float(np.nanmedian(ang[mk])) if np.isfinite(ang[mk]).any() else float("nan")))
    return dict(fs=fs, duration=nfr / fs, t=t, f=f, ph=ph, ph_c=ph_c, lead=lead, lead_c=lead_c, lev=lev,
                match=match, prom=prom, rad=rad, ang=ang, tone=tone, tones=tones, fit=fit, tau_c=tau_c,
                tau0=tau0 * 1e6, table=table, mode=mode, t1=t1, hop_s=hop_s, nseg=nseg,
                ph_s=sm(ph), lead_s=sm(lead), ph_c_s=sm(ph_c), lead_c_s=sm(lead_c), lev_s=sm(lev), ang_s=sm(ang),
                n_fit=int(fit_band.sum()), n_dropped=n_dropped, inverted=inverted, trim=trim)


def _freq_axis(x, lo, hi):
    x.set_xscale("log")
    x.set_xlim(lo, hi)
    ticks = [v for v in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000) if lo <= v <= hi]
    x.set_xticks(ticks)
    x.set_xticklabels([f"{v / 1000:g}k" if v >= 1000 else f"{v}" for v in ticks])
    x.minorticks_off()


def sweep_headline(res, P):
    """The headline results of a sweep: HTA error cards (with theory and deviation) and the small metrics."""
    T = P.get("theory")
    tn = res["tones"][0] if res["tones"] else None
    fit = res["fit"]

    def ang_of(tau, r_):
        q_ = (tau - P["static_offset_us"]) * 1e-6 * (2 * np.pi * r_ * 1e-3 * P["rpm"] / 60) / (P["contact_width_um"] * 1e-6)
        return float(np.degrees(np.arcsin(q_))) if abs(q_) <= 1.0 else float("nan")

    def card(title, ang, radius, small):
        th = theory_at(radius, T)
        return dict(title=title, ang=ang, theory=th, dev=(ang - th) if np.isfinite(th) and np.isfinite(ang) else float("nan"),
                    small=small, outside=bool(T is not None and not np.isfinite(th)))

    cards, mets = [], []
    if fit:
        cards.append(card(f"HTA error · fitted delay · {fit['radius']:.1f} mm", fit["ang"], fit["radius"],
                          f"delay {fit['tau_us']:+.3f} µs ± {fit['sd_tau_us']:.3f} (formal)"))
        mets.append(("Constant phase", f"{fit['phi0']:+.2f}°" if fit["with_const"] else "not fitted", ""))
        mets.append(("Fit residual", f"{fit['rms_deg']:.2f}°", f"{fit['n']} frames"))
    else:
        bnd = (~res["tone"]) & (res["f"] >= P["sw_fit_lo"]) & (res["f"] <= P["sw_fit_hi"])
        if bnd.any():
            tau_m, r_m = float(np.median(res["lead"][bnd])), float(np.median(res["rad"][bnd]))
            cards.append(card(f"HTA error · median {P['sw_fit_lo']:g}–{P['sw_fit_hi']:g} Hz · {r_m:.1f} mm",
                              ang_of(tau_m, r_m), r_m, f"median delay {tau_m:+.3f} µs"))
        mets.append(("Frames", f"{len(res['t'])}", ""))
    if tn:
        cards.append(card(f"HTA error · lead-in tone {tn['f']:.0f} Hz · {tn['radius']:.1f} mm", tn["ang"], tn["radius"],
                          f"delay {tn['lead']:+.2f} µs · phase {tn['phase']:+.2f}°"))
    return cards, mets


def make_fig_sweep(res, P, fname):
    plt.rcParams.update({"font.size": BASE_FONT, "axes.edgecolor": GRID, "axes.labelcolor": SUB,
                         "xtick.color": SUB, "ytick.color": SUB, "text.color": FG,
                         "axes.facecolor": BG, "figure.facecolor": BG})
    fig = plt.figure(figsize=(14, 17.4))
    gs = fig.add_gridspec(4, 2, height_ratios=[3.1, 4.2, 4.2, 4.2], hspace=0.42, wspace=0.22,
                          top=0.985, bottom=0.05, left=0.07, right=0.97)
    axH = fig.add_subplot(gs[0, :])
    axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])      # phase, time lead
    axE = fig.add_subplot(gs[2, :])                                       # angle against radius
    axA, axB = fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[3, 1])      # tracked frequency, level

    def style(x, title, xl, yl):
        x.set_title(title, loc="left", fontsize=BASE_FONT, color=FG)
        x.set_xlabel(xl)
        x.set_ylabel(yl)
        x.grid(True, color=GRID, lw=0.8)
        x.set_axisbelow(True)
        for s_ in ("top", "right"):
            x.spines[s_].set_visible(False)

    t, f, tone = res["t"], res["f"], res["tone"]
    sw = ~tone
    flo, fhi = max(10.0, float(np.min(f)) * 0.9), float(np.max(f)) * 1.1
    comp = res["mode"] != "off"
    tc = res["tau_c"]

    # A: tracked frequency against time
    axA.semilogy(t[sw], f[sw], ".", color=BLUE, ms=3)
    if tone.any():
        axA.semilogy(t[tone], f[tone], ".", color=ORANGE, ms=4)
    for tn in res["tones"]:
        axA.text(tn["t0"], tn["f"], f"  {tn['f']:.0f} Hz tone", color=ORANGE, fontsize=BASE_FONT - 3, va="bottom")
    axA.invert_xaxis()
    style(axA, "Tracked frequency (blue sweep, orange constant tone)", "file time (s)", "Hz")

    # B: level difference
    axB.plot(f[sw], res["lev"][sw], ".", color=BLUE, ms=3, alpha=0.3)
    axB.plot(f, res["lev_s"], color=BLUE, lw=1.8)
    for tn in res["tones"]:
        m_ = tone & (np.abs(f - tn["f"]) < 0.01 * tn["f"])
        axB.plot([tn["f"]], [np.median(res["lev"][m_])], "D", color=ORANGE, ms=8, mec="black")
    axB.axhline(0, color=GRID, lw=1.4)
    _freq_axis(axB, flo, fhi)
    v_ = res["lev_s"][np.isfinite(res["lev_s"])]
    if len(v_):
        lo_, hi_ = np.percentile(v_, [1, 99])
        pad = max(0.5, 0.3 * (hi_ - lo_))
        axB.set_ylim(min(lo_, 0) - pad, max(hi_, 0) + pad)
    style(axB, "Level R − L  (positive = R louder)", "frequency (Hz)", "dB")

    # C: phase against frequency
    axC.plot(f[sw], res["ph"][sw], ".", color=BLUE, ms=3, alpha=0.3)
    axC.plot(f, res["ph_s"], color=BLUE, lw=1.8, label="measured")
    if comp:
        axC.plot(f[sw], res["ph_c"][sw], ".", color=GREEN, ms=3, alpha=0.3)
        axC.plot(f, res["ph_c_s"], color=GREEN, lw=1.8, label=f"delay of {tc:+.2f} µs removed")
    fit = res["fit"]
    if fit:
        ff = np.geomspace(max(flo, P["sw_fit_lo"]), min(fhi, P["sw_fit_hi"]), 60)
        axC.plot(ff, fit["phi0"] + 360 * ff * fit["tau_us"] * 1e-6, color=ORANGE, lw=1.4, ls="--",
                 label="fitted delay line")
    for tn in res["tones"]:
        axC.plot([tn["f"]], [tn["phase"]], "D", color=ORANGE, ms=8, mec="black")
        axC.annotate(f"{tn['phase']:+.2f}°", (tn["f"], tn["phase"]), xytext=(6, 8), textcoords="offset points",
                     color=FG, fontsize=BASE_FONT - 2)
    axC.axhline(0, color=GRID, lw=1.4)
    _freq_axis(axC, flo, fhi)
    if P.get("ylim_phase"):
        axC.set_ylim(*P["ylim_phase"])
    axC.legend(loc="upper left", fontsize=BASE_FONT - 4, facecolor=BG, edgecolor=GRID, labelcolor=FG)
    style(axC, "Phase R − L against frequency  (positive = R leads)", "frequency (Hz)", "phase degrees")

    # D: lead time against frequency
    axD.plot(f[sw], res["lead"][sw], ".", color=BLUE, ms=3, alpha=0.3)
    axD.plot(f, res["lead_s"], color=BLUE, lw=1.8, label="measured")
    if comp:
        axD.plot(f[sw], res["lead_c"][sw], ".", color=GREEN, ms=3, alpha=0.3)
        axD.plot(f, res["lead_c_s"], color=GREEN, lw=1.8, label="after delay removal")
    if comp and tc != 0:
        axD.axhline(tc, color=ORANGE, lw=1.4, ls="--", label=f"removed delay {tc:+.2f} µs")
    for tn in res["tones"]:
        axD.plot([tn["f"]], [tn["lead"]], "D", color=ORANGE, ms=8, mec="black")
        axD.annotate(f"{tn['lead']:+.2f} µs", (tn["f"], tn["lead"]), xytext=(6, 8), textcoords="offset points",
                     color=FG, fontsize=BASE_FONT - 2)
    axD.axhline(0, color=GRID, lw=1.4)
    _freq_axis(axD, flo, fhi)
    if P.get("ylim_time"):
        axD.set_ylim(*P["ylim_time"])
    else:
        okd = np.isfinite(res["lead_s"]) & (f >= max(P["fmin"], 200.0))
        v_ = res["lead_s"][okd] if okd.sum() > 5 else res["lead_s"][np.isfinite(res["lead_s"])]
        if len(v_):
            lo_, hi_ = np.percentile(v_, [2, 98])
            pad = max(1.0, 0.5 * (hi_ - lo_))
            axD.set_ylim(min(lo_, 0) - pad, max(hi_, 0) + pad)
    axD.legend(loc="upper right", fontsize=BASE_FONT - 4, facecolor=BG, edgecolor=GRID, labelcolor=FG)
    style(axD, "Time lead R − L against frequency  (positive = R leads)", "frequency (Hz)", "µs")

    # E: tracking angle (or, for an out-of-phase track, the time lead) against radius, coloured by frequency
    band = (f >= P["fmin"]) & (f <= P["fmax"])
    yv = res["ang"]
    ys = res["ang_s"]
    mk = band & np.isfinite(yv)
    if mk.any():
        from matplotlib.colors import LogNorm
        sc = axE.scatter(res["rad"][mk], yv[mk], c=f[mk], cmap="plasma", s=9,
                         norm=LogNorm(vmin=max(P["fmin"], 1.0), vmax=P["fmax"]), alpha=0.85)
        cb = fig.colorbar(sc, ax=axE, pad=0.01)
        cb.set_label("frequency (Hz)", color=SUB)
        cb.ax.yaxis.set_tick_params(color=SUB, labelcolor=SUB)
        ok = band & np.isfinite(ys)
        axE.plot(res["rad"][ok], ys[ok], color=FG, lw=1.4, alpha=0.8)
    axE.axhline(0, color=GRID, lw=1.4)
    rr = res["rad"]
    T_ = P.get("theory")
    if T_ is not None:
        rg = np.linspace(max(rr.min(), T_[0][0]), min(rr.max(), T_[0][-1]), 50) if rr.max() >= T_[0][0] and rr.min() <= T_[0][-1] else []
        if len(rg):
            if P.get("theory_opt") is not None:
                To = P["theory_opt"]
                axE.plot(rg, np.interp(rg, To[0], To[1]), color=SUB, lw=1.2, ls=":", label=f"optimal, {SME_V['name']}")
            axE.plot(rg, np.interp(rg, T_[0], T_[1]), color="#7CFC00", lw=1.6, ls="--",
                     label=f"theory: {P.get('theory_label')}")
            axE.legend(loc="best", fontsize=BASE_FONT - 3, facecolor=BG, edgecolor=GRID, labelcolor=FG)
    axE.set_xlim(min(rr.min(), rr.max()) - 1.0, max(rr.min(), rr.max()) + 1.0)
    if P.get("ylim_track"):
        axE.set_ylim(*P["ylim_track"])
    style(axE, f"Tracking angle from the time lead against groove radius, {P['fmin']:g}–{P['fmax']:g} Hz "
               "(positive = R leads; each radius is measured at a different frequency)",
          "groove radius (mm)", "angle degrees")

    cs = {"off": "no delay compensation", "static": f"known static offset {P['static_offset_us']:+.2f} µs removed",
          "fit": "delay fitted from the data" + (" with a constant phase" if P["sw_const"] else "")}[res["mode"]]
    rec = P.get("record_name")
    # header: title, settings line, headline results (HTA error large, delay small)
    axH.axis("off")
    axH.set_xlim(0, 1)
    axH.set_ylim(0, 1)
    axH.text(0.0, 0.97, f"{fname}  ·  frequency sweep", fontsize=BASE_FONT + 4, color=FG, fontweight="bold", va="top")
    axH.text(0.0, 0.84, (f"{rec} · " if rec and rec != CUSTOM_RECORD else "")
             + f"{P['rpm']:.2f} rpm · r {P['r_outer']:g} → {P['r_inner']:g} mm", fontsize=BASE_FONT - 1, color=SUB, va="top")
    _l2 = textwrap.fill(("R inverted (out of phase) · " if res.get("inverted") else "")
             + f"window {res['nseg']} samples · {cs} · contact width {P['contact_width_um']:g} µm"
             + (f" · theory from {P['theory_label']}" if P.get("theory") is not None and P.get("theory_label") else ""),
             165, break_long_words=False)
    _theory_wrapped = "\n" in _l2
    axH.text(0.0, 0.74, _l2,
             fontsize=BASE_FONT - 1, color=SUB, va="top")
    tr = res.get("trim")
    axH.text(0.0, 0.64 - 0.075 * (1 if _theory_wrapped else 0), f"{res['fs']} Hz · {res['duration']:.1f} s · {len(res['t'])} frames accepted, "
             f"{int(res['tone'].sum())} in constant tones"
             + (f" · trimmed to {tr[0]:.1f}–{tr[1]:.1f} s" if tr else ""),
             fontsize=BASE_FONT - 2, color=SUB, va="top")
    cards, mets = sweep_headline(res, P)
    for i_, cd in enumerate(cards):
        x0 = 0.0 + 0.40 * i_
        axH.text(x0, 0.49, cd["title"], fontsize=BASE_FONT - 1, color=SUB, va="top")
        axH.text(x0, 0.42, f"{cd['ang']:+.2f}°".replace("-", "−") if np.isfinite(cd["ang"]) else "n/a",
                 fontsize=BASE_FONT + 22, color=FG, fontweight="bold", va="top")
        if np.isfinite(cd["theory"]):
            axH.text(x0, 0.20, f"theory {cd['theory']:+.2f}°".replace("-", "−"), fontsize=BASE_FONT, color=FG, va="top")
            axH.text(x0, 0.11, f"deviation {cd['dev']:+.2f}°".replace("-", "−"), fontsize=BASE_FONT + 1, color=FG,
                     fontweight="bold", va="top")
        elif cd["outside"]:
            axH.text(x0, 0.20, "radius outside the theory curve", fontsize=BASE_FONT - 1, color=SUB, va="top")
        axH.text(x0, 0.02, cd["small"], fontsize=BASE_FONT - 3, color=SUB, va="top")
    for i_, (lab, val, sub) in enumerate(mets):
        x0 = 0.83 + 0.0 * i_
        y0 = 0.49 - 0.27 * i_
        axH.text(x0, y0, lab, fontsize=BASE_FONT - 2, color=SUB, va="top")
        axH.text(x0, y0 - 0.07, val, fontsize=BASE_FONT + 5, color=FG, va="top")
        if sub:
            axH.text(x0, y0 - 0.19, sub, fontsize=BASE_FONT - 3, color=SUB, va="top")
    fig.text(0.01, 0.01, f"{APP_NAME} · {SCRIPT_NAME} app.py REV{REV}", fontsize=BASE_FONT - 4, color=SUB)
    return fig


def csv_sweep(res):
    cols = [("time_s", res["t"]), ("radius_mm", res["rad"]), ("freq_hz", res["f"]), ("phase_deg", res["ph"]),
            ("lead_us", res["lead"]), ("phase_comp_deg", res["ph_c"]), ("lead_comp_us", res["lead_c"]),
            ("level_R_minus_L_db", res["lev"]), ("signal_match", res["match"]), ("prominence_db", res["prom"]),
            ("angle_deg", res["ang"]), ("is_constant_tone", res["tone"].astype(float))]
    out = io.StringIO()
    out.write(",".join(c for c, _ in cols) + "\n")
    for i in range(len(res["t"])):
        out.write(",".join(f"{v[i]:.6g}" for _, v in cols) + "\n")
    return out.getvalue().encode()


# ---------------------------------------------------------------- UI
SWEEP_GUIDE = """
**What the app does.** The frequency is read from the signal itself, frame by frame (170 ms at 8192 samples),
so a constant lead-in tone such as 1 kHz, a log or linear sweep, and any gaps are all handled without
you entering a sweep law. For each frame only the fundamental is measured (the band around the tone),
so harmonics and tracking distortion cannot disturb the phase.

**Out-of-phase tracks (vertical modulation).** R and L are then in antiphase. With *R polarity* on
Auto-detect (or Inverted) the app turns R round first, so what remains is the delay between the channels. The
tracking angle is then calculated from that delay exactly as for an in-phase track: the two contact points are
the same distance apart along the groove whichever way the groove is modulated.

**Radius.** The groove radius at the start and end of the track, and the file times that belong to them
(sidebar, *Record*), are used for the radius of every frame and for the tracking angle. Include the lead-in
tone in that time span if it lies on the record. Each radius is measured at a different frequency.

**Phase plot.** Phase R − L against frequency, positive = R leads. A pure time delay makes the phase grow in
proportion to frequency: phase = 360 · f · delay (5 µs gives 1.8° at 1 kHz, 14.4° at 8 kHz, 36° at 20 kHz). That
is a straight line through the origin on a linear axis; the frequency axis here is logarithmic, so it curves
upward. The orange diamond is the constant lead-in tone.

**Time-lead plot.** Lead = phase / (360 · f), so the rise with frequency is divided out. A true delay is a
horizontal line. A fixed phase error
(electronics, cartridge, cut) instead gives a lead that falls as 1/f.

**Delay compensation.** Subtracts 360 · f · delay from the phase. After removing the right delay a pure delay
leaves a flat line at 0°. If you also fit a constant phase, a flat line at some other value is a fixed
phase error. The fit is robust and ignores the constant tone frames. The ± values are formal and
too optimistic, since neighbouring frames are not independent.

**Limits.** Below about 250 Hz a few µs is only a fraction of a degree, so the lead is noisy there (use a long
window). Above a few kHz the groove wavelength approaches the stylus contact width, and channel
differences in the cartridge grow, so the timing is less trustworthy. The tracking-angle plot uses the
*Delay band* from the Advanced settings.
"""


def render_sweep(res, P, up):
    st.subheader(f"{up.name}  ·  {SCRIPT_NAME} REV{REV}  ·  frequency sweep")
    st.caption(f"{res['fs']} Hz, {res['duration']:.1f} s, window {res['nseg']} samples "
               f"({1000 * res['nseg'] / res['fs']:.0f} ms), {len(res['t'])} frames accepted, "
               f"{int(res['tone'].sum())} of them in constant tones"
               + (f"; {res['n_dropped']} frames that did not follow the frequency track were removed." if res["n_dropped"] else ".")
               + (f" Trimmed to {res['trim'][0]:.1f}–{res['trim'][1]:.1f} s (pilot tone start to track length)."
                  if res.get("trim") else ""))
    if res.get("inverted"):
        st.info("Out-of-phase track: R is about 180° from L, so R was inverted before the analysis and only the "
                "delay is measured. The HTA error is calculated from that delay in the same way as for an in-phase track.")
    tn = res["tones"][0] if res["tones"] else None
    fit, tab = res["fit"], {r_["f"]: r_ for r_ in res["table"]}
    if fit and fit["rms_deg"] > 2.0:
        st.warning(f"The phase does not follow a straight line against frequency in the fit band "
                   f"(residual {fit['rms_deg']:.1f}°). The L/R difference is then not a plain delay. "
                   "Try a narrower fit band, or tick the constant phase offset.")
    swm = ~res["tone"]
    if swm.sum() > 3:
        dd = np.abs(np.diff(res["f"][swm])) / res["f"][swm][1:]
        ok = np.diff(res["t"][swm]) < 2.5 * res["hop_s"]
        if ok.any() and 2 * np.median(dd[ok]) > 0.06:
            st.warning(f"The sweep moves about {200 * np.median(dd[ok]):.0f} % within one window. Use a shorter "
                       "window, or the result is smeared.")

    fig = make_fig_sweep(res, P, up.name)
    show_fig(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close("all")

    left, right = st.columns(2)
    with left:
        st.markdown("**Sweep by octave (median over the frames in the band)**")
        hta = lambda v_: f"{v_:+.2f}" if np.isfinite(v_) else "n/a"
        st.table([{"band (Hz)": r_["f"], "frames": r_["n"], "phase (deg)": f"{r_['phase']:+.2f}",
                   "lead (µs)": f"{r_['lead']:+.2f}", "HTA error (deg)": hta(r_["ang"]),
                   **({"phase after delay removal (deg)": f"{r_['phase_c']:+.2f}"} if res["mode"] != "off" else {}),
                   "radius (mm)": f"{r_['radius']:.1f}"} for r_ in res["table"]])
    with right:
        if res["tones"]:
            st.markdown("**Constant tones found**")
            st.table([{"frequency (Hz)": f"{x['f']:.1f}", "file time (s)": f"{x['t0']:.1f}–{x['t1']:.1f}",
                       "frames": x["n"], "lead (µs)": f"{x['lead']:+.3f}", "scatter (µs)": f"{x['lead_sd']:.3f}",
                       "phase (deg)": f"{x['phase']:+.2f}", "HTA error (deg)": hta(x["ang"]),
                       "radius (mm)": f"{x['radius']:.1f}"}
                      for x in res["tones"]])
        else:
            st.caption("No constant lead-in tone was found. A tone is recognised when the frequency stays "
                       "within 0.8 % for at least 10 frames.")
    st.caption(f"HTA error: sin(error) = (lead − static offset {P['static_offset_us']:+.2f} µs) × groove speed / "
               f"contact width {P['contact_width_um']:g} µm, at the radius shown; positive = R leads. "
               + "It assumes the whole delay is tracking geometry, so the bass octaves are noisy and the "
                 "treble octaves include cartridge differences.")
    d1, d2 = st.columns(2)
    stem = os.path.splitext(up.name)[0]
    d1.download_button("Plot (PNG)", buf.getvalue(), f"{stem}_sweep.png", "image/png")
    d2.download_button("Per-frame data (CSV)", csv_sweep(res), f"{stem}_sweep.csv", "text/csv")
    st.caption(f"{APP_NAME} · {SCRIPT_NAME} app.py REV{REV}")
    del res, fig, buf
    gc.collect()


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
        mode = st.radio("Analysis mode", ["Tone, music or noise", "Frequency sweep"],
                        help="Tone, music or noise: block-wise analysis as before. Frequency sweep: the "
                             "frequency is tracked from the signal itself (a constant lead-in tone such as "
                             "1 kHz is found automatically) and phase and time lead are shown against frequency.")
        sweep = mode == "Frequency sweep"
        st.header("Record")
        rpm_choice = st.selectbox("Speed", ["33.33 rpm", "45 rpm", "78 rpm", "custom"])
        rpm = {"33.33 rpm": 100 / 3, "45 rpm": 45.0, "78 rpm": 78.26}.get(rpm_choice)
        if rpm is None:
            rpm = st.number_input("rpm", 10.0, 120.0, 33.33, 0.01)
        presets = SWEEP_PRESETS if sweep else RECORD_PRESETS
        record_name = st.selectbox("Record / track", list(presets) + [CUSTOM_RECORD],
                                   help="Sets the groove radius at the start and end of the track. "
                                        "Pick Custom to enter your own. The values stay editable.")
        r0, r1 = presets.get(record_name, (144.0, 64.0))
        r_outer = st.number_input("Groove radius at outer time (mm)", 30.0, 160.0, r0, 0.5,
                                  key=f"r_outer_{record_name}")
        r_inner = st.number_input("Groove radius at inner time (mm)", 30.0, 160.0, r1, 0.5,
                                  key=f"r_inner_{record_name}")
        t_outer = st.number_input("File time at outer radius (s)", 0.0, 100000.0, 0.0, 1.0)
        t_inner = st.number_input("File time at inner radius (s)  [0 = end of analysed span]",
                                  0.0, 100000.0, 0.0, 1.0)
        st.header("Analysis")
        block = 10.0 if sweep else st.number_input("Block length (s)", 2.0, 120.0, 10.0, 1.0)
        start = st.number_input("Analyse from (s)", 0.0, 100000.0, 0.0, 1.0)
        end = st.number_input("Analyse to (s)  [0 = end of file]", 0.0, 100000.0, 0.0, 1.0)
        contact_w = st.number_input("Contact width across groove (µm)", 5.0, 80.0, 20.0, 0.5,
                                    help="Distance between the two groove-wall contact points. "
                                         "Default 20 µm (about 25 µm for a 0.7 mil tip in a 90° groove).")
        static_off = st.number_input("Known static channel offset (µs, positive = R leads)",
                                     -50.0, 50.0, 0.0, 0.1,
                                     help="E.g. measured with a loopback test. Subtracted before "
                                          "the tracking angle is computed.")
        with st.expander("Advanced"):
            fmin = st.number_input("Delay band low (Hz)", 50.0, 5000.0, 100.0, 50.0)
            fmax = st.number_input("Delay band high (Hz)", 1000.0, 20000.0, 10000.0, 500.0)
            max_sigma = st.number_input("Maximum uncertainty per block (µs)", 0.05, 20.0, 1.0, 0.05,
                                        help="A block is dropped if its standard error exceeds this.")
            min_match = st.slider("Minimum signal match for a block", 0.05, 0.99, 0.20, 0.01,
                                  help="Share of the signal energy that is coherent between L and R. "
                                       "The uncertainty limit below is the main quality gate.")
            min_coh = st.slider("Minimum coherence for band phases", 0.3, 0.99, 0.80, 0.01,
                                help="Octave and third-octave band phases are only shown above this.")
            silence_db = st.number_input("Silence threshold (dBFS)", -120.0, -20.0, -60.0, 1.0)
            amp_exp = st.number_input("Level weighting exponent", 0.0, 3.0, 1.0, 0.5,
                                      help="Weights each frequency bin by its signal level to this "
                                           "power, so strong components outvote weak coherent junk "
                                           "such as clicks and harmonics. 0 = off.")
            max_lag = st.number_input("Maximum delay searched (µs)", 20.0, 1000.0, 100.0, 10.0,
                                      help="Keep this below half a period of a test tone "
                                           "(500 µs at 1 kHz, 159 µs at 3.15 kHz).")
        sw = dict(sw_flo=30.0, sw_fhi=20000.0, sw_nseg=8192, sw_comp="off", sw_fit_lo=500.0, sw_fit_hi=8000.0,
                  sw_const=False, sw_smooth=7, sw_prom=20.0, sw_match=0.90, sw_band=0.03, sw_pol="auto")
        if sweep:
            st.header("Sweep settings")
            sw["sw_flo"] = st.number_input("Lowest frequency tracked (Hz)", 10.0, 1000.0, 30.0, 5.0)
            sw["sw_fhi"] = st.number_input("Highest frequency tracked (Hz)", 1000.0, 24000.0, 20000.0, 500.0)
            sw["sw_nseg"] = st.selectbox("Analysis window (samples)", [2048, 4096, 8192, 16384, 32768], index=2,
                                         help="Longer windows resolve low frequencies better, shorter ones "
                                              "follow a fast sweep better. 8192 is 170 ms at 48 kHz.")
            pol_label = st.radio("R polarity", ["Auto-detect", "Normal (in phase)", "Inverted (out-of-phase track)"],
                                 help="A track with vertical modulation (such as track 4 of the TRS-1007) has R "
                                      "and L in antiphase: about 180 degrees apart. 'Inverted' turns R round "
                                      "before the analysis so that only the delay is measured. Auto-detect "
                                      "decides from the phase at 250-2000 Hz.")
            sw["sw_pol"] = {"Auto-detect": "auto", "Normal (in phase)": "normal",
                            "Inverted (out-of-phase track)": "inverted"}[pol_label]
            comp_label = st.radio("Delay compensation (phase slope)",
                                  ["Off", "Remove the known static offset", "Fit the delay from the data"],
                                  index=2,
                                  help="A time delay gives a phase that grows in proportion to frequency. "
                                       "This option subtracts that slope so that only the part that is NOT a "
                                       "plain delay remains. 'Known static offset' uses the value in the "
                                       "sidebar. 'Fit' finds the delay from the data in the band below.")
            sw["sw_comp"] = {"Off": "off", "Remove the known static offset": "static",
                             "Fit the delay from the data": "fit"}[comp_label]
            sw["sw_fit_lo"] = st.number_input("Delay fit band low (Hz)", 50.0, 10000.0, 500.0, 50.0,
                                              disabled=sw["sw_comp"] != "fit")
            sw["sw_fit_hi"] = st.number_input("Delay fit band high (Hz)", 500.0, 20000.0, 8000.0, 500.0,
                                              disabled=sw["sw_comp"] != "fit")
            sw["sw_const"] = st.checkbox("Also fit a constant phase offset", value=False,
                                         disabled=sw["sw_comp"] != "fit",
                                         help="Fits phase = constant + 360 · f · delay. A flat compensated curve "
                                              "at 0° means a pure delay; flat at some other value means a fixed "
                                              "phase error (it shows up as a lead that falls as 1/f).")
            sw["sw_smooth"] = st.slider("Smoothing (frames)", 1, 31, 7, 2,
                                        help="Running median over this many neighbouring frames for the lines. "
                                             "The raw frames are drawn faint behind.")
            sw["sw_trim"] = st.checkbox("Trim to the track automatically", value=True,
                                        help="Ignores everything before the 1 kHz pilot tone is first detected "
                                             "and everything later than the track length after that. The radius "
                                             "is then counted from the start of the pilot tone to the end of "
                                             "the track length, unless you set the times in the sidebar.")
            sw["sw_len"] = st.number_input("Track length from the start of the pilot tone (s)", 5.0, 600.0, 60.0, 1.0,
                                           disabled=not sw["sw_trim"])
            with st.expander("Sweep quality gates"):
                sw["sw_prom"] = st.number_input("Minimum peak prominence (dB)", 3.0, 60.0, 20.0, 1.0,
                                                help="How far the tracked tone must stand above the rest of "
                                                     "the spectrum in that frame.")
                sw["sw_match"] = st.slider("Minimum signal match", 0.30, 0.999, 0.90, 0.01,
                                           help="Share of the energy around the tone that agrees between L and R.")
                sw["sw_band"] = st.number_input("Band around the tone (fraction of its frequency)", 0.005, 0.20,
                                                0.03, 0.005, format="%.3f",
                                                help="Widened automatically when the sweep moves fast.")
        st.header("Tonearm geometry (optional)")
        use_arm = st.checkbox("Overlay arm geometry and fit")
        eff_len = st.number_input("Effective length (mm)", 150.0, 400.0, SME_V["eff_length"], 0.01)
        p2s_mode = st.radio("Pivot position given as", ["Pivot to spindle", "Overhang"],
                            horizontal=True)
        if p2s_mode == "Pivot to spindle":
            p2s = st.number_input("Pivot to spindle (mm)", 150.0, 400.0, SME_V["pivot_spindle"], 0.01,
                                  help="Effective length minus overhang, not the effective length.")
        else:
            ov = st.number_input("Overhang (mm)", -20.0, 60.0, 17.29, 0.01,
                                 help="Stylus overhang past the spindle; pivot to spindle = "
                                      "effective length − overhang.")
            p2s = eff_len - ov
        beta = st.number_input("Offset angle (deg)", 0.0, 40.0, SME_V["offset_angle"], 0.01)
        if use_arm:
            nl = arm_nulls(eff_len, p2s, beta)
            st.caption(f"Overhang {eff_len - p2s:.2f} mm · null radii: "
                       + (", ".join(f"{x:.1f}" for x in nl) + " mm" if nl
                          else "none between 40 and 160 mm"))
            if len(nl) != 2:
                st.warning("These values do not give two null points. Check that pivot to "
                           "spindle is the effective length minus the overhang, and that the "
                           "offset angle is right.")
        flip_geo = st.checkbox("Reverse geometry sign",
                               help="Tick if the measured curve runs opposite to the theoretical one "
                                    "(left-hand arm, swapped channel wiring).")
        fit_arm_on = st.checkbox(
            "Fit the manual curve to the data", disabled=not use_arm,
            help="Adjusts the geometry parameters ticked below so that the arm curve matches the measured "
                 "time lead. The contact width above stays fixed. The fitted values replace the manual "
                 "ones on the plot.")
        fit_free_sel = st.multiselect(
            "Parameters to fit", ["Overhang (pivot to spindle)", "Offset angle", "Effective length"],
            default=["Overhang (pivot to spindle)", "Offset angle"], disabled=not (use_arm and fit_arm_on),
            help="Effective length is badly determined by a single side. Leave it fixed unless you have to.")
        fit_offset = st.checkbox("Also fit the static offset", value=False, disabled=not (use_arm and fit_arm_on),
                                 help="Off: the geometry has to explain the level of the curve, with the static "
                                      "offset set in the sidebar (0 for a clean chain). On: a fixed L/R delay "
                                      "is fitted too and applied to the measured curve, which lets the "
                                      "geometry drift (on the Ellington it moved the outer null from 122 to "
                                      "100 mm). Tick it only if the record has a real fixed offset.")
        ang_off = st.number_input("Constant angle offset (deg)", -15.0, 15.0, 0.0, 0.05,
                                  help="A fixed number of degrees added to the theoretical curve at every radius: "
                                       "the sum of the cartridge's alignment error and the record's own HTA error "
                                       "(positive = R leads). It has the same effect on the curve as changing the "
                                       "offset angle. Leave at 0 unless you know it, or tick the fit below.")
        fit_dang = st.checkbox("Also fit the constant angle offset", value=False, disabled=not (use_arm and fit_arm_on),
                               help="Fits one angle that is the same at every radius (cartridge plus record HTA "
                                    "error). It cannot be told apart from the offset angle, so 'Offset angle' is "
                                    "then left out of the parameters to fit. The static offset (a fixed time, "
                                    "growing with radius in degrees) can be fitted at the same time; the two "
                                    "have different shapes.")
        fit_plausible = st.checkbox("Keep the null points realistic (55–90 and 100–145 mm)", value=True,
                                    disabled=not (use_arm and fit_arm_on),
                                    help="A pivoted arm has two nulls inside the record. Without this the fit "
                                         "can choose geometry that no real arm has.")
        st.header("Smoothing of tracking-error plot")
        smooth_n = st.slider("Smoothing window (blocks)", 1, 31, 1, 2,
                             help="1 = off. Running median or mean over this many neighbouring blocks, "
                                  "applied to the tracking-error panel only. The raw blocks are drawn faint "
                                  "behind the smoothed line; CSV and summary stay unsmoothed.")
        smooth_kind = st.radio("Smoothing type", ["median", "mean"], horizontal=True,
                               help="Median ignores single bad blocks; mean is smoother but follows outliers.")
        st.header("Plot Y ranges")
        ylim_track = yrange("tracking error (deg)", -5.0, 5.0, "yt")
        ylim_time = yrange("time R − L (µs)", -10.0, 10.0, "ytm")
        ylim_phase = yrange("band phase (deg)", -10.0, 10.0, "yph")

    P = dict(smooth_n=smooth_n, smooth_kind=smooth_kind, record_name=record_name, rpm=rpm, r_outer=r_outer, r_inner=r_inner, t_outer=t_outer, t_inner=t_inner,
             block=block, start=start, end=end, contact_width_um=contact_w,
             static_offset_us=static_off, fmin=fmin, fmax=fmax, min_coh=min_coh, min_match=min_match,
             silence_db=silence_db, max_lag_us=max_lag, max_sigma_us=max_sigma, amp_exp=amp_exp, use_arm=use_arm,
             eff_length=eff_len, pivot_spindle=p2s, offset_angle=beta, flip_geo=flip_geo,
             fit_arm=bool(use_arm and fit_arm_on), fit_offset=bool(fit_offset), fit_plausible=bool(fit_plausible),
             angle_offset_deg=float(ang_off), fit_dang=bool(use_arm and fit_arm_on and fit_dang),
             fit_free=tuple({"Overhang (pivot to spindle)": "overhang", "Offset angle": "angle",
                             "Effective length": "length"}[x] for x in fit_free_sel
                            if not (fit_dang and x == "Offset angle")),
             ylim_track=ylim_track, ylim_time=ylim_time, ylim_phase=ylim_phase, **sw)
    if sweep:     # sweep mode: the theory is the SME V curve, or the manual arm geometry when the overlay is on
        rg_ = np.arange(40.0, 160.01, 0.25)
        if use_arm:
            P["theory"] = (rg_, geo_error(rg_, P))
            P["theory_label"] = (f"manual arm geometry (L={eff_len:g} / P2S={p2s:.2f} / β={beta:g}°"
                                  + (f", offset {ang_off:+g}°" if ang_off else "") + ")")
            P["theory_opt"] = (rg_, geo_error(rg_, P, "sme"))
        else:
            P["theory"] = (rg_, geo_error(rg_, P, "sme"))
            P["theory_label"] = (f"{SME_V['name']} ({SME_V['eff_length']:g} / {SME_V['pivot_spindle']:g} / "
                                 f"{SME_V['offset_angle']:g}°)")
            P["theory_opt"] = None

    up = st.file_uploader("Stereo recording of a MONO record (WAV or FLAC)", type=["wav", "flac"])
    with st.expander("Method and limits"):
        st.markdown(
            "**Convention.** Everything is R minus L and positive means R leads: "
            "phase = arg(R·conj(L)), time = t_L − t_R, and for a pure time offset "
            "phase = +360·f·time.\n\n"
            "**Time and phase** are found automatically, whether the record carries music, noise or a "
            "single test tone. For each block the app compares L and R in the frequency domain. Every "
            "frequency bin is weighted by how well L and R agree there (coherence), so bins that carry "
            "a coherent signal dominate and bins that carry only noise count for almost nothing. A "
            "line through the origin is fitted to phase against frequency; its slope is the time offset. "
            "The shaded band on the time plot is the estimated standard error. Blocks with a poor signal "
            "match or a large uncertainty are skipped. A single tone is unambiguous only within half a "
            "period (±500 µs at 1 kHz); tones above about 5 kHz are not reliable.\n\n"
            "**Tracking error (experimental model).** The two groove-wall contact points are "
            "about 20 µm apart across the stylus (the default; set in the sidebar). A horizontal tracking error d rotates that axis "
            "and shifts the contact points by w·sin d along the groove, so the channels read "
            "the same modulation w·sin d / v apart in time (v = groove speed at that radius). "
            "The angle shown is sin d = time · v / w. It assumes that all of the L/R "
            "time difference comes from tracking geometry. Azimuth error, cartridge and "
            "electronic differences, and your sound card add to it. The contact width and the "
            "static offset are the values set in the sidebar; they are not fitted unless you tick "
            "*Also fit the static offset*.\n\n"
            "**Radius vs time** is assumed linear between the two radii you enter (constant groove "
            "pitch). Real records vary the pitch with the programme, so the radius can be off by a "
            "millimetre or two.\n\n"
            "**Geometry sign.** The tracking error is drawn with the textbook sign (positive beyond "
            "the outer null, negative between the nulls, positive inside the inner null), and a "
            "positive error is taken to mean R leads. This coupling was set from measured data and "
            "is not derived from first principles. If the measured curve runs opposite to the "
            "theoretical one, tick *Reverse geometry sign*. A very small angle gives a very small delay: "
            "5° at r = 100 mm is only about 6 µs.")

    if sweep:
        with st.expander("Sweep mode: how to read it"):
            st.markdown(SWEEP_GUIDE)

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
        res = analyse_sweep(tmp, P, bar) if sweep else analyse(tmp, P, bar)
        bar.empty()
    except Exception as e:                                  # noqa: BLE001
        st.error(f"Analysis failed: {e}")
        return
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)

    if sweep:
        render_sweep(res, P, up)
        return

    S = summarise(res, P)
    st.subheader(f"{up.name}  ·  {SCRIPT_NAME} REV{REV}")
    st.caption(f"{res['fs']} Hz, {res['duration']:.1f} s, {S['n_blocks']} blocks of {P['block']:g} s "
               f"analysed, {S['n_good']} accepted (signal match ≥ {P['min_match']:g} and "
               f"uncertainty ≤ {P['max_sigma_us']:g} µs)"
               + (f", median uncertainty {S['sigma_med']:.2f} µs" if "sigma_med" in S else ""))
    if "median" in S:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Median time (R leads +)", f"{S['median']:+.2f} µs",
                  f"{S['samples']:+.3f} samples", delta_color="off")
        c2.metric("Spread (std)", f"{S['std']:.2f} µs", f"{S['mn']:+.2f} … {S['mx']:+.2f}",
                  delta_color="off")
        c3.metric("Drift across span", f"{S.get('drift', float('nan')):+.3f} µs/min")
        ph1k = [b for b in S["bands"] if b[0] == 1000]
        c4.metric("Phase @ 1 kHz", f"{ph1k[0][1]:+.2f}°" if ph1k else "n/a (no signal there)")

    fig = make_fig(res, P, up.name)
    show_fig(fig)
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
        for rr_, m_, g_, sme_ in S["table"]:
            row = {"radius (mm)": f"{rr_:.1f}", "measured (deg)": f"{m_:+.2f}"}
            if P["use_arm"]:
                row["manual arm (deg)"] = f"{g_:+.2f}"
                row[f"{SME_V['name']} optimal (deg)"] = f"{sme_:+.2f}"
            tab.append(row)
        st.table(tab)
        af = res.get("arm_fit")
        if af:
            sd = af["sd"]
            st.markdown("**Fitted arm geometry**")
            st.table([{"parameter": "Effective length (mm)", "fitted": f"{af['L']:.2f}",
                       "± (1σ)": f"{sd['length']:.2f}" if "length" in sd else "fixed"},
                      {"parameter": "Pivot to spindle (mm)", "fitted": f"{af['D']:.2f}",
                       "± (1σ)": f"{sd['overhang']:.2f}" if "overhang" in sd else "fixed"},
                      {"parameter": "Overhang (mm)", "fitted": f"{af['L'] - af['D']:.2f}", "± (1σ)": ""},
                      {"parameter": "Offset angle (°)", "fitted": f"{af['beta']:.2f}",
                       "± (1σ)": f"{sd['angle']:.2f}" if "angle" in sd else "fixed"},
                      {"parameter": "Static offset (µs)", "fitted": f"{af['offset_us']:.2f}",
                       "± (1σ)": f"{sd['offset']:.2f}" if "offset" in sd else "fixed"},
                      {"parameter": "Constant angle offset (°)", "fitted": f"{af['dang']:+.2f}",
                       "± (1σ)": f"{sd['dang']:.2f}" if "dang" in sd else "fixed"}])
            st.write(f"Null radii: {', '.join(f'{x:.1f}' for x in af['nulls']) or 'none'} mm · "
                     f"residual rms {af['rms_deg']:.2f}° (start values: {af['rms0_deg']:.2f}°) · "
                     f"{af['n']} blocks.")
            notes = []
            if len(af["nulls"]) != 2:
                notes.append("The fitted geometry does not have two null points.")
            if af["edge"]:
                notes.append("A parameter sits at its limit (" + ", ".join(af["edge"]) + ").")
            big = [k_ for k_, v_ in sd.items() if not np.isfinite(v_) or (k_ == "length" and v_ > 10)
                   or (k_ != "length" and v_ > 2)]
            if big:
                notes.append("Poorly determined: " + ", ".join(big) + ".")
            notes.append("The record covers only part of the arm's range and the contact width is assumed, so "
                         "the fitted geometry describes the shape of this curve. It is not a measurement of "
                         "the arm; compare it with your own measured overhang and offset angle.")
            st.caption(" ".join(notes))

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
