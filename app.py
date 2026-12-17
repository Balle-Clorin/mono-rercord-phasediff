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
REV = 7          # REV7: fit the manual arm curve to the data (static offset only fitted on request); REV6: two arm-geometry curves, SME V optimal and manual; REV5: robust phase fit, harmonic and distortion bins are rejected; REV4: optional smoothing of the tracking-error plot; REV3: record presets; REV2: level-weighted estimator
RECORD_PRESETS = {                       # name: (outer radius mm, inner radius mm)
    "AP Ellington Masterpieces, side 1": (144.0, 64.0),
    "Sperling 1 kHz": (146.0, 57.5),
    "ClearAudio Trackability 3150 Hz": (127.0, 69.0),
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
    return sign * arm_geometry(r_mm, P["eff_length"], P["pivot_spindle"], P["offset_angle"])[0]


def geo_err_params(r_mm, L, D, beta, flip=False):
    """Geometric tracking error (deg, sign as geo_error) for explicit arm parameters."""
    return (-1.0 if flip else 1.0) * arm_geometry(r_mm, L, D, beta)[0]


NULL_WINDOWS = ((55.0, 90.0), (100.0, 145.0))      # plausible inner / outer null radii (mm)


def closed_nulls(L, D, beta_deg):
    """Null radii of the textbook error: r = L sin(b) +- sqrt(D^2 - L^2 cos^2(b)); None if there are none."""
    b = np.radians(beta_deg)
    disc = D ** 2 - (L * np.cos(b)) ** 2
    if disc < 0:
        return None
    return L * np.sin(b) - np.sqrt(disc), L * np.sin(b) + np.sqrt(disc)


def fit_arm(rad, lead_us, P, free=("overhang", "angle"), fit_offset=True, plausible=True):
    """Fit arm geometry to the measured time lead:  lead = c0 + (w/v) sin(geometric error).
    free: any of 'overhang' (pivot to spindle D), 'angle' (offset angle), 'length' (effective length).
    The contact width w is taken from P and stays fixed, so the amplitude of the curve is set by the
    geometry. c0 is the static offset (fitted, or P['static_offset_us'] if fit_offset is False).
    Returns dict(L, D, beta, offset_us, rms_us, rms0_us, n, nulls, edge) or None."""
    from scipy.optimize import least_squares
    rad, lead_us = np.asarray(rad, float), np.asarray(lead_us, float)
    ok = np.isfinite(rad) & np.isfinite(lead_us)
    if ok.sum() < 6 or not free:
        return None
    r, y = rad[ok], lead_us[ok]
    v = 2 * np.pi * r * 1e-3 * P["rpm"] / 60
    w = P["contact_width_um"] * 1e-6
    flip = bool(P.get("flip_geo"))
    L0, D0, B0 = P["eff_length"], P["pivot_spindle"], P["offset_angle"]

    def unpack(x):
        i, L, D, B = 0, L0, D0, B0
        if "length" in free:
            L = x[i]; i += 1
        if "overhang" in free:
            D = L - x[i]; i += 1        # parameter is the overhang, so D follows L
        elif "length" in free:
            D = D0 - (L0 - L)           # keep the overhang when only the length is free
        if "angle" in free:
            B = x[i]
        return L, D, B

    def pred(x):
        L, D, B = unpack(x)
        return w * np.sin(np.radians(geo_err_params(r, L, D, B, flip))) / v * 1e6

    def penalty(x):
        """Soft constraint (in us per mm): both nulls inside realistic windows."""
        if not plausible:
            return 0.0
        L, D, B = unpack(x)
        nl = closed_nulls(L, D, B)
        if nl is None:
            return 50.0
        (a1, b1), (a2, b2) = NULL_WINDOWS
        n1, n2 = nl
        return 0.5 * (max(0, a1 - n1) + max(0, n1 - b1) + max(0, a2 - n2) + max(0, n2 - b2))

    def resid(x):
        p = pred(x)
        c0 = float(np.mean(y - p)) if fit_offset else P["static_offset_us"]
        return np.append(y - p - c0, penalty(x))

    lo, hi, base = [], [], []
    if "length" in free:
        lo.append(150.0); hi.append(400.0); base.append(L0)
    if "overhang" in free:
        lo.append(0.0); hi.append(45.0); base.append(L0 - D0)
    if "angle" in free:
        lo.append(5.0); hi.append(45.0); base.append(B0)
    starts = [np.array(base)]
    grid_ov, grid_b = (5, 12, 18, 25, 32), (12, 18, 24, 30, 36)
    for ov in (grid_ov if "overhang" in free else (None,)):
        for b in (grid_b if "angle" in free else (None,)):
            x = list(base)
            j = 0
            if "length" in free:
                j += 1
            if "overhang" in free:
                x[j] = ov; j += 1
            if "angle" in free:
                x[j] = b
            starts.append(np.array(x, float))
    best = None
    for x0 in starts:
        try:
            sol = least_squares(resid, np.clip(x0, lo, hi), bounds=(lo, hi), x_scale=1.0)
        except Exception:
            continue
        if np.all(np.isfinite(sol.fun)) and (best is None or sol.cost < best.cost):
            best = sol
    if best is None:
        return None
    L, D, B = unpack(best.x)
    c0 = float(np.mean(y - pred(best.x))) if fit_offset else float(P["static_offset_us"])
    rms = float(np.sqrt(np.mean(best.fun[:-1] ** 2)))
    r0 = resid(np.array(base))[:-1]
    edge = [n for n, xv, l, h in zip([f for f in ("length", "overhang", "angle") if f in free],
                                    best.x, lo, hi) if abs(xv - l) < 1e-3 or abs(xv - h) < 1e-3]
    names = [f for f in ("length", "overhang", "angle") if f in free]
    try:
        cov = rms ** 2 * np.linalg.inv(best.jac[:-1].T @ best.jac[:-1])
        sd = {n_: float(np.sqrt(max(cov[i, i], 0.0))) for i, n_ in enumerate(names)}
    except np.linalg.LinAlgError:
        sd = {n_: float("nan") for n_ in names}
    return dict(L=float(L), D=float(D), beta=float(B), offset_us=c0, rms_us=rms, sd=sd,
                rms0_us=float(np.sqrt(np.mean(r0 ** 2))), n=int(ok.sum()),
                nulls=arm_nulls(L, D, B), edge=edge, plausible=bool(plausible))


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
                          P.get("fit_plausible", True))
        if arm_fit:
            Pf = {**P, "eff_length": arm_fit["L"], "pivot_spindle": arm_fit["D"],
                  "offset_angle": arm_fit["beta"]}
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
    Pf = {**P, "eff_length": f["L"], "pivot_spindle": f["D"], "offset_angle": f["beta"]}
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
    style(x, "Phase R − L by octave band  (positive = R leads)", "time (s)", "degrees")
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
              "frequency (Hz)", "degrees")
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
                 label=f"{'Fitted' if fitted else 'Manual'} ({P['eff_length']:.2f} / {P['pivot_spindle']:.2f} / {P['offset_angle']:.2f}°)")
        axt.legend(loc="lower right", fontsize=BASE_FONT - 4, facecolor=BG, edgecolor=GRID,
                   labelcolor=FG, framealpha=0.9)
    axt.axhline(0, color=GRID, lw=1.4)
    axt.set_xlim(min(60.0, P["r_inner"] - 2.5), max(150.0, P["r_outer"] + 2.5))
    if P.get("ylim_track"):
        axt.set_ylim(*P["ylim_track"])
    style(axt, "Horizontal tracking error vs groove radius  (positive = R leads)",
          "groove radius (mm)", "degrees")

    rec = P.get("record_name")
    desc = ((f"{rec} · " if rec and rec != CUSTOM_RECORD else "")
            + f"{P['rpm']:.2f} rpm · r {P['r_outer']:g} → {P['r_inner']:g} mm · "
            f"block {P['block']:g} s · "
            + f"{P['fmin']:g}–{P['fmax']:g} Hz · "
            + f"contact width {P['contact_width_um']:g} µm"
            + (f" · arm L={P['eff_length']:.2f} P2S={P['pivot_spindle']:.2f} β={P['offset_angle']:.2f}°"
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
        out.write("band_centre_hz,phase_deg,signal_match\n")
        for a, b, c in zip(f, ph, coh):
            out.write(f"{a:.1f},{b:.3f},{c:.4f}\n")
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
        record_name = st.selectbox("Record / track", list(RECORD_PRESETS) + [CUSTOM_RECORD],
                                   help="Sets the groove radius at the start and end of the track. "
                                        "Pick Custom to enter your own. The values stay editable.")
        r0, r1 = RECORD_PRESETS.get(record_name, (144.0, 64.0))
        r_outer = st.number_input("Groove radius at outer time (mm)", 30.0, 160.0, r0, 0.5,
                                  key=f"r_outer_{record_name}")
        r_inner = st.number_input("Groove radius at inner time (mm)", 30.0, 160.0, r1, 0.5,
                                  key=f"r_inner_{record_name}")
        t_outer = st.number_input("File time at outer radius (s)", 0.0, 100000.0, 0.0, 1.0)
        t_inner = st.number_input("File time at inner radius (s)  [0 = end of analysed span]",
                                  0.0, 100000.0, 0.0, 1.0)
        st.header("Analysis")
        block = st.number_input("Block length (s)", 2.0, 120.0, 10.0, 1.0)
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
        st.header("Tonearm geometry (optional)")
        use_arm = st.checkbox("Overlay arm geometry and fit")
        eff_len = st.number_input("Effective length (mm)", 150.0, 400.0, 239.39, 0.01)
        p2s_mode = st.radio("Pivot position given as", ["Pivot to spindle", "Overhang"],
                            horizontal=True)
        if p2s_mode == "Pivot to spindle":
            p2s = st.number_input("Pivot to spindle (mm)", 150.0, 400.0, 222.10, 0.01,
                                  help="Effective length minus overhang, not the effective length.")
        else:
            ov = st.number_input("Overhang (mm)", -20.0, 60.0, 17.29, 0.01,
                                 help="Stylus overhang past the spindle; pivot to spindle = "
                                      "effective length − overhang.")
            p2s = eff_len - ov
        beta = st.number_input("Offset angle (deg)", 0.0, 40.0, 22.98, 0.01)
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
                               help="Tick if the fitted scale k comes out negative "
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
             fit_free=tuple({"Overhang (pivot to spindle)": "overhang", "Offset angle": "angle",
                             "Effective length": "length"}[x] for x in fit_free_sel),
             ylim_track=ylim_track, ylim_time=ylim_time, ylim_phase=ylim_phase)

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
        for rr_, m_, g_, sme_ in S["table"]:
            row = {"radius (mm)": f"{rr_:.1f}", "measured (deg)": f"{m_:+.2f}"}
            if P["use_arm"]:
                row["manual arm (deg)"] = f"{g_:+.2f}"
                row[f"{SME_V['name']} optimal (deg)"] = f"{sme_:+.2f}"
            tab.append(row)
        st.table(tab)
        if "fit" in S:
            c0, k, weff, rms = S["fit"]
            st.write(f"Fit: measured = offset + k · geometric. Offset **{c0:+.2f} µs**, "
                     f"k **{k:.2f}** (effective contact width {weff:.1f} µm), "
                     f"residual rms {rms:.2f} µs.")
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
                      {"parameter": "Static offset (µs)", "fitted": f"{af['offset_us']:.2f}", "± (1σ)": ""}])
            st.write(f"Null radii: {', '.join(f'{x:.1f}' for x in af['nulls']) or 'none'} mm · "
                     f"residual rms {af['rms_us']:.2f} µs (manual values: {af['rms0_us']:.2f} µs) · "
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
