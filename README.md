# Mono record channel timing

Streamlit app that analyses a stereo recording of a **mono test record**. Both channels carry the same signal, so any systematic L/R difference is channel skew. The app measures it block by block along the record:

- **Time difference** between the channels in µs (and in samples)
- **Phase difference** in octave bands from 250 Hz to 8 kHz
- **Level difference** and L/R **coherence**
- **Horizontal tracking error** versus groove radius, derived from the time difference (experimental model, see below), optionally overlaid on the geometric error of your tonearm

## Sign convention

Everything is **R minus L, and positive means R leads**.

| Quantity | Definition | Positive means |
|---|---|---|
| Phase | `arg(R · conj(L))` | R leads in phase |
| Time | `t_L − t_R` | R arrives earlier |
| Tracking error | same sign as time and phase | R leads |

For a pure time offset: `phase = +360 · f · time`.

## Method

Per block (default 20 s) the app computes the Welch cross-spectrum of L and R (Hann, 50 % overlap, 8192 points).

- **Time:** coherence-weighted PHAT cross-correlation over 300–8000 Hz, upsampled 16×, parabolic peak refinement.
- **Phase:** band-summed cross-spectrum in octave bands.
- Blocks below the silence threshold or the minimum coherence (0.80 by default) are skipped.
- The file is read block by block with `soundfile`, so a full side at 48 kHz needs little memory.

## Tracking error model (experimental)

The two groove-wall contact points are about `w` apart across the stylus (about 25 µm for a 0.7 mil tip in a 90° groove). A horizontal tracking error `d` rotates that axis, which shifts the contact points by `w·sin(d)` *along* the groove. The channels then read the same modulation `w·sin(d)/v` apart in time, where `v = 2π·r·rpm/60` is the groove speed at radius `r`. The app solves `sin(d) = time · v / w`.

Assumptions and limits:

- All of the L/R time difference is assumed to come from tracking geometry. Azimuth error, cartridge and electronic differences and your sound card add to it. Subtract a known static offset (for example from a loopback test) with the sidebar field.
- Radius is assumed to be linear in time between the two radii you enter (constant groove pitch). Real records vary the pitch, so the radius can be off by a millimetre or two.
- The absolute angle scales with the contact width `w`. With the tonearm geometry entered, the app fits `measured = offset + k · geometric`. The offset is the skew that does not follow the geometry, and a `k` far from 1 means the model or `w` does not fit.
- The effect is small. 5° at r = 100 mm is only about 6 µs, so noisy records limit the resolution.
- The geometry sign is derived for a right-hand pivot and a record turning counter-clockwise.

## Use

1. Upload a stereo WAV or FLAC of a mono record.
2. Enter the groove radius and the file time at the outer and inner end of the span you analyse (leave out lead-in and run-out).
3. Optionally enter effective length, pivot-to-spindle distance and offset angle of your tonearm.
4. Press **Analyse**. The plot (PNG) and the per-block and spectrum data (CSV) can be downloaded.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

`.streamlit/config.toml` raises the upload limit to 2000 MB for full-side recordings.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE)
