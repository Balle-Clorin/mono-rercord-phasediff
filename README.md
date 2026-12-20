# Mono record channel timing

Streamlit app that analyses a stereo recording of a **mono test record**. Both channels carry the same signal, so any systematic L/R difference is channel skew. The app measures it block by block along the record:

- **Time difference** between the channels in µs (and in samples), with a standard error per block
- **Phase difference** in octave bands from 250 Hz to 8 kHz over time, and in third-octave bands for the record average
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

The estimator is automatic. It handles music, pink noise or a single test tone without any setting.

Per block (default 10 s) the app computes the Welch cross-spectrum of L and R (Hann, 50 % overlap, 8192 points). Every frequency bin is weighted by how well L and R agree there (coherence), so bins that carry a coherent signal dominate and bins that carry only noise count for almost nothing.

1. **Coarse time:** cross-correlation with maximum-likelihood weights `γ²/(1−γ²)`, searched within ±100 µs.
2. **Fine time:** a weighted least-squares line through the origin of phase against frequency. The slope is the time offset. The weights are the inverse phase variance, `2·n·γ²/(1−γ²)`, which also gives a standard error σ for every block, multiplied by how far each bin stands out from its spectral neighbourhood (level weighting, exponent 1). That makes a test tone, or a strong partial, outvote broadband clicks and weak distortion harmonics that are coherent between the channels but do not follow the time offset. On smooth music or noise spectra the extra weight is about 1 everywhere, so the estimate keeps its full precision.
3. **Phase:** octave bands (250 Hz to 8 kHz) over time, and third-octave bands for the record average.

A block is accepted if its signal match is above the set minimum (0.2) and its σ is below the limit (1 µs). The file is read block by block with `soundfile`, so a full side at 48 kHz needs little memory.

### Accuracy (synthetic tests with known offsets, 60 s files, 10 s blocks)

| Signal | True offset | Estimated | Block scatter |
|---|---|---|---|
| Pink noise | +12.50 µs | +12.503 µs | 0.004 µs |
| Music-like noise with silences | −7.00 µs | −6.998 µs | 0.002 µs |
| 400 Hz tone with wow, +noise | +18.00 µs | +17.993 µs | 0.03 µs |
| 1 kHz tone with wow, +noise | −4.00 / +25.00 µs | −4.006 / +24.998 µs | 0.01 µs |
| 1 kHz tone with 50/100/150 Hz hum | +6.00 µs | +5.993 µs | 0.01 µs |
| 3.15 kHz and 5 kHz tones | +6.00 / +3.00 µs | +6.003 / +3.000 µs | 0.003 / 0.001 µs |
| Pink noise, SNR 0 dB | +5.00 µs | +5.09 µs | 0.43 µs |

On a real 1 kHz test-record track (22 min, with wow and clicks) the result agrees with a tone-bins-only measurement to 0.004 µs rms, and on a real music side the block-to-block scatter is about 0.25 µs.

Limits:

- A pure tone gives the time only within half a period (±500 µs at 1 kHz, ±159 µs at 3.15 kHz). Tones above about 5 kHz are not reliable, and the search window (`Maximum delay searched`) must stay below half the tone period.
- σ is a statistical lower bound. On a real record the block-to-block scatter is larger: about 0.2–0.25 µs on a full music side of 20 s blocks.
- The estimate is one time offset for the whole band. If the channels differ by a frequency-dependent phase and not a pure delay, it is a weighted compromise. The octave and third-octave band phases show that.
- Coherent signals that are not delayed, such as common-mode hum, pull the estimate towards zero in proportion to their weight (small at 50–150 Hz, since the weight grows with f²).

## Tracking error model (experimental)

The two groove-wall contact points are about `w` apart across the stylus (default 20 µm, a typical value for a microridge stylus; about 25 µm for a 0.7 mil elliptical tip in a 90° groove). A horizontal tracking error `d` rotates that axis, which shifts the contact points by `w·sin(d)` *along* the groove. The channels then read the same modulation `w·sin(d)/v` apart in time, where `v = 2π·r·rpm/60` is the groove speed at radius `r`. The app solves `sin(d) = time · v / w`.

Assumptions and limits:

- All of the L/R time difference is assumed to come from tracking geometry. Azimuth error, cartridge and electronic differences and your sound card add to it. Subtract a known static offset (for example from a loopback test) with the sidebar field.
- Radius is assumed to be linear in time between the two radii you enter (constant groove pitch). Real records vary the pitch, so the radius can be off by a millimetre or two.
- The absolute angle scales with the contact width `w`. With the tonearm geometry entered, the app fits `measured = offset + k · geometric`. The offset is the skew that does not follow the geometry, and a `k` far from 1 means the model or `w` does not fit.
- The effect is small. 5° at r = 100 mm is only about 6 µs, so noisy records limit the resolution.
- The geometric error is drawn with the textbook sign (positive beyond the outer null, negative between the nulls, positive inside the inner null), and a positive error is taken to mean R leads. This coupling was set from measured data, not derived from first principles. The fitted `k` should be positive. If it is negative, tick **Reverse geometry sign** (left-hand arm, swapped channel wiring).

## Use

1. Upload a stereo WAV or FLAC of a mono record.
2. Enter the groove radius and the file time at the outer and inner end of the span you analyse (leave out lead-in and run-out).
3. Optionally enter effective length, pivot-to-spindle distance and offset angle of your tonearm.
4. Optionally fix the Y range of the tracking error, time and band phase plots in the sidebar (the lead-in block can be far off scale).
5. Press **Analyse**. The plot (PNG) and the per-block and spectrum data (CSV) can be downloaded.

## Frequency sweep mode

Choose **Frequency sweep** under *Analysis mode* for a mono sweep (for example 29 Hz to 20 kHz, optionally with a 1 kHz tone in front). The frequency is tracked from the signal frame by frame, so no sweep law has to be entered, and only the fundamental is measured, so harmonics do not disturb the phase. The app plots phase R - L and the time lead against frequency (a pure delay is a straight phase line, a fixed phase error is a constant phase), the level difference, the tracked frequency and the tracking angle against radius. *Delay compensation* removes the phase slope 360 x f x delay, either a known static offset or a delay fitted from the data (optionally with a constant phase term), so that only the part that is not a plain delay remains.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

`.streamlit/config.toml` raises the upload limit to 2000 MB for full-side recordings.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE)
