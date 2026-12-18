# Read noise

Scripts that measure the CCDs' read noise and its correlation between pixels, and its effect on the variance of
extracted spectra.

Set up drp_stella (with the stack's `setup -k -j -r`) before running anything here, and run from this directory
(the scripts import `rnUtils.py`). The defaults are the butler repo `/work/datastore` on the Hilo cluster and the
raw collection `PFS/raw/sps`; visits are given as `152323..152346,153022` (ranges inclusive).

## PIPE2D-2081: the read noise is correlated along a row

Where read noise dominates (the ends of r, short or faint exposures, darks) the extracted variance in pfsArm is
wrong: in shutter-closed 900 s darks the width of flux/√variance is 0.85–0.96 in b and mostly 0.89–0.96 in r
(1.18 in r1's amplifier 3). The two-dimensional variance is right, but `FiberTraceSet::extractSpectra`'s
variance assumes independent pixels, and the read noise is correlated along a row (the serial direction): in
most amplifiers by about −0.05, −0.08 and +0.03 at lags of 1, 2 and 3 pixels. The overscans show the same, so it
comes from the readout.

| script | what it does |
|---|---|
| `measureRowCorrelation.py` | Per amplifier, the read noise (against `amp.getReadNoise()`), its autocorrelation along a row (lags 1–12) and between rows, from raw biases. By default each bias less the mean of the others; `--pairs` uses differences of consecutive pairs, which mis-measures b1's pick-up (below). Writes a JSON reference. |
| `overscanCorrelation.py` | The same from single exposures' parallel and serial overscans, compared with the reference. The parallel overscan (rows after the data, the data's columns) reproduces the image area's correlations to a few thousandths on biases, darks and sky exposures; the serial overscan does worse. |
| `predictExtractedWidth.py` | Per amplifier, the width of flux/√variance in extracted darks against the prediction: noise with the reference correlation extracted as drp_stella does, times the two-dimensional image's width (the zero-lag error). |
| `pickupPhase.py` | A periodic pick-up's frequency, and its phase frame by frame and amplifier by amplifier. |
| `rnUtils.py` | Shared code: amplifier regions, cleaning, autocorrelation, the extraction simulation. |

The darks were extracted with drp_stella's `reduceExposure` and `reduceExposure:doDetectIIS=False` (without it
only the engineering fibres are extracted from a dark): `u/rhl/tmp/darkext-r31b` (r) and
`u/rhl/tmp/darkext-r31-b` (b), 900 s darks of Run 31 starting at 153022. The biases are 152323–152346
(2026-10-22).

```
python measureRowCorrelation.py --arm r --spectrograph 4 --visits 152323..152346 --out rnacf_r4.json
python overscanCorrelation.py --arm r --spectrograph 4 --visits 154001,154004 --reference rnacf_r4.json
python predictExtractedWidth.py --arm r --spectrograph 4 --collections u/rhl/tmp/darkext-r31b --reference rnacf_r4.json
python pickupPhase.py --arm b --spectrograph 1 --visits 152323..152346,153022..153033
```

Results (2026-12-18):

* Every amplifier's extracted width is predicted to 0.003–0.011 rms per detector.
* The read noise at zero lag matches `amp.getReadNoise()` to 0.04 e⁻ except in r1's amplifier 6 (4.34 given,
  4.10 measured) and r2's amplifier 6 (4.11 given, 3.52 measured).
* r1's amplifier 3 has low-frequency noise (+0.16, +0.06, +0.09, +0.08 at lags 1–4), so its extracted variance
  is too small.
* b1's pick-up is a free-running sinusoid of 0.3397 cycles per pixel (period 2.94 pixels), common to all eight
  amplifiers, whose phase advances 2.50 rad per row (hence −0.08 between adjacent rows) and is random from frame
  to frame, wandering within a frame. Consecutive frames therefore correlate at up to ±0.1 pixel by pixel, and
  differences of pairs of frames mis-measure the correlation according to the two frames' relative phase.
* The coefficients are stable (lags 1–3 agree to about 0.01 between biases of 2026-10-22, darks of early
  November and sky exposures of 2026-11-10), and one exposure's parallel overscan measures them to about 0.005,
  so they can be measured on every exposure.
