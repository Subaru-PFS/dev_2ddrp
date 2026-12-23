# Fiber profiles

Scripts for checking fiber profiles (`fiberProfiles`) against the data. Set up
drp_stella (with the stack's `setup -k -j -r`) before running anything here. The
default butler repo is `/work/datastore` on the Hilo cluster.

## profileQuality.py (PIPE2D-2088)

Extracts a quartz exposure with a set of fiber profiles, builds the model image
(`SpectrumSet.makeImage`), and reports three diagnostics of the residual
(data − model):

1. **Width by swath:** (core − wing) residual over the core model, median over
   fibers, for each profile swath. Negative means the profiles are too narrow.
2. **Width and centre in blocks of rows** (default 32): the symmetric (core −
   wing) and antisymmetric (right − left) residuals as a fraction of the peak,
   with the scatter expected from the variance plane and the excess over it, for
   all blocks of all fibers and along the traces (each fiber's mean removed).
   Trace-centre errors show up in the antisymmetric part; the correlations
   between neighbouring fibers and neighbouring blocks show whether they are
   shared.
3. **Flux against sub-pixel phase:** optimal and ±8 px box fluxes relative to a
   smoothed version of themselves, in 0.1 px bins of trace centre − nearest
   pixel. A profile model that depends on the sub-pixel phase gives a ripple in
   "opt − box".

```
profileQuality.py --collections u/rhl/shaka-r31-opt \
    PFS/calib/pipe2d-1979/run31/fiberProfilesGen.20261117a PFS/raw/pfsConfig \
    --visit 153013 --arm r --spectrograph 1 [--profiles fiberProfiles.fits] [--save prefix]
```

The fiber profiles come from the butler unless `--profiles` gives a FITS file.
Only fibers that are illuminated, GOOD, and in the profiles are used. It takes
about 15 s per camera.

Use an exposure whose scattered light was removed the same way as for the
inputs to the profiles: the width diagnostic moves by ~0.4% between scattered-
light treatments. Compare profile sets on the same exposure.

### PIPE2D-2088 results (r1, Run 31)

The profile nodes were fitted assuming linear interpolation but evaluated with
a cubic spline, making the traces too narrow by h²/6 in σ² (0.0185 px² for
oversample 3). On the quartz 153013 r1 (cleaned the same way as the profiles'
inputs), the width went from −0.52% (old fit) to −0.03% (spline-basis fit), and
the opt − box phase ripple from 0.018% to 0.015% peak-to-peak. On the
`u/rhl/shaka-r31-opt` calexp (a different scattered-light treatment) the width
moves by about the same amount, −0.19% → +0.37%, and the excess of the width
along the traces over the noise goes from 0.04% to 0.00%.
The centre errors (antisymmetric excess ~0.5% of peak, largest at x 1890–2200)
are unchanged; they are not a profile problem.
