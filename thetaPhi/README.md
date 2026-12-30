# θ/φ fibre throughput

Scripts that make and check the θ/φ throughput calibrations (`pfsThetaPhiModel`,
`pfsThetaPhiHome`, `pfsThetaPhiFine`) used by drp_stella's `ThetaPhiCorrectionTask`.
The correction is described in drp_doc's chapter "Fiber throughput in the patrol
region", and the files in datamodel's `datamodel.txt`.

Set up the stack with `pfs_pipe2d`, then datamodel and drp_stella from the ticket
branches below (with `setup -k -j -r`), before running anything here. The defaults
are the butler repo `/work/datastore` on the Hilo cluster and the collections named in
`thetaphi/core.py`. Set `THETAPHI_REPO` to use another repo, and `THETAPHI_CACHE` for
the cache of per-visit summaries (default `~/notebooks/visitSummaryCache`; safe to
delete).

`thetaphi/` is a package: `core.py` reads the quartz θ/φ scans and fits the smooth
model, `calibs.py` builds the calibration objects, and `gammaCheck.py` checks γ.

## PIPE2D-2021: the calibrations

The smooth model (α, the per-fibre polynomial in θ, φ, and γ) is fitted to the
quartz scans of Runs 26, 28, 29 and 30; δ (each fibre's offset at home) comes from each run's
home quartzes; the fine layer is a Gaussian process per fibre, fitted to the r sky
residuals of Runs 28, 30 and 31. The sky tables those residuals come from
(`skyab_*.npz`, `skydecomp_*.npz`) are made by the scripts in `skyTables/` (see
`skyTables/README.md`), which also has the fit of γ's plane.

| script | what it does |
|---|---|
| `makeCalibs.sh <tables> <calibdir> [<way>] [<processes>]` | runs the two steps below and writes the calibrations, named by today's date, into `<calibdir>`; refuses to overwrite |
| `t_finegpfull.py <tables> [<processes>]` | fits the fine layer's GP per fibre and scores it leaving one night out; writes `finegp_full_r<way>.npz` |
| `t_writecalibs.py <tables> <calibdir> [<processes>]` | fits the smooth model, writes the model, one home file per run, the r fine file and its QA table (every point, with those dropped from the training set marked `used` false), then reads them back and checks them |
| `t_finegp.py`, `t_skyposrepeat.py` | the fine layer's data selection and kernel; `t_finegpfull.py` and `t_writecalibs.py` run their first parts |

`ARM` and `WAY` (environment) choose the tables; `makeCalibs.sh` sets them.
The 2026-12-15 test model, home files (Runs 26, 28, 29, 30) and r fine file were
made this way from the `G6j` tables (Run 28 `G6`, Run 30 `r30i`, Run 31 `r31i`), with
datamodel and drp_stella at tickets/PIPE2D-2021; γ was added to that model afterwards,
and the writer now includes it.

## PIPE2D-2094: monitoring γ

γ is the part of the correction fixed on the PFI: a 2-D Chebyshev polynomial (a plane
for now) for the quartz's illumination against the sky's. `thetaphi/gammaCheck.py`
fits each sky visit's raw skyNorms, divided by the correction the pipeline now
applies, with a constant per spectrograph and Chebyshev terms to order 2. It then
splits the terms over the run into parts fixed on the PFI and on the telescope
(INSROT), and passes if the PFI-fixed gradient is at most 0.1%/100 mm and the
PFI-fixed m = 2 and radial terms are at most 0.2% at R = 250 mm.

`GammaCheckTask.run()` takes in-memory objects, as a pipeline task's would; `main()`
reads them from the butler and INSROT from the opDB. It is a prototype of the drp_stella
task proposed in PIPE2D-2094. Until skyNorms are written per arm (PIPE2D-2093), use
skyNorms measured from r alone.

```
python -m thetaphi.gammaCheck --collections u/rhl/skyNorms-2026-r31 \
    --model pfsThetaPhiModel-2026-12-15.fits --home pfsThetaPhiHome-2026-12-27-run31.fits \
    --fine pfsThetaPhiFine-2026-12-15-r.fits --output gammacheck_r31.npz
python tests/test_gammaCheck.py
```

Run from this directory. On Run 31 (447 visits) this reports a PFI-fixed gradient
of 1.26%/100 mm, which is γ reversed: those skyNorms' fiberNorms were made with
master's default screen correction, which already removes the plane.
