"""Write the theta/phi throughput calibrations (PIPE2D-2021) from the analysis, and check them

1. The smooth model:  the module's fit ("combo r", its settings:  order 3, pureHarmonics 2, ln(flux),
   per-night levels, delta per run) to the theta/phi scans, one fibre per call in NPROC workers;  written as a
   PfsThetaPhiModel with alpha for r and b (the values the sky tables use) and flags (BROKEN_COBRA, EDGE,
   POOR_COVERAGE, FIT_FAILED, NO_MODEL), and delta as a PfsThetaPhiHome per run (RUN_START:  the first night
   of its scans or sky;  to be certified from then until the next run's).
2. The fine layer (r):  t_finegp.py's sky points (Runs 28, 30, 31;  r, G6) and kernel;  one GP per fibre over
   all its points (as t_finegpfull.py), written as a PfsThetaPhiFine against that smooth model, with the
   per-fibre leave-one-night-out score from OUTDIR/finegp_full{PSUF}.npz (ARM, WAY as t_finegp.py);  and its
   QA table.
3. Read both back and check them against the analysis:  s from the file against the module's model at every
   scan point;  f from the file against the GP mean at the training points.

Usage: t_writecalibs.py SCRATCH CALIBDIR [NPROC]
"""
import datetime
import glob
import os
import sys
import warnings
import multiprocessing

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the thetaphi package beside this script
from thetaphi import core as tp                                    # noqa: E402
from thetaphi import calibs                                        # noqa: E402

S_DIR, CALIB_DIR = sys.argv[1:3]
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 16
CALIB_DATE = datetime.date.today().isoformat()
ALPHA = dict(r=0.927, b=0.953)
ALPHA_SAMPLE = dict(r="Runs 29-30 sky tables (t_skybeta.py), all fibres",
                    b="Runs 29-30 sky tables (t_skybeta.py), all fibres")
# Claude: gamma, the sky:quartz plane across the PFI with no screen correction on the quartz (fallback until
# INSTRM-2646's G is merged;  design.md section 2):  r 1.18%/100 mm towards 56 deg from 1317 sky visits of
# Runs 28, 30 and 31.  b isn't measured yet, so it has no gamma.  Only for fiberNorms made with no screen
# correction
GAMMA = dict(r=calibs.gammaFromPlane(0.0118, 56.0))
GAMMA_SRC = "r: plane, 1.18%/100mm to 56deg, 1317 sky visits Runs 28,30,31, no screen corr; b: none"
warnings.simplefilter("ignore")
os.makedirs(CALIB_DIR, exist_ok=True)

# ------------------------------------------------------------------ 1. the smooth model
tp.init()
tp.loadScans()
tp.concatenateFiberFluxSets("combo r", [tp.FiberFluxSet.lookup(f"{k} r") for k in tp.thetaPhiScans],
                            correctByHomeFlux=False)
combo = tp.FiberFluxSet.lookup("combo r")
fids = np.asarray(combo.pfsConfigs[0].fiberId)
home = combo.isHomeVisit()
with np.errstate(invalid="ignore"):
    bs = combo.getBlackSpotDistances(tp.blackSpots)
fittedPts = (~combo.isRotated()[:, None] & ~home[:, None] & (bs >= tp.minBlackSpotDistance)
             & ~((combo.thetas == 0) & (combo.phis == 0)))


def fitWork(chunk):
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(1)
    except ImportError:
        pass
    models = tp.fitFiberFluxModels(combo, chunk, order=tp.order, fitRunOffsets=tp.fitRunOffsets,
                                   offsetsPer=tp.offsetsPer,
                                   pureHarmonics=tp.pureHarmonics, fitLnFlux=tp.fitLnFlux,
                                   minBlackSpotDistance=tp.minBlackSpotDistance,
                                   excludeRotated=tp.excludeRotated, homeOffsetPer=tp.homeOffsetPer,
                                   excludePlaceholderAngles=tp.excludePlaceholderAngles,
                                   skipBroken=tp.skipBroken, method=tp.method, lsqKwargs=tp.kwargs,
                                   store=False, verbose=False)
    out = {}
    for fid, m in models.items():
        if m is None:
            continue
        j = int(np.where(fids == fid)[0][0])
        summary = calibs.summariseFit(m, np.asarray(combo.fluxes[:, j], dtype=float), combo.thetas[:, j],
                                      combo.phis[:, j],
                                      fittedPts[:, j])
        # the linear model
        summary["s"] = np.asarray(m(combo.thetas[:, j], combo.phis[:, j]), dtype=float)
        out[int(fid)] = summary
    return out


# ------------------------------------------------------------------ 2. the fine layer:  t_finegp.py's data
# and kernel
os.environ["VARIANTS"] = "A"
THIS = __file__
# t_finegp.py finds its helpers through __file__
__file__ = THIS.replace("t_writecalibs.py", "t_finegp.py")
sys.argv = [__file__, S_DIR, str(NPROC)]
src = open(__file__).read()
exec(src[:src.index("# ------------------------------------------------------------------ 4. prediction")])
__file__ = THIS
from scipy.linalg import cho_factor, cho_solve                    # noqa: E402
VARIANCES = [S0*varE*W0, S0*varE*(1 - W0)]                         # each term's variance, %^2  # noqa: F821


def makeFineQa(ptsAll, predOf, sigma):
    """The fine layer's QA table:  every point, used (in the training set) or dropped (near a black spot, or
    clipped);  looPred (from the fibre's points on other nights) is NaN for dropped points"""
    order = sorted(ptsAll)
    F = np.concatenate([np.full(len(ptsAll[f]), f) for f in order])
    V = np.concatenate([ptsAll[f][:, 5] for f in order]).astype(int)
    used = np.concatenate([ptsAll[f][:, 6] for f in order]) > 0
    looPred = np.array([predOf.get(int(f)*10**7 + int(v), np.nan) for f, v in zip(F, V)])
    return calibs.makeThetaPhiFineQa(
        F, V,
        np.concatenate([ptsAll[f][:, 2] for f in order]), np.concatenate([ptsAll[f][:, 0] for f in order]),
        np.concatenate([ptsAll[f][:, 1] for f in order]), np.concatenate([ptsAll[f][:, 3] for f in order]),
        np.full(len(F), sigma), np.where(used, looPred, np.nan), used=used,
    )


def gpWork(f):
    v = pts[f]  # noqa: F821
    th, ph, dn, e = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    k = kern(th, ph, th, ph)  # noqa: F821
    K = S0*varE*k + D0*varE*k*(dn[:, None] == dn[None, :])  # noqa: F821
    K[np.diag_indices_from(K)] += N0*varE  # noqa: F821
    w = cho_solve(cho_factor(K), e)
    # the GP mean at the training points, %
    mean = S0*varE*k @ w  # noqa: F821
    return f, w, mean


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    with multiprocessing.get_context("fork").Pool(NPROC) as pool:
        fits = {}
        for out in pool.imap_unordered(fitWork, np.array_split(fids, 8*NPROC)):
            fits.update(out)
        byLength = sorted(pts, key=lambda f_: -len(pts[f_]))  # noqa: F821
        gp = {f: (w, mean) for f, w, mean in pool.imap_unordered(gpWork, byLength, chunksize=2)}

    runLabels = np.array([("" if r is None else str(r)) for r in combo.runs])
    runs = sorted({r for r in runLabels if r})
    nights = np.asarray(combo.nights).astype(str)
    # Each run starts on its first night of observing, scans or sky (a run's sky visits can precede its scans,
    # e.g. Run 29's sky from 2026-07-15 and its scans from 07-17):  the scans' first nights (not an earlier
    # home visit that loadScans attaches to a group), and the sky tables' first nights for the same run labels
    skyStart = {}
    for f in glob.glob(f"{S_DIR}/skyab_r*.npz"):
        with np.load(f, allow_pickle=True) as t:
            if "runs" not in t.files or "dayObs" not in t.files:
                continue
            labels, days = np.asarray(t["runs"]).astype(str), np.asarray(t["dayObs"])
        for r in set(labels):
            d = int(days[labels == r].min())
            iso = f"{d//10000:04d}-{d//100 % 100:02d}-{d % 100:02d}"
            skyStart[r] = min(skyStart.get(r, iso), iso)
    runStart = [min([min(nights[(runLabels == r) & ~home])] + ([skyStart[r]] if r in skyStart else []))
                for r in runs]
    status = np.array([pc.fiberStatus for pc in combo.pfsConfigs])
    from pfs.datamodel import FiberStatus, ThetaPhiModelFlag
    flags = (np.where(np.any(status == FiberStatus.BROKENCOBRA, axis=0), int(ThetaPhiModelFlag.BROKEN_COBRA),
                      0)
             | np.where(tp.getEdgeCobras(fids), int(ThetaPhiModelFlag.EDGE), 0))
    lo, hi = tp.VisitSummary.bands["r"]
    model = calibs.makeThetaPhiModel(
        fids, fits, order=tp.order, pureHarmonics=tp.pureHarmonics, alpha=ALPHA,
        alphaSample=ALPHA_SAMPLE, flags=flags, gamma=GAMMA,
        metadata=dict(BAND_LO=float(lo), BAND_HI=float(hi), CALIB_DATE=CALIB_DATE, GAMMA_SRC=GAMMA_SRC,
                      OFFSETS_PER=tp.offsetsPer,
                      HOME_OFFSETS_PER=tp.homeOffsetPer, INPUTS="u/rhl/thetaPhi",
                      GROUPS=",".join(str(g) for g in tp.thetaPhiScans), NVISIT=len(combo.visits),
                      CODEVER="thetaphi/core.py fitFiberFluxModels;  writeup/t_writecalibs.py"),
    )
    modelFile = os.path.join(CALIB_DIR, f"pfsThetaPhiModel-{CALIB_DATE}.fits")
    model.writeFits(modelFile)
    print(f"\nwrote {modelFile}:  {np.sum(model.isGood(fids))} good models of {len(fids)};  "
          f"flags:  " + ", ".join(f"{fl.name} {np.sum((model.flags & fl) != 0)}"
                                  for fl in ThetaPhiModelFlag), flush=True)
    homeFiles = {}
    for run, start in zip(runs, runStart):
        inRun = home & (runLabels == run)
        with np.errstate(invalid="ignore"):
            nExp = np.sum(inRun[:, None] & np.isfinite(combo.fluxes) & (combo.fluxes > 0), axis=0)
        h = calibs.makeThetaPhiHome(fids, fits, run, model, nExp,
                                    metadata=dict(CALIB_DATE=CALIB_DATE, RUN_START=start,
                                                  INPUTS="u/rhl/thetaPhi"))
        tag = run.split("(")[0].strip().replace(" ", "").lower()             # "Run 30 (2026-09)" -> run30
        homeFiles[run] = os.path.join(CALIB_DIR, f"pfsThetaPhiHome-{CALIB_DATE}-{tag}.fits")
        h.writeFits(homeFiles[run])
        print(f"wrote {homeFiles[run]}:  delta for {np.sum(np.isfinite(h.delta))} fibres from {start}, "
              f"median {np.nanmedian(h.delta):+.4f}, rms {np.nanstd(h.delta):.4f}", flush=True)

    # the fine layer and its QA
    z = np.load(f"{S_DIR}/finegp_full{PSUF}.npz")  # noqa: F821
    loo = {}
    for f in np.unique(z["fiberId"]):
        l_ = (z["fiberId"] == f) & np.isfinite(z["predFull"])
        if l_.sum() > 10:
            e_, p_ = z["e"][l_], z["predFull"][l_]
            loo[int(f)] = 1 - np.mean((e_ - p_)**2)/np.mean(e_**2)
    fine = calibs.makeThetaPhiFine(
        fids, {f: (pts[f][:, 0], pts[f][:, 1]) for f in gp},  # noqa: F821
        {f: gp[f][0] for f in gp}, variances=VARIANCES,
        lTheta=[LT1, LT2], lPhi=[LP1, LP2], smoothModel=model, arm="r",  # noqa: F821
        varRemoved=np.array([loo.get(int(f), np.nan) for f in fids]),
        metadata=dict(CALIB_DATE=CALIB_DATE, RUNS="Run 28, Run 30, Run 31",
                      FIRST_RUN="Run 28", WAY=WAY,  # noqa: F821
                      D_DRIFT=float(D0), N_NOISE=float(N0), VAR_E=float(varE)),  # noqa: F821
    )
    fineFile = os.path.join(CALIB_DIR, f"pfsThetaPhiFine-{CALIB_DATE}-r.fits")
    fine.writeFits(fineFile)
    key = z["fiberId"].astype(np.int64)*10**7 + z["visit"]
    predOf = dict(zip(key.tolist(), z["predFull"].tolist()))
    qa = makeFineQa(ptsAll, predOf, np.sqrt(N0*varE))  # noqa: F821
    qaFile = os.path.join(CALIB_DIR, f"thetaPhiFineQa-{CALIB_DATE}-r.fits")
    qa.writeFits(qaFile)
    print(f"wrote {fineFile} ({os.path.getsize(fineFile)/1e6:.1f} MB:  {len(fine.theta)} points, "
          f"{np.sum(fine.numPoints > 0)} "
          f"fibres) and {qaFile} ({os.path.getsize(qaFile)/1e6:.1f} MB)", flush=True)

    # ------------------------------------------------------------------ 3. read back and check
    from pfs.datamodel import PfsThetaPhiFine, PfsThetaPhiHome, PfsThetaPhiModel
    m2 = PfsThetaPhiModel.readFits(modelFile)
    worst = 0.0
    for run, fn in homeFiles.items():
        h2 = PfsThetaPhiHome.readFits(fn)
        h2.checkSmoothModel(m2)
        want = np.array([np.nan if fits.get(int(f)) is None else fits[int(f)]["homeOffsets"].get(run, np.nan)
                         for f in fids])
        got = h2.getHomeOffset(fids)
        ok = np.isfinite(want)
        assert np.array_equal(np.isfinite(got), ok), run
        worst = max(worst, np.max(np.abs(got[ok] - want[ok]), initial=0))
    print(f"check:  delta from the Home files against the fits:  max |difference| {worst:.1e}")
    f2 = PfsThetaPhiFine.readFits(fineFile)
    f2.checkSmoothModel(m2)
    worst = 0.0
    for fid, fit in fits.items():
        j = int(np.where(fids == fid)[0][0])
        ok = np.isfinite(fit["s"])
        if ok.any():
            got = m2.evaluate(fid, combo.thetas[ok, j], combo.phis[ok, j])
            worst = max(worst, np.nanmax(np.abs(got - fit["s"][ok])))
    print("check:  s from the file against the module's model at every scan point:  max |difference| "
          f"{worst:.1e}")
    worst = 0.0
    for f, (w, mean) in list(gp.items())[::20]:
        got = 100*f2.evaluate(f, pts[f][:, 0], pts[f][:, 1])  # noqa: F821
        worst = max(worst, np.max(np.abs(got - mean)))
    print("check:  f from the file against the GP mean at the training points (every 20th fibre):  max "
          "|difference| "
          f"{worst:.1e}% (float32 storage)")
