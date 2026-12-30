"""Read the skyNorms of Runs 26-28 (u/rhl/skyNorms-2026) and the 'Sky at home' nights, fit the current models,
and save everything the alpha/beta and rotator analyses need (t_skyaban.py)

Uses the thetaphi module (../thetaphi), not the notebook.

Usage: t_skyab.py OUTDIR [NAME COLLECTION TAG]   NAME COLLECTION TAG:  read just that set (e.g. "skyNorms
       r29-30 r" u/rhl/skyNorms-2026-r29-30-noFP-r r2930), saved as skyab_TAG.npz.  (An old first argument
       NBPATH is ignored.)
"""
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # the thetaphi package
from thetaphi import core as tp  # noqa: E402

warnings.simplefilter("ignore")
args = [a for a in sys.argv[1:] if not a.endswith(".ipynb")]
outDir = args[0]
t0 = time.time()
if len(args) > 3:
    SETS = {args[-3]: (args[-2], 0, args[-1])}
else:
    SETS = {"skyNorms 2026": ("u/rhl/skyNorms-2026", 142785, "2026"),
            "skyNorms homeSky r": ("u/rhl/skyNorms-homeSky-r", 0, "homeSky")}
tp.init()
tp.loadScans()
tp.concatenateFiberFluxSets("combo r", [tp.FiberFluxSet.lookup(f"{k} r") for k in tp.thetaPhiScans],
                            correctByHomeFlux=False)
combo = tp.FiberFluxSet.lookup("combo r")
tp.skyNormSets = {n: (c, m, True, None) for n, (c, m, t) in SETS.items()}
tp.readSkyNormSets(list(SETS))
print(f"read {list(SETS)}  [{time.time() - t0:.0f}s]", flush=True)
#
# Fit the models with the module's (the notebook's) settings
#
tp.fitCombo()
FFS = tp.FiberFluxSet
model = FFS.lookup("combo r")
print(f"fitted {sum(m is not None for m in model.ffm.values())} models;  f_scale {tp.kwargs}  "
      f"[{time.time() - t0:.0f}s]", flush=True)
TargetType, FiberStatus = tp.TargetType, tp.FiberStatus
conn = tp.conn
mIndex = {fid: i for i, fid in enumerate(model.fiberId)}
for name, (_, _, tag) in SETS.items():
    ffs = FFS.lookup(name)
    fiberId = ffs.pfsConfigs[0].fiberId
    nVisit, nFiber = ffs.rawFluxes.shape
    thetas = np.array([p.cobraTheta for p in ffs.pfsConfigs])
    phis = np.array([p.cobraPhi for p in ffs.pfsConfigs])
    B = tp.butlers["drp"]
    recs = {r.id: r
            for r in B.registry.queryDimensionRecords("visit",
                                                      where=f"instrument='PFS' and visit in "
                                                            f"({','.join(map(str, ffs.visits))})")}
    ffs.dayObs = np.array([recs[v].day_obs for v in ffs.visits])
    runs = tp.getRunLabelsByMonth(ffs, model)
    # Run 31 (2026-11) isn't in the model:  label it, but use Run 30's home offsets (delta) for it
    deltaRuns = list(runs)
    for i, dObs in enumerate(ffs.dayObs):
        if runs[i] is None and int(dObs)//100 == 202611:
            runs[i], deltaRuns[i] = "Run 31 (2026-11)", "Run 30 (2026-09)"
    s = np.full((nVisit, nFiber), np.nan)
    delta = np.full((nVisit, nFiber), np.nan)
    phiMin = np.full(nFiber, np.nan)
    phiMax = np.full(nFiber, np.nan)
    for k, fid in enumerate(fiberId):
        m = model.ffm.get(fid)
        if m is None:
            continue
        s[:, k] = tp.getRelativeThroughput(m, thetas[:, k], phis[:, k])
        delta[:, k] = tp.getHomeOffsets(m, deltaRuns)
        i = mIndex[fid]
        p = model.phis[np.isfinite(model.fluxes[:, i]), i]
        p = p[np.isfinite(p)]
        if len(p):
            phiMin[k], phiMax[k] = p.min(), p.max()
    tel = tp.getTelescopeStatus(conn, ffs.visits)
    with np.errstate(all="ignore"):
        bs = ffs.getBlackSpotDistances(tp.blackSpots)
    np.savez(f"{outDir}/skyab_{tag}.npz", visits=np.array(ffs.visits), vals=ffs.rawFluxes - 1, s=s,
             delta=delta,
             thetas=thetas, phis=phis, xs=ffs.xs, ys=ffs.ys, bs=bs, phiMin=phiMin, phiMax=phiMax,
             fiberId=fiberId,
             status=np.array([p.fiberStatus for p in ffs.pfsConfigs]),
             ttype=np.array([p.targetType for p in ffs.pfsConfigs]),
             design=np.array([p.pfsDesignId for p in ffs.pfsConfigs]),
             designName=np.array([p.designName for p in ffs.pfsConfigs]),
             runs=np.array([r or "" for r in runs]),
             insrot=tel.insrot.to_numpy(dtype=float), altitude=tel.altitude.to_numpy(dtype=float),
             dayObs=np.array([recs[v].day_obs for v in ffs.visits]),
             isHomeVisit=np.array([recs[v].group_name == "cobraHome" for v in ffs.visits]),
             edge=tp.getEdgeCobras(fiberId), spec=ffs.pfsConfigs[0].spectrograph,
             mtp=np.array([_[0] for _ in tp.gfm.fiberIdToMTP(fiberId)]),
             cobraId=np.asarray(tp.gfm.fiberIdToCobraId(fiberId)))
    print(f"saved {name}: {nVisit} visits, runs {sorted(set(r for r in runs if r))}  "
          f"[{time.time() - t0:.0f}s]", flush=True)
