"""The SKY-fibre selection shared by the sky-table scripts (t_skybeta.py, t_skyCfit.py, t_gammaplane.py)

Taken from the head of the analysis script t_skyaban.py, which these scripts used to exec."""
import os

import numpy as np

DUST = [1152, 1473, 715, 2526, 1921, 2518, 180, 1960, 945]
rng = np.random.default_rng(42)


def rr(x):
    x = np.asarray(x)[np.isfinite(x)]
    if len(x) < 5:
        return np.nan
    q = np.percentile(x, [25, 75])
    return 0.741*(q[1] - q[0])


def removeFP(values, x, y, order=2, halfWidth=250.0, nIter=3, nSigma=3):
    u, v = x/halfWidth, y/halfWidth
    A = np.array([u**i*v**j for i in range(order + 1) for j in range(order + 1 - i)]).T
    good = np.isfinite(values) & np.all(np.isfinite(A), axis=1)
    if good.sum() < 3*A.shape[1]:
        return np.full_like(values, np.nan)
    for _ in range(nIter):
        c = np.linalg.lstsq(A[good], values[good], rcond=None)[0]
        res = values - np.where(np.isfinite(A), A, 0) @ c
        good &= np.abs(res) < nSigma*rr(res[good])
    return np.where(np.all(np.isfinite(A), axis=1), res, np.nan)


def notEdge(d):
    """The PFI-edge (AG camera) shadowing cut, as set by the environment:

    EDGECUT=cobra (default):  drop every cobra whose patrol region the drp_stella edge model shadows anywhere
                              by more than 0.25% (d["edge"], thetaphi.core.getEdgeCobras);  this empties
                              ~45-fibre blocks in the middle of the SM1 and SM3 slits
    EDGECUT=point:            drop only the points where the model, at the fibre's position in that visit,
                              predicts more than EDGETHRESH (default 0.0025) shadowing.  The model matches the
                              sky:quartz dips within each such fibre (slope 1.2 for dips of 1-3%;  2026-12-14)
    """
    if os.environ.get("EDGECUT", "cobra") == "cobra":
        return ~d["edge"][None, :]
    from pfs.drp.stella.PfiCorrection import PfiCorrectionTask
    x, y = d["xs"], d["ys"]
    ok = np.isfinite(x) & np.isfinite(y)
    pred = np.full(x.shape, np.inf)
    pred[ok] = np.abs(PfiCorrectionTask().edge(x[ok], y[ok]))
    return pred < float(os.environ.get("EDGETHRESH", "0.0025"))


def selection(d):
    with np.errstate(invalid="ignore"):
        scanned = (((d["phiMax"] - d["phiMin"]) >= 90)[None, :]
                   & (d["phis"] >= d["phiMin"]) & (d["phis"] <= d["phiMax"]))
        use = (np.isfinite(d["vals"]) & np.isfinite(d["s"]) & scanned & (np.abs(d["s"]) < 0.2)
               & (d["status"] == 1)
               & notEdge(d) & (d["bs"] > 1.2) & ~np.isin(d["fiberId"], DUST)[None, :])
    return use
