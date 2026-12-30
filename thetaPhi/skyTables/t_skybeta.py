"""alpha and beta from a skyNorms set referenced to each night's home quartz flats:
sky/quartz - 1 = alpha*s - beta*delta

The quartz references come from the pfsMerged of the home flats reduced with the same calibs (and fiberNorms)
as the skyNorms (thetaphi's getQuartzReference, which rejects quartz with a gradient across the PFI;  n.b. the
notebook's reader uses butlers["drp"], but we need the butler of COLLECTION).  They are cached in
OUTDIR/quartzref_TAG.npz:  delete it to rebuild them.  Uses the thetaphi module (../thetaphi), not the
notebook.

Usage: t_skybeta.py OUTDIR TAG COLLECTION [ARM]   (reads OUTDIR/skyab_TAG.npz, written by t_skyab.py;  ARM: r;
       an old first argument NBPATH is ignored)
"""
import os
import sys
import types
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # the thetaphi package
from thetaphi import core as tp  # noqa: E402

warnings.simplefilter("ignore")
args = [a for a in sys.argv[1:] if not a.endswith(".ipynb")]
S, TAG, COLLECTION = args[:3]
ARM = args[3] if len(args) > 3 else "r"
sys.argv = [sys.argv[0], S]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skysel import DUST, rr, removeFP, notEdge, selection, rng  # noqa: E402,F401

d = np.load(f"{S}/skyab_{TAG}.npz")
refFile = f"{S}/quartzref_{TAG}.npz"
try:
    q = np.load(refFile)
    reference, nQuartz = q["reference"], q["nQuartz"]
    assert np.array_equal(q["visits"], d["visits"])
except (FileNotFoundError, AssertionError):
    tp.init()
    B = tp.Butler(tp.repo, collections=[COLLECTION] + tp.collections)
    ffs = types.SimpleNamespace(visits=list(d["visits"]), rawFluxes=np.zeros(d["vals"].shape),
                                pfsConfigs=[types.SimpleNamespace(fiberId=d["fiberId"])])
    reference = tp.getQuartzReference(ffs, B, ARM)
    nQuartz = np.array([len(qv) for qv in ffs.quartzVisits])
    quartzNight = np.array([min(qv) if qv else 0 for qv in ffs.quartzVisits])
    np.savez(refFile, visits=d["visits"], reference=reference, nQuartz=nQuartz, quartzNight=quartzNight)
print(f"{TAG}: quartz references for {np.sum(nQuartz > 0)}/{len(nQuartz)} visits;  quartz visits per "
      f"reference: "
      f"{dict(zip(*np.unique(nQuartz, return_counts=True)))}")

SKY = 2   # TargetType.SKY
twilight = np.char.startswith(d["designName"].astype(str), "sky_field")
# visits measured in the r-only run (the rest come from the b+r parent)
rOnlyFile = f"{S}/{TAG}_ronly_visits.txt"
rOnly = (np.isin(d["visits"], np.loadtxt(rOnlyFile, dtype=int)) if os.path.exists(rOnlyFile)
         else np.ones(len(d["visits"]), bool))
use = (selection(d) & (d["ttype"] == SKY) & ~d["isHomeVisit"][:, None] & rOnly[:, None]
       & np.isfinite(reference)
       & np.isfinite(d["delta"]) & (d["runs"] != "")[:, None])


def fit(visitOk, label, doFP=False):
    D, P1, P2, VS = [], [], [], []
    for j in np.where(visitOk)[0]:
        for sm in np.unique(d["spec"]):
            sel = use[j] & (d["spec"] == sm)
            if sel.sum() < 10:
                continue
            y = (1 + d["vals"][j, sel])/reference[j, sel] - 1
            a1, a2 = d["s"][j, sel], -d["delta"][j, sel]
            if doFP:
                y, a1, a2 = (removeFP(v, d["xs"][j, sel], d["ys"][j, sel], order=1) for v in (y, a1, a2))
            D.append(y)
            P1.append(a1)
            P2.append(a2)
            VS.append(np.full(sel.sum(), j*10 + sm))
    D, P1, P2, VS = map(np.concatenate, (D, P1, P2, VS))
    out = []
    # remove each (visit, spectrograph)'s median, as the skyNorms are relative to its sky model
    for x in (D, P1, P2):
        x = x.copy()
        for v in np.unique(VS):
            sel = VS == v
            x[sel] -= np.nanmedian(x[sel])
        out.append(x)
    dd, a1, a2 = out
    ok = np.isfinite(dd) & np.isfinite(a1) & np.isfinite(a2)
    for _ in range(4):   # clip on the residual, not on the data
        A = np.c_[a1[ok], a2[ok]]
        coef, *_ = np.linalg.lstsq(A, dd[ok], rcond=None)
        r_ = dd - coef[0]*a1 - coef[1]*a2
        ok = np.isfinite(dd) & np.isfinite(a1) & np.isfinite(a2) & (np.abs(r_) < 5*rr(r_[np.isfinite(r_)]))
    A = np.c_[a1[ok], a2[ok]]
    coef, *_ = np.linalg.lstsq(A, dd[ok], rcond=None)
    # bootstrap over visits for the errors (points within a visit aren't independent)
    vis = VS[ok]//10
    uv = np.unique(vis)
    idx = {v: np.where(vis == v)[0] for v in uv}
    boot = []
    for _ in range(200):
        b = np.concatenate([idx[v] for v in rng.choice(uv, len(uv))])
        boot.append(np.linalg.lstsq(A[b], dd[ok][b], rcond=None)[0])
    err = np.std(boot, axis=0)
    print(f"   {label}: {ok.sum()} points, {len(uv)} visits;  alpha = {coef[0]:.3f} +- {err[0]:.3f},  beta = "
          f"{coef[1]:.3f} +- "
          f"{err[1]:.3f};  rms data {100*rr(dd[ok]):.2f}%, s {100*rr(a1[ok]):.2f}%, delta "
          f"{100*rr(a2[ok]):.2f}%, residual "
          f"{100*rr(dd[ok] - A @ coef):.2f}%")
    return coef


print("sky/quartz - 1 = alpha*s - beta*delta  (errors: bootstrap over visits)")
fit(np.ones(len(d["visits"]), bool), "all")
fit(~twilight, "without sky_field")
fit(~twilight, "without sky_field, plane removed per (visit, spectrograph)", doFP=True)
for r in sorted(set(d["runs"]) - {""}):
    fit(~twilight & (d["runs"] == r), r)
for n in np.unique(d["dayObs"]):
    try:
        fit(~twilight & (d["dayObs"] == n), f"day_obs {n}")
    except Exception as e:
        print(f"   day_obs {n}: {e}")
