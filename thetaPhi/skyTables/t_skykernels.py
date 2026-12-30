"""Each fibre's line-profile kernel per run, from the Alard-Lupton fits of its sky visits (t_skynormfit.py's F6)

For each visit and fibre t_skynormfit.py fits the sky model convolved with a kernel of half-width 6 pixels (delta-function
basis;  in r its coefficients linear in wavelength:  c + c' t).  Each kernel is normalised to sum(c) = 1;  each fibre's
kernel for a run is the median over the run's visits whose F6 scale is within MAXDEV of the visit's median scale.  Saved as
OUTDIR/kernels_ARMTAG.npz (fiberId;  kernel_RUN (nFib, 2, 13) for each run, RUN the month, e.g. 202607), for
t_skynormfit.py's G6 (environment variable KFILE).  Also prints each run's kernels' width and first moment, and how they
differ between fibres.

Usage: t_skykernels.py OUTDIR TAG [ARM]
"""
import os
import sys

import numpy as np

S, TAG = sys.argv[1:3]
ARM = sys.argv[3] if len(sys.argv) > 3 else "r"
MAXDEV = 0.1
NMIN = int(sys.argv[4]) if len(sys.argv) > 4 else 5
z = np.load(f"{S}/skynormfit_{ARM}{TAG}{os.environ.get('INSUFFIX', '')}.npz")
ab = np.load(f"{S}/skyab_{ARM}{TAG}all.npz")
day = dict(zip(ab["visits"].tolist(), ab["dayObs"].tolist()))
KEY = os.environ.get("KERNELKEY", "F6kernel")          # or F6gkernel, the grouped kernels;  saved with OUTTAG
OUTTAG = os.environ.get("OUTTAG", "")
K = z[KEY].astype(float)                                # visit, fibre, 2, 13
KSEG = int(os.environ.get("KSEG", "0"))     # kernels per segment (t_skynormfit.py KSEG):  each row normalised to unit sum
with np.errstate(all="ignore"):
    norm = K[:, :, 0, :].sum(axis=2) if KSEG == 0 else np.nanmean(K.sum(axis=3), axis=2)
    Kn = K/norm[:, :, None, None] if KSEG == 0 else K/K.sum(axis=3)[..., None]
    sc = z["F6"]
    ok = np.isfinite(norm) & (np.abs(sc/np.nanmedian(sc, axis=1)[:, None] - 1) < MAXDEV)
runs = np.array([day[int(v)]//100 for v in z["visits"]])
DAYOBS = os.environ.get("DAYOBS")          # only these nights' visits (comma-separated dayObs)
if DAYOBS:
    ok &= np.isin([day[int(v)] for v in z["visits"]], [int(d) for d in DAYOBS.split(",")])[:, None]
if os.environ.get("VISITPARITY"):          # even/odd:  only visits with that parity of visit number (split-half kernels)
    ok &= (np.asarray(z["visits"]) % 2 == (os.environ["VISITPARITY"] == "odd"))[:, None]
KMEAN = int(os.environ.get("KMEAN", "0"))  # combine the visits' kernels by a clipped mean (5 sigma about the median) instead
out = {"fiberId": z["fiberId"]}
if os.environ.get("KABS"):                      # fitted with t_skynormfit.py's KABS:  the fixed wavelength coordinate (nm)
    out["wavelengthCoord"] = np.array({"r": (800.0, 170.0), "b": (515.0, 135.0)}[ARM])
if KSEG > 0:
    out["segments"] = KSEG
if os.environ.get("KSEGNM"):                    # segments in wavelength (t_skynormfit.py KSEGNM)
    fe = np.array([float(x) for x in os.environ["KSEGNM"].split(",")])
    out["segmentMapEdges"], out["segmentMapRows"] = fe, np.arange(len(fe) + 1)
    out["segmentMapNames"] = np.array([f"seg{q}" for q in range(len(fe) + 1)])
if os.environ.get("KFAM"):                      # per-family kernels (t_skynormfit.py KFAM):  the wavelength map
    import famap
    fe, fr, fn = famap.familyMap(sys.argv[3])
    out["segmentMapEdges"], out["segmentMapRows"], out["segmentMapNames"] = fe, fr, np.array(fn)
if os.environ.get("KNODESNM"):                  # kernels at wavelength nodes (t_skynormfit.py KNODESNM):  the prototype's
    out["segmentNodes"] = np.array([float(x) for x in os.environ["KNODESNM"].split(",")])   # segmentNodes
if os.environ.get("KSEGEDGES"):                 # unequal segments (t_skynormfit.py KSEGEDGES):  their interior edges
    out["segmentEdges"] = np.array([float(x) for x in os.environ["KSEGEDGES"].split(",")])
x = np.arange(-(K.shape[-1]//2), K.shape[-1]//2 + 1)          # the taps (any half-width)


def rr(v):
    v = v[np.isfinite(v)]
    return 1.4826*np.median(np.abs(v - np.median(v))) if len(v) else np.nan


for r in np.unique(runs):
    sel = runs == r
    with np.errstate(all="ignore"):
        kv = np.where(ok[sel][:, :, None, None], Kn[sel], np.nan)
        k = np.nanmedian(kv, axis=0)
        if KMEAN:
            mad = 1.4826*np.nanmedian(np.abs(kv - k), axis=0)
            k = np.nanmean(np.where(np.abs(kv - k) <= 5*mad + 1e-12, kv, np.nan), axis=0)
    n = np.sum(ok[sel], axis=0)
    k[n < NMIN] = np.nan
    out[f"kernel_{r}"] = k
    with np.errstate(all="ignore"):
        m1 = np.sum(k[:, 0]*x, axis=1)
        w = np.sqrt(np.sum(k[:, 0]*(x - m1[:, None])**2, axis=1))
    print(f"{ARM}{TAG} run {r}:  {sel.sum()} visits;  kernels for {np.isfinite(k[:, 0, 0]).sum()} fibres;  first moment median "
          f"{np.nanmedian(m1):+.3f} px (rms over fibres {rr(m1):.3f});  rms width median {np.nanmedian(w):.3f} px (over fibres {rr(w):.3f})")
np.savez(f"{S}/kernels{OUTTAG}_{ARM}{TAG}.npz", **out)
