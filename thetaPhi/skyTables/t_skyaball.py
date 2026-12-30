"""Add the SCIENCE and FLUXSTD fibres' skyNorms to skyab_TAG.npz, saved as skyab_TAGall.npz (and
quartzref_TAGall.npz)

MeasureSkyNormsTask measures every fibre:  it fits and subtracts each fibre's continuum from the data and the
sky model, then scales the sky lines alone, rejecting pixels more than 10% from the median ratio.  So fibres
on faint targets give skyNorms too;  skyab_TAG.npz keeps only the SKY fibres.  Here the other fibres are read
from the same collection and kept if
  - the design isn't a twilight sky_field (bright stars);
  - the skyNorm is within MAXDEV of the median of that visit and spectrograph's SKY fibres;
  - the fit's residual rms is less than MAXRMS times the median of that visit and spectrograph's SKY fibres.
The kept fibres are given ttype SKY so that the t_sky*.py scripts use them unchanged;  the original target
type is in ttype0.

Usage: t_skyaball.py OUTDIR TAG COLLECTION [MAXDEV [MAXRMS]]   (default 0.05, 1.5)
"""
import os
import sys

import numpy as np
from lsst.daf.butler import Butler

S, TAG, COLLECTION = sys.argv[1:4]
MAXDEV = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
MAXRMS = float(sys.argv[5]) if len(sys.argv) > 5 else 1.5
SCIENCE, SKY, FLUXSTD = 1, 2, 3
d = dict(np.load(f"{S}/skyab_{TAG}.npz"))
B = Butler(os.environ.get("THETAPHI_REPO", "/work/datastore"), collections=[COLLECTION])
fib = {f: i for i, f in enumerate(d["fiberId"])}
twilight = np.char.startswith(d["designName"].astype(str), "sky_field")
vals, ttype0 = d["vals"].copy(), d["ttype"].copy()
ttype = d["ttype"].copy()
counts = {SCIENCE: [0, 0], FLUXSTD: [0, 0]}
for j, v in enumerate(d["visits"]):
    if twilight[j]:
        continue
    try:
        sn = B.get("skyNorms", instrument="PFS", visit=int(v))
    except Exception as e:
        print(f"{v}: {e}")
        continue
    k = np.array([fib.get(f, -1) for f in sn.fiberId])
    ok = k >= 0
    value, rms = np.asarray(sn.value)[ok], np.asarray(sn.rms)[ok]
    k = k[ok]
    tt, sm = d["ttype"][j, k], d["spec"][k]
    for s in np.unique(sm):
        sel = sm == s
        sky = sel & (tt == SKY) & np.isfinite(value)
        if sky.sum() < 20:
            continue
        medV, medR = np.median(value[sky]), np.median(rms[sky])
        for t in (SCIENCE, FLUXSTD):
            c = sel & (tt == t) & np.isfinite(value)
            keep = c & (np.abs(value - medV) < MAXDEV) & (rms < MAXRMS*medR)
            vals[j, k[keep]] = value[keep] - 1
            ttype[j, k[keep]] = SKY
            counts[t][0] += c.sum()
            counts[t][1] += keep.sum()
    if j % 25 == 0:
        print(f"[{j}/{len(d['visits'])}] {v}", flush=True)
for t, (n, kept) in counts.items():
    print(f"{TAG}: {'SCIENCE' if t == SCIENCE else 'FLUXSTD'}: "
          f"kept {kept} of {n} ({100*kept/max(n, 1):.0f}%)")
print(f"{TAG}: points with skyNorms {np.isfinite(d['vals']).sum()} (SKY) -> {np.isfinite(vals).sum()}")
d.update(vals=vals, ttype=ttype, ttype0=ttype0)
np.savez(f"{S}/skyab_{TAG}all.npz", **d)
q = dict(np.load(f"{S}/quartzref_{TAG}.npz"))
np.savez(f"{S}/quartzref_{TAG}all.npz", **q)
