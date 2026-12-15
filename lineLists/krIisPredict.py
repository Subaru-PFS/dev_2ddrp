"""Claude: predict the unsaturated peaks of the saturated Kr r-arm lines in IIS visit 149798 (86 s).

Peaks (largest pfsArm flux within +-3 px) in the engineering fibres of the lines that don't saturate, scaled
by the PFI Kr list intensities (obs_pfs's Kr.txt, which handles saturation by masking) give the
peak per unit intensity; applying it to the saturated lines gives their unsaturated peaks. Repeated for
Ar 148141 (47 s) as a check on the method, whose brightest line doesn't saturate.

PIPE2D-2004 used its provisional regeneration of Kr.txt and Ar.txt; obs_pfs master's lists (from the
same reductions, with the reviewed tool) give results that differ slightly.  Set up obs_pfs first.

Usage: python krIisPredict.py > krIisPredict.txt
"""
import os

import numpy as np
from lsst.daf.butler import Butler
from pfs.datamodel import TargetType
from pfs.drp.stella.referenceLine import ReferenceLineSet
from satExposure import peaks

LISTS = os.path.join(os.environ["OBS_PFS_DIR"], "pfs", "lineLists")

butler = Butler("/work/datastore", collections="u/rhl/iis-arcs")
for lamp, visit in (("Kr", 149798), ("Ar", 148141)):
    lines = ReferenceLineSet.fromLineList(f"{LISTS}/{lamp}.txt").data
    lines = lines[((lines.source & 64) != 0) & (lines.intensity > 30*lines.intensityErr)]
    config = butler.get("pfsConfig", instrument="PFS", visit=visit)
    arms = []
    for sm in (1, 2, 3, 4):
        arm = butler.get("pfsArm", instrument="PFS", visit=visit, arm="r", spectrograph=sm)
        eng = config.select(spectrograph=sm, targetType=TargetType.ENGINEERING).fiberId
        arms.append(arm[np.isin(arm.fiberId, eng)])
    wl = lines.wavelength.to_numpy()
    inArm = np.ones_like(wl, dtype=bool)
    for arm in arms:
        inArm &= (wl > np.nanmax(arm.wavelength[:, 0]) + 1) & (wl < np.nanmin(arm.wavelength[:, -1]) - 1)
    P, S = zip(*[peaks(arm, wl[inArm]) for arm in arms])
    peak, sat = np.concatenate(P), np.concatenate(S)
    wl, intensity = wl[inArm], lines.intensity.to_numpy()[inArm]
    satFrac = sat.mean(axis=0)
    med = np.nanmedian(peak, axis=0)
    clean = (satFrac == 0) & (med > 2000)
    ratio = med[clean]/intensity[clean]
    print(f"{lamp} {visit}: {clean.sum()} unsaturated lines with median peak > 2000; peak/intensity "
          f"median {np.median(ratio):.4g}, "
          f"robust scatter {1.4826*np.median(np.abs(np.log(ratio/np.median(ratio)))):.2f} dex(e)")
    k = np.median(ratio)
    print(f"{'line':>9s} {'PFI I':>9s} {'satFrac':>7s} {'pfsArm peak med':>15s} {'predicted':>10s}")
    for ii in np.argsort(-intensity)[:8]:
        print(f"{wl[ii]:9.3f} {intensity[ii]:9.4g} {satFrac[ii]:7.0%} {med[ii]:15.4g} "
              f"{k*intensity[ii]:10.4g}")
