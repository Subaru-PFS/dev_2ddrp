"""Claude: PIPE2D-2004: how much shorter must the PFI arc exposures (148312-26) be for their bright lines not
to saturate?

For each lamp visit and arm (all spectrographs), from a reduceArcs.sh reduction and the
regenerated line lists:
* P[f, l]: the peak pfsArm flux within +-3 pixels of line l in fibre f, and whether it has a SAT pixel;
* the saturation threshold T: the 99.5th percentile of the unsaturated peaks of lines that saturate in
  some fibres (a peak above T is saturated);
* the predicted unsaturated peak g_f r(lambda) I_l: g_f is the fibre's throughput relative to the median
  fibre, and r(lambda) the median peak per unit list intensity of the 5 nearest lines that don't saturate;
* the exposure-time factor that brings the 99th percentile (over fibres) of the brightest line's predicted
  peak to TARGET*T.

satFraction.py gives better numbers for the lines that saturate in some but not all fibres.

Usage: python satExposure.py [--repo REPO] [--collection COLL] [--lists DIR] > satExposure.txt
"""
import argparse
import os

import numpy as np
from lsst.daf.butler import Butler
from pfs.datamodel import FiberStatus
from pfs.drp.stella.referenceLine import ReferenceLineSet

LAMPS = {"Ar": 148314, "Xe": 148317, "Kr": 148320, "HgCd": 148323, "Ne": 148326}
HALF = 3
TARGET = 0.6  # lsf-modelling: brightest peaks at most 50-70% of full scale


def peaks(arm, wavelengths):
    """Peak flux and saturation of each line in each fibre: arrays (fibre, line)"""
    sat = arm.flags["SAT"]
    pix = np.arange(arm.flux.shape[1])
    peak = np.full((len(arm), len(wavelengths)), np.nan)
    saturated = np.zeros_like(peak, dtype=bool)
    for ff in range(len(arm)):
        centre = np.rint(np.interp(wavelengths, arm.wavelength[ff], pix)).astype(int)
        for ll, cc in enumerate(centre):
            if cc - HALF < 0 or cc + HALF >= len(pix):
                continue
            window = slice(cc - HALF, cc + HALF + 1)
            peak[ff, ll] = np.nanmax(arm.flux[ff, window])
            saturated[ff, ll] = ((arm.mask[ff, window] & sat) != 0).any()
    return peak, saturated


def measure(butler, lists, lamp, visit, armName):
    """Peaks and saturation of the lamp's measured lines in one arm, all spectrographs, GOOD fibres"""
    lines = ReferenceLineSet.fromLineList(f"{lists}/{lamp}.txt").data
    lines = lines[((lines.source & 64) != 0) & (lines.intensity > 0)
                  & (lines.intensity > 30*lines.intensityErr)]
    arms = []
    for spectrograph in (1, 2, 3, 4):
        arm = butler.get("pfsArm", instrument="PFS", visit=visit, arm=armName, spectrograph=spectrograph)
        config = butler.get("pfsConfig", instrument="PFS", visit=visit)
        status = dict(zip(config.fiberId, config.fiberStatus))   # matched by fiberId, not by position
        arms.append(arm[np.array([status.get(ff) == FiberStatus.GOOD for ff in arm.fiberId])])
    wl = lines.wavelength.to_numpy()
    inArm = np.ones_like(wl, dtype=bool)
    for arm in arms:
        inArm &= (wl > np.nanmax(arm.wavelength[:, 0]) + 1) & (wl < np.nanmin(arm.wavelength[:, -1]) - 1)
    P, S = zip(*[peaks(arm, wl[inArm]) for arm in arms])
    return wl[inArm], lines.intensity.to_numpy()[inArm], np.concatenate(P), np.concatenate(S)


def predict(wavelength, intensity, peak, saturated):
    """Predicted unsaturated peaks: g_f r(lambda_l) I_l, measured where no fibre saturates"""
    clean = ~saturated.any(axis=0) & np.isfinite(peak).all(axis=0) & (np.nanmedian(peak, axis=0) > 0)
    medPeak = np.nanmedian(peak[:, clean], axis=0)
    gf = np.nanmedian(peak[:, clean]/medPeak, axis=1)  # fibre throughput relative to the median fibre
    ratio = np.log(medPeak/intensity[clean])  # the peak per unit list intensity
    near = [np.argsort(np.abs(wavelength[clean] - ww))[:5] for ww in wavelength]
    rr = np.array([np.median(ratio[nn]) for nn in near])
    predicted = gf[:, np.newaxis]*np.exp(rr)*intensity
    predicted[:, clean] = peak[:, clean]
    return predicted


def parseArgs(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--repo", default="/work/datastore", help="butler repo")
    parser.add_argument("--collection", default="u/rhl/pfi-arcs-master2", help="reduceArcs.sh output")
    defaultLists = os.path.join(os.environ.get("OBS_PFS_DIR", ""), "pfs", "lineLists")
    parser.add_argument("--lists", default=defaultLists,
                        help="directory with the line lists (default: obs_pfs's)")
    return parser.parse_args()


def main():
    args = parseArgs("Exposure times for which the PFI arcs' brightest lines don't saturate")
    butler = Butler(args.repo, collections=args.collection)
    data = {(lamp, arm): measure(butler, args.lists, lamp, visit, arm)
            for lamp, visit in LAMPS.items() for arm in "brn"}
    # saturation threshold per arm, pooled over lamps: the 99.5th percentile of the unsaturated peaks of
    # lines that saturate in some fibres
    threshold = {}
    for armName in "brn":
        near = [pp[~ss & (ss.mean(axis=0) > 0.01)]
                for (lamp, arm), (_, _, pp, ss) in data.items() if arm == armName]
        near = np.concatenate(near)
        threshold[armName] = np.nanpercentile(near, 99.5) if len(near) > 100 else np.nan
    print("saturation threshold (peak pfsArm flux): "
          + ", ".join(f"{k} {v:.4g}" for k, v in threshold.items()))
    print(f"{'lamp':4s} {'arm':3s} {'t/s':>5s} {'brightest':>9s} {'satFrac':>7s} {'pred':>7s} {'p99/T':>7s} "
          f"{'factor':>7s} {'t_new/s':>7s}  {'lines sat in >1% of fibres'}")
    for (lamp, armName), (wavelength, intensity, peak, saturated) in data.items():
        expTime = list(butler.registry.queryDimensionRecords("visit", instrument="PFS",
                                                             visit=LAMPS[lamp]))[0].exposure_time
        satFrac = saturated.mean(axis=0)
        predicted = predict(wavelength, intensity, peak, saturated)
        p99 = np.nanpercentile(predicted, 99, axis=0)
        brightest = np.argmax(p99)
        T = threshold[armName]
        excess = p99[brightest]/T
        predSat = np.mean(predicted[:, brightest] > T)  # check: should be close to satFrac
        factor = TARGET/excess
        satLines = ", ".join(f"{w:.3f}({s:.0%})"
                             for w, s in zip(wavelength[satFrac > 0.01], satFrac[satFrac > 0.01]))
        print(f"{lamp:4s} {armName:3s} {expTime:5.1f} {wavelength[brightest]:9.3f} {satFrac[brightest]:7.0%} "
              f"{predSat:7.0%} {excess:7.2f} {factor:7.3f} {expTime*factor:7.2f}  {satLines}")


if __name__ == "__main__":
    main()
