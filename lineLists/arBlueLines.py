"""Claude: PIPE2D-2004: per-fibre S/N of the Ar lines in the b arm of 148314 (15 s),
from a reduceArcs.sh reduction.

For each line in the regenerated Ar list that falls in the b arm, and each GOOD fibre: the flux summed over
+-HALF pixels less the median of the side bands (HALF+3 to HALF+13 pixels away), and its error from the
variance. Prints the median S/N over fibres, and the exposure time needed for a median S/N of 25 (the
LSF fit's minimum in b). The b arm is read-noise limited, so the time comes from S/N(t) = F k/sqrt(R + F k),
with k = t/EXPTIME, F the median line flux and R = median(variance - flux) the part of the variance that
doesn't grow with the line (read noise and background; gain taken as 1). sqrt(t) scaling would be 2-3x longer.

Usage: python arBlueLines.py [--repo REPO] [--collection COLL] [--lists DIR] > arBlueLines.txt
"""
import numpy as np
from lsst.daf.butler import Butler
from pfs.datamodel import FiberStatus
from pfs.drp.stella.referenceLine import ReferenceLineSet

from satExposure import parseArgs

VISIT, EXPTIME = 148314, 15.0
HALF = 3
MIN_SN = 25


def lineSN(arm, wavelengths):
    """S/N, flux and variance of each line in each fibre: arrays (fibre, line)"""
    pix = np.arange(arm.flux.shape[1])
    sn = np.full((len(arm), len(wavelengths)), np.nan)
    signal = np.full_like(sn, np.nan)
    variance = np.full_like(sn, np.nan)
    for ff in range(len(arm)):
        centre = np.rint(np.interp(wavelengths, arm.wavelength[ff], pix)).astype(int)
        for ll, cc in enumerate(centre):
            if cc - HALF - 13 < 0 or cc + HALF + 13 >= len(pix):
                continue
            core = slice(cc - HALF, cc + HALF + 1)
            side = np.r_[cc - HALF - 13:cc - HALF - 3, cc + HALF + 4:cc + HALF + 14]
            if (arm.mask[ff, core] != 0).any():
                continue
            signal[ff, ll] = np.sum(arm.flux[ff, core] - np.nanmedian(arm.flux[ff, side]))
            variance[ff, ll] = np.sum(arm.variance[ff, core])
            sn[ff, ll] = signal[ff, ll]/np.sqrt(variance[ff, ll])
    return sn, signal, variance


def timeNeeded(flux, noise):
    """Exposure time for which flux*k/sqrt(noise + flux*k) = MIN_SN, k = t/EXPTIME"""
    aa = MIN_SN**2
    kk = (aa + np.sqrt(aa**2 + 4*aa*noise))/(2*flux)
    return EXPTIME*kk


def main():
    args = parseArgs("S/N of the Ar lines in the b arm")
    butler = Butler(args.repo, collections=args.collection)
    lines = ReferenceLineSet.fromLineList(f"{args.lists}/Ar.txt").data
    arms = []
    for spectrograph in (1, 2, 3, 4):
        arm = butler.get("pfsArm", instrument="PFS", visit=VISIT, arm="b", spectrograph=spectrograph)
        config = butler.get("pfsConfig", instrument="PFS", visit=VISIT)
        status = dict(zip(config.fiberId, config.fiberStatus))   # matched by fiberId, not by position
        arms.append(arm[np.array([status.get(ff) == FiberStatus.GOOD for ff in arm.fiberId])])
    wl = lines.wavelength.to_numpy()
    inArm = np.ones_like(wl, dtype=bool)
    for arm in arms:
        inArm &= (wl > np.nanmax(arm.wavelength[:, 0]) + 1) & (wl < np.nanmin(arm.wavelength[:, -1]) - 1)
    lines = lines[inArm]
    sn, signal, variance = [np.concatenate(xx) for xx in
                            zip(*[lineSN(arm, lines.wavelength.to_numpy()) for arm in arms])]
    median = np.nanmedian(sn, axis=0)
    flux = np.nanmedian(signal, axis=0)
    noise = np.nanmedian(np.clip(variance - signal, 0, None), axis=0)
    print(f"Ar {VISIT} ({EXPTIME:.0f} s), b arm, {sn.shape[0]} GOOD fibres, "
          f"{len(lines)} list lines in the arm")
    print(f"{'wavelength':>10s} {'list I':>9s} {'S/N median':>10s} {'p10':>6s} {'p90':>6s} "
          f"{'t(S/N=25)/s':>11s}")
    for ii in np.argsort(-median):
        if not np.isfinite(median[ii]) or median[ii] < 2:
            continue
        p10, p90 = np.nanpercentile(sn[:, ii], [10, 90])
        tNeed = timeNeeded(flux[ii], noise[ii])
        print(f"{lines.wavelength.iloc[ii]:10.3f} {lines.intensity.iloc[ii]:9.4g} {median[ii]:10.1f} "
              f"{p10:6.1f} {p90:6.1f} {tNeed:11.0f}")


if __name__ == "__main__":
    main()
