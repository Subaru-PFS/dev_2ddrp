#!/usr/bin/env python
"""Measure how well fiber profiles describe a quartz exposure

Extracts the quartz with the given fiber profiles, builds the model image
(``SpectrumSet.makeImage``) and reports three diagnostics of the residual
(data - model):

1. Width: (mean residual in the core, |dx| <= 1 px) - (mean residual in the
   wings, 2 <= |dx| <= 3 px), divided by the mean model in the core; median
   over fibers, for each profile swath. Residual = data - model, so profiles
   that are too narrow leave a negative core and positive wings: a negative
   width value.

2. Width and centre in blocks of rows along each trace, as a fraction of
   the peak: symmetric (core - wings) and antisymmetric (right - left) parts,
   with the rms over all blocks of all fibers and along the traces (each
   fiber's mean removed), the rms expected from the noise (variance plane), and
   the excess over the noise. Trace-centre errors appear in the antisymmetric
   part. Also the correlation of the block patterns between fibers that are
   neighbours on the detector, and between neighbouring blocks.

3. Extracted flux against the trace's sub-pixel phase (the trace centre
   minus the nearest pixel centre), for optimal extraction and a +/-8 px box,
   each relative to a smoothed version of itself. A profile model that
   depends on the sub-pixel phase (e.g., interpolation errors) shows up as a
   ripple in "optimal" that isn't in "box".

These are the measurements behind PIPE2D-2088 (fit the profile nodes with the
spline basis used to evaluate them). Run it on an exposure whose scattered
light has been subtracted (the ``calexp``), with all fibers or one group of
fibers illuminated.
"""

import argparse

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from lsst.daf.butler import Butler
from pfs.datamodel import FiberStatus
from pfs.drp.stella import FiberTraceSet
from pfs.drp.stella.buildFiberProfiles import BuildFiberProfilesConfig
from pfs.drp.stella.fiberProfileSet import FiberProfileSet
from pfs.drp.stella.reduceProfiles import getIlluminatedFibers


def blockMean(values, block):
    """Mean over consecutive blocks of rows (ignoring NaNs)"""
    num = len(values)//block
    with np.errstate(invalid="ignore"):
        return np.nanmean(values[:num*block].reshape(num, block), axis=1)


def rowMean(values, select):
    """Mean of values over the selected pixels in each row (ignoring NaNs)

    Rows with no finite selected values give NaN.
    """
    num = np.sum(select & np.isfinite(values), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(num > 0, np.nansum(values*select, axis=1)/num, np.nan)


def excessRms(values, noise):
    """RMS of values in excess of the noise"""
    return np.sqrt(max(np.nanvar(values) - np.nanmean(noise**2), 0.0))


def neighbourCorrelation(patterns, adjacent):
    """Correlation of the patterns of neighbouring fibers

    ``patterns`` has a row per fiber, in order across the detector;
    ``adjacent[i]`` says whether fibers ``i`` and ``i + 1`` are neighbours.
    """
    patterns = np.nan_to_num(patterns)
    if not np.any(adjacent):
        return np.nan
    return np.corrcoef(patterns[:-1][adjacent].ravel(), patterns[1:][adjacent].ravel())[0, 1]


def lagCorrelation(patterns):
    """Mean correlation of neighbouring blocks along each fiber"""
    patterns = np.nan_to_num(patterns)
    with np.errstate(invalid="ignore"):
        return np.nanmean([np.corrcoef(pp[:-1], pp[1:])[0, 1] for pp in patterns])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default="/work/datastore", help="Butler repository")
    parser.add_argument("--collections", nargs="+", required=True,
                        help="Collections with the exposure, detectorMap, pfsConfig (and fiberProfiles)")
    parser.add_argument("--visit", type=int, required=True, help="Quartz visit")
    parser.add_argument("--arm", required=True, help="Arm (b, r, m, n)")
    parser.add_argument("--spectrograph", type=int, required=True, help="Spectrograph (1..4)")
    parser.add_argument("--dataset", default="calexp", help="Dataset type of the exposure")
    parser.add_argument("--profiles", help="fiberProfiles FITS file (default: from the butler)")
    parser.add_argument("--rows", type=int, nargs=2, default=(200, 3900),
                        help="Rows used for the block and phase diagnostics (start, stop)")
    parser.add_argument("--block", type=int, default=32, help="Rows per block for the width/centre split")
    parser.add_argument("--swathSize", type=float, default=300,
                        help="Profile swath size, for the width by swath (BuildFiberProfilesConfig.profileSwath)")
    parser.add_argument("--save", help="Save the residual and model images to <SAVE>_resid.npy, <SAVE>_model.npy")
    args = parser.parse_args()

    butler = Butler(args.repo, collections=args.collections)
    dataId = dict(instrument="PFS", visit=args.visit, arm=args.arm, spectrograph=args.spectrograph)
    exposure = butler.get(args.dataset, dataId)
    detectorMap = butler.get("detectorMap", dataId)
    pfsConfig = butler.get("pfsConfig", instrument="PFS", visit=args.visit).select(
        spectrograph=args.spectrograph, fiberStatus=FiberStatus.GOOD
    )
    if args.profiles:
        profiles = FiberProfileSet.readFits(args.profiles)
    else:
        profiles = butler.get("fiberProfiles", dataId)

    fiberId = np.array(sorted(
        set(profiles.fiberId) & set(pfsConfig.fiberId) & set(getIlluminatedFibers(pfsConfig))
    ))
    fiberId = np.array([ff for ff in fiberId if np.all(np.isfinite(detectorMap.getXCenter(int(ff))))])
    if len(fiberId) == 0:
        raise RuntimeError("No illuminated fibers with profiles")

    maskedImage = exposure.maskedImage
    badBitmask = maskedImage.mask.getPlaneBitMask(BuildFiberProfilesConfig().mask)
    image = maskedImage.image.array
    variance = maskedImage.variance.array
    bad = (maskedImage.mask.array & badBitmask) != 0
    height, width = image.shape

    traces = FiberTraceSet(len(fiberId))
    for ff in fiberId:
        traces.add(profiles[int(ff)].makeFiberTraceFromDetectorMap(detectorMap, int(ff)))
    spectra = traces.extractSpectra(maskedImage, badBitmask)
    model = spectra.makeImage(maskedImage.getBBox(), traces).array
    resid = image - model
    if args.save:
        np.save(args.save + "_resid.npy", resid.astype(np.float32))
        np.save(args.save + "_model.npy", model.astype(np.float32))

    print(f"{args.dataset} {args.visit} {args.arm}{args.spectrograph}: {len(fiberId)} fibers; "
          f"residual = data − model; all values in %")

    # 1. Width by profile swath
    numSwaths = max(4, int(np.ceil(2*height/args.swathSize)))
    bounds = np.linspace(0, height - 1, numSwaths, dtype=int)
    swaths = list(zip(bounds[:-2], bounds[2:]))
    rows = np.arange(height)
    offsets = np.arange(-5, 6)
    widthBySwath = []
    for ff in fiberId:
        xCenter = detectorMap.getXCenter(int(ff))
        xx = np.clip(np.round(xCenter).astype(int)[:, None] + offsets[None, :], 0, width - 1)
        dx = xx - xCenter[:, None]
        rr = resid[rows[:, None], xx]
        mm = model[rows[:, None], xx]
        core = np.abs(dx) <= 1
        wing = (np.abs(dx) >= 2) & (np.abs(dx) <= 3)
        coreModel = rowMean(mm, core)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = (rowMean(rr, core) - rowMean(rr, wing))/coreModel
        good = ~(bad[rows[:, None], xx] & (np.abs(dx) <= 3)).any(axis=1) & (coreModel > 50)
        widthBySwath.append([np.median(value[lo:hi][good[lo:hi]]) if good[lo:hi].sum() > 50 else np.nan
                             for lo, hi in swaths])
    widthBySwath = 100*np.array(widthBySwath)
    print(f"Width (core − wing)/core, median over fibers: {np.nanmedian(widthBySwath):+.3f}; "
          f"by swath (rows {swaths[0][0]}–{swaths[-1][1]}):")
    print("   " + " ".join(f"{vv:+.2f}" for vv in np.nanmedian(widthBySwath, axis=0)))

    # 2. Width and centre in blocks of rows
    yy = np.arange(*args.rows)
    offsets = np.arange(-4, 5)
    sym, asym, symNoise, asymNoise = [], [], [], []
    for ff in fiberId:
        xCenter = detectorMap.getXCenter(int(ff))[yy]
        xx = np.clip(np.round(xCenter).astype(int)[:, None] + offsets[None, :], 0, width - 1)
        dx = xx - xCenter[:, None]
        rr = resid[yy[:, None], xx].astype(float)
        vv = variance[yy[:, None], xx].astype(float)
        good = ~bad[yy[:, None], xx].any(axis=1)
        rr[~good] = np.nan
        vv[~good] = np.nan
        peak = np.nanmax(model[yy[:, None], xx], axis=1)
        peak = np.where(np.isfinite(peak) & (peak > 0), peak, np.nan)
        core = np.abs(dx) <= 1
        wing = (np.abs(dx) >= 1.5) & (np.abs(dx) <= 3)
        left = (dx >= -3) & (dx <= -1)
        right = (dx >= 1) & (dx <= 3)
        ss = (rowMean(rr, core) - rowMean(rr, wing))/peak
        aa = (rowMean(rr, right) - rowMean(rr, left))/peak
        # Variance of the mean residual over the selected pixels (NaN for bad rows)
        vs = (rowMean(vv, core)/core.sum(1) + rowMean(vv, wing)/wing.sum(1))/peak**2
        va = (rowMean(vv, right)/right.sum(1) + rowMean(vv, left)/left.sum(1))/peak**2
        sym.append(blockMean(ss, args.block))
        asym.append(blockMean(aa, args.block))
        symNoise.append(np.sqrt(blockMean(vs, args.block)/args.block))
        asymNoise.append(np.sqrt(blockMean(va, args.block)/args.block))
    sym, asym, symNoise, asymNoise = map(np.array, (sym, asym, symNoise, asymNoise))
    symPattern = sym - np.nanmean(sym, axis=1, keepdims=True)
    asymPattern = asym - np.nanmean(asym, axis=1, keepdims=True)
    print(f"Blocks of {args.block} rows (rows {yy[0]}–{yy[-1]}), fraction of peak; "
          f"rms over all blocks / along the traces (each fiber's mean removed):")
    for label, values, pattern, noise in (("symmetric (core − wing)", sym, symPattern, symNoise),
                                          ("antisymmetric (right − left)", asym, asymPattern, asymNoise)):
        print(f"   {label}: mean {100*np.nanmean(values):+.3f}  "
              f"rms {100*np.nanstd(values):.3f} / {100*np.nanstd(pattern):.3f}  "
              f"noise {100*np.sqrt(np.nanmean(noise**2)):.3f}  "
              f"excess {100*excessRms(values, noise):.3f} / {100*excessRms(pattern, noise):.3f}")
    # Fibers are neighbours if they're no further apart than 1.5 times the median spacing
    xMid = np.array([detectorMap.getXCenter(int(ff), height/2) for ff in fiberId])
    spacing = np.abs(np.diff(xMid))
    adjacent = spacing < 1.5*np.median(spacing)
    print(f"   correlation (each fiber's mean removed): neighbouring fibers sym "
          f"{neighbourCorrelation(symPattern, adjacent):+.2f} asym "
          f"{neighbourCorrelation(asymPattern, adjacent):+.2f}; "
          f"neighbouring blocks sym {lagCorrelation(symPattern):+.2f} asym {lagCorrelation(asymPattern):+.2f}")

    # 3. Flux against sub-pixel phase
    phase, optimal, box = [], [], []
    for spectrum in spectra:
        xCenter = detectorMap.getXCenter(spectrum.fiberId)[yy]
        flux = np.array(spectrum.flux, dtype=float)[yy]
        isBad = (np.array(spectrum.mask.array[0])[yy] & badBitmask) != 0
        xx = np.clip(np.round(xCenter).astype(int)[:, None] + np.arange(-8, 9)[None, :], 0, width - 1)
        boxFlux = image[yy[:, None], xx].sum(axis=1)
        for values, out in ((flux, optimal), (boxFlux, box)):
            values = np.where(isBad, np.nan, values)
            smooth = median_filter(np.nan_to_num(values, nan=np.nanmedian(values)), 151, mode="nearest")
            smooth = uniform_filter1d(smooth, 101, mode="nearest")
            out.append(values/smooth - 1)
        phase.append(xCenter - np.round(xCenter))
    phase, optimal, box = map(np.concatenate, (phase, optimal, box))
    bins = np.linspace(-0.5, 0.5, 11)
    index = np.digitize(phase, bins) - 1
    opt = 100*np.array([np.nanmean(optimal[index == ii]) for ii in range(10)])
    bx = 100*np.array([np.nanmean(box[index == ii]) for ii in range(10)])
    print("Flux / smooth − 1 by sub-pixel phase (0.1 px bins, −0.5..+0.5):")
    for label, values in (("optimal", opt), ("box ±8 px", bx), ("opt − box", opt - bx)):
        print(f"   {label:12s} " + " ".join(f"{vv:+.3f}" for vv in values) +
              f"   peak-to-peak {np.ptp(values):.3f}")


if __name__ == "__main__":
    main()
