#!/usr/bin/env python
"""Compare the width of flux/sqrt(variance) in extracted shutter-closed darks with the prediction from the
read noise's row autocorrelation, per amplifier (PIPE2D-2081).

For each amplifier: the width of image/sqrt(variance) in postISRCCD (the zero-lag error), the width of the
extracted flux/sqrt(variance) of the fibres whose traces lie on the amplifier (each fibre's median removed),
and the prediction: noise with the amplifier's autocorrelation (from measureRowCorrelation.py) extracted as
drp_stella does, times the zero-lag width.

The darks must be extracted without IIS detection (reduceExposure:doDetectIIS=False), or only the
engineering fibres are extracted.

Example:
    predictExtractedWidth.py --arm b --spectrograph 1 --collections u/rhl/tmp/darkext-r31-b \\
        --visits 153022..153037 --reference rnacf_b1.json
"""
import argparse
import json
import numpy as np
from lsst.daf.butler import Butler
from rnUtils import parseVisits, simulateExtraction, robustWidth


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="/work/datastore")
    p.add_argument("--collections", required=True, help="collection with pfsArm, detectorMap and postISRCCD")
    p.add_argument("--arm", required=True)
    p.add_argument("--spectrograph", type=int, required=True)
    p.add_argument("--visits", help="dark visits (default: the first --nVisit in the collection)")
    p.add_argument("--nVisit", type=int, default=6)
    p.add_argument("--reference", required=True, help="JSON from measureRowCorrelation.py")
    p.add_argument("--sigma", type=float, nargs="+", default=[1.3, 1.6], help="profile sigmas to simulate")
    args = p.parse_args()

    butler = Butler(args.repo, collections=args.collections.split(","))
    dataId = dict(arm=args.arm, spectrograph=args.spectrograph, instrument="PFS")
    if args.visits:
        visits = parseVisits(args.visits)
    else:
        refs = butler.registry.queryDatasets("pfsArm", collections=args.collections.split(","),
                                             where=f"arm='{args.arm}' and spectrograph={args.spectrograph}")
        visits = sorted({r.dataId["visit"] for r in refs})[:args.nVisit]
    ref = json.load(open(args.reference))
    rho = [np.array(a["acf"]) for a in ref["amps"]]

    zExt = [[] for _ in rho]
    zIsr = [[] for _ in rho]
    for v in visits:
        arm = butler.get("pfsArm", visit=v, **dataId)
        dmap = butler.get("detectorMap", visit=v, **dataId)
        exp = butler.get("postISRCCD", visit=v, **dataId)
        boxes = [a.getBBox() for a in exp.getDetector()]
        good = (arm.mask == 0) & (arm.variance > 0) & np.isfinite(arm.flux)
        flux = np.where(good, arm.flux, np.nan)
        flux -= np.nanmedian(flux, axis=1)[:, None]
        chi = flux/np.sqrt(np.where(good, arm.variance, np.nan))
        yMid = 0.5*(boxes[0].getMinY() + boxes[0].getMaxY())
        for i, fid in enumerate(arm.fiberId):
            x = dmap.getXCenter(int(fid), yMid)
            for k, b in enumerate(boxes):
                if b.getMinX() + 6 <= x <= b.getMaxX() - 6:       # trace well inside the amplifier
                    zExt[k].append(chi[i])
        im, var, msk = exp.image.array, exp.variance.array, exp.mask.array
        for k, b in enumerate(boxes):
            s = (slice(b.getMinY(), b.getMaxY() + 1), slice(b.getMinX(), b.getMaxX() + 1))
            g = (msk[s] == 0) & (var[s] > 0)
            x = im[s][g]
            zIsr[k].append((x - np.median(x))/np.sqrt(var[s][g]))

    print(f"{args.arm}{args.spectrograph} visits {visits}")
    print("amp  2-D width  extracted width (spectra)  predicted (sigma " + "/".join(f"{s}" for s in args.sigma) +
          ")  x 2-D width  ACF lags 1-3")
    diffs = []
    for k, a in enumerate(ref["amps"]):
        wIsr = robustWidth(np.concatenate(zIsr[k]))
        wExt = robustWidth(np.concatenate(zExt[k])) if zExt[k] else np.nan
        pred = [simulateExtraction(rho[k], s) for s in args.sigma]
        diffs.append(wExt - pred[0]*wIsr)
        print(f"{a['name']:>3}  {wIsr:.3f}      {wExt:.3f} ({len(zExt[k]):4d})          " +
              "/".join(f"{w:.3f}" for w in pred) + f"     {pred[0]*wIsr:.3f}      " +
              " ".join(f"{r:+.3f}" for r in rho[k][1:4]), flush=True)
    diffs = np.array(diffs)
    print(f"rms(extracted - predicted) {np.sqrt(np.nanmean(diffs**2)):.4f}, mean {np.nanmean(diffs):+.4f}")


if __name__ == "__main__":
    main()
