#!/usr/bin/env python
"""Read noise and its autocorrelation along a row, per amplifier, from raw biases (PIPE2D-2081).

By default each bias less the mean of the others (which removes the fixed bias structure but keeps each
frame's own noise); --pairs uses differences of consecutive pairs instead, which mis-measures a pick-up
whose phase changes from frame to frame (b1). Writes a JSON file of the per-amplifier coefficients for
predictExtractedWidth.py and overscanCorrelation.py.

Example:
    measureRowCorrelation.py --arm r --spectrograph 1 --visits 152323..152346 --out rnacf_r1.json
"""
import argparse
import json
import numpy as np
from lsst.daf.butler import Butler
from rnUtils import parseVisits, rawImage, ampRegions, clean, rowAcf


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="/work/datastore")
    p.add_argument("--collections", default="PFS/raw/sps")
    p.add_argument("--arm", required=True)
    p.add_argument("--spectrograph", type=int, required=True)
    p.add_argument("--visits", required=True, help="bias visits, e.g. 152323..152346")
    p.add_argument("--maxLag", type=int, default=12)
    p.add_argument("--pairs", action="store_true", help="use differences of consecutive pairs")
    p.add_argument("--out", help="JSON output")
    args = p.parse_args()

    butler = Butler(args.repo, collections=args.collections.split(","))
    visits = parseVisits(args.visits)
    images = []
    for v in visits:
        im, det = rawImage(butler, v, args.arm, args.spectrograph)
        images.append(im)
    regions = ampRegions(det)
    images = np.array(images, dtype=np.float32)
    if args.pairs:
        frames = [(images[i] - images[i + 1])/np.sqrt(2) for i in range(0, len(images) - 1, 2)]
    else:
        total = images.sum(0)
        n = len(images)
        frames = [(images[i] - (total - images[i])/(n - 1))*np.sqrt((n - 1)/n) for i in range(n)]

    result = dict(arm=args.arm, spectrograph=args.spectrograph, visits=visits, pairs=args.pairs, amps=[])
    print(f"{args.arm}{args.spectrograph}: {len(frames)} {'pairs' if args.pairs else 'frames'}")
    print("amp  readNoise(e-) measured  row ACF lags 1-6                        between rows")
    for reg in regions:
        acf, ycorr, sig = [], [], []
        for f in frames:
            z = clean(np.asarray(f, dtype=float)[reg["data"]], columns=not args.pairs)
            acf.append(rowAcf(z, args.maxLag))
            ycorr.append(np.nanmean(z[:-1]*z[1:])/np.nanmean(z*z))
            sig.append(np.nanstd(z)*reg["gain"])
        acfErr = np.std(acf, 0)/np.sqrt(len(acf))
        acf = np.mean(acf, 0)
        amp = dict(name=reg["name"], readNoise=reg["readNoise"], measured=float(np.mean(sig)),
                   acf=[float(a) for a in acf], acfErr=[float(e) for e in acfErr],
                   rowCorr=float(np.mean(ycorr)))
        result["amps"].append(amp)
        print(f"{reg['name']:>3}  {reg['readNoise']:6.2f}  {amp['measured']:6.2f}    " +
              " ".join(f"{a:+.3f}" for a in acf[1:7]) + f"   {amp['rowCorr']:+.3f}")
    if args.out:
        with open(args.out, "w") as fd:
            json.dump(result, fd, indent=1)


if __name__ == "__main__":
    main()
