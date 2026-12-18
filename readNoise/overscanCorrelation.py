#!/usr/bin/env python
"""Row autocorrelation of the read noise measured from single exposures' overscans, per amplifier, compared
with a reference from measureRowCorrelation.py (PIPE2D-2081).

The parallel overscan (rows after the data, in the data's columns) reproduces the image area's correlations
to a few thousandths on biases, darks and sky exposures; the serial overscan (28 usable columns) does worse.

Example:
    overscanCorrelation.py --arm b --spectrograph 1 --visits 154001,154004,154010 --reference rnacf_b1.json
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
    p.add_argument("--visits", required=True)
    p.add_argument("--maxLag", type=int, default=6)
    p.add_argument("--reference", help="JSON from measureRowCorrelation.py")
    p.add_argument("--out", help="JSON output")
    args = p.parse_args()

    butler = Butler(args.repo, collections=args.collections.split(","))
    ref = json.load(open(args.reference)) if args.reference else None
    out = dict(arm=args.arm, spectrograph=args.spectrograph, visits={})
    for v in parseVisits(args.visits):
        im, det = rawImage(butler, v, args.arm, args.spectrograph)
        rows = []
        for k, reg in enumerate(ampRegions(det)):
            par = rowAcf(clean(im[reg["parallel"]]), args.maxLag)
            ser = rowAcf(clean(im[reg["serial"]]), args.maxLag)
            rows.append(dict(name=reg["name"], parallel=[float(a) for a in par], serial=[float(a) for a in ser]))
            line = (f"{v} {args.arm}{args.spectrograph} amp {reg['name']:>2}: parallel lags 1-3 " +
                    " ".join(f"{a:+.3f}" for a in par[1:4]) + "  serial " + " ".join(f"{a:+.3f}" for a in ser[1:4]))
            if ref:
                r = np.array(ref["amps"][k]["acf"][1:4])
                line += f"  | parallel - reference max {np.abs(par[1:4] - r).max():.3f}"
            print(line, flush=True)
        out["visits"][v] = rows
    if args.out:
        with open(args.out, "w") as fd:
            json.dump(out, fd, indent=1)


if __name__ == "__main__":
    main()
