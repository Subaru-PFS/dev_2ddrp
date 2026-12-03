"""Claude: PIPE2D-2004: how far over saturation are the PFI arcs' brightest lines?

From the fraction of saturated fibres.

For the brightest lines of each lamp in its saturating arm (and Ne, which doesn't saturate): the fibre
throughputs g_f (peaks relative to the median fibre, from the lines that saturate nowhere) and the fraction s
of GOOD fibres in which the line is saturated.  If 0 < s < 1, the brightest-fibre (99th percentile) peak
divided by the saturation level is g(99%)/g(100(1 - s)%).  Otherwise the median peak is printed.

Usage: python satFraction.py [--repo REPO] [--collection COLL] [--lists DIR] > satFraction.txt
"""
import numpy as np
from lsst.daf.butler import Butler

from satExposure import LAMPS, measure, parseArgs

LAMP_ARMS = [("Ar", "r"), ("Xe", "r"), ("Kr", "r"), ("HgCd", "b"), ("Ne", "b"), ("Ne", "r")]
NLINES = 6


def main():
    args = parseArgs("Brightest line peak/saturation from the fraction of saturated fibres")
    butler = Butler(args.repo, collections=args.collection)
    for lamp, arm in LAMP_ARMS:
        wavelength, intensity, peak, saturated = measure(butler, args.lists, lamp, LAMPS[lamp], arm)
        clean = ~saturated.any(axis=0) & np.isfinite(peak).all(axis=0) & (np.nanmedian(peak, axis=0) > 0)
        gf = np.nanmedian(peak[:, clean]/np.nanmedian(peak[:, clean], axis=0), axis=1)
        satFrac = saturated.mean(axis=0)
        g99 = np.nanpercentile(gf, 99)
        print(lamp, arm, "g p1/p50/p99", np.round(np.nanpercentile(gf, [1, 50, 99]), 3))
        for jj in np.argsort(-intensity)[:NLINES]:
            ss = satFrac[jj]
            if 0.02 < ss < 0.98:
                excess = g99/np.nanpercentile(gf, 100*(1 - ss))
                print(f"   {wavelength[jj]:9.3f} I={intensity[jj]:9.4g} sat {ss:5.0%}  "
                      f"p99 fibre / saturation = {excess:5.2f}")
            else:
                print(f"   {wavelength[jj]:9.3f} I={intensity[jj]:9.4g} sat {ss:5.0%}  "
                      f"median peak {np.nanmedian(peak[:, jj]):9.4g}")


if __name__ == "__main__":
    main()
