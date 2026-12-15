"""Claude: IIS Kr exposure-time sweep (opdb group 1411, visits 157540-157551, 2026-12-02): pick the time.

Two exposures at each lamp-on time (W_ISKRYT) of 5, 10, 15, 20, 40 and 80 s.  For the brightest measured lines
of Kr_IIS.txt in each arm, and each engineering fibre:
* peak: the largest calexp pixel within +-BOX pixels of the line, as a fraction of the amplifier's saturation
  level (65535 ADU raw, less the overscan); SAT if any pixel in the box is flagged SAT;
* flux: the pfsArm flux summed over +-5 pixels.

Prints, per visit, the brightest-fibre peak of each arm's brightest line, and the per-line rates (flux and
peak per second of lamp time, relative to the median over the unsaturated visits) to check linearity and
drift.
The lamp's photodiode isn't saved, so drift is judged from the pairs.

Writes iisKrSweep.csv (one row per visit, arm, fibre and line) in the current directory, which
iisKrSweepLinearity.py reads.  Set up obs_pfs (for Kr_IIS.txt) first.

Usage: python iisKrSweep.py [--collection COLL] > iisKrSweep.txt
"""
import argparse
import os

import numpy as np
import pandas as pd
from lsst.daf.butler import Butler
from pfs.datamodel import TargetType
from pfs.drp.stella.referenceLine import ReferenceLineSet

LL = os.path.join(os.environ["OBS_PFS_DIR"], "pfs", "lineLists", "Kr_IIS.txt")
VISITS = range(157540, 157552)
ARMS = "brn"
NLINES = 6
BOX = 4
HALF = 5


def measureVisit(butler, visit, lines):
    """Return a table of (arm, spectrograph, fiberId, wavelength, peak, sat, flux) and the lamp time"""
    rows = []
    config = butler.get("pfsConfig", instrument="PFS", visit=visit)
    lampTime = None
    for armName in ARMS:
        for spectrograph in (1, 2, 3, 4):
            dataId = dict(instrument="PFS", visit=visit, arm=armName, spectrograph=spectrograph)
            eng = config.select(spectrograph=spectrograph, targetType=TargetType.ENGINEERING)
            if len(eng) == 0:
                continue
            try:
                arm = butler.get("pfsArm", dataId)
                calexp = butler.get("calexp", dataId)
                detMap = butler.get("detectorMap", dataId)
            except LookupError:
                continue
            md = calexp.getMetadata()
            if lampTime is None and md.exists("W_ISKRYT"):
                lampTime = md.getScalar("W_ISKRYT")
            image, mask = calexp.image.array, calexp.mask.array
            satBit = calexp.mask.getPlaneBitMask("SAT")
            amps = list(calexp.getDetector())
            wlMin, wlMax = np.nanmin(arm.wavelength), np.nanmax(arm.wavelength)
            inArm = lines[(lines.wavelength > wlMin + 1) & (lines.wavelength < wlMax - 1)]
            pix = np.arange(arm.flux.shape[1])
            for fiberId in eng.fiberId:
                if fiberId not in arm.fiberId:
                    continue
                ff = np.where(arm.fiberId == fiberId)[0][0]
                for wl in inArm.wavelength:
                    xx, yy = detMap.findPoint(fiberId, wl)
                    if not (np.isfinite(xx) and np.isfinite(yy)):
                        continue
                    ix, iy = int(round(xx)), int(round(yy))
                    if not (BOX <= ix < image.shape[1] - BOX and BOX <= iy < image.shape[0] - BOX):
                        continue
                    box = (slice(iy - BOX, iy + BOX + 1), slice(ix - BOX, ix + BOX + 1))
                    iamp = [ii for ii, aa in enumerate(amps) if aa.getBBox().contains(ix, iy)][0]
                    key = f"LSST ISR OVERSCAN SERIAL MEAN {iamp}"
                    bias = md.getScalar(key) if md.exists(key) else 0.0
                    satLevel = amps[iamp].getSaturation() - bias
                    cc = int(round(np.interp(wl, arm.wavelength[ff], pix)))
                    rows.append(dict(arm=armName, spectrograph=spectrograph, fiberId=fiberId, wavelength=wl,
                                     peak=np.nanmax(image[box])/satLevel,
                                     sat=bool(((mask[box] & satBit) != 0).any()),
                                     flux=np.nansum(arm.flux[ff, max(cc - HALF, 0):cc + HALF + 1])))
    return pd.DataFrame(rows), lampTime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default="u/rhl/iis-kr-sweep2")
    args = parser.parse_args()
    butler = Butler("/work/datastore", collections=args.collection)
    lines = ReferenceLineSet.fromLineList(LL).data
    lines = lines[((lines.source & 64) != 0) & (lines.intensity > 0)]

    tables = []
    for visit in VISITS:
        table, lampTime = measureVisit(butler, visit, lines)
        if len(table) == 0:
            print(f"visit {visit}: no data")
            continue
        expTime = list(butler.registry.queryDimensionRecords("visit", instrument="PFS",
                                                             visit=visit))[0].exposure_time
        table["visit"] = visit
        table["lampTime"] = lampTime
        table["expTime"] = expTime
        tables.append(table)
    data = pd.concat(tables)

    # The brightest lines in each arm, by their 5 s flux
    first = data[data.visit == data.visit.min()]
    bright = {armName: first[first.arm == armName].groupby("wavelength").flux.median()
              .sort_values(ascending=False).index[:NLINES] for armName in ARMS}

    print("Brightest-fibre peak / saturation of each arm's brightest lines (SAT: saturated in N fibres)")
    for armName in ARMS:
        print(f"\n== {armName} arm")
        print(f"{'visit':>6s} {'t_lamp':>6s} {'t_exp':>6s} "
              + " ".join(f"{wl:>13.3f}" for wl in bright[armName]))
        for visit, vv in data[data.arm == armName].groupby("visit"):
            cells = []
            for wl in bright[armName]:
                ll = vv[vv.wavelength == wl]
                nSat = int(ll.sat.sum())
                peak = ll.peak.max()
                cells.append(f"{peak:6.3f} SAT{nSat:<3d}" if nSat else f"{peak:6.3f}       ")
            print(f"{visit:6d} {vv.lampTime.iloc[0]:6.0f} {vv.expTime.iloc[0]:6.1f} " + " ".join(cells))

    # Linearity and drift: per line and fibre, rate = flux/lampTime relative to its median over the
    # visits where that line is unsaturated in that fibre; then the median over lines and fibres
    print("\nRate (flux per second of lamp time) relative to each line+fibre's median, unsaturated only:")
    print(f"{'visit':>6s} {'t_lamp':>6s} " + " ".join(f"{a + ' flux':>8s} {a + ' peak':>8s}" for a in ARMS))
    use = data[~data.sat & (data.flux > 0)].copy()
    use["fluxRate"] = use.flux/use.lampTime
    use["peakRate"] = use.peak/use.lampTime
    keys = ["arm", "spectrograph", "fiberId", "wavelength"]
    bright = pd.concat([pd.DataFrame(dict(arm=a, wavelength=w)) for a, w in
                        ((a, list(w)) for a, w in bright.items())])
    use = use.merge(bright, on=["arm", "wavelength"])
    for col in ("fluxRate", "peakRate"):
        use[col + "Rel"] = use[col]/use.groupby(keys)[col].transform("median")
    for visit, vv in use.groupby("visit"):
        cells = []
        for armName in ARMS:
            aa = vv[vv.arm == armName]
            cells.append(f"{aa.fluxRateRel.median():8.3f} {aa.peakRateRel.median():8.3f}" if len(aa)
                         else f"{'':8s} {'':8s}")
        print(f"{visit:6d} {vv.lampTime.iloc[0]:6.0f} " + " ".join(cells))
    data.to_csv("iisKrSweep.csv", index=False)


if __name__ == "__main__":
    main()
