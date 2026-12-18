#!/usr/bin/env python
"""Find a periodic pick-up in the read noise and follow its phase frame by frame (PIPE2D-2081; b1's).

The frequency (cycles per pixel) is the strongest peak of the rows' mean power spectrum above 0.05. For each
frame and amplifier the pick-up's complex amplitude in each row is fitted with a phase that advances linearly
from row to row; printed are the advance per row, the phase at the frame's first row, how well one linear
phase describes the frame (coherence, 1 for a perfectly stable oscillator) and the phase fitted separately in
the frame's two halves. A pattern locked to the start of the read (or moved by pixels dropped at its start)
would show the same advance and the same difference between the halves in every frame; b1's doesn't.

Example:
    pickupPhase.py --arm b --spectrograph 1 --visits 152323..152346,153022..153033
"""
import argparse
import numpy as np
from lsst.daf.butler import Butler
from rnUtils import parseVisits, rawImage, ampRegions, clean


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="/work/datastore")
    p.add_argument("--collections", default="PFS/raw/sps")
    p.add_argument("--arm", required=True)
    p.add_argument("--spectrograph", type=int, required=True)
    p.add_argument("--visits", required=True)
    p.add_argument("--nFreq", type=int, default=6, help="frames used to find the frequency")
    args = p.parse_args()

    butler = Butler(args.repo, collections=args.collections.split(","))
    visits = parseVisits(args.visits)

    def ampStreams(v):
        """Each amplifier's full raw rows (prescan, data, overscan), cleaned, NaNs as 0."""
        im, det = rawImage(butler, v, args.arm, args.spectrograph)
        out = []
        for amp in det:
            b = amp.getRawBBox()
            z = clean(im[b.getMinY():b.getMaxY() + 1, b.getMinX():b.getMaxX() + 1])
            out.append(np.nan_to_num(z))
        return out

    nPad = 1 << 16
    power = 0
    for v in visits[:args.nFreq]:
        for z in ampStreams(v):
            power = power + (np.abs(np.fft.rfft(z, n=nPad, axis=1))**2).mean(0)
    freq = np.fft.rfftfreq(nPad)
    use = freq > 0.05
    f0 = freq[np.argmax(np.where(use, power, 0))]
    print(f"strongest row-spectrum peak {f0:.5f} cycles/pixel (period {1/f0:.3f} pixels), "
          f"{power[use].max()/np.median(power[use]):.0f} times the median power")

    betas = np.linspace(-np.pi, np.pi, 3601)
    print("visit   advance/row  start phase, amplifiers in order                    coherence  halves (amp 0)")
    for v in visits:
        res = []
        for z in ampStreams(v):
            nRow, nCol = z.shape
            c = z @ np.exp(-2j*np.pi*f0*np.arange(nCol))
            rows = np.arange(nRow)
            b = betas[np.argmax(np.abs(np.exp(-1j*np.outer(betas, rows)) @ c))]
            d = c*np.exp(-1j*b*rows)
            half = nRow//2
            res.append((b, np.angle(d.sum()), np.abs(d.sum())/np.abs(c).sum(),
                        np.angle(d[:half].sum()), np.angle(d[half:].sum())))
        print(f"{v}  {res[0][0]:+.4f}     " + " ".join(f"{r[1]:+.2f}" for r in res) +
              f"   {np.mean([r[2] for r in res]):.2f}       {res[0][3]:+.2f} {res[0][4]:+.2f}", flush=True)


if __name__ == "__main__":
    main()
