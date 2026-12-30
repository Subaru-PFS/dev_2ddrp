"""Remove a low-order sky-emission pattern per visit from t_skydecomp.py's residuals

The skyNorms are relative to one sky model per spectrograph, and t_skydecomp.py removes each (visit,
spectrograph)'s median and a telescope-frame model shared by all visits;  airglow structure that changes from
visit to visit is left in.  Here each visit's residual, less each fibre's median over visits (iterated), is
refitted with an offset per spectrograph plus a polynomial in (x, y) of order ORDER common to all
spectrographs (1: a plane, 2: a quadratic), iterating with 3-sigma clipping, and the result is saved as
skydecomp_{TAG}p{ORDER}.npz for t_skytime.py and t_skynight.py.  Prints the size of the fitted patterns.

Usage: t_skyfield.py OUTDIR ORDER TAG ...
"""
import sys

import numpy as np

S, ORDER = sys.argv[1], int(sys.argv[2])


def rr(x):
    return 1.4826*np.median(np.abs(x - np.median(x)))


def withinPairs(X, dayObs):
    """each fibre's scatter about its nightly level, unbiased:  the robust rms of (X_i - X_j)/sqrt 2 over all
    pairs of visits on the same night (the residual about a nightly median of a few visits is biased low:  for
    an odd number of visits one residual is exactly zero, and the median absorbs part of the others)"""
    diffs = []
    for n in np.unique(dayObs):
        rows = np.where(dayObs == n)[0]
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                dd = (X[a] - X[b])/np.sqrt(2)
                diffs.append(dd[np.isfinite(dd)])
    return rr(np.concatenate(diffs)) if diffs else np.nan


def decompose(X, d, n1, label):
    """as t_skydecomp.py:  each fibre's persistent level, its night-to-night changes, and what's left within a
    night"""
    nights = np.unique(d["dayObs"])
    with np.errstate(all="ignore"):
        pn = np.array([np.nanmedian(X[d["dayObs"] == n], axis=0) for n in nights])
    cnt = np.array([np.sum(np.isfinite(X[d["dayObs"] == n]), axis=0) for n in nights])
    pn[cnt < 3] = np.nan
    keep = np.sum(np.isfinite(pn), axis=0) >= 4
    fm = np.nanmean(pn[:, keep], axis=0)
    nd = pn[:, keep] - fm
    Xw = X.copy()
    for n in nights:
        sel = d["dayObs"] == n
        with np.errstate(all="ignore"):
            Xw[sel] -= np.nanmedian(X[sel], axis=0)
    nPer = np.median(cnt[cnt >= 3])
    w = rr(Xw[np.isfinite(Xw)])
    wp = withinPairs(X, d["dayObs"])
    print(f"   {label}: total {100*rr(X[np.isfinite(X)]):.3f}%;  persistent {100*rr(fm):.3f}%;  "
          f"night-to-night "
          f"{100*rr(nd[np.isfinite(nd)]):.3f}% (noise of a median of {nPer:.0f}: "
          f"~{100*1.25*n1/np.sqrt(nPer):.2f}%);  "
          f"within a night {100*w:.3f}% (beyond noise {100*np.sqrt(max(w**2 - n1**2*(1 - 1/nPer), 0)):.3f}%; "
          f" biased low);  "
          f"within a night from pairs {100*wp:.3f}% (beyond noise {100*np.sqrt(max(wp**2 - n1**2, 0)):.3f}%)")


for tag in sys.argv[3:]:
    dd = np.load(f"{S}/skydecomp_{tag}.npz")
    ab = np.load(f"{S}/skyab_{tag}.npz")
    assert np.array_equal(dd["visits"], ab["visits"]) and np.array_equal(dd["fiberId"], ab["fiberId"])
    R = dd["resid"]
    fibMed = np.zeros(R.shape[1])
    # alternate with each fibre's median, so the fit sees only what changes
    for it in range(3):
        out = np.full_like(R, np.nan)
        fits = []
        for j in range(R.shape[0]):
            sel = np.isfinite(R[j]) & np.isfinite(ab["xs"][j])
            if sel.sum() < 100:
                continue
            x, y, z, sm = ab["xs"][j, sel]/250, ab["ys"][j, sel]/250, R[j, sel] - fibMed[sel], ab["spec"][sel]
            specs = np.unique(sm)
            P = np.array([x**i*y**k for i in range(ORDER + 1) for k in range(ORDER + 1 - i) if i + k > 0]).T
            A = np.c_[np.array([(sm == s).astype(float) for s in specs]).T, P]
            good = np.ones(len(z), bool)
            for _ in range(4):
                c, *_ = np.linalg.lstsq(A[good], z[good], rcond=None)
                res = z - A @ c
                good = np.abs(res) < 3*rr(res[good])
            fits.append((j, sel, A[:, :len(specs)] @ c[:len(specs)], P, c[len(specs):], z))
        # a pattern fixed in the PFI frame belongs to the fibres' levels
        cMean = np.mean([f[4] for f in fits], axis=0)
        quad, before, after = [], [], []
        for j, sel, off, P, cp, z in fits:
            pattern = P @ (cp - cMean)
            out[j, sel] = R[j, sel] - off - pattern
            quad.append(rr(pattern))
            before.append(rr(z - off))
            after.append(rr(z - off - pattern))
        with np.errstate(all="ignore"):
            fibMed = np.nan_to_num(np.nanmedian(out, axis=0))
    print(f"{tag}, order {ORDER}: {len(quad)} visits;  fitted pattern rms over the field: median "
          f"{100*np.median(quad):.2f}%, "
          f"90th percentile {100*np.percentile(quad, 90):.2f}%;  residual rms per visit (each fibre's median "
          f"removed) "
          f"{100*np.median(before):.3f}% -> {100*np.median(after):.3f}%")
    nV = R.shape[0]
    pairs = [(j, j + 1) for j in range(nV - 1) if ab["design"][j] == ab["design"][j + 1] and ab["dayObs"][j]
             == ab["dayObs"][j + 1]
             and np.isfinite(out[j]).any() and np.isfinite(out[j + 1]).any()]
    n1 = rr(np.concatenate([(out[a] - out[b])[np.isfinite(out[a] - out[b])] for a, b in pairs]))/np.sqrt(2)
    print(f"   noise per visit (consecutive same-design visits, {len(pairs)} pairs) {100*dd['n1']:.3f}% -> "
          f"{100*n1:.3f}%")
    decompose(out, ab, n1, "with the pattern removed")
    np.savez(f"{S}/skydecomp_{tag}p{ORDER}.npz", resid=out, n1=n1, visits=dd["visits"], fiberId=dd["fiberId"],
             dayObs=dd["dayObs"])
