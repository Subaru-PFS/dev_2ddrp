"""Do the sky-line offsets that change from visit to visit repeat when a fibre returns to the same place?

The nightly Ne arcs (taken at home) predict only ~10-25% of the sky's night-to-night offsets (t_nenightly.py).
If the rest is position-dependent (errors in the theta/phi throughput model, or fine structure fixed in the
focal plane such as dust) it should repeat with position.  For each run in RUNS, the sky tables of way WAY
(skydecomp_r{TAG}{WAY}allCp2.npz, PFI positions from skyab_r{TAG}{WAY}all.npz):  each visit's residuals, in %,
less a robust order-4 polynomial in the PFI (x, y) and a constant per spectrograph;  then each fibre's run
median is removed, leaving e, the visit-to-visit offsets.
  1. Same fibre, pairs of visits on different nights:  mean of e_i e_j (covariance) and its ratio to the
     variance of e (a correlation), binned by the distance between the fibre's PFI positions in the two
     visits.
  2. Different fibres, visits on different nights, within 0.5 mm of each other:  the same, binned by distance
     (the dust
     signature:  structure fixed in the focal plane, seen by whichever fibre lands there).
With MINBS (mm), points within MINBS of any black spot (pfs_instdata's pfi/dot/black_dots_mm.csv, as pbutler's
"black_dots") are ignored, as in the quartz analysis (1.2 mm:  the penumbra is fixed in the focal plane, so it
would look like dust).
Errors are from the scatter of the per-fibre means (1), or of the per-visit-pair means (2), so pairs aren't
counted as independent.

Usage: t_skyposrepeat.py OUTDIR [WAY [MINBS]]
"""
import sys
import collections

import numpy as np
from scipy.spatial import cKDTree

S = sys.argv[1]
WAY = sys.argv[2] if len(sys.argv) > 2 else "G6"
MINBS = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
BLACKDOTS = "/software/mhs/products/Linux64/pfs_instdata/1.8.97/data/pfi/dot/black_dots_mm.csv"
RUNS = {"Run 28": "28", "Run 30": "30", "Run 31": "31f"}
EDGES1 = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 4, 10]
EDGES2 = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def rr(v):
    v = v[np.isfinite(v)]
    return 1.4826*np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def lessSmooth(r, x, y, spec, order=4, nIter=3, fit=None):
    """r less a robust fit of a polynomial in (x, y) of the given order plus a constant per spectrograph

    fit:  if given, only these points are fitted, but the result is evaluated at all finite points
    """
    good = np.isfinite(r) & np.isfinite(x) & np.isfinite(y)
    ok = good if fit is None else good & fit
    if ok.sum() < 100:
        return np.full_like(r, np.nan)
    u, v = x/250.0, y/250.0
    cols = [u**i*v**j for i in range(order + 1) for j in range(order + 1 - i) if i + j > 0]
    cols += [(spec == s).astype(float) for s in (1, 2, 3, 4)]
    A = np.array(cols).T
    use = ok.copy()
    for _ in range(nIter):
        c, *_ = np.linalg.lstsq(A[use], r[use], rcond=None)
        res = r - A @ c
        s = rr(res[ok])
        use = ok & (np.abs(res) < 4*s)
    out = np.where(good, r - A @ c, np.nan)
    return out


def binned(keys, prods, groups, edges):
    """for each bin of keys:  (number of pairs, mean product, its error from the scatter of the per-group
    means)"""
    out = []
    b = np.digitize(keys, edges) - 1
    for k in range(len(edges) - 1):
        l = b == k  # noqa: E741
        if l.sum() < 50:
            out.append((l.sum(), np.nan, np.nan))
            continue
        g, inv = np.unique(groups[l], return_inverse=True)
        means = np.bincount(inv, prods[l])/np.bincount(inv)
        out.append((l.sum(), prods[l].mean(), means.std()/np.sqrt(len(g))))
    return out


allRes = collections.defaultdict(list)
for run, tag in RUNS.items():
    a = np.load(f"{S}/skyab_r{tag}{WAY}all.npz", allow_pickle=True)
    d = np.load(f"{S}/skydecomp_r{tag}{WAY}allCp2.npz")
    assert np.array_equal(a["visits"], d["visits"]) and np.array_equal(a["fiberId"], d["fiberId"])
    R, X, Y, day, spec = 100*d["resid"], a["xs"], a["ys"], d["dayObs"], a["spec"]
    if MINBS > 0:
        bs = np.loadtxt(BLACKDOTS, delimiter=",", skiprows=1, usecols=(1, 2))
        okxy = np.isfinite(X) & np.isfinite(Y)
        dist = np.full(X.shape, np.nan)
        dist[okxy] = cKDTree(bs).query(np.c_[X[okxy], Y[okxy]])[0]
        near = okxy & (dist < MINBS)
        print(f"{run}:  {near[np.isfinite(R)].mean():.1%} of measured points within {MINBS} mm of a black "
              "spot, ignored", flush=True)
        R = np.where(near, np.nan, R)
    F = np.array([lessSmooth(R[j], X[j], Y[j], spec) for j in range(len(R))])
    with np.errstate(all="ignore"):
        E = F - np.nanmedian(F, axis=0)
    var = np.nanmean(E**2)
    print(f"{run}:  {len(R)} visits, {len(set(day))} nights, {np.isfinite(E).sum(1).mean():.0f} fibres per "
          "visit;  "
          f"rms of e {np.sqrt(var):.3f}% (robust {rr(E):.3f}%)", flush=True)
    # 1. same fibre, different nights
    keys, prods, groups = [], [], []
    for i in range(E.shape[1]):
        j = np.where(np.isfinite(E[:, i]) & np.isfinite(X[:, i]))[0]
        if len(j) < 2:
            continue
        p, q = np.triu_indices(len(j), 1)
        p, q = j[p], j[q]
        k = day[p] != day[q]
        p, q = p[k], q[k]
        keys.append(np.hypot(X[p, i] - X[q, i], Y[p, i] - Y[q, i]))
        prods.append(E[p, i]*E[q, i])
        groups.append(np.full(len(p), i))
    keys, prods, groups = map(np.concatenate, (keys, prods, groups))
    allRes["same"].append((keys, prods, groups + 10000*list(RUNS).index(run), var))
    # 2. different fibres, different nights, within 0.5 mm
    jj, ii = np.where(np.isfinite(E) & np.isfinite(X) & np.isfinite(Y))
    pts = np.c_[X[jj, ii], Y[jj, ii]]
    pairs = cKDTree(pts).query_pairs(EDGES2[-1], output_type="ndarray")
    p, q = pairs[:, 0], pairs[:, 1]
    k = (ii[p] != ii[q]) & (day[jj[p]] != day[jj[q]])
    p, q = p[k], q[k]
    keys2 = np.hypot(*(pts[p] - pts[q]).T)
    prods2 = E[jj[p], ii[p]]*E[jj[q], ii[q]]
    g2 = np.minimum(jj[p], jj[q])*100000 + np.maximum(jj[p], jj[q])
    allRes["cross"].append((keys2, prods2, g2 + 10**10*list(RUNS).index(run), var))

    for lab, (kk, pp, gg, v_), edges in (("same fibre", allRes["same"][-1], EDGES1),
                                         ("other fibres", allRes["cross"][-1], EDGES2)):
        print(f"   {lab}, other nights:  correlation (mean e_i e_j / var e) by distance (mm)")
        for (lo, hi), (n, m, s) in zip(zip(edges[:-1], edges[1:]), binned(kk, pp, gg, edges)):
            print(f"      {lo:5.2f}-{hi:5.2f}:  {n:8d} pairs  {m/v_:+.3f} +- {s/v_:.3f}")

print("\nall three runs (each run's correlation weighted by its pairs)")
for lab, edges in (("same", EDGES1), ("cross", EDGES2)):
    print(f"   {'same fibre' if lab == 'same' else 'other fibres'}, other nights:")
    rows = [binned(kk, pp/v_, gg, edges) for kk, pp, gg, v_ in allRes[lab]]
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        n = sum(r[b][0] for r in rows)
        good = [r[b] for r in rows if np.isfinite(r[b][1])]
        if not good:
            continue
        w = np.array([g[0] for g in good], float)
        m = np.sum(w*[g[1] for g in good])/w.sum()
        s = np.sqrt(np.sum((w*[g[2] for g in good])**2))/w.sum()
        print(f"      {lo:5.2f}-{hi:5.2f}:  {n:8d} pairs  {m:+.3f} +- {s:.3f}")
