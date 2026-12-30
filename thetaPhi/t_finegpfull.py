"""Fine-structure layer:  one GP per fibre (the stored representation) against the local GP of t_finegp.py

The calib stores, for each fibre, its training points (theta, phi) and weights w = K^-1 y, so that the layer
anywhere is f(x) = S var_e k(x, x_i) w_i;  that is a GP over all the fibre's points, whereas t_finegp.py's
validation (step 4) predicted each point from its M = 40 nearest training points.  Here, with the same data,
kernel, within-night drift and noise (t_finegp.py's step 3, refitted), each night of each fibre is predicted
from all of the fibre's other nights, in the stored form;  scored as t_finegp.py does, and compared point by
point with its local predictions (OUTDIR/finegp_pred.npz, sky only:  predA).  Then, for the representation:
each fibre's weights from all its nights, the number of points per fibre, their total size, how large the
weights are, and the error from storing them (and the positions) as float32.

Saves OUTDIR/finegp_full{PSUF}.npz (PSUF as t_finegp.py:  ARM, WAY) (per point:  fiberId, visit, e, the
full-GP prediction).

Usage: t_finegpfull.py OUTDIR [NPROC]
"""
import os
import sys
import multiprocessing

os.environ["VARIANTS"] = "A"                     # sky only, as the comparison
import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402

THIS = __file__
# t_finegp.py finds its helpers through __file__
__file__ = THIS.replace("t_finegpfull.py", "t_finegp.py")
src = open(__file__).read()
exec(src[:src.index("# ------------------------------------------------------------------ 4. prediction")])
__file__ = THIS
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 32
AMP = S0*varE                                    # the layer's variance (%^2)  # noqa: F821


def covariance(th, ph, dn):
    """The training points' covariance:  the layer, the within-night drift (same night) and the noise"""
    k = kern(th, ph, th, ph)  # noqa: F821
    K = AMP*k + D0*varE*k*(dn[:, None] == dn[None, :])  # noqa: F821
    K[np.diag_indices_from(K)] += N0*varE  # noqa: F821
    return K


def fullFibre(f):
    v = pts[f]  # noqa: F821
    th, ph, dn, e = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    pred = np.full(len(v), np.nan)
    for n in np.unique(dn):
        te, tr = dn == n, dn != n
        if not tr.any():
            continue
        w = cho_solve(cho_factor(covariance(th[tr], ph[tr], dn[tr])), e[tr])
        pred[te] = AMP*kern(th[te], ph[te], th[tr], ph[tr]) @ w  # noqa: F821
    # the representation:  weights from all nights;  the layer at the training points, from float64 and
    # float32
    w = cho_solve(cho_factor(covariance(th, ph, dn)), e)
    f64 = AMP*kern(th, ph, th, ph) @ w  # noqa: F821
    th32, ph32, w32 = (x.astype(np.float32).astype(float) for x in (th, ph, w))
    f32 = AMP*kern(th32, ph32, th32, ph32) @ w32  # noqa: F821
    return (f, pred, len(v), np.max(np.abs(w)), np.sqrt(np.mean(w**2)), np.sqrt(np.mean(f64**2)),
            np.max(np.abs(f32 - f64)))


if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    # the biggest first, for the pool's balance
    fibres = sorted(pts, key=lambda f_: -len(pts[f_]))  # noqa: F821
    with multiprocessing.get_context("fork").Pool(NPROC) as pool:
        results = {r[0]: r for r in pool.imap_unordered(fullFibre, fibres, chunksize=2)}

    fib = np.concatenate([np.full(len(pts[f]), f) for f in sorted(results)])  # noqa: F821
    vis = np.concatenate([pts[f][:, 5] for f in sorted(results)]).astype(int)  # noqa: F821
    e = np.concatenate([pts[f][:, 3] for f in sorted(results)])  # noqa: F821
    dn = np.concatenate([pts[f][:, 2] for f in sorted(results)])  # noqa: F821
    th = np.concatenate([pts[f][:, 0] for f in sorted(results)])  # noqa: F821
    ph = np.concatenate([pts[f][:, 1] for f in sorted(results)])  # noqa: F821
    pf = np.concatenate([results[f][1] for f in sorted(results)])
    np.savez(f"{S_DIR}/finegp_full{PSUF}.npz",  # noqa: F821
             fiberId=fib, visit=vis, night=dn.astype(int), e=e, predFull=pf)

    # the local GP's predictions, matched by (fiberId, visit)
    z = np.load(f"{S_DIR}/finegp_pred{PSUF}.npz")  # noqa: F821

    def key(f_, v_):
        return f_.astype(np.int64)*10**7 + v_

    order = np.argsort(key(z["fiberId"], z["visit"]))
    idx = np.searchsorted(key(z["fiberId"], z["visit"])[order], key(fib, vis))
    idx = order[np.clip(idx, 0, len(order) - 1)]
    matched = (z["fiberId"][idx] == fib) & (z["visit"][idx] == vis)
    pl = np.where(matched, z["predA"][idx], np.nan)
    dmin = np.where(matched, z["dminA"][idx], np.nan)
    print(f"\n{len(fib)} points, {len(results)} fibres;  {matched.mean():.1%} matched to t_finegp.py's local "
          "predictions "
          f"(e agrees to {np.nanmax(np.abs(np.where(matched, z['e'][idx], np.nan) - e)):.1e})")

    ok = np.isfinite(pf) & np.isfinite(pl)

    def removed(p_, l_):
        return 1 - np.mean((e[l_] - p_[l_])**2)/np.mean(e[l_]**2)

    def nightly(p_):
        nE, nR, nN = [], [], []
        for f in np.unique(fib[ok]):
            lf = ok & (fib == f)
            for n in np.unique(dn[lf]):
                l_ = lf & (dn == n)
                if l_.sum() < 2:
                    continue
                nE.append(np.median(e[l_]))
                nR.append(np.median(e[l_]) - np.median(p_[l_]))
                nN.append((1.2533*rr(e[l_] - np.median(e[l_])))**2/l_.sum()  # noqa: F821
                          if l_.sum() >= 3 else np.nan)
        nE, nR, nN = np.mean(np.square(nE)), np.mean(np.square(nR)), np.nanmean(nN)
        return 1 - nR/nE, np.sqrt(nE), np.sqrt(nR), (nE - nR)/(nE - nN)

    print("Leave one night out (sky only):  share of the variance removed")
    for name, p_ in (("local GP (40 nearest)", pl), ("per-fibre GP (all points)", pf)):
        a, rE, rR, t = nightly(p_)
        print(f"   {name:26s}  per visit {removed(p_, ok):+.1%};  nightly offsets {a:+.1%} (rms {rE:.3f} -> "
              f"{rR:.3f}%), "
              f"of their true variance {t:+.1%}")
        for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 1e9)):
            l_ = ok & (dmin >= lo) & (dmin < hi)
            print(f"      nearest training point {lo:g}-{hi:g} (fine-scale units, {l_.sum()/ok.sum():5.1%} "
                  "of points):  "
                  f"{removed(p_, l_):+.1%}")
    d = pf[ok] - pl[ok]
    print(f"   per-fibre - local predictions:  rms {np.sqrt(np.mean(d**2)):.4f}% (predictions' rms "
          f"{np.sqrt(np.mean(pl[ok]**2)):.4f}%), "
          f"correlation {np.corrcoef(pf[ok], pl[ok])[0, 1]:.3f}")

    n = np.array([results[f][2] for f in results])
    wmax = np.array([results[f][3] for f in results])
    wrms = np.array([results[f][4] for f in results])
    frms = np.array([results[f][5] for f in results])
    err32 = np.array([results[f][6] for f in results])
    print("\nThe representation (weights from all of a fibre's nights):")
    print(f"   points per fibre:  median {np.median(n):.0f}, 90% {np.percentile(n, 90):.0f}, max {n.max()};  "
          f"total {n.sum()} "
          f"-> {n.sum()*(4 + 4 + 8 + 4)/1e6:.0f} MB as (fiberId int32, theta, phi float32, weight float64)")
    print(f"   weights (1/%):  rms median {np.median(wrms):.3g}, largest |w| median {np.median(wmax):.3g}, "
          f"max {wmax.max():.3g};  "
          f"the layer at the training points:  rms median {np.median(frms):.3f}%")
    print("   storing positions and weights as float32:  largest error in the layer, median over fibres "
          f"{np.median(err32):.1e}%, "
          f"max {err32.max():.1e}%")
