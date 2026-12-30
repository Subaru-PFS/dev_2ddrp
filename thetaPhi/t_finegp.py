"""Fine-structure design, validation steps 3 (the kernel) and 4 (held-out prediction):
thetaPhiCalib/design.md

Data:  e for every fibre and visit of Runs 28, 30 and 31 (r, G6;  t_skyposrepeat.py's:  each visit less a
robust order-4 polynomial in (x, y) and spectrograph offsets, less each fibre's run median;  points within
MINBS mm of a black spot dropped;  clipped above CLIP robust sigma, and below CLIPLO, by default not at all),
with the cobra angles;  Runs 28-31 pooled (stable:  validation step 2).
Quartz (variant B):  the Runs 28-30 scan residuals (t_quartzresid.py), less each fibre's median per run,
clipped.

3. The kernel.  The correlation of pairs of a fibre's visits on different nights, binned in (|d theta|, |d
   phi|), is fitted by S [w M32(r1) + (1 - w) M32(r2)],  r_c = sqrt((d theta/lt_c)^2 + (d phi/lp_c)^2), M32(r)
   = (1 + sqrt3 r) exp(-sqrt3 r)  (S the share of var e that repeats in position);  pairs on the same night at
   the same place (|d theta|, |d phi| < 0.5 deg) give D, the extra shared within a night (the drift), and the
   rest is noise N = 1 - S - D.
4. Prediction, leave one night out:  each visit of each fibre predicted from the fibre's points on other
   nights, with a GP using that kernel (times var e), a within-night term D k(.) between training points of
   the same night, and noise N; for speed, each prediction uses its M nearest training points (in the kernel's
   long-scale metric).  Variant B adds the fibre's quartz points as training data:  Cov(sky, quartz) = BETA SQ
   k(.), Cov(quartz, quartz) = SQ k(.) + NQ.
   Scores:  per visit, 1 - var(e - pred)/var(e);  per night, each fibre's nightly offset (median over the
   night's
   visits) less the median of its predictions:  the share of the nightly offsets' variance removed, and of
   their true variance (less the noise of a night's median);  by the distance to the nearest training point
   (in kernel units) and by fibre type (SKY, SCIENCE).

Saves each point's e and predictions as OUTDIR/finegp_pred{PSUF}.npz.  VARIANTS (environment, default AB)
picks the variants; ARM and WAY (default r, G6) the tables (B needs the r quartz residuals).  QAVG=W:  the sky
referred to the quartz reference averaged over the sets within +-W days (as t_combine.py's Q), saved as
finegp_pred{PSUF}_qavg.npz.

Usage: t_finegp.py OUTDIR [NPROC]
"""
import os
import sys
import datetime
import multiprocessing

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
ARM, WAY = os.environ.get("ARM", "r"), os.environ.get("WAY", "G6")    # the arm and skyNorm way of the tables
PSUF = "" if (ARM, WAY) == ("r", "G6") else f"_{ARM}{WAY}"           # finegp_pred{PSUF}.npz
# the night continuum (t_contextract.py) instead of the sky lines (r, SKY fibres, moon down)
CONT = os.environ.get("CONT", "0") == "1"
ALPHA_CONT = 0.954                            # the r continuum's alpha within fibres
if CONT:
    PSUF += "_cont"
# predict from training values all 1:  the GP's response to a constant (g), as finegp_pred{PSUF}_unit.npz
UNIT = os.environ.get("UNIT", "0") == "1"

S_DIR = sys.argv[1]
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 32
src = open(__file__.replace("t_finegp.py", "t_skyposrepeat.py")).read()
exec(src[src.index("def rr("):src.index("def binned(")])          # rr(), lessSmooth()
RUNS = {"Run 28": "28", "Run 30": "30", "Run 31": "31f"}
MINBS, M, BETA = 2.0, 40, 0.6
CLIP = float(os.environ.get("CLIP", "4.0"))           # sky points beyond +CLIP robust sigma dropped ...
# ... and below -CLIPLO:  dust dips are one-sided, so by default none are dropped (2026-12-14;  until then
# CLIPLO = CLIP = 4)
CLIPLO = float(os.environ.get("CLIPLO", "99"))
if (CLIP, CLIPLO) != (4.0, 99.0):
    PSUF = PSUF + f"_clip{CLIP:g}_{CLIPLO:g}"
VARIANTS = os.environ.get("VARIANTS", "AB")       # A:  sky only;  B:  sky + quartz
# W:  refer the sky to the quartz averaged over the sets within +-W days
QAVG = os.environ.get("QAVG")
# NAME:  s refitted (sfit_NAME.npz against sfit_SFIT_BASE.npz, t_phistopsky.py)
SFIT = os.environ.get("SFIT")
SFIT_BASE = os.environ.get("SFIT_BASE", "base")
ALPHA_SFIT = 0.93
SFIT_MASK = os.environ.get("SFIT_MASK")
MASKCUT = float(os.environ.get("MASKCUT", "1.0"))
if SFIT:
    PSUF = PSUF + f"_s{SFIT}"
TB = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 40])
PB = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 40])
SQRT3 = np.sqrt(3)


def wrap(d):
    return np.abs((d + 180) % 360 - 180)


def m32(r):
    return (1 + SQRT3*r)*np.exp(-SQRT3*r)


# ------------------------------------------------------------------ data
pts = {}                        # fiberId -> (theta, phi, night, e, ttype)
for run, tag in RUNS.items():
    a = np.load(f"{S_DIR}/skyab_{ARM}{tag}{WAY}all.npz", allow_pickle=True)
    d = np.load(f"{S_DIR}/skydecomp_{ARM}{tag}{WAY}allCp2.npz")
    assert np.array_equal(a["visits"], d["visits"])
    R, X, Y, spec = 100*d["resid"], a["xs"], a["ys"], a["spec"]
    # s refitted (t_phistopsky.py):  the sky residual moves by -ALPHA_SFIT (s_new - s_base)
    if SFIT:
        sNew, sBase = np.load(f"{S_DIR}/sfit_{SFIT}.npz")[tag], np.load(f"{S_DIR}/sfit_{SFIT_BASE}.npz")[tag]
        R = R - 100*ALPHA_SFIT*(sNew - sBase)
    # the same points for every fit:  drop those where SFIT_MASK's s departs from its base by
    if SFIT_MASK:
        mN, mB = np.load(f"{S_DIR}/sfit_{SFIT_MASK}.npz")[tag], np.load(f"{S_DIR}/sfit_{SFIT_BASE}.npz")[tag]
        # more than MASKCUT (%), less each fibre's run median (extrapolation where s isn't pinned)
        dm = 100*(mN - mB)
        with np.errstate(all="ignore"):
            dm = dm - np.nanmedian(dm, axis=0)
            R = np.where(np.abs(dm) < MASKCUT, R, np.nan)
    # 100 ln(sky/quartz) in the continuum less 100 alpha s (delta is constant in a run:  the run median takes
    # it)
    if CONT:
        c = np.load(f"{S_DIR}/cont_{ARM}{tag}all.npz")
        assert np.array_equal(c["visits"], a["visits"])
        with np.errstate(invalid="ignore"):
            R = np.where((c["moonAlt"] < 0)[:, None], c["cont"] - 100*ALPHA_CONT*a["s"], np.nan)
    # points near a black spot are kept (for the QA product) but not fitted or used
    bsOk = a["bs"] > MINBS
    F = np.array([lessSmooth(R[j], X[j], Y[j], spec, fit=bsOk[j]) for j in range(len(R))])  # noqa: F821
    with np.errstate(all="ignore"):
        E = F - np.nanmedian(np.where(bsOk, F, np.nan), axis=0)
    # + Q - Qbar:  the night's quartz reference replaced by the mean of the sets within +-W days
    if QAVG is not None:
        q = np.load(f"{S_DIR}/quartzref_{ARM}{tag}{WAY}all.npz")
        Rq = np.where(np.isfinite(R) & (a["bs"] > MINBS), 100*(q["reference"] - 1), np.nan)
        Fq = np.array([lessSmooth(Rq[j], X[j], Y[j], spec) for j in range(len(Rq))])  # noqa: F821
        with np.errstate(all="ignore"):
            Fq -= np.nanmedian(Fq, axis=0)
        z = np.load(f"{S_DIR}/quartztimes.npz")
        setDay = dict(zip(z["visit"].tolist(), z["mjd"].tolist()))
        qset = q["quartzNight"].astype(int)
        sets = [s_ for s_ in np.unique(qset) if s_ > 0]
        with np.errstate(all="ignore"):
            setMean = {s_: np.nanmean(Fq[qset == s_], axis=0) for s_ in sets}
        mjd0 = datetime.date(1858, 11, 17).toordinal()
        for j, n in enumerate(d["dayObs"].tolist()):
            day = datetime.date(n//10000, n//100 % 100, n % 100).toordinal() - mjd0 + 1.0
            near = [setMean[s_] for s_ in sets if abs(setDay[s_] - day) <= float(QAVG) + 0.75]
            with np.errstate(all="ignore"):
                E[j] += Fq[j] - (np.nanmean(np.array(near), axis=0) if near else np.nan)
    ok = np.isfinite(E) & np.isfinite(a["thetas"]) & np.isfinite(a["phis"])
    for i, fid in enumerate(a["fiberId"]):
        j = np.where(ok[:, i])[0]
        if len(j):
            pts.setdefault(int(fid), []).append(np.c_[a["thetas"][j, i], a["phis"][j, i], d["dayObs"][j],
                                                      E[j, i], a["ttype"][j, i], a["visits"][j], bsOk[j, i]])
pts = {f: np.concatenate(v) for f, v in pts.items()}
allE = np.concatenate([v[v[:, 6] > 0, 3] for v in pts.values()])
cS = CLIP*rr(allE)  # noqa: F821
cSlo = CLIPLO*rr(allE)  # noqa: F821
# every point, with column 6 = used (not near a black spot, and not clipped);  pts:  the used points of
# the fibres with any point not near a black spot
ptsAll = {f: np.c_[v[:, :6], (v[:, 6] > 0) & (v[:, 3] < cS) & (v[:, 3] > -cSlo)]
          for f, v in pts.items()}
pts = {f: ptsAll[f][ptsAll[f][:, 6] > 0, :6] for f, v in pts.items() if (v[:, 6] > 0).any()}
varE = np.mean(np.concatenate([v[:, 3] for v in pts.values()])**2)
qpts, varQ = {}, np.nan
if "B" in VARIANTS:                       # the quartz scans' residuals (r only:  t_quartzresid.py)
    q = np.load(f"{S_DIR}/quartzresid_r.npz")
    qfid = q["fiberId"][q["fidx"]]
    qrun = np.array([int(r.split()[1]) if r.startswith("Run") else 0 for r in q["run"]])
    qres = q["resid"].astype(float)
    use = qrun >= 28
    qfid, qrun, qres = qfid[use], qrun[use], qres[use]
    qth, qph, qnight = q["theta"][use], q["phi"][use], q["night"][use]
    for f in np.unique(qfid):
        for r in np.unique(qrun[qfid == f]):
            l = (qfid == f) & (qrun == r)  # noqa: E741
            qres[l] -= np.median(qres[l])
    cQ = CLIP*rr(qres)  # noqa: F821
    keep = np.abs(qres) < cQ
    qpts = {}
    for f in np.unique(qfid[keep]):
        l = keep & (qfid == f)  # noqa: E741
        qpts[int(f)] = np.c_[qth[l], qph[l], qres[l]]
    varQ = np.mean(qres[keep]**2)
print(f"sky:  {sum(len(v) for v in pts.values())} points, rms {np.sqrt(varE):.3f}% (clipped at {cS:.2f}%);  "
      "quartz Runs 28-30:  "
      f"{sum(len(v) for v in qpts.values())} points, rms {np.sqrt(varQ):.3f}%", flush=True)

# ------------------------------------------------------------------ 3. the kernel
num = np.zeros((len(TB) - 1, len(PB) - 1))
cnt = np.zeros_like(num)
sdt = np.zeros_like(num)
sdp = np.zeros_like(num)
same = [0.0, 0]
for f, v in pts.items():
    th, ph, dn, e = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    if len(v) < 2:
        continue
    p, qq = np.triu_indices(len(v), 1)
    dt, dp = wrap(th[p] - th[qq]), np.abs(ph[p] - ph[qq])
    near = (dt < TB[-1]) & (dp < PB[-1])
    p, qq, dt, dp = p[near], qq[near], dt[near], dp[near]
    sn = dn[p] == dn[qq]
    m = sn & (dt < 0.5) & (dp < 0.5)
    same[0] += np.sum(e[p[m]]*e[qq[m]])
    same[1] += m.sum()
    o = ~sn
    bt, bp = np.digitize(dt[o], TB) - 1, np.digitize(dp[o], PB) - 1
    np.add.at(num, (bt, bp), e[p[o]]*e[qq[o]])
    np.add.at(cnt, (bt, bp), 1)
    np.add.at(sdt, (bt, bp), dt[o])
    np.add.at(sdp, (bt, bp), dp[o])
C = num/np.maximum(cnt, 1)/varE
mt, mp = sdt/np.maximum(cnt, 1), sdp/np.maximum(cnt, 1)
good = cnt > 200
csame = same[0]/same[1]/varE


def model(p_, dt, dp):
    S_, w, lt1, lp1, lt2, lp2 = p_
    return S_*(w*m32(np.hypot(dt/lt1, dp/lp1)) + (1 - w)*m32(np.hypot(dt/lt2, dp/lp2)))


def resid(p_):
    return (model(p_, mt[good], mp[good]) - C[good])*np.sqrt(cnt[good])


fit = least_squares(resid, [0.45, 0.5, 2, 1, 15, 8], bounds=([0, 0, 0.05, 0.05, 0.5, 0.5], [1, 1, 30, 30, 200,
                                                                                            100]))
S0, W0, LT1, LP1, LT2, LP2 = fit.x
D0 = max(csame - model(fit.x, 0.25, 0.25), 0)
N0 = 1 - S0 - D0
print(f"\n3. Kernel (fraction of var e):  S {S0:.3f} = {W0:.2f} x M32(lt {LT1:.2f} deg, lp {LP1:.2f} deg) + "
      f"{1 - W0:.2f} x M32(lt {LT2:.1f} deg, lp {LP2:.1f} deg);  within-night drift D {D0:.3f} "
      f"(same night, same place {csame:.3f});  noise N {N0:.3f}")
print("   empirical / fitted correlation (rows |d theta|, columns |d phi|, deg):")
print("      " + "".join(f"{f'{PB[b]:g}-{PB[b + 1]:g}':>12s}" for b in range(len(PB) - 1)))
for t in range(len(TB) - 1):
    print(f"   {f'{TB[t]:g}-{TB[t + 1]:g}':>7s} " + "".join(
        f"{C[t, b]:+.2f}/{model(fit.x, mt[t, b], mp[t, b]):+.2f} " if good[t, b] else f"{'':>11s} "
        for b in range(len(PB) - 1)))
# quartz:  the share of var q that repeats (validation step 2:  ~0.46-0.56 after Run 26)
SQ = max(np.median([0.5]), 0)
NQ = 1 - SQ


def kern(t1, p1, t2, p2):
    dt, dp = wrap(t1[..., :, None] - t2[..., None, :]), np.abs(p1[..., :, None] - p2[..., None, :])
    return model((1.0, W0, LT1, LP1, LT2, LP2), dt, dp)


# ------------------------------------------------------------------ 4. prediction
def predictFibre(f):
    v = pts[f]
    th, ph, dn, e, tt = v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4]
    qv = qpts.get(f)
    out = {}
    for variant in VARIANTS:
        pred = np.full(len(v), np.nan)
        dmin = np.full(len(v), np.nan)
        for n in np.unique(dn):
            te = np.where(dn == n)[0]
            tr = np.where(dn != n)[0]
            if not len(tr):
                continue
            # training set:  sky points of other nights (+ quartz points, variant B), in the long-scale metric
            Tth, Tph = th[tr], ph[tr]
            Ty = np.ones(len(tr)) if UNIT else e[tr]
            Tn = dn[tr]
            Tq = np.zeros(len(tr), bool)
            if variant == "B" and qv is not None:
                Tth = np.r_[Tth, qv[:, 0]]
                Tph = np.r_[Tph, qv[:, 1]]
                Ty = np.r_[Ty, qv[:, 2]]
                Tn = np.r_[Tn, np.full(len(qv), -1)]
                Tq = np.r_[Tq, np.ones(len(qv), bool)]
            # near in the fine scale;  theta wrap ignored at the seam
            tree = cKDTree(np.c_[Tth/LT1, Tph/LP1])
            k = min(M, len(Ty))
            dd, nb = tree.query(np.c_[th[te]/LT1, ph[te]/LP1], k=k)
            nb = nb.reshape(len(te), k)
            dmin[te] = np.atleast_2d(dd)[:, 0]
            a_t, a_p = Tth[nb], Tph[nb]                        # (nte, k)
            Kt = kern(a_t, a_p, a_t, a_p)                     # (nte, k, k) correlation
            qq_ = Tq[nb]
            sameN = (Tn[nb][:, :, None] == Tn[nb][:, None, :]) & ~qq_[:, :, None]
            scale = np.where(qq_[:, :, None] & qq_[:, None, :], SQ*varQ,
                             np.where(qq_[:, :, None] | qq_[:, None, :], BETA*SQ*np.sqrt(varQ*varQ), S0*varE))
            K = Kt*scale + sameN*D0*varE*Kt
            K[:, np.arange(k), np.arange(k)] += np.where(qq_, NQ*varQ, N0*varE)
            ks = kern(th[te][:, None], ph[te][:, None], a_t, a_p)[:, 0, :]
            ks = ks*np.where(qq_, BETA*SQ*varQ, S0*varE)
            w = np.linalg.solve(K, ks[..., None])[..., 0]
            pred[te] = np.sum(w*Ty[nb], axis=1)
        out[variant] = (pred, dmin)
    return f, e, dn, tt, out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with multiprocessing.get_context("fork").Pool(NPROC) as pool:
        results = pool.map(predictFibre, list(pts), chunksize=8)
    np.savez(f"{S_DIR}/finegp_pred{PSUF}{'_qavg' if QAVG is not None else ''}{'_unit' if UNIT else ''}.npz",
             fiberId=np.concatenate([np.full(len(pts[f]), f) for f, *_ in results]),
             visit=np.concatenate([pts[f][:, 5] for f, *_ in results]).astype(int),
             night=np.concatenate([dn for _, _, dn, _, _ in results]).astype(int),
             theta=np.concatenate([pts[f][:, 0] for f, *_ in results]),
             phi=np.concatenate([pts[f][:, 1] for f, *_ in results]),
             e=np.concatenate([e for _, e, *_ in results]),
             **{f"pred{v}": np.concatenate([out[v][0] for *_, out in results]) for v in VARIANTS},
             **{f"dmin{v}": np.concatenate([out[v][1] for *_, out in results]) for v in VARIANTS},
             kernel=np.array([S0, W0, LT1, LP1, LT2, LP2, D0, N0, varE]))
    print(f"\n4. Prediction, leave one night out (M = {M} nearest training points;  variant B with the "
          f"quartz, beta {BETA})")
    for variant in VARIANTS:
        E_, P_, D_, T_ = [], [], [], []
        nightE, nightP, nightN2 = [], [], []
        for f, e, dn, tt, out in results:
            pred, dmin = out[variant]
            ok = np.isfinite(pred)
            E_.append(e[ok])
            P_.append(pred[ok])
            D_.append(dmin[ok])
            T_.append(tt[ok])
            for n in np.unique(dn[ok]):
                l = ok & (dn == n)  # noqa: E741
                if l.sum() < 2:
                    continue
                nightE.append(np.median(e[l]))
                nightP.append(np.median(pred[l]))
                nightN2.append((1.2533*rr(e[l] - np.median(e[l])))**2/l.sum()  # noqa: F821
                               if l.sum() >= 3 else np.nan)
        E_, P_, D_, T_ = map(np.concatenate, (E_, P_, D_, T_))
        nightE, nightP = np.array(nightE), np.array(nightP)
        nE = np.mean(nightE**2)
        nR = np.mean((nightE - nightP)**2)
        nN = np.nanmean(nightN2)
        print(f"   {variant} ({'sky only' if variant == 'A' else 'sky + quartz'}):  per visit "
              f"{1 - np.mean((E_ - P_)**2)/np.mean(E_**2):+.1%} of the "
              f"variance removed;  nightly offsets {1 - nR/nE:+.1%} (rms {np.sqrt(nE):.3f} -> "
              f"{np.sqrt(nR):.3f}%), of their true variance "
              f"{(nE - nR)/(nE - nN):+.1%} (true {np.sqrt(max(nE - nN, 0)):.3f}%)")
        for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 1e9)):
            l = (D_ >= lo) & (D_ < hi)  # noqa: E741
            print(f"      nearest training point {lo:g}-{hi:g} (fine-scale units):  {l.mean():5.1%} of "
                  "visits;  per visit "
                  f"{1 - np.mean((E_[l] - P_[l])**2)/np.mean(E_[l]**2):+.1%} removed")
        for name, code in (("SKY", 2), ("SCIENCE", 1)):
            l = T_ == code  # noqa: E741
            if l.sum():
                print(f"      {name}:  {l.sum()} visits;  per visit "
                      f"{1 - np.mean((E_[l] - P_[l])**2)/np.mean(E_[l]**2):+.1%} removed")
