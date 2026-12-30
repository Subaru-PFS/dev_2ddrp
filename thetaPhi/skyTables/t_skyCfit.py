"""Does the sky show INSTRM-2646's sky coupling C?

As t_skydecomp.py, but the telescope-frame model is the gradient (three terms) plus C, Arnaud Le Fur's sky
coupling (fit 2.0, out/iterate/round33/curve20a, column T, at the INSROT 0 dawn 2026-09-16 where (x, y) = (u,
v)), averaged over the bins of the arm (r: > 770 nm, where the r skyNorms get 80% of their weight;  b: all),
smoothed with a polynomial of degree 6, and turned into each visit's PFI frame (u + iv = (x + iy) exp(i
INSROT), as in INSTRM-2646).  Its coefficient k is fitted with the gradient, alpha, beta and the fibre
medians:  k = 1 if the sky shows C as the twilight does.
Fits:  gradient + k C;  gradient + k C + our m=2 (u^2 - v^2, 2uv);  and with C split by azimuthal order into
its m=1, m=2 and m>=3 parts (from a Fourier transform around rings), each with its own coefficient, with and
without our sideways term (the radial part, m=0, is the same at every rotator angle, so each fibre's median
absorbs it)

Saves the residual of the last fit, and its telescope-frame model (tel), as skydecomp_TAGC.npz.

Usage: t_skyCfit.py OUTDIR TAG:ALPHA:BETA:ARM ...
"""
import os
import sys

import numpy as np
import pandas as pd
from pfs.utils.database.opdb import OpDB

S = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skysel import DUST, rr, removeFP, notEdge, selection, rng  # noqa: E402,F401
SKY = 2
h = np.load(f"{S}/skyhorizon.npz")
upInfo = {int(v): u for v, u in zip(h["visits"], h["up"])}
DZ = np.deg2rad(250*np.median(h["up"][:, 1]))
conn = OpDB(host="pfsa-db")
# Arnaud Le Fur's screen-model parts (round33/curve20a/br_all_B1q2kl_parts.parquet)
PARTS = os.environ["SCREEN_PARTS"]
parts = pd.read_parquet(PARTS, columns=["model", "bin", "night", "twilight", "fiberId", "x", "y", "T"])
parts = parts[(parts.model == "B1q2klx") & (parts.night == "2026-09-16")]
DEG = 6


def polyBasis(u, v):
    return np.array([u**i*v**j for i in range(DEG + 1) for j in range(DEG + 1 - i)]).T


def cTemplate(arm):
    """C(u, v) (fraction) for arm, as a polynomial in (u, v)/250 mm"""
    bins = [b for b in parts.bin.unique() if b.startswith(arm)
            and (arm == "b" or float(b.split()[1].split("-")[0]) > 770)]
    p = parts[parts.bin.isin(bins)]
    p = p[p.twilight == p.twilight.iloc[0]]
    g = p.groupby("fiberId")[["x", "y", "T"]].mean()
    u, v, c = g.x.to_numpy()/250, g.y.to_numpy()/250, g["T"].to_numpy()/100
    A = polyBasis(u, v)
    coef, *_ = np.linalg.lstsq(A, c, rcond=None)
    print(f"   C for {arm} from bins {bins}: rms {100*np.std(c):.3f}%, of the smooth fit "
          f"{100*np.std(A @ coef):.3f}%")
    full = lambda uu, vv: polyBasis(uu, vv) @ coef  # noqa: E731
    # C_m(r, theta) = Re(a_m(r) exp(i m theta)), from rings
    rg = np.linspace(0, 1.1, 221)
    th = np.linspace(0, 2*np.pi, 128, endpoint=False)
    ring = full(np.outer(rg, np.cos(th)).ravel(), np.outer(rg, np.sin(th)).ravel()).reshape(len(rg), len(th))
    F = np.fft.rfft(ring, axis=1)/len(th)
    for m in range(1, 4):
        a = 2*np.abs(F[np.argmin(np.abs(rg - 1)), m])
        print(f"      C's m={m} at 250 mm: {100*a:.2f}%"
              + (f" (axis {np.rad2deg(-np.angle(F[np.argmin(np.abs(rg - 1)), m]))/m:+.0f} deg)" if m > 0
                 else ""))

    def part(ms):
        def f(uu, vv):
            r, t = np.hypot(uu, vv), np.arctan2(vv, uu)
            out = np.zeros_like(r)
            for m in ms:
                re = np.interp(r, rg, F[:, m].real)
                im = np.interp(r, rg, F[:, m].imag)
                out += 2*(re*np.cos(m*t) - im*np.sin(m*t))
            return out
        return f
    return full, part([1]), part([2]), part(range(3, F.shape[1]))


def demean(X, d, ok=None):
    """remove each (visit, spectrograph)'s median"""
    X = X.copy()
    for j in range(X.shape[0]):
        for sm in np.unique(d["spec"]):
            sel = np.isfinite(X[j]) & (d["spec"] == sm)
            X[j, sel] = X[j, sel] - np.median(X[j, sel]) if sel.sum() >= 10 else np.nan
    return X


def withinPairs(X, dayObs):
    """each fibre's scatter about its nightly level, unbiased:  the robust rms of (X_i - X_j)/sqrt 2 over all
    pairs of visits on the same night (the residual about a nightly median of a few visits is biased low)"""
    diffs = []
    for n in np.unique(dayObs):
        rows = np.where(dayObs == n)[0]
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                dd = (X[a] - X[b])/np.sqrt(2)
                diffs.append(dd[np.isfinite(dd)])
    return rr(np.concatenate(diffs)) if diffs else np.nan


def decompose(X, d, label, n1):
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
    print(f"   {label:34s}: total {100*rr(X[np.isfinite(X)]):.3f}%;  persistent {100*rr(fm):.3f}%;  "
          f"night-to-night "
          f"{100*rr(nd[np.isfinite(nd)]):.3f}% (noise of a median of {nPer:.0f}: "
          f"~{100*1.25*n1/np.sqrt(nPer):.2f}%);  "
          f"within a night {100*w:.3f}% (beyond noise {100*np.sqrt(max(w**2 - n1**2*(1 - 1/nPer), 0)):.3f}%; "
          f" biased low);  "
          f"within a night from pairs {100*wp:.3f}% (beyond noise {100*np.sqrt(max(wp**2 - n1**2, 0)):.3f}%)")
    return dict(total=rr(X[np.isfinite(X)]), persistent=rr(fm), night=rr(nd[np.isfinite(nd)]), within=w)


for arg in sys.argv[2:]:
    TAG, alpha, beta, ARM = arg.split(":")
    Cfun, C1, C2, C3 = cTemplate(ARM)
    alpha, beta = float(alpha), float(beta)
    d = np.load(f"{S}/skyab_{TAG}.npz")
    q = np.load(f"{S}/quartzref_{TAG}.npz")
    rOnly = np.isin(d["visits"], np.loadtxt(f"{S}/{TAG}_ronly_visits.txt", dtype=int))
    twilight = np.char.startswith(d["designName"].astype(str), "sky_field")
    nV, nF = d["vals"].shape
    tel = conn.query_dataframe("SELECT pfs_visit_id, AVG(altitude) AS alt FROM tel_status WHERE pfs_visit_id "
                               "= ANY(:v) "
                               "GROUP BY pfs_visit_id",
                               params={"v": [int(v) for v in d["visits"]]}
                               ).set_index("pfs_visit_id").reindex(d["visits"])
    alt = tel.alt.to_numpy(float)
    hasUp = np.array([int(v) in upInfo for v in d["visits"]])
    use = (selection(d) & (d["ttype"] == SKY) & ~d["isHomeVisit"][:, None] & rOnly[:, None]
           & ~twilight[:, None]
           & np.isfinite(q["reference"]) & np.isfinite(d["delta"]) & (d["runs"] != "")[:, None]
           & hasUp[:, None]
           & np.isfinite(alt)[:, None] & np.isfinite(d["insrot"])[:, None])
    Y = np.where(use, (1 + d["vals"])/q["reference"] - 1, np.nan)
    # telescope-frame terms:  down (constant), down*tan(z)*DZ, side;  per unit gradient at 250 mm;  u^2 - v^2,
    # 2uv
    T = np.full((9, nV, nF), np.nan)
    for j in np.where(use.any(axis=1))[0]:
        upA, _, _, azA = upInfo[int(d["visits"][j])]
        x, y = d["xs"][j]/250, d["ys"][j]/250
        down = -(x*np.cos(np.deg2rad(upA)) + y*np.sin(np.deg2rad(upA)))
        side = x*np.cos(np.deg2rad(azA)) + y*np.sin(np.deg2rad(azA))
        T[0, j], T[1, j], T[2, j] = down, down*np.tan(np.deg2rad(90 - alt[j]))*DZ, side
        w = (x + 1j*y)*np.exp(1j*np.deg2rad(d["insrot"][j]))
        T[3, j], T[4, j] = np.real(w**2), np.imag(w**2)
        ok = np.isfinite(w)
        T[5, j, ok] = Cfun(np.real(w[ok]), np.imag(w[ok]))
        for k, f in ((6, C1), (7, C2), (8, C3)):
            T[k, j, ok] = f(np.real(w[ok]), np.imag(w[ok]))
    T = np.where(use[None], T, np.nan)
    Yd = demean(Y, d)
    Td = np.array([demean(t, d) for t in T])
    Sd = demean(np.where(use, d["s"], np.nan), d)
    Dd = demean(np.where(use, -d["delta"], np.nan), d)
    clip = np.isfinite(Yd)
    # noise from consecutive same-design visits
    pairs = [(j, j + 1) for j in range(nV - 1) if d["design"][j] == d["design"][j + 1] and d["dayObs"][j]
             == d["dayObs"][j + 1]
             and use[j].any() and use[j + 1].any()]
    n1 = rr(np.concatenate([(Yd[a] - Yd[b])[np.isfinite(Yd[a] - Yd[b])] for a, b in pairs]))/np.sqrt(2)
    print(f"\n{TAG}: {use.any(axis=1).sum()} science visits;  noise per visit {100*n1:.3f}% ({len(pairs)} "
          f"pairs);  250 mm = {np.rad2deg(DZ):.3f} deg")

    def jointFit(terms, label):
        Tsel = [Td[i] for i in terms]
        fib = np.zeros(nF)
        clip = np.isfinite(Yd)
        for it in range(6):
            Z = Yd - fib
            ok = clip & np.isfinite(Z) & np.all(np.isfinite(Tsel), axis=0) & np.isfinite(Sd) & np.isfinite(Dd)
            A = np.c_[Sd[ok], Dd[ok], *(t[ok] for t in Tsel)]
            p, *_ = np.linalg.lstsq(A, Z[ok], rcond=None)
            M = p[0]*Sd + p[1]*Dd + sum(p[2 + i]*t for i, t in enumerate(Tsel))
            with np.errstate(all="ignore"):
                fib = np.nan_to_num(np.nanmedian(np.where(ok, Yd - M, np.nan), axis=0))
            r_ = Yd - M - fib
            clip = np.isfinite(r_) & (np.abs(r_) < 5*rr(r_[np.isfinite(r_)]))
        names = {0: "down", 1: "down*tan z", 2: "side", 3: "u2-v2", 4: "2uv", 5: "k(C)", 6: "k(C m=1)",
                 7: "k(C m=2)", 8: "k(C m>=3)"}
        print(f"   {label}: alpha {p[0]:.3f}, beta {p[1]:.3f};  "
              + ", ".join(f"{names[t]} {p[2 + i]:+.3f}" for i, t in enumerate(terms)))
        if 3 in terms:
            m2 = p[2 + terms.index(3)] + 1j*p[2 + terms.index(4)]
            print(f"      our m=2 {100*abs(m2):.2f}% at {np.rad2deg(np.angle(m2))/2:+.0f} deg")
        G = sum(p[2 + i]*t for i, t in enumerate(Tsel))
        return np.where(clip, Yd - (p[0]*Sd + p[1]*Dd) - G, np.nan), G
    noise = n1
    out = {}
    for terms, label in (((0, 1, 2), "gradient"), ((0, 1, 2, 3, 4), "gradient + our m=2"),
                         ((0, 1, 2, 5), "gradient + k C"),
                         ((0, 1, 2, 5, 3, 4), "gradient + k C + our m=2"),
                         ((0, 1, 2, 6, 7, 8), "gradient + C by order"),
                         ((0, 1, 6, 7, 8), "down only + C by order"),
                         ((0, 1, 6, 7, 8, 3, 4), "down only + C by order + our m=2")):
        X, G = jointFit(list(terms), label)
        out[label] = decompose(X, d, label, noise)
    # the last fit's residual (down only + C by order + our m=2), for t_skyfield.py and the drift tests
    np.savez(f"{S}/skydecomp_{TAG}C.npz", resid=X, tel=G, n1=n1, visits=d["visits"], fiberId=d["fiberId"],
             dayObs=d["dayObs"])
