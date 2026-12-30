"""gamma's plane:  is the sky:quartz gradient fixed in the PFI, on the sky (rotator), or towards the horizon?

Per science visit, the SKY fibres' Y = (1 + skyNorm)/quartzRef - 1 (%) are fitted with a constant per
spectrograph + a*s + b*delta + gx*x + gy*y (x, y in units of 100 mm), 4-sigma clipped;  then the per-visit
gradients are compared with a vector fixed in the PFI, one fixed on the sky (rotating with +-INSROT), and
terms towards the horizon.

On 2026-12-27 (tables r28G6all, r30G6all, r31fG6all;  1317 visits) this gave 1.18%/100 mm at PA 56 deg, fixed
in the PFI.  Needs OUTDIR/skyab_TABLE.npz, quartzref_TABLE.npz and skyhorizon.npz (t_skyhorizonadd.py).

Usage: t_gammaplane.py OUTDIR TABLE ... [--out FILE.npz]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skysel import selection  # noqa: E402

args = sys.argv[1:]
OUT = None
if "--out" in args:
    i = args.index("--out")
    OUT = args[i + 1]
    del args[i:i + 2]
S, TABLES = args[0], args[1:]
h = np.load(f"{S}/skyhorizon.npz", allow_pickle=True)
up = {int(v): u for v, u in zip(h["visits"], h["up"])}
rows = []
for tag in TABLES:
    d = np.load(f"{S}/skyab_{tag}.npz", allow_pickle=True)
    q = np.load(f"{S}/quartzref_{tag}.npz")
    twi = np.char.startswith(d["designName"].astype(str), "sky_field")
    use = (selection(d) & (d["ttype0"] == 2) & ~d["isHomeVisit"][:, None] & ~twi[:, None]
           & np.isfinite(q["reference"]) & np.isfinite(d["delta"]) & (d["bs"] > 2))
    for j, v in enumerate(d["visits"].tolist()):
        sel = use[j]
        if sel.sum() < 150 or int(v) not in up or not np.isfinite(d["insrot"][j]):
            continue
        Y = 100*((1 + d["vals"][j, sel])/q["reference"][j, sel] - 1)
        x, y, sm = d["xs"][j, sel]/100, d["ys"][j, sel]/100, d["spec"][sel]
        A = np.c_[np.array([(sm == s_).astype(float)
                            for s_ in (1, 2, 3, 4)]).T, 100*d["s"][j, sel], 100*d["delta"][j, sel], x, y]
        A = A[:, np.any(A != 0, axis=0)]
        keep = np.ones(sel.sum(), bool)
        for _ in range(4):
            c = np.linalg.lstsq(A[keep], Y[keep], rcond=None)[0]
            r = Y - A @ c
            keep = np.abs(r) < 4*1.4826*np.median(np.abs(r[keep] - np.median(r[keep])))
        cov = np.linalg.inv(A[keep].T @ A[keep])*np.var(r[keep])
        u = up[int(v)]
        rows.append((tag, int(v), int(d["dayObs"][j]), float(d["insrot"][j]), c[-2], c[-1],
                     np.sqrt(cov[-2, -2]), u[0], u[2], u[3]))
tag, vis, day, rot, gx, gy, ge, upA, alt, azA = map(np.array, zip(*rows))
G = np.c_[gx, gy]
print(f"{len(vis)} visits (tables {', '.join(sorted(set(tag.tolist())))}), INSROT {rot.min():.0f} to "
      f"{rot.max():.0f} deg;  gradient error per visit ~{np.median(ge):.3f} %/100 mm")
m = G.mean(0)
print(f"mean gradient {np.hypot(*m):.2f} %/100 mm towards PA {np.rad2deg(np.arctan2(m[1], m[0])):.0f} deg "
      f"(PFI frame, from +x to +y)")


def explain(lab, pred):
    res = G - pred
    print(f"   {lab:44s} rms of the per-visit gradient about the model "
          f"{np.sqrt(np.mean(np.sum(res**2, 1))):.3f} %/100 mm")


explain("fixed in PFI (one vector)", m)
for run in sorted(set(tag)):
    sel = tag == run
    mm = G[sel].mean(0)
    print(f"   run {run}: mean {np.hypot(*mm):.2f} %/100 mm, PA {np.rad2deg(np.arctan2(mm[1], mm[0])):.0f} "
          f"deg;  INSROT {rot[sel].min():.0f}..{rot[sel].max():.0f}")
for sgn in (1, -1):                                   # fixed on the sky:  G = R(sgn*insrot) Gs
    th = np.deg2rad(sgn*rot)
    Rt = np.stack([np.c_[np.cos(th), -np.sin(th)], np.c_[np.sin(th), np.cos(th)]], 1)    # (n, 2, 2)
    Gs = np.mean(np.einsum("nji,nj->ni", Rt, G), 0)
    explain(f"fixed on the sky, rotating with {'+' if sgn > 0 else '-'}INSROT",
            np.einsum("nij,j->ni", Rt, Gs))
uu = np.c_[np.cos(np.deg2rad(upA)), np.sin(np.deg2rad(upA))]
aa = np.c_[np.cos(np.deg2rad(azA)), np.sin(np.deg2rad(azA))]
tz = 1/np.tan(np.deg2rad(alt))
for lab, cols in (("PFI vector + k*up", [uu]),
                  ("PFI vector + (k1 + k2 tan z)*up + k3*side", [uu, uu*tz[:, None], aa])):
    X = np.zeros((2*len(G), 2 + len(cols)))
    X[0::2, 0] = 1
    X[1::2, 1] = 1
    for k, cc in enumerate(cols):
        X[0::2, 2 + k] = cc[:, 0]
        X[1::2, 2 + k] = cc[:, 1]
    c = np.linalg.lstsq(X, G.ravel(), rcond=None)[0]
    explain(lab, (X @ c).reshape(-1, 2))
    print(f"      PFI vector {np.hypot(c[0], c[1]):.2f} %/100 mm at PA "
          f"{np.rad2deg(np.arctan2(c[1], c[0])):.0f} deg;  terms " + ", ".join(f"{x:+.2f}" for x in c[2:]))
if OUT:
    np.savez(OUT, tag=tag, visit=vis, day=day, insrot=rot, gx=gx, gy=gy, ge=ge, upA=upA, alt=alt, azA=azA)
