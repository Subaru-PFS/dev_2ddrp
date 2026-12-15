"""Claude: IIS Kr sweep: effective lamp time (b+n fluxes vs the 80 s pair) and r-arm peak nonlinearity.

Reads iisKrSweep.csv, written by iisKrSweep.py.

Usage: python iisKrSweepLinearity.py > iisKrSweepLinearity.txt
"""
import numpy as np
import pandas as pd

d = pd.read_csv("iisKrSweep.csv")
req = {157540: 5, 157541: 5, 157542: 10, 157543: 10, 157544: 15, 157545: 15,
       157546: 20, 157547: 20, 157548: 40, 157549: 40, 157550: 80, 157551: 80}   # requested lamp time
d["req"] = d.visit.map(req)
keys = ["arm", "spectrograph", "fiberId", "wavelength"]

# 1. lamp time: flux relative to the 80 s pair, unsaturated lines in b and n (never saturated), bright enough
bn = d[d.arm.isin(["b", "n"]) & ~d.sat]
ref = bn[bn.req == 80].groupby(keys).flux.mean().rename("ref")
bn = bn.join(ref, on=keys)
bn = bn[bn.ref > np.nanpercentile(bn.ref, 90)]
rel = bn.groupby("visit").apply(lambda g: np.median(g.flux/g.ref), include_groups=False)
t = pd.DataFrame(dict(rel=rel, req=pd.Series(req), hdr=d.groupby("visit").lampTime.first()))
t["t_eff"] = 80*t.rel   # effective lamp time if the 80 s pair's is 80
print("b+n arms, flux relative to mean of 80 s pair (scaled to 80 s):")
print(t.round(3).to_string())
A = np.vstack([t.req, np.ones(len(t))]).T
c, *_ = np.linalg.lstsq(A, t.rel.values, rcond=None)
print(f"fit rel = {c[0]:.5f} (t_req + {c[1]/c[0]:.2f} s)")
A = np.vstack([t.hdr, np.ones(len(t))]).T
c2, *_ = np.linalg.lstsq(A, t.rel.values, rcond=None)
print(f"fit vs header: rel = {c2[0]:.5f} (t_hdr + {c2[1]/c2[0]:.2f} s)")
print("rms resid req:", round(float(np.std(t.rel - (c[0]*t.req + c[1]))), 4),
      " hdr:", round(float(np.std(t.rel - (c2[0]*t.hdr + c2[1]))), 4))

# 2. r-arm nonlinearity: peak/flux vs peak for the brightest lines, unsaturated
r = d[(d.arm == "r") & ~d.sat & (d.flux > 0)].copy()
r["pf"] = r.peak/r.flux
r = r.join(r[r.req <= 10].groupby(keys).pf.median().rename("pf0"), on=keys).dropna(subset=["pf0"])
r["x"] = r.pf/r.pf0
bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.3]
r["bin"] = pd.cut(r.peak, bins)
print("\nr arm: (peak/flux) relative to its value at 5-10 s, vs peak/saturation (unsaturated boxes):")
print(r[r.req > 10].groupby("bin", observed=True).x.agg(["median", "count"]).round(3).to_string())
print("\nsame, 5-10 s only (should be 1):")
print(r[r.req <= 10].groupby("bin", observed=True).x.agg(["median", "count"]).round(3).to_string())
