"""Add visits to OUTDIR/skyhorizon.npz:  each visit's direction of increasing altitude in the PFI frame:  a
plane fitted to the fibres' altitudes at mid-exposure

Creates the file if it does not exist;  adds the non-home, non-twilight visits of
skyab_TAG.npz for each TAG (e.g. Runs 26, 28 and 31), merged into the existing file (its visits kept).

Usage: t_skyhorizonadd.py OUTDIR TAG ...
"""
import os
import sys

import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from lsst.daf.butler import Butler

S, TAGS = sys.argv[1], sys.argv[2:]
subaru = EarthLocation.of_site("Subaru")
up = {}
if os.path.exists(f"{S}/skyhorizon.npz"):
    h = np.load(f"{S}/skyhorizon.npz")
    up = {int(v): tuple(x) for v, x in zip(h["visits"], h["up"])}
todo = set()
for t in TAGS:
    d = np.load(f"{S}/skyab_{t}.npz")
    twilight = np.char.startswith(d["designName"].astype(str), "sky_field")
    todo |= {int(v) for v, home, tw in zip(d["visits"], d["isHomeVisit"], twilight) if not home and not tw}
todo = sorted(todo - set(up))
B = Butler(os.environ.get("THETAPHI_REPO", "/work/datastore"), collections=["PFS/raw/pfsConfig"])
recs = {r.id: r
        for r in B.registry.queryDimensionRecords("visit",
                                                  where=f"instrument='PFS' and visit in "
                                                        f"({','.join(map(str, todo))})")}
for i, v in enumerate(todo):
    pfc = B.get("pfsConfig", instrument="PFS", visit=v)
    ts = recs[v].timespan
    t = Time(ts.begin.mjd + 0.5*(ts.end.mjd - ts.begin.mjd), format="mjd", scale="tai")
    ok = np.isfinite(pfc.ra) & np.isfinite(pfc.dec) & np.all(np.isfinite(pfc.pfiCenter), axis=1)
    aa = SkyCoord(pfc.ra[ok]*u.deg, pfc.dec[ok]*u.deg).transform_to(AltAz(obstime=t, location=subaru))
    x, y = pfc.pfiCenter[ok].T
    A = np.c_[np.ones(ok.sum()), x, y]
    c, *_ = np.linalg.lstsq(A, aa.alt.deg, rcond=None)
    daz = ((aa.az.deg - np.median(aa.az.deg) + 180) % 360 - 180)*np.cos(aa.alt.rad)
    ca, *_ = np.linalg.lstsq(A, daz, rcond=None)
    up[v] = (np.rad2deg(np.arctan2(c[2], c[1])), np.hypot(c[1], c[2]), c[0],
             np.rad2deg(np.arctan2(ca[2], ca[1])))
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{len(todo)}", flush=True)
visits = sorted(up)
np.savez(f"{S}/skyhorizon.npz", visits=np.array(visits), up=np.array([up[v] for v in visits]))
print(f"added {len(todo)} visits;  {len(visits)} in all")
