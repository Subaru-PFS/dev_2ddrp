"""Guards for makeSkyTables.sh (read-only):  stop before a step would need to rewrite a shared cache

Usage:
  check_inputs.py pre  S COLL OLDTAG            the new collection's quartz pfsMerged/pfsArm against the old
                                                Run 31 references
  check_inputs.py post S COLL NEWTAG OLDTAG     after t_skybeta.py:  the new visits and quartz sets are in
                                                visittimes.npz, quartztimes.npz and skyhorizon.npz, and each
                                                reference's first quartz visit was read from COLL (not from
                                                thetaphi's fallback collections)
Exit status 1 if a guard fails.
"""
import os
import sys

import numpy as np

mode, S, COLL = sys.argv[1:4]
ok = True
if mode == "pre":
    from lsst.daf.butler import Butler
    old = np.load(f"{S}/quartzref_r{sys.argv[4]}all.npz")
    sets = sorted(set(old["quartzNight"].tolist()) - {0})
    B = Butler(os.environ.get("THETAPHI_REPO", "/work/datastore"), collections=[COLL])
    for dt in ("pfsArm", "pfsMerged"):
        vis = {r.dataId["visit"] for r in B.query_datasets(dt, where="instrument='PFS'", explain=False)}
        print(f"{COLL}:  {dt} for {len(vis)} visits;  old Run 31 quartz sets (first visit) present:  "
              f"{len(set(sets) & vis)}/{len(sets)};  missing {sorted(set(sets) - vis)}")
        if dt == "pfsMerged" and not set(sets) & vis:
            print("NO quartz pfsMerged in the new collection:  t_skybeta.py (getQuartzReference) would read "
                  "the old ones")
            ok = False
else:
    NEWTAG, OLDTAG = sys.argv[4:6]
    a = np.load(f"{S}/skyab_r{NEWTAG}.npz")
    q = np.load(f"{S}/quartzref_r{NEWTAG}.npz")
    vt = set(np.load(f"{S}/visittimes.npz")["visit"].tolist())
    qt = set(np.load(f"{S}/quartztimes.npz")["visit"].tolist())
    hz = set(np.load(f"{S}/skyhorizon.npz")["visits"].astype(int).tolist())
    vis = set(a["visits"].tolist())
    sky = {int(v) for v, h, n in zip(a["visits"], a["isHomeVisit"], a["designName"].astype(str))
           if not h and not n.startswith("sky_field")}
    sets = set(q["quartzNight"].tolist()) - {0}
    for name, need, have in (("visittimes.npz", vis, vt), ("skyhorizon.npz", sky, hz),
                             ("quartztimes.npz", sets, qt)):
        miss = sorted(need - have)
        print(f"{name}:  {len(need) - len(miss)}/{len(need)} present"
              + (f";  MISSING {miss[:20]}" if miss else ""))
        ok &= not miss
    print(f"new references:  {np.sum(q['nQuartz'] > 0)}/{len(q['nQuartz'])} visits have one;  sets "
          f"{sorted(sets)}")
    from lsst.daf.butler import Butler
    B = Butler(os.environ.get("THETAPHI_REPO", "/work/datastore"), collections=[COLL])
    have = {r.dataId["visit"] for r in B.query_datasets("pfsMerged", where="instrument='PFS'", explain=False)}
    foreign = sorted(sets - have)
    if foreign:
        print(f"quartz sets whose first visit has no pfsMerged in {COLL} (read from a fallback collection):  "
              f"{foreign}")
        ok = False
sys.exit(0 if ok else 1)
