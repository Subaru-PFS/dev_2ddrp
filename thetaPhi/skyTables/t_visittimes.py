"""Each visit's start time (the first tel_status row, from the opDB), for the sky tables

Saved as OUTDIR/visittimes.npz:  visit, mjd (UTC), hst (hours from midnight HST, negative before midnight).
Visits already in the file are kept;  only new ones are looked up.

Usage: t_visittimes.py OUTDIR TABLE ...      (TABLE e.g. r31iG6all, for OUTDIR/skyab_TABLE.npz)
"""
import os
import sys

import numpy as np
import pandas as pd
from pfs.utils.database.opdb import OpDB

S, TABLES = sys.argv[1], sys.argv[2:]
OUT = f"{S}/visittimes.npz"
old = dict(np.load(OUT)) if os.path.exists(OUT) else {"visit": np.array([], int), "mjd": np.array([]),
                                                      "hst": np.array([])}
want = sorted({int(v) for tag in TABLES
               for v in np.load(f"{S}/skyab_{tag}.npz", allow_pickle=True)["visits"]})
new = sorted(set(want) - set(old["visit"].tolist()))
if new:
    conn = OpDB(host="pfsa-db")
    d = conn.query_dataframe("SELECT pfs_visit_id, MIN(created_at) AS t FROM tel_status WHERE pfs_visit_id = "
                             "ANY(:v) "
                             "GROUP BY pfs_visit_id",
                             params={"v": new}).set_index("pfs_visit_id").reindex(new)
    t = pd.to_datetime(d["t"])
    # the opDB stores local time (HST) without a zone:  UTC = HST + 10 h (checked against the registry,
    # 2026-11-19)
    utc = t.dt.tz_convert("UTC").dt.tz_localize(None) if t.dt.tz is not None else t + pd.Timedelta(hours=10)
    hst = utc - pd.Timedelta(hours=10)
    hours = (hst.dt.hour + hst.dt.minute/60 + hst.dt.second/3600).to_numpy()
    mjd = ((utc - pd.Timestamp("1858-11-17")).dt.total_seconds()/86400).to_numpy()
    visit = np.r_[old["visit"], new]
    order = np.argsort(visit)
    np.savez(OUT, visit=visit[order], mjd=np.r_[old["mjd"], mjd][order],
             hst=np.r_[old["hst"], np.where(hours > 12, hours - 24, hours)][order])
print(f"{len(new)} visits added;  {len(old['visit']) + len(new)} in {OUT}")
