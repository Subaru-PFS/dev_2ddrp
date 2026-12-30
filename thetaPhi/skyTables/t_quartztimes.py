"""When each quartz reference set was taken (its first visit's pfs_visit.issued_at, from the opDB)

The sets are the nonzero quartzNight entries (a set's first quartz visit) of OUTDIR/quartzref_TABLE.npz, written by
t_skybeta.py.  Saved as OUTDIR/quartztimes.npz:  visit, mjd (UTC);  sets already in the file are kept.  t_finegp.py
reads it.  (In the analysis this file was a by-product of t_quartztime.py.)

Usage: t_quartztimes.py OUTDIR TABLE ...      (TABLE e.g. r31iG6all)
"""
import os
import sys

import numpy as np
import pandas as pd
from pfs.utils.database.opdb import OpDB

S, TABLES = sys.argv[1], sys.argv[2:]
OUT = f"{S}/quartztimes.npz"
old = dict(np.load(OUT)) if os.path.exists(OUT) else {"visit": np.array([], int), "mjd": np.array([])}
sets = set()
for tag in TABLES:
    sets |= set(np.load(f"{S}/quartzref_{tag}.npz")["quartzNight"].astype(int).ravel().tolist())
new = sorted(sets - {0} - set(old["visit"].tolist()))
if new:
    conn = OpDB(host="pfsa-db")
    df = conn.query_dataframe("SELECT pfs_visit_id, issued_at FROM pfs_visit WHERE pfs_visit_id = ANY(:v)",
                              params={"v": new}).set_index("pfs_visit_id").reindex(new)
    t = pd.to_datetime(df["issued_at"])
    # the opDB stores local time (HST) without a zone:  UTC = HST + 10 h
    t = t.dt.tz_convert("UTC").dt.tz_localize(None) if t.dt.tz is not None else t + pd.Timedelta(hours=10)
    mjd = ((t - pd.Timestamp("1858-11-17")).dt.total_seconds()/86400).to_numpy()
    visit = np.r_[old["visit"], new]
    order = np.argsort(visit)
    np.savez(OUT, visit=visit[order], mjd=np.r_[old["mjd"], mjd][order])
print(f"{len(new)} quartz sets added;  {len(old['visit']) + len(new)} in {OUT}")
