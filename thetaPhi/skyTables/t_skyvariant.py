"""Rebuild a run's sky tables with each fibre's skyNorm measured another way (t_skynormfit.py), for the full
chain

skyab_ARMTAGall.npz's values (skyNorm - 1) are replaced, visit by visit and fibre by fibre where both exist,
by WAY's scale from skynormfit_ARMTAG.npz;  everything else (selection, positions, delta, s, telemetry) is
kept.  Saved as skyab_ARMTAGWAYall.npz, with links for its quartz reference and r-only visit lists, so that
t_skyCfit.py and t_skyfield.py run on it unchanged (TAG ARMTAGWAYall).

Usage: t_skyvariant.py OUTDIR ARM TAG WAY ...   (TAG e.g. 2930, 28, 30, 31f)
"""
import os
import sys

import numpy as np

S, ARM, TAG, WAYS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
ab = dict(np.load(f"{S}/skyab_{ARM}{TAG}all.npz"))
z = np.load(f"{S}/skynormfit_{ARM}{TAG}.npz")
assert np.array_equal(z["fiberId"], ab["fiberId"])
rows = np.array([np.where(ab["visits"] == v)[0][0] for v in z["visits"]])
for w in WAYS:
    vals = ab["vals"].copy()
    new = z[w] - 1
    sub = vals[rows]
    ok = np.isfinite(sub) & np.isfinite(new)
    sub[ok] = new[ok]
    sub[~np.isfinite(new)] = np.nan
    vals[rows] = sub
    tag = f"{ARM}{TAG}{w}all"
    np.savez(f"{S}/skyab_{tag}.npz", **{**ab, "vals": vals})
    for src, dst in ((f"quartzref_{ARM}{TAG}all.npz", f"quartzref_{tag}.npz"),
                     (f"{ARM}{TAG}all_ronly_visits.txt", f"{tag}_ronly_visits.txt"),
                     (f"{ARM}{TAG}all_ronly_visits.txt", f"{tag}C_ronly_visits.txt")):
        if os.path.lexists(f"{S}/{dst}"):
            os.remove(f"{S}/{dst}")
        os.symlink(f"{S}/{src}", f"{S}/{dst}")
    for x in ("skyab", "quartzref"):
        dst = f"{S}/{x}_{tag}C.npz"
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(f"{S}/{x}_{tag}.npz", dst)
    print(f"{tag}: {ok.sum()} values replaced in {len(rows)} visits")
