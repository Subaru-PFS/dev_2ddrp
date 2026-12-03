# Line lists

Scripts used to make and check the intensities in obs_pfs's `pfs/lineLists`. The
lists, and how their intensities were measured, are described in that directory's
`README.md`. The tools themselves (`measureLineIntensities.py`,
`compareArcReductions.py`) are in drp_stella.

Set up drp_stella and obs_pfs (with the stack's `setup -k -j -r`) before running
anything here. The defaults are the butler repo `/work/datastore` on the Hilo
cluster and the collections named below.

Build obs_pfs with `scons` before using it with `pipetask` (`reduceArcs.sh`). A
clone or worktree that hasn't been built has no `python/lsst/obs/pfs/version.py`,
and the reduction fails with `ModuleNotFoundError: No module named
'lsst.obs.pfs.version'`.

## PIPE2D-2004: regenerated PFI lists

The PFI lamps' lists (`Ar.txt`, `Kr.txt`, `Ne.txt`, `Xe.txt`, `HgCd.txt`) were
remeasured with per-exposure cosmic-ray rejection (PIPE2D-2003) and without
discarding saturated fibres. Run with drp_stella and obs_pfs on
`tickets/PIPE2D-2004`.

| script | what it does |
|---|---|
| `reduceArcs.sh <collection>` | reduces the five 2026-09-01 PFI arcs (148314, 148317, 148320, 148323, 148326) with `cosmicray:grouping=separate`; the calibration inputs are in `calibInputs.txt`. Made `u/rhl/pfi-arcs-master2`. |
| `regenPfiLists.sh <collection> <dir>` | remeasures the five PFI lists from that reduction |
| `regenScaledLists.sh <dir>` | remeasures the lists whose unmeasured lines are scaled from the PFI lists (`Ar_IIS`, `Kr_IIS`, `Ne_IIS`, `HgCd`), and `HgAr_IIS` |

Both `regen*` scripts end by comparing the new lists with the input ones.

## PIPE2D-2004: arc exposure times

The PFI arcs saturate their brightest lines in the r arm (and HgCd in b). These
scripts estimate exposure times that keep the brightest line at about 0.6 of full
scale.

| script | what it does |
|---|---|
| `satFraction.py` | the brightest lines' peak/saturation in the brightest (99th percentile) fibre, from the fraction of fibres in which each is saturated; the numbers used |
| `satExposure.py` | the same from predicted unsaturated peaks; cruder, but it prints a saturation threshold and the lines saturated in more than 1% of fibres; `satFraction.py` imports from it |
| `arBlueLines.py` | per-fibre S/N of the Ar lines in the b arm, and the exposure time each needs for a median S/N of 25 |

The Python scripts take `--repo`, `--collection` (default
`u/rhl/pfi-arcs-master2`) and `--lists` (default obs_pfs's `pfs/lineLists`), and
print to stdout.
