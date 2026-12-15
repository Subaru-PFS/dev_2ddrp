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
discarding saturated fibres. `u/rhl/pfi-arcs-master2` was reduced with drp_stella
and obs_pfs master (448d5a12 and e255c284): the reduction uses obs_pfs's line lists,
so reduce with the lists you are replacing, not the regenerated ones. The `regen*`
scripts need drp_stella with this ticket's `measureLineIntensities.py`.

| script | what it does |
|---|---|
| `reduceArcs.sh <collection> [<repo>] [<processes>]` | reduces the five 2026-09-01 PFI arcs (148314, 148317, 148320, 148323, 148326) with `cosmicray:grouping=separate`; the calibration inputs are in `calibInputs.txt`. `u/rhl/pfi-arcs-master2` was made with the same pipeline, overrides and inputs. |
| `regenPfiLists.sh <collection> <dir> [<input dir>]` | remeasures the five PFI lists from that reduction |
| `regenScaledLists.sh <collection> <dir> [<input dir>]` | remeasures the lists whose unmeasured lines are scaled from the PFI lists (`Ar_IIS`, `Kr_IIS`, `Ne_IIS`, `HgCd`), and `HgAr_IIS`; `<input dir>` is a copy of obs_pfs's lists with the regenerated PFI lists copied in |

Both `regen*` scripts stop if a measurement fails, and end by comparing the new
lists with the input ones. The lists on `tickets/PIPE2D-2004` were made with

    regenPfiLists.sh u/rhl/pfi-arcs-master2 pfi master
    cp -r master input && cp pfi/{Ar,Xe,Kr,HgCd,Ne}.txt input/
    regenScaledLists.sh u/rhl/pfi-arcs-master2 scaled input

where `master` holds obs_pfs master's lists; the PFI lists are `pfi/{Ar,Xe,Kr,Ne}.txt`,
and `HgCd.txt` and the IIS lists are in `scaled/` (`HgAr_IIS.txt` wasn't adopted).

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

## PIPE2D-2054: IIS Kr exposure-time sweep

The sweep of 2026-12-02 (opdb group 1411, visits 157540-157551: two exposures
at each IIS Kr lamp-on time of 5, 10, 15, 20, 40 and 80 s) set the IIS Kr times
in ENG_DATA-4 (7 s for r, and for m untested; 80 s for b and n), and measured the lamp-time
offset and the r arm's nonlinearity. Set up drp_stella and obs_pfs first; the
Python scripts read and write in the current directory.

| script | what it does |
|---|---|
| `reduceIisKrSweep.sh <collection> [<repo>] [<processes>]` | reduces the sweep as `reduceArcs.sh` reduces the PFI arcs; the calibration inputs are in `iisKrInputs.txt`. `u/rhl/iis-kr-sweep2` was made this way |
| `iisKrSweep.py [--collection COLL]` | per visit, the brightest-fibre peak of each arm's brightest Kr_IIS line, and the per-line rates; writes `iisKrSweep.csv` |
| `iisKrSweepLinearity.py` | from `iisKrSweep.csv`: the effective lamp time (b and n fluxes against the 80 s pair) and the r arm's peak nonlinearity |
| `krIisPredict.py` | the unsaturated peaks of the saturated Kr r-arm lines in IIS visit 149798 (86 s), from the unsaturated lines scaled by `Kr.txt`; Ar 148141 checks the method |

With obs_pfs master's lists, `iisKrSweep.py` prints the same table as the
original run, and `iisKrSweepLinearity.py`'s effective lamp times agree to
0.01 s (Kr_IIS.txt gained one bright measured line).
