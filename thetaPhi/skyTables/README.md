# Sky tables for the θ/φ calibrations

The scripts that turn a skyNorms reduction into the per-run r sky tables read by `../makeCalibs.sh`:
`skyab_r<run><way>all.npz` (every fibre's sky:quartz level, with its position, s, δ and telemetry) and
`skydecomp_r<run><way>allCp2.npz` (that level less the telescope-frame terms). Also the γ-plane fit.
These are the steps of the analysis chain we would rerun at the end of the campaign; the exploratory
scripts that chose them are not here (see the throughput report, `thetaPhiReport`).

Set up `pfs_pipe2d`, then drp_stella with `FitKernelSkyModelTask` (`fitKernelSky.py`) for the kernel
fit, i.e. branch `tickets/kernelsky-proto` (not yet pushed; its uncommitted `initialRejThreshold`
(default 30σ) was used for the Run 31 `31i` tables). `t_skyab.py` and `t_skybeta.py` import the
`thetaphi` package from `..`. `THETAPHI_REPO` selects the butler repo (default `/work/datastore`), as
for the rest of `thetaPhi/`. Every script takes the output directory (`OUTDIR`, where all the tables
live) as its first argument.

```
export SCREEN_PARTS=.../screenModel/out/iterate/round33/curve20a/br_all_B1q2kl_parts.parquet
./makeSkyTables.sh OUTDIR u/rhl/skyNorms-2026-r31-arc2fn-allco 31i 40
```

| script | what it does |
|---|---|
| `makeSkyTables.sh OUTDIR COLL TAG [NPROC]` | runs everything below for one run, writing tables `r<TAG>*`; refuses to overwrite. `OLDTAG` adds `check_inputs.py`'s guards, `KFILE` reuses a kernels file |
| `t_skyab.py OUTDIR TITLE COLL r<TAG>` | the skyNorms of every SKY fibre and visit in `COLL`, with positions, s and δ from `thetaphi`'s `fitCombo` → `skyab_r<TAG>.npz` |
| `t_skybeta.py OUTDIR r<TAG> COLL [ARM]` | each visit's quartz reference (the night's 30 s home quartzes) → `quartzref_r<TAG>.npz`; prints α, β |
| `t_skyaball.py OUTDIR r<TAG> COLL` | adds SCIENCE and FLUXSTD fibres → `skyab_r<TAG>all.npz`, `quartzref_r<TAG>all.npz` |
| `t_skynormfit.py OUTDIR TAG COLL ARM ...` | per-fibre sky-line kernels and skyNorms measured with them (way G6) → `skynormfit_r<TAG>.npz` |
| `t_skykernels.py OUTDIR TAG ARM` | the run's kernel per fibre from the first pass → `kernels_r<TAG>.npz` |
| `t_skyvariant.py OUTDIR ARM TAG G6` | the table with the G6 skyNorms → `skyab_r<TAG>G6all.npz` |
| `t_skyCfit.py OUTDIR TABLE:α:β:ARM` | telescope-frame gradient + Arnaud Le Fur's sky coupling C (`SCREEN_PARTS`) → `skydecomp_TABLEC.npz` |
| `t_skyfield.py OUTDIR 2 TABLEC` | removes the field pattern to order 2 → `skydecomp_TABLECp2.npz` |
| `t_visittimes.py`, `t_quartztimes.py`, `t_skyhorizonadd.py` `OUTDIR TABLE ...` | add the visits' start times, the quartz sets' times and each visit's horizon direction to `visittimes.npz`, `quartztimes.npz`, `skyhorizon.npz` |
| `check_inputs.py pre\|post ...` | guards against rewriting a shared cache (used by `makeSkyTables.sh` with `OLDTAG`) |
| `skysel.py` | the SKY-fibre selection (`selection`, `notEdge`, dust fibres) shared by the scripts |
| `t_gammaplane.py OUTDIR TABLE ... [--out F]` | γ's plane: per-visit sky:quartz gradients against a vector fixed in the PFI, on the sky or towards the horizon |

`makeCalibs.sh` reads the tables under one way name (`WAY`, e.g. `G6j`) for Runs 28, 30 and 31
(`skyab_r{28,30,31f}<WAY>all.npz`, `skydecomp_r{28,30,31f}<WAY>allCp2.npz`, and the matching
`quartzref_*`): link each run's `G6` tables to those names. The 2026-12-15 calibrations used Run 28's
`G6`, Run 30's `r30i` and Run 31's `r31i` tables.

`t_skynormfit.py`'s closing comparison against the stored skyNorms needs analysis scripts that are not
here; it runs only with `NECOMPARE=1`. The options `KFAM` (per-family kernels, `famap.py`), `XFILE`
(crosstalk, `crosstalk.py`) and `SHIFTDEG` (arc shifts, `arcshift_<arm>30.npz`) of `t_skynormfit.py` were
experiments, not used for the tables, and their inputs are not here either.

On 2026-12-27 `t_gammaplane.py OUTDIR r28G6all r30G6all r31fG6all` gave 1317 visits and
1.18%/100 mm at PA 56° in the PFI frame (rms of the per-visit gradients 0.59%/100 mm about it,
1.21 and 1.30 for a vector fixed on the sky).
