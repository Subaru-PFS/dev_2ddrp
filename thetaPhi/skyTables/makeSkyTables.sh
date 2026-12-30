#!/bin/bash
#  Build one run's r sky tables for the theta/phi calibrations (makeCalibs.sh) from a skyNorms reduction:
#    OUTDIR/skyab_rTAG.npz, quartzref_rTAG.npz          the skyNorms table (t_skyab.py) and its quartz references (t_skybeta.py)
#    OUTDIR/skyab_rTAGall.npz, quartzref_rTAGall.npz    SCIENCE and FLUXSTD fibres too (t_skyaball.py)
#    OUTDIR/skynormfit_rTAG.npz, kernels_rTAG.npz       per-fibre sky-line kernels and the kernel-fitted skyNorms (G6)
#    OUTDIR/skyab_rTAGG6all.npz                         the table with the G6 skyNorms (t_skyvariant.py)
#    OUTDIR/skydecomp_rTAGG6allC.npz, ...allCp2.npz     the telescope-frame decomposition (t_skyCfit.py, t_skyfield.py)
#  and adds the run's visits to OUTDIR/visittimes.npz, quartztimes.npz and skyhorizon.npz.
#  makeCalibs.sh then reads skyab_r{28,30,31...}WAYall.npz and skydecomp_r...WAYallCp2.npz:  link (or copy) each run's
#  G6 tables to the names of the way you choose (see README.md).
#
#  Usage:  makeSkyTables.sh OUTDIR COLLECTION TAG [NPROC]
#     e.g. makeSkyTables.sh /scratch/sky u/rhl/skyNorms-2026-r31-arc2fn-allco 31i 40
#  Environment:
#     SCREEN_PARTS  (required) Arnaud Le Fur's screen-model parts parquet, for the C template in t_skyCfit.py
#     OLDTAG        a previous table set (e.g. 31f) to guard against (check_inputs.py pre/post);  unset: no guards
#     KFILE         an existing kernels file:  one G6 pass with it, instead of fitting the kernels (two passes)
#     LOGDIR        where the logs go (default OUTDIR/logs)
#  Never overwrites:  stops if any table it would write exists.  Set up the stack first (README.md).
set -o pipefail
[ $# -ge 3 ] || { sed -n '2,22p' $0; exit 1; }
S=$(realpath $1); COLL=$2; TAG=$3; NP=${4:-40}
t=r$TAG
LOGDIR=${LOGDIR:-$S/logs}; mkdir -p $LOGDIR
cd "$(dirname "$(realpath "$0")")"
[ -n "$SCREEN_PARTS" ] && [ -e "$SCREEN_PARTS" ] || { echo "set SCREEN_PARTS to the screen-model parts parquet"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
F='warn|^ +[a-zA-Z_]+ = |nanmedian|nanmean|^ +return|true_divide|_ureduce|c \*=|x, y =|^ +np\.|RuntimeWarning|degrees of freedom|DatasetNotFound|^ +k = |^ +norm|^ +Kn|sl\[r\]'
log() { echo "[$(date +%T) HST / $(TZ=America/New_York date +%T) EST] $*"; }
die() { log "STOP:  $*"; exit 1; }

for f in $S/skyab_$t.npz $S/${t}_ronly_visits.txt $S/quartzref_$t.npz $S/skyab_${t}all.npz $S/skynormfit_$t.npz $S/kernels_$t.npz \
         $S/skyab_${t}G6all.npz $S/skydecomp_${t}G6allCp2.npz; do
    [ -e $f ] || [ -L $f ] && die "$f exists;  choose another TAG"
done
log "start on $(hostname -s), NP=$NP, $COLL -> $t"
[ -n "$OLDTAG" ] && { python check_inputs.py pre $S $COLL $OLDTAG || die "quartz pfsMerged guard"; }

# ---- 1. the skyNorms table (thetaphi fitCombo for s, delta)
python -u t_skyab.py $S "skyNorms $t r" $COLL $t > $LOGDIR/${t}_skyab.log 2>&1 || die "t_skyab"
log "$(grep saved $LOGDIR/${t}_skyab.log)"
# the r-only visit lists that t_skybeta.py, t_skynormfit.py and t_skyCfit.py read:  COLL is an r reduction, so every visit
python -c "import numpy as np;v=np.load('$S/skyab_$t.npz')['visits'];[np.savetxt('$S/$t'+s+'_ronly_visits.txt',v,fmt='%d') for s in ('','all','allC')]" \
    || die "ronly lists"

# ---- 2. quartz references (30 s home quartzes) and alpha, beta;  then the visits' and quartz sets' times and horizons
python -u t_skybeta.py $S $t $COLL r 2>&1 | grep -v -i warn > $LOGDIR/${t}_skybeta.log || die "t_skybeta"
ab=$(grep '   all:' $LOGDIR/${t}_skybeta.log | head -1 | sed 's/.*alpha = \([0-9.-]*\).*beta = \([0-9.-]*\).*/\1:\2/')
[ -n "$ab" ] || die "no alpha:beta"
log "alpha:beta $ab"
python t_visittimes.py $S $t > $LOGDIR/${t}_times.log 2>&1 || die "t_visittimes"
python t_quartztimes.py $S $t >> $LOGDIR/${t}_times.log 2>&1 || die "t_quartztimes"
python t_skyhorizonadd.py $S $t >> $LOGDIR/${t}_times.log 2>&1 || die "t_skyhorizonadd"
[ -n "$OLDTAG" ] && { python check_inputs.py post $S $COLL $TAG $OLDTAG || die "visittimes/quartztimes/skyhorizon/fallback guard"; }

# ---- 3. SCIENCE and FLUXSTD fibres (also copies quartzref_$t -> quartzref_${t}all), and the C fit on them
python -u t_skyaball.py $S $t $COLL > $LOGDIR/${t}_skyaball.log 2>&1 || die "t_skyaball"
for x in skyab quartzref; do for suf in allC allCp2; do ln -s ${x}_${t}all.npz $S/${x}_${t}$suf.npz; done; done
python -u t_skyCfit.py $S ${t}all:$ab:r > $LOGDIR/${t}_skyCfit_all.log 2>&1 || die "skyCfit ${t}all"
python -u t_skyfield.py $S 2 ${t}allC > $LOGDIR/${t}_skyfield_all.log 2>&1 || die "skyfield ${t}allC"
log "tables ${t}all done"

# ---- 4. G6:  a pass with free kernels (saved), the run's kernels (t_skykernels.py), a pass with them fixed
if [ -n "$KFILE" ]; then
    KF=$KFILE
else
    env OUTSUFFIX=_p1 python t_skynormfit.py $S $TAG $COLL r 1000 $NP 2>&1 | grep -v -i -E "$F" > $LOGDIR/${t}_skynormfit1.log
    [ -e $S/skynormfit_${t}_p1.npz ] || die "pass 1"
    env INSUFFIX=_p1 python t_skykernels.py $S $TAG r 2>&1 | grep -v -i -E "$F" | grep run
    KF=$S/kernels_$t.npz
fi
[ -e $KF ] || die "no kernels $KF"
env KFILE=$KF python t_skynormfit.py $S $TAG $COLL r 1000 $NP 2>&1 | grep -v -i -E "$F" > $LOGDIR/${t}_skynormfit2.log
[ -e $S/skynormfit_$t.npz ] || die "pass 2"
log "G6 done ($(grep -c '^visit' $LOGDIR/${t}_skynormfit2.log) visits, kernels $KF)"

# ---- 5. the G6 table and its C fit
python t_skyvariant.py $S r $TAG G6 || die "t_skyvariant"
python -u t_skyCfit.py $S ${t}G6all:$ab:r > $LOGDIR/${t}_skyCfit_G6.log 2>&1 || die "skyCfit ${t}G6all"
python -u t_skyfield.py $S 2 ${t}G6allC > $LOGDIR/${t}_skyfield_G6.log 2>&1 || die "skyfield ${t}G6allC"
log "done:  $S/skyab_${t}G6all.npz, $S/skydecomp_${t}G6allCp2.npz"
