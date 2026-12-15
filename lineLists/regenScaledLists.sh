#!/bin/bash
# Claude: PIPE2D-2004: regenerate the lists whose unmeasured lines are scaled (--previous) from the PFI lists:
# Ar_IIS, Kr_IIS, Ne_IIS, HgAr_IIS and HgCd.  Run it after the regenerated PFI lists are in <input list dir>.
# HgAr_IIS is scaled from HgAr.txt, which PIPE2D-2004 did not change, so it was not updated.
# Set up drp_stella and obs_pfs first; the input lists are obs_pfs's unless <input list dir> is given.
#   regenScaledLists.sh <PFI collection> <output dir> [<input list dir>]
#   e.g. regenScaledLists.sh u/rhl/pfi-arcs-master2 regen-scaled regen-pfi
# <PFI collection> is the reduction of the HgCd arc (148323); the IIS arcs are in u/rhl/iis-arcs.
COLL=${1:?usage: regenScaledLists.sh <PFI collection> <output dir> [<input list dir>]}
OUT=$(realpath -m ${2:?usage: regenScaledLists.sh <PFI collection> <output dir> [<input list dir>]})
LL=${3:-$OBS_PFS_DIR/pfs/lineLists}
mkdir -p $OUT
IIS="--collection u/rhl/iis-arcs --engineering --integratedSN 30"
M=measureLineIntensities.py
declare -A pids
$M $LL/Ar_IIS.txt   $OUT/Ar_IIS.txt   $IIS --visit 148141 --previous $LL/Ar.txt   > $OUT/Ar_IIS.log 2>&1 &
pids[Ar_IIS]=$!
$M $LL/Kr_IIS.txt   $OUT/Kr_IIS.txt   $IIS --visit 149798 --previous $LL/Kr.txt   > $OUT/Kr_IIS.log 2>&1 &
pids[Kr_IIS]=$!
$M $LL/Ne_IIS.txt   $OUT/Ne_IIS.txt   $IIS --visit 149797 --previous $LL/Ne.txt   > $OUT/Ne_IIS.log 2>&1 &
pids[Ne_IIS]=$!
$M $LL/HgAr_IIS.txt $OUT/HgAr_IIS.txt $IIS --visit 148142 --previous $LL/HgAr.txt > $OUT/HgAr_IIS.log 2>&1 &
pids[HgAr_IIS]=$!
# HgCd's faint Ar lines are mostly Hg or Cd flux, so only Ar lines above 1% of the brightest set the scale
$M $LL/HgCd.txt     $OUT/HgCd.txt --collection $COLL --visit 148323 --previous $LL/Ar.txt --minPreviousFrac 0.01 \
    > $OUT/HgCd.log 2>&1 &
pids[HgCd]=$!
failed=0
for el in Ar_IIS Kr_IIS Ne_IIS HgAr_IIS HgCd; do
    if wait ${pids[$el]}; then
        echo "== $el"; grep -E "scaled from|saturated|couldn't be measured" $OUT/$el.log
    else
        echo "== $el: FAILED (exit status $?); see $OUT/$el.log"; failed=1
    fi
done
[ $failed = 0 ] || exit 1
compareArcReductions.py lists $(for el in Ar_IIS Kr_IIS Ne_IIS HgAr_IIS HgCd; do echo $LL/$el.txt=$OUT/$el.txt; done)
