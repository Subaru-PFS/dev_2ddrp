#!/bin/bash
# Claude: PIPE2D-2004: regenerate the intensities of the PFI lamps' line lists (Ar, Xe, Kr, HgCd, Ne) from a
# reduction made with reduceArcs.sh.  The commands are those in the obs_pfs lineLists README.
# Set up drp_stella and obs_pfs first; the input lists are obs_pfs's unless <input list dir> is given.
#   regenPfiLists.sh <collection> <output dir> [<input list dir>]
#   e.g. regenPfiLists.sh u/rhl/pfi-arcs-master2 regen-pfi
COLL=${1:?usage: regenPfiLists.sh <collection> <output dir> [<input list dir>]}
OUT=$(realpath -m ${2:?usage: regenPfiLists.sh <collection> <output dir> [<input list dir>]})
LL=${3:-$OBS_PFS_DIR/pfs/lineLists}
mkdir -p $OUT
declare -A pids
for spec in "Ar 148314" "Xe 148317" "Kr 148320" "HgCd 148323" "Ne 148326"; do
    set -- $spec
    P=""; [ $1 = HgCd ] && P="--previous $LL/Ar.txt --minPreviousFrac 0.01"
    measureLineIntensities.py $LL/$1.txt $OUT/$1.txt --collection $COLL --visit $2 $P > $OUT/$1.log 2>&1 &
    pids[$1]=$!
done
failed=0
for el in Ar Xe Kr HgCd Ne; do
    if wait ${pids[$el]}; then
        echo "== $el: $(grep -E "^visit" $OUT/$el.log)"
    else
        echo "== $el: FAILED (exit status $?); see $OUT/$el.log"; failed=1
    fi
done
[ $failed = 0 ] || exit 1
compareArcReductions.py lists $(for el in Ar Xe Kr HgCd Ne; do echo $LL/$el.txt=$OUT/$el.txt; done)
