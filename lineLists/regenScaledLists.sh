#!/bin/bash
# Claude: PIPE2D-2004: regenerate the lists whose unmeasured lines are scaled (--previous) from the PFI lists:
# Ar_IIS, Kr_IIS, Ne_IIS, HgAr_IIS and HgCd.  Run it after the regenerated PFI lists are in <input list dir>.
# HgAr_IIS is scaled from HgAr.txt, which PIPE2D-2004 did not change, so it was not updated.
# Set up drp_stella and obs_pfs first; the input lists are obs_pfs's unless <input list dir> is given.
#   regenScaledLists.sh <output dir> [<input list dir>]
#   e.g. regenScaledLists.sh regen-scaled
OUT=$(realpath -m ${1:?usage: regenScaledLists.sh <output dir> [<input list dir>]})
LL=${2:-$OBS_PFS_DIR/pfs/lineLists}
mkdir -p $OUT
IIS="--collection u/rhl/iis-arcs --engineering --integratedSN 30"
M=measureLineIntensities.py
$M $LL/Ar_IIS.txt   $OUT/Ar_IIS.txt   $IIS --visit 148141 --previous $LL/Ar.txt   > $OUT/Ar_IIS.log 2>&1 &
$M $LL/Kr_IIS.txt   $OUT/Kr_IIS.txt   $IIS --visit 149798 --previous $LL/Kr.txt   > $OUT/Kr_IIS.log 2>&1 &
$M $LL/Ne_IIS.txt   $OUT/Ne_IIS.txt   $IIS --visit 149797 --previous $LL/Ne.txt   > $OUT/Ne_IIS.log 2>&1 &
$M $LL/HgAr_IIS.txt $OUT/HgAr_IIS.txt $IIS --visit 148142 --previous $LL/HgAr.txt > $OUT/HgAr_IIS.log 2>&1 &
$M $LL/HgCd.txt     $OUT/HgCd.txt --collection u/rhl/pfi-arcs-master2 --visit 148323 --previous $LL/Ar.txt \
    > $OUT/HgCd.log 2>&1 &
wait
for f in $OUT/*.log; do echo "== $(basename $f): $(grep -cE 'Traceback|Error' $f) errors"; grep -E "scaled from|saturated" $f; done
compareArcReductions.py lists $(for el in Ar_IIS Kr_IIS Ne_IIS HgAr_IIS HgCd; do echo $LL/$el.txt=$OUT/$el.txt; done)
