#!/bin/bash
# Build the theta/phi calibrations (pfsThetaPhiModel, pfsThetaPhiHome per run, pfsThetaPhiFine for r) from the
# sky tables in TABLES:  t_finegpfull.py, then t_writecalibs.py.  Writes only new files (named by today's date).
#
# Usage: makeCalibs.sh TABLES CALIBDIR [WAY] [NPROC]
#   TABLES   directory with skyab_r{tag}{WAY}all.npz and skydecomp_r{tag}{WAY}allCp2.npz (tags 28, 30, 31f);
#            finegp_full_r{WAY}.npz is written there
#   CALIBDIR where the calibration files go
#   WAY      the skyNorm way of the tables (default G6j)
#   NPROC    processes (default 40)
# Set up the stack with pfs_pipe2d, and datamodel and drp_stella with PIPE2D-2021, first.
set -e
[ $# -ge 2 ] || { sed -n '2,11p' "$0"; exit 1; }
S=$1; C=$2; WAY=${3:-G6j}; NPROC=${4:-40}
HERE=$(cd "$(dirname "$0")" && pwd)
D=$(date +%F)
PSUF=$([ "$WAY" = G6 ] && echo "" || echo "_r$WAY")
for f in $S/finegp_full$PSUF.npz $C/pfsThetaPhiModel-$D.fits $C/pfsThetaPhiFine-$D-r.fits; do
    [ -e $f ] && { echo "STOP: $f exists"; exit 1; }
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARM=r WAY
cd "$HERE"
python -u t_finegpfull.py $S $NPROC > $C/finegpfull_r$WAY-$D.txt
python -u t_writecalibs.py $S $C $NPROC > $C/writecalibs_$WAY-$D.txt
grep "^wrote\|^check" $C/writecalibs_$WAY-$D.txt
