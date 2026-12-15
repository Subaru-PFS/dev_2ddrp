#!/bin/bash
# Claude: PIPE2D-2054: reduce the IIS Kr exposure-time sweep of 2026-12-02 (opdb group 1411, visits
# 157540-157551) as reduceArcs.sh reduces the PFI arcs: per-exposure cosmic-ray rejection (PIPE2D-2003), the
# aperture correction off, requireAdjustDetectorMap=False.  The calibration inputs (run 31) are in
# iisKrInputs.txt.  u/rhl/iis-kr-sweep2 was made this way with -j 32, with obs_pfs e255c284 and the drp_stella
# of tickets/PIPE2D-2004 (whose changes don't affect the reduction).  Set up drp_stella and obs_pfs first.
#   reduceIisKrSweep.sh <output collection> [<butler repo>] [<processes>]
set -e
OUT=${1:?usage: reduceIisKrSweep.sh <output collection> [<butler repo>] [<processes>]}
REPO=${2:-/work/datastore}
NPROC=${3:-16}   # the hosts are shared
INPUTS=$(paste -sd, $(dirname $(realpath $0))/iisKrInputs.txt)
echo "drp_stella $DRP_STELLA_DIR  obs_pfs $OBS_PFS_DIR"
pipetask run -b $REPO -i $INPUTS -o $OUT \
    -p "$DRP_STELLA_DIR/pipelines/reduceExposure.yaml#isr,cosmicray,reduceExposure,mergeArms" \
    -c cosmicray:grouping=separate \
    -c reduceExposure:photometerLines.doApertureCorrection=False -c reduceExposure:requireAdjustDetectorMap=False \
    -d "instrument='PFS' AND visit >= 157540 AND visit <= 157551" \
    -j $NPROC --register-dataset-types
