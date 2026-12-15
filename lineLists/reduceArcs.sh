#!/bin/bash
# Claude: PIPE2D-2004: reduce the five PFI line-list arcs of 2026-09-01 with drp_stella's default configs,
# per-exposure cosmic-ray rejection (PIPE2D-2003) and the default Gaussian LSF (doArmLsf=False).
# The aperture correction is off.  requireAdjustDetectorMap=False (pipelines/reduceExposure.yaml sets True):
# Ar 148314 has no usable b-arm lines, so its b adjustments fail and are skipped (with a warning).
# Set up drp_stella and obs_pfs first.
#   reduceArcs.sh <output collection> [<butler repo>] [<processes>]
#   e.g. reduceArcs.sh u/rhl/pfi-arcs-master2 /work/datastore 16
# u/rhl/pfi-arcs-master2 was made by an earlier, unparameterised copy of this script (reduceArcsMaster.sh,
# never committed) with the same pipeline, overrides and calibration inputs, and -j 64.
set -e
OUT=${1:?usage: reduceArcs.sh <output collection> [<butler repo>] [<processes>]}
REPO=${2:-/work/datastore}
NPROC=${3:-16}   # the hosts are shared
INPUTS=$(paste -sd, $(dirname $(realpath $0))/calibInputs.txt)
echo "drp_stella $DRP_STELLA_DIR  obs_pfs $OBS_PFS_DIR"
pipetask run -b $REPO -i $INPUTS -o $OUT \
    -p "$DRP_STELLA_DIR/pipelines/reduceExposure.yaml#isr,cosmicray,reduceExposure,mergeArms" \
    -c cosmicray:grouping=separate \
    -c reduceExposure:photometerLines.doApertureCorrection=False -c reduceExposure:requireAdjustDetectorMap=False \
    -d "instrument='PFS' AND visit IN (148314, 148317, 148320, 148323, 148326)" \
    -j $NPROC --register-dataset-types
