"""Write the theta/phi throughput calibrations (pfs.datamodel PfsThetaPhiModel, PfsThetaPhiHome,
PfsThetaPhiFine, ThetaPhiFineQa)
from the analysis:  the smooth model from the module's fits to the theta/phi scans, and the fine layer from
the sky residuals (writeup/t_finegp.py's data and kernel).  See thetaPhiCalib/design.md and PIPE2D-2021.
"""
import datetime

import numpy as np

from pfs.datamodel import (PfsThetaPhiFine, PfsThetaPhiHome, PfsThetaPhiModel, ThetaPhiFineFlag,
                           ThetaPhiFineQa, ThetaPhiModelFlag,
                           makeThetaPhiBasis)

__all__ = ("summariseFit", "makeThetaPhiModel", "gammaFromPlane", "makeThetaPhiHome", "makeThetaPhiFine",
           "makeThetaPhiFineQa", "FINE_ERROR_MODEL")

FINE_ERROR_MODEL = (np.array([0.0, 0.25, 0.75, 1.5, 3.0, 10.0]),
                    np.array([0.27, 0.27, 0.62, 0.77, 0.88, 1.0]))
"""The fine layer's error relative to its prior, against the distance to the nearest training point
(fine-scale units):  sqrt(1 - share of the repeatable variance predicted), from the leave-one-night-out
validation (r, Runs 28-31, per-fibre GP:  41.5, 27.5, 17.9, 10.1% of the variance removed at d < 0.5, 0.5-1,
1-2, > 2, out of S = 44.7%)"""


def summariseFit(model, flux, theta, phi, fitted):
    """Return plain numbers describing one fibre's fit of the smooth model (for the FIBERS table)

    model:  the module's FiberFluxModel;  flux, theta, phi:  the fibre's data (all visits);  fitted:  the
    points that were fitted.  Returns a dict:  coeffs (the deviation's, without the run levels), home,
    homeOffsets, numPoints, phiMin, phiMax, thetaCoverage (fraction of 10-degree bins of theta mod 360 with a
    point), rms (robust rms of ln(flux) - model at the fitted points, less each night's median)
    """
    coeffs = np.asarray(model.coeffs, dtype=float)[len(model.runNames):]
    ok = fitted & np.isfinite(flux) & (flux > 0) & np.isfinite(theta) & np.isfinite(phi)
    th, ph = theta[ok], phi[ok]
    coverage = len(np.unique(np.floor((th % 360)/10))) / 36 if ok.any() else 0.0
    rms = np.nan
    if ok.sum() > 10:
        resid = np.log(flux[ok]) - model(th, ph)
        resid -= np.median(resid)
        rms = 1.4826*np.median(np.abs(resid - np.median(resid)))
    return dict(coeffs=coeffs, home=tuple(model.home), homeOffsets=dict(model.homeOffsets or {}),
                numPoints=int(ok.sum()), phiMin=float(np.min(ph)) if ok.any() else np.nan,
                phiMax=float(np.max(ph)) if ok.any() else np.nan, thetaCoverage=float(coverage),
                rms=float(rms))


def makeThetaPhiModel(fiberId, fits, *, order, pureHarmonics, alpha, alphaSample, flags=None,
                      metadata=None, maxDelta=0.05, minPhiRange=90.0, minPoints=50, gamma=None, gammaOrder=1,
                      gammaRadius=250.0):
    """Build a PfsThetaPhiModel from per-fibre fit summaries ({fiberId: summariseFit(...) or None})

    Flags:  NO_MODEL where there's no fit;  FIT_FAILED where |delta| > maxDelta for any run;  POOR_COVERAGE
    where the phi range is < minPhiRange or there are < minPoints points;  flags (e.g. BROKEN_COBRA, EDGE) are
    or'd in. delta (fits' homeOffsets) goes in a PfsThetaPhiHome per run (makeThetaPhiHome)

    gamma:  {arm: Chebyshev coefficients} of the sky's level relative to the quartz across the PFI, in the
    order of pfs.datamodel.pfsThetaPhiModel.getGammaTerms(gammaOrder), positions in units of gammaRadius (mm);
    see gammaFromPlane for a plane.  Arms without gamma get none (corrSky = 1)
    """
    fiberId = np.asarray(fiberId, dtype=int)
    num = len(fiberId)
    basis = makeThetaPhiBasis(order, pureHarmonics)
    coeffs = np.full((num, len(basis)), np.nan)
    homeTheta, homePhi = np.full(num, np.nan), np.full(num, np.nan)
    numPoints = np.zeros(num, dtype=int)
    phiMin, phiMax, coverage, rms = (np.full(num, np.nan) for _ in range(4))
    out = np.zeros(num, dtype=int) if flags is None else np.asarray(flags, dtype=int).copy()
    for ii, fid in enumerate(fiberId):
        fit = fits.get(int(fid))
        if fit is None:
            out[ii] |= ThetaPhiModelFlag.NO_MODEL
            continue
        coeffs[ii] = fit["coeffs"]
        homeTheta[ii], homePhi[ii] = fit["home"]
        numPoints[ii] = fit["numPoints"]
        phiMin[ii], phiMax[ii], coverage[ii], rms[ii] = (fit["phiMin"], fit["phiMax"], fit["thetaCoverage"],
                                                         fit["rms"])
        with np.errstate(invalid="ignore"):
            if np.any(np.abs(np.array(list(fit["homeOffsets"].values()), dtype=float)) > maxDelta):
                out[ii] |= ThetaPhiModelFlag.FIT_FAILED
        if not (phiMax[ii] - phiMin[ii] >= minPhiRange) or numPoints[ii] < minPoints:
            out[ii] |= ThetaPhiModelFlag.POOR_COVERAGE
    meta = dict(ORDER=order, PURE_HARMONICS=pureHarmonics, THETA_RAMP=False, MODEL_FORM="ratio",
                FIT_FORM="ln")
    meta.update(metadata or {})
    return PfsThetaPhiModel(fiberId, basis, coeffs, homeTheta, homePhi, out, numPoints, phiMin, phiMax,
                            coverage,
                            rms, np.zeros(num), alpha, alphaSample, meta, gamma=gamma, gammaOrder=gammaOrder,
                            gammaRadius=gammaRadius)


def gammaFromPlane(amplitude, angle, gammaRadius=250.0):
    """Return gamma's order-1 Chebyshev coefficients for a plane across the PFI

    amplitude:  the plane's slope, a fraction per 100 mm (e.g. 0.0118 for 1.18%/100 mm);  angle:  the
    direction in which it rises (degrees, from PFI +x through +y);  gammaRadius:  the polynomial's scale (mm).
    corrSky is then 1 + amplitude/100 (x cos(angle) + y sin(angle)), with x, y in mm
    """
    gx, gy = amplitude/100*np.cos(np.deg2rad(angle)), amplitude/100*np.sin(np.deg2rad(angle))
    return np.array([gx*gammaRadius, gy*gammaRadius])


def makeThetaPhiHome(fiberId, fits, run, smoothModel, numExposures, *, metadata=None):
    """Build the PfsThetaPhiHome for one run:  each fibre's delta from fits ({fiberId: summariseFit(...) or
    None}; NaN where not measured), measured against smoothModel;  numExposures:  per fibre, the cobraHome
    exposures used
    """
    fiberId = np.asarray(fiberId, dtype=int)
    delta = np.array([np.nan if fits.get(int(f)) is None else fits[int(f)]["homeOffsets"].get(run, np.nan)
                      for f in fiberId], dtype=float)
    return PfsThetaPhiHome(fiberId, delta, np.asarray(numExposures, dtype=int), run, smoothModel.modelId,
                           dict(metadata or {}))


def makeThetaPhiFine(fiberId, points, weights, *, variances, lTheta, lPhi, smoothModel, arm, flags=None,
                     repeatCorr=None, varRemoved=None, metadata=None, minPoints=20):
    """Build a PfsThetaPhiFine

    points:  {fiberId: (theta, phi) arrays (degrees)};  weights:  {fiberId: w (1/%)} (the GP's (K + N)^-1 y
    with y in %);  variances:  each kernel term's variance (%^2), shared;  lTheta, lPhi:  each term's length
    scales (degrees). The amplitudes and weights are converted to fractions.  Fibres with < minPoints points
    get NO_LAYER (and FEW_POINTS)
    """
    fiberId = np.asarray(fiberId, dtype=int)
    num = len(fiberId)
    start, count = np.zeros(num, dtype=int), np.zeros(num, dtype=int)
    thetas, phis, ws = [], [], []
    out = np.zeros(num, dtype=int) if flags is None else np.asarray(flags, dtype=int).copy()
    total = 0
    for ii, fid in enumerate(fiberId):
        start[ii] = total
        if int(fid) not in points or len(points[int(fid)][0]) < minPoints:
            out[ii] |= ThetaPhiFineFlag.NO_LAYER | ThetaPhiFineFlag.FEW_POINTS
            continue
        th, ph = points[int(fid)]
        thetas.append(th)
        phis.append(ph)
        ws.append(100*np.asarray(weights[int(fid)]))   # 1/% -> 1/fraction
        count[ii] = len(th)
        total += len(th)
    amplitude = np.tile(np.sqrt(np.asarray(variances, dtype=float))/100, (num, 1))       # % -> fraction
    meta = dict(ARM=arm, SOURCE="sky", SMOOTH_ID=smoothModel.modelId)
    meta.update(metadata or {})
    return PfsThetaPhiFine(
        fiberId, start, count, amplitude, np.tile(lTheta, (num, 1)), np.tile(lPhi, (num, 1)), out,
        np.full(num, np.nan) if repeatCorr is None else repeatCorr,
        np.full(num, np.nan) if varRemoved is None else varRemoved,
        np.concatenate(thetas) if thetas else np.zeros(0), np.concatenate(phis) if phis else np.zeros(0),
        np.concatenate(ws) if ws else np.zeros(0), *FINE_ERROR_MODEL, meta,
    )


def makeThetaPhiFineQa(fiberId, visit, dayObs, theta, phi, y, sigma, looPred, source="sky", used=None):
    """Build a ThetaPhiFineQa from per-point arrays (y, sigma, looPred in %;  dayObs YYYYMMDD;  used:  in the
    training set, default all)"""
    night = np.array([datetime.date(int(d)//10000, int(d)//100 % 100,
                                    int(d) % 100).isoformat() for d in dayObs])
    num = len(fiberId)
    return ThetaPhiFineQa(
        fiberId=np.asarray(fiberId, dtype=np.int32), visit=np.asarray(visit, dtype=np.int32), night=night,
        source=np.full(num, source), theta=np.asarray(theta, dtype=np.float32),
        phi=np.asarray(phi, dtype=np.float32), y=(np.asarray(y)/100).astype(np.float32),
        sigma=(np.asarray(sigma)/100).astype(np.float32),
        used=np.ones(num, dtype=bool) if used is None else np.asarray(used, dtype=bool),
        looPred=(np.asarray(looPred)/100).astype(np.float32),
    )
