"""Check gamma, the theta/phi model's correction of the sky's level across the PFI, against a run's sky.

Claude:  written as a prototype of a QA PipelineTask.  `GammaCheckTask.run` does the work from in-memory
objects (the signature a PipelineTask's ``run`` would have);  `main` (``python -m thetaphi.gammaCheck``)
reads the inputs from a butler and the opDB, calls it, and writes the results.  See thetaPhiCalib/design.md,
section 9 ("Monitoring gamma").

What it measures
----------------
The skyNorms are raw:  each fibre's sky level relative to its fiberNorm, with the PFI correction (and so the
theta/phi correction and gamma) taken out.  For each sky visit we divide them by the theta/phi correction the
pipeline would now apply (corrThetaPhi corrFine corrSky, from the certified calibrations) and fit

    ln(level/correction) = c_spectrograph + sum_k p_k T_i(x/R) T_j(y/R)

with T_n the Chebyshev polynomials, (i, j) over total order 1 to ``order`` (as gamma's terms) and R gamma's
scale, so that p is what gamma has missed on that visit, in gamma's own units.  The per-visit order-1 terms
(the gradient) are then split, over all the visits, into a part fixed on the PFI and a part fixed on the
telescope (it turns with INSROT;  mostly the airglow's gradient towards the horizon, which belongs to the sky
model):

    p(visit) = a + Rot(-INSROT) b

``a`` is gamma's error.  The order-2 terms, if fitted, are split the same way:  their m = 2 part (x^2 - y^2,
2xy) turns with 2 INSROT, and their radial part (x^2 + y^2) is the same in both frames, so is averaged.  They
show whether gamma needs a higher order.  The run fails the check if |a| exceeds ``maxGradient`` (a fraction
per 100 mm), or the PFI-fixed m = 2 amplitude or the radial term exceeds ``maxOrder2`` (a fraction at R).
"""
import argparse
import os
import sys
import warnings
from typing import List, Optional, Sequence

import numpy as np

from lsst.pex.config import Config, Field, ListField
from lsst.pipe.base import Struct, Task

from pfs.datamodel import (FiberStatus, PfsConfig, PfsThetaPhiFine, PfsThetaPhiHome, PfsThetaPhiModel,
                           TargetType)
from pfs.datamodel.pfsThetaPhiModel import getGammaTerms
from pfs.drp.stella.thetaPhiCorrection import isCobraHome

__all__ = ("GammaCheckConfig", "GammaCheckTask", "fitVisit", "splitGradients", "main")


class GammaCheckConfig(Config):
    """Configuration for GammaCheckTask"""

    arm = Field(dtype=str, default="r", doc="Arm whose alpha and gamma to use (the skyNorms' arm)")
    order = Field(dtype=int, default=2, doc="Highest total order of the per-visit polynomial (1:  a plane)")
    targetTypes = ListField(dtype=str, default=["SKY", "SCIENCE"],
                            doc="Target types of the fibres to use (SCIENCE fibres' sky lines are measured "
                                "too)")
    homeTolerance = Field(dtype=float, default=0.5, doc="Tolerance (degrees) for the cobraHome angles")
    rejection = Field(dtype=float, default=4.0, doc="Rejection threshold (robust sigma) in each visit's fit")
    iterations = Field(dtype=int, default=3, doc="Rejection iterations in each visit's fit")
    minFibers = Field(dtype=int, default=200, doc="Minimum number of fibres for a visit to be used")
    minRotatorRange = Field(dtype=float, default=90.0,
                            doc="Minimum range of INSROT (degrees) to split PFI-fixed from telescope-fixed;  "
                                "below it only the PFI-fixed mean is fitted")
    maxGradient = Field(dtype=float, default=0.001,
                        doc="Largest acceptable PFI-fixed gradient left by gamma (fraction per 100 mm)")
    maxOrder2 = Field(dtype=float, default=0.002,
                      doc="Largest acceptable PFI-fixed m = 2 amplitude, or radial term, left by gamma "
                          "(fraction at R)")


def chebyshevDesign(x: np.ndarray, y: np.ndarray, order: int, radius: float) -> np.ndarray:
    """Return the design matrix of gamma's terms, T_i(x/R) T_j(y/R), shape ``(len(x), numTerms)``"""
    u, v = np.asarray(x)/radius, np.asarray(y)/radius
    Tu = [np.polynomial.chebyshev.chebval(u, [0]*nn + [1]) for nn in range(order + 1)]
    Tv = [np.polynomial.chebyshev.chebval(v, [0]*nn + [1]) for nn in range(order + 1)]
    return np.stack([Tu[ii]*Tv[jj] for ii, jj in getGammaTerms(order)], axis=1)


def fitVisit(resid: np.ndarray, x: np.ndarray, y: np.ndarray, spectrograph: np.ndarray, order: int,
             radius: float, rejection: float = 4.0, iterations: int = 3) -> Struct:
    """Fit one visit's residuals with a constant per spectrograph plus gamma's terms

    Parameters
    ----------
    resid : `numpy.ndarray` of `float`
        ln(level/correction) for each fibre (NaN to ignore).
    x, y : `numpy.ndarray` of `float`
        Each fibre's PFI position (mm).
    spectrograph : `numpy.ndarray` of `int`
        Each fibre's spectrograph.
    order : `int`
        Highest total order of the polynomial.
    radius : `float`
        Scale of the positions (mm).
    rejection : `float`
        Rejection threshold (robust sigma).
    iterations : `int`
        Number of rejection iterations.

    Returns
    -------
    coeffs : `numpy.ndarray` of `float`
        The polynomial's coefficients, in the order of ``getGammaTerms(order)`` (NaN if the fit failed).
    numFibers : `int`
        Number of fibres in the final fit.
    rms : `float`
        Robust rms of the final residuals.
    """
    good = np.isfinite(resid) & np.isfinite(x) & np.isfinite(y)
    sms = np.unique(spectrograph[good])
    poly = chebyshevDesign(x, y, order, radius)
    design = np.concatenate([(spectrograph[:, None] == sms[None, :]).astype(float), poly], axis=1)
    numTerms = poly.shape[1]
    coeffs = np.full(numTerms, np.nan)
    rms = np.nan
    for _ in range(iterations + 1):
        if good.sum() <= design.shape[1]:
            return Struct(coeffs=np.full(numTerms, np.nan), numFibers=int(good.sum()), rms=np.nan)
        solution = np.linalg.lstsq(design[good], resid[good], rcond=None)[0]
        model = design @ solution
        dev = resid - model
        rms = 1.4826*np.nanmedian(np.abs(dev[good] - np.nanmedian(dev[good])))
        coeffs = solution[len(sms):]
        with np.errstate(invalid="ignore"):
            keep = good & (np.abs(dev) < rejection*rms)
        if np.array_equal(keep, good):
            break
        good = keep
    return Struct(coeffs=coeffs, numFibers=int(good.sum()), rms=float(rms))


def splitGradients(gradients: np.ndarray, insrot: np.ndarray, minRotatorRange: float = 90.0, m: int = 1
                   ) -> Struct:
    """Split per-visit patterns of azimuthal order m into parts fixed on the PFI and on the telescope

    A pattern Re[conj(c) (x + iy)^m] has the vector c = (c_x, c_y) (for m = 1 the gradient;  for m = 2 the
    coefficients of x^2 - y^2 and 2xy).  One fixed on the telescope appears in the PFI frame rotated by
    -m INSROT, so each visit's vector is fitted as a + Rot(-m INSROT) b.

    Parameters
    ----------
    gradients : `numpy.ndarray` of `float`, shape ``(numVisits, 2)``
        Each visit's vector c, in the PFI frame.
    insrot : `numpy.ndarray` of `float`
        Each visit's instrument rotator angle (degrees).
    minRotatorRange : `float`
        Minimum range of INSROT (degrees) to fit the telescope-fixed part.
    m : `int`
        The azimuthal order.

    Returns
    -------
    pfiFixed, telescopeFixed : `numpy.ndarray` of `float`, shape ``(2,)``
        The two parts (``telescopeFixed`` in the telescope frame, NaN if not fitted).
    pfiFixedErr, telescopeFixedErr : `numpy.ndarray` of `float`, shape ``(2,)``
        Their errors, from the scatter of the visits about the fit.
    scatter : `float`
        Robust rms (per component) of the visits about the fit.
    numVisits : `int`
        Number of visits used.
    """
    good = np.all(np.isfinite(gradients), axis=1) & np.isfinite(insrot)
    gg, rot = gradients[good], np.deg2rad(insrot[good])
    num = int(good.sum())
    span = np.ptp(np.rad2deg(np.unwrap(np.sort(rot)))) if num else 0.0
    cos, sin = np.cos(m*rot), np.sin(m*rot)
    if span >= minRotatorRange:
        # p = a + Rot(-m insrot) b:  px = ax + bx cos + by sin;  py = ay - bx sin + by cos
        design = np.zeros((2*num, 4))
        design[:num, 0] = 1
        design[num:, 1] = 1
        design[:num, 2], design[:num, 3] = cos, sin
        design[num:, 2], design[num:, 3] = -sin, cos
    else:
        design = np.zeros((2*num, 2))
        design[:num, 0] = 1
        design[num:, 1] = 1
    data = np.concatenate([gg[:, 0], gg[:, 1]])
    solution, *_ = np.linalg.lstsq(design, data, rcond=None)
    dev = data - design @ solution
    scatter = 1.4826*np.median(np.abs(dev)) if num else np.nan
    cov = scatter**2*np.linalg.pinv(design.T @ design)
    err = np.sqrt(np.diag(cov))
    nan2 = np.full(2, np.nan)
    return Struct(pfiFixed=solution[:2], pfiFixedErr=err[:2],
                  telescopeFixed=solution[2:4] if len(solution) == 4 else nan2,
                  telescopeFixedErr=err[2:4] if len(solution) == 4 else nan2,
                  scatter=float(scatter), numVisits=num, rotatorRange=float(span))


class GammaCheckTask(Task):
    """Check gamma against a run's sky:  what gamma leaves of the sky's level across the PFI"""

    ConfigClass = GammaCheckConfig
    _DefaultName = "gammaCheck"

    def run(
        self,
        skyNormsList: Sequence,
        pfsConfigList: Sequence[PfsConfig],
        insrotList: Sequence[float],
        thetaPhiModel: PfsThetaPhiModel,
        thetaPhiHome: PfsThetaPhiHome,
        thetaPhiFine: Optional[PfsThetaPhiFine] = None,
        visitList: Optional[Sequence[int]] = None,
    ) -> Struct:
        """Measure what gamma leaves of the sky's level across the PFI

        Parameters
        ----------
        skyNormsList : sequence of `pfs.drp.stella.focalPlaneFunction.ConstantPerFiber`
            Each visit's skyNorms (``value`` is level - 1), as measured by MeasureSkyNormsTask (raw:  with the
            PFI correction removed).
        pfsConfigList : sequence of `pfs.datamodel.PfsConfig`
            Each visit's fibre configuration.
        insrotList : sequence of `float`
            Each visit's instrument rotator angle (degrees).
        thetaPhiModel : `pfs.datamodel.PfsThetaPhiModel`
            The smooth model, with alpha and gamma.
        thetaPhiHome : `pfs.datamodel.PfsThetaPhiHome`
            delta for the run, measured against ``thetaPhiModel``.
        thetaPhiFine : `pfs.datamodel.PfsThetaPhiFine`, optional
            The fine layer for ``config.arm`` (corrFine is 1 without it).
        visitList : sequence of `int`, optional
            The visit numbers, for the per-visit table.

        Returns
        -------
        perVisit : `dict` of `numpy.ndarray`
            visit, insrot, numFibers, rms, and coeffs (shape ``(numVisits, numTerms)``, gamma's terms to
            ``config.order``):  what gamma left on each visit.
        terms : `list` of (`int`, `int`)
            The (i, j) of each coefficient.
        split : `lsst.pipe.base.Struct`
            ``splitGradients``'s result for the order-1 terms (fractions per R).
        split2 : `lsst.pipe.base.Struct` or `None`
            ``splitGradients``'s result for the m = 2 part of the order-2 terms:  the coefficients of
            (x^2 - y^2)/R^2 and 2xy/R^2 (`None` if ``config.order`` < 2).
        radial, radialErr : `float`
            The mean coefficient of (x^2 + y^2)/R^2 over the visits, and its error (NaN if
            ``config.order`` < 2);  it doesn't depend on the frame.
        m2 : `float`
            |split2.pfiFixed| (the PFI-fixed m = 2 amplitude at R;  NaN if ``config.order`` < 2).
        gradient : `float`
            |pfiFixed| as a fraction per 100 mm.
        angle : `float`
            Its direction (degrees, from PFI +x through +y).
        passed : `bool`
            Is gamma within ``config.maxGradient``, and are m2 and radial within ``config.maxOrder2``?
        summary : `str`
            One line for a CALIB or QA ticket.
        """
        if thetaPhiFine is not None:
            thetaPhiFine.checkSmoothModel(thetaPhiModel)
        thetaPhiHome.checkSmoothModel(thetaPhiModel)
        arm = self.config.arm
        radius = thetaPhiModel.gammaRadius
        terms = getGammaTerms(self.config.order)
        targetTypes = [int(getattr(TargetType, tt)) for tt in self.config.targetTypes]
        if visitList is None:
            visitList = [int(pfsConfig.visit) for pfsConfig in pfsConfigList]

        modelIndex = {int(ff): ii for ii, ff in enumerate(thetaPhiModel.fiberId)}
        rows = []
        for visit, skyNorms, pfsConfig, insrot in zip(visitList, skyNormsList, pfsConfigList, insrotList):
            fiberId = np.asarray(skyNorms.fiberId)
            config = pfsConfig.select(fiberId=fiberId)
            level = 1.0 + np.asarray(skyNorms.value, dtype=float)
            use = (np.isin(config.targetType, targetTypes) & (config.fiberStatus == FiberStatus.GOOD)
                   & np.array([int(ff) in modelIndex for ff in fiberId]))
            fid = fiberId[use]
            config = config.select(fiberId=fid)
            index = np.array([modelIndex[int(ff)] for ff in fid], dtype=int)
            theta, phi = np.asarray(config.cobraTheta), np.asarray(config.cobraPhi)
            xy = np.asarray(config.pfiCenter, dtype=float)
            isHome = isCobraHome(config, thetaPhiModel.homeTheta[index], thetaPhiModel.homePhi[index],
                                 self.config.homeTolerance)
            correction = thetaPhiModel.getCorrection(fid, theta, phi, arm, isHome, thetaPhiHome)
            if thetaPhiFine is not None:
                correction = correction*thetaPhiFine.getCorrection(fid, theta, phi, isHome)
            correction = correction*thetaPhiModel.getSkyCorrection(xy[:, 0], xy[:, 1], arm)
            with np.errstate(invalid="ignore", divide="ignore"):
                resid = np.log(level[use]/correction)
            spectrograph = np.asarray(config.spectrograph)
            fit = fitVisit(resid, xy[:, 0], xy[:, 1], spectrograph, self.config.order, radius,
                           self.config.rejection, self.config.iterations)
            if fit.numFibers < self.config.minFibers:
                self.log.warning("Visit %d:  only %d fibres;  not used", visit, fit.numFibers)
                continue
            rows.append((visit, float(insrot), fit.numFibers, fit.rms, fit.coeffs))
        if not rows:
            raise RuntimeError("No usable visits")

        perVisit = dict(visit=np.array([rr[0] for rr in rows]), insrot=np.array([rr[1] for rr in rows]),
                        numFibers=np.array([rr[2] for rr in rows]), rms=np.array([rr[3] for rr in rows]),
                        coeffs=np.array([rr[4] for rr in rows]))
        first = [terms.index((1, 0)), terms.index((0, 1))]
        split = splitGradients(perVisit["coeffs"][:, first], perVisit["insrot"], self.config.minRotatorRange)
        split2, radial, radialErr, m2, m2Axis = None, np.nan, np.nan, np.nan, np.nan
        if self.config.order >= 2:
            # a20 T2(u) + a11 u v + a02 T2(v)
            #     = (a20 - a02)(u^2 - v^2) + (a20 + a02)(u^2 + v^2) + a11 u v + const
            coeffs = perVisit["coeffs"]
            a20, a11, a02 = (coeffs[:, terms.index(tt)] for tt in ((2, 0), (1, 1), (0, 2)))
            split2 = splitGradients(np.stack([a20 - a02, a11/2], axis=1), perVisit["insrot"],
                                    self.config.minRotatorRange, m=2)
            rad = a20 + a02
            radial = float(np.nanmean(rad))
            radialErr = float(1.4826*np.nanmedian(np.abs(rad - np.nanmedian(rad)))
                              / np.sqrt(np.isfinite(rad).sum()))
            m2 = float(np.hypot(*split2.pfiFixed))
            m2Axis = float(0.5*np.rad2deg(np.arctan2(split2.pfiFixed[1], split2.pfiFixed[0])))

        perHundred = split.pfiFixed*100.0/radius             # fraction per 100 mm
        gradient = float(np.hypot(*perHundred))
        angle = float(np.rad2deg(np.arctan2(perHundred[1], perHundred[0])))
        gradientErr = float(np.hypot(*split.pfiFixedErr)*100.0/radius)
        passed = bool(gradient <= self.config.maxGradient
                      and not (abs(m2) > self.config.maxOrder2 or abs(radial) > self.config.maxOrder2))
        summary = (f"gamma check ({arm}, {split.numVisits} visits, "
                   f"INSROT range {split.rotatorRange:.0f} deg):  "
                   f"PFI-fixed gradient left {100*gradient:.3f} +/- {100*gradientErr:.3f} %/100 mm towards "
                   f"{angle:.0f} deg;  PFI-fixed m = 2 {100*m2:.3f} % at R (axis {m2Axis:.0f} deg), "
                   f"radial {100*radial:+.3f} +/- {100*radialErr:.3f} % at R;  "
                   f"{'passed' if passed else 'FAILED'} (limits {100*self.config.maxGradient:.2f} %/100 mm, "
                   f"{100*self.config.maxOrder2:.2f} %)")
        self.log.info(summary)
        return Struct(perVisit=perVisit, terms=terms, split=split, split2=split2, radial=radial,
                      radialErr=radialErr, m2=m2, m2Axis=m2Axis, gradient=gradient, gradientErr=gradientErr,
                      angle=angle, passed=passed, summary=summary)


def main(argv: Optional[List[str]] = None) -> Struct:
    """Read the inputs (butler, opDB, calibration files), run GammaCheckTask, and write the results"""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default="/work/datastore")
    parser.add_argument("--collections", nargs="+", required=True, help="Collections holding the skyNorms")
    parser.add_argument("--visits", nargs="+", type=int, help="Sky visits (default:  all skyNorms found)")
    parser.add_argument("--where", default=None,
                        help="Butler query to select visits, e.g. \"visit.day_obs > 20261101\"")
    parser.add_argument("--model", required=True, help="pfsThetaPhiModel file")
    parser.add_argument("--home", required=True, help="pfsThetaPhiHome file for the run")
    parser.add_argument("--fine", default=None, help="pfsThetaPhiFine file for the arm")
    parser.add_argument("--arm", default="r")
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--output", default=None, help="Write the per-visit table and summary here (.npz)")
    args = parser.parse_args(argv)

    from lsst.daf.butler import Butler
    butler = Butler(args.repo, collections=args.collections)
    where = args.where
    if args.visits:
        where = f"visit IN ({','.join(str(vv) for vv in args.visits)})" + (f" AND ({where})" if where else "")
    refs = sorted(butler.query_datasets("skyNorms", where=where or "", find_first=True, explain=False),
                  key=lambda ref: ref.dataId["visit"])
    if not refs:
        raise RuntimeError(f"No skyNorms in {args.collections} for {where}")
    visits = [int(ref.dataId["visit"]) for ref in refs]
    skyNorms = [butler.get(ref) for ref in refs]
    pfsConfigs = [butler.get("pfsConfig", visit=vv, instrument="PFS") for vv in visits]
    insrot = _getInsrot(visits)

    task = GammaCheckTask(config=GammaCheckConfig(arm=args.arm, order=args.order))
    result = task.run(skyNorms, pfsConfigs, insrot, PfsThetaPhiModel.readFits(args.model),
                      PfsThetaPhiHome.readFits(args.home),
                      PfsThetaPhiFine.readFits(args.fine) if args.fine else None, visitList=visits)
    print(result.summary)
    if args.output:
        np.savez(args.output, **result.perVisit, terms=np.array(result.terms), summary=result.summary,
                 pfiFixed=result.split.pfiFixed, pfiFixedErr=result.split.pfiFixedErr,
                 telescopeFixed=result.split.telescopeFixed, telescopeFixedErr=result.split.telescopeFixedErr,
                 radial=result.radial, radialErr=result.radialErr,
                 **({} if result.split2 is None else dict(
                     m2PfiFixed=result.split2.pfiFixed, m2PfiFixedErr=result.split2.pfiFixedErr,
                     m2TelescopeFixed=result.split2.telescopeFixed,
                     m2TelescopeFixedErr=result.split2.telescopeFixedErr)))
    return result


def _getInsrot(visits: Sequence[int]) -> np.ndarray:
    """Each visit's INSROT (degrees) from the opDB's tel_status (NaN if unknown)"""
    from pfs.utils.database.opdb import OpDB
    df = OpDB(host="pfsa-db").query_dataframe(
        "SELECT pfs_visit_id, MIN(insrot) AS insrot FROM tel_status WHERE pfs_visit_id = ANY(:visits) "
        "GROUP BY pfs_visit_id", params={"visits": [int(vv) for vv in visits]})
    return df.set_index("pfs_visit_id").insrot.reindex(visits).to_numpy(dtype=float)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
