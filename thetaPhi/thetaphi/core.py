"""The thetaPhi analysis code:  reading the quartz scans and skyNorms, the (theta, phi) throughput model and
its fit, and the quartz references for the skyNorms

Extracted on 2026-11-18 from ~/notebooks/thetaPhi.ipynb, which now imports it (the notebook is for plots and
experiments).  The definitions are the notebook's, verbatim, in one namespace as they were there;  what the
notebook's cells did at top level is now in init(), loadScans(), readSkyNormSets() and fitCombo().  The module
keeps the notebook's global state (butlers, butler, pfi, gfm, blackSpots, conn, homeVisits, ...), set by
init() and loadScans().
"""
import astropy.io.fits
import datetime
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt  # noqa: F401
import pandas as pd

from pfs.datamodel.pfsConfig import FiberStatus, TargetType
from pfs.datamodel.pfsConfig import PfsConfig, PfsDesign  # noqa: F401

from pfs.drp.stella.utils import (  # noqa: F401
    addPfsCursor, showAllSpectraAsImage, showDetectorMap, showPixelMask)
from pfs.drp.stella.utils.patrolRegionFluxes import (  # noqa: F401
    plotFluxAsXY, plotFluxAsThetaPhi, plotFluxAsThetaPlusPhi, plotFluxHistogramsByCobra,
    plotFluxHistogramsByExposure, readSkyNorms, plotPatrolRegionModel, plotSkyNormsAsXY, drawMtpBoundaries)

from pfs.drp.stella.utils import getHomeVisits, getTimeForVisits

from pfs.drp.stella.utils.quality import opaqueColorbar  # noqa: F401

from lsst.daf.butler import Butler, DatasetNotFoundError  # noqa: F401
from pfs.utils import OneCobra
from pfs.utils.fiberids import FiberIds
from pfs.utils.database.opdb import OpDB

#
# The notebook's global state, set by init() and loadScans()
#
repo = os.environ.get("THETAPHI_REPO", "/work/datastore")
collections = [
    "PFS/raw/sps",
    "PFS/defaults",
    "PFS/calib",
]
reruns = [
    "u/rhl/thetaPhi",
    "u/rhl/thetaPhi-debug",
    "u/rhl/thetaPhi_pfiCorr",
    "u/rhl/patrolRegion",
    "drpActor/reductions",
    "u/price/pipe2d-1772",
    "u/rhl/skyNorms-2026",
    "u/price/pipe2d-1826/20260623-quartzes",
]
butlers = {}
butler = None
pbutler = None
pfi = None
gfm = None
blackSpots = None
conn = None
homeVisits = None
homePfsConfig = None
patrolRadius = 5.0  # mm
# per-visit summaries of pfsMerged; safe to delete
visitCacheDir = os.path.expanduser(os.environ.get("THETAPHI_CACHE", "~/notebooks/visitSummaryCache"))

# group_id: the observing run.  Groups taken during the same run should share a label
thetaPhiScans = {
    # 721: "Run 24 (2025-09)",
    #      dropped:  an early run (before the phi-at-home logic was fixed), with home quartzes on only two
    #      nights, whose home offsets don't make sense (per-spectrograph/MTP patterns)
    853: "Run 26 (2026-01)",
    953: "Run 28 (2026-05)",
    1093: "Run 29 (2026-07)",
    1135: "Run 30 (2026-09)",
}
badHomeVisits = [           # cobraHome visits not to use, as references or as data
    129616,                 # ~14% rms different from 129657, taken the same evening
    142035, 142036,         # 5s exposures;  ~2% rms different from the 20s and 30s homes
    # 30s, but 23% of the usual flux, and a different pattern (~22% rms);  drpActor, 2026-09-14
    150553,
    # 2026-01-20 home quartz:  0.9% rms of fibre-to-fibre structure against the run's other references (no
    # gradient, so getQuartzReference's maxGradient doesn't catch it);  added 2026-11-18
    138671,
    # Claude: ENG_DATA-9 2026-12-19, cobras not at home (median fibre offset 800um falling to 85um;
    # pfiCenter)
    158360, 158363, 158366, 158369, 158372, 158375,
                            # so 0.38% falling to 0.14% (median |dev| per fibre) against the night's later
                            # homes (0.03%;  lamp stable);  2026-12-21
]

# Claude: group_id: visits, for scans that aren't one opdb sequence group (see addVisitScan)
scanVisits = {}
# Claude: group_id: key of butlers to read the scan from (default "u/rhl/thetaPhi")
scanButlers = {}


def addVisitScan(group_id, label, visits, butlerKey="drp"):
    """Claude: add a scan made of explicit visits to thetaPhiScans (e.g. ENG_DATA-9, where every configuration
    is a sequence group of its own), read from butlers[butlerKey] by loadScans.  group_id is any id that isn't
    a real group's (it names the FiberFluxSets "<group_id> <arm>");  label is the run label, as
    thetaPhiScans's"""
    thetaPhiScans[group_id] = label
    scanVisits[group_id] = np.asarray(visits, dtype=int)
    scanButlers[group_id] = butlerKey


def init():
    """Make the butlers, read the PFI's cobra model, the fibre map and the black spots, and connect to the
    opDB"""
    global butler, pbutler, pfi, gfm, blackSpots, conn
    import ics.cobraCharmer.pfi
    import pfs.utils.butler

    for rerun in reruns:
        name = "drp" if rerun == "drpActor/reductions" else rerun
        if name not in butlers:
            butlers[name] = Butler(repo, collections=[rerun] + collections)
    butler = butlers[list(butlers)[0]]   # default

    if pbutler is None:
        pbutler = pfs.utils.butler.Butler()
    pfi = ics.cobraCharmer.pfi.PFI(doConnect=False)
    pfi.loadModel(version='ALL')
    gfm = FiberIds()
    blackSpots = pbutler.get('black_dots')  # was dots
    blackSpots["fiberId"] = gfm.cobraIdToFiberId(blackSpots.spotId)

    conn = OpDB(host="pfsa-db")


def truncateName(name, maxNameLen=30):
    if len(name) > maxNameLen + 3:
        name = name[:maxNameLen] + "..."

    return name


def butlerName(_butler=None):
    if _butler is None:
        _butler = butler

    collections = _butler.registry.defaults.collections

    return collections[0]


def butlerFromName(name):
    """Return the butler in `butlers` whose butlerName() is name (e.g. ffs.butlerName)"""
    for _butler in butlers.values():
        if butlerName(_butler) == name:
            return _butler

    raise KeyError(f"No butler named \"{name}\" in butlers")


def getEdgeShadowing(fiberId):
    """Return the largest edge vignetting (fraction) that drp_stella's model predicts anywhere in each cobra's
    patrol region

    The model (PfiCorrectionTask().edge, as used by doApplyPfiCorrection) peaks at the centre of each edge of
    the PFI hexagon, where the six AG cameras sit.  N.b. along the edges it extends somewhat further than the
    shadowing seen in the theta/phi data
    """
    from pfs.drp.stella.PfiCorrection import PfiCorrectionTask

    edge = PfiCorrectionTask().edge
    centres = pfi.calibModel.centers[gfm.fiberIdToCobraId(np.asarray(fiberId)) - 1]

    rr, aa = np.meshgrid(np.linspace(0, patrolRadius, 11), np.linspace(0, 2*np.pi, 36, endpoint=False))
    offsets = (rr*np.exp(1j*aa)).ravel()                  # points covering a patrol region
    z = centres[:, None] + offsets[None, :]

    return np.nanmax(np.abs(edge(z.real, z.imag)), axis=1)


def getEdgeCobras(fiberId, threshold=0.0025):
    """Return a boolean array:  is each cobra's patrol region shadowed by more than threshold at the edge of
    the PFI?

    threshold:  fractional vignetting predicted by drp_stella's edge model (see getEdgeShadowing).  0.0025
                picks up the shadowed cobras seen in the data, e.g. 1670-1682 and 353-364, but also some
                further along each edge
    """
    return getEdgeShadowing(fiberId) > threshold


def getVisitsByGroup(opdb, group_name=None, group_id=-1):
    where = []
    if group_name is not None:
        where.append(f"group_name = '{group_name}'")
    if group_id >= 0:
        where.append(f"sequence_group.group_id = {group_id}")

    if not where:
        raise RuntimeError("Please specify group_name and/or group_id")

    WHERE = f"WHERE {' AND '.join(where)}"

    if True:
        tmp = opdb.query_dataframe(f'''
            SELECT
               sequence_group.group_id, pfs_visit_id, group_name, iic_sequence.name
            FROM sequence_group
            JOIN iic_sequence ON sequence_group.group_id = iic_sequence.group_id
            JOIN visit_set ON iic_sequence.iic_sequence_id = visit_set.iic_sequence_id
            {WHERE}
            ORDER BY pfs_visit_id
            ''')
    else:
        with opdb:
            tmp = pd_read_sql(  # noqa: F821 (never run:  the branch above is always taken)
                f'''
            SELECT
               sequence_group.group_id, pfs_visit_id, group_name, iic_sequence.name
            FROM sequence_group
            JOIN iic_sequence ON sequence_group.group_id = iic_sequence.group_id
            JOIN visit_set ON iic_sequence.iic_sequence_id = visit_set.iic_sequence_id
            {WHERE}
            ORDER BY pfs_visit_id
            ''', opdb)

    return tmp


def selectScreenHalogen(butler, visits, arm="r", spectrograph=1):
    """Return those visits that were illuminated by the flat-field screen's halogen lamp

    I.e. reject e.g. the IIS halogen and noLampCtl exposures that getHomeVisits also returns.  Uses the
    raw headers (W_AITQTH, W_IISQTH), as the butler's visit.lamps is "Quartz" for both lamps
    """
    visits = np.asarray(visits)
    refs = butler.query_datasets("raw", where=f"visit IN ({','.join(str(v) for v in visits)}) AND "
                                 f"arm = '{arm}' AND spectrograph = {spectrograph}", explain=False)
    good = set()
    for ref in refs:
        md = butler.get(ref.makeComponentRef("metadata"))
        if md.get("W_AITQTH", False) and not md.get("W_IISQTH", False):
            good.add(ref.dataId["visit"])

    return visits[np.isin(visits, list(good))]

# np.sum(getVisitsByGroup(conn, "thetaPhiThroughputScan", group_id=group_id).pfs_visit_id == 136554)
# getVisitsByGroup(conn, group_id=953) # , "thetaPhiThroughputScan", group_id=875)


import json  # noqa: E402
import warnings  # noqa: E402

from astropy.io import fits  # noqa: E402


class VisitSummary:
    """The quantities that a FiberFluxSet needs from a visit's pfsMerged

    These are cheap to cache on disk (~80 kB/visit, c.f. ~500 MB for the pfsMerged)
    """
    version = 3    # increment if the calculation changes, to invalidate existing caches
    bands = dict(b=(433, 508), r=(707, 790))   # wavelength range (nm) to average over for each arm

    def __init__(self, visit, fiberId, rawFlux, rawFluxNorm, datasetId=None, blackSpotCorrection=None,
                 pfiCorrection=None, screenResponse=None):
        """
        visit: the visit number
        fiberId: the fiberIds of the spectra
        rawFlux: dict mapping arm to the mean flux in that arm's band (ndarray, indexed like fiberId)
        rawFluxNorm: dict mapping arm to the mean flux/norm in that arm's band, with the black-spot
                     correction removed if blackSpotCorrection is provided
        datasetId: the pfsMerged's dataset ID (used to detect stale caches)
        blackSpotCorrection: the black-spot correction that reduceExposure applied to each fibre's norm
                     (indexed like fiberId), and that we removed;  NaN if unknown
        pfiCorrection: the PFI correction (including any skyNorms_calib) that reduceExposure applied to each
                     fibre's norm (as norm *= 1 + pfiCorrection), and that we removed;  NaN if none was
                     applied
        screenResponse: the screen response (ScreenResponseTask) that reduceExposure divided each quartz
                     fibre's norm by, to turn the quartz flux into the twilight's, and that we removed;  NaN
                     if none was applied
        """
        self.visit = visit
        self.fiberId = fiberId
        self.rawFlux = rawFlux
        self.rawFluxNorm = rawFluxNorm
        self.datasetId = datasetId
        self.blackSpotCorrection = np.full(len(fiberId),
                                           np.nan) if blackSpotCorrection is None else blackSpotCorrection
        self.pfiCorrection = np.full(len(fiberId), np.nan) if pfiCorrection is None else pfiCorrection
        self.screenResponse = np.full(len(fiberId), np.nan) if screenResponse is None else screenResponse

    @classmethod
    def fromSpectra(cls, visit, spec, datasetId=None, blackSpotCorrection=None, pfiCorrection=None,
                    screenResponse=None):
        """Calculate a VisitSummary from a pfsMerged

        blackSpotCorrection: the black-spot correction that reduceExposure applied to the norm of each
                             fibre (indexed like spec.fiberId; see getNormCorrections), which we remove.
                             If None, flux/norm still includes it
        pfiCorrection: the PFI correction that reduceExposure applied to the norm of each fibre (as
                             norm *= 1 + pfiCorrection;  NaN if not applied), which we remove
        screenResponse: the screen response that reduceExposure divided each quartz fibre's norm by (NaN if
                             not applied;  see getScreenResponse), which we remove:  we don't want the quartz
                             turned into the twilight (INSTRM-2646's models will do that)
        """
        good = (spec.mask & ~np.uint32(spec.flags.flags.get("BAD_PFI_CORRECTION", 0x0))) == 0x0

        with np.errstate(divide="ignore", invalid="ignore"):   # norm is 0 where there's no data
            fluxNorm = spec.flux/spec.norm
        if blackSpotCorrection is not None:
            fluxNorm *= blackSpotCorrection[:, None]   # i.e. use norm/blackSpotCorrection
        if pfiCorrection is not None:
            fluxNorm *= np.where(np.isfinite(pfiCorrection), 1 + pfiCorrection, 1.0)[:, None]   # norm/(1 + c)
        if screenResponse is not None:
            fluxNorm /= np.where(np.isfinite(screenResponse), screenResponse, 1.0)[:, None]   # norm*screen

        rawFlux, rawFluxNorm = {}, {}
        with warnings.catch_warnings():
            # fibres with no good pixels
            warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)

            for arm, (lam0, lamn) in cls.bands.items():
                ll = good & (spec.wavelength > lam0) & (spec.wavelength < lamn)
                rawFlux[arm] = np.nanmean(np.where(ll, spec.flux, np.nan), axis=1)
                rawFluxNorm[arm] = np.nanmean(np.where(ll, fluxNorm, np.nan), axis=1)

        return cls(visit, spec.fiberId.copy(), rawFlux, rawFluxNorm, datasetId, blackSpotCorrection,
                   pfiCorrection,
                   screenResponse)

    @staticmethod
    def getFilename(cacheDir, collection, visit):
        return os.path.join(cacheDir, collection.replace("/", "_"), f"visitSummary-{visit:06d}.npz")

    def write(self, filename):
        """Write self to filename (atomically, so an interrupted write can't leave a corrupt file)"""
        os.makedirs(os.path.dirname(filename), exist_ok=True)

        arrays = {}
        for arm in self.rawFlux:
            arrays[f"rawFlux_{arm}"] = self.rawFlux[arm]
            arrays[f"rawFluxNorm_{arm}"] = self.rawFluxNorm[arm]

        tmpFilename = f"{filename}.{os.getpid()}.tmp"
        with open(tmpFilename, "wb") as fd:
            np.savez(fd, version=self.version, bands=json.dumps(self.bands, sort_keys=True),
                     visit=self.visit, fiberId=self.fiberId, blackSpotCorrection=self.blackSpotCorrection,
                     pfiCorrection=self.pfiCorrection, screenResponse=self.screenResponse,
                     datasetId="" if self.datasetId is None else str(self.datasetId), **arrays)
        os.replace(tmpFilename, filename)

    @classmethod
    def read(cls, filename):
        """Read a VisitSummary from filename;  raise ValueError if it's from a different version or bands"""
        with np.load(filename) as fd:
            if int(fd["version"]) != cls.version or str(fd["bands"]) != json.dumps(cls.bands, sort_keys=True):
                raise ValueError(f"{filename} is out of date")

            arms = [k.split("_", 1)[1] for k in fd.files if k.startswith("rawFlux_")]
            return cls(int(fd["visit"]), fd["fiberId"],
                       {arm: fd[f"rawFlux_{arm}"] for arm in arms},
                       {arm: fd[f"rawFluxNorm_{arm}"] for arm in arms},
                       str(fd["datasetId"]) or None, fd["blackSpotCorrection"],
                       # older caches had none applied
                       fd["pfiCorrection"] if "pfiCorrection" in fd.files else None,
                       fd["screenResponse"] if "screenResponse" in fd.files else None)


def getScreenResponse(butler, ref, spec):
    """Return the screen response that reduceExposure divided the norm of each of spec's fibres by, or None

    reduceExposure's ScreenResponseTask (doApplyScreenResponse, default True) divides each quartz exposure's
    norm by a fixed model of quartz/twilight, evaluated at each fibre's position turned by the exposure's
    INSROT, to turn the quartz flux into the twilight's.  We use the config of the run that made ref, and
    mirror ScreenResponseTask.apply: 1 for fibres with no position and for ENGINEERING fibres.  None if it
    wasn't applied (not a quartz exposure, or doApplyScreenResponse=False)
    """
    from pfs.drp.stella.screen import ScreenResponseTask, screenResponse

    try:
        config = butler.get("reduceExposure_config", collections=ref.run)
    except Exception:
        config = None
    if config is not None and not config.doApplyScreenResponse:
        return None
    task = ScreenResponseTask(config=config.screen if config is not None else None)
    if not task.isQuartz(spec.metadata):
        return None
    insrot = spec.metadata["INSROT"]
    pfsConfig = butler.get("pfsConfig", visit=ref.dataId["visit"]).select(fiberId=spec.fiberId)
    screen = screenResponse(pfsConfig.pfiCenter[:, 0], pfsConfig.pfiCenter[:, 1], insrot,
                            task.config.screenParams)
    screen[np.isnan(pfsConfig.pfiCenter).all(axis=1)] = 1.0
    screen[pfsConfig.targetType == TargetType.ENGINEERING] = 1.0

    return screen


def getNormCorrections(butler, ref, fiberId, arm="r"):
    """Return the black-spot and PFI corrections that reduceExposure applied to the norm of each fiber in
    fiberId

    ref: the DatasetRef of the visit's pfsMerged;  we read the notes of the pfsArms from the same RUN (else
    from the butler's collections)
    arm: the arm whose pfsArms to read (the corrections depend only on the fibre's position)

    Returns blackSpotCorrection, pfiCorrection (arrays indexed like fiberId;  the PFI correction is NaN if it
    wasn't applied, e.g. with doApplyPfiCorrection=False, or for pfsArms from before it was recorded)

    N.b. we read the pfsArms' notes, as the pfsMerged's are attached to the wrong fibres (w.2026.35)
    """
    visit = ref.dataId["visit"]
    refs = butler.query_datasets("pfsArm", collections=ref.run, explain=False,
                                 where=f"instrument = 'PFS' AND visit = {visit} AND arm = '{arm}'")
    # pfsMerged made in a later run (mergeArms alone):  the butler's collections
    if not refs:
        refs = butler.query_datasets("pfsArm", explain=False,
                                     where=f"instrument = 'PFS' AND visit = {visit} AND arm = '{arm}'")
    corrections, pfiCorrections = {}, {}
    for armRef in refs:
        with fits.open(butler.getURI(armRef).ospath) as hdul:
            notes = hdul["NOTES"].data
            corrections.update(zip(hdul["FIBERID"].data, notes["blackSpotCorrection"]))
            if "pfiCorrection" in notes.names:
                pfiCorrections.update(zip(hdul["FIBERID"].data, notes["pfiCorrection"]))

    missing = set(fiberId) - set(corrections)
    if missing:
        raise RuntimeError(f"visit {visit}: no black-spot correction for {len(missing)} fibres, e.g. "
                           f"{sorted(missing)[:5]}")

    return (np.array([corrections[fid] for fid in fiberId], dtype=float),
            np.array([pfiCorrections.get(fid, np.nan) for fid in fiberId], dtype=float))


def getVisitSummary(butler, ref, cacheDir):
    """Return the VisitSummary for the pfsMerged with DatasetRef ref

    Use the copy cached in cacheDir if it's current, otherwise read the pfsMerged and cache its summary
    """
    visit = ref.dataId["visit"]
    filename = VisitSummary.getFilename(cacheDir, butlerName(butler), visit)

    try:
        summary = VisitSummary.read(filename)
        if summary.datasetId == str(ref.id):
            return summary
    except Exception:   # missing, unreadable, or out of date;  it's only a cache, so recalculate
        pass

    spec = butler.get(ref)
    blackSpotCorrection, pfiCorrection = getNormCorrections(butler, ref, spec.fiberId)
    screenResponse = getScreenResponse(butler, ref, spec)
    summary = VisitSummary.fromSpectra(visit, spec, str(ref.id), blackSpotCorrection=blackSpotCorrection,
                                       pfiCorrection=pfiCorrection, screenResponse=screenResponse)
    summary.write(filename)

    return summary


def getTelescopeStatus(opdb, visits):
    """Return a pd.DataFrame with the instrument rotator angle (insrot) and altitude for each of visits
    (degrees; NaN if unknown), in the order of visits
    """
    tmp = opdb.query_dataframe('''
        SELECT pfs_visit_id, MIN(insrot) AS insrot, MIN(altitude) AS altitude
        FROM tel_status
        WHERE pfs_visit_id = ANY(:visits)
        GROUP BY pfs_visit_id
        ''', params={"visits": [int(v) for v in visits]})

    return tmp.set_index("pfs_visit_id").reindex(visits)


def getExptimes(opdb, visits):
    """Return the exposure times (s) for visits as an array (NaN if unknown)

    N.b. the minimum over all cameras
    """
    tmp = opdb.query_dataframe('''
        SELECT pfs_visit_id, MIN(exptime) AS exptime
        FROM sps_exposure
        WHERE pfs_visit_id = ANY(:visits)
        GROUP BY pfs_visit_id
        ''', params={"visits": [int(v) for v in visits]})

    return tmp.set_index("pfs_visit_id").exptime.reindex(visits).to_numpy(dtype=float)


class FiberFluxSetMeta(type):
    """
    A metaclass to allow dictionary-like deletion directly on the class.
    """
    def __delitem__(cls, key):
        if key in cls._ffsCache:
            del cls._ffsCache[key]
        else:
            raise KeyError(f"Key '{key}' not found in registry.")


class FiberFluxSet(metaclass=FiberFluxSetMeta):
    """A class to cache sets of measured fluxes (including skyNorms)

    ffs = FiberFluxSet("skyNorms", vv, pfi, gfm)

    for v in vv:
        print(f"Reading {v} {dataId['arm']} ({i+1}/{len(vv)})", end='\r', flush=True)
        ffs += butler.get(dType, dataId, visit=v)

    Then use `ffs` directly, or use the cache to say e.g.
       ffs = ffs["skyNorms-II"]
    to switch to another set of data (you can directly index the class if you prefer)
    """
    _ffsCache = {}
    # cobraHome visits with the cobras not at home;
    # https://sumire-pfs.slack.com/archives/C9TDPMVHT/p1770402833676629
    notAtHome = [137646]

    def __init__(self, fluxId_prefix, visits, pfi=None, gfm=None, arm=None, group_id=None, name=None,
                 butlerName=None,
                 run=None):
        fluxId = []
        if fluxId_prefix:
            fluxId.append(fluxId_prefix)
        if arm:
            fluxId.append(arm)
        self.fluxId = " ".join(fluxId)

        self.pfi = pfi
        self.gfm = gfm
        self.group_id = np.full(len(visits), group_id)
        # the observing run of each visit, e.g. "Run 24 (2025-09)"
        self.runs = np.full(len(visits), run, dtype=object)
        # the night of each visit (HST date at the start of the night)
        self.nights = np.full(len(visits), None, dtype=object)
        self.visits = visits
        self.name = "" if name is None else name
        self.butlerName = "??" if butlerName is None else butlerName
        self.arm = arm
        self.exptimes = np.full(len(visits), np.nan)   # exposure times (s); see getExptimes
        # instrument rotator angle (deg); see getTelescopeStatus
        self.insrot = np.full(len(visits), np.nan)
        self.altitude = np.full(len(visits), np.nan)   # telescope altitude (deg)

        self.rawFluxes = None
        self.rawFluxesNorm = None
        self.fluxes = None
        self.pfsConfigs = None
        self.fiberId = None
        self.n = -1

        self.lam0, self.lamn = VisitSummary.bands.get(arm, (430, 790))

        self.thetas = None
        self.phis = None
        self.xs = None
        self.ys = None

        self.ffm = {}   # models fit to this set of angles/positions and fluxes, indexed by fiberId

        FiberFluxSet._ffsCache[self.fluxId] = self

    def __str__(self):
        return f"FiberFluxSet({self.fluxId})"

    def __len__(self):
        return len(self.visits)

    def __iadd__(self, pfsConfig_summary):
        """Add a visit's data:  ffs += (pfsConfig, summary)

        summary: a VisitSummary (see getVisitSummary), or a pfsMerged
        """
        pfsConfig, summary = pfsConfig_summary
        if not isinstance(summary, VisitSummary):   # a pfsMerged
            summary = VisitSummary.fromSpectra(pfsConfig.visit, summary)

        if self.arm not in summary.rawFlux:
            raise RuntimeError(f"{self} is for arm {self.arm}, but the summary only has "
                               f"{list(summary.rawFlux)}")
        if not np.array_equal(summary.fiberId, pfsConfig.fiberId):
            raise RuntimeError(f"visit {summary.visit}: the pfsConfig and pfsMerged fiberIds don't match")

        if self.rawFluxes is None:
            nVisit = len(self.visits)
            nFiber = len(summary.fiberId)

            self.rawFluxes = np.full((nVisit, nFiber), np.nan)
            self.rawFluxesNorm = np.full_like(self.rawFluxes, np.nan)
            self.pfsConfigs = [None]*nVisit
            self.n = 0

            zc = self.pfi.calibModel.centers
            tht0 = self.pfi.calibModel.tht0
            phiIn = self.pfi.calibModel.phiIn
            #
            # Sort into fiberId order to match pfsConfig
            #
            cids = self.gfm.fiberIdToCobraId(summary.fiberId)

            self.cobras = np.array(self.pfi.getAllDefinedCobras())[cids - 1]
            zc = zc[cids - 1]
            tht0 = tht0[cids - 1]
            phiIn = phiIn[cids - 1]

        zc, tht0, phiIn = None, None, None

        i = self.getVisitIndex(summary.visit)   # row for this visit, whatever order we're called in
        self.n += 1

        self.rawFluxes[i] = summary.rawFlux[self.arm]
        self.rawFluxesNorm[i] = summary.rawFluxNorm[self.arm]

        # bad centers means that we don't know theta, phi
        badCenter = np.isnan(np.sum(pfsConfig.pfiCenter, axis=1))
        pfsConfig.cobraTheta[badCenter] = np.nan

        if pfsConfig.designName == "cobraHome":
            if pfsConfig.visit in self.notAtHome:
                #
                # The cobras weren't at home, and we don't know where they were:  NaN angles, so the visit
                # isn't fitted (it's not a home visit either;  see isHomeVisit)
                #
                pfsConfig.cobraTheta = np.full(len(pfsConfig), np.nan)
                pfsConfig.cobraPhi = np.full(len(pfsConfig), np.nan)
            else:
                #
                # Use the hard stops (see _homeAngles);  the same as the values in the cobraHome pfsConfigs
                #
                pfsConfig.cobraTheta, pfsConfig.cobraPhi = self._homeAngles(pfsConfig.fiberId)
        # Doesn't work;  designName isn't set.  Patched in `getPhiHome` cell below
        elif pfsConfig.designName == "phiHome":
            pfsConfig.cobraTheta = self.pfsConfigs[i - 1].cobraTheta
            pfsConfig.cobraPhi = self._homeAngles(pfsConfig.fiberId)[1]

        #
        # Calculate the angles from the positions for early visits, but not for cobraHome visits:  the hard
        # stops define the home angles (set above), and they don't change from run to run
        #
        if pfsConfig.designName != "cobraHome" and (pfsConfig.visit < 130100
                                                    or np.isnan(pfsConfig.cobraTheta).all()):
            allPos = pfsConfig.pfiCenter.T[0] + 1j*pfsConfig.pfiCenter.T[1]
            theta, phi, flags = self.pfi.positionsToAngles(self.cobras, allPos)
            pfsConfig.cobraTheta = np.rad2deg(np.where((flags & self.pfi.SOLUTION_OK) == 0x0, np.nan,
                                                       theta))[:, 0]   # only keep first solution
            # + 180
            pfsConfig.cobraPhi = np.rad2deg(np.where((flags & self.pfi.SOLUTION_OK) == 0x0,
                                                     np.nan, phi))[:, 0]
            del allPos
            del theta
            del phi

        self.pfsConfigs[i] = pfsConfig
        if self.fiberId is None:
            self.fiberId = pfsConfig.fiberId.copy()

        return self

    def readSkyNorms(self, butler):
        """Read the "skyNorms" for self's set of visits"""
        pfsConfigs, skyNorms = readSkyNorms(butler, self.visits, self.pfi, self.gfm)

        self.pfsConfigs = pfsConfigs
        #
        # MeasureSkyNormsTask writes ratios to the sky model (~1) if doFitFocalPlane is False, but deviations
        # (~0) if it's True (subtracting the focal-plane fit removes the constant)
        #
        isRatio = np.nanmedian(skyNorms) > 0.5
        self.rawFluxes = skyNorms if isRatio else skyNorms + 1
        self.rawFluxesNorm = self.rawFluxes.copy()   # not separate like the quartz norms.  Think about this

    def getVisitIndex(self, visit):
        """Return the index of the specified visit

        e.g. ffs.fluxes[ffs.getVisitIndex(123456)]
        """
        return int(np.where(self.visits == visit)[0][0])

    def getOffsetLabels(self, per):
        """Return the label of each visit when fitting a home flux per run (per=\"run\") or per night
        (per=\"night\")"""
        if per not in ("run", "night"):
            raise ValueError(f"Unknown value of per: \"{per}\"; please choose \"run\" or \"night\"")

        return self.runs if per == "run" else self.nights

    def getBlackSpotDistances(self, blackSpots):
        """Return the distance (mm) of each fibre in each visit from the nearest black spot of ANY cobra;
        (nVisit, nFiber)

        N.b. not just the cobra's own black spot:  e.g. theta=200, phi=150 puts many fibres in a neighbour's
        penumbra. NaN where the position is unknown
        """
        from scipy.spatial import cKDTree

        tree = cKDTree(blackSpots[["x", "y"]].to_numpy())
        distances = np.full(self.xs.shape, np.nan)
        ok = np.isfinite(self.xs) & np.isfinite(self.ys)
        distances[ok] = tree.query(np.c_[self.xs[ok], self.ys[ok]])[0]

        return distances

    def isRotated(self, maxInsrot=1, minAltitude=89.9):
        """Return a boolean array:  was each visit taken with the rotator away from 0, or away from the
        zenith?

        The same criteria as getHomeVisits;  visits with unknown insrot or altitude are not flagged
        """
        with np.errstate(invalid="ignore"):
            return (np.abs(self.insrot) > maxInsrot) | (self.altitude < minAltitude)

    def isHomeVisit(self):
        """Return a boolean array:  is each visit a cobraHome exposure (with the cobras at home)?"""
        return np.array([pfc.designName == "cobraHome" and pfc.visit not in self.notAtHome
                         for pfc in self.pfsConfigs])

    def getHomeLabels(self, per):
        """Return the label of the home offset of each cobraHome exposure, and None for the other visits

        per: "all" (one offset for all cobraHome exposures), "run" (one per run), or None (no offsets)
        """
        if per is None:
            return None
        if per not in ("all", "run"):
            raise ValueError(f"Unknown value of per: \"{per}\"; please choose \"all\", \"run\", or None")

        labels = self.runs if per == "run" else np.full(len(self.visits), "all", dtype=object)
        return np.where(self.isHomeVisit(), labels, None)

    def _homeAngles(self, fiberId):
        """Return the (theta, phi) of each of fiberId's cobras at home (degrees)

        The angles are measured from the CCW hard stops, as in cobraCharmer, the fps, and the pfsConfig (and
        pfi.positionsToAngles):  theta from tht0, so home (the CW stop, tht1) is at 360 + (tht1 - tht0) mod
        360; and phi from phiIn, so home is at phi = 0.  N.b. phi = 0 isn't the same for every cobra:
        measured from L1 (i.e. relative to lying back along the theta arm), home is at phiIn + 180, which is
        -6..+6 degrees
        """
        cids = self.gfm.fiberIdToCobraId(fiberId) - 1
        calibModel = self.pfi.calibModel

        return (360 + np.rad2deg((calibModel.tht1[cids] - calibModel.tht0[cids]) % (2*np.pi)),
                np.zeros(len(cids)))

    def getHomeAngles(self):
        """Return the (theta, phi) of each fibre's cobra at home (degrees), indexed like self.fiberId

        These are the hard stops, as used for the cobraHome visits in __iadd__ (see _homeAngles)
        """
        return self._homeAngles(self.fiberId)

    def getFiberIdIndex(self, fiberId):
        """Return the index of the specified fiberId

        e.g. ffs.fluxes[:, ffs.getFiberIdIndex(31)]
        """
        return int(np.where(self.fiberId == fiberId)[0][0])

    @classmethod
    def clear(cls):
        """Clear all datasets (class method)"""
        FiberFluxSet._ffsCache = {}

    @classmethod
    def lookup(cls, fluxId=None):
        """Return an available dataset (class method)

        List available datasets if fluxId is None"""
        if fluxId is None:
            def FiberFluxSet_key(k):
                k1, k2 = k.split(maxsplit=1)
                try:
                    return (0, int(k1), k2)   # ints sort before strings; never compare int(k1) to k1
                except ValueError:
                    return (1, k1, k2)

            return sorted(list(FiberFluxSet._ffsCache), key=FiberFluxSet_key)
        else:
            el = FiberFluxSet._ffsCache.get(fluxId)
            if el is None:
                try:
                    # e.g. "combo rResiduals_combo rModel";  defined with the fitter
                    el = makeDerivedFluxSet(fluxId)
                except NameError:
                    el = None
            if el is None:
                raise KeyError(f"Invalid identifier \"{fluxId}\"")
            else:
                return el

    def divideByLamp(self, fluxes, isBroken):
        """Divide fluxes (nVisit, nFiber) in place by each visit's median broken cobra, which monitor the lamp

        If self.lampPerSpectrograph, use the broken cobras in each fibre's own spectrograph, as the
        spectrographs' relative throughputs change between runs (e.g. spectrograph 3 by +12% in Runs 29 and
        30)
        """
        if not self.lampPerSpectrograph:
            fluxes /= np.nanmedian(fluxes[:, isBroken], axis=1)[:, None]
            return

        spectrograph = self.pfsConfigs[0].spectrograph
        for sp in np.unique(spectrograph):
            inSpec = spectrograph == sp
            if not np.any(isBroken & inSpec):
                raise RuntimeError(f"{self}: spectrograph {sp} has no broken cobras to monitor the lamp")
            fluxes[:, inSpec] /= np.nanmedian(fluxes[:, isBroken & inSpec], axis=1)[:, None]

    def finalize(self, nSigma=5, correctByHomeFlux=True, useNorms=False, lampPerSpectrograph=True,
                 correctByLamp=True):
        """Finish processing a set of data (fluxes or skyNorms)

        E.g. unpack the (x, y) coordinates from the pfsConfigs

        useNorms: use flux/norm, scaled to unit exposure time, rather than the flux.  N.b. the per-visit
                  normalisation by the broken cobras removes any per-visit scale, so this only differs from
                  the flux where the norms (i.e. the fiberNorms) change
                  N.b. the black-spot correction is removed from the norms (see VisitSummary)
        lampPerSpectrograph: normalise each visit by the broken cobras in each fibre's own spectrograph,
                  rather than by all the broken cobras
        correctByLamp: normalise each visit by the broken cobras at all (e.g. False for skyNorms, which
                  are already normalised per visit)
        """
        if len(self.pfsConfigs) == 0:
            return

        missing = [v for v, pfc in zip(self.visits, self.pfsConfigs) if pfc is None]
        if missing:
            raise RuntimeError(f"{self} has no data for visits {missing}")

        self.correctedByHomeFlux = correctByHomeFlux
        self.usedNorms = useNorms
        self.lampPerSpectrograph = lampPerSpectrograph

        nVisit = len(self.visits)
        nFiber = len(self.pfsConfigs[0])
        #
        # Normalize each cobra by a robust mean (not median; that'll equal one of the input values)
        #
        if useNorms:
            noExptime = np.isnan(self.exptimes)
            if noExptime.any():
                raise RuntimeError(f"{self} has no exposure times for visits {self.visits[noExptime]}")
            # the norms aren't corrected for exposure time
            self.fluxes = self.rawFluxesNorm/self.exptimes[:, None]
        else:
            self.fluxes = self.rawFluxes.copy()
        q25, q50, q75 = np.nanpercentile(self.fluxes, [25, 50, 75], axis=0)
        stdev = 0.741*(q75 - q25)
        clippedFluxes = np.where(np.abs(self.fluxes - q50) < nSigma*stdev, self.fluxes, np.nan)
        self.fluxes /= np.nanmean(clippedFluxes, axis=0)
        #
        # Take out the temporal drift using the broken cobras.  Only use cobras that were
        # BROKENCOBRA in every visit, as only they stayed fixed throughout
        #
        isBroken = np.all([pfc.fiberStatus == FiberStatus.BROKENCOBRA for pfc in self.pfsConfigs], axis=0)

        if correctByLamp:
            self.divideByLamp(self.fluxes, isBroken)
        #
        # Reference fluxes to the most recent data taken at cobraHome to track fibre throughput variations
        #
        if correctByHomeFlux:
            if False:
                global home_flux_norms
            home_flux_norms = None
            for i in range(nVisit):
                pfsConfig = self.pfsConfigs[i]

                if pfsConfig.designName == "cobraHome" and self.visits[i] not in self.notAtHome:
                    home_flux_norms = self.fluxes[i].copy()

                if home_flux_norms is not None:
                    self.fluxes[i] /= home_flux_norms
        #
        # Now the normed fluxes, but with the temporal drift removed using the broken cobras
        #
        self.fluxesNorm = self.rawFluxesNorm.copy()

        if correctByLamp:
            self.divideByLamp(self.fluxesNorm, isBroken)

        # Extract cobraTheta/Phi into 2-D arrays
        self.thetas = np.empty((nVisit, nFiber))
        self.phis = np.empty_like(self.thetas)
        self.xs = np.empty_like(self.thetas)
        self.ys = np.empty_like(self.thetas)
        self.fiberId = self.pfsConfigs[0].fiberId.copy()

        for i in range(nVisit):
            pfsConfig = self.pfsConfigs[i]

            self.thetas[i] = pfsConfig.cobraTheta
            self.phis[i] = pfsConfig.cobraPhi
            self.xs[i], self.ys[i] = pfsConfig.pfiCenter.T


def concatenateFiberFluxSets(name, ffsList, **kwargs):
    """Return a FiberFluxSet called name from a list of FiberFluxSets ffsList

    kwargs are passed to finalize (e.g. useNorms=True)
    """

    ffs = ffsList[0]
    visits = [list(ffs.visits) for ffs in ffsList]
    combo = FiberFluxSet(name, np.array(sum(visits, [])),
                         name=' | '.join([f'{ffs.name}' for ffs in ffsList]), butlerName=ffs.butlerName)

    combo.arm = ffs.arm
    combo.pfi, combo.gfm = ffs.pfi, ffs.gfm
    combo.runs = np.empty(combo.visits.size, dtype=object)
    combo.nights = np.empty(combo.visits.size, dtype=object)
    combo.pfsConfigs = []
    combo.exptimes = np.empty(combo.visits.size)
    combo.insrot = np.empty(combo.visits.size)
    combo.altitude = np.empty(combo.visits.size)
    combo.group_id = np.empty(combo.visits.size, dtype=ffs.group_id.dtype)
    combo.rawFluxes = np.empty((combo.visits.size, ffs.fluxes.shape[1]), dtype=ffs.fluxes.dtype)
    combo.rawFluxesNorm = np.empty((combo.visits.size, ffs.fluxes.shape[1]), dtype=ffs.fluxes.dtype)
    combo.thetas = np.empty_like(combo.rawFluxes)
    combo.phis = np.empty_like(combo.rawFluxes)

    j = 0
    for i, ffs in enumerate(ffsList):
        n = len(ffs.visits)
        combo.pfsConfigs += ffs.pfsConfigs
        combo.group_id[j:j + n] = ffs.group_id
        combo.exptimes[j:j + n] = ffs.exptimes
        combo.insrot[j:j + n] = ffs.insrot
        combo.altitude[j:j + n] = ffs.altitude
        combo.runs[j:j + n] = ffs.runs
        combo.nights[j:j + n] = ffs.nights
        combo.rawFluxes[j:j + n] = ffs.rawFluxes
        combo.rawFluxesNorm[j:j + n] = ffs.rawFluxesNorm
        combo.thetas[j:j + n] = ffs.thetas
        combo.phis[j:j + n] = ffs.phis
        j += n

    combo.finalize(**kwargs)

    return combo


def getPhiHome(opdb, group_id):
    tmp = opdb.query_dataframe(f'''
        SELECT
           sequence_group.group_id, pfs_visit_id, group_name, iic_sequence.name
        FROM sequence_group
        JOIN iic_sequence ON sequence_group.group_id = iic_sequence.group_id
        JOIN visit_set ON iic_sequence.iic_sequence_id = visit_set.iic_sequence_id
        WHERE
           iic_sequence.name = 'phiHome' AND sequence_group.group_id = {group_id}
        ORDER BY pfs_visit_id
        ''')
    return tmp


def getPhiHomeVisits(butler, visits):
    """Return those of visits that were taken by a phiHome sequence (theta converged, then phi driven home)

    Uses W_SEQNAM in the raw headers ("phiHome" since January 2026), which agrees with the opdb's iic_sequence
    names.  By visit rather than by group, so that we find them in groups that we've merged (e.g. 875 into
    853). N.b. the pfsConfigs of these visits are copies of the previous visit's, so their phi (and pfiCenter)
    is wrong
    """
    import astropy.io.fits

    refs = {}
    for ref in butler.query_datasets("raw",
                                     where=("instrument='PFS' and visit in "
                                            f"({','.join(str(int(v)) for v in visits)})"),
                                     explain=False):
        refs.setdefault(ref.dataId["visit"], ref)   # any arm will do

    return np.array(sorted(v for v, ref in refs.items()
                           if astropy.io.fits.getheader(butler.getURI(ref).ospath,
                                                        0).get("W_SEQNAM") == "phiHome"),
                    dtype=int)


def loadScans(arms=("r",)):
    """Read the theta/phi scans of thetaPhiScans into FiberFluxSets "<group_id> <arm>" (the notebook's "Read
    the scans" cells), fixing the phiHome visits' angles and the bad angles of Run 26's scans"""
    global butler, homeVisits, homePfsConfig
    butler = butlers["u/rhl/thetaPhi"]
    butler.registry.refresh()

    if homePfsConfig is None:
        # everything from dateStart to the end of time
        homeVisits = getHomeVisits(conn, dateStart="2025-01-01", arm='r')
        # not e.g. the IIS lamp.  Reads ~400 headers (~25s)
        homeVisits = selectScreenHalogen(butler, homeVisits)
        homePfsConfig = butler.get("pfsConfig",
                                   visit=homeVisits[0]).select(targetType=~TargetType.ENGINEERING)

    for group_id in thetaPhiScans:
        if False and group_id != 1093:
            continue

        butler = butlers[scanButlers.get(group_id, "u/rhl/thetaPhi")]   # Claude: per scan (addVisitScan)
        if group_id in scanVisits:
            pfs_visit_id = np.array(scanVisits[group_id])
        else:
            pfs_visit_id = getVisitsByGroup(conn, group_id=group_id).pfs_visit_id.to_numpy()

        if group_id == 721:
            # Really a set of groups, the first of which is anonymous (129657..129682:2)
            pfs_visit_id = list(range(129657, 129682 + 1, 2)) + list(pfs_visit_id)
            for gid in [729, 730, 731, 732, 735, 743, 749, 750, 751, 754, 756, 758]:
                pfs_visit_id += list(getVisitsByGroup(conn, group_id=gid).pfs_visit_id.to_numpy())
            pfs_visit_id = np.array(pfs_visit_id)
        elif group_id == 853:
            pfs_visit_id = pfs_visit_id[(pfs_visit_id <= 136541) | ((pfs_visit_id >= 136570)
                                                                    & (pfs_visit_id <= 136940))]
            gid = 875   # include 875 in 853
            pfs_visit_id = np.append(pfs_visit_id, getVisitsByGroup(conn,
                                                                    group_id=gid).pfs_visit_id.to_numpy())
        #
        # Include any extra homeVisits that we took during the theta-phi data
        #
        pfs_visit_id = np.append(pfs_visit_id,
                                 homeVisits[(homeVisits >= pfs_visit_id[0])
                                            & (homeVisits <= pfs_visit_id[-1])])
        #
        # Include the last home taken before group.  N.b. the visits will all be sorted later
        #
        vv = homeVisits[homeVisits < pfs_visit_id[0]]
        if len(vv) > 0:
            pfs_visit_id = np.append(pfs_visit_id, vv[-1])

        pfs_visit_id = pfs_visit_id[~np.isin(pfs_visit_id, badHomeVisits)]

        where = [f"visit = {str(v)}" for v in pfs_visit_id]
        fluxId_prefix = f"{group_id}"
        if False:
            fluxId_prefix += f" {butlerName(butler)}"

        if where == "":
            print(f"No visits selected for group {group_id}")
            continue

        for arm in arms:   # We should be cleverer than reading the visits twice
            if f"{fluxId_prefix} {arm}" in FiberFluxSet.lookup():
                continue

            dataId = dict(arm=arm, spectrograph=1)
            drefs = butler.query_datasets("pfsArm", where=" OR ".join(where), data_id=dataId,
                                          order_by="visit")  # N.b. use of pfsArm checks band
            # drefs = drefs[::30]

            visits = np.sort(np.array([did.dataId["visit"] for did in drefs]))

            ffs = FiberFluxSet(fluxId_prefix, visits, pfi, gfm, arm=arm, group_id=group_id,
                               name=thetaPhiScans.get(group_id), butlerName=butlerName(butler),
                               run=thetaPhiScans.get(group_id))

            print(f"{'\n'}{ffs} {ffs.name} ({butlerName(butler)})")
            visitWhere = " OR ".join(f"visit = {v}" for v in visits)
            configRefs = {ref.dataId["visit"]: ref for ref in butler.query_datasets("pfsConfig",
                                                                                    where=visitWhere)}
            mergedRefs = {ref.dataId["visit"]: ref for ref in butler.query_datasets("pfsMerged",
                                                                                    where=visitWhere)}
            ffs.exptimes = getExptimes(conn, visits)
            tel = getTelescopeStatus(conn, visits)
            ffs.insrot, ffs.altitude = tel.insrot.to_numpy(dtype=float), tel.altitude.to_numpy(dtype=float)
            # HST
            times = getTimeForVisits(conn, visits).set_index("pfs_visit_id").time_exp_start.reindex(visits)
            # the evening's date
            ffs.nights = (times - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy(dtype=object)

            for i, v in enumerate(visits):
                print(f"Reading {v} {arm} ({i+1}/{len(visits)})", end='\r', flush=True)

                pfsConfig = butler.get(configRefs[v]).select(targetType=~TargetType.ENGINEERING)
                summary = getVisitSummary(butler, mergedRefs[v], visitCacheDir)

                ffs += (pfsConfig, summary)

            ffs.finalize()

    for group_id in thetaPhiScans:
        fluxId = f"{group_id} r"
    #    fluxId = "tmp r"
        ffs = FiberFluxSet.lookup(fluxId)

        visits_phiHome = getPhiHomeVisits(butler, ffs.visits)

        for i, pfsConfig in enumerate(ffs.pfsConfigs):
            cobraId = ffs.gfm.fiberIdToCobraId(pfsConfig.fiberId) - 1
            if pfsConfig.visit in visits_phiHome:
                pfsConfig.cobraTheta = ffs.pfsConfigs[i - 1].cobraTheta
                pfsConfig.cobraPhi = np.zeros(len(cobraId))     # phi home;  see FiberFluxSet._homeAngles

                if pfsConfig.visit < 139777:
                    cobras = []   # inefficient to do within the loop, but it doesn't matter
                    for cid in cobraId:
                        cobras.append(OneCobra(cid))

                    for j, ocob in enumerate(cobras):
                        if pfsConfig.fiberStatus[j] in (FiberStatus.BROKENCOBRA, FiberStatus.BROKENFIBER):
                            z = np.nan
                        else:
                            # anglesToPositions wants angles from the CCW limits, as in the pfsConfig
                            theta = np.deg2rad(pfsConfig.cobraTheta[j])
                            phi = np.deg2rad(pfsConfig.cobraPhi[j])

                            theta = np.fmod(theta + 4*np.pi, 2*np.pi)
                            phi = np.fmod(phi + 4*np.pi, 2*np.pi)

                            z = ocob.anglesToPositions(np.array([theta]), np.array([phi]))[0]

                        pfsConfig.pfiCenter[j] = z.real, z.imag
            else:
                continue

            print(f"{pfsConfig.visit} {pfsConfig.designName}")

        ffs.finalize()

    for group_id in [gid for gid in [721, 853] if gid in thetaPhiScans]:
        fluxId = f"{group_id} r"
        ffs = FiberFluxSet.lookup(fluxId)

        for pfsConfig in ffs.pfsConfigs:
            badCenter = np.isnan(np.sum(pfsConfig.pfiCenter, axis=1))
            pfsConfig.cobraTheta[badCenter] = np.nan

            # theta angles or flux is wrong.  2026-01; ignore
            if np.sum(np.isin(pfsConfig.visit, np.arange(136517, 136544, 2))):
                pfsConfig.pfiCenter *= np.nan
                pfsConfig.cobraTheta *= np.nan
                pfsConfig.cobraPhi *= np.nan

        ffs.finalize()
        #
        # Must come after finalize (as we don't touch ffs.rawFluxes)
        #
        if False:
            # See https://sumire-pfs.slack.com/archives/C9TDPMVHT/p1770402833676629
            for visit in range(137632, (137645 if False else 137660) + 1):
                if visit in ffs.visits:
                    ffs.fluxes[ffs.getVisitIndex(visit)] = np.nan

    butler = butlers["u/rhl/thetaPhi"]   # Claude: the default again (the loop above sets it per scan)


def loadDrpScans(groups, butlerKey="drp", firstVisit=None, arms=("r",)):
    """Read theta/phi scan groups that were reduced elsewhere (e.g. by the drpActor) into FiberFluxSets
    "<group_id> <arm>"

    groups:  {group_id: run label} (as thetaPhiScans);  butlerKey:  which of butlers to read them from;
    firstVisit: if given, ignore visits before it (e.g. an earlier batch of the same group, in another run).
    loadScans() does the work, with thetaPhiScans and its butler swapped for the duration;  the PFI and
    black-spot corrections the reduction applied are removed as usual (getNormCorrections)
    """
    saved, savedButler = dict(thetaPhiScans), butlers["u/rhl/thetaPhi"]
    try:
        thetaPhiScans.clear()
        thetaPhiScans.update(groups)
        butlers["u/rhl/thetaPhi"] = butlers[butlerKey]
        loadScans(arms)
    finally:
        thetaPhiScans.clear()
        thetaPhiScans.update(saved)
        butlers["u/rhl/thetaPhi"] = savedButler
    if firstVisit is not None:
        for gid in groups:
            for arm in arms:
                ffs = FiberFluxSet.lookup(f"{gid} {arm}")
                early = np.asarray(ffs.visits) < firstVisit
                ffs.fluxes[early] = np.nan
    return {gid: [FiberFluxSet.lookup(f"{gid} {arm}") for arm in arms] for gid in groups}


def getQuartzReference(ffs, butler, arm="r", maxDays=3, maxGradient=0.5, exptime=30.0):
    """Return each fibre's throughput relative to the fiberNorms at the time of each of ffs's visits

    The throughput is measured from the dome-screen quartz exposures with the cobras at home taken on the same
    night as each visit, or on the nearest night within maxDays.  Each quartz exposure's flux/norm in arm's
    band (with the black-spot and PFI corrections and the screen response removed;  see VisitSummary) is
    divided by its median over the GOOD
    fibres in each spectrograph, as the skyNorms are relative to each spectrograph's sky model.  The reference
    for a visit is the mean over its night's quartz exposures (those that survive the checks below:  a mean,
    as the sky sees the average throughput, with the outliers removed by rejecting whole exposures, not by a
    median).

    butler:  the butler for the reductions that produced ffs's skyNorms (so the quartz exposures were reduced
             with the same fiberNorms)
    maxGradient:  reject quartz exposures whose throughput, relative to the median of the candidates that pass
             (iterated), has a gradient across the PFI larger than this (% per 250 mm;  a robust plane fit),
             e.g. light leaking onto the screen in morning twilight (Run 31's 11-10, 11, 13, 15 and 16 home
             quartz:  1.3-4.6%);  None:  no check
    exptime:  use only quartz exposures of this exposure time (s);  the home quartzes are 30, 20 or 12 s, and
             the 12 s ones differ from the 30 s ones by a fixed pattern (0.16% rms in r), so an average over a
             night's mixed exposures carries a varying share of it from night to night;  None:  every exposure
             time

    Returns an array like ffs.rawFluxes (NaN for visits with no quartz exposure), and sets ffs.quartzVisits
    to the quartz visits used for each of ffs's visits, and ffs.dayObs to each visit's day_obs

    N.b. both the skyNorms and the quartz exposures are relative to the same fiberNorms (made at home), which
    cancel: the referenced skyNorms are 1 + s(theta, phi) - delta_run, where delta_run is the offset of the
    home flux from the patrol-region surface (see makeDerivedFluxSet)
    """
    registry = butler.registry
    visitList = ",".join(str(v) for v in ffs.visits)
    nights = {r.id: r.day_obs
              for r in registry.queryDimensionRecords("visit",
                                                      where=f"instrument='PFS' and visit in ({visitList})")}
    ffs.dayObs = np.array([nights[v] for v in ffs.visits])

    def toDate(day_obs):
        return datetime.date(day_obs//10000, day_obs//100 % 100, day_obs % 100)

    def toDayObs(date):
        return date.year*10000 + date.month*100 + date.day

    first = toDayObs(min(toDate(n) for n in nights.values()) - datetime.timedelta(days=maxDays))
    last = toDayObs(max(toDate(n) for n in nights.values()) + datetime.timedelta(days=maxDays))
    candidates = defaultdict(list)
    exptimes = {}
    for r in registry.queryDimensionRecords("visit",
                                            where=f"instrument='PFS' and visit.observation_type='flat' and "
                                            f"visit.day_obs >= {first} and visit.day_obs <= {last}"):
        if r.lamps == "Quartz" and r.id not in badHomeVisits and r.id not in FiberFluxSet.notAtHome:
            candidates[r.day_obs].append(r.id)
            exptimes[r.id] = r.exposure_time
    if exptime is not None:            # the registry lacks some exposure times;  the opDB has them
        missing = [v for v, t in exptimes.items() if t is None]
        if missing:
            d = OpDB(host="pfsa-db").query_dataframe(
                "SELECT pfs_visit_id, AVG(exptime) AS t FROM sps_exposure WHERE pfs_visit_id = ANY(:v) "
                "GROUP BY pfs_visit_id",
                params={"v": [int(v) for v in missing]}).set_index("pfs_visit_id")
            for v in missing:
                exptimes[v] = float(d.loc[v, "t"]) if v in d.index else None

    def rightExptime(v):
        """Is v of the requested exposure time?  (Applied after the gradient check, which compares each
        exposure with the median of the candidates, whatever their exposure time)"""
        return exptime is None or (exptimes.get(v) is not None and abs(exptimes[v] - exptime) < 0.5)

    usableCache = {}

    def usable(night):
        """The dome-screen quartz visits with the cobras at home on night"""
        if night not in usableCache:
            vs = sorted(candidates.get(night, []))
            keep = []
            for v in (selectScreenHalogen(butler, vs) if vs else []):
                try:
                    if butler.get("pfsConfig", visit=v).designName == "cobraHome":
                        keep.append(int(v))
                except Exception:
                    pass
            usableCache[night] = keep
        return usableCache[night]

    throughputs = {}

    def throughput(v):
        """The quartz visit v's flux/norm for each fiberId (a dict), normalised per spectrograph;  None if
        unavailable"""
        if v not in throughputs:
            throughputs[v] = None
            refs = butler.query_datasets("pfsMerged", where=f"instrument='PFS' and visit = {v}",
                                         explain=False)
            if refs:
                summary = getVisitSummary(butler, refs[0], visitCacheDir)
                pfsConfig = butler.get("pfsConfig", visit=v).select(fiberId=summary.fiberId)
                values = summary.rawFluxNorm[arm].copy()
                good = pfsConfig.fiberStatus == FiberStatus.GOOD
                for sm in set(pfsConfig.spectrograph):
                    ll = pfsConfig.spectrograph == sm
                    values[ll] /= np.nanmedian(values[ll & good])
                throughputs[v] = dict(zip(summary.fiberId, values))
        return throughputs[v]

    fiberId = ffs.pfsConfigs[0].fiberId   # n.b. ffs.fiberId isn't set until ffs.finalize()
    #
    # Reject quartz exposures with a smooth gradient across the PFI relative to the median of all the
    # candidates; the nights concerned then use their other quartz exposures, or the nearest good night's
    #
    rejected = set()
    if maxGradient is not None:
        day, allQ = toDate(first), []
        while day <= toDate(last):
            allQ += [q for q in usable(toDayObs(day)) if throughput(q) is not None]
            day += datetime.timedelta(days=1)
        if len(allQ) >= 3:
            with np.errstate(all="ignore"):
                L0 = 100*np.log(np.array([[throughput(q).get(fid, np.nan) for fid in fiberId] for q in allQ]))
            pfc = butler.get("pfsConfig", visit=allQ[0])
            i = np.clip(np.searchsorted(pfc.fiberId, fiberId), 0, len(pfc.fiberId) - 1)
            # cobras at home
            xy = np.where((pfc.fiberId[i] == fiberId)[:, None], pfc.pfiCenter[i], np.nan)/250
            A = np.c_[np.ones(len(fiberId)), xy]

            def gradients(keep):
                """Each exposure's gradient (% per 250 mm) relative to the median over the exposures in
                keep"""
                with np.errstate(all="ignore"):
                    L = L0 - np.nanmedian(L0[keep], axis=0)
                grad = np.full(len(allQ), np.nan)
                for k, m in enumerate(L):
                    ok = np.isfinite(m) & np.all(np.isfinite(A), axis=1)
                    if ok.sum() < 100:    # no usable fibres (e.g. no good data in this arm):  nothing to test
                        continue
                    for it in range(4):   # a plane, clipping outlying fibres
                        coeff = np.linalg.lstsq(A[ok], m[ok], rcond=None)[0]
                        res = m - A @ coeff
                        q25, q75 = np.nanpercentile(res[ok], [25, 75])
                        ok &= np.abs(res) < 4*0.741*(q75 - q25)
                        if ok.sum() < 100:
                            break
                    grad[k] = np.hypot(*coeff[1:])
                return grad
            #
            # The median must come from the good exposures:  a few with light leaks (2-6%) shift it, and with
            # it every exposure's gradient (by 0.27% in Run 31's ghost-corrected reduction, rejecting 4 good
            # ones).  So iterate, taking the median over the exposures that passed the previous round, until
            # the rejected set is stable
            #
            keep = np.ones(len(allQ), dtype=bool)
            for it in range(10):
                grad = gradients(keep)
                newKeep = ~(grad > maxGradient)
                if newKeep.sum() < 3 or np.array_equal(newKeep, keep):
                    break
                keep = newKeep
            rejected = {q for q, g in zip(allQ, grad) if g > maxGradient}
            if rejected:
                print(f"getQuartzReference:  rejected {len(rejected)} quartz exposures with a gradient > "
                      f"{maxGradient}% "
                      f"per 250 mm:  {sorted(rejected)}")
    reference = np.full_like(ffs.rawFluxes, np.nan)
    ffs.quartzVisits = [[] for v in ffs.visits]
    for j, v in enumerate(ffs.visits):
        night = toDate(nights[v])
        # the same night, then nearest
        for dn in sorted(range(-maxDays, maxDays + 1), key=lambda d: (abs(d), d)):
            quartzVisits = [q for q in usable(toDayObs(night + datetime.timedelta(days=dn)))
                            if q not in rejected and rightExptime(q) and throughput(q) is not None]
            if quartzVisits:
                break
        if not quartzVisits:
            continue

        ffs.quartzVisits[j] = quartzVisits
        reference[j] = np.nanmean([[throughput(q).get(fid, np.nan) for fid in fiberId] for q in quartzVisits],
                                  axis=0)

    return reference


skyNormSets = {
    "skyNorms 1772": ("u/price/pipe2d-1772", 136360, False, None),
    "skyNorms 2026": ("u/rhl/skyNorms-2026", 142785, False, None),
    #
    # All-SKY visits from raw (PIPE2D-1869), measured with doFitFocalPlane=False (no focal-plane polynomial
    # removed)
    #
    "skyNorms allSky": ("u/rhl/skyNorms-allSky-noFP", 0, False, None),          # b+r+n
    "skyNorms allSky b": ("u/rhl/skyNorms-allSky-noFP-b", 0, False, None),       # ... b arm only
    "skyNorms allSky r": ("u/rhl/skyNorms-allSky-noFP-r", 0, False, None),       # ... r arm only
    #
    # ... and with a 2nd-order focal-plane polynomial removed from each visit (the MeasureSkyNormsTask
    # default)
    #
    "skyNorms allSky FP": ("u/rhl/skyNorms-allSky", 0, False, None),
    "skyNorms allSky FP b": ("u/rhl/skyNorms-allSky-b", 0, False, None),
    "skyNorms allSky FP r": ("u/rhl/skyNorms-allSky-r", 0, False, None),
    # from the drpActor pfsArms;  b+r+n
    "skyNorms allSky drpActor": ("u/rhl/skyNorms-allSky-drpActor", 0, False, "r"),
    #
    # 100 science visits (Jan 2025 -- Sep 2026) from the drpActor pfsArms (PIPE2D-1869,
    # doFitFocalPlane=False);  b+r+n
    #
    "skyNorms drp100": ("u/rhl/skyNorms-drpActor-test", 0, False, None),
    # ... referenced to the night's quartz
    "skyNorms drp100 quartz": ("u/rhl/skyNorms-drpActor-test", 0, False, "r"),
    "skyNorms drp100 r": ("u/rhl/skyNorms-drpActor-test-r", 0, False, None),    # ... r arm only
    # ... r, with Kiyoto's fiberNorms
    "skyNorms drp100 kiyoR": ("u/rhl/skyNorms-drpActor-test-kiyoR", 0, False, None),
    #
    # 42 of the drp100 visits (Runs 24--30) reduced from raw with PFS/defaults (b and r;
    # doFitFocalPlane=False). N.b. PFS/defaults gives the same calibs as the theta/phi scans' reductions (the
    # skyNorms agree to ~1e-7)
    #
    "skyNorms raw42 r": ("u/rhl/skyNorms-raw42-noFP-r", 0, True, None),
    "skyNorms raw42 b": ("u/rhl/skyNorms-raw42-noFP-b", 0, False, None),
    #
    # The nights with on-sky cobraHome exposures (2026-01-11, 05-05, 09-02, 09-04, 09-16) from the drpActor
    # pfsArms; r arm, doFitFocalPlane=False.  See "Sky at home" below
    #
    "skyNorms homeSky r": ("u/rhl/skyNorms-homeSky-r", 0, True, None),
}
badSkyNormVisits = [119651]   # n3, n4 have only 4 reads, and the skyNorms are bad (4.7% rms)


def readSkyNormSets(names):
    """Read the skyNorms sets in names (keys of skyNormSets) into FiberFluxSets"""
    for name, (c, maxVisit, read, quartzArm) in skyNormSets.items():
        read = name in names
        if not read:
            print(f"Skipping {c}")
            continue

        if c not in butlers:
            try:
                butlers[c] = Butler(repo, collections=[c] + collections)
            except Exception as e:   # e.g. MissingCollectionError
                print(f"{name}: can't read {c}: {e}")
                continue
        _butler = butlers[c]

        visits = sorted({ref.dataId["visit"]
                         for ref in _butler.query_datasets("skyNorms", collections=c,
                                                           where="instrument='PFS'", explain=False)})
        if maxVisit > 0:
            visits = [v for v in visits if v < maxVisit]
        visits = [v for v in visits if v not in badSkyNormVisits]
        #
        # ConstantPerFiber.eval (used by readSkyNorms) raises IndexError if asked for a fiberId larger than
        # any it has (e.g. visits with only one spectrograph), so skip those visits
        #
        partial = []
        for v in visits:
            snFiberId = _butler.get("skyNorms", visit=v).fiberId
            #
            # Read the fiberIds directly:  reading the whole PfsConfig takes ~0.7s (and readSkyNorms reads it
            # again)
            #
            with astropy.io.fits.open(_butler.getURI("pfsConfig", visit=v).ospath, memmap=False) as fd:
                design = fd[1].data             # the CONFIG HDU
                pfcFiberId = design["fiberId"][design["targetType"] != TargetType.ENGINEERING]
            if pfcFiberId.max() > snFiberId.max():
                partial.append(v)
        if partial:
            print(f"{name}: skipping visits {partial}:  their skyNorms don't cover the pfsConfig's fibres")
        visits = np.array([v for v in visits if v not in partial])

        if len(visits) == 0:
            print(f"{name}: no skyNorms in {c}")
            continue

        ffs = FiberFluxSet(name, visits, pfi, gfm, butlerName=c)
        ffs.readSkyNorms(_butler)
        #
        # Only use each visit's SKY fibres:  MeasureSkyNormsTask measures every fibre, but objects contaminate
        # the others. Also keep the HOME fibres of on-sky cobraHome visits (see "Sky at home");  the
        # comparison uses only SKY fibres
        #
        isSky = np.array([np.isin(pfc.targetType, [TargetType.SKY,
                                                   TargetType.HOME]) for pfc in ffs.pfsConfigs])
        ffs.rawFluxes[~isSky] = np.nan
        ffs.rawFluxesNorm[~isSky] = np.nan

        if quartzArm:
            reference = getQuartzReference(ffs, butlers["drp"], quartzArm)
            print(f"{name}: quartz references for "
                  f"{np.isfinite(reference).any(axis=1).sum()}/{len(ffs.visits)} visits")
            ffs.rawFluxes = ffs.rawFluxes/reference
            ffs.rawFluxesNorm = ffs.rawFluxesNorm/reference

        # skyNorms are already normalised per visit
        ffs.finalize(correctByHomeFlux=False, correctByLamp=False)

        print(f"{ffs.fluxId}: {len(ffs.visits)} visits, {len(ffs.fiberId)} fibres")


from scipy.optimize import least_squares  # noqa: E402


class FiberFluxModel:
    """A class to capture a model of the positional variation of the flux going down a cobra

    If lnFlux is True the model was fitted to ln(flux), i.e. it's multiplicative:  flux = h(1 + s)[(1 +
    delta)], and calling it returns ln of the flux;  use getRelativeThroughput and getHomeOffsets for the
    deviations s and delta
    """
    _ncall = 0
    lnFlux = False           # set by the fit cell

    def __init__(self, coeffs, order, home=None, runNames=None, homeOffsets=None, pureHarmonics=1):
        """
        coeffs: the model's coefficients
        order: order of the model
        home: (theta, phi) of the cobra's home position (degrees);  required if runNames is not None
        runNames: if not None, the model is the home flux for each run plus a model that's zero at home, and
                  coeffs are [home flux for each run in runNames, model coefficients]
        homeOffsets: dict mapping a label to the offset of the cobraHome exposures with that label from the
                  model (see FitPatrolRegion);  None if not fitted
        pureHarmonics: the highest harmonic of the terms in theta alone and phi alone (see designMatrix)
        """
        nCoeff = 1 + 4*(1 + order*(order - 1)//2) + 4*(pureHarmonics - 1)
        if runNames is not None:
            assert home is not None, "Please specify home when using runNames"
            nCoeff += len(runNames) - 1
        assert len(coeffs) == nCoeff

        self.coeffs = coeffs
        self.order = order
        self.home = home
        self.runNames = runNames
        self.homeOffsets = homeOffsets
        self.pureHarmonics = pureHarmonics
        self._ncall_break = -508  # call pdb when cls._ncall == self._ncall_break

    @property
    def runOffsets(self):
        """The home flux for each run (a dict indexed by run), or None if we don't have per-run home fluxes"""
        if self.runNames is None:
            return None

        return dict(zip(self.runNames, self.coeffs[:len(self.runNames)]))

    def __call__(self, theta, phi, runs=None, homeLabels=None):
        """Evaluate the model at the points (theta, phi) [may be numpy arrays]
        theta: angle of body rotation (degrees)
        phi: angle of arm rotation (degrees)
        runs: the run of each point (ignored unless we have per-run home fluxes).  If None, return the model
              relative to the home flux (i.e. zero at home)
        homeLabels: the home-offset label of each point (None for points that aren't cobraHome exposures);
              if provided, add the fitted offsets of the cobraHome exposures
        """
        FiberFluxModel._ncall += 1

        if self._ncall == self._ncall_break:
            import pdb
            pdb.set_trace()

        A = self.designMatrix(theta, phi, self.order, self.pureHarmonics)
        if self.runNames is None:
            model = A @ self.coeffs
        else:
            nRun = len(self.runNames)
            model = (A[..., 1:] - self.designMatrix(*self.home, self.order,
                                                    self.pureHarmonics)[1:]) @ self.coeffs[nRun:]

            if runs is not None:
                runOffsets = self.runOffsets
                model = model + np.array([runOffsets.get(r, np.nan)
                                          for r in np.ravel(runs)]).reshape(np.shape(runs))

        if homeLabels is not None and self.homeOffsets:
            offsets = [0.0 if lab is None else self.homeOffsets.get(lab,
                                                                    np.nan) for lab in np.ravel(homeLabels)]
            model = model + np.array(offsets).reshape(np.shape(homeLabels))

        return model

    @staticmethod
    def designMatrix(theta, phi, order, pureHarmonics=1):
        """Return the design matrix A, so that the model is A @ coeffs

        theta: angle of body rotation (degrees)
        phi: angle of arm rotation (degrees)
        order: order of the model
        pureHarmonics: the highest harmonic of the terms in theta alone and phi alone.  1 gives the original
                 basis (a constant, sin/cos theta, cos/sin phi, and the cross terms);  2 appends
                 cos/sin 2theta and cos/sin 2phi (which the cross terms can't make, as the model is linear)

        The last dimension of A runs over the coefficients
        """
        theta = np.deg2rad(theta)
        phi = np.deg2rad(phi)

        columns = [np.ones_like(theta), np.sin(theta), np.cos(theta), np.cos(phi), np.sin(phi)]

        for it in range(1, order + 1):
            for ip in range(1, order + 1):
                if it + ip <= order:
                    ct = np.cos(it*theta)
                    st = np.sin(it*theta)
                    cp = np.cos(ip*phi)
                    sp = np.sin(ip*phi)
                    columns += [ct*cp, ct*sp, st*cp, st*sp]

        # appended, so as not to change the meaning of the other coefficients
        for k in range(2, pureHarmonics + 1):
            columns += [np.cos(k*theta), np.sin(k*theta), np.cos(k*phi), np.sin(k*phi)]

        return np.stack(columns, axis=-1)


class FitPatrolRegion:
    """Fit a FiberFluxModel to the fluxes as a position of (theta, phi) within a patrol region"""

    def __init__(self, fluxes, theta, phi, order=2, nclip=4, runs=None, home=None, homeLabels=None,
                 pureHarmonics=1):
        """Fit a model of a single cobra's (mis)alignment
        fluxes: flux at the positions (theta, phi) for a series of visits
        theta, phi: positions of measurements (degrees)
        nclip: number of sigma to clip outliers (if > 0)
        runs: the run of each measurement.  If not None, fit a separate home flux for each run, and a
              model that's shared by all runs and is zero at home
        home: (theta, phi) of the cobra's home position (degrees);  required if runs is not None
        homeLabels: for each measurement, None, or a label if it's a cobraHome exposure.  If not None, fit
              an offset of the cobraHome exposures from the patrol-region model for each label
              (the flux at the hard stops differs by ~1% from the smooth patrol-region surface)
        pureHarmonics: the highest harmonic of the terms in theta alone and phi alone (see
        FiberFluxModel.designMatrix)
        """
        self.nclip = nclip
        self.order = order   # needed by resetData
        self.pureHarmonics = pureHarmonics

        if runs is None:
            self.runs = None
            self.runNames = None
        else:
            if home is None:
                raise RuntimeError("Please specify home when using runs")

            self.runs = np.asarray(runs, dtype=object)
            # in order of appearance
            self.runNames = list(dict.fromkeys(r for r in self.runs if r is not None))
        self.home = home

        if homeLabels is None:
            self.homeLabels = None
            self.homeNames = []
        else:
            self.homeLabels = np.asarray(homeLabels, dtype=object)
            self.homeNames = list(dict.fromkeys(lab for lab in self.homeLabels if lab is not None))

        self.resetData(fluxes, theta, phi)

    def resetData(self, fluxes, theta, phi):
        # not normalised;  the constant term (or per-run home flux) sets the level
        self.fluxes = fluxes.copy()
        self.theta = theta.copy()
        self.phi = phi.copy()
        self.A = self.designMatrix()

    def __call__(self, coeffs, fluxes=None):
        """Return the residuals (data - model) at the points we can fit (see isGood)"""
        if fluxes is None:
            fluxes = self.fluxes

        good = self.isGood(fluxes)
        if not good.any():
            raise ValueError("No usable data")

        return fluxes[good] - self.A[good] @ coeffs

    @property
    def nCoeff(self):
        """The number of coefficients in the model"""
        n = 1 + 4*(1 + self.order*(self.order - 1)//2) + 4*(self.pureHarmonics - 1)
        if self.runNames is not None:
            n += len(self.runNames) - 1

        return n + len(self.homeNames)

    def designMatrix(self):
        """Return the design matrix for our data

        If we're fitting a home flux for each run, the first columns pick out the runs, and the rest are the
        model terms with their values at home subtracted (so the model's equal to the run's home flux at home)

        If we're fitting home offsets, the last columns pick out the cobraHome exposures with each label
        """
        A = FiberFluxModel.designMatrix(self.theta, self.phi, self.order, self.pureHarmonics)
        if self.runNames is not None:
            assert len(self.runs) == len(self.theta)

            Ahome = FiberFluxModel.designMatrix(*self.home, self.order, self.pureHarmonics)
            isRun = np.array([[r == name for name in self.runNames] for r in self.runs], dtype=float)
            A = np.hstack([isRun, A[:, 1:] - Ahome[1:]])

        if self.homeNames:
            assert len(self.homeLabels) == len(self.theta)

            isHome = np.array([[lab == name for name in self.homeNames] for lab in self.homeLabels],
                              dtype=float)
            A = np.hstack([A, isHome])

        return A

    def initialGuess(self):
        """Return an initial guess at the coefficients:  the median flux (of each run), and a flat model"""
        x0 = np.zeros(self.nCoeff)

        good = self.isGood(self.fluxes)
        if not good.any():
            return x0

        if self.runNames is None:
            x0[0] = np.median(self.fluxes[good])
        else:
            for i, r in enumerate(self.runNames):
                sel = good & (self.runs == r)
                x0[i] = np.median(self.fluxes[sel if sel.any() else good])

        return x0

    def makeModel(self, coeffs):
        """Return a FiberFluxModel with the fitted coefficients

        The home flux is NaN for any run with no usable data, as it's undetermined;  ditto for home offsets
        """
        coeffs = np.array(coeffs, dtype=float)
        good = self.isGood(self.fluxes)

        if self.runNames is not None:
            for i, r in enumerate(self.runNames):
                if not np.any(good & (self.runs == r)):
                    coeffs[i] = np.nan

        homeOffsets = None
        if self.homeNames:
            nHome = len(self.homeNames)
            homeOffsets = {}
            for name, value in zip(self.homeNames, coeffs[-nHome:]):
                homeOffsets[name] = value if np.any(good & (self.homeLabels == name)) else np.nan
            coeffs = coeffs[:-nHome]

        return FiberFluxModel(coeffs, self.order, home=self.home, runNames=self.runNames,
                              homeOffsets=homeOffsets,
                              pureHarmonics=self.pureHarmonics)

    def isGood(self, fluxes):
        """Return the points that we can fit"""
        return np.isfinite(fluxes) & np.isfinite(self.A).all(axis=1)

    def jacobian(self, coeffs, fluxes=None):
        """Return the Jacobian of self(coeffs);  constant, as the model's linear in coeffs"""
        if fluxes is None:
            fluxes = self.fluxes

        return -self.A[self.isGood(fluxes)]


def getRunLabelsByMonth(ffs, ffs_fit):
    """Return the run label (as in ffs_fit.runs, e.g. "Run 24 (2025-09)") of each of ffs's visits, matched by
    the month of the visit's day_obs (ffs.dayObs);  None for visits in a month with no labelled run
    """
    labelOfMonth = {}
    for label in set(r for r in ffs_fit.runs if r is not None):
        match = re.search(r"\((\d{4})-(\d{2})\)", label)
        if match:
            labelOfMonth[(int(match.group(1)), int(match.group(2)))] = label

    return [labelOfMonth.get((int(d)//10000, int(d)//100 % 100)) for d in ffs.dayObs]


def fitFiberFluxModels(ffs_fit, fids, *, order=3, fitRunOffsets=True, offsetsPer="night", pureHarmonics=2,
                       fitLnFlux=True, minBlackSpotDistance=1.2, excludeRotated=True, homeOffsetPer="all",
                       excludePlaceholderAngles=True, skipBroken=True, method="trf", lsqKwargs=None,
                       excludeVisits=None, store=True, verbose=True):
    """Fit a FiberFluxModel to each of fids in the FiberFluxSet ffs_fit;  return a dict {fiberId: model or
    None}

    The arguments are the fit cell's settings (see there).  excludeVisits is a boolean array of visits not to
    fit (e.g. held out for cross-validation).  If store, set ffs_fit.ffm (and remember the settings on ffs_fit
    for makeDerivedFluxSet, deleting any derived sets from an earlier fit);  otherwise leave ffs_fit unchanged
    """
    lsqKwargs = dict(loss="cauchy", f_scale=0.003) if lsqKwargs is None else lsqKwargs
    thetaHome, phiHome = ffs_fit.getHomeAngles()
    homeLabels = ffs_fit.getHomeLabels(homeOffsetPer)
    excludedVisits = ffs_fit.isRotated() if excludeRotated else np.zeros(len(ffs_fit.visits), dtype=bool)
    if excludeVisits is not None:
        excludedVisits = excludedVisits | np.asarray(excludeVisits, dtype=bool)
    with np.errstate(invalid="ignore"):   # NaN distances are unknown positions, which aren't fitted anyway
        nearBlackSpot = (ffs_fit.getBlackSpotDistances(blackSpots) < minBlackSpotDistance
                         if minBlackSpotDistance else
                         np.zeros(ffs_fit.fluxes.shape, dtype=bool))
    #
    # Some pfsConfigs report theta = phi = 0 exactly for cobras whose positions weren't known (e.g. edge
    # cobras that weren't moved);  they're placeholders, not positions (the cobras are probably at home)
    #
    placeholderAngles = ((ffs_fit.thetas == 0) & (ffs_fit.phis == 0) if excludePlaceholderAngles else
                         np.zeros(ffs_fit.fluxes.shape, dtype=bool))
    #
    # Broken cobras and fibres (see skipBroken in the fit cell).  We skip fibres that are BROKENCOBRA in any
    # visit, BROKENFIBER or BLOCKED in every visit, or whose cobras are uncalibrated (tht0 = tht1 = 0:  their
    # angles are meaningless); and we don't fit points that are BROKENFIBER or BLOCKED (no light:  e.g. fibres
    # 94-122 and 2337-2364 are BLOCKED, at ~4% of their usual flux, in all of Run 29;  2080 is BROKENFIBER in
    # Runs 29-30 only)
    #
    fiberStatus = np.array([pfc.fiberStatus for pfc in ffs_fit.pfsConfigs])
    brokenCobra = np.any(fiberStatus == FiberStatus.BROKENCOBRA, axis=0)
    noLight = (fiberStatus == FiberStatus.BROKENFIBER) | (fiberStatus == FiberStatus.BLOCKED)
    brokenFiber = np.all(noLight, axis=0)
    cids = ffs_fit.gfm.fiberIdToCobraId(ffs_fit.pfsConfigs[0].fiberId) - 1
    uncalibrated = (ffs_fit.pfi.calibModel.tht0[cids] == 0) & (ffs_fit.pfi.calibModel.tht1[cids] == 0)
    runs = ffs_fit.getOffsetLabels(offsetsPer) if fitRunOffsets else None

    if store:
        #
        # Remember how we fitted, for makeDerivedFluxSet;  and delete any derived sets from an earlier fit
        #
        ffs_fit.offsetsPer = offsetsPer if fitRunOffsets else None
        ffs_fit.fitLnFlux = fitLnFlux
        ffs_fit.homeOffsetPer = homeOffsetPer
        for k in FiberFluxSet.lookup():
            if k.endswith(f"_{ffs_fit.fluxId}Model"):
                del FiberFluxSet[k]

    models = {}
    for fid in fids:
        if verbose:
            print(f"Fitting {f'\"{ffs_fit.fluxId}\"':11}  fiberId: {fid:4d}", end='\r', flush=True)

        ind = np.where(ffs_fit.pfsConfigs[0].fiberId == fid)[0][0]

        if skipBroken and (brokenCobra[ind] or brokenFiber[ind] or uncalibrated[ind]):
            models[fid] = None
            if verbose and len(fids) == 1:
                why = ("BROKENCOBRA in at least one visit" if brokenCobra[ind] else
                       "BROKENFIBER or BLOCKED in every visit" if brokenFiber[ind] else
                       "an uncalibrated cobra")
                print(f"fiberId {fid} is {why};  not fitting it")
            continue

        flux = np.where(excludedVisits | nearBlackSpot[:, ind] | placeholderAngles[:, ind] |
                        (noLight[:, ind] if skipBroken else False), np.nan, ffs_fit.fluxes[:, ind])
        if fitLnFlux:
            with np.errstate(invalid="ignore", divide="ignore"):
                flux = np.log(np.where(flux > 0, flux, np.nan))

        func = FitPatrolRegion(flux, ffs_fit.thetas[:, ind], ffs_fit.phis[:, ind],
                               order=order, nclip=0, runs=runs,
                               home=(thetaHome[ind], phiHome[ind]) if fitRunOffsets else None,
                               homeLabels=homeLabels, pureHarmonics=pureHarmonics)
        try:
            ret = least_squares(func, func.initialGuess(), method=method, jac=func.jacobian, **lsqKwargs)
        except ValueError as e:
            if verbose:
                print(f"fiberId {fid} failed: {e}")
            models[fid] = None
            continue

        models[fid] = func.makeModel(ret.x)
        models[fid].lnFlux = fitLnFlux

    if verbose:
        print()
    if store:
        if not hasattr(ffs_fit, "ffm") or ffs_fit.ffm is None:
            ffs_fit.ffm = {}
        ffs_fit.ffm.update(models)

    return models


def getRelativeThroughput(model, theta, phi):
    """Return the model's relative throughput s at (theta, phi):  the throughput relative to home, minus 1 (0
    at home)

    For a model fitted to the flux (model.lnFlux False) this is the additive model, which is (nearly) the same
    """
    value = model(theta, phi)
    return np.expm1(value) if model.lnFlux else value


def getHomeOffsets(model, runLabels):
    """Return the model's home offset (delta) for each of runLabels:  the home flux relative to the surface at
    home, minus 1;  NaN if it wasn't measured for that run.  If the model has a single offset for all runs
    (homeOffsetPer = "all"), return it for every label (including None)
    """
    homeOffsets = model.homeOffsets or {}
    if "all" in homeOffsets:   # one offset for every run (homeOffsetPer = "all")
        delta = np.full(len(runLabels), homeOffsets["all"])
    else:
        delta = np.array([homeOffsets.get(r, np.nan) if r is not None else np.nan for r in runLabels])
    return np.expm1(delta) if model.lnFlux else delta


def makeDerivedFluxSet(fluxId):
    """Make (and cache) a FiberFluxSet derived from the models fitted to another set

    fluxId:  "{baseFluxId}Model_{fitFluxId}Model":  1 + the model's relative throughput (1 + s) at each point,
                                                    to compare with the Normalised data (for quartz-referenced
                                                    skyNorms, (1 + s)/(1 + delta_run));  or
             "{baseFluxId}Residuals_{fitFluxId}Model":  data - model (data/model - 1 if fitted to ln(flux)),
             or "{baseFluxId}Normalised_{fitFluxId}Model":  1 + data - (night and home offsets), i.e. 1 + s +
                                                         residual (data/(night and home offsets) if fitted to
             ln(flux)) where the models are FiberFluxSet.lookup(fitFluxId).ffm, and the data are
             FiberFluxSet.lookup(baseFluxId)

    Sets without night labels (e.g. skyNorms) aren't given night or home offsets:  their residuals are data -
    s, and their normalised data are just the data.  For skyNorms referenced to the night's home quartz
    exposures (see getQuartzReference), which are 1 + s - delta_run, the residuals are data - (s - delta_run),
    where the home offset delta_run is taken from the run in the same month;  NaN for months with no measured
    offset. Returns None if fluxId isn't of this form.

    The fit cell deletes the derived sets for its fitFluxId when it runs, so they're never stale
    """
    match = re.fullmatch(r"(.+)(Residuals|Normalised|Model)_(.+)Model", fluxId)
    if match is None:
        return None
    baseFluxId, what, fitFluxId = match.groups()

    ffs = FiberFluxSet.lookup(baseFluxId)
    ffs_fit = FiberFluxSet.lookup(fitFluxId)
    if not ffs_fit.ffm:
        raise RuntimeError(f"No models have been fitted to {fitFluxId};  please run the fit cell")

    offsetsPer = getattr(ffs_fit, "offsetsPer", None)
    offsetLabels = None if offsetsPer is None else ffs.getOffsetLabels(offsetsPer)
    if offsetLabels is not None and all(lab is None for lab in offsetLabels):   # e.g. skyNorms:  no nights
        offsetLabels = None
    homeOffsetPer = getattr(ffs_fit, "homeOffsetPer", None)
    homeLabels = None if offsetLabels is None else ffs.getHomeLabels(homeOffsetPer)

    skyRuns = getRunLabelsByMonth(ffs, ffs_fit) if getattr(ffs, "quartzVisits", None) is not None else None

    values = np.full_like(ffs.fluxes, np.nan)
    for j, fid in enumerate(ffs.pfsConfigs[0].fiberId):
        model = ffs_fit.ffm.get(fid)
        if model is None:
            continue
        theta, phi, flux = ffs.thetas[:, j], ffs.phis[:, j], ffs.fluxes[:, j]
        if what == "Model":
            rel = getRelativeThroughput(model, theta, phi)
            if skyRuns is not None:   # quartz-referenced skyNorms
                delta = getHomeOffsets(model, skyRuns)
                rel = (rel - delta)/(1 + delta)
            values[:, j] = 1 + rel
            continue
        full = model(theta, phi, runs=offsetLabels, homeLabels=homeLabels)
        if model.lnFlux:
            if offsetLabels is None:          # e.g. skyNorms:  no night or home offsets;  compare with s
                full = getRelativeThroughput(model, theta, phi)
                if skyRuns is not None:       # quartz-referenced skyNorms:  (1 + s)/(1 + delta_run) - 1
                    delta = getHomeOffsets(model, skyRuns)
                    full = (full - delta)/(1 + delta)
                values[:, j] = flux - full if what == "Residuals" else flux
            elif what == "Residuals":
                values[:, j] = flux/np.exp(full) - 1
            elif model.runNames is None:
                values[:, j] = flux
            else:
                values[:, j] = flux/np.exp(full - model(theta, phi))   # remove the night and home offsets
            continue
        if skyRuns is not None:   # quartz-referenced skyNorms:  1 + s - delta_run
            full = full - getHomeOffsets(model, skyRuns)
        if what == "Residuals":
            values[:, j] = flux - full
        elif offsetLabels is None or model.runNames is None:
            values[:, j] = flux
        else:
            values[:, j] = 1 + flux - (full - model(theta, phi))   # remove the night and home offsets

    derived = FiberFluxSet(fluxId, visits=ffs.visits)
    derived.fluxes = values
    return derived


#
# The settings of the notebook's fit cell
#
order = 3
fitRunOffsets = True   # fit a home flux for each run (or night), and a model that's zero at home
offsetsPer = "night"   # fit a home flux per "run" or per "night"
pureHarmonics = 2      # highest harmonic of the terms in theta alone and phi alone (1: the original basis)
fitLnFlux = True       # fit ln(flux), i.e. a multiplicative model:  flux = h(1 + s)[(1 + delta) at home]
# mm; don't fit points closer than this to any black spot (still calculate their residuals); None: no cut
minBlackSpotDistance = 1.2
# don't fit visits with the rotator away from 0 or away from the zenith (still calculate their residuals)
excludeRotated = True
# don't fit points whose pfsConfig angles are exactly (0, 0):  unknown positions (still calculate their
# residuals)
excludePlaceholderAngles = True
# fit the offset of the cobraHome exposures from the model: "all" (one per fibre), "run", or None. It changes
# from run to run by 0.055% rms beyond the noise (cf. 0.21% rms over fibres; Run 26's is 0.80 times the
# others'), and the sky follows the per-run values better, so "run"
homeOffsetPer = "run"
# don't fit fibres that are BROKENCOBRA in any visit (the pfsConfigs don't flag all broken cobras in every
# visit;  e.g. 2184 and 745 aren't BROKENCOBRA in Run 24), BROKENFIBER or BLOCKED in every visit, or with
# uncalibrated cobras;  and don't fit points that are BROKENFIBER or BLOCKED (no light)
skipBroken = True


# Parameters for fitting
kwargs = {}
method = "trf"
# f_scale:  the Cauchy loss scale (in ln flux).  0.003 is best in cross-validation (typical held-out error
# 0.175% v. 0.220% for 0.02);  a looser scale lets ~1% dust dips drag the smooth model down (and makes
# spurious "bumps")
kwargs = dict(loss="huber" if False else "cauchy", f_scale=0.003)


def fitCombo(fitFluxId="combo r", fids=None):
    """Fit the (theta, phi) models to the FiberFluxSet fitFluxId with the notebook's settings (fids:  the
    fibres to fit;  None, all of them)"""
    if fids is None:
        fids = FiberFluxSet.lookup(FiberFluxSet.lookup()[0]).pfsConfigs[0].fiberId
    ffs_fit = FiberFluxSet.lookup(fitFluxId)
    fitFiberFluxModels(ffs_fit, fids, order=order, fitRunOffsets=fitRunOffsets, offsetsPer=offsetsPer,
                       pureHarmonics=pureHarmonics, fitLnFlux=fitLnFlux,
                       minBlackSpotDistance=minBlackSpotDistance, excludeRotated=excludeRotated,
                       homeOffsetPer=homeOffsetPer, excludePlaceholderAngles=excludePlaceholderAngles,
                       skipBroken=skipBroken, method=method, lsqKwargs=kwargs)


def fitComboWithVisitOffsets(fitFluxId="combo r", fids=None, nIter=2, minPoints=50):
    """Claude: fitCombo, then remove a per-visit, per-spectrograph offset and refit, nIter times

    The per-visit lamp normalisation (divideByLamp) uses the broken cobras' fibres, which can move (e.g. in
    ENG_DATA-9, and less often in Runs 26-30) or jump for unknown reasons (e.g. spectrograph 4 in ENG_DATA-9);
    this replaces it by each visit's median residual from the model in each spectrograph (data/model - 1;
    fitted fibres, finite residuals, not rotated, at least minBlackSpotDistance from a black spot, at least
    minPoints per visit and spectrograph), made zero-mean per night and spectrograph so that it doesn't trade
    off against the per-night offsets.  The fluxes of fitFluxId are divided by (1 + offset) in place, and the
    accumulated offsets are saved as ffs.visitSpectrographOffsets (nVisit, nSpectrograph;  columns are
    spectrographs 1..4).  Opt-in:  fitCombo is unchanged
    """
    ffs = FiberFluxSet.lookup(fitFluxId)
    spectrograph = np.asarray(ffs.pfsConfigs[0].spectrograph)
    sms = np.arange(1, 5)
    total = np.zeros((len(ffs.visits), len(sms)))
    nights = np.asarray(ffs.nights)
    for it in range(nIter + 1):
        fitCombo(fitFluxId, fids)
        if it == nIter:
            break
        R = np.asarray(FiberFluxSet.lookup(f"{fitFluxId}Residuals_{fitFluxId}Model").fluxes, dtype=float)
        fitted = np.array([ffs.ffm.get(f) is not None for f in ffs.pfsConfigs[0].fiberId])
        with np.errstate(invalid="ignore"):
            use = (np.isfinite(R) & fitted[None, :] & ~ffs.isRotated()[:, None]
                   & ~(ffs.getBlackSpotDistances(blackSpots) < (minBlackSpotDistance or 0)))
        off = np.full(total.shape, np.nan)
        for k, sm in enumerate(sms):
            inSpec = spectrograph == sm
            for i in range(len(ffs.visits)):
                ok = use[i] & inSpec
                if ok.sum() >= minPoints:
                    off[i, k] = np.median(R[i, ok])
            for n in np.unique(nights):
                inNight = nights == n
                off[inNight, k] -= np.nanmedian(off[inNight, k])
        off = np.where(np.isfinite(off), off, 0.0)
        for k, sm in enumerate(sms):
            ffs.fluxes[:, spectrograph == sm] /= 1 + off[:, k][:, None]
        total = (1 + total)*(1 + off) - 1
        print(f"\nfitComboWithVisitOffsets iteration {it + 1}:  offset rms by spectrograph (%) "
              + " ".join(f"{100*np.std(off[:, k]):.3f}" for k in range(len(sms))), flush=True)
    ffs.visitSpectrographOffsets = total
    return total
