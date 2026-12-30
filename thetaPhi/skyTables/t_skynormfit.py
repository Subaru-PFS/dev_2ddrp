"""Is each fibre's sky-line level a property of how the skyNorms are fitted?  Weights, rejection and total
flux

Each fibre's persistent sky-line level has a fibre-to-fibre pattern that, in the lab arcs, is the shape of the
fibre's line profile and not its line flux (t_shakawide.py, t_lsfshape.py).  MeasureSkyNormsTask fits one
scale per fibre with inverse-variance weights (the data's own variance, so ~ the line flux), after dropping
pixels with S/N < 5, a data/model ratio outside 0.5-2 or more than 10% from the fibre's median ratio, and
3-sigma outliers:  close to a peak-height measure.  Here the task's own code
(MeasureSkyNormsTask.runSpectrograph:  one sky model per spectrograph, the same continuum fits) is run on NVIS
of a run's science visits (r pfsArm from COLLECTION, the pfsConfig), and each fibre's scale computed four ways
from the same data and model (both less their continua):
  A  the task's skyNorm (check against the stored ones);  A2 the same rejections redone here (a check of the
     code);
  B1 the S/N cut only (no ratio rejection);  B2 the ratio rejection only (no S/N cut);  both with the task's
     clipping;
  B  inverse-variance weights, no rejection (only BAD/SAT/CR/NO_DATA pixels dropped);
  C  no weights, no rejection;
  D  total flux:  sum(data)/sum(model) over BAND, and over the whole arm (D2);
  E1 the ratio of sums, sum(data)/sum(model), over the pixels where the model is significant (model/sqrt(the
     spectrograph's median variance) > SNMODEL, the same pixels for every fibre):  every photon counts
     equally, so it measures the line flux, not the profile's shape;
  E2 the inverse-variance fit with that common variance (not each fibre's own), on the same pixels, no
     rejection: still core-weighted, without the data-variance bias;
  F6, F10  Alard-Lupton with a delta-function basis (kernelScale):  each fibre's data fitted as a kernel of
     half-width 6 or 10 pixels (coefficients linear in wavelength) convolved with the sky model, plus a cubic
     continuum term, over the pixels near significant lines, weights 1/(the spectrograph's median variance);
     the scale is the kernel's sum, so the profile's shape is fitted, not measured as flux;  F6's kernels are
     saved (F6kernel) for t_skykernels.py;
  ISOSEL=1 (environment):  F6's free kernels are fitted only to the pixels within +-ISOHALF nm (0.6) of the 13
     clean isolated OH lines (t_isolinekernel.py's SKYLINES), still against the sky model itself:  kernels for
     the sky model's own profile measured on isolated lines (t_skykernels.py INSUFFIX, then a fixed-kernel
     pass);
  PKSEL=1 (environment):  F6's free kernels fitted only to pixels within +-(KHALF + 2) of lines whose peak in
     the (continuum-less) sky model is in [PKLO, PKHI) counts, leaving out windows that touch a brighter peak:
     bright- and moderate-line kernels, for a brightness-dependent profile (brighter-fatter);  PKQ=1:  PKLO,
     PKHI are percentiles of the spectrograph's significant peaks' heights (the pfsArm's units aren't counts);
     PKWL=lo,hi:  only lines in that wavelength range (nm), to compare bright and moderate lines at the same
     wavelengths;
  FWD=1 (environment, with KFILE):  the forward-model sky (thetaPhiCalib/skyModelKernels.tex):  the sky model
     refitted, per visit and spectrograph, as a cubic spline in wavelength (knots every 0.8 pixel) such that
     each SKY fibre's data are s_f (K_f (x) m) with its fixed kernel K_f, alternating with the SKY fibres'
     scales (their mean fixed at 1);  then every fibre's scale with its fixed kernel against that m (FWDNAME,
     default FG), as KNAME's fit is against the task's m.  Also each fibre's line residual after sky
     subtraction, rms over the line pixels in units of the spectrograph's median noise, with the task's m
     (KNAME + "res") and the forward model's (FWDNAME + "res");
  G6 the scale alone, with each fibre's kernel fixed (one per run, from t_skykernels.py;  environment variable
     KFILE): the profile's shape is matched without fitting ~30 coefficients per visit;
  M6 as F6, but on the raw data and the whole model (continua included) each convolved with a compensated
     Mexican hat (mexicanHat, scale MHSIG pixels), with no continuum term:  convolution commutes, so the
     kernel is unchanged, and the filter removes any constant or linear continuum;  pixels within the filter's
     reach of a masked one aren't used.  With
     MHFIX, the fixed-kernel fit (KNAME) is done the same way (e.g. N6, from M6's kernels).
Then each of ln(X/A), median over visits, fine (less an order-4 polynomial in (x, y) and spectrograph
offsets), against the fibre's persistent sky-line level (skydecomp_TAGallCp2.npz, fine):  if X measures the
light and A the shape, ln(X/A) ~ -level (slope -1), and level + ln(X/A) is the level X would give.

SHIFTDEG (environment):  correct each fibre's wavelengths by its arc-measured shift first (t_arcshift.py).

Usage: t_skynormfit.py OUTDIR TAG COLLECTION [ARM [NVIS [NPROC]]]
"""
import os
import sys
import multiprocessing

import numpy as np

S, TAG, COLL = sys.argv[1:4]
ARM = sys.argv[4] if len(sys.argv) > 4 else "r"
NVIS = int(sys.argv[5]) if len(sys.argv) > 5 else 40
NPROC = int(sys.argv[6]) if len(sys.argv) > 6 else 12
BAND = {"r": (790, 900), "b": (550, 640)}[ARM]
WAYS = ["A", "A2", "B", "B1", "B2", "C", "D", "D2", "E1", "E2", "F6", "F10", "G6", "M6"]
ISOLINES = [892.209, 888.829, 896.054, 843.249, 840.148, 846.768, 799.554, 796.686, 894.585, 835.511, 850.715,
            841.755, 885.224]
# if >= 0, each fibre's wavelengths corrected by its arc-measured shift
SHIFTDEG = int(os.environ.get("SHIFTDEG", -1))
_SHIFTS = {}


def applyArcShift(arm, armName):
    """Each fibre's wavelengths corrected for its arc-measured line-position error d (pixels;  t_arcshift.py's
    arcshift_ARM30.npz, a polynomial of degree SHIFTDEG in lambda, clipped to the arc lines' range):  a line
    of wavelength l appears at pixel p(l) + d, so the wavelength at pixel p is wl(p) - d dwl/dp (as
    t_kernelsky_demo.py)"""
    if armName not in _SHIFTS:
        z = np.load(f"{S}/arcshift_{armName}30.npz")
        _SHIFTS[armName] = {int(f): (c, l0, h) for f, c, l0,
                            h in zip(z["fiberId"], z["coeffs"], z["lam0"], z["half"])}
    table = _SHIFTS[armName]
    wavelength = arm.wavelength.copy()
    for j, f in enumerate(arm.fiberId):
        entry = table.get(int(f))
        if entry is None:
            continue
        c, l0, h = entry
        coeff = c[SHIFTDEG, :SHIFTDEG + 1]
        if not np.all(np.isfinite(coeff)):
            continue
        wl = arm.wavelength[j]
        t = np.clip((wl - l0)/h, -1, 1)
        wavelength[j] = wl - np.polynomial.polynomial.polyval(t, coeff)*np.gradient(wl)
    arm.wavelength = wavelength


KFILE = os.environ.get("KFILE")      # G6:  fixed kernels (t_skykernels.py);  without it, G6 isn't computed
KNAME = os.environ.get("KNAME", "G6")  # the fixed-kernel result's name (e.g. H6 for kernels from the Ne arcs)
# also measure the kernels with a free amplitude per group of lines (groupedKernel)
GROUPED = bool(os.environ.get("GROUPED"))
# M6, N6:  "highpass" (delta less a broad Gaussian) or "mexican"
MHKIND = os.environ.get("MHKIND", "highpass")
MHSIG = float(os.environ.get("MHSIG", 15.0 if MHKIND == "highpass" else 2.5))   # its scale (pixels)
# the fixed-kernel fit (KNAME) on the Mexican-hat-filtered spectra, without a continuum
MHFIX = bool(os.environ.get("MHFIX"))
LINES = None                           # lineGroups(ARM), set in __main__ when GROUPED
if KNAME not in WAYS:
    WAYS.append(KNAME)
# set in __main__ before the workers fork:  {run: (nFib, 2, 13)}, {visit: run}
KERNELS, VISITRUN = {}, {}
LINEAR = True                          # F, G:  the kernel's wavelength term (not in b:  too few lines)
FPOLY = 3              # F:  order of the additive (continuum) polynomial
# F6:  the kernel's half-width in pixels (taps -KHALF..KHALF;  e.g. 15 for the LSF halo)
KHALF = int(os.environ.get("KHALF", "6"))
# F:  if > 0, a kernel per segment of the wavelength coordinate (KSEG equal segments)
KSEG = int(os.environ.get("KSEG", "0"))
# KSEGEDGES:  the segments' interior edges in the wavelength coordinate instead, e.g. "-0.8,0.8" (sets KSEG)
KSEGEDGES = np.array([float(x)
                      for x in os.environ["KSEGEDGES"].split(",")]) if os.environ.get("KSEGEDGES") else None
if KSEGEDGES is not None:
    KSEG = len(KSEGEDGES) + 1
# KFAM:  a kernel per line family instead (famap.py:  each pixel's family by wavelength;  the last row
# "other")
FAMMAP = None
# segments in wavelength (nm), the same in the fit and in the prototype:
if os.environ.get("KSEGNM"):
    _e = np.array([float(x) for x in os.environ["KSEGNM"].split(",")])        # interior edges, e.g. "743,857"
    FAMMAP = (_e, np.arange(len(_e) + 1), [f"seg{q}" for q in range(len(_e) + 1)])
    KSEG = len(_e) + 1
# KNODESNM:  a kernel at each of these wavelengths (nm), interpolated linearly between them (constant beyond
# the ends),
# instead of steps;  the prototype's segmentNodes
KNODES = None
if os.environ.get("KNODESNM"):
    KNODES = np.array([float(x) for x in os.environ["KNODESNM"].split(",")])
    KSEG = len(KNODES)
if os.environ.get("KFAM"):
    import famap
    FAMMAP = famap.familyMap(sys.argv[4] if len(sys.argv) > 4 else "r")
    KSEG = len(FAMMAP[2])
# KSMOOTH:  with KSEG, a penalty on the differences between neighbouring segments' taps, in units of the
# median diagonal
# of the taps' normal matrix (0:  independent segments);  a segment with few lines is pulled towards its
# neighbours
KSMOOTH = float(os.environ.get("KSMOOTH", "0") or 0)
# JOINT=1 (with KNODESNM or KSEG):  also each fibre's kernel for the run by one least-squares fit to all its
# visits:  per
# visit, F6's free fit gives the fibre's scale s_v and its residuals;  pixels beyond JCLIP (5) sigma of that
# fit are
# dropped, the kernel columns multiplied by s_v, the visit's continuum polynomial projected out (Schur
# complement) and
# the normal equations summed over the run's visits whose s_v is within MAXDEV (0.1) of the spectrograph's
# median;  solved
# per fibre, each node normalised to unit sum.  -> OUTDIR/kernels{JOUTTAG}_{ARM}{TAG}.npz (t_skykernels.py's
# format, plus
# kernelErr_RUN, the taps' errors before normalisation, and nVisit_RUN).  JSAVENE=1:  also save the summed
# normal equations
# (N_RUN, b_RUN, nVisit_RUN) to OUTDIR/jne{JOUTTAG}_{ARM}{TAG}.npz.  FONLY=1:  skip F10 and M6 (only F6 is
# needed).
JOINT = os.environ.get("JOINT") == "1"
JCLIP = float(os.environ.get("JCLIP", "5"))
JMAXDEV = float(os.environ.get("JMAXDEV", "0.1"))
FONLY = os.environ.get("FONLY") == "1"
# (the kernel array's rows:  KSEG of them)   # F, G:  the kernel's polynomial order in wavelength (1:  c + c'
# t;  2:  + c'' t^2)
KORDER = int(os.environ.get("KORDER", "1")) if KSEG == 0 else KSEG - 1
# G6 also with these continuum orders (G6qN;  -1, no polynomial, is G6qn)
GPOLYS = [int(x) for x in os.environ.get("GPOLYS", "").split(",") if x]
GQ = {n: f"G6q{'n' if n < 0 else n}" for n in GPOLYS}
WAYS += [w for w in GQ.values() if w not in WAYS]
FWD = bool(os.environ.get("FWD"))
FWDNAME = os.environ.get("FWDNAME", "FG")
if FWD:
    WAYS += [w for w in (FWDNAME, FWDNAME + "res", KNAME + "res") if w not in WAYS]
# E1, E2:  pixels where the sky model is significant, judged from the spectrograph's median variance
SNMODEL = 5.0
sys.argv = sys.argv[:2]


def rejectFit(d, m, var, bad, snCut, ratioCut, config):
    """the task's measureNormalizations with its rejections switched on or off:  the S/N cut (snCut) and the
    data/model ratio cuts (ratioCut:  outside minRatio-maxRatio, and more than rejectRatio from the fibre's
    median ratio);  then its iterations of clipping at config.rejection sigma and a final inverse-variance
    fit"""
    reject = bad.copy()
    with np.errstate(all="ignore"):
        if snCut:
            reject |= d/np.sqrt(var) < config.minSignalToNoise
        if ratioCut:
            ratio = d/m
            reject |= (ratio < config.minRatio) | (ratio > config.maxRatio)
            med = np.array([np.median(r[~j]) if np.any(~j) else np.nan for r, j in zip(ratio, reject)])
            reject |= np.abs(ratio - med[:, None]) > config.rejectRatio

        def fit(rej):
            w = np.where(rej, 0.0, 1/np.where(rej, 1, var))
            dd, mm = np.where(rej, 0, d), np.where(rej, 0, m)
            return np.sum(w*dd*mm, axis=1)/np.sum(w*mm*mm, axis=1)
        for _ in range(config.iterations):
            f = fit(reject)
            reject |= np.abs(d - f[:, None]*m) > config.rejection*np.sqrt(var)
        return fit(reject)


# KDK:  fixed kernels on a grid of KDK nm (not whole pixels).
# KABS:  the kernels' wavelength term in absolute wavelength, t = (lambda - lambda0)/half-width (nm), the same
# for every fit
# (so kernels transfer between sources, e.g. Ne to sky);  KSHAPE:  a fixed kernel's wavelength term made to
# sum to zero
# (c' less (sum c') c), so the kernel sums to 1 at every wavelength:  only its shape is transferred, not a
# colour term
TABS = {"r": (800.0, 170.0), "b": (515.0, 135.0)}


# The free kernel fit's form (environment):
# KBASIS:  delta (default:  a free tap per pixel), sym (symmetric taps, k_j = k_-j), or gh (Gauss-Hermite
# functions of
# two widths, KGH = "sigma1:order1,sigma2:order2" in pixels, default "0.8:4,2.0:2", sampled at the taps);
# KZERO:   if set, each kernel's first moment is constrained to zero (a Lagrange multiplier), for the constant
# and the
# wavelength terms alike:  the wavelength solution defines each line's centroid, so the kernel mustn't shift
# it;
# KRIDGE:  a ridge penalty pulling the taps |j| >= 2 towards zero, in units of a tap's own normal-matrix
# diagonal
def kernelBasis(H):
    """the taps (2H + 1) as linear combinations of the basis functions:  B (2H + 1, nBasis)"""
    j = np.arange(-H, H + 1).astype(float)
    kind = os.environ.get("KBASIS", "delta")
    if kind == "delta":
        return np.eye(len(j))
    if kind == "sym":
        B = [np.where(j == 0, 1.0, 0.0)] + [np.where(np.abs(j) == q, 1.0, 0.0) for q in range(1, H + 1)]
        return np.array(B).T
    if kind == "gh":
        from numpy.polynomial.hermite_e import hermeval
        B = []
        for item in os.environ.get("KGH", "0.8:4,2.0:2").split(","):
            sigma, order = item.split(":")
            sigma, order = float(sigma), int(order)
            for n in range(order + 1):
                coeff = np.zeros(n + 1)
                coeff[n] = 1
                B.append(hermeval(j/sigma, coeff)*np.exp(-0.5*(j/sigma)**2))
        return np.array(B).T
    raise ValueError(f"Unknown KBASIS {kind}")


def solveKernel(A, y, wt, nTap, nTerms, B):
    """weighted least squares for [basis coefficients for each of nTerms kernel terms, then the polynomial],
    with
    KZERO's zero-first-moment constraints and KRIDGE's penalty;  returns the taps (nTerms, nTap) and all
    coefficients"""
    nB = B.shape[1]
    Aw = A*wt[:, None]
    N = Aw.T @ Aw
    rhs = Aw.T @ (y*wt)
    nPar = N.shape[0]
    j = np.arange(nTap) - nTap//2
    ridge = float(os.environ.get("KRIDGE", 0) or 0)
    if ridge > 0:
        outer = np.diag((np.abs(j) >= 2).astype(float))
        P = B.T @ outer @ B
        scale = np.median(np.diag(N)[:nB*nTerms])
        for q in range(nTerms):
            sl = slice(q*nB, (q + 1)*nB)
            N[sl, sl] += ridge*scale*P
    cons = []
    if os.environ.get("KZERO"):
        g = j @ B
        for q in range(nTerms):
            row = np.zeros(nPar)
            row[q*nB:(q + 1)*nB] = g
            cons.append(row)
    if cons:
        C = np.array(cons)
        K = np.block([[N, C.T], [C, np.zeros((len(C), len(C)))]])
        sol = np.linalg.lstsq(K, np.r_[rhs, np.zeros(len(C))], rcond=None)[0][:nPar]
    else:
        sol = np.linalg.lstsq(N, rhs, rcond=None)[0]
    taps = np.array([B @ sol[q*nB:(q + 1)*nB] for q in range(nTerms)])
    return taps, sol


def kernelScale(d, m, sel, vmed, wl, H, poly=FPOLY, linear=True, fixed=None, joint=None):
    """Alard-Lupton with a delta-function basis:  for each fibre, fit  d = sum_j (c_j + c'_j t) m(x - j) +
    poly(x),  j = -H..H, t the wavelength scaled to [-1, 1] about the flux-weighted mean of the selected
    pixels (no t term if not linear), over the pixels sel (near significant lines), weights 1/vmed;  the scale
    is sum_j c_j, the kernel's sum (the flux ratio, whatever the kernel's shape) at that mean wavelength (at
    lambda0 with KABS).
    With fixed (nF, 2, 2H + 1:  each fibre's kernel, c and c', normalised to sum c = 1;  NaN for none), only
    the scale and the polynomial are fitted:  d = s (fixed kernel (x) m) + poly(x).
    joint (a dict, KSEG > 0 only):  filled with {fibre index: (N, b, s)}, the fibre's normal equations for the
    kernel taps (KSEG*(2H + 1)) with the continuum polynomial projected out, the columns scaled by its scale
    s, over the pixels within JCLIP sigma of this free fit (JOINT)
    Returns (scales, kernels (nF, 2, 2H + 1) as fitted, NaN where there was no fit)"""
    nF, nP = d.shape
    shifts = np.arange(-H, H + 1)
    out = np.full(nF, np.nan)
    kern = np.full((nF, KORDER + 1, len(shifts)), np.nan)
    x = np.linspace(-1, 1, nP)
    for i in range(nF):
        use = sel[i] & np.isfinite(d[i]) & np.isfinite(m[i])
        if use.sum() < 10*len(shifts):
            continue
        mi = np.nan_to_num(m[i])
        cols = [np.roll(mi, j) for j in shifts]                  # m(x - j)
        w = wl[i]
        if os.environ.get("KABS"):
            t = (w - TABS[ARM][0])/TABS[ARM][1]
        else:
            with np.errstate(all="ignore"):
                wmean = np.sum(np.where(use, mi*w, 0))/np.sum(np.where(use, mi, 0))
            t = (w - wmean)/(0.5*(np.nanmax(w[use]) - np.nanmin(w[use])))
        polyCols = [x**k for k in range(poly + 1)]
        wt = 1/np.sqrt(vmed[use])
        if fixed is not None:
            k = fixed[i]
            if not np.all(np.isfinite(k[0])):
                continue
            if os.environ.get("KDK"):
                # a kernel on a grid of KDK nm (e.g. t_isolinekernel2.py's):  the model shifted by fractional
                # pixels
                dk, kh = float(os.environ["KDK"]), k.shape[-1]//2
                disp = np.nanmedian(np.diff(w))
                # an exact (Fourier) fractional shift:  linear interpolation would smooth the ~3-pixel-wide
                # lines by an
                # amount depending on the shift
                fm, freq = np.fft.rfft(mi), np.fft.rfftfreq(nP)
                cols = [np.fft.irfft(fm*np.exp(-2j*np.pi*freq*j*dk/disp), n=nP) for j in range(-kh, kh + 1)]
            conv = np.sum([k[0, n]*c for n, c in enumerate(cols)], axis=0)
            if linear and np.all(np.isfinite(k[1])):
                k1 = k[1] - k[1].sum()*k[0]/k[0].sum() if os.environ.get("KSHAPE") else k[1]
                conv = conv + t*np.sum([k1[n]*c for n, c in enumerate(cols)], axis=0)
                for q in range(2, k.shape[0]):           # higher orders in wavelength (KORDER)
                    if np.all(np.isfinite(k[q])):
                        conv = conv + t**q*np.sum([k[q, n]*c for n, c in enumerate(cols)], axis=0)
            A = np.array([conv] + polyCols).T[use]
            c, *_ = np.linalg.lstsq(A*wt[:, None], d[i][use]*wt, rcond=None)
            out[i] = c[0]
            continue
        if KSEG > 0:
            if KNODES is not None:                     # hat functions at the nodes
                wc = np.clip(np.nan_to_num(w, nan=KNODES[0]), KNODES[0], KNODES[-1])
                lo = np.clip(np.searchsorted(KNODES, wc, side="right") - 1, 0, KSEG - 2)
                fr = (wc - KNODES[lo])/(KNODES[lo + 1] - KNODES[lo])
                wq = [np.where(lo == q, 1 - fr, 0) + np.where(lo == q - 1, fr, 0) for q in range(KSEG)]
            elif FAMMAP is not None:
                seg = FAMMAP[1][np.searchsorted(FAMMAP[0], np.nan_to_num(w), side="right")]
            else:
                seg = (np.clip(np.floor((np.asarray(t) + 1)*KSEG/2).astype(int), 0, KSEG - 1)
                       if KSEGEDGES is None
                       else np.searchsorted(KSEGEDGES, np.asarray(t), side="right"))
            if KNODES is None:
                wq = [(seg == q).astype(float) for q in range(KSEG)]
            A = np.array([c*wq[q] for q in range(KSEG) for c in cols] + polyCols).T[use]
            if KSMOOTH > 0:
                Aw = A*wt[:, None]
                N, rhs = Aw.T @ Aw, Aw.T @ (d[i][use]*wt)
                nT = KSEG*len(shifts)
                diag = np.diag(N)[:nT]
                scale = np.median(diag[diag > 0]) if np.any(diag > 0) else 1.0
                D = np.diff(np.eye(KSEG), axis=0)              # neighbouring segments' differences, per tap
                N[:nT, :nT] += KSMOOTH*scale*np.kron(D.T @ D, np.eye(len(shifts)))
                c = np.linalg.lstsq(N, rhs, rcond=None)[0]
            else:
                c, *_ = np.linalg.lstsq(A*wt[:, None], d[i][use]*wt, rcond=None)
            taps = c[:KSEG*len(shifts)].reshape(KSEG, len(shifts))
            sums = taps.sum(axis=1)
            present = np.array([np.any(wq[q][use] > 0.05) for q in range(KSEG)])
            if joint is not None and np.all(present):
                sv = np.mean(sums)
                nT = KSEG*len(shifts)
                keep = np.abs((d[i][use] - A @ c)*wt) < JCLIP          # this visit's outliers (unmasked CRs)
                if sv > 0 and keep.sum() > 2*A.shape[1]:
                    Aw = (A*wt[:, None])[keep]
                    Aw[:, :nT] *= sv
                    yw = (d[i][use]*wt)[keep]
                    Ak, Ap = Aw[:, :nT], Aw[:, nT:]
                    Nkk, Nkp, Npp = Ak.T @ Ak, Ak.T @ Ap, Ap.T @ Ap
                    bk, bp = Ak.T @ yw, Ap.T @ yw
                    if Ap.shape[1] > 0:
                        X = np.linalg.solve(Npp, np.c_[Nkp.T, bp])
                        Nkk, bk = Nkk - Nkp @ X[:, :-1], bk - Nkp @ X[:, -1]
                    joint[i] = (Nkk, bk, sv)
            taps[~present] = np.nan
            out[i] = np.nanmean(np.where(present, sums, np.nan))
            kern[i] = taps
            continue
        if os.environ.get("KBASIS",
                          "delta") != "delta" or os.environ.get("KZERO") or os.environ.get("KRIDGE"):
            B = kernelBasis(H)
            basisCols = [np.sum([B[n, b]*cols[n] for n in range(len(shifts))], axis=0)
                         for b in range(B.shape[1])]
            nTerms = 1 + (KORDER if linear else 0)
            A = np.array(basisCols
                         + ([c*t**q for q in range(1, KORDER + 1) for c in basisCols] if linear else [])
                         + polyCols).T[use]
            taps, _ = solveKernel(A, d[i][use], wt, len(shifts), nTerms, B)
            out[i] = np.sum(taps[0])
            kern[i, :nTerms] = taps
            continue
        A = np.array(cols + ([c*t**q for q in range(1, KORDER + 1) for c in cols] if linear else [])
                     + polyCols).T[use]
        c, *_ = np.linalg.lstsq(A*wt[:, None], d[i][use]*wt, rcond=None)
        out[i] = np.sum(c[:len(shifts)])
        kern[i, 0] = c[:len(shifts)]
        if linear:
            for q in range(1, KORDER + 1):
                kern[i, q] = c[q*len(shifts):(q + 1)*len(shifts)]
    return out, kern


def kernelT(mi, w, use):
    """kernelScale's wavelength coordinate for the kernel's linear term"""
    with np.errstate(all="ignore"):
        wmean = np.sum(np.where(use, mi*w, 0))/np.sum(np.where(use, mi, 0))
    return (w - wmean)/(0.5*(np.nanmax(w[use]) - np.nanmin(w[use])))


def convolve(mi, k, t, linear=True):
    """the fixed kernel k (2, 2H + 1) applied to the realised model mi along the pixels, as kernelScale"""
    H = k.shape[-1]//2
    cols = [np.roll(mi, j) for j in range(-H, H + 1)]
    out = np.sum([k[0, n]*c for n, c in enumerate(cols)], axis=0)
    if linear and np.all(np.isfinite(k[1])):
        out = out + t*np.sum([k[1, n]*c for n, c in enumerate(cols)], axis=0)
    return out


def forwardSky(d, m0, wl, good, vmed, sel, isSky, fixed, linear=True, nIter=3, oversample=1.25):
    """The forward-model sky:  a cubic spline m(lambda) with knots every 1/oversample pixels such that each
    SKY fibre's data d_f ~ s_f (K_f (x) m)(its pixels), weights 1/vmed on its good pixels;  alternating with
    the SKY fibres' scales s_f (mean 1).  Returns m realised on every fibre's wavelengths (nF, nP),
    unconvolved (on the kernels' standard profile), or None"""
    import scipy.sparse as sp
    from scipy.interpolate import BSpline
    from scipy.sparse.linalg import spsolve
    nF, nP = d.shape
    skyF = [i for i in range(nF) if isSky[i] and np.all(np.isfinite(fixed[i, 0])) and good[i].sum() > 100]
    if len(skyF) < 10:
        return None
    lam = np.nanmedian(wl[skyF], axis=0)
    disp = np.nanmedian(np.diff(lam))
    lo, hi = np.nanmin(wl[skyF][good[skyF]]), np.nanmax(wl[skyF][good[skyF]])
    inner = np.arange(lo, hi + disp/oversample, disp/oversample)
    knots = np.r_[[inner[0]]*3, inner, [inner[-1]]*3]
    nC = len(knots) - 4
    H = fixed.shape[-1]//2
    shifts = {j: sp.eye(nP, k=-j, format="csr") for j in range(-H, H + 1)}      # (S_j x)[p] = x[p - j]

    def basis(i):
        w = np.clip(np.nan_to_num(wl[i], nan=lo), lo, hi)
        return BSpline.design_matrix(w, knots, 3).tocsr()

    rows, wts, ys = [], [], []
    for i in skyF:
        B = basis(i)
        t = kernelT(np.nan_to_num(m0[i]), wl[i], sel[i]) if linear else np.zeros(nP)
        k = fixed[i]
        KB = sum(sp.diags(k[0, n] + (t*k[1, n] if linear and np.isfinite(k[1, n]) else np.zeros(nP)))
                 @ shifts[j] @ B
                 for n, j in enumerate(range(-H, H + 1)))
        inRange = (wl[i] >= lo) & (wl[i] <= hi)
        w = np.where(good[i] & inRange & (np.arange(nP) > H + 2) & (np.arange(nP) < nP - H - 3), 1/vmed, 0.0)
        rows.append(KB.tocsr())
        wts.append(w)
        ys.append(np.nan_to_num(d[i]))
    s = np.ones(len(skyF))
    for _ in range(nIter):
        A = sp.csr_matrix((nC, nC))
        b = np.zeros(nC)
        for KB, w, y, si in zip(rows, wts, ys, s):
            KBw = KB.multiply(w[:, None]).tocsr()
            A = A + si*si*(KB.T @ KBw)
            b += si*(KBw.T @ y)
        A = A + 1e-9*A.diagonal().max()*sp.eye(nC)
        c = spsolve(A.tocsc(), b)
        for n, (KB, w, y) in enumerate(zip(rows, wts, ys)):
            mod = KB @ c
            den = np.sum(w*mod*mod)
            s[n] = np.sum(w*mod*y)/den if den > 0 else np.nan
        s /= np.nanmean(s)
    return np.array([basis(i) @ c for i in range(nF)])


def lineResid(d, mi, k, t, scale, use, vmed, linear=True):
    """rms over the pixels use of (d - scale (k (x) mi)) / sqrt(vmed)"""
    r = (d - scale*convolve(np.nan_to_num(mi), k, t, linear))/np.sqrt(vmed)
    r = r[use & np.isfinite(r)]
    return np.sqrt(np.mean(r*r)) if len(r) > 10 else np.nan


def mexicanHat(arr, bad, sigma=None):
    """Convolve each row of arr with a compensated (zero-sum) filter of scale sigma pixels (out to 4 sigma),
    which removes a constant and a linear continuum:  a Mexican hat ("mexican";  it suppresses low frequencies
    so strongly that the kernel's sum, its zero-frequency value, is poorly constrained), or a delta less a
    broad Gaussian ("highpass", the default);  masked pixels are first filled by linear interpolation along
    the row.
    Returns (filtered, ok):  ok is False within the filter's reach of a masked pixel"""
    sigma = MHSIG if sigma is None else sigma
    h = int(np.ceil(4*sigma))
    u = np.arange(-h, h + 1)/sigma
    if MHKIND == "highpass":
        # delta less a broad unit-sum Gaussian:  still compensated (and symmetric, so it removes a linear
        # continuum too), but
        # with a response near 1 on scales much shorter than sigma, where the lines are, so the kernel's sum
        # stays constrained
        f = -np.exp(-u**2/2)
        f /= -f.sum()
        f[h] += 1.0
    else:
        f = (1 - u**2)*np.exp(-u**2/2)
        f -= f.mean()                                        # exactly compensated
        f /= np.sqrt(np.sum(f**2))
    out = np.full(arr.shape, np.nan)
    ok = np.zeros(arr.shape, bool)
    for i in range(arr.shape[0]):
        row, b_ = arr[i].astype(float), bad[i] | ~np.isfinite(arr[i])
        if np.sum(~b_) < 100:
            continue
        idx = np.arange(len(row))
        filled = np.interp(idx, idx[~b_], row[~b_])
        out[i] = np.convolve(filled, f, mode="same")
        ok[i] = np.convolve(b_.astype(float), np.ones(2*h + 1), mode="same") == 0
        ok[i, :h] = False
        ok[i, -h:] = False
    return out, ok


_BUTLER = {}


def lineGroups(arm):
    """Ragnar's sky lines for an arm (obs_pfs skyLines-ragnar-ARM.txt):  (vacuum wavelengths, group labels).
    OH lines are grouped by their upper vibrational level v' when every component of the (blended) entry
    shares it, else "OHmix";  other species by name (O2, OI, NaI, H...);  entries mixing species are "mix"."""
    path = os.path.join(os.environ["OBS_PFS_DIR"], "pfs", "lineLists", f"skyLines-ragnar-{arm}.txt")
    wl, grp = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        species, transition = f[2], f[4]
        if "|" in species:
            g = "mix"
        elif species == "OH":
            ups = {t.split("-")[0].lstrip("(") for t in transition.split("|") if t.startswith("(")}
            g = f"OHv{ups.pop()}" if len(ups) == 1 else "OHmix"
        else:
            g = species
        wl.append(float(f[0]))
        grp.append(g)
    return np.array(wl), np.array(grp)


def groupedKernel(d, m, sel, vmed, wl, H, lines, poly=FPOLY, linear=True, reach=0.5, guard=None):
    """The kernel measured where the lines' ratios can't matter:  each model pixel belongs to the group
    (lineGroups) of the nearest catalogued line within reach nm ("other" if none);  a group's "good" pixels
    are its own, with no line of another group within guard nm (default the kernel's reach, H pixels, plus
    reach).  For each group, fit an unnormalised kernel (delta-function basis, as kernelScale) to the fibre's
    data on the group's good pixels against that group's part of the model (linear:  the kernel's sum absorbs
    the group's amplitude), normalise it to unit sum, and average the groups' kernels weighted by the model
    flux on their good pixels.  Blends of different v' levels or species ("OHmix", "mix") aren't used:  their
    components' ratios can change (in r they carry ~17% of the lines' flux;  clean lines 45%, blends within
    one v' level 32%).  Returns the kernels (nF, 2, 2H + 1)"""
    nF, nP = d.shape
    shifts = np.arange(-H, H + 1)
    kern = np.full((nF, KORDER + 1, len(shifts)), np.nan)
    lwl, lgrp = lines
    order = np.argsort(lwl)
    lwl, lgrp = lwl[order], lgrp[order]
    x = np.linspace(-1, 1, nP)
    for i in range(nF):
        use = sel[i] & np.isfinite(d[i]) & np.isfinite(m[i])
        if use.sum() < 10*len(shifts):
            continue
        mi = np.nan_to_num(m[i])
        w = wl[i]
        disp = np.nanmedian(np.abs(np.diff(w)))
        gd = guard if guard is not None else H*disp + reach
        j = np.clip(np.searchsorted(lwl, w), 1, len(lwl) - 1)
        near = np.where(np.abs(lwl[j - 1] - w) < np.abs(lwl[j] - w), j - 1, j)
        g = np.where(np.abs(lwl[near] - w) < reach, lgrp[near], "other")
        if os.environ.get("KABS"):
            t = (w - TABS[ARM][0])/TABS[ARM][1]
        else:
            with np.errstate(all="ignore"):
                wmean = np.sum(np.where(use, mi*w, 0))/np.sum(np.where(use, mi, 0))
            t = (w - wmean)/(0.5*(np.nanmax(w[use]) - np.nanmin(w[use])))
        polyCols = [x**k for k in range(poly + 1)]
        ks, wts = [], []
        for name in np.unique(g):
            # blends whose components' ratios can change:  not used
            if name in ("other", "OHmix", "mix"):
                continue
            other = lwl[lgrp != name]
            if len(other):
                k_ = np.clip(np.searchsorted(other, w), 1, len(other) - 1)
                dOther = np.minimum(np.abs(other[k_ - 1] - w), np.abs(other[k_] - w))
            else:
                dOther = np.full(len(w), np.inf)
            good = use & (g == name) & (dOther > gd)
            if good.sum() < 6*len(shifts):
                continue
            comp = np.where(g == name, mi, 0.0)
            cols = [np.roll(comp, s_) for s_ in shifts]
            A = np.array(cols + ([cc*t for cc in cols] if linear else []) + polyCols).T[good]
            wt = 1/np.sqrt(vmed[good])
            c, *_ = np.linalg.lstsq(A*wt[:, None], d[i][good]*wt, rcond=None)
            norm = np.sum(c[:len(shifts)])
            if not np.isfinite(norm) or norm <= 0:
                continue
            k0 = c[:len(shifts)]/norm
            k1 = c[len(shifts):2*len(shifts)]/norm if linear else np.full(len(shifts), np.nan)
            ks.append((k0, k1))
            wts.append(np.sum(comp[good]))
        if ks:
            wts = np.array(wts)/np.sum(wts)
            kern[i, 0] = np.sum([w_*k[0] for w_, k in zip(wts, ks)], axis=0)
            if linear:
                kern[i, 1] = np.sum([w_*k[1] for w_, k in zip(wts, ks)], axis=0)
    return kern


_REFK = {}


def refKernelSky(pfsArm, pfsConfig):
    """The reference sky as the final model fits it (REFKERNELS=FILE, the current kernels for this arm):
    FitKernelSkyModelTask with those kernels, REFKNOTS=FILE's knots (else uniform at 1.25 per pixel), a first
    rejection pass at REFKREJ0 sigma (default 30), on the SKY fibres without a neighbour more than NBFIT (1.0)
    above the sky (as t_kernelsky_demo.cleanSky).  Returns a callable like a FocalPlaneFunction:  (wavelength,
    pfsConfig) -> Struct of the spline on the standard profile (no kernel), flux/norm, as
    MeasureSkyNormsTask's sky model"""
    from lsst.pipe.base import Struct
    from pfs.drp.stella.fitKernelSky import FitKernelSkyModelTask, readFiberKernels
    from pfs.drp.stella.selectFibers import SelectFibersTask
    if "task" not in _REFK:
        ck = FitKernelSkyModelTask.ConfigClass()
        if os.environ.get("REFKNOTS"):
            ck.knotFiles = {ARM: os.environ["REFKNOTS"]}
        ck.initialRejThreshold = float(os.environ.get("REFKREJ0", "30"))
        _REFK["task"] = FitKernelSkyModelTask(config=ck)
        _REFK["kernels"] = readFiberKernels(os.environ["REFKERNELS"])
        sel = SelectFibersTask.ConfigClass()
        # as MeasureSkyNorms and mergeArms select SKY fibres
        sel.targetType = ("SKY", "SUNSS_DIFFUSE", "HOME")
        _REFK["select"] = SelectFibersTask(config=sel)
    skyF = np.sort(_REFK["select"].run(pfsConfig.select(fiberId=pfsArm.fiberId)).fiberId)
    nbfit = float(os.environ.get("NBFIT", "1.0"))
    order = np.argsort(pfsArm.fiberId)
    pos = {int(pfsArm.fiberId[j]): q for q, j in enumerate(order)}
    med = np.nanmedian(pfsArm.flux, axis=1)
    skyMed = np.nanmedian(med[np.isin(pfsArm.fiberId, skyF)])
    keep = []
    for f in skyF:
        q = pos[int(f)]
        nb = [med[order[k]] for k in (q - 2, q - 1, q + 1, q + 2) if 0 <= k < len(order)]
        if not (nb and skyMed > 0 and np.nanmax(nb)/skyMed - 1 > nbfit):
            keep.append(f)
    res = _REFK["task"].run(pfsArm, pfsConfig, np.array(keep, dtype=int), kernels=_REFK["kernels"])
    spline = res.sky1d._values
    noData = pfsArm.flags.get("NO_DATA")

    def evaluate(wavelength, pfsConfig):
        values = spline(wavelength)
        bad = ~np.isfinite(values)
        return Struct(values=np.where(bad, 0.0, values),
                      masks=np.where(bad, noData, 0).astype(pfsArm.mask.dtype),
                      variances=np.zeros_like(values))
    return evaluate


def scales(v):
    """the four ways, for one visit:  {way: {fiberId: scale}}"""
    from lsst.daf.butler import Butler
    from pfs.drp.stella.skyNorms import MeasureSkyNormsTask
    config = MeasureSkyNormsTask.ConfigClass()
    config.doFitFocalPlane = False
    config.fitSkyModel.blockSize = 100000
    if os.environ.get("REFOVERSAMPLE"):      # the reference sky model's spline knots per pixel (default 1.25)
        config.fitSkyModel.oversample = float(os.environ["REFOVERSAMPLE"])
    # the reference sky model's interior knots (nm) from this file, not uniform
    if os.environ.get("REFKNOTFILE"):
        from pfs.drp.stella.focalPlaneFunction import OversampledSpline
        if getattr(OversampledSpline, "_fileKnots", None) is None:
            OversampledSpline._fileKnots = np.loadtxt(os.environ["REFKNOTFILE"])

            def _getKnots(cls, data, numKnots, order=3):
                """the file's knots inside the data, trimmed as in the stock getKnots"""
                first, last = data[0], data[-1]
                interior = cls._fileKnots[(cls._fileKnots > data[1]) & (cls._fileKnots < data[-2])]
                bins = np.zeros(interior.size + 1, dtype=float)
                bins[1:-1] = 0.5*(interior[:-1] + interior[1:])
                bins[0] = first - np.finfo(float).eps
                bins[-1] = last + np.finfo(float).eps
                interior = interior[np.histogram(data, bins)[0] > 0]
                knots = np.concatenate(([first]*(order + 1), interior, [last]*(order + 1)))
                cumsum = np.cumsum(np.histogram(data, knots)[0])
                select = (cumsum[order + 1:] - cumsum[:-(order + 1)]) >= order
                return knots[order + 1:-(order + 2)][select[:-(order + 1)]]
            OversampledSpline.getKnots = classmethod(_getKnots)
    task = MeasureSkyNormsTask(config=config)
    # the reference is the final kernel sky model's own spline:  refKernelSky
    if os.environ.get("REFKERNELS"):
        task.measureSky = refKernelSky
    # the sky model from these SKY fibres only (e.g. each SM's narrowest 30%:  narrowref.py)
    if os.environ.get("NARROWREF"):
        narrow = np.loadtxt(os.environ["NARROWREF"], dtype=int)
        _sel = task.selectSky.run
        task.selectSky.run = lambda cfg: (
            lambda c: c.select(fiberId=c.fiberId[np.isin(c.fiberId, narrow)]))(_sel(cfg))
    # one Butler per worker process (a new one per visit leaves connections open)
    key = (os.getpid(), COLL)
    if key not in _BUTLER:
        _BUTLER[key] = Butler(os.environ.get("THETAPHI_REPO", "/work/datastore"), collections=[COLL])
    B = _BUTLER[key]
    pfsConfig = B.get("pfsConfig", instrument="PFS", visit=v)
    out = {w: {} for w in WAYS}
    for sm in (1, 2, 3, 4):
        try:
            arm = B.get("pfsArm", instrument="PFS", visit=v, arm=ARM, spectrograph=sm)
            if os.environ.get("XFILE"):        # crosstalk.py kernels:  the neighbours' line light put back
                import crosstalk
                crosstalk.apply(arm, crosstalk.load(os.environ["XFILE"]))
            if SHIFTDEG >= 0:
                applyArcShift(arm, ARM)
            res = task.runSpectrograph([arm], pfsConfig)
        except Exception as e:
            print(f"   {v} {ARM}{sm}: {type(e).__name__}: {e}", flush=True)
            continue
        d = np.ma.getdata(res.data[0])
        m = np.ma.getdata(res.model[0])
        var = np.ma.getdata(res.variance[0])
        bad = ((arm.mask & arm.flags.get(*config.mask)) != 0) | ~np.isfinite(d) | ~np.isfinite(m) | ~(var > 0)
        w1 = np.where(bad, 0.0, 1/np.where(bad, 1, var))
        w0 = np.where(bad, 0.0, 1.0)
        dd, mm = np.where(bad, 0, d), np.where(bad, 0, m)
        band = (arm.wavelength >= BAND[0]) & (arm.wavelength < BAND[1]) & ~bad
        # E1, E2:  the same pixels for every fibre:  where the model is significant against the spectrograph's
        # median
        # variance at that row (so the selection can't depend on a fibre's own profile), no other rejection
        with np.errstate(all="ignore"):
            vmed = np.nanmedian(np.where(bad, np.nan, var), axis=0)
            sig = ~bad & (m/np.sqrt(vmed)[None, :] > SNMODEL)
            mE, dE = np.where(sig, m, 0), np.where(sig, d, 0)
            wE = np.where(sig, 1/vmed[None, :], 0)
        vgood = np.where(np.isfinite(vmed) & (vmed > 0), vmed, np.inf)
        # F:  pixels within +-(H + 2) of a significant model pixel, avoiding the spectrum's ends
        fsel = {}
        for H in sorted({6, 10, KHALF}):
            near = np.zeros_like(sig)
            for j in range(-H - 2, H + 3):
                near |= np.roll(sig, j, axis=1)
            near[:, :H + 3] = False
            near[:, -H - 3:] = False
            fsel[H] = near & ~bad
        if os.environ.get("ISOSEL"):        # F6's kernels on the isolated OH lines only
            half = float(os.environ.get("ISOHALF", "0.6"))
            iso = np.zeros_like(sig)
            for l0 in ISOLINES:
                iso |= np.abs(arm.wavelength - l0) < half
            iso[:, :9] = False
            iso[:, -9:] = False              # the spectrum's ends, as F6's selection
            fsel[6] = iso & ~bad
        # F6's kernels on lines by brightness:  peaks of the (continuum-less) model in
        if os.environ.get("PKSEL"):
            # [PKLO, PKHI) counts, +-(KHALF + 2) pixels about each;
            pklo = float(os.environ.get("PKLO", "0"))
            # windows touching a brighter peak (>= PKHI) left out
            pkhi = float(os.environ.get("PKHI", "inf"))
            mz = np.where(bad, -np.inf, m)
            peak = sig & (mz > np.roll(mz, 1, axis=1)) & (mz >= np.roll(mz, -1, axis=1))
            # PKLO, PKHI as percentiles of this spectrograph's peak heights (within PKWL)
            if os.environ.get("PKQ"):
                inb = peak
                if os.environ.get("PKWL"):
                    _lo, _hi = (float(q) for q in os.environ["PKWL"].split(","))
                    inb = peak & (arm.wavelength >= _lo) & (arm.wavelength < _hi)
                pklo, pkhi = (np.percentile(mz[inb], float(q)) if float(q) < 100 else np.inf
                              for q in (os.environ.get("PKLO", "0"), os.environ.get("PKHI", "100")))
            R = KHALF + 2

            def widen(q):
                out = np.zeros_like(q)
                for j in range(-R, R + 1):
                    out |= np.roll(q, j, axis=1)
                return out
            psel = widen(peak & (mz >= pklo) & (mz < pkhi)) & ~widen(peak & (mz >= pkhi)) & ~bad
            psel[:, :R + 1] = False
            psel[:, -R - 1:] = False
            if os.environ.get("PKWL"):      # only lines in this wavelength range (nm):  "lo,hi"
                wlo, whi = (float(q) for q in os.environ["PKWL"].split(","))
                psel &= (arm.wavelength >= wlo) & (arm.wavelength < whi)
            fsel[KHALF] = psel
            if not globals().get("_PKSHOWN"):
                globals()["_PKSHOWN"] = True
                print(f"   PKSEL {pklo:g}-{pkhi:g} counts:  "
                      f"{np.sum(peak & (mz >= pklo) & (mz < pkhi))/len(m):.1f} lines and "
                      f"{psel.sum()/len(m):.0f} pixels per fibre (visit {v} {ARM}{sm});  all significant "
                      f"peaks:  "
                      f"{np.sum(peak)/len(m):.0f}, quartiles of their heights "
                      f"{np.percentile(mz[peak], [25, 50, 75, 90])}", flush=True)
        with np.errstate(all="ignore"):
            ways = {"A": np.asarray(res.values),
                    "A2": rejectFit(d, m, var, bad, True, True, config),
                    "B1": rejectFit(d, m, var, bad, True, False, config),
                    "B2": rejectFit(d, m, var, bad, False, True, config),
                    "B": np.sum(w1*dd*mm, axis=1)/np.sum(w1*mm*mm, axis=1),
                    "C": np.sum(w0*dd*mm, axis=1)/np.sum(w0*mm*mm, axis=1),
                    "D": np.sum(np.where(band, dd, 0), axis=1)/np.sum(np.where(band, mm, 0), axis=1),
                    "D2": np.sum(dd, axis=1)/np.sum(mm, axis=1),
                    "E1": np.sum(dE, axis=1)/np.sum(mE, axis=1),
                    "E2": np.sum(wE*dE*mE, axis=1)/np.sum(wE*mE*mE, axis=1),
                    "F10": (np.full(len(arm.fiberId), np.nan) if FONLY else
                            kernelScale(d, m, fsel[10], vgood, arm.wavelength, 10, linear=LINEAR)[0])}
            jd = {} if JOINT else None
            ways["F6"], kF6 = kernelScale(d, m, fsel[KHALF], vgood, arm.wavelength, KHALF, linear=LINEAR,
                                          joint=jd)
            if JOINT and jd:
                smed = np.median([t_[2] for t_ in jd.values()])
                out.setdefault("JNE", {}).update({int(arm.fiberId[i]): (N_, b_)
                                                  for i, (N_, b_, s_) in jd.items()
                                                  if abs(s_/smed - 1) < JMAXDEV})
            # M6:  the raw data and the whole model (continua included), Mexican-hat filtered:  no continuum
            # is fitted
            if FONLY:                       # (not with MHFIX, which needs the filtered arrays)
                ways["M6"], kM6 = np.full(len(arm.fiberId),
                                          np.nan), np.full((len(arm.fiberId), KORDER + 1, 13), np.nan)
            else:
                dF, okD = mexicanHat(d + np.asarray(res.armContinuum[0]), bad)
                mF, okM = mexicanHat(m + np.asarray(res.skyContinuum[0]), bad)
                selM = fsel[6] & okD & okM
                ways["M6"], kM6 = kernelScale(dF, mF, selM, vgood, arm.wavelength, 6, poly=-1, linear=LINEAR)
            if KERNELS:
                kf = KERNELS.get(VISITRUN.get(v))
                fixed = np.full((len(arm.fiberId), kf.shape[1] if kf is not None else 2,
                                 kf.shape[-1] if kf is not None else 13), np.nan)
                if kf is not None:
                    for n, f in enumerate(arm.fiberId):
                        if f in KFIDX:
                            fixed[n] = kf[KFIDX[f]]
                if MHFIX:
                    ways[KNAME] = kernelScale(dF, mF, selM, vgood, arm.wavelength, 6, poly=-1, linear=LINEAR,
                                              fixed=fixed)[0]
                else:
                    ways[KNAME] = kernelScale(d, m, fsel[6], vgood, arm.wavelength, 6, linear=LINEAR,
                                              fixed=fixed)[0]
                for n, w in globals().get("GQ", {}).items():
                    ways[w] = kernelScale(d, m, fsel[6], vgood, arm.wavelength, 6, poly=n, linear=LINEAR,
                                          fixed=fixed)[0]
                if FWD:             # the forward-model sky, and both models' line residuals
                    isSky = np.isin(arm.fiberId,
                                    task.selectSky.run(pfsConfig.select(fiberId=arm.fiberId)).fiberId)
                    good = ~bad
                    mF = forwardSky(d, m, arm.wavelength, good, vgood, fsel[6], isSky, fixed, linear=LINEAR)
                    nF = len(arm.fiberId)
                    resO, resN = np.full(nF, np.nan), np.full(nF, np.nan)
                    if mF is None:
                        ways[FWDNAME] = np.full(nF, np.nan)
                    else:
                        ways[FWDNAME] = kernelScale(d, mF, fsel[6], vgood, arm.wavelength, 6, linear=LINEAR,
                                                    fixed=fixed)[0]
                        for i in range(nF):
                            if not np.all(np.isfinite(fixed[i, 0])):
                                continue
                            use = fsel[6][i] & good[i]
                            tO = kernelT(np.nan_to_num(m[i]), arm.wavelength[i], use) if LINEAR else 0
                            tN = kernelT(np.nan_to_num(mF[i]), arm.wavelength[i], use) if LINEAR else 0
                            resO[i] = lineResid(d[i], m[i], fixed[i], tO, ways[KNAME][i], use, vgood, LINEAR)
                            resN[i] = lineResid(d[i], mF[i], fixed[i], tN, ways[FWDNAME][i], use, vgood,
                                                LINEAR)
                    ways[KNAME + "res"], ways[FWDNAME + "res"] = resO, resN
            else:
                ways[KNAME] = np.full(len(arm.fiberId), np.nan)
                for w in globals().get("GQ", {}).values():
                    ways[w] = np.full(len(arm.fiberId), np.nan)
                if FWD:
                    for w in (FWDNAME, FWDNAME + "res", KNAME + "res"):
                        ways[w] = np.full(len(arm.fiberId), np.nan)
        out.setdefault("F6kernel", {}).update(zip(arm.fiberId.tolist(), kF6))
        out.setdefault("M6kernel", {}).update(zip(arm.fiberId.tolist(), kM6))
        if GROUPED:
            kG = groupedKernel(d, m, fsel[6], vgood, arm.wavelength, 6, LINES, linear=LINEAR)
            out.setdefault("F6gkernel", {}).update(zip(arm.fiberId.tolist(), kG))
        for w, val in ways.items():
            out.setdefault(w, {}).update(zip(arm.fiberId.tolist(), val.tolist()))
    return v, out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ab = np.load(f"{S}/skyab_{ARM}{TAG}all.npz")
    ronly = np.loadtxt(f"{S}/{ARM}{TAG}all_ronly_visits.txt", dtype=int)
    twilight = np.char.startswith(ab["designName"].astype(str), "sky_field")
    visits = [int(v) for v, h,
              tw in zip(ab["visits"], ab["isHomeVisit"], twilight) if not h and not tw and v in ronly]
    if os.environ.get("DAYOBS"):        # only these nights (comma-separated dayObs)
        _day = dict(zip(ab["visits"].tolist(), ab["dayObs"].tolist()))
        visits = [v for v in visits if _day[v] in [int(d) for d in os.environ["DAYOBS"].split(",")]]
    # even/odd:  only visits with that parity of visit number (the other half held out)
    if os.environ.get("VISITPARITY"):
        visits = [v for v in visits if v % 2 == (os.environ["VISITPARITY"] == "odd")]
    if os.environ.get("EXCLUDEVISITS"):  # drop these visits (file of visit numbers, e.g. the M31 designs)
        _ex = set(np.loadtxt(os.environ["EXCLUDEVISITS"], dtype=int).tolist())
        visits = [v for v in visits if v not in _ex]
    visits = visits[::max(1, len(visits)//NVIS)][:NVIS]
    fib = ab["fiberId"]
    fidx = {f: i for i, f in enumerate(fib)}
    arr = {w: np.full((len(visits), len(fib)), np.nan) for w in WAYS}
    vidx = {v: j for j, v in enumerate(visits)}
    LINEAR = ARM == "r"
    if GROUPED:
        LINES = lineGroups(ARM)
        gs, gn = np.unique(LINES[1], return_counts=True)
        print(f"line groups ({ARM}):  " + ", ".join(f"{a_} {b_}" for a_, b_ in zip(gs, gn)), flush=True)
    if KFILE:
        kz = np.load(KFILE)
        KFIDX = {int(f): i for i, f in enumerate(kz["fiberId"])}
        KERNELS = {k[len("kernel_"):]: kz[k] for k in kz.files if k.startswith("kernel_")}
        day = dict(zip(ab["visits"].tolist(), ab["dayObs"].tolist()))
        VISITRUN = {int(v): str(day[int(v)]//100) for v in visits}
    kernels = np.full((len(visits), len(fib), KORDER + 1, 2*KHALF + 1), np.nan, dtype=np.float32)
    gkernels = np.full((len(visits), len(fib), KORDER + 1, 13), np.nan, dtype=np.float32) if GROUPED else None
    mkernels = np.full((len(visits), len(fib), KORDER + 1, 13), np.nan, dtype=np.float32)
    if JOINT:
        _jday = dict(zip(ab["visits"].tolist(), ab["dayObs"].tolist()))
        # run:  [sum N (nFib, P, P), sum b (nFib, P), visits (nFib)]
        JACC = {}
    with multiprocessing.get_context("fork").Pool(NPROC) as pool:
        for n, (v, out) in enumerate(pool.imap_unordered(scales, visits)):
            if JOINT and out.get("JNE"):
                P_ = len(next(iter(out["JNE"].values()))[1])
                acc = JACC.setdefault(_jday[v]//100, [np.zeros((len(fib), P_, P_)), np.zeros((len(fib), P_)),
                                                      np.zeros(len(fib), int)])
                for f, (N_, b_) in out["JNE"].items():
                    if f in fidx:
                        acc[0][fidx[f]] += N_
                        acc[1][fidx[f]] += b_
                        acc[2][fidx[f]] += 1
            for w in WAYS:
                for f, val in out[w].items():
                    if f in fidx:
                        arr[w][vidx[v], fidx[f]] = val
            for f, k in out.get("F6kernel", {}).items():
                if f in fidx:
                    kernels[vidx[v], fidx[f]] = k
            for f, k in out.get("M6kernel", {}).items():
                if f in fidx:
                    mkernels[vidx[v], fidx[f]] = k
            for f, k in out.get("F6gkernel", {}).items():
                if f in fidx:
                    gkernels[vidx[v], fidx[f]] = k
            print(f"visit {v} done ({n + 1}/{len(visits)})", flush=True)
    extra = {"F6gkernel": gkernels} if GROUPED else {}
    extra["M6kernel"] = mkernels
    np.savez(f"{S}/skynormfit_{ARM}{TAG}{os.environ.get('OUTSUFFIX', '')}.npz", visits=np.array(visits),
             fiberId=fib, F6kernel=kernels, **extra, **arr)
    if JOINT:                               # the joint (all visits at once) kernels, t_skykernels.py's format
        jout = {"fiberId": fib, "segments": KSEG}
        if KNODES is not None:
            jout["segmentNodes"] = KNODES
        nTap = 2*KHALF + 1
        for run, (Nsum, bsum, nv) in JACC.items():
            k = np.full((len(fib), KSEG, nTap), np.nan)
            ke = np.full((len(fib), KSEG, nTap), np.nan)
            for j in np.flatnonzero(nv >= 5):
                try:
                    cov = np.linalg.inv(Nsum[j])
                except np.linalg.LinAlgError:
                    continue
                t_ = (cov @ bsum[j]).reshape(KSEG, nTap)
                k[j] = t_/t_.sum(axis=1, keepdims=True)
                ke[j] = np.sqrt(np.clip(np.diag(cov), 0, None)).reshape(KSEG, nTap)
            jout[f"kernel_{run}"], jout[f"kernelErr_{run}"], jout[f"nVisit_{run}"] = k, ke, nv
            print(f"JOINT run {run}:  kernels for {np.isfinite(k[:, 0, 0]).sum()} fibres;  visits per fibre "
                  f"median "
                  f"{np.median(nv[nv > 0]) if np.any(nv > 0) else 0:.0f};  centre-tap error median "
                  f"{np.nanmedian(ke[:, :, KHALF]):.4f}", flush=True)
        np.savez(f"{S}/kernels{os.environ.get('JOUTTAG', '_joint')}_{ARM}{TAG}.npz", **jout)
        if os.environ.get("JSAVENE"):       # the summed normal equations, for priors applied afterwards
            np.savez(f"{S}/jne{os.environ.get('JOUTTAG', '_joint')}_{ARM}{TAG}.npz", fiberId=fib,
                     segments=KSEG,
                     segmentNodes=KNODES if KNODES is not None else np.array([]),
                     **{f"{w}_{run}": a for run, (Nsum, bsum, nv) in JACC.items() for w,
                        a in (("N", Nsum), ("b", bsum), ("nVisit", nv))})

    # the comparison with the stored skyNorms and the other ways;  needs the analysis scripts t_neNorms.py,
    # t_nightcontfib.py and t_neline.py, which are not here:  only with NECOMPARE=1
    if not os.environ.get("NECOMPARE"):
        sys.exit(0)
    # the comparison
    import io
    import contextlib
    sys.argv = [sys.argv[0], S]
    with contextlib.redirect_stdout(io.StringIO()):
        import t_neNorms as N  # noqa: N817
    assert np.array_equal(N.fibAll, fib)
    rr, corr = N.rr, N.corr
    fine = lambda m: N.lowOrder(m, N.xs, N.ys, N.spec, 4)  # noqa: E731
    # check A against the stored skyNorms (vals + 1), on the fibres the tables use
    jv = [np.where(ab["visits"] == v)[0][0] for v in visits]
    stored = 1 + ab["vals"][jv]
    use = (ab["ttype"][jv] == 2) & np.isfinite(stored)
    with np.errstate(all="ignore"):
        chk = 100*np.log(arr["A"]/stored)
    print(f"\nA against the stored skyNorms (fibres the tables use):  median {np.nanmedian(chk[use]):+.3f}%, "
          f"rms {rr(chk[use]):.3f}%")
    dc = np.load(f"{S}/skydecomp_{ARM}{TAG}allCp2.npz")
    R, day = 100*dc["resid"], dc["dayObs"]
    with np.errstate(all="ignore"):
        pn = np.array([np.nanmedian(R[day == n], axis=0) for n in np.unique(day)])
        P = fine(np.where(np.isfinite(pn).sum(axis=0) >= 3, np.nanmedian(pn, axis=0), np.nan))
    print(f"persistent sky-line level (fine) rms {rr(P):.3f}%;  {len(visits)} visits")
    for w in (["A2", "B", "B1", "B2", "C", "D", "D2", "E1", "E2", "F6", "F10", "G6", "M6"]
              + ([KNAME] if KNAME != "G6" else []) + list(GQ.values())):
        with np.errstate(all="ignore"):
            X = np.where(use, 100*np.log(arr[w]/arr["A"]), np.nan)
            Dm = fine(np.nanmedian(X, axis=0))
            noise = rr(X - np.nanmedian(X, axis=0))           # per visit, about each fibre's median
        lsel = np.isfinite(Dm) & np.isfinite(P)
        # clipped, as corr
        lsel[lsel] = ((np.abs(Dm[lsel] - np.median(Dm[lsel])) < 5*rr(Dm[lsel]))
                      & (np.abs(P[lsel] - np.median(P[lsel])) < 5*rr(P[lsel])))
        x, y = Dm[lsel] - Dm[lsel].mean(), P[lsel] - P[lsel].mean()
        print(f"   ln({w}/A):  rms {rr(Dm):.3f}% (per-visit scatter {noise:.3f}%);  against the level "
              f"{corr(Dm, P)[0]:+.2f}, "
              f"slope of the level on it {np.sum(x*y)/np.sum(x*x):+.2f};  level + ln({w}/A):  rms "
              f"{rr(P + Dm):.3f}%")
