"""Shared helpers for the read-noise correlation scripts (PIPE2D-2081).

Row autocorrelation of the read noise per amplifier, from raw frames, and a simulation of drp_stella's
extraction (FiberTraceSet::extractSpectra: an unweighted simultaneous least-squares fit of all the traces in a
row, with variance sum(m^2 sigma^2)/(sum m^2)^2) of noise with a given row autocorrelation.
"""
import numpy as np

__all__ = ["parseVisits", "rawImage", "ampRegions", "clean", "rowAcf", "simulateExtraction", "robustWidth"]


def parseVisits(s):
    """Parse "152323..152346,153022" (ranges inclusive) into a sorted list of ints."""
    out = []
    for tok in s.split(","):
        if ".." in tok:
            a, b = tok.split("..")
            out += range(int(a), int(b) + 1)
        elif tok:
            out.append(int(tok))
    return sorted(set(out))


def rawImage(butler, visit, arm, spectrograph):
    """Return (image as float64 array, detector) for a raw CCD frame."""
    exp = butler.get("raw", visit=visit, arm=arm, spectrograph=spectrograph, instrument="PFS").getExposure()
    return exp.image.array.astype(float), exp.getDetector()


def _slices(box):
    return slice(box.getMinY(), box.getMaxY() + 1), slice(box.getMinX(), box.getMaxX() + 1)


def ampRegions(detector, parallelSkip=6, serialSkip=4):
    """Per amplifier, the raw slices of the data, the parallel overscan (rows after the data, data columns,
    skipping the first ``parallelSkip`` rows) and the serial overscan (skipping its first ``serialSkip`` columns)."""
    out = []
    for amp in detector:
        raw, data, ser = amp.getRawBBox(), amp.getRawDataBBox(), amp.getRawSerialOverscanBBox()
        dy, dx = _slices(data)
        sy, sx = _slices(ser)
        par = (slice(data.getMaxY() + 1 + parallelSkip, raw.getMaxY() + 1), dx)
        out.append(dict(name=amp.getName(), data=(dy, dx), parallel=par,
                        serial=(sy, slice(sx.start + serialSkip, sx.stop)),
                        gain=amp.getGain(), readNoise=amp.getReadNoise()))
    return out


def clean(z, columns=True, nsigma=5):
    """Remove each column's (if ``columns``) and each row's median, and set pixels beyond ``nsigma`` to NaN."""
    z = np.array(z, dtype=float)
    if columns:
        z -= np.nanmedian(z, axis=0)[None, :]
    z -= np.nanmedian(z, axis=1)[:, None]
    s = 1.4826*np.nanmedian(np.abs(z))
    z[np.abs(z) > nsigma*s] = np.nan
    return z


def rowAcf(z, maxLag):
    """Autocorrelation along rows at lags 0..maxLag (lag 0 is 1), of an already-cleaned array."""
    v = np.nanmean(z*z)
    return np.r_[1.0, [np.nanmean(z[:, :-d]*z[:, d:])/v for d in range(1, maxLag + 1)]]


def simulateExtraction(rho, sigma=1.3, pitch=6.3, nFiber=40, nRow=6000, seed=1):
    """Width of flux/sqrt(reported variance) when noise with row autocorrelation ``rho`` (lags 0..L) is
    extracted as drp_stella does, with Gaussian profiles of ``sigma`` pixels at ``pitch`` pixels."""
    rng = np.random.default_rng(seed)
    rho = np.asarray(rho)
    L = len(rho) - 1
    width = int(nFiber*pitch + 40)
    x = np.arange(width)
    centers = 20 + pitch*np.arange(nFiber)
    prof = np.exp(-0.5*((x[None, :] - centers[:, None])/sigma)**2)
    prof[prof < 1e-3] = 0
    prof /= prof.sum(1, keepdims=True)
    n = 2*width                                       # circulant embedding of the stationary covariance
    c = np.zeros(n)
    c[:L + 1] = rho
    c[n - L:] = rho[1:][::-1]
    spec = np.clip(np.fft.rfft(c).real, 0, None)
    noise = np.fft.irfft(np.sqrt(spec)[None, :]*np.fft.rfft(rng.standard_normal((nRow, n)), axis=1),
                         n=n, axis=1)[:, :width]
    noise /= noise.std()
    flux = np.linalg.solve(prof @ prof.T, prof @ noise.T)
    reported = 1/(prof**2).sum(1)                     # sum(m^2 sigma^2)/(sum m^2)^2 with sigma = 1
    chi = (flux/np.sqrt(reported)[:, None])[5:-5]     # drop the edge fibres
    return robustWidth(chi)


def robustWidth(x):
    """IQR/1.349 of the finite values of x within 10 of their median."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    x = x[np.abs(x - np.median(x)) < 10]
    q = np.percentile(x, [25, 75])
    return (q[1] - q[0])/1.349
