"""Claude: tests of thetaphi.gammaCheck's fitting (fitVisit, splitGradients) on synthetic data"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thetaphi.gammaCheck import chebyshevDesign, fitVisit, splitGradients   # noqa: E402


class GammaCheckTestCase(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12345)
        num = 2000
        rr, aa = 225*np.sqrt(self.rng.uniform(0, 1, num)), self.rng.uniform(0, 2*np.pi, num)
        self.x, self.y = rr*np.cos(aa), rr*np.sin(aa)
        self.spectrograph = self.rng.integers(1, 5, num)
        self.offsets = {1: 0.01, 2: -0.02, 3: 0.005, 4: 0.0}

    def makeVisit(self, coeffs, order, noise=0.003, outliers=20):
        """ln(level) with spectrograph offsets, gamma's terms, noise and a few outliers"""
        resid = chebyshevDesign(self.x, self.y, order, 250.0) @ np.asarray(coeffs)
        resid += np.array([self.offsets[ss] for ss in self.spectrograph])
        resid += self.rng.normal(0, noise, len(resid))
        resid[self.rng.choice(len(resid), outliers, replace=False)] += 0.2
        return resid

    def testFitVisit(self):
        """The fit recovers order-1 and order-2 terms, ignoring the spectrograph offsets and outliers"""
        coeffs = np.array([0.0165, 0.0245, 0.003, -0.002, 0.001])
        fit = fitVisit(self.makeVisit(coeffs, 2), self.x, self.y, self.spectrograph, 2, 250.0)
        np.testing.assert_allclose(fit.coeffs, coeffs, atol=4e-4)
        self.assertLess(abs(fit.rms - 0.003), 3e-4)
        self.assertLess(fit.numFibers, len(self.x) - 15)                          # outliers rejected

    def testSplitGradients(self):
        """A PFI-fixed and a telescope-fixed gradient are separated given a range of rotator angles"""
        pfiFixed, telFixed = np.array([0.002, -0.001]), np.array([0.004, 0.003])
        insrot = self.rng.uniform(-170, 170, 300)
        rot = np.deg2rad(insrot)
        grads = np.stack([pfiFixed[0] + telFixed[0]*np.cos(rot) + telFixed[1]*np.sin(rot),
                          pfiFixed[1] - telFixed[0]*np.sin(rot) + telFixed[1]*np.cos(rot)], axis=1)
        grads += self.rng.normal(0, 0.0015, grads.shape)
        split = splitGradients(grads, insrot)
        np.testing.assert_allclose(split.pfiFixed, pfiFixed, atol=4*split.pfiFixedErr.max())
        np.testing.assert_allclose(split.telescopeFixed, telFixed, atol=4*split.telescopeFixedErr.max())
        self.assertLess(split.pfiFixedErr.max(), 2e-4)
        m2 = np.stack([pfiFixed[0] + telFixed[0]*np.cos(2*rot) + telFixed[1]*np.sin(2*rot),
                       pfiFixed[1] - telFixed[0]*np.sin(2*rot) + telFixed[1]*np.cos(2*rot)], axis=1)
        m2 += self.rng.normal(0, 0.0015, m2.shape)
        split2 = splitGradients(m2, insrot, m=2)                                  # m = 2 turns with 2 INSROT
        np.testing.assert_allclose(split2.pfiFixed, pfiFixed, atol=4*split2.pfiFixedErr.max())
        np.testing.assert_allclose(split2.telescopeFixed, telFixed, atol=4*split2.telescopeFixedErr.max())
        narrow = splitGradients(grads[:50], np.full(50, 10.0))                    # no rotator range
        self.assertTrue(np.all(np.isnan(narrow.telescopeFixed)))


if __name__ == "__main__":
    unittest.main()
