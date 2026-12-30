from unittest import TestCase

import numpy as np
from numpy.testing import assert_array_equal

from pitchscapes.keyfinding import KeyEstimator, projection_score


class TestProjectionScore(TestCase):

    def setUp(self):
        self.counts = np.random.default_rng(0).gamma(0.5, size=(200, 12))
        self.weak = self.counts + 1000 * self.counts.sum(axis=1, keepdims=True)  # very strong uniform prior

    def test_same_estimate_as_correlation(self):
        estimate = KeyEstimator(scoring_func=projection_score).get_estimate(self.counts)
        profiles = KeyEstimator().profiles
        r = [[[np.corrcoef(c, np.roll(p, t))[0, 1] for t in range(12)] for p in profiles] for c in self.counts]
        assert_array_equal(estimate, KeyEstimator.argmin_scores(-np.array(r)))

    def test_prior_does_not_change_estimate_but_confidence(self):
        estimator = KeyEstimator(scoring_func=projection_score)
        assert_array_equal(estimator.get_estimate(self.counts), estimator.get_estimate(self.weak))
        self.assertTrue(np.all(np.ptp(estimator.get_score(self.weak), axis=(1, 2)) <
                               np.ptp(estimator.get_score(self.counts), axis=(1, 2)) / 1000))

    def test_euclidean_distance_favours_minor(self):
        # documents the problem: with a strong prior, the default finds minor for any input
        assert_array_equal(KeyEstimator().get_estimate(self.weak)[:, 0], 1)
        self.assertTrue(0.1 < KeyEstimator().get_estimate(self.counts)[:, 0].mean() < 0.9)
