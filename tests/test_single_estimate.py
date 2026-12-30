from unittest import TestCase

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose

import pitchscapes.plotting as pt
import pitchscapes.reader as rd


class TestSingleEstimate(TestCase):
    """The scape defines the estimate; plotting it must not change it."""

    def test_key_scape_plot(self):
        file = './tests/data/Prelude_No_1_BWV_846_in_C_Major.mid'
        n = 9
        for kwargs in [dict(), dict(prior_counts=1), dict(prior_counts=1, normalise=True)]:
            scape = rd.get_pitch_scape(file, **kwargs)
            fig, ax = pt.key_scape_plot(scape=scape, n_samples=n + 1, legend=False)
            assert_allclose(ax.collections[0].get_facecolors(),
                            pt.samples_to_key(rd.sample_scape(n, scape=scape)))
        plt.close('all')
