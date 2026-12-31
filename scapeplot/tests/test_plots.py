from unittest import TestCase

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose

from scapeplot import mpl, ply, reorder

COLOURS = np.random.default_rng(0).uniform(0, 1, (10, 3))


class TestMatplotlib(TestCase):

    def tearDown(self):
        plt.close('all')

    def test_orders_look_the_same(self):
        drawn = []
        for order in ["top_down", "start_end"]:
            ax = mpl.scape_plot(reorder(COLOURS, "top_down", order), order=order)
            drawn.append(sorted((*np.round(p.vertices[1], 6), *np.round(c, 6))
                                for p, c in zip(ax.collections[0].get_paths(), ax.collections[0].get_facecolors())))
        assert_allclose(drawn[0], drawn[1])

    def test_values(self):
        ax = mpl.scape_plot([-2, 0, np.nan], times=[0, 1, 5], cmap='viridis')
        assert_allclose(ax.collections[0].get_facecolors()[:2], plt.get_cmap('viridis')([0., 0.5]))
        self.assertEqual((0, 5), ax.get_xlim())
        for wrong in [np.zeros(4), np.zeros((3, 2))]:
            self.assertRaises(ValueError, mpl.scape_plot, wrong)


class TestPlotly(TestCase):

    def test_colours(self):
        fig = ply.scape_plot(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        self.assertEqual(('rgb(255,0,0)', 'rgb(0,255,0)', 'rgb(0,0,255)'), tuple(fig.data[0].vertexcolor))
        self.assertRaises(ValueError, ply.scape_plot, COLOURS * 255)

    def test_time_slider(self):
        times = np.linspace(0, 1, 5)
        fig = ply.scape_plot(COLOURS, times=times)
        self.assertEqual(5, len(fig.frames))
        self.assertEqual(5, len(fig.layout.sliders[0].steps))
        self.assertTrue(all(f.traces == (1,) for f in fig.frames))

    def test_parts(self):
        xyz = ply.flat(4)
        for part in [ply.points, ply.tip, ply.surface, ply.border]:
            fig = ply.figure(dark=True)
            fig.add_trace(part(*xyz, COLOURS))
        x, y, z = ply.flat(4, order="start_end")
        self.assertEqual(1, ply.tip(x, y, z, COLOURS, order="start_end").y[0])
