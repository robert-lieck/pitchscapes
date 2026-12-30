from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scapeplot import geometry as g


class TestGeometry(TestCase):

    def test_resolution(self):
        self.assertEqual([1, 2, 3, 4], [g.resolution(s) for s in [1, 3, 6, 10]])
        for size in [0, 2, 4, 5, 7]:
            self.assertRaises(ValueError, g.resolution, size)

    def test_orders(self):
        # examples from the documentation of triangularmap.TMap
        assert_array_equal(g.reorder(np.arange(10), "start_end", "top_down"), [3, 2, 6, 1, 5, 8, 0, 4, 7, 9])
        assert_array_equal(g.reorder(np.arange(10), "top_down", "start_end"), [6, 3, 1, 0, 7, 4, 2, 8, 5, 9])
        self.assertRaises(ValueError, g.windows, 3, "unknown")

    def test_centers_and_cells(self):
        times = [0, 1, 3, 7]
        assert_allclose(g.centers(3, times), [[3.5, 7], [1.5, 3], [4, 6], [0.5, 1], [2, 2], [5, 4]])
        cells = g.cells(3, times)
        assert_allclose(cells[0], [[1.5, 3], [3.5, 7], [4, 6], [2, 2]])
        assert_allclose(cells[3], [[0, 0], [0.5, 1], [1, 0], [np.nan] * 2])
        for order in g.ORDERS:
            assert_allclose(g.cells(3, times, order)[:, 1], g.centers(3, times, order))
            assert_allclose(g.reorder(g.cells(3, times, order), order, "top_down"), cells)
        self.assertRaises(ValueError, g.cells, 3, [0, 1, 2])

    def test_triangles(self):
        for order in g.ORDERS:
            for n in [2, 3, 6]:
                points = g.centers(n, order=order)
                i, j, k = g.triangles(n, order)
                self.assertEqual((n - 1) ** 2, len(i))
                a, b = points[j] - points[i], points[k] - points[i]
                area = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
                # same orientation, and together they cover the triangle between the outermost points exactly
                self.assertTrue(np.all(area < 0))
                self.assertAlmostEqual(-area.sum(), ((n - 1) / n) ** 2 / 2)

    def test_border(self):
        assert_array_equal(g.border(3), [3, 1, 0, 0, 2, 5, 5, 4, 3])

    def test_interpolate_rows(self):
        centers = g.centers(4)
        for order in g.ORDERS:
            path = g.interpolate_rows(g.reorder(centers, "top_down", order), [0, 0.5, 1], order)
            self.assertEqual((3, 4, 2), path.shape)
            assert_allclose(path[0], [[0.5, 1], [0.375, 0.75], [0.25, 0.5], [0.125, 0.25]])
            assert_allclose(path[1], [[0.5, 1], [0.5, 0.75], [0.5, 0.5], [0.5, 0.25]])
            assert_allclose(path[2], [[0.5, 1], [0.625, 0.75], [0.75, 0.5], [0.875, 0.25]])
