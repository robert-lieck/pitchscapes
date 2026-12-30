"""
Compare current results against stored reference data to make sure that refactoring does not change them.

The reference data in tests/reference/core.npz was generated with version 0.2.0. Only regenerate it if results are
supposed to change, by running (from the repository root)

    python -m tests.test_reference
"""
from pathlib import Path
from unittest import TestCase
import warnings

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import pitchscapes.plotting as pt
import pitchscapes.reader as rd
from pitchscapes.keyfinding import KeyEstimator
from pitchscapes.util import coords_from_times, key_estimates_to_str

DATA = Path(__file__).parent / 'data'
REFERENCE_FILE = Path(__file__).parent / 'reference' / 'core.npz'


def drawn_cells(ax):
    """Corner points and colours of the cells that were actually drawn by a scape plot."""
    collection, = ax.collections
    corners = np.array([path.vertices for path in collection.get_paths()])
    return corners, collection.get_facecolors()


def drawn_legend(ax):
    """Labels, positions and colours of a key legend."""
    return (np.array([t.get_text() for t in ax.texts]),
            np.array([t.get_position() for t in ax.texts]),
            np.array([(*p.center, p.width, p.height) for p in ax.patches]),
            np.array([p.get_facecolor() for p in ax.patches]))


def compute():
    results = {}

    def add(name, *arrays):
        for idx, arr in enumerate(arrays):
            results[f"{name}.{idx}"] = np.asarray(arr)

    # scapes and sampling
    bach = str(DATA / 'Prelude_No_1_BWV_846_in_C_Major.mid')
    beethoven = str(DATA / 'Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.mid')
    scape = rd.get_pitch_scape(bach)
    times = np.array([0., 1.3, 2., 7.77, scape.max_time])
    add('scape', [scape[s, e] for i, s in enumerate(times) for e in times[i + 1:]])
    for name, file in [('bach', bach), ('beethoven', beethoven)]:
        for kwargs in [dict(), dict(normalise=True), dict(prior_counts=1., normalise=True)]:
            add(f'sample_scape-{name}-{sorted(kwargs)}', rd.sample_scape(8, file_path=file, **kwargs))
        add(f'sample_piece-{name}', *rd.sample_piece(8, file_path=file))
        add(f'sample_density-{name}', rd.sample_density(8, file_path=file))
    add('coords', *coords_from_times(times, start_end_idx=True, start_end_time=True, center_width=True, coords=True))

    # key finding and colours
    counts = rd.sample_scape(8, file_path=beethoven)
    estimates = KeyEstimator().get_estimate(counts)
    add('key-estimates', estimates, key_estimates_to_str(estimates))
    for profiles in KeyEstimator.profiles:
        add(f'key-scores-{profiles}', KeyEstimator(profiles=profiles).get_score(counts))
    for fifths in [False, True]:
        add(f'key-colours-{fifths}', pt.key_scores_to_color(KeyEstimator().get_score(counts), circle_of_fifths=fifths))

    # plots
    for fifths in [False, True]:
        fig, ax = pt.key_scape_plot(scape=scape, n_samples=9, circle_of_fifths=fifths)
        add(f'key-scape-plot-{fifths}', *drawn_cells(ax), *drawn_legend(ax), ax.get_xlim(), ax.get_ylim())
    for location in ['top', 'bottom', 'left', 'right', 'top left', 'top right', 'left small', 'right small']:
        fig, ax = pt.key_legend(location=location, circle_of_fifths=True, sharp_flat='both')
        add(f'legend-{location}', *drawn_legend(ax))
    fig, axes = pt.pitch_scape_plots(scape=scape, n_samples=6)
    for idx, ax in enumerate(axes):
        add(f'pitch-scape-plots-{idx}', *drawn_cells(ax), ax.get_xlim(), ax.get_ylim(), ax.get_xlabel())
    for name, arr, kwargs in [('values', np.arange(10) - 4., dict()),
                              ('rgba', np.linspace(0, 1, 40).reshape(10, 4), dict()),
                              ('times', np.arange(10.), dict(times=[0, 1, 3, 3.5, 6]))]:
        fig, ax = plt.subplots()
        pt.scape_plot_from_array(arr, ax=ax, **kwargs)
        add(f'from-array-{name}', *drawn_cells(ax), ax.get_xlim(), ax.get_ylim())
    fig, ax = plt.subplots()
    pt.compare_key_profiles(counts[0], ax=ax)
    add('compare-key-profiles', [p.get_height() for p in ax.patches], ax.get_xlabel())
    plt.close('all')
    return results


def assert_same_results(actual, reference):
    assert set(actual) == set(reference.files)
    for name, value in actual.items():
        if value.dtype.kind == 'U':
            assert_array_equal(value, reference[name], err_msg=name)
        else:
            assert_allclose(value, reference[name], rtol=1e-7, atol=1e-9, err_msg=name)


class TestReference(TestCase):

    def test_reference(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            actual = compute()
        with np.load(REFERENCE_FILE) as reference:
            assert_same_results(actual, reference)


if __name__ == '__main__':
    REFERENCE_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE_FILE, **compute())
