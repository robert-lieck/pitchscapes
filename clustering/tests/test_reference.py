"""
Compare clustering results against stored reference data to make sure that refactoring does not change them.

The reference data in reference/clustering.npz was generated with version 0.2.0 of pitchscapes. Only regenerate it if
results are supposed to change, by running this module as a script (`python -m tests.test_reference`).
"""
from pathlib import Path
from unittest import TestCase

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose

from pitchscapes import PitchScape
from pitchscapes_clustering import PitchScapeMixtureModel
import pitchscapes_clustering.plotting as pt

REFERENCE_FILE = Path(__file__).parent / 'reference' / 'clustering.npz'


def compute():
    results = {}

    def add(name, *arrays):
        for idx, arr in enumerate(arrays):
            results[f"{name}.{idx}"] = np.asarray(arr)

    # artificial pieces (the seed also determines the model initialisation and batches below)
    np.random.seed(0)
    scapes = [PitchScape(values=np.random.gamma(0.5, size=(20, 12)), prior_counts=1, normalise=True) for _ in range(4)]

    def train(name, model, **kwargs):
        model.set_data(scapes=scapes, n_samples=6, **kwargs)
        model.optimize(n_batches=2, max_epochs=15, progress=False)
        add(name, model.loss, model.coefficients.detach().numpy(), model.assignments(), model.piece_log_like(),
            model.cluster_entropy(), *model.get_samples(5), model.cluster(0)[0.2, 0.7])

    # periodic, so that the results can be compared to those of version 0.2.0
    model = PitchScapeMixtureModel(n_clusters=2, n_center=2, n_width=2, periodic=True)
    train('model', model)
    # increase resolution and split clusters
    new_model = model.new(n_center=3, n_width=3, clone=[2, 1])
    train('new-model', new_model, piece_weights=np.array([1., 2., 0.5, 1.]))

    # plots
    fig, ax = pt.plot_loss(model.loss)
    add('plot-loss', *[line.get_xydata() for line in ax.lines])
    for name, plot in [('cluster', pt.plot_cluster_assignments), ('piece', pt.plot_piece_assignments)]:
        for marginals in [False, True]:
            fig, axes = plot(model.assignments(), with_marginals=marginals)
            add(f'plot-{name}-assignments-{marginals}', *[ax.images[0].get_array() for ax in axes])
    plt.close('all')
    return results


class TestReferenceClustering(TestCase):

    def test_reference(self):
        actual = compute()
        with np.load(REFERENCE_FILE) as reference:
            self.assertEqual(set(actual), set(reference.files))
            for name, value in actual.items():
                # training accumulates floating point differences between platforms
                assert_allclose(value, reference[name], rtol=1e-5, atol=1e-7, err_msg=name)


if __name__ == '__main__':
    REFERENCE_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE_FILE, **compute())
