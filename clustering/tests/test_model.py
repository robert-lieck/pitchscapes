from pathlib import Path
from unittest import TestCase

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np

import pitchscapes.plotting as pt
import pitchscapes.reader as rd
from pitchscapes import PitchScape
from pitchscapes_clustering import PitchScapeMixtureModel
import pitchscapes_clustering.plotting as cpt

DATA = Path(__file__).parent / 'data'


class TestModel(TestCase):

    def test_optimise(self):
        scape_JSB = rd.get_pitch_scape(str(DATA / 'Prelude_No_1_BWV_846_in_C_Major.mid'), prior_counts=1, normalise=True)
        scape_LvB = rd.get_pitch_scape(str(DATA / 'Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.mid'), prior_counts=1, normalise=True)
        model = PitchScapeMixtureModel(n_clusters=2)
        model.set_data(scapes=[scape_JSB, scape_LvB], n_samples=20)
        model.optimize()

    def test_periodic(self):
        positions = np.array([[0., 0.5], [1., 0.5], [0.5, 0.], [0.5, 1.]])
        for periodic in [False, True]:
            model = PitchScapeMixtureModel(periodic=periodic, init_noise=1.)
            # splitting clusters must not change the function
            split = model.new(clone=[2])
            self.assertEqual(periodic, split.periodic)
            values, split_values = [m.f(positions).detach().numpy() for m in [model, split]]
            np.testing.assert_allclose(split_values[..., 1], values[..., 0], atol=1e-5)
            # only the periodic model has the same values at the start and end
            self.assertEqual(periodic, np.allclose(values[0], values[1]))
            self.assertEqual(periodic, np.allclose(values[2], values[3]))

    def test_offset(self):
        positions = np.array([[0.3, 0.2]])
        a, b = [PitchScapeMixtureModel(offset=offset, init_noise=0).f(positions, normalise=False, log_rep=True)
                for offset in [0., 2.]]
        np.testing.assert_allclose((b - a).detach().numpy(), 2)

    def test_different_resolution(self):
        # increasing the resolution must not change the function (this is only exact in the periodic case)
        positions = np.random.uniform(0, 1, (10, 2))
        model = PitchScapeMixtureModel(n_center=2, n_width=1, periodic=True, init_noise=1.)
        for n_center, n_width in [(2, 1), (4, 1), (2, 3), (5, 3)]:
            new = model.new(n_center=n_center, n_width=n_width)
            np.testing.assert_allclose(new.f(positions).detach().numpy(), model.f(positions).detach().numpy(), rtol=1e-5)

    def test_new_pieces(self):
        def pieces():
            return [PitchScape(np.random.gamma(0.5, size=(20, 12)), prior_counts=1, normalise=True) for _ in range(3)]
        model = PitchScapeMixtureModel(n_clusters=2, n_center=1, n_width=1, init_noise=1.)
        model.set_data(scapes=pieces(), n_samples=6)
        first = model.assignments()
        np.testing.assert_allclose(first.sum(axis=(1, 2)), 1)
        # results must not be those of the old pieces
        model.set_data(scapes=pieces(), n_samples=6)
        self.assertFalse(np.allclose(model.assignments(), first))

    def test_restore_best(self):
        np.random.seed(0)
        model = PitchScapeMixtureModel(n_clusters=1, n_center=1, n_width=1)
        model.set_data(scapes=[PitchScape(values=np.random.gamma(0.5, size=(20, 12)), prior_counts=1, normalise=True)], n_samples=6)
        # large steps so that the loss does not decrease monotonically
        model.optimize(init_lr=1., final_lr=1., max_epochs=30, progress=False)
        losses = np.array(model.loss)[:, 0]
        self.assertGreater(losses[-1], losses.min())
        self.assertAlmostEqual(-float(model.log_likelihood()), losses.min())

    def test_invalid_scapes(self):
        values = np.random.gamma(0.5, size=(20, 12))
        for kwargs in [dict(), dict(normalise=True), dict(prior_counts=1)]:
            values[0] = 0 if kwargs else values[0]
            values[0, 0] = 1
            with self.assertRaises(ValueError):
                PitchScapeMixtureModel().set_data(scapes=[PitchScape(values=values, **kwargs)], n_samples=21)

    def test_old_import_paths(self):
        import pitchscapes
        import pitchscapes.model
        import pitchscapes.optimization
        from pitchscapes_clustering.optimization import WarmAdam
        self.assertIs(pitchscapes.PitchScapeMixtureModel, PitchScapeMixtureModel)
        self.assertIs(pitchscapes.model.PitchScapeMixtureModel, PitchScapeMixtureModel)
        self.assertIs(pitchscapes.optimization.WarmAdam, WarmAdam)
        for name in ['plot_loss', 'plot_piece_assignments', 'plot_cluster_assignments', 'plot_assignment']:
            self.assertIs(getattr(pt, name), getattr(cpt, name))

    def test_training_and_plotting(self):
        self.print_count = 0
        def pp():
            print(self.print_count)
            self.print_count += 1

        # read the original pieces
        counts_JSB, times_JSB = rd.pitch_class_counts(str(DATA / 'Prelude_No_1_BWV_846_in_C_Major.mid'))
        counts_LvB, times_LvB = rd.pitch_class_counts(str(DATA / 'Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.mid'))
        # generate artificial pieces by cutting start/end and transposing
        n_pieces = 2
        pieces = [[PitchScape(values=np.roll(c[s:e], shift=shift, axis=1), times=t[s:e + 1],
                              prior_counts=1, normalise=True)
                   for s, e, shift in zip(np.random.randint(0, 200, n_pieces),  # random start
                                          np.random.randint(len(c) - 200, len(c), n_pieces),  # random end
                                          np.random.randint(0, 12, n_pieces))]  # random transposition
                  for c, t in [(counts_JSB, times_JSB), (counts_LvB, times_LvB)]]
        # # plot the pieces
        # fig, axes = plt.subplots(2, n_pieces + 1, figsize=(3 * (n_pieces + 1), 3 * 2))
        # for ps, axs in zip(pieces, axes):
        #     for p, ax in zip(ps, axs):
        #         pt.key_scape_plot(scape=p, n_samples=30, ax=ax, legend=False)
        # pt.key_legend(horizontal=False, ax=plt.subplot2grid((2, n_pieces + 1), (0, n_pieces), rowspan=2, fig=fig))

        pp()

        # set up model and data
        data = pieces[0] + pieces[1]
        model = PitchScapeMixtureModel(n_clusters=2)
        model.set_data(scapes=data, n_samples=10)
        # train
        model.optimize()
        # plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, c in zip(axes, model.clusters()):
            pt.key_scape_plot(scape=c, n_samples=20, size=5, ax=ax, legend=False)
        pt.key_legend(horizontal=False, ax=axes[2])

        pp()

        # some plotting
        cpt.plot_loss(model.loss)
        cpt.plot_cluster_assignments(model.assignments())
        cpt.plot_piece_assignments(model.assignments())

        pp()

        # single-cluster low-resolution model
        model = PitchScapeMixtureModel(n_clusters=1,  # one cluster
                                       n_center=1,  # low horizontal resolution
                                       n_width=1)  # low vertical resolution
        model.set_data(scapes=data, n_samples=10)  # low number of samples, which is enough for the low resolution
        model.optimize()
        # cpt.plot_loss(model.loss)
        # pt.key_scape_plot(model.cluster(0), 10, size=5)

        pp()

        # only increase the resolution
        # everything else is copied from the old model, including the already learned parameters
        model = model.new(n_center=3,
                          n_width=3)
        model.set_data(scapes=data, n_samples=10)  # more samples for higher resolution
        model.optimize()
        # cpt.plot_loss(model.loss)
        # pt.key_scape_plot(model.cluster(0), 30, size=5)

        pp()

        # the one (and only) cluster is cloned twice
        model = model.new(clone=[2])
        model.set_data(scapes=data, n_samples=10)
        model.optimize()
        # cpt.plot_loss(model.loss)
        # for c in model.clusters():
        #     pt.key_scape_plot(c, 30, size=5)

        pp()

        # both clusters split into two
        model = model.new(clone=[2, 2])
        model.set_data(scapes=data, n_samples=10)
        model.optimize()
        # cpt.plot_loss(model.loss)
        # for c in model.clusters():
        #     pt.key_scape_plot(c, 30, size=5)
        # cpt.plot_cluster_assignments(model.assignments())
