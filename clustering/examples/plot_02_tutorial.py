"""
Clustering Tutorial
===================

This tutorial shows how to train a :class:`~pitchscapes_clustering.model.PitchScapeMixtureModel` on several pieces,
how to interpret the results, and how to refine a model step by step. The model is described in the paper `Modelling
Hierarchical Key Structure With Pitch Scapes <https://doi.org/10.5281/zenodo.4245558>`_ (Lieck & Rohrmeier, ISMIR
2020). If you are new to pitch scapes, start with the `pitch scape tutorial
<https://robert-lieck.github.io/pitchscapes/auto_examples/plot_01_tutorial.html>`_.
"""

import matplotlib.pyplot as plt
import numpy as np
import pitchscapes.plotting as pt
import pitchscapes.reader as rd
from pitchscapes import PitchScape
from pitchscapes_clustering import PitchScapeMixtureModel
import pitchscapes_clustering.plotting as cpt

np.random.seed(0)  # make reproducible
data_dir = '../tests/data/'

# the model needs the Bayesian estimate from the paper: one prior count per pitch class, normalised to a distribution
estimate = dict(prior_counts=1, normalise=True)

# %%
# Data
# ----
#
# We need more than one piece per cluster. For this we will cut random parts off the beginning
# and end of Bach's and Beethoven's piece and randomly transpose them to artificially generate two clusters of similar
# but not identical pieces.

# read the original pieces
counts_JSB, times_JSB = rd.pitch_class_counts(data_dir + 'Prelude_No_1_BWV_846_in_C_Major.mid')
counts_LvB, times_LvB = rd.pitch_class_counts(data_dir + 'Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.mid')
# generate artificial pieces by cutting start/end and transposing
n_pieces = 5
pieces = [[PitchScape(values=np.roll(c[s:e], shift=shift, axis=1), times=t[s:e + 1], **estimate)
           for s, e, shift in zip(np.random.randint(0, 200, n_pieces),                # random start
                                  np.random.randint(len(c) - 200, len(c), n_pieces),  # random end
                                  np.random.randint(0, 12, n_pieces))]                # random transposition
          for c, t in [(counts_JSB, times_JSB), (counts_LvB, times_LvB)]]
# plot the pieces
fig, axes = plt.subplots(2, n_pieces + 1, figsize=(3 * (n_pieces + 1), 3 * 2))
for ps, axs in zip(pieces, axes):
    for p, ax in zip(ps, axs):
        pt.key_scape_plot(scape=p, n_samples=30, ax=ax, legend=False)
pt.key_legend(horizontal=False, ax=plt.subplot2grid((2, n_pieces + 1), (0, n_pieces), rowspan=2, fig=fig))
fig.tight_layout()

# %%
# Training
# --------
#
# Now we set up a model with two clusters, provide the pieces as data and train it.

# set up model and data
data = pieces[0] + pieces[1]
model = PitchScapeMixtureModel(n_clusters=2)
model.set_data(scapes=data, n_samples=20)
# train
model.optimize(progress=False)
# plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, c in zip(axes, model.clusters()):
    pt.key_scape_plot(scape=c, n_samples=20, size=5, ax=ax, legend=False)
pt.key_legend(horizontal=False, ax=axes[2])
fig.tight_layout()

# %%
# You can look at the learning progress. Note the downwards kink: this is where the two clusters (which were
# initialised almost identically) separated to capture the two different groups of pieces. There might also be some
# upward wiggles or spikes towards the end. This happens if the gradient step is too large and can be counteracted
# with a smaller learning rate.
#
# **Note:** The best parameter set (with smallest loss) is remembered and restored after the optimisation.

cpt.plot_loss(model.loss)

# %%
# We can also look at the assignments, first separated by cluster:

cpt.plot_cluster_assignments(model.assignments())

# %%
# The marginal on the right indicates the probability of a piece being assigned to the specific cluster, the
# "interior" shows how this probability is distributed over different transpositions. Very clearly, the two groups of
# pieces are correctly assigned to the two clusters. Also the transposition was correctly inferred – you can check
# with the key-scape plots above. We can also look at the assignment separated by pieces:

cpt.plot_piece_assignments(model.assignments())

# %%
# Progressive and Hierarchical Clustering
# ---------------------------------------
#
# OK, this was good to get an intuition of how training the model works. But in practice, we will usually have
# larger data sets and more than two clusters (maybe we don't even know in advance how many clusters we want to have)
# and these models take a while to train. So we may want to progressively refine the model and split clusters
# hierarchically, starting with a very simple model.

model = PitchScapeMixtureModel(n_clusters=1,  # one cluster
                               n_center=1,    # low horizontal resolution
                               n_width=1)     # low vertical resolution
model.set_data(scapes=data, n_samples=10)  # low number of samples, which is enough for the low resolution
model.optimize(progress=False)
cpt.plot_loss(model.loss)
pt.key_scape_plot(model.cluster(0), 10, size=5)

# %%
# Now – and this is the important new technique – we can derive new and more complex models from the pretrained one.
# Let's first simply increase the resolution.

# only increase the resolution – everything else is copied from the old model, including the already learned parameters
model = model.new(n_center=3, n_width=3)
model.set_data(scapes=data, n_samples=30)  # more samples for higher resolution
model.optimize(progress=False)
cpt.plot_loss(model.loss)
pt.key_scape_plot(model.cluster(0), 30, size=5)

# %%
# Now it's time to have more clusters. This can be done by cloning the existing ones.

model = model.new(clone=[2])  # the one and only cluster is cloned twice
model.set_data(scapes=data, n_samples=30)
model.optimize(progress=False)
cpt.plot_loss(model.loss)
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, c in zip(axes, model.clusters()):
    pt.key_scape_plot(c, 30, ax=ax, legend=False)

# %%
# Here we are, this looks like the clusters matching the two original pieces. We can confirm this by looking at the
# cluster assignments.

cpt.plot_cluster_assignments(model.assignments())

# %%
# With a real data set we might now go on splitting and refining the clusters. With our small artificial data set,
# just for fun, we will end by splitting each of the two clusters into five and see whether they can separate the
# single pieces – which might not be possible, depending on how similar they turned out to be.

model = model.new(clone=[5, 5])  # both clusters split into five
model.set_data(scapes=data, n_samples=30)
model.optimize(progress=False)
cpt.plot_loss(model.loss)
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for ax, c in zip(axes.flatten(), model.clusters()):
    pt.key_scape_plot(c, 30, ax=ax, legend=False)
cpt.plot_cluster_assignments(model.assignments())

# %%
# Some technical details...
# -------------------------
#
# There are some technical details about the training procedure worth knowing.
#
# Empty Clusters
# ^^^^^^^^^^^^^^
#
# The optimisation space is very high-dimensional, which means that any random initialisation is likely to be totally
# off any of the data points. This can cause a problem: If multiple clusters are very similar but all very much off
# the data, they will enter a "race" towards the data, which probably only one of them will win. The cluster that is
# nearest to the data will be most attracted and therefore in the next step be even more ahead of the others. The
# result is "empty" clusters that do not have any data points assigned to them. This can be avoided by starting with
# only a single cluster and initialising new clusters by splitting/cloning existing ones, as demonstrated above. The
# safest is to only do binary splits; when splitting into more components (as in the last example above) this may
# also lead to clusters being "left behind" and ending up empty.
#
# Splitting Clusters and Learning Rate
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# A challenge with progressive and hierarchical clustering is that when splitting a cluster, the initial parameters
# are very close to each other *and* very close to an optimum (after all they correspond to the optimum before
# splitting). This implies two things:
#
# 1. We need to separate them a bit so they can take different paths in the subsequent optimisation. This is done by
#    adding some noise to the parameters to shift them a bit into some random direction. Now, as they were close to an
#    optimum, a random direction is highly unlikely to improve the model or even leave the loss unchanged. So you will
#    see the model to drop a bit in quality (increase in loss) after splitting. This is not a problem and will quickly
#    vanish at the beginning of the subsequent optimisation. The point where the split clusters really start
#    separating shows up as a downward kink in the loss: Before that point they jointly sit on a saddle point of the
#    objective function; after that point one runs down one side of the saddle and the other one the other side.
# 2. As the clusters already are close to an optimum, we want to make sure not to mess up their parameters by taking
#    huge gradient steps in the wrong direction. Especially, because the noise we have to add for separating them will
#    also introduce noise in the gradients. We therefore employ a custom adaptation of the Adam optimiser (it's called
#    *WarmAdam* because it's for warm starts) that has an initial learning rate and then slowly transitions to a final
#    learning rate. The initial learning rate is set to zero by default, which allows Adam to get an idea of how the
#    gradients look like before starting to run after it. It will then slowly transition to the final learning rate to
#    actually make progress. In the loss plots you see the small initial learning rate at the beginning where there is
#    little progress before the model dives into the optima as the learning rate increases and the loss starts
#    decreasing more rapidly. The final flattening is not induced by a change in learning rate but is the usual and
#    desired convergence to an optimum.

# sphinx_gallery_thumbnail_number = 1
