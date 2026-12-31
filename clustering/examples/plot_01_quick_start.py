"""
Quick Start
===========

This example trains a model with two clusters on two pieces: Johann Sebastian Bach's *Prelude in C major (BWV 846)*
and Ludwig van Beethoven's "Moonlight Sonata" *Sonata No. 14 in C# minor (Op. 27, No. 2)*. This is not a realistic
data set, but it shows all the steps.
"""

import matplotlib.pyplot as plt
import numpy as np
import pitchscapes.plotting as pt
import pitchscapes.reader as rd
from pitchscapes_clustering import PitchScapeMixtureModel

np.random.seed(0)  # make reproducible

# %%
# Read the pieces. The model needs pitch scapes that are normalised and never zero, so we use ``prior_counts=1`` and
# ``normalise=True``, which is the Bayesian estimate from the paper.

files = ['../tests/data/Prelude_No_1_BWV_846_in_C_Major.mid',
         '../tests/data/Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.mid']
scapes = [rd.get_pitch_scape(file, prior_counts=1, normalise=True) for file in files]

# %%
# Train a model with two clusters. ``n_samples`` is the resolution at which the pieces are compared. By default, the
# progress is printed during training.

model = PitchScapeMixtureModel(n_clusters=2)
model.set_data(scapes=scapes, n_samples=20)
model.optimize(progress=False)

# %%
# Clusters are pitch scapes themselves, so they can be plotted in the same way as pieces. The pieces are in the upper
# row, the clusters in the lower row.

fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for ax, scape, title in zip(axes[0], scapes, ['Bach', 'Beethoven']):
    pt.key_scape_plot(scape, n_samples=50, ax=ax, legend=False)
    ax.set_title(title)
for idx, ax in enumerate(axes[1]):
    pt.key_scape_plot(model.cluster(idx), n_samples=50, ax=ax, legend=False)
    ax.set_title(f'Cluster {idx}')
pt.key_legend()
plt.show()

# %%
# Do you recognise which cluster represents which piece? Clusters do not depend on the transposition of the pieces,
# but we have to choose a transposition for plotting them. The model starts with a bias towards the white keys of the
# piano (C major and A minor), so a cluster of pieces in minor is usually shown in A minor.
#
# The assignments tell us the probability of each piece belonging to each cluster. They have one value per piece,
# cluster, and transposition, so we take the sum over transpositions.

print(model.assignments().sum(axis=2).round(3))
