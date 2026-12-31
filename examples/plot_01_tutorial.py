"""
Pitch Scape Tutorial
====================

This tutorial walks you through reading pieces and computing and plotting pitch scapes.
The methods are described in the paper
`Modelling Hierarchical Key Structure With Pitch Scapes <https://doi.org/10.5281/zenodo.4245558>`_
(Lieck & Rohrmeier, ISMIR 2020); please cite it when using this library for publications.

Throughout this tutorial, I will use two pieces as examples: Johann Sebastian Bach's *Prelude in C major (BWV 846)*
and Ludwig van Beethoven's "Moonlight Sonata" *Sonata No. 14 in C# minor (Op. 27, No. 2)*. Here is the first bar from
both:

.. image:: /Prelude_No_1_BWV_846_in_C_Major.png
   :alt: Johann Sebastian Bach, Prelude in C major, BWV 846
   :width: 45%

.. image:: /Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.png
   :alt: Ludwig van Beethoven, Sonata No. 14 in C# minor, Op. 27, No. 2
   :width: 45%

.. note::
   The MIDI files used here are in the ``tests/data`` folder of the
   `repository <https://github.com/robert-lieck/pitchscapes>`_. If you download this example as a Python file or
   Jupyter notebook, adapt ``data_dir`` below to point to where you saved them.
"""

# %%
# Quick Start
# -----------
#
# The quickest way to some nice plots is to load a piece and do a key-scape plot.

import numpy as np
import pitchscapes.reader as rd
import pitchscapes.plotting as pt

np.random.seed(0)  # make reproducible
data_dir = '../tests/data/'

# use the Bayesian estimate from the paper: one prior count per pitch class, normalised to a distribution
estimate = dict(prior_counts=1, normalise=True)
scape_JSB = rd.get_pitch_scape(data_dir + 'Prelude_No_1_BWV_846_in_C_Major.mid', **estimate)
scape_LvB = rd.get_pitch_scape(data_dir + 'Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.mid', **estimate)
pt.key_scape_plot(scape=scape_JSB, n_samples=100, size=5)
pt.key_scape_plot(scape=scape_LvB, n_samples=100, size=5)

# %%
# And here are the separate pitch-scape plots, you can see quite clearly that one is in C-major and the other in
# c#-minor.

pt.pitch_scape_plots(scape=scape_JSB, n_samples=30)
pt.pitch_scape_plots(scape=scape_LvB, n_samples=30)

# %%
# Step-by-Step
# ------------
#
# Now let's understand a bit more of what is going on behind the scenes. First some more imports and settings for
# later.

import matplotlib.pyplot as plt
from pitchscapes import PitchScape

np.set_printoptions(precision=3, linewidth=1000)  # for more compact printing

# %%
# Reading Files
# ^^^^^^^^^^^^^
#
# The ``get_pitch_scape`` function is a shortcut for doing two things:
#
# 1. using ``pitch_class_counts`` to read pitch-class counts from a file and
# 2. constructing a ``PitchScape`` object from these data.

counts, times = rd.pitch_class_counts(data_dir + 'Prelude_No_1_BWV_846_in_C_Major.mid')
print("data of the first quarter note of the first bar:")
print(counts[:6])
print(times[:7])
print(len(counts), len(times))

# %%
# The ``pitch_class_counts`` function returns a 2D-array of pitch-class counts for all time intervals where no
# note-on or note-off event happens (i.e. where the counts are constant) and a 1D-array of times that correspond to
# the interval boundaries. So there is one more element in times than in counts. The extremely short time intervals
# come from the MIDI exporter adding short silence between two consecutive notes, this can safely be ignored. From
# these data, we can construct a ``PitchScape`` object and plot it as above.

scape = PitchScape(values=counts, times=times)
pt.key_scape_plot(scape=scape, n_samples=100, size=5)

# %%
# Pitch scapes give you access to the pitch-class counts of any time interval between ``min_time`` and ``max_time``
# (time is measured in beats or quarter notes).

start, end = sorted(np.random.uniform(scape.min_time, scape.max_time, 2))
print(f"pitch counts in [{start}, {end}]:")
print(scape[start, end])

# %%
# As per default, these values correspond to the sum of all pitch-class counts within the specified time interval
# (the integral over the pitch-class density). If you want to have normalised values, just say so:

normalised_scape = PitchScape(values=counts, times=times, normalise=True)
print(f"normalised pitch counts in [{start}, {end}]:")
print(normalised_scape[start, end])

# %%
# In a key-scape plot you would hardly see the difference, because the values are normalised internally before
# estimating the key. But in the separate pitch-scape plots you can see the difference if you disable the internal
# normalisation of the plotting function:

# normalisation done by pitch scape, not by the plotting function
pt.pitch_scape_plots(scape=normalised_scape, n_samples=30, normalise=False)
# no normalisation: you see counts summing up towards the top
pt.pitch_scape_plots(scape=scape, n_samples=30, normalise=False)
# normalisation done by the plotting function, not by the pitch scape (default)
pt.pitch_scape_plots(scape=scape, n_samples=30)

# %%
# **Note:** *Unnormalised* pitch-scape plots of a *normalised* pitch scape (first figure) look exactly like
# *normalised* pitch-scape plots (default) of an *unnormalised* (default) pitch scape (third figure).
#
# Plotting
# ^^^^^^^^
#
# You can control several aspects of the plots, such as changing the resolution

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
pt.key_scape_plot(scape=scape, n_samples=10, ax=axes[0], legend=False)
pt.key_scape_plot(scape=scape, n_samples=30, ax=axes[1], legend=False)
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[2], legend=False)
pt.key_scape_plot(scape=scape, n_samples=150, ax=axes[3], legend=False)
fig.tight_layout()

# %%
# changing properties of the legend

fig, axes = plt.subplots(1, 10, figsize=(25, 2.5))
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[0], legend=False)
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[1], location='top')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[2], location='bottom')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[3], location='left')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[4], location='right')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[5], location='top left')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[6], location='top right')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[7], location='left small')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[8], location='right small')
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[9], x_scale=0.5, y_scale=4, x_offset=0.7, y_offset=0.3,
                  horizontal=True, fontsize=5, label_size=0.5, aspect=0.5)
fig.tight_layout()

# %%
# choosing chromatic or fifths-based colouring (note that the legend also changes) – fifths-based colouring is more
# "harmonic" and less contrasting, both have their pros and cons

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[0], circle_of_fifths=False)
pt.key_scape_plot(scape=scape, n_samples=50, ax=axes[1], circle_of_fifths=True)
fig.tight_layout()

# %%
# **Note:** You can set this property globally to ``True`` or ``False`` with ``pt.set_circle_of_fifths()``.
#
# Or choosing an entirely different colour palette.

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
pt.key_scape_plot(scape=scape, n_samples=100, ax=axes[0], palette=np.random.uniform(0, 1, (12, 2, 3)))
pt.key_scape_plot(scape=scape, n_samples=100, ax=axes[1], palette=np.random.uniform(0, 1, (12, 2, 3)))
fig.tight_layout()

# %%
# What Next?
# ^^^^^^^^^^
#
# The other examples show how to get the underlying data (:doc:`plot_03_pitch_class_distributions`), what the
# parameters of the estimate mean (:doc:`plot_05_sample_scape`), and how keys are estimated
# (:doc:`plot_07_key_estimates`). To group pieces by their typical key structure, have a look at the
# `pitchscapes-clustering <https://robert-lieck.github.io/pitchscapes/clustering/>`_ package.

# sphinx_gallery_thumbnail_number = 1
