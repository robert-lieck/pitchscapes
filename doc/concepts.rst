Concepts
========

This page explains the terms and conventions that are used throughout the library.

Pitch scapes and time windows
-----------------------------

A :class:`~pitchscapes.scapes.PitchScape` is indexed with the start and end time of a window: ``scape[start, end]``. The
result is an array with one value for each of the twelve pitch classes (C, C#, D, ..., B). Start and end can be any times
between ``scape.min_time`` and ``scape.max_time``. Time is measured in quarter notes.

In a scape plot, each window is a point: its center on the horizontal axis, and its width on the vertical axis. The bottom
row therefore shows short windows, and the top is the entire piece.

Counts, densities, and prior counts
-----------------------------------

There are three common ways of computing the values:

- *Counts* (default): how many notes of each pitch class are sounding, summed up over time.
- *Distribution* (``normalise=True``): the relative duration of the pitch classes. Every moment in time has the same weight,
  no matter how many notes are sounding.
- *Bayesian estimate* (``prior_counts=1, normalise=True``): the estimate of the distribution used in the paper. It is close
  to uniform for short windows, which contain little information, and is never zero.

The parameters are the same for :class:`~pitchscapes.scapes.PitchScape`, :func:`~pitchscapes.reader.get_pitch_scape`, and
:func:`~pitchscapes.reader.sample_scape` when reading from a file. Plots and the clustering model use the values exactly as
defined by the pitch scape. :doc:`auto_examples/plot_05_sample_scape` shows the effect of the parameters.

Sampling and resolution
-----------------------

For plotting or further analysis, a pitch scape is evaluated for all windows between equally spaced points in time.
There are two ways to specify the resolution:

- :func:`~pitchscapes.reader.sample_scape` takes the number of time *intervals*. For ``n`` intervals, there are
  ``n * (n + 1) / 2`` windows.
- Plotting functions, :func:`~pitchscapes.util.sample_scape_grid`, and the clustering model take the number of *points in
  time* ``n_samples``, including the start and the end. This is one more than the number of intervals.

Windows are always ordered by their start time and then by their end time. Other packages, such as `triangularmap
<https://github.com/robert-lieck/triangularmap>`_, store the widest window first and then go through the plot row by row.
``scapeplot.reorder`` converts between the two.

Keys
----

A key is a pair of *mode* and *tonic*. The mode is 0 for major and 1 for minor. The tonic is a pitch class from 0 (C) to 11
(B). :class:`~pitchscapes.keyfinding.KeyEstimator` finds the key by comparing a distribution to a typical major and minor
distribution (a *key profile*) in all twelve transpositions. Lower scores are better.

With the default score (the Euclidean distance), short windows are more often estimated to be in minor than they should be,
in particular in combination with prior counts. If the mode of short windows matters, use a score without this
preference:

.. code-block:: python

   from pitchscapes.keyfinding import KeyEstimator, projection_score

   key_estimator = KeyEstimator(scoring_func=projection_score)

The colours of keys are explained in :doc:`auto_examples/plot_07_key_estimates`.
