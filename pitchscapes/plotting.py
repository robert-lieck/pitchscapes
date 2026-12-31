"""
Plots of pitch scapes, keys, and key profiles with Matplotlib.

The colours of keys are defined in :mod:`pitchscapes.keycolours`. Scape plots of other data can be drawn with
:func:`scape_plot_from_array` or directly with the `scapeplot` package.
"""
import numpy as np
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import matplotlib.cm as color_map
from scapeplot.mpl import draw_cells

from ._clustering import import_clustering
from .keycolours import (set_circle_of_fifths, get_circle_of_fifths, minor_shift, get_key_colour, counts_to_colors,
                         key_scores_to_color, samples_to_key)
from .keyfinding import KeyEstimator
from .util import sample_scape_grid, axis_set_invisible, pitch_classes_sharp, pitch_classes_flat, coords_from_times


def set_axis_off(ax):
    """Hide the frame, ticks, and background of the axes"""
    axis_set_invisible(ax=ax, splines=True, ticks='all', patch=True)


def key_legend(ax=None,
               sharp_flat='sharp',
               location='top',
               circle_of_fifths=None,
               horizontal=None,
               x_scale=None,
               y_scale=None,
               aspect=1.,
               x_offset=None,
               y_offset=None,
               palette=None,
               label_size=None,
               fontsize=None,
               axis_off=True,
               equal_axes_aspect=True):
    """
    Plot a legend with the colours of all keys. Upper-case labels are major keys, lower-case labels are minor keys.

    :param ax: axis to plot to or None to create
    :param sharp_flat: one of ['sharp', 'flat']; whether to use sharps or flats as accidentals
    :param location: one of ['centre', 'top', 'bottom', 'left', 'right', 'top left', 'top right', 'left small',
     'right small'] (default: 'top'); determines the default values of horizontal, label_size, fontsize, x_scale, y_scale,
     x_offset, and y_offset, which can be overwritten by providing them explicitly. The values stated for them below are
     those of 'centre'.
    :param circle_of_fifths: bool or None (default); whether to arrange keys chromatically (False) or along the circle
     of fifths (True); if None the value is determined from the default, which can be set via set_circle_of_fifths.
    :param horizontal: orientation of the legend: horizontal (True) or vertical False
    :param x_scale: scaling along x-direction (default: 1.)
    :param y_scale: scaling along y-direction (default: 1.)
    :param aspect: aspect ratio (default: 1.); determines the aspect ratio (width/height) of the legend elements; if
     the x- and y-axes are not scalled equally, this can be used to retain circular legend elements
    :param x_offset: change position in x-direction (default: 0.5)
    :param y_offset: change position in y-direction (default: 0.5)
    :param palette: palette argument used in get_key_colour
    :param label_size: scales the size of the legend elements (default: 0.8)
    :param fontsize: fontsize of the legend elements' text (default: 10)
    :param axis_off: whether to turn off axis visibility (default: True)
    :param equal_axes_aspect: whether to set equal aspect ratio for the axes (default: True)
    :return: None (if ax was provided) or newly created figure and axis
    """
    if circle_of_fifths is None:
        circle_of_fifths = get_circle_of_fifths()
    # set defaults
    horizontal_ = True
    label_size_ = 0.8
    fontsize_ = 10
    x_scale_ = 1.
    y_scale_ = 1.
    x_offset_ = 0.5
    y_offset_ = 0.5
    # set location specific defaults
    if location == 'centre':
        pass
    elif location == 'top':
        horizontal_ = True
        y_offset_ = 1 - y_scale_ / 12
    elif location == 'bottom':
        horizontal_ = True
        y_offset_ = y_scale_ / 12
    elif location == 'left':
        horizontal_ = False
        x_offset_ = x_scale_ / 12
    elif location == 'right':
        horizontal_ = False
        x_offset_ = 1 - x_scale_ / 12
    elif location == 'top left':
        label_size_ = 0.35
        fontsize_ = 7
        x_scale_ = 0.43
        y_scale_ = 0.43
        horizontal_ = True
        x_offset_ = 0.25
        y_offset_ = 1 - y_scale_ / 12
    elif location == 'top right':
        label_size_ = 0.35
        fontsize_ = 7
        x_scale_ = 0.43
        y_scale_ = 0.43
        horizontal_ = True
        x_offset_ = 0.75
        y_offset_ = 1 - y_scale_ / 12
    elif location == 'left small':
        label_size_ = 0.65
        x_scale_ = 0.75
        y_scale_ = 0.75
        horizontal_ = False
        x_offset_ = x_scale_ / 12
        y_offset_ = 1 - y_scale_ / 2
    elif location == 'right small':
        label_size_ = 0.65
        x_scale_ = 0.75
        y_scale_ = 0.75
        horizontal_ = False
        x_offset_ = 1 - x_scale_ / 12
        y_offset_ = 1 - y_scale_ / 2
    else:
        raise ValueError(f"'location' should be one of ['centre', 'top', 'bottom', 'left', 'right', "
                         f"'top left', 'top right', 'left small', 'right small'] but is '{location}'")
    # set explicitly specified values
    if horizontal is not None:
        horizontal_ = horizontal
    if x_offset is not None:
        x_offset_ = x_offset
    if y_offset is not None:
        y_offset_ = y_offset
    if x_scale is not None:
        x_scale_ = x_scale
    if y_scale is not None:
        y_scale_ = y_scale
    if label_size is not None:
        label_size_ = label_size
    if fontsize is not None:
        fontsize_ = fontsize
    # get axis
    if ax is None:
        if horizontal_:
            figsize = (12 * x_scale_, 2 * y_scale_)
        else:
            figsize = (2 * x_scale_, 12 * y_scale_)
        fig, ax_ = plt.subplots(1, 1,
                                figsize=figsize,
                                gridspec_kw=dict(left=0, right=1, bottom=0, top=1))
    else:
        ax_ = ax
    if equal_axes_aspect:
        ax_.set_aspect('equal')
    # generate legend
    for tonic_pitch, key in enumerate(zip(pitch_classes_sharp, pitch_classes_flat)):
        for maj_min in [0, 1]:
            # x coordinate {0, 1}
            x = maj_min
            # y coordinate {0,...,11}
            if circle_of_fifths:
                y = (tonic_pitch * 7) % 12
            else:
                y = tonic_pitch
            # adapt capitalisation of label and shift y coordinate for minor
            if maj_min == 0:
                key = [key[0].capitalize(), key[1].capitalize()]
            elif maj_min == 1:
                key = [key[0].lower(), key[1].lower()]
                y = (y + minor_shift(circle_of_fifths)) % 12
            else:
                raise ValueError(f"'maj_min' should be 0 or 1 but is {maj_min}. This is a bug.")
            # use sharps, flats or both for label
            if sharp_flat == 'sharp':
                txt = key[0]
            elif sharp_flat == 'flat':
                txt = key[1]
            elif sharp_flat == 'both':
                txt = f"{key[0]}/{key[1]}" if key[0] != key[1] else key[0]
            else:
                raise ValueError(f"'sharp_flat should be one of ['sharp', 'flat', 'both'] but is '{sharp_flat}'")
            # scale y-coord to [0, 1]
            y = (y + 0.5) / 12
            # transpose for horizontal orientation
            if horizontal_:
                x, y = y, x
            # invert y direction
            y = 1 - y
            # move to origin
            x -= 0.5
            y -= 0.5
            # scale short coord (in maj/min direction)
            if horizontal_:
                y /= 12
            else:
                x /= 12
            # apply scale
            x *= x_scale_
            y *= y_scale_
            # add offset
            x += x_offset_
            y += y_offset_
            # put text
            ax_.text(x, y, txt, ha='center', va='center', fontsize=fontsize_)
            # put circles
            width = label_size_ / 12 * np.sqrt(aspect)
            height = label_size_ / 12 / np.sqrt(aspect)
            ax_.add_patch(Ellipse((x, y), width, height,
                                  color=get_key_colour(tonic_pitch=tonic_pitch,
                                                       maj_min=maj_min,
                                                       circle_of_fifths=circle_of_fifths,
                                                       palette=palette)))
            ax_.plot([x - width / 2, x + width / 2], [y - height / 2, y + height / 2], alpha=0)
    if axis_off:
        set_axis_off(ax_)
    if ax is None:
        return fig, ax_


def pitch_scape_plots(scape=None,
                      n_samples=None,
                      samples=None,
                      coords=None,
                      axes=None,
                      prior_counts=0.,
                      normalise=True,
                      size=1,
                      axes_off=True,
                      pitch_labels="sharp",
                      **scape_plot_kwargs):
    """
    Plot one scape per pitch class, which shows how much weight the pitch class has in every time window. Provide either
    `scape` and `n_samples`, or `samples` and `coords`.

    :param scape: scape to plot
    :param n_samples: resolution, the number of points in time at which windows start and end
    :param samples: array of shape (N, 12) with the values of N windows
    :param coords: coordinates of the N windows, see :func:`~pitchscapes.util.coords_from_times`
    :param axes: twelve axes to plot to (default: create new figure)
    :param prior_counts: constant to add to the values of the scape
    :param normalise: whether to normalise the values of each window to sum to one
    :param size: size of each plot in a new figure
    :param axes_off: whether to hide the axes
    :param pitch_labels: 'sharp', 'flat', a list of labels, or False for no labels
    :param scape_plot_kwargs: passed on to :func:`scape_plot`
    :return: figure and axes if a new figure was created, otherwise None
    """
    if (samples is None) != (coords is None) or \
            (scape is None) != (n_samples is None) or \
            (scape is None) == (samples is None):
        raise ValueError("Please specify EITHER 'scape' and 'n_samples' OR 'samples' and 'coords'")
    # sample scape if samples are not provided
    if scape is not None:
        _, samples, coords = sample_scape_grid(scape, n_samples)
        samples = samples + prior_counts
        if normalise:
            samples = samples / samples.sum(axis=1, keepdims=True)
    # create axes if not provided
    if axes is None:
        fig, axes_ = plt.subplots(1, 12, figsize=(12 * size, size))
    else:
        axes_ = axes
    # get global scale for all plots
    scale = np.amax(np.abs(samples[np.logical_not(np.isnan(samples))]))
    if isinstance(pitch_labels, str):
        if pitch_labels == "sharp":
            labels = pitch_classes_sharp
        elif pitch_labels == "flat":
            labels = pitch_classes_flat
        else:
            raise ValueError(f"'pitch_labels' should be 'sharp', 'flat' or an iterable with explicit labels "
                             f"(is: {pitch_labels})")
    else:
        labels = pitch_labels
    # scape plot kwargs
    scape_plot_kwargs = {**dict(vmin=-scale, vmax=scale, axis_off=axes_off), **scape_plot_kwargs}
    # plot different dimensions into separate axes
    for idx, (ax, l) in enumerate(zip(axes_, labels)):
        scape_plot(samples=samples[:, idx],
                   coords=coords,
                   ax=ax,
                   **scape_plot_kwargs)
        if pitch_labels:
            ax.set_xlabel(l)
    if axes is None:
        for ax in axes_:
            ax.set_aspect('equal')
        fig.tight_layout()
        return fig, axes_


def key_scape_plot(scape=None,
                   n_samples=None,
                   samples=None,
                   coords=None,
                   ax=None,
                   size=1,
                   axis_off=True,
                   legend=True,
                   circle_of_fifths=None,
                   palette=None,
                   xlim=(0, 1),
                   ylim=(0, 1),
                   **legend_kwargs):
    """
    Plot the estimated key of every time window: the horizontal axis is the center of the window, the vertical axis its
    width. The more certain the estimate, the more opaque is the colour. Provide either `scape` and `n_samples`, or
    `samples` and `coords`.

    :param scape: scape to plot
    :param n_samples: resolution, the number of points in time at which windows start and end
    :param samples: array of shape (N, 12) with the pitch-class counts or distributions of N windows
    :param coords: coordinates of the N windows, see :func:`~pitchscapes.util.coords_from_times`
    :param ax: axes to plot to (default: create new figure)
    :param size: size of a new figure
    :param axis_off: whether to hide the axes
    :param legend: whether to add a legend with the colours of the keys
    :param circle_of_fifths: whether similar colours mean neighbours on the circle of fifths (True) or on the chromatic
     scale (False); by default, the global setting is used, see :func:`~pitchscapes.keycolours.set_circle_of_fifths`
    :param palette: colours to use, see :func:`~pitchscapes.keycolours.get_key_colour`
    :param xlim: limits of the horizontal axis, where [0, 1] is the entire piece
    :param ylim: limits of the vertical axis
    :param legend_kwargs: passed on to :func:`key_legend`, in particular `location`
    :return: figure and axes if a new figure was created, otherwise None
    """
    if circle_of_fifths is None:
        circle_of_fifths = get_circle_of_fifths()
    if (samples is None) != (coords is None) or \
            (scape is None) != (n_samples is None) or \
            (scape is None) == (samples is None):
        raise ValueError("Please specify EITHER 'scape' and 'n_samples' OR 'samples' and 'coords'")
    # sample scape if samples are not provided
    if scape is not None:
        positions, samples, coords = sample_scape_grid(scape, n_samples)
    # create axes if not provided
    if ax is None:
        fig, ax_ = plt.subplots(1, 1, figsize=(size, size))
    else:
        ax_ = ax
    scape_plot(samples=samples_to_key(samples, circle_of_fifths=circle_of_fifths, palette=palette),
               coords=coords, ax=ax_, axis_off=axis_off, xlim=xlim, ylim=ylim)
    if legend:
        legend_kwargs = {
            **dict(circle_of_fifths=circle_of_fifths,
                   palette=palette,
                   axis_off=False,
                   aspect=(xlim[1] - xlim[0]) / (ylim[1] - ylim[0]),
                   equal_axes_aspect=False),
            **legend_kwargs}
        key_legend(ax_, **legend_kwargs)
    if ax is None:
        return fig, ax_


def scape_plot_from_array(arr: np.ndarray, ax=None, times=None, check=True, coord_kwargs=None, plot_kwargs=None):
    """
    Generate a scape plot from a numpy array of values or colours.

    :param arr: array of values or colors; must be of shape (L,), (L, 3), or (L, 4), where L = n*(n+1)/2 for some
     integer n; for the two dimensional versions the second dimension is interpreted as RGB or RGBA values, respectively.
     The values are ordered by start time and then by end time, as returned by :func:`~pitchscapes.reader.sample_scape`.
    :param ax: [optional] axis to plot to
    :param times: optional array of length n + 1 with boundaries between the time slots; if not provided n uniformly
     spaced slots of width 1 in [0, n] are assumed.
    :param check: [default=True] check dimensions of arr and times.
    :param coord_kwargs: optional kwargs passed to `coords_from_times` function.
    :param plot_kwargs: optional kwargs passed to `scape_plot` function.
    """
    # get number of time slots
    n = int(np.sqrt(1 / 4 + 2 * arr.shape[0]) - 1 / 2)
    # get times if not provided
    if times is None:
        times = np.linspace(0, n, n + 1)
    # get coords
    if coord_kwargs is None:
        coord_kwargs = {}
    for key, val in [('remove_offset', False),
                     ('unit_times', False)]:
        if key not in coord_kwargs:
            coord_kwargs[key] = val
    coords = coords_from_times(times, coords=True, **coord_kwargs)
    # do checks
    if check:
        if not (arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] in [3, 4])):
            raise ValueError(f"arr must be a one-dimensional array or a two-dimensional array with second dimension of "
                             f"length 3 or 4 (has {arr.ndim} dimensions with shape {arr.shape})")
        if n * (n + 1) / 2 != arr.shape[0]:
            raise ValueError(f"array length does not correspond to triangular matrix; "
                             f"lower match: n = {n} --> {int(n * (n + 1) / 2)}; "
                             f"upper match: n = {n + 1} --> {int((n + 1) * (n + 2) / 2)}; "
                             f"array length: {arr.shape[0]}")
        if coords.shape[0] != arr.shape[0]:
            raise ValueError("coord length and times length do not match")
    # plot
    if ax is None:
        fig, ax = plt.subplots(1, 1)
    if plot_kwargs is None:
        plot_kwargs = {}
    scape_plot(samples=arr, coords=coords, ax=ax, **plot_kwargs)


def scape_plot(samples,
               coords,
               ax,
               xlim=None,
               ylim=None,
               cmap=color_map.RdBu_r,
               vmin=None,
               vmax=None,
               axis_off=False,
               antialiaseds=False):
    """Draw cells with given corner coordinates (as returned by `sample_scape`), see `scapeplot.mpl.draw_cells`."""
    draw_cells(samples, coords, ax=ax, xlim=xlim, ylim=ylim, cmap=cmap, vmin=vmin, vmax=vmax, axis_off=axis_off,
               antialiaseds=antialiaseds)


def compare_key_profiles(empirical,
                         empirical_label=None,
                         profile=None,
                         profile_label=None,
                         key_estimator=None,
                         ax=None,
                         plot_kwargs=None,
                         normalise=True,
                         transpose_profile=True,
                         sharp_flat='sharp'):
    """
    Plot a pitch-class distribution next to a key profile.

    :param empirical: twelve pitch-class counts or probabilities
    :param empirical_label: label in the legend
    :param profile: profile to compare to (default: use the profile of the estimated key)
    :param profile_label: label in the legend
    :param key_estimator: :class:`~pitchscapes.keyfinding.KeyEstimator` for choosing the profile
    :param ax: axes to plot to (default: create new figure)
    :param plot_kwargs: dict with arguments for the bar plots
    :param normalise: whether to normalise both to sum to one
    :param transpose_profile: if the key is estimated, transpose the profile to this key (True) or transpose the
     distribution, so that the plot starts with the tonic (False)
    :param sharp_flat: 'sharp' or 'flat'; how to label the pitch classes
    """
    # get np array
    empirical = np.array(empirical)
    # get labels
    if sharp_flat == 'sharp':
        labels = pitch_classes_sharp
    else:
        labels = pitch_classes_flat
    # get profile via key-estimator if not provided
    xlabel = None
    if profile is None:
        # get default key-estimator if not provided
        if key_estimator is None:
            key_estimator = KeyEstimator()
        # compute key estimate (add first dimension)
        maj_min, tonic = key_estimator.get_estimate(empirical[None, :])[0]
        # choose profile
        profile = key_estimator.profiles[maj_min]
        # choose transposition/tonic
        if transpose_profile:
            profile = np.roll(profile, shift=tonic)
            xlabel = labels[tonic] + [" major", " minor"][maj_min]
        else:
            labels = np.roll(labels, shift=-tonic)
            empirical = np.roll(empirical, shift=-tonic)
            xlabel = labels[0] + [" major", " minor"][maj_min]

    # get axis if not provided
    if ax is None:
        fig, ax_ = plt.subplots(1, 1)
    else:
        ax_ = ax
    # init plot_kwargs
    if plot_kwargs is None:
        plot_kwargs = {}
    # normalise
    if normalise:
        empirical = empirical / np.sum(empirical)
        profile = profile / np.sum(profile)
    # labels for legend
    if empirical_label is None:
        empirical_label = "empirical"
    if profile_label is None:
        profile_label = "profile"
    # do plot
    width = 0.33
    x = np.arange(12)
    ax_.bar(x + width / 2, empirical, width=width, label=empirical_label, **plot_kwargs)
    ax_.bar(x - width / 2, profile, width=width, label=profile_label, **plot_kwargs)
    ax_.set_xticks(x)
    ax_.set_xticklabels(labels)
    if xlabel is not None:
        ax_.set_xlabel(xlabel)
    ax_.legend()


def __getattr__(name):
    # the clustering plots have moved to the pitchscapes-clustering package
    if name in ['plot_loss', 'plot_piece_assignments', 'plot_cluster_assignments', 'plot_assignment']:
        return getattr(import_clustering('plotting'), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
