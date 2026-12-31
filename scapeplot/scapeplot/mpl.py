"""Scape plots with Matplotlib. Each window is drawn as one cell with a uniform colour."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

from .geometry import cells, resolution


def hide_axes(ax, splines=False, ticks=(), patch=False, x=False, y=False):
    """Make parts of the axes invisible."""
    if x:
        ax.get_xaxis().set_visible(False)
    if y:
        ax.get_yaxis().set_visible(False)
    if splines:
        plt.setp(ax.spines.values(), visible=False)
    for side in ['left', 'right', 'top', 'bottom']:
        if side in ticks or 'all' in ticks:
            ax.tick_params(**{side: False, f"label{side}": False})
    if patch:
        ax.patch.set_visible(False)


def draw_cells(values, corners, ax, xlim=None, ylim=None, cmap='RdBu_r', vmin=None, vmax=None, axis_off=False,
               antialiaseds=False):
    """
    Draw cells with the given corners.

    :param values: numbers (shape `(N,)` or `(N, 1)`), which are coloured using `cmap`, or RGB(A) colours (shape
     `(N, 3)` or `(N, 4)`)
    :param corners: array of shape `(N, 4, 2)`, see :func:`~scapeplot.geometry.cells`
    :param xlim: limits of the axis; None (default) to fit to the cells, False to leave it unchanged (same for `ylim`)
    :param vmin: value for the lower end of the colour map; symmetric around zero by default (same for `vmax`)
    """
    values = np.asarray(values)
    corners = np.asarray(corners)
    if values.ndim == 1 or values.shape[-1] == 1:
        if vmin is None or vmax is None:
            scale = np.nanmax(np.abs(values))
            vmin = -scale if vmin is None else vmin
            vmax = scale if vmax is None else vmax
        values = plt.get_cmap(cmap)((values.reshape(len(values)) - vmin) / (vmax - vmin))
    ax.add_collection(PatchCollection([Polygon(corner, facecolor=colour, edgecolor=colour, linewidth=0)
                                       for colour, corner in zip(values, corners)],
                                      match_original=True, antialiaseds=antialiaseds))
    for limits, set_limits, idx in [(xlim, ax.set_xlim, 0), (ylim, ax.set_ylim, 1)]:
        if limits is None:
            limits = (np.nanmin(corners[:, :, idx]), np.nanmax(corners[:, :, idx]))
        if limits is not False:
            set_limits(*limits)
    if axis_off:
        hide_axes(ax, splines=True, ticks='all', patch=True)


def scape_plot(values, times=None, order="top_down", ax=None, **kwargs):
    """
    Draw a scape plot.

    :param values: one number or RGB(A) colour per window
    :param times: boundaries of the time intervals, may be non-uniform (default: uniform in [0, 1])
    :param order: order of the values, see :mod:`~scapeplot.geometry`
    :param ax: axes to plot to (default: create new figure)
    :param kwargs: passed on to :func:`draw_cells`
    :return: axes
    """
    values = np.asarray(values)
    if not (values.ndim == 1 or (values.ndim == 2 and values.shape[1] in [1, 3, 4])):
        raise ValueError(f"'values' has to contain one number or RGB(A) colour per window but has shape {values.shape}")
    if ax is None:
        _, ax = plt.subplots()
    draw_cells(values, cells(resolution(len(values)), times=times, order=order), ax=ax, **kwargs)
    return ax
