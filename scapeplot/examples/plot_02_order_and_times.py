"""
Order of Values and Uneven Times
================================

This example explains how windows are arranged in an array, and how to plot time intervals of different lengths.
"""

import matplotlib.pyplot as plt
import numpy as np
from scapeplot import geometry, mpl, reorder

# %%
# Order of values
# ---------------
#
# There are two common ways of storing one value per window in an array:
#
# - ``"top_down"`` (default) starts at the top and goes through the plot row by row. This is the convention of the
#   `triangularmap <https://github.com/robert-lieck/triangularmap>`_ package.
# - ``"start_end"`` goes through all start times and, for each of them, through all end times. This is what you get from two
#   nested loops, and the convention of the `pitchscapes <https://github.com/robert-lieck/pitchscapes>`_ package.
#
# The numbers show the position in the array.

n = 4
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, order in zip(axes, geometry.ORDERS):
    position = np.arange(n * (n + 1) // 2)
    mpl.scape_plot(position, order=order, ax=ax, cmap='Blues', vmin=0, vmax=20, axis_off=True)
    start, end = geometry.windows(n, order=order)
    for idx, (s, e) in enumerate(zip(start, end)):
        ax.text((s + e) / (2 * n), (e - s - 0.7) / n, idx, ha='center', va='center')
    ax.set_title(f'order="{order}"')
plt.show()

# %%
# Functions for which the order matters have an ``order`` parameter. Alternatively, convert the values with
# :func:`scapeplot.geometry.reorder`.

print(reorder(np.arange(10), source="start_end", target="top_down"))

# %%
# Uneven times
# ------------
#
# If the time intervals have different lengths, provide their boundaries. For ``n`` intervals, these are ``n + 1``
# times.

times = [0, 1, 1.5, 2, 5, 6, 10]
durations = np.diff(times)
start, end = geometry.windows(len(durations))
ax = mpl.scape_plot(end - start, times=times, cmap='viridis', vmin=1, vmax=len(durations))
ax.set_xlabel("time")
ax.set_ylabel("width of the window")
ax.set_title("number of intervals in each window")
plt.show()
