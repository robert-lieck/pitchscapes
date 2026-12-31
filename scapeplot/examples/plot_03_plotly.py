"""
Interactive Plots with Plotly
=============================

With Plotly, a scape is drawn as a surface that you can rotate and zoom. The windows can be placed anywhere in 3D
space, so position and colour can show different aspects of the data. This requires Plotly (``pip install
scapeplot[plotly]``).
"""

import matplotlib.pyplot as plt
import numpy as np
from scapeplot import geometry, ply

# sphinx_gallery_thumbnail_path = '_static/plotly_thumbnail.png'

rng = np.random.default_rng(0)
n = 40
signal = np.sin(np.linspace(0, 3 * np.pi, n)) + rng.normal(0, 0.2, n)
start, end = geometry.windows(n)
total = np.concatenate([[0], np.cumsum(signal)])
average = (total[end] - total[start]) / (end - start)

# %%
# A surface
# ---------
#
# Colours are RGB values between 0 and 1. By default, windows are placed as in a flat scape plot. Here, we use the
# average of the signal in each window as height.

colours = plt.get_cmap('coolwarm')(0.5 + average / 2.5)[:, :3]
x, y, z = ply.flat(n)
fig = ply.scape_plot(colours, xyz=(x, y, average / 3))
fig

# %%
# Combining elements
# ------------------
#
# The elements of a plot are separate functions that return traces, which you can add to any figure. This one has a
# border, a marker for the entire duration, and a slider that shows the windows around a point in time, from the
# longest to the shortest.

xyz = x, y, average / 3
black = np.zeros_like(colours)
times = np.linspace(0, 1, 21)
fig = ply.figure()
fig.add_trace(ply.surface(*xyz, colours, opacity=0.8))
fig.add_trace(ply.border(*xyz, black))
fig.add_trace(ply.tip(*xyz, colours))
ply.add_time_slider(fig, ply.time_traces(*xyz, black, times), times)
fig
