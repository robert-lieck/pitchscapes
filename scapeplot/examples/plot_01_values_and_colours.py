"""
Plotting Values and Colours
===========================

A scape plot shows one value for every time window of a sequence. The horizontal axis is the center of the window, the
vertical axis its width. Short windows are at the bottom, and the top corresponds to the entire sequence. This lets
you see at which time scale something happens.

As an example, we use a noisy signal and show its average in every window.
"""

import matplotlib.pyplot as plt
import numpy as np
from scapeplot import geometry, mpl

rng = np.random.default_rng(0)
n = 60  # number of time intervals
signal = np.sin(np.linspace(0, 3 * np.pi, n)) + rng.normal(0, 1, n)

# %%
# Values
# ------
#
# There are ``n * (n + 1) / 2`` windows. :func:`scapeplot.geometry.windows` returns the index at which each of them
# starts and ends. With a cumulative sum, the averages can be computed without a loop.

start, end = geometry.windows(n)
total = np.concatenate([[0], np.cumsum(signal)])
average = (total[end] - total[start]) / (end - start)
print(average.shape)

# %%
# Values are coloured with a colour map, which is symmetric around zero by default. At the bottom, we see the noise.
# Further up, the three phases of the sine wave become visible, and at the top only the overall average is left.

fig, axes = plt.subplots(2, 1, figsize=(6, 7), height_ratios=[3, 1], sharex=True)
ax_scape, ax_signal = axes
mpl.scape_plot(average, ax=ax_scape)
ax_scape.set_ylabel("width of the window")
ax_signal.bar(np.arange(n) / n, signal, width=1 / n, align='edge', color='gray')
ax_signal.set_xlabel("time")
plt.show()

# %%
# Colours
# -------
#
# Instead of numbers, you can provide an RGB or RGBA colour for each window. Here, the colour shows the average, and the
# opacity shows how certain we are that it differs from zero.

z_score = np.abs(average) * np.sqrt(end - start)
colours = plt.get_cmap('coolwarm')(0.5 + average / 2)
colours[:, 3] = np.clip(z_score / 4, 0, 1)
mpl.scape_plot(colours, axis_off=True)
plt.show()
