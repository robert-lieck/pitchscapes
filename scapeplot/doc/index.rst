ScapePlot
=========

Scape plots show one value for every time window of a sequence as a triangle: the horizontal axis is the center of the
window, the vertical axis its width. This package draws them with Matplotlib (flat, one cell per window) and with Plotly
(surfaces in 3D, with a time slider). It works with any values or colours and does not make any assumptions about what they
represent.

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   from scapeplot import mpl, ply

   values = np.arange(10)                                  # 4 time intervals have 4 * 5 / 2 = 10 windows
   mpl.scape_plot(values)                                  # numbers are coloured with a colour map
   plt.show()

   colours = np.random.uniform(0, 1, (10, 3))              # one RGB colour per window
   ply.scape_plot(colours).show()                          # interactive

The values are in top-down order (widest window first, then row by row) by default, see
:doc:`auto_examples/plot_02_order_and_times`.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   auto_examples/index.rst
   api_summary
