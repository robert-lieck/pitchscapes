# Scape Plots

Scape plots show one value for every time window of a sequence as a triangle: the horizontal axis is the center of the window, the vertical axis its width. This package draws them with Matplotlib (flat, one cell per window) and with Plotly (surfaces in 3D, with a time slider). It works with any values or colours and knows nothing about what they represent.

```python
import numpy as np
from scapeplot import mpl, ply

values = np.arange(10)              # 4 time intervals have 4 * 5 / 2 = 10 windows
mpl.scape_plot(values)              # numbers are coloured with a colour map

colours = np.random.uniform(0, 1, (10, 3))
ply.scape_plot(colours).show()      # requires: pip install scapeplot[plotly]
```

Values are in *top-down* order (widest window first, then row by row), which is the order used by [triangularmap](https://github.com/robert-lieck/triangularmap). Use `order="start_end"` for arrays from [pitchscapes](https://github.com/robert-lieck/pitchscapes), or convert them with `scapeplot.reorder`.

See the [documentation](https://robert-lieck.github.io/pitchscapes/scapeplot/) for examples (also in the [examples](./examples) folder) and a description of all functions.
