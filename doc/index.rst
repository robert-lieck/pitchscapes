PitchScapes
===========

PitchScapes is a Python library for analysing the pitch content and keys of musical pieces on all time scales at once. A
*pitch scape* gives you the pitch-class distribution for any time window of a piece, from a single beat to the whole piece.
The library reads pieces, computes pitch scapes, estimates keys, and plots the results.

.. code-block:: python

   import matplotlib.pyplot as plt
   import pitchscapes.plotting as pt
   import pitchscapes.reader as rd

   scape = rd.get_pitch_scape('piece.mid')                 # MIDI, MusicXML, ...
   print(scape[0, 4])                                      # pitch-class counts in the first four quarter notes
   pt.key_scape_plot(scape, n_samples=100, size=5)         # keys of all time windows
   plt.show()

Install it with ``pip install pitchscapes``. The methods are described in the paper `Modelling Hierarchical Key Structure
With Pitch Scapes <https://doi.org/10.5281/zenodo.4245558>`_ (Lieck & Rohrmeier, ISMIR 2020); please cite it when using this
library for publications.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   concepts
   auto_examples/index.rst
   api_summary

Related packages
----------------

- `pitchscapes-clustering <https://robert-lieck.github.io/pitchscapes/clustering/>`_ groups pieces by their typical key
  structure. It contains the model from the paper and requires PyTorch.
- `scapeplot <https://robert-lieck.github.io/pitchscapes/scapeplot/>`_ draws scape plots of any kind of data. PitchScapes
  uses it for its plots.
