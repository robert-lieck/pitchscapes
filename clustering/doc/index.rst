PitchScapes Clustering
======================

This package groups pieces of music by their typical key structure over time, independently of their transposition. It
contains the mixture model for `pitch scapes <https://robert-lieck.github.io/pitchscapes/>`_ from the paper `Modelling
Hierarchical Key Structure With Pitch Scapes <https://doi.org/10.5281/zenodo.4245558>`_ (Lieck & Rohrmeier, ISMIR 2020);
please cite it when using this package for publications.

.. code-block:: python

   import pitchscapes.reader as rd
   from pitchscapes_clustering import PitchScapeMixtureModel

   files = ['piece_1.mid', 'piece_2.mid', 'piece_3.mid']
   scapes = [rd.get_pitch_scape(file, prior_counts=1, normalise=True) for file in files]

   model = PitchScapeMixtureModel(n_clusters=2)
   model.set_data(scapes=scapes, n_samples=20)
   model.optimize()
   print(model.assignments().sum(axis=2))                  # probability of each cluster for each piece

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   auto_examples/index.rst
   api_summary
