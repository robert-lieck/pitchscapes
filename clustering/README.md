# Pitch Scapes Clustering

Unsupervised clustering of pitch scapes, built on top of [pitchscapes](https://github.com/robert-lieck/pitchscapes). The model is described in: Lieck R, Rohrmeier M (2020) [Modelling Hierarchical Key Structure with Pitch Scapes](https://doi.org/10.5281/zenodo.4245558). In: *Proceedings of the 21st International Society for Music Information Retrieval Conference*. Montréal, Canada

```python
import pitchscapes.reader as rd
from pitchscapes_clustering import PitchScapeMixtureModel
from pitchscapes_clustering.plotting import plot_loss

model = PitchScapeMixtureModel(n_clusters=2)
model.set_data(scapes=[rd.get_pitch_scape(file, prior_counts=1, normalise=True) for file in files], n_samples=20)
model.optimize()
plot_loss(model.loss)
```

See the [documentation](https://robert-lieck.github.io/pitchscapes/clustering/) for a quick start, a tutorial, and how to assign new pieces to clusters. The examples are in the [examples](./examples) folder.

Until the packages are published, install them from the root of the repository with `pip install ./scapeplot . ./clustering`.
