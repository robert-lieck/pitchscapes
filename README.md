# Pitch Scapes

[![PyPI version](https://badge.fury.io/py/pitchscapes.svg)](https://badge.fury.io/py/pitchscapes)
![build](https://github.com/robert-lieck/pitchscapes/workflows/build/badge.svg)
![tests](https://github.com/robert-lieck/pitchscapes/workflows/tests/badge.svg)
[![codecov](https://codecov.io/gh/robert-lieck/pitchscapes/branch/main/graph/badge.svg?token=UVBQF5J5HG)](undefined)

[![doc](https://github.com/robert-lieck/pitchscapes/actions/workflows/doc.yml/badge.svg)](https://robert-lieck.github.io/pitchscapes/)
[![DOI](https://zenodo.org/badge/282043116.svg)](https://zenodo.org/badge/latestdoi/282043116)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

<img src="./doc/figure_1.png" alt="Figure 1" width=35%>                                 <img src="./doc/figure_2.png" alt="Figure 2" width=25%>

Python library to compute pitch scapes for music analysis. The implemented methods are described in (please cite when using this library for publications, BibTeX below): Lieck R, Rohrmeier M (2020) [**Modelling Hierarchical Key Structure with Pitch Scapes**](http://robert-lieck.com/literature/pdfs/8K8MJHK9/Lieck_and_Rohrmeier_-_2020_-_Modelling_Hierarchical_Key_Structure_With_Pitch_Sc.pdf). In: *Proceedings of the 21st International Society for Music Information Retrieval Conference*. Montréal, Canada

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4245558.svg)](https://doi.org/10.5281/zenodo.4245558)

```
@inproceedings{lieckModellingHierarchicalKey2020,
  title = {Modelling Hierarchical Key Structure with Pitch Scapes},
  booktitle = {Proceedings of the 21st International Society for Music Information Retrieval Conference},
  author = {Lieck, Robert and Rohrmeier, Martin},
  year = {2020},
  location = {Montréal, Canada},
  doi = {10.5281/zenodo.4245558},
  eventtitle = {21st International Society for Music Information Retrieval Conference}
}
```

## Installation

`pip install pitchscapes` installs everything for reading pieces, computing pitch scapes, finding keys and plotting. The clustering model from the paper is in the separate `pitchscapes-clustering` package (see the [clustering](./clustering) folder), which requires PyTorch. The general functions for drawing scape plots are in the `scapeplot` package (see the [scapeplot](./scapeplot) folder); until it is published, install it first with `pip install ./scapeplot`.

## Getting Started

Please have a look at the [Tutorial](https://robert-lieck.github.io/pitchscapes/auto_examples/plot_01_tutorial.html) and the other [examples](https://robert-lieck.github.io/pitchscapes/auto_examples/index.html) in the documentation. The tutorial guides you through all the basic functionality of reading data and plotting pitch scapes. The unsupervised clustering model has its own [tutorial](https://robert-lieck.github.io/pitchscapes/clustering/auto_examples/plot_02_tutorial.html). The [concepts page](https://robert-lieck.github.io/pitchscapes/concepts.html) explains the terms and conventions.

See [CHANGELOG.md](./CHANGELOG.md) for what has changed. Please contact me if you have any questions, are missing anything or encounter bugs!
