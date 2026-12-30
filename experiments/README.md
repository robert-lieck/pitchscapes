# Experiments (tentative)

Can unsupervised pitch-scape prototypes be validated against expert analyses, and what does the definition of the pitch
scape do to key finding? The plan was written first and all deviations are listed, see [PROTOCOL.md](PROTOCOL.md).

| | Result | File |
|---|---|---|
| E1 | The estimate of the paper finds the annotated key in 67.0% of the windows, raw counts in 69.6%, applying the prior twice (as the plotting functions did) in 36.0% | `results/e1.json` |
| E1b | Prior counts with Euclidean distance favour minor in short windows, because the minor profile has the smaller norm; correlation is not affected and reaches 70.2% | `results/e1b.json` |
| E2 | Distances between keys in the embedding follow the circle of fifths (rank correlation 0.82), not the chromatic circle (-0.08) | `results/e2.json` |
| E3 | Prototypes separate the modes (94% for two prototypes) and match typical modulation plans, but explain only a small part of how pieces differ | `results/e3.json` |
| E4 | Eight prototypes name the local key more often than the home key does, also on held-out Baroque pieces (+4.8 points) and when repeated on Classical pieces (+6.4), but Baroque prototypes do not transfer to Classical pieces (+1.3, not clear). k-means does as well, and a key finder finds the mode more often than the prototypes | `results/e4.json` |

To reproduce, install the core and clustering packages, `pandas`, `scikit-learn` and `joblib`, download the
[Distant Listening Corpus v3.1](https://doi.org/10.5281/zenodo.15150283), and run from the root of the repository:

```
python experiments/data.py distant_listening_corpus-v3.1.zip pieces.pkl
python experiments/e1_estimate.py pieces.pkl
python experiments/e1b_prior_bias.py pieces.pkl
python experiments/e2_colour.py pieces.pkl
python experiments/e3_fit.py pieces.pkl e3_cv.pkl cv
python experiments/e3_fit.py pieces.pkl e3_full.pkl full
python experiments/e3_analyse.py pieces.pkl e3_cv.pkl e3_full.pkl
python experiments/e3_figure.py e3_full.pkl prototypes.png
python experiments/e3_fit.py pieces.pkl e4_cv_classical.pkl cv-classical
python experiments/e4_baselines.py pieces.pkl e3_cv.pkl e3_full.pkl e4_cv_classical.pkl
```
