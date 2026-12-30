"""E2: do key colours follow the circle of fifths?, see PROTOCOL.md"""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.manifold import Isomap

from common import load, grid, sample, bootstrap
from pitchscapes.keyfinding import KeyEstimator

BINS = [0, 2, 4, 8, 16, 32, 64, 128, np.inf]
out = {}

# embedding as in the original example (sample_scape with 10 intervals, prior_counts=1, normalise=True)
bach = load(sys.argv[1], ['bach_en_fr_suites', 'bach_solo'])
X = np.concatenate([sample(p, *grid(p, 11)) for p in bach])
mode, tonic = KeyEstimator().get_estimate(X).T
# same as metric=scipy.spatial.distance.jensenshannon, but much faster
embedding = Isomap(n_components=3, n_neighbors=10, metric='precomputed').fit_transform(
    squareform(np.nan_to_num(pdist(X, 'jensenshannon'))))  # NaN: identical points (rounding)
np.savez('/tmp/data/e2_embedding.npz', X=X, embedding=embedding, mode=mode, tonic=tonic)
key = mode * 12 + tonic
present = np.flatnonzero(np.bincount(key, minlength=24) >= 10)
centroids = np.array([embedding[key == k].mean(axis=0) for k in present])
shared = (present % 12 + 3 * (present // 12)) % 12  # relative major


def circle(position):
    d = np.abs(position[:, None] - position[None])
    return np.minimum(d, 12 - d)[np.triu_indices(len(position), 1)]


d = pdist(centroids)
fifths, chromatic = circle(shared * 7 % 12), circle(shared)
rng = np.random.default_rng(0)
null = [spearmanr(d, circle(rng.permutation(shared) * 7 % 12))[0] for _ in range(5000)]
rho = {'fifths': spearmanr(d, fifths)[0], 'chromatic': spearmanr(d, chromatic)[0]}
out['embedding'] = dict(n_points=len(X), n_keys=len(present), **{k: round(float(v), 3) for k, v in rho.items()},
                        p_fifths=float((np.sum(np.array(null) >= rho['fifths']) + 1) / 5001),
                        mean_distance_by_fifths={int(k): round(float(d[fifths == k].mean()), 3) for k in np.unique(fifths)},
                        mean_distance_by_semitones={int(k): round(float(d[chromatic == k].mean()), 3)
                                                    for k in np.unique(chromatic)})
print(json.dumps(out['embedding'], indent=1))


# Fourier components by window length
def fourier(piece):
    start, end = grid(piece, 50)
    f = np.abs(np.fft.rfft(sample(piece, start, end, prior=0), axis=1))[:, 1:] ** 2
    total = f.sum(axis=1)
    ok = total > 1e-12
    data = pd.DataFrame(f[ok] / total[ok, None], columns=[f"{k}" for k in range(1, 7)])
    return data.assign(bin=np.digitize((end - start)[ok], BINS) - 1).groupby('bin').mean().reset_index().assign(
        work=piece['work'], corpus=piece['corpus'])


pieces = load(sys.argv[1])
data = pd.concat(Parallel(n_jobs=4)(delayed(fourier)(p) for p in pieces))
comps = [f"{k}" for k in range(1, 7)]
table = data.groupby(['bin', 'work'])[comps].mean().groupby('bin').mean()
table.index = [f"{BINS[b]}-{BINS[b + 1]}" for b in table.index]
print('share of Fourier components by window length\n', table.round(3).to_string())
by_corpus = data[data.bin == 4].groupby('corpus')[comps].mean().sort_values('5')
print('16-32 quarter notes, by corpus\n', by_corpus.round(3).to_string())
out['fourier'] = table.round(4).to_dict('index')
out['fourier_by_corpus_16-32'] = by_corpus.round(4).to_dict('index')
json.dump(out, open('experiments/results/e2.json', 'w'), indent=1)
