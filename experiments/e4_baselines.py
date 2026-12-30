"""E4: prototypes on held-out pieces and another period, against baselines, see PROTOCOL.md

    python experiments/e4_baselines.py pieces.pkl e3_cv.pkl e3_full.pkl e4_cv_classical.pkl
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.cluster import KMeans

from common import load, local_key, bootstrap, sample
from data import BAROQUE, CLASSICAL
from e1b_prior_bias import scores
from e3_fit import get_data, set_data
from pitchscapes_clustering import PitchScapeMixtureModel

T = (np.arange(50) + 0.5) / 50
WIDTH = 0.2
CENTER = np.clip(T, WIDTH / 2, 1 - WIDTH / 2)
# reading positions: full window, then one window per time point
READ = np.concatenate([[[0.5, 1.]], np.column_stack([CENTER, np.full(50, WIDTH)])])


def key_of(x):
    """Index mode * 12 + tonic of the best key (correlation)."""
    return scores(x, 'correlation').reshape(len(x), 24).argmax(axis=1)


def transpose(keys, shift):
    return keys // 12 * 12 + (keys % 12 + shift) % 12


def expert(piece):
    start, end = piece['times'][[0, -1]]
    key = local_key(piece, start + T * (end - start))[1]
    return key[:, 1] * 12 + key[:, 0]


def read_piece(piece):
    start, end = piece['times'][[0, -1]]
    left, right = READ[:, 0] - READ[:, 1] / 2, READ[:, 0] + READ[:, 1] / 2
    return key_of(sample(piece, start + left * (end - start), start + right * (end - start)))


class Data:
    def __init__(self, pieces):
        self.pieces = pieces
        self.positions, self.samples = get_data(pieces, 25)
        self.expert = np.array([expert(p) for p in pieces])
        self.home = np.array([p['minor'] * 12 + p['tonic'] for p in pieces])
        self.read = np.array(Parallel(n_jobs=2)(delayed(read_piece)(p) for p in pieces))  # full window, time points
        self.work = np.array([p['work'] for p in pieces])


def mixture(result, data, test):
    """Full-window key and plan for each test piece from its most probable prototype and transposition."""
    model = PitchScapeMixtureModel(n_clusters=result['k'], periodic=result['periodic'])
    model.coefficients.data = torch.from_numpy(result['coefficients'])
    set_data(model, data.positions, data.samples[test])
    with torch.no_grad():
        model.log_likelihood()
        f = model.f(positions=READ).numpy()
    keys = np.array([key_of(f[:, :, c]) for c in range(result['k'])])
    label, shift = np.divmod(model.log_joint.numpy().reshape(len(model.log_joint), -1).argmax(axis=1), 12)
    # pitch class p of the piece corresponds to p + shift of the prototype
    return transpose(keys[label], -shift[:, None])


def k_means(train_data, train, data, test, k):
    def aligned(d, idx):
        x = np.array([np.roll(s, -t, axis=1) for s, t in zip(d.samples[idx], d.read[idx, 0] % 12)])
        return np.sqrt(x).reshape(len(x), -1)
    km = KMeans(k, n_init=10, random_state=0).fit(aligned(train_data, train))
    centers = km.cluster_centers_.reshape(k, -1, 12) ** 2
    # centres are only known at the sampled windows: use the closest ones for reading
    nearest = np.abs(data.positions[None] - READ[:, None]).sum(axis=-1).argmin(axis=1)
    keys = np.array([key_of(c[nearest]) for c in centers])
    return transpose(keys[km.predict(aligned(data, test))], data.read[test, 0][:, None] % 12)


def k_modes(plans, k, n_init=20):
    rng, best = np.random.default_rng(0), (np.inf, None)
    for _ in range(n_init):
        centers = plans[rng.choice(len(plans), k, replace=False)]
        for _ in range(100):
            cost = (plans[:, None] != centers[None]).mean(axis=-1)
            label = cost.argmin(axis=1)
            new = np.array([[np.bincount(t, minlength=24).argmax() for t in plans[label == c].T] if np.any(label == c)
                            else centers[c] for c in range(k)])
            if np.array_equal(new, centers):
                break
            centers = new
        if cost.min(axis=1).mean() < best[0]:
            best = cost.min(axis=1).mean(), centers
    return best[1]


def upper_limit(train_data, train, data, test, k):
    centers = k_modes(transpose(train_data.expert[train], -train_data.home[train][:, None] % 12), k)
    relative = transpose(data.expert[test], -data.home[test][:, None] % 12)
    label = (relative[:, None] != centers[None]).mean(axis=-1).argmin(axis=1)
    return transpose(centers[label], data.home[test][:, None] % 12)


def evaluate(name, data, splits):
    """splits: list of (test index, training data, training index, results by k)"""
    n = len(data.pieces)
    plan = {'annotated home key': np.repeat(data.home[:, None], 50, axis=1),
            'estimated home key': np.repeat(data.read[:, :1], 50, axis=1), 'piece itself': data.read[:, 1:]}
    mode = {'estimated home key': data.read[:, 0] // 12}
    for k in [2, 4, 8]:
        for method in ['prototypes', 'k-means', 'upper limit']:
            plan[f"{method}, {k}"] = np.empty((n, 50), dtype=int)
        mode[f"prototypes, {k}"], mode[f"k-means, {k}"] = np.empty((2, n), dtype=int)
        for test, train_data, train, results in splits:
            for method, keys in [('prototypes', mixture(results[k], data, test)),
                                 ('k-means', k_means(train_data, train, data, test, k))]:
                plan[f"{method}, {k}"][test] = keys[:, 1:]
                mode[f"{method}, {k}"][test] = keys[:, 0] // 12
            plan[f"upper limit, {k}"][test] = upper_limit(train_data, train, data, test, k)

    def ci(x):
        return np.round(np.ravel(bootstrap(pd.Series(np.asarray(x, float)).groupby(data.work).mean().to_numpy())), 3).tolist()

    away = data.expert != data.home[:, None]
    acc = {m: (p == data.expert).mean(axis=1) for m, p in plan.items()}
    out = dict(n=n, works=len(np.unique(data.work)), share_away=float(away.mean()), accuracy={m: ci(a) for m, a in acc.items()},
               minus_annotated_home={m: ci(a - acc['annotated home key']) for m, a in acc.items()},
               minus_estimated_home={m: ci(a - acc['estimated home key']) for m, a in acc.items()},
               prototypes_minus_k_means={k: ci(acc[f'prototypes, {k}'] - acc[f'k-means, {k}']) for k in [2, 4, 8]},
               found_when_away={m: float(((p == data.expert) & away).sum() / away.sum()) for m, p in plan.items()},
               mode={m: ci(v == data.home // 12) for m, v in mode.items()})
    print(f"\n=== {name}: {n} pieces, {out['works']} works, {out['share_away']:.1%} of time points not in the home key")
    print(pd.DataFrame({c: {m: ' '.join(f"{v:+.3f}" if 'minus' in c else f"{v:.3f}" for v in np.ravel(x))
                            for m, x in out[c].items()} for c in
                        ['accuracy', 'minus_annotated_home', 'minus_estimated_home', 'found_when_away', 'mode']}).to_string())
    print('prototypes minus k-means', out['prototypes_minus_k_means'], flush=True)
    return out


if __name__ == '__main__':
    pieces, *files = sys.argv[1:]
    cv, full, cv_classical = [pickle.load(open(f, 'rb')) for f in files]
    baroque, classical = Data(load(pieces, BAROQUE)), Data(load(pieces, CLASSICAL))

    def folds(data, fits):
        return [(np.flatnonzero(fits['fold'] == f), data, np.flatnonzero(fits['fold'] != f),
                 {r['k']: r for r in fits['results'] if r['name'] == f and not r['periodic']}) for f in range(5)]

    all_baroque = {r['k']: r for r in full['results'] if not r['periodic'] and r['seed'] == 0}
    out = {name: evaluate(name, data, splits) for name, data, splits in [
        ('held-out Baroque', baroque, folds(baroque, cv)),
        ('transfer to Classical', classical,
         [(np.arange(len(classical.pieces)), baroque, np.arange(len(baroque.pieces)), all_baroque)]),
        ('replication on Classical', classical, folds(classical, cv_classical))]}
    json.dump(out, open('experiments/results/e4.json', 'w'), indent=1)
