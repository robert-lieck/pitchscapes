"""E3: fit prototypes by successive splits, see PROTOCOL.md

    python experiments/e3_fit.py pieces.pkl out.pkl (cv|full|cv-classical)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import pickle
import sys

import numpy as np
import torch
from joblib import Parallel, delayed

from common import load, grid, sample
from data import BAROQUE, CLASSICAL
from pitchscapes_clustering import PitchScapeMixtureModel


def get_data(pieces, n_times):
    times = np.linspace(0, 1, n_times)
    start, end = np.triu_indices(n_times, 1)
    positions = np.column_stack([(times[start] + times[end]) / 2, times[end] - times[start]])
    return positions, np.array([sample(p, *grid(p, n_times)) for p in pieces])


def set_data(model, positions, samples):
    model.set_data(positions=positions, samples=samples, coords=positions)


def piece_log_like(model, positions, samples):
    set_data(model, positions, samples)
    with torch.no_grad():
        model.log_likelihood()
    return model.piece_log_like()


def fit(name, positions, train, test, periodic, seed, max_clusters=8):
    torch.set_num_threads(1)
    np.random.seed(seed)
    out = []
    model = PitchScapeMixtureModel(n_clusters=1, periodic=periodic)
    while True:
        set_data(model, positions, train)
        model.optimize(delta=0.01, max_epochs=1500, progress=False)
        k = model.n_clusters
        result = dict(name=name, periodic=periodic, seed=seed, k=k, epochs=len(model.loss),
                      train=model.piece_log_like(), log_joint=model.log_joint.numpy().copy(),
                      coefficients=model.coefficients.detach().numpy().copy())
        if test is not None:
            result['test'] = piece_log_like(model, positions, test)
        out.append(result)
        print(name, periodic, seed, k, result['epochs'], result['train'].mean().round(3),
              result['test'].mean().round(3) if test is not None else '', flush=True)
        if k == max_clusters:
            return out
        model = model.new(clone=[2] * k, periodic=periodic)


if __name__ == '__main__':
    in_file, out_file, what = sys.argv[1:]
    pieces = load(in_file, CLASSICAL if what == 'cv-classical' else BAROQUE)
    if what.startswith('cv'):
        positions, samples = get_data(pieces, 25)
        works = np.array([p['work'] for p in pieces])
        unique = np.random.default_rng(0).permutation(np.unique(works))
        fold = np.array([np.flatnonzero(unique == w)[0] % 5 for w in works])
        jobs = [delayed(fit)(f, positions, samples[fold != f], samples[fold == f], periodic, 0)
                for f in range(5) for periodic in ([False, True] if what == 'cv' else [False])]
        extra = dict(fold=fold)
    else:
        positions, samples = get_data(pieces, 50)
        jobs = [delayed(fit)('full', positions, samples, None, periodic, seed)
                for periodic, seed in [(False, 0), (False, 1), (False, 2), (True, 0)]]
        extra = {}
    results = sum(Parallel(n_jobs=4)(jobs), [])
    with open(out_file, 'wb') as f:
        pickle.dump(dict(results=results, **extra), f)
