"""E1b: why prior counts change key estimates, see PROTOCOL.md"""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import load, grid, sample, local_key, bootstrap
from pitchscapes.keyfinding import KeyEstimator

BINS = [0, 2, 4, 8, 16, 32, 64, np.inf]
P = KeyEstimator().profiles / KeyEstimator().profiles.sum(axis=1, keepdims=True)
TEMPLATES = np.array([[np.roll(p, t) for t in range(12)] for p in P])


def scores(x, method):
    if method == 'euclidean':
        return -np.linalg.norm(x[:, None, None] - TEMPLATES[None], axis=-1)
    x = x - x.mean(axis=1, keepdims=True)
    t = TEMPLATES - TEMPLATES.mean(axis=-1, keepdims=True)
    with np.errstate(invalid='ignore'):
        return np.einsum('ni,mti->nmt', x, t) / np.linalg.norm(x, axis=1)[:, None, None] / np.linalg.norm(t, axis=-1)


def evaluate(piece):
    start, end = grid(piece, 50)
    seg_start, key = local_key(piece, start)
    seg_end, _ = local_key(piece, end - 1e-6)
    x = {'density, prior': sample(piece, start, end), 'density, no prior': sample(piece, start, end, prior=0),
         'counts, prior': sample(piece, start, end, density=False)}
    ok = (seg_start == seg_end) & (np.ptp(x['density, no prior'], axis=1) > 1e-9)  # skip silence (nothing to estimate)
    if not ok.any():
        return None
    out = dict(work=piece['work'], bin=np.digitize((end - start)[ok], BINS) - 1, minor=key[ok, 1])
    for name, values in x.items():
        for method in ['euclidean', 'correlation']:
            s = scores(values[ok], method)
            mode, tonic = np.divmod(s.reshape(len(s), 24).argmax(axis=1), 12)
            given_mode = s[np.arange(len(s)), key[ok, 1]].argmax(axis=1)
            n = f"{method} | {name}"
            out[n] = (tonic == key[ok, 0]) & (mode == key[ok, 1])
            out[n + ' | minor'] = mode
            out[n + ' | tonic given mode'] = given_mode == key[ok, 0]
    return pd.DataFrame(out)


if __name__ == '__main__':
    print('squared norm of profiles (major, minor):', (P ** 2).sum(axis=1).round(4))
    data = pd.concat(Parallel(n_jobs=4)(delayed(evaluate)(p) for p in load(sys.argv[1])))
    cols = [c for c in data if c not in ('work', 'bin')]
    per_work = data.groupby('work')[cols].mean()
    table = data.groupby(['bin', 'work'])[cols].mean().groupby('bin').mean()
    table.index = [f"{BINS[b]}-{BINS[b + 1]}" for b in table.index]
    table.loc['all'] = per_work.mean()
    print(table.T.round(3).to_string())
    a, b = 'correlation | density, prior', 'correlation | density, no prior'
    print('identical estimates with correlation:', (data[a] == data[b]).mean())
    diffs = {f"{x} minus {y}": np.round(bootstrap(per_work[x] - per_work[y]), 3).tolist() for x, y in [
        ('correlation | density, prior', 'euclidean | density, prior'),
        ('correlation | density, prior', 'euclidean | counts, prior'),
        ('correlation | density, prior', 'correlation | counts, prior'),
        ('correlation | density, prior', 'euclidean | density, no prior')]}
    print(json.dumps(diffs, indent=1))
    json.dump(dict(table=table.round(4).T.to_dict(), differences=diffs), open('experiments/results/e1b.json', 'w'), indent=1)
