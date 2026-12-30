"""E1: key finding accuracy of different pitch scape definitions, see PROTOCOL.md"""
import sys
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import load, grid, sample, local_key, bootstrap
from pitchscapes.keyfinding import KeyEstimator

BINS = [0, 2, 4, 8, 16, 32, 64, np.inf]


def evaluate(piece):
    start, end = grid(piece, 50)
    seg_start, key = local_key(piece, start)
    seg_end, _ = local_key(piece, end - 1e-6)
    inside = seg_start == seg_end
    start, end, key = start[inside], end[inside], key[inside]
    if not len(start):
        return None
    paper = sample(piece, start, end)
    twice = (paper + 1) / 13
    out = dict(work=piece['work'], corpus=piece['corpus'], bin=np.digitize(end - start, BINS) - 1)
    for name, x in [('paper', paper), ('counts', sample(piece, start, end, density=False)), ('twice', twice)]:
        mode, tonic = KeyEstimator().get_estimate(x).T
        out[name] = (tonic == key[:, 0]) & (mode == key[:, 1])
    return pd.DataFrame(out)


data = pd.concat(Parallel(n_jobs=4)(delayed(evaluate)(p) for p in load(sys.argv[1])))
names = ['paper', 'counts', 'twice']
result = dict(n_windows=len(data), n_works=data.work.nunique())
for label, d in [('all', data)] + [(f"{BINS[b]}-{BINS[b + 1]}", d) for b, d in data.groupby('bin')]:
    per_work = d.groupby('work')[names].mean()
    result[label] = {n: np.round(bootstrap(per_work[n]), 3).tolist() for n in names}
    result[label]['paper-counts'] = np.round(bootstrap(per_work.paper - per_work.counts), 3).tolist()
    result[label]['works'] = len(per_work)
print(json.dumps(result, indent=1).replace('\n   ', ''))
json.dump(result, open('experiments/results/e1.json', 'w'), indent=1)
