"""E3: compare prototypes with expert modulation plans, see PROTOCOL.md

    python experiments/e3_analyse.py pieces.pkl e3_cv.pkl e3_full.pkl
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

from common import load, local_key, bootstrap
from data import BAROQUE
from e1b_prior_bias import scores
from pitchscapes_clustering import PitchScapeMixtureModel

pieces = load(sys.argv[1], BAROQUE)
cv, full = [pickle.load(open(f, 'rb')) for f in sys.argv[2:]]
work = np.array([p['work'] for p in pieces])
corpus = np.array([p['corpus'] for p in pieces])
minor = np.array([p['minor'] for p in pieces])
tonic = np.array([p['tonic'] for p in pieces])
T = (np.arange(50) + 0.5) / 50
out = {}


def by_work(values):
    """Mean per work, so that works count equally and are the unit for resampling."""
    return pd.DataFrame(np.asarray(values, dtype=float)).groupby(work).mean().to_numpy()


def ci(values):
    return np.round(np.array(bootstrap(by_work(values))).T, 4).tolist()


# 1. held-out log-likelihood (per window)
held_out = {}
for r in cv['results']:
    held_out.setdefault((r['periodic'], r['k']), np.full(len(pieces), np.nan))[cv['fold'] == r['name']] = r['test']
print('held-out log-likelihood', {k: round(v.mean(), 3) for k, v in held_out.items()})
out['held_out'] = {f"k={k}, {'periodic' if p else 'non-periodic'}": ci(v)[0] for (p, k), v in held_out.items()}
out['held_out_differences'] = {
    **{f"non-periodic minus periodic, k={k}": ci(held_out[False, k] - held_out[True, k])[0] for k in [1, 2, 4, 8]},
    **{f"k={2 * k} minus k={k}, non-periodic": ci(held_out[False, 2 * k] - held_out[False, k])[0] for k in [1, 2, 4]}}

# expert plans: key relative to the global tonic at each time point as index mode * 12 + tonic
plans = np.array([(lambda key: key[:, 1] * 12 + (key[:, 0] - p['tonic']) % 12)(
    local_key(p, p['times'][0] + T * (p['times'][-1] - p['times'][0]))[1]) for p in pieces])
home = minor * 12
keys = plans // 12 * 12 + (plans % 12 + tonic[:, None]) % 12
keys_home = home + tonic


def pseudo_f(distance, labels):
    """Between- relative to within-group variation for a matrix of squared distances (PERMANOVA)."""
    n, member = len(labels), (labels[:, None] == np.unique(labels)).astype(float)
    total = distance.sum() / 2 / n
    within = ((distance @ member) * member).sum(axis=0) @ (1 / member.sum(axis=0)) / 2
    k = member.shape[1]
    return (total - within) / (k - 1) / (within / (n - k)), 1 - within / total


def permute(labels, strata, rng):
    labels = labels.copy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        labels[idx] = labels[rng.permutation(idx)]
    return labels


# share of time points with different relative keys; this is a squared Euclidean distance
distance = (plans[:, None] != plans[None]).mean(axis=-1)


def prototype_plan(result, cluster, width):
    """Key at each time point relative to the key of the full window; NaN if they are not in the scape."""
    model = PitchScapeMixtureModel(n_clusters=result['k'], periodic=result['periodic'])
    model.coefficients.data = torch.from_numpy(result['coefficients'])
    center = np.clip(T, width / 2, 1 - width / 2)
    positions = np.concatenate([[[0.5, 1.]], np.column_stack([center, np.full(50, width)])])
    with torch.no_grad():
        f = model.f(positions=positions).numpy()[:, :, cluster]
    mode, t = np.divmod(scores(f, 'correlation').reshape(-1, 24).argmax(axis=1), 12)
    return t[0], mode[0], mode[1:] * 12 + (t[1:] - t[0]) % 12


runs = {(r['periodic'], r['seed'], r['k']): r for r in full['results']}
labels = {}
for (periodic, seed, k), r in sorted(runs.items()):
    joint = r['log_joint'] - r['log_joint'].max(axis=(1, 2), keepdims=True)
    label, shift = np.divmod(joint.reshape(len(pieces), -1).argmax(axis=1), 12)
    labels[periodic, seed, k] = label
    if k == 1:
        continue
    row = dict(sizes=np.bincount(label, minlength=k).tolist())
    # 2. mode: every cluster stands for the most common mode of its pieces
    majority = np.array([minor[label == c].mean() > 0.5 if np.any(label == c) else 0 for c in range(k)])
    row['mode_agreement'] = ci(majority[label] == minor)[0]
    row['mode_baseline'] = float(max(minor.mean(), 1 - minor.mean()))
    # 3. modulation plans
    rng = np.random.default_rng(0)
    f, r2 = pseudo_f(distance, label)
    row['explained_variation'] = r2
    for name, strata in dict(mode=minor.astype(str), mode_corpus=np.char.add(corpus, minor.astype(str))).items():
        null = np.array([pseudo_f(distance, permute(label, strata, rng)) for _ in range(999)])
        row[f"p_within_{name}"] = float((1 + (null[:, 0] >= f).sum()) / 1000)
        row[f"explained_by_chance_within_{name}"] = float(null[:, 1].mean())
    # 4. reading the prototypes
    for width in [0.2, 0.1]:
        details, piece_acc, base_acc = [], np.zeros(len(pieces)), (plans == home[:, None]).mean(axis=1)
        piece_abs, piece_away, piece_end = np.zeros((3, len(pieces)))
        tonic_ok = np.zeros(len(pieces), dtype=bool)
        moved_hit = []
        for c in range(k):
            members = np.flatnonzero(label == c)
            if not len(members):
                continue
            t0, mode0, plan = prototype_plan(r, c, width)
            # pitch class p of the piece corresponds to p + shift of the prototype
            tonic_ok[members] = (t0 - shift[members]) % 12 == tonic[members]
            piece_acc[members] = (plans[members] == plan).mean(axis=1)
            # post hoc: actual keys in the piece, using the transposition found by the model instead of the tonic
            absolute = plan // 12 * 12 + (plan % 12 + t0 - shift[members, None]) % 12
            piece_abs[members] = (keys[members] == absolute).mean(axis=1)
            away = keys[members] != keys_home[members, None]
            piece_away[members] = np.where(away.any(axis=1), ((keys[members] == absolute) & away).sum(axis=1) / np.maximum(away.sum(axis=1), 1), np.nan)
            # post hoc: tonic of the prototype from its last fifth instead of its full window
            ending = plan[-1] % 12
            plan_ending = plan // 12 * 12 + (plan % 12 - ending) % 12
            piece_end[members] = (plans[members] == plan_ending).mean(axis=1)
            expert = np.array([np.bincount(col, minlength=24).argmax() for col in plans[members].T])
            home_c = np.bincount(home[members], minlength=24).argmax()
            moved = plan != mode0 * 12
            if moved.any():
                moved_hit.append((plans[members][:, moved] == plan[moved]).mean())
            details.append(dict(n=len(members), minor=float(minor[members].mean()), prototype_minor=int(mode0),
                                agreement=float((plan == expert).mean()),
                                agreement_ending=float((plan_ending == expert).mean()), baseline=float((expert == home_c).mean()),
                                plan=plan.tolist(), plan_ending=plan_ending.tolist(), expert=expert.tolist(),
                                expert_share_home=np.round((plans[members] == home[members, None]).mean(axis=0),
                                                           3).tolist()))
        row[f"width={width}"] = dict(
            clusters=details, tonic_correct=float(tonic_ok.mean()), accuracy=ci(piece_acc)[0], always_home=ci(base_acc)[0],
            difference=ci(piece_acc - base_acc)[0],
            post_hoc_ending_difference=ci(piece_end - base_acc)[0], post_hoc_transposition=ci(piece_abs)[0],
            post_hoc_transposition_difference=ci(piece_abs - base_acc)[0], post_hoc_found_when_away=ci(piece_away)[0], hit_rate_where_prototype_modulates=moved_hit)
    out[f"{'periodic' if periodic else 'non-periodic'}, seed={seed}, k={k}"] = row
    print(periodic, seed, k, {a: b for a, b in row.items() if not a.startswith('width')})
    for w in [0.2, 0.1]:
        d = row[f"width={w}"]
        print('   ', w, {a: b for a, b in d.items() if a != 'clusters'})
        for c in d['clusters']:
            print('       ', {a: np.round(c[a], 2) for a in ['n', 'minor', 'prototype_minor', 'agreement', 'agreement_ending', 'baseline']},
                  c['plan'][::5], c['expert'][::5])

# 5. stability
out['adjusted_rand'] = {f"k={k}, {a[0]}/{a[1]} vs {b[0]}/{b[1]}": adjusted_rand_score(labels[(*a, k)], labels[(*b, k)])
                        for k in [2, 4, 8] for a, b in [((False, 0), (False, 1)), ((False, 0), (False, 2)),
                                                        ((False, 1), (False, 2)), ((False, 0), (True, 0))]}
print(json.dumps({k: out[k] for k in ['held_out', 'held_out_differences', 'adjusted_rand']}, indent=1))
json.dump(out, open('experiments/results/e3.json', 'w'), indent=1)
