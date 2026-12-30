"""Prototypes with the expert keys of their pieces: python experiments/e3_figure.py e3_full.pkl figure.png [k]"""
import json
import pickle
import sys

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import pitchscapes.plotting as pt
from e1b_prior_bias import scores
from pitchscapes_clustering import PitchScapeMixtureModel
from pitchscapes.util import coords_from_times

k = int(sys.argv[3]) if len(sys.argv) > 3 else 8
result = [r for r in pickle.load(open(sys.argv[1], 'rb'))['results'] if (r['periodic'], r['seed'], r['k']) == (False, 0, k)][0]
clusters = json.load(open('experiments/results/e3.json'))[f'non-periodic, seed=0, k={k}']['width=0.2']['clusters']
model = PitchScapeMixtureModel(n_clusters=k, periodic=False)
model.coefficients.data = torch.from_numpy(result['coefficients'])
center_width, coords = coords_from_times(np.linspace(0, 1, 51), center_width=True, coords=True)
with torch.no_grad():
    f = model.f(positions=center_width).numpy()
    top = model.f(positions=np.array([[0.5, 1.]])).numpy()[0]
pt.set_circle_of_fifths(True)


def key_colours(x):
    """Colours from the projection onto centred profiles: same keys as correlation, see E1b in PROTOCOL.md"""
    return pt.key_scores_to_color(-scores(x, 'correlation') * np.linalg.norm(x - 1 / 12, axis=1)[:, None, None])


def expert_colour(key):
    return pt.get_key_colour(key % 12, key // 12)


order = sorted(range(k), key=lambda c: (clusters[c]['prototype_minor'], -clusters[c]['n']))
fig, axes = plt.subplots(2, k // 2, figsize=(3 * k // 2, 7), squeeze=False)
for ax, c in zip(axes.flat, order):
    # transpose to tonic C, where the tonic is read from the end of the prototype (see e3_analyse.py)
    info = clusters[c]
    tonic = scores(top[None, :, c], 'correlation').reshape(24).argmax() % 12 + info['plan'][-1] % 12
    pt.scape_plot(key_colours(np.roll(f[:, :, c], -tonic, axis=1)), coords, ax, xlim=(-0.2, 1), ylim=(-0.32, 1))
    for y, plan in [(-0.13, info['plan_ending']), (-0.27, info['expert'])]:
        for i, key in enumerate(plan):
            ax.add_patch(plt.Rectangle((i / 50, y), 1 / 50, 0.09, color=expert_colour(key), lw=0))
    ax.set_title(f"{info['n']} pieces, {info['minor']:.0%} minor", fontsize=10)
    ax.axis('off')
for ax in axes[:, 0]:
    for y, label in [(-0.085, 'prototype'), (-0.225, 'experts')]:
        ax.text(-0.02, y, label, fontsize=8, va='center', ha='right')
pt.key_legend(fig.add_axes([0.25, 0.01, 0.5, 0.07]), axis_off=True, equal_axes_aspect=False, location='top',
              y_offset=0.5, y_scale=6, aspect=0.2)
fig.savefig(sys.argv[2], dpi=150)
