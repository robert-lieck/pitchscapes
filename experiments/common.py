"""Shared functions for the experiments. The pitch scape estimates are the ones defined in pitchscapes.PitchScape."""
import pickle

import numpy as np

from pitchscapes import PitchScape


def load(file, corpora=None):
    with open(file, 'rb') as f:
        pieces = pickle.load(f)
    return [p for p in pieces if corpora is None or p['corpus'] in corpora]


def grid(piece, n_times):
    """Start and end of all windows on a uniform grid (ordered by start, then end)."""
    times = np.linspace(piece['times'][0], piece['times'][-1], n_times)
    start, end = np.triu_indices(n_times, 1)
    return times[start], times[end]


def sample(piece, start, end, density=True, prior=1.):
    """
    Same values as PitchScape(prior_counts=prior, normalise=True) for density=True, or as normalising
    PitchScape(prior_counts=prior) for density=False. Integrates by interpolating the cumulative counts, which is much
    faster for many windows. Checked against PitchScape by running this file.
    """
    counts = piece['counts'].astype(float)
    if density:
        total = counts.sum(axis=1, keepdims=True)
        counts = np.where(total > 0, counts / np.maximum(total, 1), 1 / 12)
    times = piece['times']
    cumulative = np.concatenate([np.zeros((1, 12)), (counts * np.diff(times)[:, None]).cumsum(axis=0)])
    values = np.column_stack([np.interp(end, times, c) - np.interp(start, times, c) for c in cumulative.T])
    values = np.maximum(values, 0) + prior
    return values / values.sum(axis=1, keepdims=True)


def local_key(piece, time):
    """Index of the annotated key segment and (tonic, is minor) at the given times."""
    idx = np.maximum(np.searchsorted(piece['keys'][:, 0], time, side='right') - 1, 0)
    return idx, piece['keys'][idx, 1:].astype(int)


def bootstrap(values, statistic=lambda x: np.nanmean(x, axis=0), n=2000, seed=0):
    """Estimate and 95% interval; resamples the first dimension (works)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    samples = [statistic(values[rng.integers(len(values), size=len(values))]) for _ in range(n)]
    return (statistic(values), *np.nanquantile(samples, [0.025, 0.975], axis=0))


if __name__ == '__main__':
    import sys
    pieces = load(sys.argv[1])
    for piece in pieces[::200]:
        start, end = grid(piece, 7)
        for density in [True, False]:
            scape = PitchScape(values=piece['counts'], times=piece['times'], prior_counts=1, normalise=density)
            reference = np.array([scape[s, e] for s, e in zip(start, end)])
            reference /= reference.sum(axis=1, keepdims=True)
            error = np.abs(sample(piece, start, end, density) - reference).max()
            print(piece['corpus'], piece['piece'], density, f"{error:.1e}")
            assert error < 1e-9
