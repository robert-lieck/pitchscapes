"""Colours for musical keys and for the output of key finding."""
import numpy as np
from numpy.testing import assert_allclose
from scipy.special import softmax, xlogy

from .keyfinding import KeyEstimator


_default_circle_of_fifths = False


def set_circle_of_fifths(value):
    global _default_circle_of_fifths
    _default_circle_of_fifths = bool(value)


def get_circle_of_fifths():
    return _default_circle_of_fifths


def minor_shift(circle_of_fifths=None):
    if circle_of_fifths is None:
        circle_of_fifths = _default_circle_of_fifths
    return -3 if circle_of_fifths else 0


def get_key_colour(tonic_pitch, maj_min, circle_of_fifths=None, palette=None):
    if palette is None:
        # hand-tuned hue circle of bright and dark colours
        palette = np.array([(255, 55, 121), (213, 0, 70),
                            (255, 114, 37), (162, 58, 0),
                            (255, 190, 40), (200, 130, 0),
                            (255, 234, 59), (171, 153, 0),
                            (212, 255, 62), (138, 178, 0),
                            (21, 255, 85), (0, 159, 43),
                            (44, 255, 237), (0, 187, 171),
                            (5, 199, 255), (0, 126, 162),
                            (33, 122, 255), (0, 74, 186),
                            (130, 100, 255), (100, 41, 255),
                            (200, 0, 234), (125, 0, 157),
                            (255, 82, 213), (184, 0, 140)],
                           dtype=float).reshape((12, 2, 3)) / 255
    else:
        assert palette.shape == (12, 2, 3), palette.shape
    assert maj_min == 0 or maj_min == 1, maj_min
    if circle_of_fifths is None:
        circle_of_fifths = get_circle_of_fifths()
    if circle_of_fifths:
        tonic_pitch = (tonic_pitch * 7) % 12
    if maj_min == 1:
        tonic_pitch = (tonic_pitch + minor_shift(circle_of_fifths)) % 12
    return palette[tonic_pitch, maj_min]


def counts_to_colors(counts, key_estimator=None):
    if key_estimator is None:
        key_estimator = KeyEstimator()
    scores = key_estimator.get_score(counts)
    return key_scores_to_color(scores)


def key_scores_to_color(scores,
                        circle_of_fifths=None,
                        soft_max_temperature=0.005,
                        alpha_remapping=lambda x: x ** 2,
                        palette=None):
    """
    Transform score values from a key finder into colors
    :param scores:
    :param soft_max_temperature:
    :param alpha_remapping:
    :return:
    """
    if circle_of_fifths is None:
        circle_of_fifths = get_circle_of_fifths()
    # get scores as numpy array
    scores = np.array(scores)
    # apply soft-max (also normalises)
    scores = softmax(-scores / soft_max_temperature, axis=(1, 2))
    # mask for non-nan values
    is_nan = np.any(np.isnan(scores), axis=(1, 2))
    is_not_nan = np.logical_not(is_nan)
    # get colours
    key_colours = np.zeros((2, 12, 3))
    key_colours[0, ...] = get_key_colour(tonic_pitch=np.arange(12),
                                         maj_min=0,
                                         circle_of_fifths=circle_of_fifths,
                                         palette=palette)
    key_colours[1, ...] = get_key_colour(tonic_pitch=np.arange(12),
                                         maj_min=1,
                                         circle_of_fifths=circle_of_fifths,
                                         palette=palette)
    # compute weighted colours for each estimate
    colours = scores[is_not_nan, :, :, None] * key_colours[None, :, :, :]
    # take average colour
    colours = colours.sum(axis=(1, 2))
    # compute normalised entropy
    ent = -xlogy(scores, scores).sum(axis=(1, 2)) / np.log(scores.shape[1] * scores.shape[2])
    # compose colours by combining rgb value, alpha value from entropy, and default nan colour
    full_colours = np.zeros((scores.shape[0], 4))
    full_colours[is_not_nan, 0:3] = colours
    full_colours[:, 3] = alpha_remapping(1 - ent)
    full_colours[is_nan] = (0, 0, 0, 0)
    # for very low temperatures in the softmax, some value may evaluate greater than one (1.0000000e+00)
    # check they are actually close to one (and one below zero) and then clip
    assert_allclose(full_colours[full_colours > 1], 1, atol=1e-10)
    assert_allclose(full_colours[full_colours < 0], 0, atol=1e-10)
    full_colours = np.clip(full_colours, 0, 1)
    return full_colours


def samples_to_key(samples, circle_of_fifths=None, palette=None):
    if circle_of_fifths is None:
        circle_of_fifths = get_circle_of_fifths()
    key_estimator = KeyEstimator()
    scores = key_estimator.get_score(samples)
    colours = key_scores_to_color(scores=scores, circle_of_fifths=circle_of_fifths, palette=palette)
    return colours
