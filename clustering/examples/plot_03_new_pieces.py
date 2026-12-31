"""
Assigning New Pieces
====================

A trained model can also be applied to pieces that were not used for training. It tells you which cluster a piece
belongs to, in which transposition, and how well the model describes it.
"""

import numpy as np
import pitchscapes.reader as rd
from pitchscapes import PitchScape
from pitchscapes.keyfinding import KeyEstimator
from pitchscapes.util import key_estimates_to_str
from pitchscapes_clustering import PitchScapeMixtureModel

np.random.seed(0)  # make reproducible

# %%
# Train a model
# -------------
#
# We train a small model with one cluster for each of two pieces.

files = ['../tests/data/Prelude_No_1_BWV_846_in_C_Major.mid',
         '../tests/data/Sonata_No._14_Op._27_No._2_-_Ludwig_van_Beethoven.mid']
counts_and_times = [rd.pitch_class_counts(file) for file in files]
estimate = dict(prior_counts=1, normalise=True)

model = PitchScapeMixtureModel(n_clusters=2, n_center=2, n_width=2)
scapes = [PitchScape(counts, times=times, **estimate) for counts, times in counts_and_times]
model.set_data(scapes=scapes, n_samples=15)
model.optimize(progress=False)
print(model.assignments().sum(axis=2).round(3))  # sum over transpositions

# %%
# Assign new pieces
# -----------------
#
# As "new" pieces, we use the first half of each piece, transposed up by three semitones. After providing them with
# :meth:`~pitchscapes_clustering.model.PitchScapeMixtureModel.set_data`, we can directly ask for the assignments,
# without training the model again.

new_pieces = []
for counts, times in counts_and_times:
    half = len(counts) // 2
    transposed = np.roll(counts[:half], 3, axis=1)
    new_pieces.append(PitchScape(transposed, times=times[:half + 1], **estimate))
model.set_data(scapes=new_pieces, n_samples=15)
assignments = model.assignments()
print(assignments.shape)  # pieces, clusters, transpositions
print(assignments.sum(axis=2).round(3))

# %%
# Transposition
# -------------
#
# The most probable transposition relates the keys of the piece and the cluster: pitch class ``p`` of the piece
# corresponds to ``p + transposition`` in the cluster. We can use this to find the key of the piece from the key of
# its cluster.


def key_of(scape):
    """Mode and tonic of the best key for the entire duration."""
    return KeyEstimator().get_estimate([scape[scape.min_time, scape.max_time]])


def name_of(key):
    """Name of a key, for instance 'C major'."""
    return key_estimates_to_str(key, use_capitalisation=False)[0]


for piece, probs in zip(new_pieces, assignments):
    cluster, transposition = np.unravel_index(probs.argmax(), probs.shape)
    cluster_key = key_of(model.cluster(cluster))
    piece_key = (cluster_key - [0, transposition]) % [2, 12]
    print(f"cluster {cluster} in {name_of(cluster_key)}, transposition {transposition}")
    print(f"  key of the piece: {name_of(piece_key)}")
    print(f"  estimated directly: {name_of(key_of(piece))}")

# %%
# How well does the model fit?
# ----------------------------
#
# The log-likelihood measures how well the model describes each piece. It is useful for comparing models, for instance
# with different numbers of clusters, on pieces they have not seen. Higher values are better.

print(model.piece_log_like().round(3))
