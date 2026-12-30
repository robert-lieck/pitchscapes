"""The mixture model has moved to pitchscapes_clustering.model; this module keeps the old import path working."""
from ._clustering import import_clustering

_module = import_clustering("model")


def __getattr__(name):
    return getattr(_module, name)
