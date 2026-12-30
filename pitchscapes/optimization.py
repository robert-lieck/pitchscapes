"""The optimiser has moved to pitchscapes_clustering.optimization; this module keeps the old import path working."""
from ._clustering import import_clustering

_module = import_clustering("optimization")


def __getattr__(name):
    return getattr(_module, name)
