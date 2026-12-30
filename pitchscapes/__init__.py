from .scapes import PitchScape
from . import reader
from . import keyfinding
from . import plotting
from . import util


def __getattr__(name):
    # the clustering functionality has moved to the pitchscapes-clustering package
    if name == "PitchScapeMixtureModel":
        from ._clustering import import_clustering
        return import_clustering("model").PitchScapeMixtureModel
    if name in ["model", "optimization"]:
        from importlib import import_module
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
