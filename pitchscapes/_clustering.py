from importlib import import_module


def import_clustering(module):
    """
    Import a module from the pitchscapes-clustering package, which contains the clustering functionality that used to be
    part of this package. This keeps code working that uses the old import paths.
    """
    try:
        return import_module(f"pitchscapes_clustering.{module}")
    except ModuleNotFoundError as e:
        if e.name != "pitchscapes_clustering":
            raise
        raise ImportError("The clustering functionality has moved to a separate package. "
                          "Please install 'pitchscapes-clustering' to use it.") from e
