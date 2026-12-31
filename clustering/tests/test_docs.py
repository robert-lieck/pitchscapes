import inspect
from importlib import import_module
from unittest import TestCase

MODULES = ['model', 'optimization', 'plotting']


class TestDocs(TestCase):

    def test_everything_is_documented(self):
        for name in MODULES:
            module = import_module(f"pitchscapes_clustering.{name}")
            self.assertTrue(module.__doc__, name)
            for key, obj in vars(module).items():
                if not key.startswith('_') and getattr(obj, '__module__', None) == module.__name__ and \
                        (inspect.isfunction(obj) or inspect.isclass(obj)):
                    self.assertTrue(obj.__doc__, f"{name}.{key} is not documented")
