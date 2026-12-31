import doctest
import inspect
from importlib import import_module
from unittest import TestCase

MODULES = ['scapes', 'reader', 'keyfinding', 'keycolours', 'plotting', 'util']


class TestDocs(TestCase):

    def test_everything_is_documented(self):
        for name in MODULES:
            module = import_module(f"pitchscapes.{name}")
            self.assertTrue(module.__doc__, name)
            for key, obj in vars(module).items():
                if not key.startswith('_') and getattr(obj, '__module__', None) == module.__name__ and \
                        (inspect.isfunction(obj) or inspect.isclass(obj)):
                    self.assertTrue(obj.__doc__, f"{name}.{key} is not documented")

    def test_examples_in_docstrings(self):
        attempted = 0
        for name in MODULES:
            result = doctest.testmod(import_module(f"pitchscapes.{name}"))
            self.assertEqual(0, result.failed, name)
            attempted += result.attempted
        self.assertGreater(attempted, 0)
