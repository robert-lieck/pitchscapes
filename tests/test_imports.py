import subprocess
import sys
from unittest import TestCase

import pitchscapes
import pitchscapes.plotting

try:
    import pitchscapes_clustering
except ImportError:
    pitchscapes_clustering = None


class TestImports(TestCase):

    def test_no_pytorch(self):
        code = "import sys, pitchscapes; sys.exit('torch' in sys.modules)"
        self.assertEqual(0, subprocess.run([sys.executable, '-c', code]).returncode)

    def test_message_without_clustering(self):
        if pitchscapes_clustering is not None:
            self.skipTest("pitchscapes-clustering is installed")
        for func in [lambda: pitchscapes.PitchScapeMixtureModel,
                     lambda: pitchscapes.model,
                     lambda: pitchscapes.optimization,
                     lambda: pitchscapes.plotting.plot_loss]:
            with self.assertRaisesRegex(ImportError, "install 'pitchscapes-clustering'"):
                func()

    def test_unknown_attributes(self):
        self.assertFalse(hasattr(pitchscapes, 'does_not_exist'))
        self.assertFalse(hasattr(pitchscapes.plotting, 'does_not_exist'))
