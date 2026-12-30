"""Keep the optional runtime filter at the top level of site-packages."""

from pathlib import Path
import runpy
import unittest


LEAN = runpy.run_path(str(Path(__file__).resolve().parents[1] / "build/lean.py"))


class SlimImage(unittest.TestCase):
    def test_runtime_filter(self):
        source = Path("site-packages")
        skip = LEAN["exclude"](source, lambda *args: set())
        optional = {
            "IPython",
            "fontTools",
            "py3Dmol.py",
            "matplotlib-3.10.5.dist-info",
            "ipython_pygments_lexers-1.1.1.dist-info",
            "jedi-0.20.0.dist-info",
        }
        retained = {
            "biotite",
            "PIL",
            "torch_npu",
            "torch-2.7.1.dist-info",
            "rdkit",
            "fonttools_helper.py",
            "torchvision",
            "cycler_util",
        }
        names = sorted(optional | retained)
        self.assertEqual(skip(source, names), optional)
        self.assertEqual(skip(source / "torch", names), set())

    def test_metadata_follows_module(self):
        for dist in LEAN["FRONTENDS"]:
            with self.subTest(dist=dist):
                self.assertTrue(LEAN["frontend"](dist))
                self.assertTrue(LEAN["frontend"](dist + "-1.0.0.dist-info"))
