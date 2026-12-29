"""Check the kernel dependency and the measured panel on a CPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "release.json").read_bytes())
OPS = ROOT / META["native"]["submodule"]
sys.path.insert(0, str(ROOT / "benchmark"))
import analyze  # noqa: E402


class ReleaseTests(unittest.TestCase):
    def test_submodule(self):
        self.assertTrue(
            (OPS / "include/ff_ops.h").is_file(),
            "Run git submodule update --init --recursive",
        )
        if (OPS / ".git").exists():
            revision = subprocess.check_output(
                ["git", "-C", str(OPS), "rev-parse", "HEAD"], text=True
            ).strip()
            self.assertEqual(revision, META["native"]["revision"])
        info = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", str(ROOT / "engine/run.py"), "--info"],
                env={**os.environ, "PYTHONPATH": str(OPS / "python")},
            )
        )
        self.assertEqual(info["version"], "fast-fold-npu-" + META["version"])
        self.assertEqual(info["native_abi"], META["native"]["abi"])
        self.assertEqual(info["native_library"], META["native"]["library"])
        self.assertEqual(len(info["kernels"]), META["native"]["entries"])
        self.assertTrue(
            all(k.startswith(META["native"]["kernel_prefix"]) for k in info["kernels"])
        )

    def test_panel(self):
        records, pairs = analyze.panel()
        spec = META["benchmark"]
        self.assertEqual(spec["passes"], analyze.PASSES)
        self.assertEqual(spec["cases"], analyze.CASES)
        self.assertEqual(spec["measured_npu_image_sha256"], analyze.FAST_IMAGE)
        self.assertEqual(spec["raw_npu_image_sha256"], analyze.RAW_IMAGE)
        self.assertEqual(spec["measured_cuda_image_sha256"], analyze.CUDA)
        self.assertEqual((len(records), len(pairs)), (72, 24))
        for row in records.values():
            for k in ("steps", "samples", "seed"):
                self.assertEqual(row[k], spec[k])
        summaries = list(analyze.summary(records, pairs))
        self.assertEqual(
            [round(row["speedup_over_raw"], 2) for row in summaries], [3.02, 2.98, 3.19]
        )
        self.assertEqual(
            [sorted(row["top1_losses_over_0.05"]) for row in summaries],
            [["10FJ", "9HO4", "9LSZ"], [], []],
        )

    def test_invalid_panel(self):
        runs = analyze.read("runs")
        scores = analyze.read("scores")
        with self.assertRaises(ValueError):
            analyze.validated(runs, scores[:-1])
        with self.assertRaises(ValueError):
            analyze.validated(runs + [runs[0]], scores)
        for k, value in (
            ("seed", "105"),
            ("samples", "25"),
            ("passes", "20"),
            ("steps", "144"),
            ("e2e_s", "nan"),
        ):
            with self.subTest(column=k), self.assertRaises(ValueError):
                analyze.validated([{**runs[0], k: value}, *runs[1:]], scores)
