"""Offline checks for a clean checkout. No accelerator or ML package is required."""

import argparse
from contextlib import redirect_stderr
import gzip
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tools")]
import checkpoints  # noqa: E402
import ffn  # noqa: E402
import job_input  # noqa: E402
import policy  # noqa: E402
import run  # noqa: E402


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.examples = ROOT / "examples"
        self.job = json.loads((self.examples / "complex.json").read_bytes())
        self.protein = self.job["sequences"][0]["proteinChain"]

    def test_all_examples_stage_offline(self):
        for src in self.examples.glob("*.json"):
            with self.subTest(name=src.stem):
                staged, chains = ffn.stage(src, self.base)
                self.assertEqual(staged["name"], src.stem)
                self.assertIn("A", chains)
                # SIF parses the normalized request a second time, independent of the host path.
                body = json.loads(json.dumps(staged).replace("/in/", self.base.as_posix() + "/"))
                self.assertEqual(job_input.normalize(body, self.base)[1], chains)

    def test_mixed_and_external(self):
        job, chains = ffn.stage(self.examples / "complex.json", self.base)
        self.assertEqual(set(chains), set("ABCDE"))
        self.assertEqual(
            [next(iter(v)) for v in job["sequences"]],
            ["proteinChain", "dnaSequence", "rnaSequence", "ligand", "ion"],
        )
        text = (self.examples / "query.a3m").read_text()
        self.assertEqual(job["sequences"][0]["proteinChain"]["unpairedMsa"], text)
        for name in ("local file.a3m", "local file.a3m.gz"):
            p = self.base / name
            p.write_bytes(gzip.compress(text.encode()) if name.endswith(".gz") else text.encode())
            self.protein["unpairedMsaPath"] = str(p.resolve())
            self.assertEqual(job_input.normalize([self.job], self.examples)[0], job)
        del self.protein["unpairedMsaPath"]
        self.protein["unpairedMsa"] = text
        self.assertEqual(job_input.normalize(self.job, self.base)[0], job)

    def test_paths_and_masks(self):
        job, chains = ffn.stage(self.examples / "linked.json", self.base)
        self.assertEqual(len(chains), 6)
        self.assertEqual(
            job["covalent_bonds"],
            [
                dict(
                    entity1=4,
                    copy1=1,
                    position1=1,
                    atom1="O4",
                    entity2=4,
                    copy2=2,
                    position2=1,
                    atom2="C1",
                )
            ],
        )
        path = job["sequences"][-1]["ligand"]["ligand"].removeprefix("FILE_/in/")
        self.assertEqual((self.base / path).read_bytes(), (self.examples / "ethanol.mol").read_bytes())
        a = argparse.Namespace(job=self.examples / "linked.json", seed=101, seeds=[101])
        _, _, hashes = job_input.prepare_input(a)
        self.assertTrue(a.full_atom and a.rna_msa)
        for ch, which, name in [
            ("A", "pairedMsa", "pair-A"),
            ("B", "pairedMsa", "pair-B"),
            ("C", "unpairedMsa", "rna"),
        ]:
            self.assertEqual(
                hashes[ch][which],
                hashlib.sha256((self.examples / (name + ".a3m")).read_bytes()).hexdigest(),
            )
        a.job = self.examples / "template.json"
        job_input.prepare_input(a)
        self.assertTrue(a.use_templates)

    def test_msa_directory_and_modifications(self):
        for name in ("pairing.a3m", "non_pairing.a3m"):
            (self.base / name).write_text(">query\nAAA\n")
        r = dict(
            name="file",
            sequences=[
                {
                    "protein": dict(
                        sequence="AAA",
                        msa={"precomputed_msa_dir": "."},
                        modifications=[{"ptmType": "SEP", "ptmPosition": 2}],
                    )
                }
            ],
        )
        job, _ = job_input.normalize(r, self.base)
        protein = job["sequences"][0]["proteinChain"]
        self.assertEqual(protein["modifications"][0]["ptmType"], "CCD_SEP")
        self.assertEqual(protein["pairedMsa"], protein["unpairedMsa"])

    def test_invalid_files(self):
        for value in ["https://example.invalid/file", "absent", "bad.a3m"]:
            (self.base / "bad.a3m").write_text("invalid")
            self.protein["unpairedMsaPath"] = value
            with self.assertRaises((ValueError, OSError)):
                job_input.normalize(self.job, self.base)
        self.protein.update(unpairedMsaPath="query.a3m", unpairedMsa=">q\nA")
        with self.assertRaises(ValueError):
            job_input.normalize(self.job, self.examples)

    def test_invalid_requests(self):
        for entry in (
            [],
            [self.job] * 2,
            dict(self.job, userCCD="custom"),
            dict(self.job, name="../../bad"),
            dict(self.job, sequences=[{"rna": {"sequence": "A", "pairedMsa": ">q\nA"}}]),
            dict(self.job, sequences=[{"dna": {"sequence": "A", "unpairedMsa": ">q\nA"}}]),
            dict(self.job, sequences=[{"protein": {"id": ["B", "B"], "sequence": "AAA"}}]),
        ):
            with self.assertRaises(ValueError):
                job_input.normalize(entry, self.examples)


class RuntimeTests(unittest.TestCase):
    def test_machine_manifest(self):
        release = json.loads((ROOT / "release.json").read_bytes())
        img = release["image"]
        self.assertEqual((ROOT / "image.sha256").read_text().split(), [img["sha256"], img["file"]])
        self.assertFalse(img["includes_checkpoints"])
        self.assertEqual(run.MODELS, {k: v[0] for k, v in checkpoints.MODELS.items()})
        self.assertEqual(set(release["models"]), set(run.MODELS))
        for model, opt in release["models"].items():
            args = run.parse(["--show-target", "--model", model])
            self.assertEqual(run.MODELS[model], opt["checkpoint"])
            self.assertEqual(
                (args.min_cycle, args.max_cycle, args.steps),
                (opt["min_cycle"], opt["max_cycle"], opt["steps"]),
            )
            self.assertEqual(args.engine, "ascend")
        self.assertIsNone(checkpoints.MODELS["protenix2"][2])

    def test_selection(self):
        self.assertEqual(ffn.selection({"FFN_DEVICE": "1"}), ("1", "1"))
        base = dict(
            SLURM_JOB_ID="42", SLURM_JOB_GPUS="2,7", SLURM_STEP_GPUS="7", CUDA_VISIBLE_DEVICES="0"
        )
        self.assertEqual(ffn.selection(base), ("7", "0"))
        for env in (
            {},
            dict(SLURM_JOB_ID="42", FFN_DEVICE="1"),
            dict(base, SLURM_STEP_GPUS="9"),
            dict(base, CUDA_VISIBLE_DEVICES="0,1"),
        ):
            with self.assertRaises(ValueError):
                ffn.selection(env)

    def test_fixed_and_invalid_budgets(self):
        for backend in ("framework", "ascend"):
            for model in ("opendde_v2", "protenix2"):
                a = run.parse(["--show-target", "--engine", backend, "--model", model])
                self.assertEqual((a.min_cycle, a.max_cycle, a.steps, a.batch), (10, 10, 200, 5))
                self.assertEqual(
                    a.chunk, 128 if backend == "framework" and model == "opendde_v2" else 1024
                )
        for bad in (
            ["--seeds", "5,5"],
            ["--model", "protenix2", "--min-cycle", "8"],
            ["--samples", "0"],
            ["--min-cycle", "12", "--max-cycle", "10"],
            ["--steps", "0"],
        ):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                run.parse(["--show-target", *bad])

    def test_install_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture"
            source.write_bytes(b"fixture only")
            self.assertRaises(ValueError, checkpoints.install, "protenix2", root / "weights", None, True)
            self.assertRaises(ValueError, checkpoints.install, "mol1", root / "weights", source, False)
            with patch.dict(
                checkpoints.MODELS, {"example": ("test.pt", checkpoints.digest(source), None)}
            ):
                path = checkpoints.install("example", root / "weights", source, False)
                self.assertEqual(path.read_bytes(), source.read_bytes())
                self.assertEqual(checkpoints.install("example", root / "weights", None, False), path)
                path.chmod(0o600)
                path.write_bytes(b"incomplete")
                self.assertRaises(ValueError, checkpoints.verify, "example", path)

    def test_grids_and_stopping(self):
        full, k = policy.grid(200)
        short, j = policy.grid(144)
        self.assertEqual((len(full), len(short), k, j), (201, 145, 121, 121))
        self.assertEqual(full[: k + 1], short[: j + 1])
        self.assertEqual(short[-1], 0)
        self.assertTrue(all(x > y for x, y in zip(short, short[1:])))
        stop = policy.Streak(8, 20)
        for step in range(1, 8):
            self.assertFalse(stop.check(step, 0.1, 0.1))
        self.assertFalse(stop.check(8, 0.35, 0.1))
        self.assertFalse(stop.check(9, 0.1, 0.1))
        self.assertTrue(stop.check(10, 0.1, 0.1))
        self.assertTrue(stop.check(20, 1.0, 1.0))
        self.assertRaises(ValueError, stop.check, 8, float("nan"), 0)


if __name__ == "__main__":
    unittest.main()
