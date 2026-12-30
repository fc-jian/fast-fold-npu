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
import ablation  # noqa: E402
import analyze  # noqa: E402
import rates  # noqa: E402


class ReleaseTests(unittest.TestCase):
    def test_published_image(self):
        image = META["image"]
        if image["published"]:
            self.assertRegex(image["code_revision"], r"^[0-9a-f]{40}$")
            uri = image["uri"]
            self.assertEqual(
                uri,
                "oras://ghcr.io/fc-jian/fast-fold-npu:v" + META["version"],
            )
            self.assertEqual(
                image["sources"]["reference"], uri.removeprefix("oras://") + "-sources"
            )
            guide = (ROOT / "docs/registry.md").read_text(encoding="utf-8")
            for obj in (image, image["sources"]):
                self.assertRegex(obj["manifest_digest"], r"^sha256:[0-9a-f]{64}$")
                self.assertRegex(obj["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(obj["bytes"], 0)
                for value in (
                    obj["manifest_digest"].split(":")[1],
                    obj["sha256"],
                    obj["file"],
                ):
                    self.assertIn(value, guide)
            self.assertIn(uri, guide)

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
        self.assertEqual(info["switches"], sorted(ablation.switches()))
        self.assertEqual(info["native_abi"], META["native"]["abi"])
        self.assertEqual(info["native_library"], META["native"]["library"])
        self.assertEqual(len(info["kernels"]), META["native"]["entries"])
        self.assertTrue(
            all(k.startswith(META["native"]["kernel_prefix"]) for k in info["kernels"])
        )

    def test_panel(self):
        records, pairs = analyze.panel()
        spec = META["benchmark"]
        for name in (
            "runs",
            "scores",
            "repeats",
            "switches",
            "ablations",
            "execution",
            "profiles",
        ):
            path = "profile" if name == "profiles" else name
            self.assertEqual(spec[name], f"benchmark/data/{path}.csv")
            self.assertTrue((ROOT / spec[name]).is_file())
        for figure in ("accuracy", "time", "switches"):
            for extension in ("pdf", "png"):
                path = ROOT / "benchmark/figures" / f"{figure}.{extension}"
                self.assertGreater(path.stat().st_size, 1024)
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
            [round(row["speedup_over_raw"], 2) for row in summaries], [4.36, 5.14, 4.78]
        )
        self.assertEqual(
            [sorted(row["top1_losses_over_0.05"]) for row in summaries],
            [[], [], []],
        )

    def test_length_groups(self):
        records, _ = analyze.panel()
        for model in analyze.PASSES:
            short, long = analyze.by_length(records, model)
            self.assertEqual(short["cases"] + long["cases"], list(analyze.CASES))
            self.assertEqual(len(short["cases"]), 4)
            for group in (short, long):
                self.assertTrue(0 < group["gap_share_outside_stages"] < 1)
                for field, ratio in group["npu_over_a100_time"].items():
                    self.assertAlmostEqual(
                        ratio
                        * sum(
                            records[model, p, analyze.GPU][field]
                            for p in group["cases"]
                        ),
                        sum(
                            records[model, p, analyze.FAST][field]
                            for p in group["cases"]
                        ),
                    )

    def test_stage_budget(self):
        for row in analyze.summary(*analyze.panel()):
            gap = row["a100_gap"]
            times = row["mean_seconds"]
            self.assertAlmostEqual(
                gap["time_gap_s"], gap["stage_s"] - gap["remaining_stage_budget_s"]
            )
            self.assertGreater(gap["stage_s"], times[analyze.GPU])
            self.assertGreater(gap["other_gap_fraction"], 0.5)
            self.assertEqual(
                gap["required_stage_speedup_if_other_fixed"] is None,
                row["model"] == "protenix2",
            )

    def test_case_resampling(self):
        self.assertEqual(analyze.paired_statistics([1.0] * 8)["sign_flip_p"], 2 / 256)
        self.assertEqual(analyze.paired_statistics([0.0] * 8)["bootstrap_95"], [0, 0])
        self.assertEqual(analyze.paired_statistics([0.0] * 8)["sign_flip_p"], 1.0)

    def test_release_identity(self):
        data = META["image"]
        self.assertEqual(analyze.FAST_IMAGE, data["sha256"])
        self.assertEqual(
            (ROOT / "image.sha256").read_text().split(), [data["sha256"], data["file"]]
        )
        self.assertFalse(data["includes_checkpoints"])
        self.assertEqual(len(analyze.read("scores")), 360)

    def test_readme_build(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        image = META["image"]
        self.assertIn(image["file"], readme)
        self.assertIn(f"{image['bytes'] / 2**20:.2f} MiB", readme)
        self.assertIn(f"{META['native']['entries']} Ascend C operations", readme)
        self.assertIn(f"{META['version']} slim image", readme)

    def test_profiles(self):
        tasks = analyze.read("profile")
        self.assertEqual(len(tasks), 199)
        for model in analyze.PASSES:
            for phase, pdb in (("trunk_block", "9Z63"), ("diffusion_step", "9P4F")):
                group = [
                    r
                    for r in tasks
                    if (r["model"], r["phase"], r["case"]) == (model, phase, pdb)
                ]
                self.assertGreater(len(group), 0)
                self.assertAlmostEqual(sum(float(r["share"]) for r in group), 1)
                self.assertEqual(len({r["op"] for r in group}), len(group))
                self.assertAlmostEqual(
                    sum(float(r["mean_total_ms"]) for r in group),
                    float(group[0]["all_ops_ms"]),
                )
                for r in group:
                    self.assertEqual(int(r["window"]), 4)
                    self.assertEqual(
                        float(r["mean_calls"]) * 4, int(r["tasks_in_window"])
                    )
        for table, count, limit, base, new in (
            ("fusion", 36, 0.0002, "separate_us", "fused_us"),
            ("attention", 40, 0.01, "cann_us", "ff_us"),
        ):
            rows = analyze.read(table)
            self.assertEqual(len(rows), count)
            for r in rows:
                self.assertTrue(0 <= float(r["relative_l2"]) < limit)
                self.assertAlmostEqual(
                    float(r["speedup"]), float(r[base]) / float(r[new]), places=5
                )

    def test_schedules(self):
        rows = analyze.read("tiling")
        pairs = {
            ("ff_bias_attention", 32),
            ("ff_bias_attention", 48),
            ("ff_crop_norm", 256),
            ("ff_crop_norm", 320),
            ("ff_crop_norm", 512),
            ("ff_project_heads", 320),
        }
        expected = {
            (op, width, n) for op, width in pairs for n in analyze.CASES.values()
        }
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(
            {(r["kernel"], int(r["width"]), int(r["length"])) for r in rows}, expected
        )
        for row in rows:
            self.assertEqual(row["exact"], "True")
            self.assertEqual(row["replay"], str(row["width"] == "48"))
            a, b = (float(row[n]) for n in ("reference_us", "scheduled_us"))
            self.assertTrue(a > 0 and b > 0)
            self.assertAlmostEqual(float(row["speedup"]), a / b)

    def test_fused_residual(self):
        rows = analyze.read("residual")
        expected = {
            (n, c, out)
            for n in analyze.CASES.values()
            for c in (256, 320, 448)
            for out in ((1, 2, 3) if c != 448 else (1,))
        }
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(
            {(int(r["length"]), int(r["width"]), int(r["outputs"])) for r in rows},
            expected,
        )
        for r in rows:
            self.assertEqual(r["exact"], "True")
            a, b = (float(r[k]) for k in ("reference_us", "scheduled_us"))
            self.assertTrue(a > 0 and b > 0)
            self.assertAlmostEqual(float(r["speedup"]), a / b)

    def test_ablations(self):
        records, pairs = analyze.panel()
        specs = ablation.switches()
        self.assertEqual(len(specs), 49)
        rows = analyze.read("ablations")
        self.assertEqual(len(rows), 1000)
        checked = ablation.verify(records, pairs, specs, rows)
        summary = list(ablation.summarize(specs, checked))
        cases = list(ablation.per_case(specs, checked))
        self.assertEqual(len(cases), 1000)
        for case in cases:
            self.assertEqual(case["tokens"], analyze.CASES[case["pdb"]])
            self.assertAlmostEqual(case["saved_e2e_s"], case["off_s"] - case["on_s"])
            self.assertFalse(case["stage_faster"] and case["stage_slower"])
            self.assertIn(case["matched_cifs"], range(6))
            self.assertIn(case["matched_candidates"], range(6))
        self.assertEqual(len(summary), 125)
        self.assertTrue(all(r["n"] == 8 for r in summary))
        for row in summary:
            self.assertLessEqual(row["stage_faster"] + row["stage_slower"], 8)
            self.assertIn(row["matched_cifs"], range(41))
            self.assertIn(row["matched_candidates"], range(41))
        self.assertEqual(
            (ROOT / "benchmark/ablations.md").read_text(encoding="utf-8"),
            ablation.report(specs, summary),
        )

    def test_invalid_ablations(self):
        records, pairs = analyze.panel()
        specs = ablation.switches()
        rows = analyze.read("ablations")
        for k, v in (
            ("selected", str((int(rows[0]["selected"]) + 1) % 5)),
            ("dockq_0", "nan"),
            ("ranking_score_0", "inf"),
            ("replays", "200"),
            ("samples", "25"),
            ("image_sha256", "invalid"),
            ("min_mappings", "0"),
            ("cif_match_mask", "32"),
            ("cif_match_mask", "-1"),
            ("request_sha256", "wrong"),
            ("top1", "2"),
            ("trunk_s", "0"),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                ablation.verify(records, pairs, specs, [{**rows[0], k: v}, *rows[1:]])
        altered = {**rows[0], "cif_match_mask": "31"}
        previous = float(altered["dockq_0"])
        altered["dockq_0"] = str(1.0 if previous == 0.0 else 0.0)
        altered["oracle"] = str(max(float(altered[f"dockq_{i}"]) for i in range(5)))
        altered["top1"] = altered["dockq_" + altered["selected"]]
        with self.assertRaises(ValueError):
            ablation.verify(records, pairs, specs, [altered, *rows[1:]])
        for damaged in (rows[1:], [rows[0], *rows]):
            with self.assertRaises(ValueError):
                ablation.verify(records, pairs, specs, damaged)

    def test_cold_repeats(self):
        import repeatability

        records, _ = analyze.panel()
        scores = analyze.read("scores")
        repeats = analyze.read("repeats")
        data = repeatability.checked(records, scores, repeats)
        self.assertEqual(len(data), 24)
        self.assertTrue(all(len(v) == 3 for v in data.values()))
        self.assertEqual(
            len(list(repeatability.report(data))), 3 * len(ablation.TIMERS)
        )
        for name, value in (
            ("seed", "105"),
            ("ranking_score_1", "nan"),
            ("image_sha256", "changed"),
            ("ready_s", "0"),
        ):
            with self.assertRaises(ValueError):
                repeatability.checked(
                    records, scores, [{**repeats[0], name: value}, *repeats[1:]]
                )
        with self.assertRaises(ValueError):
            repeatability.checked(records, scores, repeats[:-1])

    def test_useful_rates(self):
        data = list(rates.results())
        self.assertEqual(len(data), 132)
        base = {"length": 3, "width": 256, "kernel": "ff_project_residual_norm"}
        self.assertEqual(
            rates.work({**base, "outputs": 2}),
            (4 * 9 * 256**2, 2 * (5 * 9 * 256 + 2 * 256**2 + 2 * 256)),
        )
        self.assertEqual(
            rates.work({**base, "outputs": 3}),
            (
                4 * 9 * 256**2 + 2 * 9 * 256 * 16,
                2 * (5 * 9 * 256 + 2 * 256**2 + 18 * 256 + 16 * 9),
            ),
        )
        with self.assertRaises(ValueError):
            rates.work({**base, "outputs": 1})
        self.assertTrue(
            all(r["matmul_tflops"] > 0 and r["logical_TB_per_s"] > 0 for r in data)
        )
        a = dict(batch="5", heads="16", dim="48", length="911", padded="1024")
        self.assertEqual(
            rates.work(a),
            (4 * 5 * 16 * 48 * 911**2, 2 * (4 * 5 * 16 * 48 * 911 + 16 * 911**2)),
        )
        self.assertEqual(rates.work(a), rates.work({**a, "padded": "960"}))
        with self.assertRaises(ValueError):
            rates.work({**a, "padded": "896"})

    def test_attention_exchange(self):
        table = list(rates.results())
        relevant = [r for r in table if r["min_attention_exchange_bytes"] is not None]
        self.assertEqual(len(relevant), 40)
        for r in relevant:
            self.assertEqual(r["kernel"], "ff_bias_attention")
            self.assertAlmostEqual(
                r["matmul_tflops"] / r["min_attention_exchange_TB_per_s"],
                int(r["width"]) / 2,
            )

    def test_execution(self):
        rows = analyze.read("execution")
        records, _ = analyze.panel()
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({(r["model"], r["pdb"]) for r in rows}), 24)
        for row in rows:
            self.assertEqual(
                (int(row["eager"]), int(row["captures"]), int(row["replays"])),
                (2, 1, 198),
            )
            main = records[row["model"], row["pdb"], analyze.FAST]
            for key, stage in (
                ("ready", "ready_s"),
                ("get_pairformer_output", "trunk_s"),
                ("sample_diffusion", "diffusion_s"),
                ("run_confidence_head", "confidence_s"),
            ):
                self.assertEqual(float(row[key]), float(main[stage]))
            self.assertGreater(float(main["e2e_s"]), float(row["validated"]))
            self.assertGreater(int(row["op_project_gate"]), 0)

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
            ("msa_rows", "3"),
        ):
            with self.subTest(column=k), self.assertRaises(ValueError):
                analyze.validated([{**runs[0], k: value}, *runs[1:]], scores)
