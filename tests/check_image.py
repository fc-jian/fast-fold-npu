"""Run the public input examples on one allocated NPU and compare A3M variants."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
RELEASE = json.loads((ROOT / "release.json").read_bytes())


def variants(out):
    source = EXAMPLES / "complex.json"
    msa = EXAMPLES / "query.a3m"
    yield "complex", source
    compressed = out / "external query.a3m.gz"
    compressed.write_bytes(gzip.compress(msa.read_bytes(), mtime=0))
    for name, field, value in (
        ("absolute", "unpairedMsaPath", str(msa.resolve())),
        ("gzip", "unpairedMsaPath", str(compressed.resolve())),
        ("inline", "unpairedMsa", msa.read_text(encoding="utf-8")),
    ):
        example = json.loads(source.read_bytes())
        protein = example["sequences"][0]["proteinChain"]
        del protein["unpairedMsaPath"]
        protein[field] = value
        dest = out / f"{name}.json"
        dest.write_text(json.dumps(example), encoding="utf-8")
        yield name, dest


def check(ok, label):
    if not ok:
        raise ValueError(f"Failed image check for {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RELEASE["models"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    parser.add_argument(
        "--mmcif-dir", type=Path, help="Include template test using local 1ubq.cif"
    )
    parser.add_argument(
        "--full", action="store_true", help="Test the full 1 x 5 benchmark budget"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    plan = RELEASE["benchmark"]
    passes = plan["passes"][args.model] if args.full else 1
    steps, samples = (plan["steps"], plan["samples"]) if args.full else (4, 1)
    jobs = dict(variants(args.out))
    alignments = set(jobs)
    for name in ("linked", "modified"):
        jobs[name] = EXAMPLES / f"{name}.json"
    if args.mmcif_dir:
        jobs["template"] = EXAMPLES / "template.json"
    digests = set()
    predictions = set()
    query = sha256((EXAMPLES / "query.a3m").read_bytes()).hexdigest()
    for name, request in jobs.items():
        work = args.out / name
        cli = [
            sys.executable,
            "-B",
            str(ROOT / "tools/ffn.py"),
            "run",
            "--model",
            args.model,
            "--input",
            str(request),
            "--out",
            str(work),
            "--min-cycle",
            str(passes),
            "--max-cycle",
            str(passes),
            "--steps",
            str(steps),
            "--seeds",
            str(plan["seed"]),
            "--samples",
            str(samples),
            "--batch",
            str(samples),
        ]
        if name == "template":
            cli += ["--mmcif-dir", str(args.mmcif_dir)]
        with (args.out / f"{name}.log").open("xb") as log:
            subprocess.run(cli, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((work / "result.json").read_bytes())
        launch = json.loads((work / "launch.json").read_bytes())
        digests.add(launch["image_sha256"])
        (phase,) = result["route"]["phases"]
        check(result["target"]["native_test"] == "passed" and result["isolated"], name)
        check(
            phase["passes"] == passes and phase["calls"] == phase["steps"] == steps,
            name,
        )
        check(phase["samples"] == samples and phase["seed"] == plan["seed"], name)
        candidates = sorted(result["candidates"], key=lambda r: r["sample"])
        check([c["sample"] for c in candidates] == list(range(samples)), name)
        check(all(c["atoms"] == result["input_atoms"] for c in candidates), name)
        counts = (result["tokens"], result["input_atoms"], result["input_msa_rows"])
        if name in alignments:
            check(
                counts == (124, 970, 3) and result["msa"]["A"]["unpairedMsa"] == query,
                name,
            )
            predictions.add(
                tuple((c["sha256"], c["ranking_score"]) for c in candidates)
            )
        elif name == "linked":
            check(counts == (64, 331, 3), name)
            for chain in ("A", "B"):
                check("pairedMsa" in result["msa"][chain], name)
            check("unpairedMsa" in result["msa"]["C"], name)
        elif name == "modified":
            check(counts[:2] == (88, 609), name)
        else:
            check(result["template_masks"]["template_atom_mask"] > 0, name)
        print("PASS", args.model, name, *counts, samples, flush=True)
    check(len(predictions) == 1, "aligned candidate hashes and scores")
    check(len(digests) == 1, "unchanged image")
    print(
        "PASS", len(jobs), "requests", samples * len(jobs), "candidates", digests.pop()
    )


if __name__ == "__main__":
    main()
