"""Rescore one frozen, cropped protein complex with predeclared partner chains."""

import argparse
import csv
from collections import defaultdict
from hashlib import file_digest
from importlib.metadata import version
from itertools import permutations, product
import json
import math
from pathlib import Path
import tempfile

from Bio.PDB import MMCIFParser, MMCIFIO
from Bio.SeqUtils import seq1
import DockQ.DockQ as dq
import numpy as np


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def merge(model, ids, new_id):
    """Keep the sequence synchronized with the joined residues, including segment breaks."""
    require(ids and len(set(ids)) == len(ids), "Missing or repeated partner chain")
    sequence = "".join(model[k].sequence for k in ids)
    count = sum(len(model[k]) for k in ids)
    first = model[ids[0]]
    for key in ids[1:]:
        other = model[key]
        for residue in list(other):
            other.detach_child(residue.id)
            residue.id = (key, residue.id[1], residue.id[2])
            first.add(residue)
        model.detach_child(key)
    first.id = new_id
    first.sequence = sequence
    require(
        len(first) == count == len(sequence), "Residue and sequence lengths disagree"
    )


def partners(model, ab, ag):
    merge(model, ab, "__AB__")
    merge(model, ag, "__AG__")
    require({ch.id for ch in model} == {"__AB__", "__AG__"}, "Unexpected extra chain")
    return model


def orders(case):
    ag = case["antigen_chains"]
    groups = defaultdict(list)
    for name in ag:
        groups[case["chains"][name]["sequence"]].append(name)
    for choices in product(*(permutations(group) for group in groups.values())):
        mapping = {
            k: v
            for keys, values in zip(groups.values(), choices)
            for k, v in zip(keys, values)
        }
        yield [mapping[k] for k in ag]


def evaluate(predicted, reference, case):
    require(version("DockQ") == "2.1.3", "Use DockQ 2.1.3")
    best = -1.0
    count = 0
    for count, order in enumerate(orders(case), 1):
        for method in vars(dq).values():
            if hasattr(method, "cache_clear"):
                method.cache_clear()
        model, native = dq.load_PDB(str(predicted)), dq.load_PDB(str(reference))
        model.id, native.id = f"pred-{count}", f"native-{count}"
        for structure in (model, native):
            require(
                {x.id for x in structure} == set(case["chains"]),
                "Wrong native chain labels",
            )
        partners(model, case["antibody_chains"], order)
        partners(native, case["antibody_chains"], case["antigen_chains"])
        scores, _ = dq.run_on_all_native_interfaces(
            model, native, chain_map={"__AB__": "__AB__", "__AG__": "__AG__"}
        )
        require(len(scores) == 1, "Expected exactly one merged interface")
        value = float(next(iter(scores.values()))["DockQ"])
        require(0 <= value <= 1, "Invalid interface score")
        best = max(best, value)
    require(count > 0, "No valid mapping")
    return dict(dockq=best, mappings=count)


def score_one(case, reference, work, row):
    model = MMCIFParser(QUIET=True).get_structure("pred", str(work / row["cif"]))
    remap = case["chain_map"]
    require(
        len(model) == 1 and {ch.id for ch in model[0]} == set(remap),
        "Prediction chain mismatch",
    )
    require(len(set(remap.values())) == len(remap), "Ambiguous chain map")
    for ch in list(model[0]):
        native = remap[ch.id]
        seq = "".join(seq1(r.resname, custom_map={"UNK": "X"}) for r in ch if "CA" in r)
        require(
            seq == case["chains"][native]["sequence"], "Prediction sequence mismatch"
        )
        ch.id = "tmp_" + native
    for ch in list(model[0]):
        ch.id = ch.id[4:]
    atoms = list(model.get_atoms())
    require(sum(a.name == "CA" for a in atoms) == case["tokens"], "CA count mismatch")
    require(
        np.isfinite([a.coord for a in atoms]).all()
        and np.isfinite([a.bfactor for a in atoms]).all(),
        "Nonfinite prediction",
    )
    with tempfile.TemporaryDirectory() as directory:
        mapped = Path(directory) / "mapped.cif"
        io = MMCIFIO()
        io.set_structure(model)
        io.save(str(mapped))
        return dict(
            seed=row["seed"],
            sample=row["sample"],
            ranking_score=row["ranking_score"],
            **evaluate(mapped, reference, case),
        )


def candidates(work, cuda):
    """Accept an original single-seed CUDA output or an NPU result directory."""
    expected = {(101, i) for i in range(5)}
    if cuda:
        with (work / "fold_ranking_scores.csv").open(newline="") as f:
            rows = [
                dict(
                    seed=int(r["seed"]),
                    sample=int(r["sample"]),
                    ranking_score=float(r["ranking_score"]),
                    cif=f"fold_sample{int(r['sample'])}.cif",
                )
                for r in csv.DictReader(f)
            ]
    else:
        receipt = json.loads((work / "result.json").read_bytes())
        rows = receipt["candidates"]
        require(
            receipt["isolated"] and len(receipt["route"]["phases"]) == 1,
            "Use an isolated one-seed run",
        )
        (phase,) = receipt["route"]["phases"]
        require(
            phase["calls"] == phase["steps"] == 200 and phase["samples"] == 5,
            "Expected 200 steps with five samples",
        )
        model = receipt["args"]["model"]
        require(
            phase["passes"] == {"opendde_v2": 10, "protenix2": 10, "mol1": 20}[model],
            "Unexpected trunk pass count",
        )
    require(
        len(rows) == 5 and {(r["seed"], r["sample"]) for r in rows} == expected,
        "Expected seed 101 and samples 0 to 4",
    )
    paths = set()
    for r in rows:
        path = (work / r["cif"]).resolve(strict=True)
        require(
            path.is_relative_to(work.resolve()) and path not in paths,
            "Invalid candidate path",
        )
        paths.add(path)
        if not cuda:
            require(digest(path) == r["sha256"], "CIF checksum mismatch")
        require(math.isfinite(r["ranking_score"]), "Invalid ranking score")
    best = min(rows, key=lambda r: (-r["ranking_score"], r["sample"]))
    if not cuda:
        require(best == receipt["selected"], "Wrong top-1 selection")
    return sorted(rows, key=lambda r: r["sample"]), best["sample"]


def score(case, reference, work, cuda=False):
    require(
        digest(reference) == case["reference_sha256"], "Reference checksum mismatch"
    )
    ids = case["antibody_chains"] + case["antigen_chains"]
    require(
        len(ids) == len(set(ids))
        and set(ids) == set(case["chains"]) == set(case["chain_map"].values()),
        "Provide a complete disjoint chain partition",
    )
    require(
        sum(len(v["sequence"]) for v in case["chains"].values()) == case["tokens"],
        "Unexpected sequence length",
    )
    rows, selected = candidates(work, cuda)
    values = [score_one(case, reference, work, row) for row in rows]
    oracle = max(values, key=lambda v: v["dockq"])
    return dict(
        selected=selected,
        top1=values[selected]["dockq"],
        oracle=oracle["dockq"],
        oracle_sample=oracle["sample"],
        candidates=values,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "case", type=Path, help="External JSON with chain map and reference digest"
    )
    p.add_argument("reference", type=Path)
    p.add_argument(
        "work",
        type=Path,
        help="Directory containing result.json or the original CUDA outputs",
    )
    p.add_argument(
        "--cuda", action="store_true", help="Use a verified original seed-101 CUDA run"
    )
    args = p.parse_args()
    data = score(
        json.loads(args.case.read_bytes()), args.reference, args.work, args.cuda
    )
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
