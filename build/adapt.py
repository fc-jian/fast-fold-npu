"""Apply checked device, inference hook and startup edits to fresh framework copies."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def defer_imports(replace, package):
    # Protein inputs don't build a ligand tree. Retain the original library
    # for requests that actually enter either tree-building branch.
    feature = package + "/data/core/featurizer.py"
    replace(
        feature,
        "from sklearn.neighbors import KDTree\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from sklearn.neighbors import KDTree\n",
    )
    replace(feature, "tuple[KDTree, list[int]]", 'tuple["KDTree", list[int]]')
    replace(
        feature,
        '                kdtree = KDTree(ref_pos[atom_ids], metric="euclidean")',
        "                from sklearn.neighbors import KDTree\n"
        '                kdtree = KDTree(ref_pos[atom_ids], metric="euclidean")',
    )
    replace(
        feature,
        "        kdtree = KDTree(atom_array.coord)",
        "        from sklearn.neighbors import KDTree\n        kdtree = KDTree(atom_array.coord)",
    )
    layers = package + "/model/triangular/layers.py"
    replace(layers, "from scipy.stats import truncnorm\n", "")
    replace(
        layers,
        "    std = math.sqrt(scale) / truncnorm.std(",
        "    from scipy.stats import truncnorm\n    std = math.sqrt(scale) / truncnorm.std(",
    )


def adapt(repo: Path, dest: Path):
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    for base, pkg in (
        ("Mol-1", "mol"),
        ("OpenDDE-2.0.0", "runner"),
        ("OpenDDE-2.0.0", "opendde"),
    ):
        shutil.copytree(
            repo / base / pkg,
            dest / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    edits = {}

    def replace(rel, old, new):
        path = dest / rel
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise RuntimeError(f"Source drift at {rel} {old!r}")
        path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
        edits.setdefault(rel, []).append([old, new])

    # Move existing fp32 islands to NPU autocast rather than enabling bf16 globally.
    for path in sorted(dest.rglob("*.py")):
        rel = path.relative_to(dest).as_posix()
        text = path.read_text(encoding="utf-8")
        for old in [
            'torch.amp.autocast("cuda", enabled=False)',
            'torch.autocast(device_type="cuda", enabled=False)',
        ]:
            if old in text:
                new = old.replace('"cuda"', '"npu"')
                text = text.replace(old, new)
                path.write_text(text, encoding="utf-8", newline="\n")
                edits.setdefault(rel, []).append([old, new])

    mol = "mol/runner/inference.py"
    for package in ("mol", "opendde"):
        defer_imports(replace, package)
        # Counts are nonnegative. Masked assignment calls a dynamic nonzero on Ascend.
        replace(
            package + "/utils/scatter_utils.py",
            "count[count < 1] = 1",
            "count.clamp_min_(1)",
        )
    replace(
        mol,
        "    cuda_ready = torch.cuda.device_count() > 0",
        '    if requested == "npu":\n        return torch.device(f"npu:{local_rank}")\n'
        "    cuda_ready = torch.cuda.device_count() > 0",
    )
    replace(
        mol,
        'torch.autocast(device_type="cuda", dtype=eval_precision)\n            if torch.cuda.is_available()',
        'torch.autocast(device_type="npu", dtype=eval_precision)\n'
        '            if self.device.type == "npu" and eval_precision != torch.float32',
    )
    replace(
        "opendde/config/schema.py",
        'InferenceDevice = Literal["auto", "cpu", "cuda", "mps"]',
        'InferenceDevice = Literal["auto", "cpu", "cuda", "mps", "npu"]',
    )
    replace(
        "opendde/config/schema.py",
        "INFERENCE_DEVICE_CHOICES: tuple[InferenceDevice, ...] = (\n",
        'INFERENCE_DEVICE_CHOICES: tuple[InferenceDevice, ...] = (\n    "npu",\n',
    )
    replace(
        "opendde/utils/environment.py",
        '    if requested_device == "auto":',
        '    if requested_device == "npu":\n        return torch.device(f"npu:{local_rank}")\n'
        '    if requested_device == "auto":',
    )
    replace(
        "runner/inference.py",
        'self.device.type in {"cuda", "mps"} and self.configs.dtype == "bf16"',
        'self.device.type in {"cuda", "mps", "npu"} and self.configs.dtype == "bf16"',
    )
    replace(
        "runner/inference.py",
        "self.model = OpenDDE(self.configs).to(self.device)",
        "self.model = (self._ff_create(OpenDDE) if hasattr(self, '_ff_create') "
        "else OpenDDE(self.configs).to(self.device))",
    )
    replace(
        "opendde/model/opendde.py",
        "        return s_inputs, s, z\n\n    def run_sample_diffusion_stage(",
        "            stop = getattr(self, '_ff_stop', None)\n"
        "            if stop is not None and stop(cycle_no + 1, z, input_feature_dict['asym_id']):\n"
        "                break\n\n        return s_inputs, s, z\n\n    def run_sample_diffusion_stage(",
    )
    for key in edits:
        path = dest / key
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        lines.insert(
            1 if lines[0].startswith("#!") else 0,
            "# Modified by Fast Fold NPU. See device_edits.json for this file's edits.\n",
        )
        path.write_text("".join(lines), encoding="utf-8", newline="\n")
    receipt = {
        k: {"changes": v, "sha256": hashlib.sha256((dest / k).read_bytes()).hexdigest()}
        for k, v in edits.items()
    }
    (dest / "device_edits.json").write_text(json.dumps(receipt, indent=2))
    print(f"Adapted {len(edits)} files at {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    adapt(args.repo, args.dest)
