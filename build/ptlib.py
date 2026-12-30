"""Prepare an isolated copy of the official Protenix 2.0.0 wheel for inference."""

from pathlib import Path
import shutil
import sys


from adapt import defer_imports


def adapt(source: Path, target: Path):
    target.mkdir()
    for package in ("configs", "runner", "protenix", "protenix-2.0.0.dist-info"):
        shutil.copytree(
            source / package,
            target / package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "direct_url.json"),
        )

    def replace(rel, old, new):
        path = target / rel
        text = path.read_text(encoding="utf8")
        if text.count(old) != 1:
            raise RuntimeError(f"Source drift at {rel} {old!r}")
        path.write_text(text.replace(old, new), encoding="utf8", newline="\n")

    # Avoid dynamic nonzero indices in the original mean reduction. Some
    # all-atom inputs and the uncached route use it inside graph capture.
    replace(
        "protenix/utils/scatter_utils.py",
        "    count[count < 1] = 1",
        "    # Modified by Fast Fold NPU for graph capture.\n    count.clamp_min_(1)",
    )
    defer_imports(replace, "protenix")
    for rel in ("data/core/featurizer.py", "model/triangular/layers.py"):
        p = target / "protenix" / rel
        p.write_text(
            "# Modified by Fast Fold NPU. Import KDTree and truncnorm on demand.\n"
            + p.read_text(encoding="utf8"),
            encoding="utf8",
            newline="\n",
        )
    for p in sorted(target.rglob("*.py")):
        s = p.read_text(encoding="utf8")
        t = s.replace(
            'torch.autocast(device_type="cuda", enabled=False)',
            'torch.autocast(device_type="npu", enabled=False)',
        )
        t = t.replace(
            'torch.amp.autocast("cuda", enabled=False)',
            'torch.amp.autocast("npu", enabled=False)',
        )
        if p == target / "runner/inference.py":
            a, b = t.index("    def init_env("), t.index("    def init_basics(")
            t = (
                t[:a]
                + '    def init_env(self):\n        self.device = torch.device("npu:0")\n\n'
                + t[b:]
            )
            t = t.replace(
                'device_type="cuda", dtype=eval_precision',
                'device_type="npu", dtype=eval_precision',
            )
            t = t.replace(
                "if torch.cuda.is_available()", 'if self.device.type == "npu"'
            )
            t = t.replace("torch.cuda.empty_cache()", "torch.npu.empty_cache()")
            t = t.replace(
                "map_location=self.device, weights_only=False",
                'map_location="cpu", weights_only=False',
            )
            assert 'device_type="npu", dtype=eval_precision' in t
        if t != s:
            p.write_text(
                "# Modified for Fast Fold NPU inference (NPU device and precision contexts).\n"
                + t,
                encoding="utf8",
                newline="\n",
            )


if __name__ == "__main__":
    adapt(Path(sys.argv[1]), Path(sys.argv[2]))
