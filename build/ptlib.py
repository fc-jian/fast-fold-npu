"""Prepare an isolated copy of the official Protenix 2.0.0 wheel for inference."""
import os
from pathlib import Path
import shutil
import sys


def adapt(source: Path, target: Path):
    target.mkdir()
    for package in ("configs", "runner", "protenix", "protenix-2.0.0.dist-info"):
        shutil.copytree(source/package, target/package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "direct_url.json"))
    for p in sorted(target.rglob("*.py")):
        s = p.read_text(encoding="utf8")
        t = s.replace('torch.autocast(device_type="cuda", enabled=False)',
                      'torch.autocast(device_type="npu", enabled=False)')
        t = t.replace('torch.amp.autocast("cuda", enabled=False)', 'torch.amp.autocast("npu", enabled=False)')
        if p == target / "runner/inference.py":
            a, b = t.index("    def init_env("), t.index("    def init_basics(")
            t = t[:a] + '    def init_env(self):\n        self.device = torch.device("npu:0")\n\n' + t[b:]
            t = t.replace('device_type="cuda", dtype=eval_precision', 'device_type="npu", dtype=eval_precision')
            t = t.replace('if torch.cuda.is_available()', 'if self.device.type == "npu"')
            t = t.replace('torch.cuda.empty_cache()', 'torch.npu.empty_cache()')
            t = t.replace('map_location=self.device, weights_only=False', 'map_location="cpu", weights_only=False')
            assert 'device_type="npu", dtype=eval_precision' in t
        if t != s:
            p.write_text("# Modified for Fast Fold NPU inference (NPU device and precision contexts).\n" + t,
                         encoding="utf8", newline="\n")


if __name__ == "__main__":
    adapt(Path(sys.argv[1]), Path(sys.argv[2]))
