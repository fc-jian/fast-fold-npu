"""Group pure-Python bytecode so a read-only SIF needs fewer FUSE lookups.

Use only the index built in this image. Retain paths and loaders for resources,
source lookups, extension modules and packages not in the index.
"""

from importlib import machinery, util
import marshal
import mmap
from pathlib import Path
import sys


class IndexedSource(machinery.SourceFileLoader):
    def get_code(self, fullname):
        if self.name != fullname:
            raise ImportError(fullname)
        chunk = self.archive[self.offset : self.end]
        return marshal.loads(chunk)


class Finder:
    def __init__(self, directory, dependencies, framework, eager=False):
        with (directory / "modules.idx").open("rb") as f:
            magic, self.index = marshal.load(f)
        if dependencies and eager:
            with (directory / "eager.idx").open("rb") as f:
                self.index.update(marshal.load(f))
        # Keep the two runner packages isolated. The alternate runner lives
        # on a higher priority path and has ordinary checked source imports.
        self.index = {
            name: item
            for name, item in self.index.items()
            if (framework if item[1].startswith("/opt/ff/framework/") else dependencies)
        }
        if util.MAGIC_NUMBER != magic:
            raise RuntimeError("Bytecode version mismatch")
        with (directory / "modules.bin").open("rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def find_spec(self, fullname, path=None, target=None):
        item = self.index.get(fullname)
        if item is None or item[0] not in (sys.path if path is None else path):
            return None
        parent, source, start, end = item
        loader = IndexedSource(fullname, source)
        loader.archive, loader.offset, loader.end = self.data, start, end
        return util.spec_from_file_location(fullname, source, loader=loader)


def install(*, dependencies, framework, eager=False):
    if dependencies or framework:
        finder = Finder(Path("/opt/ff"), dependencies, framework, eager)
        sys.meta_path.insert(sys.meta_path.index(machinery.PathFinder), finder)


def build(root, *, slim=False, eager=False):
    app = root / "opt/ff"
    index = {}
    overrides = {}
    if eager:
        from eager import SOURCES, eager_code
    with (app / "modules.bin").open("xb") as stream:
        # Cover the largest cold-import families, leaving optional code
        # and extension modules to the ordinary file loader.
        hot = {
            "torch",
            "torch_npu",
            "numpy",
            "scipy",
            "sympy",
            "sklearn",
            "pandas",
            "networkx",
            "biotite",
            "Bio",
            "matplotlib",
            "mpmath",
            "rdkit",
            "PIL",
            "pydantic",
            "jinja2",
            "joblib",
        }
        # These optional families remain available as ordinary source. Avoid
        # duplicating them in the bytecode cache used during eager inference.
        cold = (
            "Bio.Align",
            "Bio.Blast",
            "Bio.Graphics",
            "Bio.Phylo",
            "Bio.Restriction",
            "Bio.SearchIO",
            "Bio.SeqIO",
            "matplotlib.axes",
            "matplotlib.backends",
            "numpy.distutils",
            "pydantic.v1",
            "rdkit.Contrib",
            "rdkit.sping",
            "scipy.io",
            "scipy.signal",
            "sklearn.cluster",
            "sklearn.datasets",
            "sklearn.ensemble",
            "sympy.combinatorics",
            "sympy.parsing",
            "sympy.physics",
            "sympy.stats",
            "torch.testing",
            "torch.utils.hipify",
            "torch._inductor.fx_passes.serialized_patterns",
            "torch_npu._inductor",
            "torch_npu.dynamo",
            "torch_npu.testing",
        )
        prefixes = tuple(name + "." for name in cold)
        site = root / "usr/lib/python3.11/site-packages"
        bases = [app / "framework", site]
        for base in bases:
            for path in sorted(base.rglob("*.py")):
                rel = path.relative_to(base).with_suffix("")
                if rel.name == "__init__":
                    rel = rel.parent
                if not rel.parts or any(not p.isidentifier() for p in rel.parts):
                    continue
                if (
                    slim
                    and base == site
                    and (
                        rel.parts[0] not in hot
                        or set(rel.parts) & {"tests", "test", "benchmarks", "examples"}
                    )
                ):
                    continue
                key = ".".join(rel.parts)
                if slim and base == site and (key in cold or key.startswith(prefixes)):
                    continue
                if key in index or rel.parts[0] in {
                    "__pycache__",
                    "distutils",
                    "setuptools",
                    "pkg_resources",
                }:
                    continue
                if any(
                    path.with_suffix(ext).exists()
                    for ext in machinery.EXTENSION_SUFFIXES
                ):
                    continue
                if (
                    path.parent.name == "templates"
                    and "torchnpugen" in path.parts
                    and path.name in ("custom_ops.py", "npu_testing_utils.py")
                ):
                    continue
                source = "/" + str(path.relative_to(root))
                directory = "/" + str((base / rel.parent).relative_to(root))
                code = compile(path.read_bytes(), source, "exec", dont_inherit=True)
                start = stream.tell()
                marshal.dump(code, stream)
                index[key] = directory, source, start, stream.tell()
                if eager and key in SOURCES:
                    alt = eager_code(key, path.read_bytes(), source)
                    start = stream.tell()
                    marshal.dump(alt, stream)
                    overrides[key] = directory, source, start, stream.tell()
    if eager:
        if overrides.keys() != SOURCES.keys():
            raise ValueError("Incomplete eager import index")
        with (app / "eager.idx").open("xb") as f:
            marshal.dump(overrides, f)
    with (app / "modules.idx").open("xb") as f:
        marshal.dump((util.MAGIC_NUMBER, index), f)
    print("Indexed", len(index), "pure Python modules", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--slim", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    build(args.root, slim=args.slim, eager=args.eager)
