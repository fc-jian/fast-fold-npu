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
        chunk = self.archive[self.offset:self.end]
        return marshal.loads(chunk)


class Finder:
    def __init__(self, directory):
        with (directory/"modules.idx").open("rb") as f:
            magic, self.index = marshal.load(f)
        if util.MAGIC_NUMBER != magic:
            raise RuntimeError("Bytecode version mismatch")
        with (directory/"modules.bin").open("rb") as f:
            self.data = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)

    def find_spec(self, fullname, path=None, target=None):
        item = self.index.get(fullname)
        if item is None or item[0] not in (sys.path if path is None else path):
            return None
        parent, source, start, end = item
        loader = IndexedSource(fullname,source)
        loader.archive,loader.offset,loader.end = self.data,start,end
        return util.spec_from_file_location(fullname,source,loader=loader)


def install():
    sys.meta_path.insert(sys.meta_path.index(machinery.PathFinder),Finder(Path("/opt/ff")))


def build(root, *, slim=False):
    app = root/"opt/ff"
    index = {}
    with (app/"modules.bin").open("xb") as stream:
        # The slim SIF stores only framework bytecode in the index.
        bases = [app/"framework"]
        if not slim:
            bases.insert(0, root/"usr/lib/python3.11/site-packages")
        for base in bases:
            for path in sorted(base.rglob("*.py")):
                rel = path.relative_to(base).with_suffix("")
                if rel.name == "__init__":
                    rel = rel.parent
                if not rel.parts or any(not p.isidentifier() for p in rel.parts):
                    continue
                key = ".".join(rel.parts)
                if key in index or rel.parts[0] in {"__pycache__","distutils","setuptools","pkg_resources"}:
                    continue
                if any(path.with_suffix(ext).exists() for ext in machinery.EXTENSION_SUFFIXES):
                    continue
                if (path.parent.name=="templates" and "torchnpugen" in path.parts and
                        path.name in ("custom_ops.py","npu_testing_utils.py")):
                    continue
                source = "/"+str(path.relative_to(root))
                directory = "/"+str((base/rel.parent).relative_to(root))
                code = compile(path.read_bytes(),source,"exec",dont_inherit=True)
                start = stream.tell()
                marshal.dump(code,stream)
                index[key] = directory,source,start,stream.tell()
    with (app/"modules.idx").open("xb") as f:
        marshal.dump((util.MAGIC_NUMBER,index),f)
    print("Indexed",len(index),"pure Python modules",flush=True)


if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--slim", action="store_true")
    args = parser.parse_args()
    build(args.root, slim=args.slim)
