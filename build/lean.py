"""Filter optional development files and strip only verified copies of ELF objects."""

import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

SITE = Path("usr/lib/python3.11/site-packages")
DEV = {"torch", "torch_npu"}
# These top-level distributions are used by plotting and interactive
# notebook frontends. The image provides only the non-interactive CLI.
# Keep the build environment intact and filter just its runtime copy.
FRONTENDS = frozenset(
    """
    matplotlib mpl_toolkits contourpy cycler fonttools kiwisolver pyparsing
    ipdb ipython ipython_pygments_lexers ipywidgets jupyterlab_widgets
    widgetsnbextension matplotlib_inline traitlets comm jedi parso
    pexpect ptyprocess prompt_toolkit wcwidth stack_data pure_eval py3dmol
    """.split()
)


def frontend(name):
    # dist-info names in the locked environment use normalized names and
    # a dash before the version. Never filter by a path substring.
    key = name.lower()
    if key.endswith(".dist-info"):
        key = key.removesuffix(".dist-info").rsplit("-", 1)[0]
    return key.removesuffix(".py") in FRONTENDS


TEST_PKGS = {
    "scipy",
    "pandas",
    "sympy",
    "numpy",
    "sklearn",
    "networkx",
    "pdbeccdutils",
    "PIL",
    "mpmath",
    "joblib",
    "yaml",
    "dateutil",
    "jinja2",
    "pygments",
    "setuptools",
    "packaging",
}
DEBUG_PKGS = {
    "zstandard",
    "biotite",
    "scipy",
    "pandas",
    "numpy",
    "sklearn",
    "gemmi",
    "biotraj",
    "Bio",
    "PIL",
    "pydantic_core",
    "optree",
}


def removal(rel):
    if not rel.is_relative_to(SITE):
        return None
    parts = rel.relative_to(SITE).parts
    if not parts:
        return None
    pkg = parts[0]
    if rel.name.lower().startswith(
        ("license", "notice", "copying", "authors", "copyright")
    ):
        return None
    if pkg in TEST_PKGS and "tests" in parts[1:-1]:
        return "dependency_tests"
    if pkg in DEV and len(parts) > 2:
        if parts[1] == "include" and rel.suffix in (
            ".h",
            ".hpp",
            ".inl",
            ".cuh",
            ".hxx",
            ".inc",
            ".hh",
        ):
            return "headers"
        if parts[1:3] == ("share", "cmake") and rel.suffix == ".cmake":
            return "cmake"
        if parts[1] == "bin" and rel.name in ("protoc", "protoc-3.13.0.0"):
            return "compiler"
    return None


def exclude(source, patterns):
    def skip(directory, names):
        drop = patterns(directory, names)
        if Path(directory) == source:
            drop.update(name for name in names if frontend(name))
        for name in names:
            file = Path(directory) / name
            if (
                removal(SITE / file.relative_to(source))
                and not file.is_symlink()
                and file.is_file()
            ):
                drop.add(name)
        return drop

    return skip


def allocated_sections(file):
    # On this platform shared objects have 64-bit, little-endian ELF headers.
    # Compare the loaded section names, flags, addresses, sizes and bytes.
    with file.open("rb") as stream:
        header = stream.read(64)
        if header[:6] != b"\x7fELF\x02\x01":
            return None
        offset = struct.unpack_from("<Q", header, 40)[0]
        width, count, names = struct.unpack_from("<HHH", header, 58)
        if not (width == 64 and count > 0 and names < count):
            return None
        stream.seek(offset)
        rows = [struct.unpack("<IIQQQQIIQQ", stream.read(width)) for _ in range(count)]
        stream.seek(rows[names][4])
        table = stream.read(rows[names][5])
        sections = []
        for spot, kind, flags, addr, pos, n, _, _, align, _ in rows:
            if flags & 2:
                stream.seek(pos)
                value = hashlib.sha256(stream.read(n)).digest() if kind != 8 else b""
                sections.append(
                    (
                        table[spot:].split(b"\0", 1)[0],
                        kind,
                        flags,
                        addr,
                        n,
                        align,
                        value,
                    )
                )
        return sections or None


def strip_debug(dst):
    # Only remove debug sections in copies of ordinary dependency extensions.
    with tempfile.TemporaryDirectory(dir=dst.parent) as area:
        for i, f in enumerate((dst / SITE).rglob("*.so")):
            if (
                f.is_symlink()
                or f.stat().st_size < 400000
                or f.relative_to(dst / SITE).parts[0] not in DEBUG_PKGS
            ):
                continue
            trial = Path(area) / str(i)
            subprocess.run(
                ["strip", "--strip-debug", "-o", str(trial), str(f)], check=True
            )
            diff = f.stat().st_size - trial.stat().st_size
            if diff < 16384:
                continue
            sections = allocated_sections(f)
            if sections and sections == allocated_sections(trial):
                shutil.copystat(f, trial)
                os.replace(trial, f)
