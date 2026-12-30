"""Build a weight-free ARM64 filesystem from a dedicated build environment."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import io
from prepare import KALIGN, verify
import subprocess

from lean import exclude, strip_debug
from adapt import adapt
from ptlib import adapt as prepare_protenix

base = Path(os.environ["ROOT"])
src = Path(os.environ["SRC"])
root = Path(os.environ["OUT"]) / "rootfs"
root.mkdir()
for d in (
    "etc",
    "home",
    "tmp",
    "var/tmp",
    "dev",
    "proc",
    "sys",
    "usr/bin",
    "usr/sbin",
    "usr/lib64",
    "usr/lib",
    "usr/local/Ascend",
    "mmcif",
    "opt/ff",
    "models",
    "assets",
    "in",
    "out",
    "run",
    ".singularity.d/env",
):
    (root / d).mkdir(parents=True, exist_ok=True)
for name in ("bin", "sbin", "lib", "lib64"):
    (root / name).symlink_to("usr/" + name)
shutil.copy2("/lib/ld-linux-aarch64.so.1", root / "usr/lib")
for config in ("os-release", "nsswitch.conf"):
    shutil.copy2("/etc/" + config, root / "etc")
(root / "etc/passwd").write_text("root:x:0:0:root:/root:/bin/bash\n")
(root / "etc/group").write_text("root:x:0:\n")
for name in ("hosts", "resolv.conf", "ascend_install.info"):
    (root / "etc" / name).touch()
for cmd in (
    "bash sh env ls cat rm mkdir dirname basename date uname readlink realpath grep "
    "find cut tr sed awk sort head tail wc test id python3.11 python3 getconf nproc "
    "which sleep hostname df du stat expr printf"
).split():
    path = Path("/usr/bin") / cmd
    if path.exists():
        shutil.copy2(path, root / "usr/bin" / cmd)

for lib in ("lib", "lib64"):
    where = Path("/usr") / lib / "python3.11"
    shutil.copytree(
        where,
        root / "usr" / lib / "python3.11",
        ignore=shutil.ignore_patterns(
            "site-packages", "__pycache__", "test", "tests", "*.pyc"
        ),
    )
site = Path("lib/python3.11/site-packages")
source = Path(os.environ.get("FFN_ENV", base / "env")) / site
shutil.copytree(
    source,
    root / "usr" / site,
    symlinks=True,
    ignore=exclude(
        source,
        shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "*.pyi",
            "protenix*",
            "__editable__*",
            "pip",
            "pip-*.dist-info",
            "rdkit-stubs",
            "direct_url.json",
            "*.egg-link",
            "easy-install.pth",
        ),
    ),
)
strip_debug(root)
for package in ("biotraj", "ihm"):
    for lib in (root / "usr" / site / package).glob("*.so"):
        # Remove the build machine's DWARF source paths only in the staged copy.
        subprocess.run(["strip", "--strip-debug", lib], check=True)
        # A locally built wheel can also retain __FILE__ paths in CPython
        # assertion diagnostics. Shorten only complete NUL-terminated names.
        # Keep offsets stable for the dynamic loader and suffix references.
        data = lib.read_bytes()
        match = rb"(?<![ -~])/(?:home|data|tmp)/[ -~]{1,240}?/\.sysroot(?=/usr/include/python3\.11/cpython/\w+\.h\0)"
        clean = re.sub(match, lambda m: b"/" * len(m[0]), data)
        if clean != data:
            lib.write_bytes(clean)
# Include the unmodified Kalign CLI with its license and corresponding
# source (including Debian patches). Template matching spawns a subprocess.
kalign = base / "kalign"
docs = root / "usr/share/doc/kalign"
docs.mkdir(parents=True)
for name, h in KALIGN.items():
    verify(kalign / name, h)
    if name.endswith(".deb"):
        data = (kalign / name).read_bytes()
        offset = data.index(b"data.tar.xz") + 60
        with tarfile.open(fileobj=io.BytesIO(data[offset:]), mode="r:xz") as t:
            binary = t.extractfile("./usr/bin/kalign").read()
            if (
                hashlib.sha256(binary).hexdigest()
                != "d76e8f6f0b7de6c0200af26946e767db5d3afb94aa5c4cfa059f63e4a3c58827"
            ):
                raise ValueError("Unexpected Kalign executable")
            (root / "usr/bin/kalign").write_bytes(binary)
            (root / "usr/bin/kalign").chmod(0o755)
            (docs / "copyright").write_bytes(
                t.extractfile("./usr/share/doc/kalign/copyright").read()
            )
    else:
        shutil.copy2(kalign / name, docs / name)
        if name.endswith(".orig.tar.gz"):
            with tarfile.open(kalign / name) as t:
                (docs / "COPYING").write_bytes(
                    t.extractfile("kalign-3.3.5/COPYING").read()
                )
app = root / "opt/ff"
# This Torch build imports AMD's generated source mapping through the
# Inductor wrapper even on Ascend. Load it only in the HIP-specific branch.
# Keep this change local to the image's copy, after the source-version check.
hip = root / "usr" / site / "torch/_inductor/codegen/aoti_hipify_utils.py"
text = hip.read_text()
line = "from torch.utils.hipify.hipify_python import PYTORCH_MAP, PYTORCH_TRIE"
guard = "    if torch.version.hip is None and not force_hipify:\n        return source_codes\n"
assert text.count(line) == 1 and text.count(guard) == 1
hip.write_text(
    "# Modified by Fast Fold NPU to defer imports for the inactive HIP backend.\n"
    + text.replace(line + "\n", "").replace(guard, guard + "    " + line + "\n")
)
adapt(base / "repo", app / "framework")
prepare_protenix(base / "repo/Protenix-2.0.0", app / "ptlib")
# The OpenDDE distribution already supplies its versioned license.
shutil.copytree(
    src.parent / "licenses",
    app / "licenses",
    ignore=shutil.ignore_patterns("OpenDDE-v2.md"),
)
for name in (
    "run",
    "job_input",
    "fast",
    "policy",
    "pair",
    "denoise",
    "weights",
    "invariants",
    "expand",
    "diffusion_ops",
    "condition",
    "msa",
    "template",
    "reduction",
    "bytecache",
):
    shutil.copy2(src / (name + ".py"), app / (name + ".py"))
ops = Path(os.environ["FF_OPS"])
for name in ("native_ops.py", "ff_abi.py"):
    shutil.copy2(ops / "python" / name, app / name)
shutil.copy2(src.parent / "LICENSE", app / "licenses/MIT.txt")
if (ops / "LICENSE").read_bytes() != (src.parent / "LICENSE").read_bytes():
    shutil.copy2(ops / "LICENSE", app / "licenses/fast-fold-ascend-ops.txt")
shutil.copy2(root.parent / "libffpair.so", app / "libffpair.so")
shutil.copytree(
    root.parent / "protein", root / "assets", dirs_exist_ok=True, symlinks=True
)
# Keep the exact same fast path for standard proteins. Rich jobs see the full CCD.
(root / "full/common").mkdir(parents=True)
(root / "full/checkpoint").mkdir()
for key in ("mol-1-base.pt", "opendde_v2.pt", "protenix-v2.pt"):
    (root / "full/checkpoint" / key).symlink_to("../../models/" + key)
for line in (src.parent / "build/assets.sha256").read_text().splitlines():
    digest, name = line.split()
    shutil.copy2(base / "assets" / name, root / "full" / name)
    with (root / "full" / name).open("rb") as inp:
        if hashlib.file_digest(inp, "sha256").hexdigest() != digest:
            raise ValueError(name)
shutil.copy2(src.parent / "build/assets.sha256", root / "full/FILES.sha256")
shutil.copy2(base / "repo/Mol-1/LICENSE", app / "Mol-1.LICENSE")
shutil.copy2(base / "repo/Mol-1/THIRD_PARTY_NOTICES.md", app / "Mol-1.NOTICES.md")
shutil.copytree(
    base / "repo/OpenDDE-2.0.0/opendde-2.0.0.dist-info", app / "opendde-2.0.0.dist-info"
)
shutil.copy2(src / "runscript.sh", root / ".singularity.d/runscript")
(root / ".singularity.d/runscript").chmod(0o755)
(root / "singularity").symlink_to(".singularity.d/runscript")
(root / ".singularity.d/labels.json").write_text(
    json.dumps(
        {
            "org.label-schema.name": "fast-fold-npu",
            "org.label-schema.version": "0.6.0-dev3",
        }
    )
)


def needs(paths):
    libs = set()
    for i in range(0, len(paths), 128):
        out = subprocess.run(
            ["readelf", "-dW", *paths[i : i + 128]],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            env=dict(os.environ, LC_ALL="C"),
        )
        libs.update(re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", out.stdout))
    return libs


files = [f for f in root.rglob("*.so*") if f.is_file()] + list(
    (root / "usr/bin").iterdir()
)
# Include dependencies of host-bound CANN libraries, never package the driver.
for sub in ("cann-9.0.1/lib64", "driver/lib64/common", "driver/lib64/driver"):
    files.extend(
        p for p in (Path("/usr/local/Ascend") / sub).glob("*.so*") if p.is_file()
    )
pending = needs(files) | set(
    (
        "ld-linux-aarch64.so.1 libdl.so.2 libgomp.so.1 libnuma.so.1 libnss_files.so.2 "
        "libnss_dns.so.2 libpthread.so.0 libgcc_s.so.1 libstdc++.so.6 librt.so.1 "
        "libresolv.so.2 libatomic.so.1 libutil.so.1 libaio.so.1 libcrypto.so.3"
    ).split()
)
seen = set()
while pending:
    paths = []
    for lib in pending:
        if "/" in lib:
            continue
        p = Path("/usr/lib64") / lib
        if p.is_file():
            shutil.copy2(p, root / "usr/lib64" / lib)
            paths.append(p)
    seen |= pending
    pending = needs(paths) - seen
print("Packaged", len(list((root / "usr/lib64").iterdir())), "system libraries")
for p in root.rglob("*"):
    if p.is_symlink() and os.path.isabs(os.readlink(p)):
        raise RuntimeError(f"Unexpected absolute symlink {p}")
# Retain license files for packages that supply host binaries.
hostfiles = [
    Path("/usr") / f.relative_to(root / "usr")
    for folder in ("bin", "lib64", "lib")
    for f in (root / "usr" / folder).iterdir()
    if f.is_file()
]
license_root = root / "usr/share/licenses"
license_root.mkdir(parents=True)
for library in hostfiles:
    approved = subprocess.run(
        ["rpm", "-qf", "--qf", "%{NAME}", str(library)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if approved.returncode or not re.fullmatch(r"[a-zA-Z0-9.+_-]+", approved.stdout):
        continue
    directory = Path("/usr/share/licenses") / approved.stdout
    if directory.is_dir() and not (license_root / directory.name).exists():
        shutil.copytree(directory, license_root / directory.name)
print("ready", root)
