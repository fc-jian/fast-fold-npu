#!/usr/bin/env python3
"""Fetch pinned public sources and CCD into a NEW external staging directory."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
KALIGN = {
    "kalign_3.3.5-1_arm64.deb": "14b38aeb135bf898ac3f74926ee1d0a4568af533881f6bfc9be6cc7efb044641",
    "kalign_3.3.5.orig.tar.gz": "75f3a127d2a9eef1eafd931fb0785736eb3f82826be506e7edd00daf1ba26212",
    "kalign_3.3.5-1.debian.tar.xz": "7bd9408e8f9f4607a2bf90f32ab9e369c23d68faae90d39de78b365b9d94cc74",
    "kalign_3.3.5-1.dsc": "6fddcf3d4767157fcc103ee81a5c70dec1c31d8f220702f9c1d656b014b50301",
}
FILES = {
    **{
        n: ("https://deb.debian.org/debian/pool/main/k/kalign/" + n, h)
        for n, h in KALIGN.items()
    },
    "mol1.tar.gz": (
        "https://codeload.github.com/molence/Mol-1/tar.gz/e6e64866ee89640a91cef7ee777a85f1d8be03bb",
        "0dc6f0e4bb2f41406ae4702f4a544fa95efa720eaf1bb07e1b968b6cd4fc1c4c",
    ),
    "opendde-2.0.0-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/bc/e7/38cabfd839e73d1dd6bc5dfd9bb251956e1397845c523e29421c7b16ad6c/opendde-2.0.0-py3-none-any.whl",
        "35fe1aef16862c7a206d51a159c43598692812d11e0680c9c602524a1ff9a1c4",
    ),
    "protenix-2.0.0-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/a1/df/0f23f78428d4a5baaa6239ac1504994ee068b39a9facaff97f50cff547b7/protenix-2.0.0-py3-none-any.whl",
        "be4584dda688e0518ce12909d8d51d0a0868e7daa2bbb95cbac17440c0ac309f",
    ),
    "common.tar.gz": (
        "https://mol-1-release.oss-cn-shanghai.aliyuncs.com/common.tar.gz",
        "f6f953dac716bf89b46799738c85f5e0d4626e0cc905bb805a161671fd5cf898",
    ),
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")


def copy(source, directory, name):
    dest = directory / name
    if not dest.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Unsafe archive member")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source, dest.open("xb") as out:
        shutil.copyfileobj(source, out, 1 << 20)


def prepare(dest, archives, download):
    dest.mkdir(parents=True)
    assets = {
        n: h
        for h, n in (
            line.split() for line in (HERE / "assets.sha256").read_text().splitlines()
        )
    }
    for name, (url, digest) in FILES.items():
        path = archives / name
        if download:
            with urllib.request.urlopen(url, timeout=180) as source:
                copy(source, archives, name)
        verify(path, digest)
        print("Verified", name)
        if name in KALIGN:
            copy(path.open("rb"), dest / "kalign", name)
        elif name.endswith(".whl"):
            package = name.split("-")[0]
            target = {"opendde": "OpenDDE-2.0.0", "protenix": "Protenix-2.0.0"}[package]
            with zipfile.ZipFile(path) as wheel:
                for item in wheel.infolist():
                    if item.is_dir() or item.filename.split("/")[0] not in {
                        package,
                        "runner",
                        "configs",
                        package + "-2.0.0.dist-info",
                    }:
                        continue
                    copy(wheel.open(item), dest / "repo" / target, item.filename)
        else:
            with tarfile.open(path, "r:gz") as archive:
                for item in archive:
                    if not item.isfile():
                        continue
                    if name == "common.tar.gz":
                        if item.name in assets:
                            copy(archive.extractfile(item), dest / "assets", item.name)
                    else:
                        rel = item.name.split("/", 1)[-1]
                        if rel.startswith("mol/") or rel in {
                            "LICENSE",
                            "THIRD_PARTY_NOTICES.md",
                        }:
                            copy(archive.extractfile(item), dest / "repo/Mol-1", rel)
    for name, digest in assets.items():
        verify(dest / "assets" / name, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    parser.add_argument(
        "--offline",
        type=Path,
        help="Directory containing the pinned source and binary archives",
    )
    args = parser.parse_args()
    if args.staging.resolve().is_relative_to(HERE.parent):
        parser.error("Keep the staging directory outside the checkout")
    with tempfile.TemporaryDirectory() as temp:
        prepare(
            args.staging.resolve(), args.offline or Path(temp), args.offline is None
        )
