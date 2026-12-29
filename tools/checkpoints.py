#!/usr/bin/env python3
"""Install a verified public checkpoint in an external directory. Never unpickle on the host."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

MODELS = {
    "mol1": (
        "mol-1-base.pt",
        "d5b83a86884aa6870565b1a249e8f13c232dfc6dfa311089ab0c7868212b6bd6",
        "https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt",
    ),
    "opendde_v2": (
        "opendde_v2.pt",
        "7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492",
        "https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2.pt",
    ),
    "protenix2": (
        "protenix-v2.pt",
        "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599",
        None,
    ),
}


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(model, file):
    if digest(file) != MODELS[model][1]:
        raise ValueError(
            f"Unexpected SHA-256 for {model}. Use the exact checkpoint listed in docs/weights.md."
        )


def install(model, directory, source, download):
    name, _, url = MODELS[model]
    dest = directory / name
    if dest.exists():
        verify(model, dest)
        return dest
    if not source and (not download or not url):
        raise ValueError("Provide --source with a checkpoint you are authorized to use")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        partial = Path(temp) / name
        with (
            source.open("rb") if source else urllib.request.urlopen(url, timeout=120) as src,
            partial.open("xb") as out,
        ):
            shutil.copyfileobj(src, out, 1 << 20)
        verify(model, partial)
        partial.chmod(0o400)
        os.link(partial, dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--dest", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path)
    group.add_argument(
        "--download",
        action="store_true",
        help="Download from the author after reviewing the model terms",
    )
    group.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Keep model files outside the repository")
    if args.verify_only:
        verify(args.model, dest / MODELS[args.model][0])
    else:
        install(args.model, dest, args.source, args.download)
    print(json.dumps({"model": args.model, "file": MODELS[args.model][0], "verified": True}))


if __name__ == "__main__":
    main()
