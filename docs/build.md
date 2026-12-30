# Build the ARM64 SIF

This branch builds the 0.6.0-dev3 development image. The [stable image on GHCR](registry.md) uses its own launcher and operator revision. Run these commands from the root of a recursive clone of this branch. The tested host uses **openEuler 24.03 LTS-SP1 on aarch64**, Python 3.11, CANN 9.0.1 and Apptainer 1.6.1. The image expects the host Ascend installation and driver under `/usr/local/Ascend`. The compiler target is `dav-2201`. Only `Ascend910_9382` was tested.

## Fetch the operator library

```bash
git submodule update --init --recursive
git submodule status
```

The build uses the pinned [fast-fold-ascend-ops](../third_party/fast-fold-ascend-ops) source tree. It compiles `libffpair.so` and copies the Python bindings into `/opt/ff`. Inference from the SIF needs no compiler or submodule on the host.

## Prepare the build host

Install the matching Python development headers and virtual environment tools, a C/C++ toolchain, binutils, RPM, `file`, OpenMP, the library dependencies of the Python packages, a CANN toolkit with `bisheng` and Apptainer with Zstandard SquashFS support. Use a clean build account or isolated ARM64 builder. The packer takes runtime files from the builder's `/usr` and copies packages from the dedicated virtual environment. Never point it at a personal Python environment. Keep models, credentials and job files elsewhere.

```bash
export WORK="$(mktemp -d)"
export STAGE="$WORK/staging"
export FFN_ENV="$STAGE/env"
python3.11 -B build/prepare.py "$STAGE"
python3.11 -m venv "$FFN_ENV"
"$FFN_ENV/bin/python" -m pip install -r build/requirements.txt
"$FFN_ENV/bin/python" -m pip check
```

Use a package index or local wheelhouse with the listed Linux ARM64 builds, including CPU PyTorch 2.7.1 and torch_npu 2.7.1.post4. Some packages need source builds. The [version list](../build/requirements.txt) records the tested Python environment. It does not lock system RPMs or the entire build toolchain.

[prepare.py](../build/prepare.py) verifies SHA-256 before unpacking Mol-1, OpenDDE 2.0.0, Protenix 2.0.0, a shared chemical component archive and the Kalign binary and source packages. For an air-gapped host, place the exact files listed in `FILES` in a separate directory and use `--offline "$ARCHIVES"` on the prepare command. The preparation and packaging directories must both be fresh. [assets.sha256](../build/assets.sha256) pins the common CCD, RDKit dictionary, cluster and template metadata. The full dictionary ships alongside the standard protein subset.

## Compile and pack

```bash
source /usr/local/Ascend/cann-9.0.1/set_env.sh
(umask 022 && bash build/pack.sh "$STAGE" "$WORK/package")
export FFN_IMAGE="$WORK/package/fast-fold-npu-0.6.0-dev3-aarch64-lean-zstd.sif"
(cd "$WORK/package" && sha256sum --check image.sha256)
python3 -B tools/ffn.py info
```

Use an isolated build directory for public runtime files. Before packing, the script sets the staged directories and executables to mode `0755` and other regular files to `0644`. It leaves symlinks, the build environment and external files untouched.

The build compiles the Ascend C kernels, indexes the CCD, adapts the three frameworks under a separate root filesystem and packs a relative `rootfs` directory. A fresh build can have a different SHA-256 because of compiler, filesystem and SIF metadata differences. Use the digest from your own build and record the software inventory alongside it. The `image` section in [release.json](../release.json) identifies the verified build. Its `benchmark` section records the exact timed SIF separately.

In an allocation with one NPU, [install a checkpoint](weights.md), set `FFN_WEIGHTS` and run the target check and an all-atom example.

```bash
python3 -B tools/ffn.py target --model opendde_v2
python3 -B tools/ffn.py run --model opendde_v2 --input examples/linked.json --out "$WORK/linked"
```

Confirm the native device test passed and check each candidate's chains, atom count and digest. Repeat on the other models you plan to use. Use the [fixed 1 × 5 protocol](../benchmark/README.md) for speed comparisons.

## Contents and distribution

The packer excludes development headers, selected third-party tests and [interactive or plotting packages](../build/lean.py). Plot [benchmark results](../benchmark/README.md) outside the image. It strips debug information from selected shared libraries only when all allocated ELF sections still match. The image includes the full chemical dictionary, a protein subset and a bytecode index for the framework. Zstandard compression uses 1 MiB blocks.

The [public package and runtime sources](registry.md) cover v0.5.0. Before distributing another build, review the definition, labels, dependencies and embedded notices under the [third-party terms](../THIRD_PARTY.md). Provide the new file digest and corresponding sources. Keep model weights external.
