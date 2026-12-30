# Fast Fold NPU v0.5.0 on GHCR

This guide applies only to **v0.5.0**. The current branch has a different image checksum, native ABI and operator selection. To reproduce this branch, use its [build instructions](build.md). For the stable package, switch to a separate checkout first.

```bash
git clone --branch v0.5.0 --recurse-submodules https://github.com/fc-jian/fast-fold-npu.git fast-fold-stable
cd fast-fold-stable
```

The [public package](https://github.com/users/fc-jian/packages/container/package/fast-fold-npu) holds two artifacts. The runnable tag contains one ARM64 SIF, including the full chemical component dictionary and the compiled Ascend operators. It requires a Linux ARM64 host with the Ascend driver, CANN 9.0.1 and Apptainer. The [v0.5.0 build guide](https://github.com/fc-jian/fast-fold-npu/blob/v0.5.0/docs/build.md) describes the tested environment. Weights are [installed separately](weights.md).

## Fetch the measured image

Run from the repository root with the matching [v0.5.0 launcher](https://github.com/fc-jian/fast-fold-npu/tree/v0.5.0). No registry login is needed. The `oras://` transport preserves the exact SIF bytes. A pull using `docker://` expects an OCI filesystem and cannot load this artifact.

```bash
export FFN_IMAGE="${XDG_CACHE_HOME:-$HOME/.cache}/fast-fold-npu/fast-fold-npu-0.5.0-aarch64-lean-zstd.sif"
mkdir -p "$(dirname "$FFN_IMAGE")"
apptainer pull "$FFN_IMAGE" oras://ghcr.io/fc-jian/fast-fold-npu:v0.5.0
(cd "$(dirname "$FFN_IMAGE")" && sha256sum --check -) < image.sha256
python3 -B tools/ffn.py info
```

If the destination already exists, check its digest before reusing it. Stop on a failed check. Use a fresh destination for a new copy. Compare the version, native ABI and operator count to [stable metadata](https://github.com/fc-jian/fast-fold-npu/blob/main/release.json). Before inference, run the [single-device test](https://github.com/fc-jian/fast-fold-npu/blob/main/README.md#run-a-prediction) with an authorized checkpoint.

| Object | SHA-256 |
|---|---|
| OCI manifest for `v0.5.0` | `eedc8a5334f73ee7f9b60dc8c83dcdd74620d35bd3aad951248a18157d3168a0` |
| SIF file, 473,010,176 bytes | `0ec238660331e9dee244914b8151bc1159f85594b42ef87537ca766c768748f5` |
| OCI manifest for `v0.5.0-sources` | `85092ca1db2468a7771cf9d8500a32cec8c300090c3d8a7b8a21e866e4b62abd` |
| Dependency source archive, 309,329,920 bytes | `2caa9039bb04e4097876984be11dbe9a0a7c9cfa7c6eda2ad9f47ff023fa2685` |

An OCI manifest describes the layer, its type, the associated Git commit and other annotations. Use the **file hash** in [image.sha256](../image.sha256) to check the downloaded SIF. The Git release tag points to [the launcher and build scripts](https://github.com/fc-jian/fast-fold-npu/tree/v0.5.0) with [fast-fold-ascend-ops v0.1.0](https://github.com/fc-jian/fast-fold-ascend-ops/tree/v0.1.0). The GitHub Release notes and this page describe the subsequent publication of that exact build.

## Mounting the SIF

The v0.5.0 image retains owner-only access on some files, including the Python entry point. The tested unprivileged Apptainer 1.6.1 uses `squashfuse_ll` with user and group mapping. Both the default mode on that installation and the explicit user-namespace mode passed the same `info` check. On sites that mount SquashFS with unmapped root ownership, the default mode can give a permission error. When the host allows unprivileged user namespaces and has a compatible SquashFUSE installation, try the following and keep the variable set for all runs.

```bash
export APPTAINER_USERNS=1
python3 -B tools/ffn.py info
```

For sites without that support, [build locally](build.md) with a readable runtime tree. Use the digest of the resulting file. Do not change permissions on model files or private data to work around an image mount failure.

## Runtime sources

The inventories below describe the stable package. The optional archive includes 44 openEuler source RPMs for the system packages, nine AlmaLinux source RPMs identified from the RDKit wheel and six Python source distributions. See the [checksums and upstream URLs](runtime/sources.tsv), [system package inventory](runtime/openEuler.tsv) and [Python distribution metadata](runtime/python.tsv). The Python list includes vendored packages. [build/requirements.txt](../build/requirements.txt) lists the environment used for the build. Kalign's Debian source is already in the SIF under `/usr/share/doc/kalign`.

With the [ORAS CLI](https://oras.land/docs/commands/oras_pull/) installed, fetch and check the separate archive using the following commands.

```bash
work="$(mktemp -d)"
oras pull --output "$work" ghcr.io/fc-jian/fast-fold-npu:v0.5.0-sources
(
  cd "$work" || exit 1
  echo '2caa9039bb04e4097876984be11dbe9a0a7c9cfa7c6eda2ad9f47ff023fa2685  fast-fold-npu-v0.5.0-runtime-sources.tar' | sha256sum --check - &&
  tar -xf fast-fold-npu-v0.5.0-runtime-sources.tar &&
  cd fast-fold-npu-v0.5.0-runtime-sources &&
  sha256sum --check --quiet SHA256SUMS
)
```

See [third-party terms](../THIRD_PARTY.md) and the individual upstream license files. **Based on OpenDDE by Aureka**.
