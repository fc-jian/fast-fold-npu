# Fast Fold NPU v0.6.0 on GHCR

Use the **v0.6.0** tag with its matching launcher and operator submodule. To build a local image, follow the [build instructions](build.md).

```bash
git clone --branch v0.6.0 --recurse-submodules https://github.com/fc-jian/fast-fold-npu.git fast-fold-stable
cd fast-fold-stable
```

The [public package](https://github.com/users/fc-jian/packages/container/package/fast-fold-npu) publishes two artifacts for this release. The runnable tag contains one ARM64 SIF, including the full chemical component dictionary and the compiled Ascend operators. It requires a Linux ARM64 host with the Ascend driver, CANN 9.0.1 and Apptainer. The [v0.6.0 build guide](https://github.com/fc-jian/fast-fold-npu/blob/v0.6.0/docs/build.md) describes the tested environment. Weights are [installed separately](weights.md).

## Fetch the release image

Run from the repository root with the matching [v0.6.0 launcher](https://github.com/fc-jian/fast-fold-npu/tree/v0.6.0). No registry login is needed. The `oras://` transport preserves the exact SIF bytes. A pull using `docker://` expects an OCI filesystem and cannot load this artifact.

```bash
export FFN_IMAGE="${XDG_CACHE_HOME:-$HOME/.cache}/fast-fold-npu/fast-fold-npu-0.6.0-aarch64-lean-zstd.sif"
mkdir -p "$(dirname "$FFN_IMAGE")"
apptainer pull "$FFN_IMAGE" oras://ghcr.io/fc-jian/fast-fold-npu:v0.6.0
(cd "$(dirname "$FFN_IMAGE")" && sha256sum --check -) < image.sha256
python3 -B tools/ffn.py info
```

If the destination already exists, check its digest before reusing it. Stop on a failed check. Use a fresh destination for a new copy. Compare the version, native ABI and operator count to [stable metadata](https://github.com/fc-jian/fast-fold-npu/blob/v0.6.0/release.json). Before inference, run the [single-device test](https://github.com/fc-jian/fast-fold-npu/blob/v0.6.0/README.md#run-a-prediction) with an authorized checkpoint.

| Object | SHA-256 |
|---|---|
| OCI manifest for `v0.6.0` | `06ba497cd496107ec21085d385b6ae65354dc6a57796584daa0cda707763f577` |
| SIF file, 459,579,392 bytes | `3402c5e2e31dab7423ab46d9db13e3b29783d89ae7f2df456005b5bf9aa88b40` |
| OCI manifest for `v0.6.0-sources` | `ef3292220bb9ed57df9450fddb35d620255aecba70fdb70f59892a5c2efaec4c` |
| Dependency source archive, 309,329,920 bytes | `37ebfe6669c5a06d55738fd15e84995ad2cfad18f26016c6506e0d665009a06c` |

An OCI manifest describes the layer, its type, the associated Git commit and other annotations. Use the **file hash** in [image.sha256](../image.sha256) to check the downloaded SIF. The Git release tag points to [the launcher and build scripts](https://github.com/fc-jian/fast-fold-npu/tree/v0.6.0) with [fast-fold-ascend-ops v0.6.0](https://github.com/fc-jian/fast-fold-ascend-ops/tree/v0.6.0). The OCI revision records [the exact runtime and build sources](https://github.com/fc-jian/fast-fold-npu/tree/e04324cddc116cc46e462c78284f0f468fb5bed9). The release tag also includes the registry digests and verification results.

## Upgrading

Use a fresh directory for this SIF. Compared with v0.5.0, v0.6.0 updates the operator ABI to 23 and normalizes runtime permissions during packaging. Checkpoint installation remains separate. For the previous release, use the [v0.5.0 instructions](https://github.com/fc-jian/fast-fold-npu/blob/d83cdf128fc11ad2cd73c89ac08078342c63f488/docs/registry.md).

## Runtime sources

The inventories below describe the stable package. The optional archive includes 44 openEuler source RPMs for the system packages, nine AlmaLinux source RPMs identified from the RDKit wheel and six Python source distributions. See the [checksums and upstream URLs](runtime/sources.tsv), [system package inventory](runtime/openEuler.tsv) and [Python distribution metadata](runtime/python.tsv). The Python list includes vendored packages. [build/requirements.txt](../build/requirements.txt) lists the environment used for the build. Kalign's Debian source is already in the SIF under `/usr/share/doc/kalign`.

With the [ORAS CLI](https://oras.land/docs/commands/oras_pull/) installed, fetch and check the separate archive using the following commands.

```bash
work="$(mktemp -d)"
oras pull --output "$work" ghcr.io/fc-jian/fast-fold-npu:v0.6.0-sources
(
  cd "$work" || exit 1
  echo '37ebfe6669c5a06d55738fd15e84995ad2cfad18f26016c6506e0d665009a06c  fast-fold-npu-v0.6.0-runtime-sources.tar' | sha256sum --check - &&
  tar -xf fast-fold-npu-v0.6.0-runtime-sources.tar &&
  cd fast-fold-npu-v0.6.0-runtime-sources &&
  sha256sum --check --quiet SHA256SUMS
)
```

See [third-party terms](../THIRD_PARTY.md) and the individual upstream license files. **Based on OpenDDE by Aureka**.
