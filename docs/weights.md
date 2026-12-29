# Install model parameters

The SIF and the repository contain **no model checkpoints**. Install only the models you are authorized to use. The NPU runtime loads the original framework state dict and builds its inference layout in memory. The importer checks SHA-256 and preserves the bytes. There is no persistent conversion step and no need to export a CUDA weight bundle.

| CLI key | Required file | Source and terms |
|---|---|---|
| `opendde_v2` | `opendde_v2.pt` | [OpenDDE v2 public release](https://huggingface.co/aurekaresearch/OpenDDE/tree/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2) · [Community License](../licenses/OpenDDE-v2.md) |
| `mol1` | `mol-1-base.pt` | [Mol-1](https://github.com/molence/Mol-1) · [author's checkpoint](https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt) |
| `protenix2` | `protenix-v2.pt` | [Protenix v2](https://github.com/bytedance/Protenix) · proprietary parameters, authorized local access only |

## Public releases

Read the licenses before downloading. Run from the repo root with Python 3.11 or later in an environment with HTTPS access. Choose a directory outside Git.

```bash
export FFN_WEIGHTS="$HOME/.local/share/fast-fold-npu/models"
python3 -B tools/checkpoints.py opendde_v2 --dest "$FFN_WEIGHTS" --download
python3 -B tools/checkpoints.py mol1 --dest "$FFN_WEIGHTS" --download
```

For an offline machine, provide your verified original PyTorch checkpoint. The file can have a different name at the source. The importer uses a temporary file in the destination, verifies it and installs a read-only hard link. An existing file must already match the pinned hash.

```bash
python3 -B tools/checkpoints.py opendde_v2 --source "$ORIGINAL_PT" --dest "$FFN_WEIGHTS"
python3 -B tools/checkpoints.py opendde_v2 --verify-only --dest "$FFN_WEIGHTS"
```

## Protenix v2

The [upstream project](https://github.com/bytedance/Protenix) places separate restrictions on the v2 weights. Access to the source code does not grant permission to distribute them. Use the authorized installation in place by setting `FFN_WEIGHTS` to its directory and checking the filename and hash.

```bash
python3 -B tools/checkpoints.py protenix2 --verify-only --dest "$FFN_WEIGHTS"
```

If your authorization permits a local copy, the importer also accepts `--source "$AUTHORIZED_PT"`. Download mode is disabled for this model. Keep every model outside container layers, registry artifacts, public CI and Git.

## Integrity and runtime layout

The executable [manifest](../tools/checkpoints.py) pins the SHA-256 and public URL for each supported file. The host checks the file again before the device probe or inference, binds the directory read-only at `/models`, and records the digest in `launch.json` for each completed run. Do not substitute another release by renaming a file or by disabling verification.

A failed hash check usually means a different model revision, a truncated file or an HTML response in place of a checkpoint. Recheck against the original release. Do not load untrusted PyTorch files. Access to the A100 control is independent and uses the [upstream CUDA engine's own preparation workflow](https://github.com/sokrypton/colabfold-cuda).
