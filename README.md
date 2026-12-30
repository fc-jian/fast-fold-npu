# fast-fold-npu

All-atom structure prediction on Ascend 910C with **OpenDDE v2**, **Protenix v2** and **Mol-1**. One ARM64 Apptainer image runs the framework baseline and an optimized inference path. Model weights stay outside both the repository and the image.

[Run a prediction](#run-a-prediction) · [All-atom input and A3M](docs/inputs.md) · [Weights](docs/weights.md) · [Build](docs/build.md) · [Benchmark](benchmark/README.md) · [Agent guide](AGENTS.md)

The [fast-fold-ascend-ops](third_party/fast-fold-ascend-ops) submodule supplies 32 Ascend C operations and their Python bindings. This repository handles model adapters, input validation, inference and SIF packaging. Clone with `--recurse-submodules` or run `git submodule update --init --recursive` after cloning. The SIF includes the compiled library.

## Performance at fixed inference settings

The [v0.6.0 verification](benchmark/README.md#release-verification) reproduced all 120 optimized structures and ranking scores from the panel below.

Both 910c methods ran in the [0.6.0-dev3 slim image](benchmark/README.md#inputs-and-methods). All three methods used **the same eight length-spaced antibody–antigen inputs**. Each point reports the elapsed time for one complete process, including startup, loading and all five outputs. Each run used **one seed (101), five samples and 200 diffusion steps**. OpenDDE v2 and Protenix v2 used 10 trunk passes. Mol-1 used 20. Counts include the first pass.

| Mean seconds per input ↓ | Passes / steps | colabfold-cuda on A100 | Raw on 910c | fast-fold-npu on 910c | Speedup over Raw |
|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 10 / 200 | 37.19 | 299.89 | 64.95 | **4.62×** |
| Protenix v2 | 10 / 200 | 17.72 | 209.93 | 39.18 | **5.36×** |
| Mol-1 | 20 / 200 | 48.55 | 358.67 | 72.58 | **4.94×** |

![End-to-end time in seconds on linear axes for 236–911 tokens. The optimized 910c path is faster than Raw on all three models. A100 remains faster overall.](benchmark/figures/time.png)

[Vector PDF](benchmark/figures/time.pdf) · [Protocol and timings](benchmark/README.md#runtime)

## Accuracy on the same 910c inputs

Each panel pairs **Raw on 910c** and **fast-fold-npu on 910c** for 24 model and input combinations. Top-1 uses the model’s highest ranking score. Oracle uses the best DockQ among the five predictions.

![Paired Top-1 and Oracle DockQ. Points above the diagonal favor fast-fold-npu on 910c.](benchmark/figures/accuracy.png)

[Vector PDF](benchmark/figures/accuracy.pdf) · [Scores and individual losses](benchmark/README.md#paired-dockq)

Across the 24 pairs, neither Top-1 nor Oracle DockQ dropped by more than 0.05 against Raw. The largest Top-1 loss was 0.0451 for OpenDDE v2 on 9LSZ. The largest Oracle loss was 0.0498 for Protenix v2 on 9P4F. These eight cases and one seed cannot establish accuracy equivalence.

The [A100 comparison](benchmark/README.md#paired-dockq) uses a separate implementation. OpenDDE v2 on 9Z63 scored 0.7187 Top-1 on A100 and 0.0023 on both 910c paths.

## Run a prediction

Use a Linux ARM64 host with Apptainer, the Ascend driver, CANN 9.0.1 and one allocated NPU. The launcher needs Python 3.11 or later. A device-free input check works immediately after cloning.

```bash
git clone --branch v0.6.0 --recurse-submodules https://github.com/fc-jian/fast-fold-npu.git
cd fast-fold-npu
python3 -B tools/ffn.py check --input examples/complex.json
python3 -B -m unittest discover -s tests -q
```

Download the **438.29 MiB** [v0.6.0 slim image](docs/registry.md) from GitHub Container Registry. It includes the full chemical dictionary and the 32 kernels from fast-fold-ascend-ops v0.6.0 (ABI 23). Use a fresh destination or verify an existing file against [image.sha256](image.sha256).

```bash
export FFN_IMAGE="${XDG_CACHE_HOME:-$HOME/.cache}/fast-fold-npu/fast-fold-npu-0.6.0-aarch64-lean-zstd.sif"
mkdir -p "$(dirname "$FFN_IMAGE")"
apptainer pull "$FFN_IMAGE" oras://ghcr.io/fc-jian/fast-fold-npu:v0.6.0
(cd "$(dirname "$FFN_IMAGE")" && sha256sum --check -) < image.sha256
python3 -B tools/ffn.py info
```

For a local [ARM64 build](docs/build.md), use the checksum from that build.

Review the [model terms and checkpoint guide](docs/weights.md). The installer verifies each original checkpoint and keeps it unchanged. The runtime packs weights in memory. This example uses a fresh output directory.

```bash
export FFN_WEIGHTS="$HOME/.local/share/fast-fold-npu/models"
export RUN="$(mktemp -d)"
python3 -B tools/checkpoints.py opendde_v2 --download --dest "$FFN_WEIGHTS"
python3 -B tools/ffn.py target --model opendde_v2
python3 -B tools/ffn.py run --model opendde_v2 --input examples/complex.json \
  --seeds 101 --samples 5 --batch 5 --min-cycle 10 --max-cycle 10 --steps 200 --out "$RUN/complex"
```

The launcher uses the assigned device under Slurm. On a standalone host, set `FFN_DEVICE` to one physical device index. Use a fresh output directory. After a zero exit status, read `$RUN/complex/result.json` and resolve `selected.cif` relative to that directory. `launch.json` records the hashes and elapsed time. [release.json](release.json) lists the tested image identity and model defaults.

Use `--engine framework` with a fresh output path to run the framework baseline. The [benchmark protocol](benchmark/README.md#inputs-and-methods) identifies the exact image used for the published Raw measurements.

Change `--model` to `protenix2` or `mol1` with the corresponding authorized file. Protenix v2 requires separate permission for its proprietary weights. For the Mol-1 benchmark, use both cycle bounds at 20 and specify 200 steps. The Mol-1 default has 144 steps. The [input guide](docs/inputs.md) covers external and compressed A3Ms, paired chains, nucleic acids, ligands, ions, modifications, covalent bonds and local template files.

## What runs on the NPU

- [Grouped parameter transfer](engine/weights.py) loads the framework tensors with strict shape and key checks.
- [Pair operations](engine/pair.py) fuse normalization with bias projection, reuse projected attention heads in L1 and combine output gating with projection, residual addition and normalization. The [device profiles](benchmark/profiles.md) show which shapes benefit. [MSA](engine/msa.py) and [template](engine/template.py) adapters reuse invariant work.
- [Diffusion](engine/diffusion_ops.py) uses per-request caches, grouped conditioning, packed atom windows, gated attention and graph replay. The [precision policy](docs/precision.md) keeps coordinate updates in FP32 and uses selective FP16 for Protenix v2.
- [Startup](build/eager.py) defers training and compiler imports for single-device inference. The [lean runtime](build/lean.py) omits notebook and plotting packages.
- [Input preparation](engine/job_input.py) selects the full chemical dictionary when needed. The [launcher](tools/ffn.py) verifies candidate files and sampling work.

## Credits and license

Special thanks to **Sergey Ovchinnikov** and [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) for the inspiration behind this project. The [original BEER-WARE notice](licenses/colabfold-cuda.txt) is retained. **Based on OpenDDE by Aureka**. Thanks also to the [Protenix](https://github.com/bytedance/Protenix) and [Mol-1](https://github.com/molence/Mol-1) teams.

New contributions use the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY.md) for upstream code, models, example data and runtime components.
