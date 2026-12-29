# fast-fold-npu

All-atom structure prediction on Ascend 910C with **OpenDDE v2**, **Protenix v2** and **Mol-1**. One ARM64 Apptainer image runs the framework baseline and an optimized inference path. Model weights stay outside both the repository and the image.

[Run a prediction](#run-a-prediction) · [All-atom input and A3M](docs/inputs.md) · [Weights](docs/weights.md) · [Build](docs/build.md) · [Benchmark](benchmark/README.md) · [Agent guide](AGENTS.md)

The [fast-fold-ascend-ops](third_party/fast-fold-ascend-ops) submodule supplies ten Ascend C kernels and their Python bindings. This repository handles model adapters, input validation, inference and SIF packaging. Clone with `--recurse-submodules` or run `git submodule update --init --recursive` after cloning. The SIF includes the compiled library.

## Performance at fixed inference settings

The [0.2.1 slim image used for timing](benchmark/README.md#inputs-and-methods) ran the same **eight inputs** as the fixed Raw and A100 controls. Each point reports the elapsed time for one complete process, including startup, loading and all five outputs. Each run used **one seed (101), five samples and 200 diffusion steps**. OpenDDE v2 and Protenix v2 used 10 trunk passes. Mol-1 used 20. Counts include the first pass.

![End-to-end time on linear axes for 236–911 tokens. Speedup over Raw is 3.02× for OpenDDE v2, 2.98× for Protenix v2 and 3.19× for Mol-1.](benchmark/figures/time.png)

[Vector PDF](benchmark/figures/time.pdf) · [Protocol and timings](benchmark/README.md#runtime)

## Accuracy on the same 910c inputs

Each panel pairs **Raw on 910c** and **fast-fold-npu on 910c** for 24 model and input combinations. Top-1 uses the model’s highest ranking score. Oracle uses the best DockQ among the five predictions.

![Paired Top-1 and Oracle DockQ. Points above the diagonal favor fast-fold-npu on 910c.](benchmark/figures/accuracy.png)

[Vector PDF](benchmark/figures/accuracy.pdf) · [Scores and individual losses](benchmark/README.md#paired-dockq)

OpenDDE v2 lost more than 0.05 Top-1 DockQ on three inputs, with the largest drop on 10FJ (−0.5359). All Top-1 losses for Protenix v2 and Mol-1 were below 0.05. Eight inputs and one seed cannot establish accuracy equivalence.

## Run a prediction

Use a Linux ARM64 host with Apptainer, the Ascend driver, CANN 9.0.1 and one allocated NPU. The launcher needs Python 3.11 or later. A device-free input check works immediately after cloning.

```bash
python3 -B tools/ffn.py check --input examples/complex.json
python3 -B -m unittest discover -s tests -q
```

[Build the slim SIF](docs/build.md) from verified sources on ARM64. The [verified build](image.sha256) is **419.86 MiB** and includes the complete chemical dictionary. GitHub Container Registry is planned. No public tag is available. Follow the [checkpoint guide](docs/weights.md) to review model terms and install authorized weights.

Set `FFN_IMAGE` to the file from your build. Use the checksum from your build. `image.sha256` identifies the verified build. The following example uses a fresh output directory.

```bash
export FFN_IMAGE="$WORK/package/fast-fold-npu-0.2.1-aarch64-lean-zstd.sif"
export FFN_WEIGHTS="$HOME/.local/share/fast-fold-npu/models"
export RUN="$(mktemp -d)"
python3 -B tools/checkpoints.py opendde_v2 --download --dest "$FFN_WEIGHTS"
python3 -B tools/ffn.py info
python3 -B tools/ffn.py target --model opendde_v2
python3 -B tools/ffn.py run --model opendde_v2 --input examples/complex.json \
  --seeds 101 --samples 5 --batch 5 --min-cycle 10 --max-cycle 10 --steps 200 --out "$RUN/complex"
```

The launcher uses the assigned device under Slurm. On a standalone host, set `FFN_DEVICE` to one physical device index. Use a fresh output directory. After a zero exit status, read `$RUN/complex/result.json` and resolve `selected.cif` relative to that directory. `launch.json` records the hashes and elapsed time. [release.json](release.json) lists the tested image identity and model defaults.

Use `--engine framework` with a fresh output path to run the framework baseline. The [benchmark protocol](benchmark/README.md#inputs-and-methods) identifies the exact image used for the published Raw measurements.

Change `--model` to `protenix2` or `mol1` with the corresponding authorized file. Protenix v2 requires separate permission for its proprietary weights. For the Mol-1 benchmark, use both cycle bounds at 20 and specify 200 steps. The Mol-1 default has 144 steps. The [input guide](docs/inputs.md) covers external and compressed A3Ms, paired chains, nucleic acids, ligands, ions, modifications, covalent bonds and local template files.

## What runs on the NPU

- [Grouped parameter transfer](engine/weights.py) loads the framework tensors with strict shape and key checks.
- [Pair operations](engine/pair.py) use PyTorch and CANN for matrix products and attention. Custom kernels handle gating, layout, normalization and residuals.
- [Diffusion](engine/diffusion_ops.py) uses request-local caches, graph replay and fused ReLU with segmented sums. Protenix v2 retains FP32 sampling and attention. OpenDDE v2 and Mol-1 use [mixed precision](docs/precision.md).
- [Input preparation](engine/job_input.py) selects the full chemical dictionary when needed. The [launcher](tools/ffn.py) verifies candidate files and sampling work.

## Credits and license

Special thanks to **Sergey Ovchinnikov** and [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) for the inspiration behind this project. The [original BEER-WARE notice](licenses/colabfold-cuda.txt) is retained. **Based on OpenDDE by Aureka**. Thanks also to the [Protenix](https://github.com/bytedance/Protenix) and [Mol-1](https://github.com/molence/Mol-1) teams.

New contributions use the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY.md) for upstream code, models, example data and runtime components.
