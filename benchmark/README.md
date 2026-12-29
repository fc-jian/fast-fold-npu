# Fixed-work benchmark

Eight length-spaced antibody–antigen inputs, three models, three methods. Every measurement uses seed 101, five candidates in one process and 200 diffusion steps. The first trunk pass counts toward the total. Mol-1 uses 20 passes. OpenDDE v2 and Protenix v2 use 10.

[Timings](data/runs.csv) · [Candidate scores](data/scores.csv) · [Runtime PDF](figures/time.pdf) · [Accuracy PDF](figures/accuracy.pdf)

## Runtime

| Mean end-to-end seconds ↓ | Passes / steps | colabfold-cuda on A100 | Raw on 910c | fast-fold-npu on 910c | Speedup over Raw | Throughput vs A100 |
|---|---:|---:|---:|---:|---:|---:|
| OpenDDE v2 | 10 / 200 | 37.19 | 300.68 | 99.63 | **3.02×** | 37.3% |
| Protenix v2 | 10 / 200 | 17.72 | 212.55 | 71.37 | **2.98×** | 24.8% |
| Mol-1 | 20 / 200 | 48.55 | 362.59 | 113.63 | **3.19×** | 42.7% |

Ratios use the eight summed times for each method. Speedup divides Raw time by optimized time. Relative throughput divides A100 time by optimized time. Each of the 72 timings covers a single process from container launch through exit, including loading and writing all predictions. Local input preparation, queues, independent verification and DockQ scoring fall outside this interval. Filesystem caches remained in place. Concurrent runs could share host resources.

## Inputs and methods

The eight cropped requests use precomputed alignments. They were selected by length from a 100-case antibody–antigen evaluation set. The panel describes these inputs only. The PDB entries identify the public structures. The CSV records digests for the exact requests and references, which are external to this repository.

| PDB | [9HO4](https://www.rcsb.org/structure/9HO4) | [10ND](https://www.rcsb.org/structure/10ND) | [10FJ](https://www.rcsb.org/structure/10FJ) | [9P4F](https://www.rcsb.org/structure/9P4F) | [9YRQ](https://www.rcsb.org/structure/9YRQ) | [9Z63](https://www.rcsb.org/structure/9Z63) | [9LSZ](https://www.rcsb.org/structure/9LSZ) | [11YB](https://www.rcsb.org/structure/11YB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpadded tokens | 236 | 327 | 404 | 483 | 600 | 748 | 825 | 911 |

- **colabfold-cuda on A100** used the [original upstream executable](../docs/precision.md) on one A100 SXM4 80 GB with native INT8 weight bundles. MSA limits were 1,280 for OpenDDE v2 and 1,024 for the other models. A100 contributes timings only.
- **Raw on 910c** used a fixed framework control. **fast-fold-npu on 910c** used the measured 0.2.1 slim SIF. Both ran on one Ascend910_9382 with identical checkpoints per model, BF16 trunk precision and batch size five. Chunk sizes were 128 for Raw OpenDDE v2 and Mol-1 and 1,024 otherwise. [Release metadata](../release.json) identifies each measured artifact.
- The input and reference hashes match across all methods and models per case. `weights_sha256` identifies the GPU cache manifest or NPU checkpoint. Thirteen Raw wrappers reported an error after writing complete measurements because an optional operator counter was absent. Independent receipt checks confirmed timing and sampling. Raw uses zero project-specific operator calls. Both NPU paths logged double-to-float conversions for OpenDDE v2.

The performance data identify the timed SIF by `benchmark.measured_npu_image_sha256` in [release.json](../release.json). The [build from these repositories](../image.sha256) has a separate digest. Both contain identical Python sources and `libffpair.so`. The Python bytecode records different installation paths, and a license link differs. The plots report only the measured artifact.

## Paired DockQ

For each of 24 model–input pairs, Top-1 selects the highest unrounded ranking score and breaks ties by lower sample index. Oracle takes the maximum DockQ among the same five candidates. DockQ 2.1.3 evaluated the merged antibody and antigen partners after chain and sequence checks.

| Mean DockQ ↑ | Raw on 910c, Top-1 | fast-fold-npu on 910c, Top-1 | Raw on 910c, Oracle | fast-fold-npu on 910c, Oracle |
|---|---:|---:|---:|---:|
| OpenDDE v2 | 0.4160 | 0.3702 | 0.4415 | 0.4089 |
| Protenix v2 | 0.2055 | 0.2093 | 0.2288 | 0.2199 |
| Mol-1 | 0.2832 | 0.2862 | 0.2970 | 0.3137 |

The following cases have an absolute change above 0.05 in either metric. Deltas subtract Raw from fast-fold-npu. The eight inputs and single seed provide limited evidence about accuracy on other inputs.

| Model | PDB | Tokens | Raw Top-1 | Optimized Top-1 | Top-1 Δ | Oracle Δ |
|---|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 9HO4 | 236 | 0.9264 | 0.7902 | -0.1362 | +0.0051 |
| OpenDDE v2 | 10ND | 327 | 0.3652 | 0.7743 | +0.4091 | +0.3697 |
| OpenDDE v2 | 10FJ | 404 | 0.6198 | 0.0840 | -0.5359 | -0.5745 |
| OpenDDE v2 | 9LSZ | 825 | 0.7369 | 0.6858 | -0.0511 | -0.0155 |
| Protenix v2 | 9P4F | 483 | 0.0226 | 0.0213 | -0.0013 | -0.0508 |
| Mol-1 | 9LSZ | 825 | 0.6105 | 0.6275 | +0.0170 | +0.0854 |

## Recompute

Use Python 3.11 or later. The analysis needs only the standard library. It checks the full combination of inputs, routes, candidate indices and sampling budgets. Plotting uses NumPy and Matplotlib. Run from this directory.

```bash
python3 -B analyze.py
python3 -B analyze.py --pairs /tmp/paired-dockq.csv
python3 -m pip install -r requirements-plot.txt
python3 -B figures.py --out figures
```

The optional `--pairs` path must be new. The scripts reproduce the summaries and plots from the supplied measurements. Repeating inference or rescoring structures requires the original external requests, alignments, weights, model outputs and reference coordinates.
