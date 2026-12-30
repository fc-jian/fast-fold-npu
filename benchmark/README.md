# Fixed-work benchmark

Every timing and score in the main figures uses one process, seed 101, five samples in a single batch and 200 denoising steps. The first trunk pass counts toward the total. OpenDDE v2 and Protenix v2 use 10 passes, Mol-1 uses 20. Each of the three methods processes the same eight inputs per model.

[Timings](data/runs.csv) · [Scores](data/scores.csv) · [Time PDF](figures/time.pdf) · [DockQ PDF](figures/accuracy.pdf) · [Device profiles](profiles.md) · [Single-switch results](ablations.md)

## Runtime

| Mean end-to-end seconds ↓ | Passes / steps | colabfold-cuda on A100 | Raw on 910c | fast-fold-npu on 910c | Speedup over Raw | Throughput vs A100 |
|---|---:|---:|---:|---:|---:|---:|
| OpenDDE v2 | 10 / 200 | 37.19 | 300.68 | 69.01 | **4.36×** | 53.9% |
| Protenix v2 | 10 / 200 | 17.72 | 212.55 | 41.34 | **5.14×** | 42.9% |
| Mol-1 | 20 / 200 | 48.55 | 362.59 | 75.81 | **4.78×** | 64.0% |

Ratios use summed times over eight cases. Speedup divides Raw time by optimized time. Relative throughput divides A100 time by optimized time. The timer covers container process launch through exit, including model initialization, all five outputs and teardown. Local request preparation, queueing, external verification and DockQ scoring fall outside this interval. Each plotted point uses one timed run. Concurrent processes could share host resources and filesystem caches.

### Cold-start repeatability

We ran the optimized panel twice more using fresh processes and the same seed. The primary table and plots use the first observation for every case. All 240 additional candidates matched the first run in ranking score, DockQ and SHA-256 of the output CIF. The [repeat table](data/repeats.csv) contains timing and score records. The byte comparison used the external CIF files. These repeats measure timing variation at a fixed seed.

| Model | First mean (s) | Mean of per-case medians (s) | End-to-end range | Trunk range | Diffusion range |
|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 69.01 | 68.75 | 1.133 s (1.70%) | 0.118 s (0.45%) | 0.079 s (1.05%) |
| Protenix v2 | 41.34 | 41.28 | 1.177 s (2.91%) | 0.067 s (0.55%) | 0.074 s (2.54%) |
| Mol-1 | 75.81 | 76.11 | 1.151 s (1.11%) | 0.096 s (0.20%) | 0.074 s (1.89%) |

The last three columns show medians across the eight cases. For each case, take the largest minus smallest of three times and divide by its median for the relative range. The two medians are computed separately. A range from three runs gives context for small ablation effects. It is not a confidence interval. [Repeat measurements](data/repeats.csv) · [Calculation](repeatability.py)

### Where time goes

These are mean seconds. Other is elapsed time minus the three reported stage timers. It includes startup, feature preparation, work outside those timers, writing and shutdown. Stage boundaries can differ across runtimes. [Execution counts and timing markers](data/execution.csv) give the 24 optimized runs in more detail.

| Model | Method | Trunk | Diffusion | Confidence | Other |
|---|---|---:|---:|---:|---:|
| OpenDDE v2 | colabfold-cuda on A100 | 28.18 | 4.06 | 1.16 | 3.79 |
| | Raw on 910c | 175.44 | 67.09 | 11.47 | 46.67 |
| | fast-fold-npu on 910c | 35.14 | 7.06 | 1.82 | 24.99 |
| Protenix v2 | colabfold-cuda on A100 | 12.06 | 2.07 | 0.42 | 3.18 |
| | Raw on 910c | 94.67 | 24.51 | 3.39 | 89.98 |
| | fast-fold-npu on 910c | 18.40 | 3.77 | 0.68 | 18.48 |
| Mol-1 | colabfold-cuda on A100 | 42.58 | 2.08 | 1.05 | 2.84 |
| | Raw on 910c | 228.71 | 22.16 | 10.88 | 100.85 |
| | fast-fold-npu on 910c | 51.42 | 3.56 | 1.66 | 19.17 |

Relative to Raw, the diffusion stage speeds up by 9.50×, 6.50× and 6.22× for OpenDDE v2, Protenix v2 and Mol-1, respectively. It still takes 1.74×, 1.82× and 1.71× the A100 time. The corresponding NPU/A100 trunk time ratios are 1.25×, 1.53× and 1.21×. The difference in **Other** accounts for about 67%, 65% and 60% of the end-to-end gap. Even eliminating the entire diffusion stage could not close this gap.

To separate the remaining costs on the optimized 910c path, subtract the three stage timers from the enclosing prediction timer. Time to readiness starts at the Python entry point. The final column includes both container launch before that entry point and shutdown after validation. The execution records cannot separate these two costs.

| Mean seconds within Other | Entry to ready | Prediction outside stages | Save and validation¹ | Launch and shutdown |
|---|---:|---:|---:|---:|
| OpenDDE v2 | 12.52 | 3.86 | 1.10 | 7.50 |
| Protenix v2 | 11.28 | 0.72 | 0.93 | 5.56 |
| Mol-1 | 11.42 | 0.80 | 0.88 | 6.08 |

¹ Time through validation minus readiness and the full prediction timer. It includes any surrounding framework work. The mean target and input milestone occurs 5.6–5.8 seconds after entry across the three models.

### Dependence on length

Split the panel into two equal groups and divide the summed 910c time by the summed A100 time within each group. For the four shorter inputs (236–483 tokens), the full process took 2.45×, 2.98× and 1.99× the A100 time for OpenDDE v2, Protenix v2 and Mol-1. On the four longer inputs (600–911 tokens), the ratios fell to 1.70×, 2.11× and 1.45×. Time outside the three stages accounted for 75–79% of the gap on the shorter inputs and 51–60% on the longer ones. The OpenDDE v2 and Mol-1 trunk ratios stayed close to 1.25× and 1.21× in both groups. [Recompute by length](analyze.py).

### What would matching A100 require?

The three timed stages together take longer than a complete A100 process for every model. The remaining budget below holds all other optimized 910c time fixed and subtracts that time from the A100 end-to-end target. A negative value means that eliminating all three stages would still miss the target.

| Model | 910c stage total (s) | Ratio to A100 stages | End-to-end gap (s) | Gap outside stages | Remaining budget (s) | Required stage speedup |
|---|---:|---:|---:|---:|---:|---:|
| OpenDDE v2 | 44.02 | 1.32× | 31.82 | 66.6% | 12.20 | 3.61× |
| Protenix v2 | 22.86 | 1.57× | 23.62 | 64.8% | -0.76 | Unattainable |
| Mol-1 | 56.64 | 1.24× | 27.27 | 59.9% | 29.38 | 1.93× |

These are arithmetic bounds for the measured means. Stage boundaries can move with the implementation. Faster kernels and lower process overhead are both important. Keeping a model resident could amortize some costs across requests, but that would be a different workload. The primary figures always include the complete process.

### Hardware context

The NPU allocation exposes one 64 GB logical device. The [CloudMatrix384 paper, first version, p. 11](https://arxiv.org/pdf/2506.12708v1#page=11) reports about 376 TFLOP/s at BF16 or FP16 and 1.6 TB/s per die. [NVIDIA's A100 80 GB SXM specifications](https://www.nvidia.com/en-us/data-center/a100/) give 312 dense BF16 TFLOP/s and 2.039 TB/s. Compare one die with one A100. The dual-die package and sparse peak numbers would inflate this comparison.

Equal arithmetic at the respective dense peaks would give an NPU/A100 time ratio of 312 / 376 ≈ 0.83. Equal memory traffic at peak bandwidth would give 2.039 / 1.6 ≈ 1.27. The OpenDDE v2 and Mol-1 trunk ratios are close to the latter reference. That proximity alone does not demonstrate bandwidth saturation. Kernel mix, tile padding, precision, launch overhead and effective traffic all differ. Neither ratio predicts wall time. The device profiles point to triangle attention and projection work on long inputs. Reducing initialization and shutdown costs also matters for short single-process runs.

## Inputs and methods

The eight cropped requests use precomputed alignments. They were selected by length from a 100-case antibody–antigen evaluation set. The panel describes these inputs only. The PDB entries identify the public structures. The CSV records digests for the exact requests and references, which are external to this repository.

| PDB | [9HO4](https://www.rcsb.org/structure/9HO4) | [10ND](https://www.rcsb.org/structure/10ND) | [10FJ](https://www.rcsb.org/structure/10FJ) | [9P4F](https://www.rcsb.org/structure/9P4F) | [9YRQ](https://www.rcsb.org/structure/9YRQ) | [9Z63](https://www.rcsb.org/structure/9Z63) | [9LSZ](https://www.rcsb.org/structure/9LSZ) | [11YB](https://www.rcsb.org/structure/11YB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpadded tokens | 236 | 327 | 404 | 483 | 600 | 748 | 825 | 911 |

- **colabfold-cuda on A100** used the [original executable](../docs/precision.md) on one A100 SXM4 80 GB. The parameter bundles used INT8 storage. The `msa_limit` field records the CUDA setting. The actual sample count depends on the model.
- **Raw on 910c** used a fixed framework control. **fast-fold-npu on 910c** used the measured 0.5.0 slim SIF. Each used one Ascend910_9382 and the same original checkpoint per model. The chunk size was 128 for Raw OpenDDE v2 and Raw Mol-1, and 1,024 otherwise. The [release file](../release.json) records all three image digests.
- The inputs and references match by digest across models and methods. `weights_sha256` identifies a GPU cache manifest or an NPU checkpoint. The sampling counts match, while the [numerical paths](../docs/precision.md), random streams and feature implementations can differ.
- Thirteen historical Raw harness jobs raised a missing-counter error after the framework had written its outputs. The inference receipts contain the time through exit. We checked the image, request, weights, sampling, ranking, all candidate files and DockQ scores independently. No failed run was assigned a zero time. Both NPU methods logged double-to-float conversions for OpenDDE v2.

### MSA sampling

Each route saw the same number of input alignment rows on each case, from 9,930 to 14,678. The `msa_rows` column reports the input pool. We checked the 24 original CUDA logs against the NPU input counts. OpenDDE v2 draws 1,280 rows per pass. For Protenix v2 and Mol-1, the [CUDA native sampling path](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/trunk.cuh#L645-L650) allows a random count from one through the pool size when the recorded setting is 1,024. On 9P4F, for example, this permits 1–13,106 rows in a pass. Both NPU methods use the corresponding framework sampler with a test cutoff of 16,384. Matching pool sizes, passes, steps and the integer seed still leaves the individual draws and their compute costs free to differ.

## Paired DockQ

Top-1 selects the largest unrounded model ranking score, breaking ties by lowest sample index. Oracle takes the largest reference DockQ among those same five candidates. DockQ 2.1.3 scores one merged antibody–antigen interface after chain and sequence checks. Equivalent antigen chain assignments are enumerated within groups of identical sequence, and the best valid mapping is used for each candidate. The [scorer](score.py) reads external coordinates. The [360 candidate scores](data/scores.csv) include rankings and mapping counts.

| Mean DockQ ↑ | A100 Top-1 | Raw Top-1 | Optimized Top-1 | A100 Oracle | Raw Oracle | Optimized Oracle |
|---|---:|---:|---:|---:|---:|---:|
| OpenDDE v2 | 0.5191 | 0.4160 | 0.4578 | 0.5482 | 0.4415 | 0.4773 |
| Protenix v2 | 0.2025 | 0.2055 | 0.2086 | 0.2786 | 0.2288 | 0.2232 |
| Mol-1 | 0.2920 | 0.2832 | 0.3067 | 0.3469 | 0.2970 | 0.3664 |

Changes below subtract Raw from the optimized result, using cases as the paired units. The intervals are the 2.5th and 97.5th percentiles over the full empirical case bootstrap. The two-sided sign-flip calculation enumerates all 256 sign assignments of the eight paired differences. These are descriptive checks on a deliberately length-spaced panel. Neither the absence of a large loss nor a large p-value establishes equivalence.

| Model | Mean Δ Top-1 [95% interval] | p | Mean Δ Oracle [95% interval] | p |
|---|---:|---:|---:|---:|
| OpenDDE v2 | +0.0418 [−0.0220, +0.1502] | 0.789 | +0.0358 [−0.0161, +0.1288] | 0.930 |
| Protenix v2 | +0.0031 [−0.0012, +0.0078] | 0.281 | −0.0055 [−0.0188, +0.0022] | 0.633 |
| Mol-1 | +0.0235 [−0.0026, +0.0647] | 0.445 | +0.0694 [+0.0078, +0.1444] | 0.133 |

**Against Raw**, no Top-1 or Oracle loss exceeded 0.05. The largest decreases were OpenDDE v2 on 9LSZ (Top-1 −0.0451) and Protenix v2 on 9P4F (Oracle −0.0498). Large positive shifts influence the averages, particularly OpenDDE v2 on 10ND (+0.4056 Top-1) and Mol-1 on 9LSZ (+0.1606 Top-1).

The same descriptive analysis with A100 as the reference gives the following paired differences. The cross-platform comparison changes random streams as well as implementation. The intervals and p-values use different methods, with no correction for multiple comparisons. A sign-flip test needs sign symmetry under its null. The bootstrap can be misleading when a single case dominates the mean.

| Optimized minus A100 | Mean Δ Top-1 [95% interval] | p | Mean Δ Oracle [95% interval] | p |
|---|---:|---:|---:|---:|
| OpenDDE v2 | −0.0613 [−0.2824, +0.1207] | 0.555 | −0.0708 [−0.3223, +0.1243] | 0.602 |
| Protenix v2 | +0.0062 [−0.0035, +0.0140] | 0.273 | −0.0553 [−0.1290, −0.0024] | 0.172 |
| Mol-1 | +0.0148 [+0.0028, +0.0292] | 0.039 | +0.0195 [−0.0149, +0.0539] | 0.359 |

**Against A100**, all cases with an optimized loss greater than 0.05 in either metric are listed below. The gap on 9Z63 is present in both NPU implementations. For OpenDDE v2, all five A100 candidates scored at least 0.7187, while all five candidates on either NPU path scored below 0.006. Each had one valid chain mapping. The difference extends beyond ranking. One seed cannot identify the cause.

| Model | Case | A100 Top-1 | Raw Top-1 | Optimized Top-1 | Δ Top-1 vs A100 | Δ Oracle vs A100 |
|---|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 10FJ | 0.7262 | 0.6198 | 0.6349 | −0.0913 | −0.0913 |
| OpenDDE v2 | 9Z63 | 0.7187 | 0.0023 | 0.0023 | −0.7164 | −0.8355 |
| OpenDDE v2 | 9LSZ | 0.7529 | 0.7369 | 0.6917 | −0.0611 | −0.0320 |
| Protenix v2 | 10ND | 0.0118 | 0.0131 | 0.0136 | +0.0017 | −0.2860 |
| Protenix v2 | 10FJ | 0.0426 | 0.0272 | 0.0201 | −0.0225 | −0.0627 |
| Protenix v2 | 9P4F | 0.0114 | 0.0226 | 0.0286 | +0.0172 | −0.1032 |
| Mol-1 | 9P4F | 0.0149 | 0.0135 | 0.0150 | +0.0001 | −0.0648 |

## What the switches change

The [complete results and length plot](ablations.md) cover 49 switches, 125 applicable model and switch combinations and 1,000 fresh processes. Each process produced five candidates. Every comparison uses the same 0.5.0 SIF. The table below gives the **mean seconds saved in the named stage** by enabling one switch with all other switches enabled. Positive values favor the release. A dash indicates that the switch does not apply. See [repeatability](#cold-start-repeatability) before interpreting a small change.

| Switch | Stage | OpenDDE v2 | Protenix v2 | Mol-1 |
|---|---|---:|---:|---:|
| `weights` | Startup | +6.14 | +3.12 | +4.04 |
| `imports` | Startup | +8.18 | +7.55 | +7.62 |
| `head-layout` | Trunk | +8.91 | +4.62 | +11.14 |
| `bias-attention` | Trunk | +8.34 | +3.67 | +8.33 |
| `attention-pipeline` | Trunk | +2.35 | +1.19 | +2.65 |
| `pair-proj` | Trunk | +2.92 | +1.79 | +4.68 |
| `transition-proj` | Trunk | +1.52 | +1.08 | +2.07 |
| `residual-rows` | Trunk | — | +0.41 | +1.29 |
| `time-share` | Diffusion | +2.64 | +1.83 | +2.07 |
| `atom-cache` | Diffusion | +1.54 | +1.44 | +1.44 |
| `diffusion-fa` | Diffusion | +2.01 | +1.22 | +1.59 |
| `replay` | Diffusion | +0.30 | +1.96 | +1.87 |
| `diffusion-half` | Diffusion | — | +9.11 | — |

**Startup and diffusion.** The `imports` switch combines indexed dependency bytecode with less frequent garbage collection during import. The `weights` path skips redundant initialization and transfers parameters in groups. For Protenix v2, selective FP16 and the fusions it enables reduced mean diffusion time from 12.88 to 3.77 s (3.41×). The selected index stayed the same on all eight cases. The largest absolute Top-1 and Oracle DockQ changes were 0.00021 and 0.00033. The switch also changes which caches and fused operators can run, so the ratio covers the whole path.

**Overlapping work.** The direct head layout enables the shared-bias attention path and other fusions. Switching off either `head-layout` or `bias-attention` produced the same ranking scores and DockQ for all 120 candidates when comparing those two off runs. Adding their savings would double count work. Similarly, `atom-cache` enables the segmented reduction, and `residual-rows` also enables both fused consumers of the residual. The [isolated kernel tests](profiles.md#residual-projection-and-normalization) measure those consumers separately.

**New residual paths.** All 280 candidate pairs from `residual-rows`, `residual-norm`, `residual-bias` and `wide-gate` matched in ranking score, DockQ and CIF bytes. Fusing normalization after the first residual projection saved 0.13 s of trunk time on Protenix v2 and 0.27 s on Mol-1. Including the narrow bias projection after the second saved 0.06 and 0.21 s, respectively. In Protenix v2 diffusion, the mixed FP32/FP16 gate (`wide-gate`) saved 0.12 s on average. The full process took 0.28 s longer on average, within the typical spread of repeat timings. [Device profiles](profiles.md#graph-replay-on-long-inputs) also explain why OpenDDE v2 gains little from graph replay on this panel.

**Rounding and selection.** `attention-round` rounds the sigmoid gate to BF16 before multiplication. This preserves the reference rounding point and gives little speed benefit. On Mol-1 10ND, the ranking margin of sample 4 over sample 3 changed from −0.00030 with the switch off to +0.00133 with it on. Top-1 DockQ fell from 0.3507 to 0.0508 while Oracle changed from 0.3507 to 0.3473. Raw scored 0.0118 and 0.0599. The release improves both scores here relative to Raw. This was the only Top-1 loss above 0.05 among 1,000 comparisons. Five Oracle losses above 0.05 were concentrated on Protenix v2 9P4F and Mol-1 10FJ, including the related head layout and attention switches. See the [individual changes](ablations.md).

## Earlier release

The [0.2.1 results](data/previous.csv) use the same inputs and work counts. The table compares complete builds, so the ratios combine several changes. See [one-at-a-time ablations](ablations.md) for individual switches and [device profiles](profiles.md) for kernel-level comparisons.

| Model | 0.2.1 seconds | 0.5.0 seconds | Speedup | Top-1 change | Oracle change |
|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 99.63 | 69.01 | 1.44× | +0.0875 | +0.0684 |
| Protenix v2 | 71.37 | 41.34 | 1.73× | −0.0007 | +0.0033 |
| Mol-1 | 113.63 | 75.81 | 1.50× | +0.0205 | +0.0527 |

## Recompute

Run from `benchmark/` with Python 3.11 or later. Summary and ablation analysis use the standard library. Use fresh paths for exports. Plotting requires the packages in [requirements-plot.txt](requirements-plot.txt).

```bash
python3 -B analyze.py
python3 -B analyze.py --pairs paired-dockq.csv
python3 -B repeatability.py
python3 -B rates.py
python3 -B ablation.py > switch-summary.csv
python3 -B ablation.py --cases > switch-cases.csv
python3 -B ablation.py --markdown switch-summary.md
python3 -m pip install -r requirements-plot.txt
python3 -B figures.py --out redrawn
```

The summaries and plots use only the supplied tables. [Running the protocol](protocol.md) or rescoring predictions requires the external requests, alignments, weights, output structures and cropped references.
