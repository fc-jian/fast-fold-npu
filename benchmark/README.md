# Fixed-work benchmark

Every timing and score in the main figures uses one process, seed 101, five samples in a single batch and 200 denoising steps. The first trunk pass counts toward the total. OpenDDE v2 and Protenix v2 use 10 passes, Mol-1 uses 20. Each of the three methods processes the same eight inputs per model.

[Timings](data/runs.csv) · [Scores](data/scores.csv) · [Time PDF](figures/time.pdf) · [DockQ PDF](figures/accuracy.pdf) · [Device profiles](profiles.md) · [Single-switch results](ablations.md) · [Same-device pairs](paired.md)

## Release verification

The main figures and switch studies retain the original 0.6.0-dev3 timings and digests. For v0.6.0 we rebuilt the SIF and reran the optimized requests at the same settings. The [release records](data/release.csv) list 24 new processes. All 120 CIF files matched the measured build byte for byte at the same sample indices. All 120 ranking scores also matched. The file comparison used the external prediction directories. One OpenDDE v2 process timed out opening the device before inference on 9HO4. A fresh allocation completed that request.

Mean launch-to-exit times in this release check were **64.92 s** for OpenDDE v2, **39.40 s** for Protenix v2 and **72.53 s** for Mol-1. The primary figures keep both 910c paths on the same measured image.

The packaged native library had the same SHA-256 in both builds. Comparing regular files in the staged image trees found changes only to the version labels, the entry point's version string and its compiled Python bytecode. The [release metadata](../release.json) distinguishes the public image digest from the digest used for the comparative timings.

## Runtime

| Mean end-to-end seconds ↓ | Passes / steps | colabfold-cuda on A100 | Raw on 910c | fast-fold-npu on 910c | Speedup over Raw | Throughput vs A100 |
|---|---:|---:|---:|---:|---:|---:|
| OpenDDE v2 | 10 / 200 | 37.19 | 299.89 | 64.95 | **4.62×** | 57.3% |
| Protenix v2 | 10 / 200 | 17.72 | 209.93 | 39.18 | **5.36×** | 45.2% |
| Mol-1 | 20 / 200 | 48.55 | 358.67 | 72.58 | **4.94×** | 66.9% |

Ratios use summed times over eight cases. Speedup divides Raw time by optimized time. Relative throughput divides A100 time by optimized time. The timer covers container process launch through exit, including model initialization, all five outputs and teardown. Local request preparation, queueing, external verification and DockQ scoring fall outside this interval. Each plotted point uses one timed run. Concurrent processes could share host resources and filesystem caches.

### Cold-start repeatability

We ran the optimized panel twice more using fresh processes and the same seed. The primary table and plots use the first successful observation in the designated primary run for every case. All 240 additional candidates matched the first run in ranking score, DockQ and SHA-256 of the output CIF. The [repeat table](data/repeats.csv) contains timing and score records. The byte comparison used the external CIF files. These repeats measure timing variation at a fixed seed.

| Model | First mean (s) | Mean of per-case medians (s) | End-to-end range | Trunk range | Diffusion range |
|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 64.95 | 64.63 | 1.197 s (1.90%) | 0.067 s (0.23%) | 0.064 s (1.01%) |
| Protenix v2 | 39.18 | 39.33 | 0.872 s (1.57%) | 0.061 s (0.55%) | 0.066 s (2.03%) |
| Mol-1 | 72.58 | 72.46 | 0.492 s (0.88%) | 0.177 s (0.32%) | 0.061 s (1.61%) |

The last three columns show medians across the eight cases. For each case, take the largest minus smallest of three times and divide by its median for the relative range. The two medians are computed separately. A range from three runs gives context for small ablation effects. It does not estimate a confidence interval. [Repeat measurements](data/repeats.csv) · [Calculation](repeatability.py)

### Where time goes

These are mean seconds. Other is elapsed time minus the three reported stage timers. It includes startup, feature preparation, work outside those timers, writing and shutdown. Stage boundaries can differ across runtimes. [Execution counts and timing markers](data/execution.csv) give the 24 optimized runs in more detail.

| Model | Method | Trunk | Diffusion | Confidence | Other |
|---|---|---:|---:|---:|---:|
| OpenDDE v2 | colabfold-cuda on A100 | 28.18 | 4.06 | 1.16 | 3.79 |
|  | Raw on 910c | 175.40 | 66.85 | 11.46 | 46.18 |
|  | fast-fold-npu on 910c | 33.36 | 6.63 | 1.73 | 23.22 |
| Protenix v2 | colabfold-cuda on A100 | 12.06 | 2.07 | 0.42 | 3.18 |
|  | Raw on 910c | 94.62 | 24.21 | 3.40 | 87.70 |
|  | fast-fold-npu on 910c | 17.87 | 3.63 | 0.67 | 17.01 |
| Mol-1 | colabfold-cuda on A100 | 42.58 | 2.08 | 1.05 | 2.84 |
|  | Raw on 910c | 228.54 | 22.18 | 10.88 | 97.08 |
|  | fast-fold-npu on 910c | 49.68 | 3.40 | 1.62 | 17.89 |

The three stages cover different fractions of the process on each backend. Even removing all diffusion time would leave an end-to-end gap for every model.

To separate the remaining costs on the optimized 910c path, subtract the three stage timers from the enclosing prediction timer. Time to readiness starts at the Python entry point. The final column includes both container launch before that entry point and shutdown after validation. The execution records cannot separate these two costs.

| Mean seconds within Other | Entry to ready | Prediction outside stages | Save and validation¹ | Launch and shutdown |
|---|---:|---:|---:|---:|
| OpenDDE v2 | 10.71 | 3.85 | 1.02 | 7.63 |
| Protenix v2 | 9.77 | 0.78 | 1.01 | 5.45 |
| Mol-1 | 9.97 | 0.78 | 0.96 | 6.18 |

¹ Time through validation minus readiness and the full prediction timer. It includes any surrounding framework work.

The [execution markers](data/execution.csv) also divide readiness into five intervals. The first covers input handling, PyTorch import and device checks. The second ends after the upstream framework import. Setup includes work between this import and installation of the optimized path, excluding the explicitly timed model initialization. The last interval runs from installation to the call to predict. See `npu_other_mean_seconds` in [the analysis output](analyze.py).

| Mean seconds before prediction | Entry to device and input checks | Framework import | Model initialization | Setup and installation | Final preparation |
|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 4.41 | 1.22 | 2.34 | 0.58 | 2.15 |
| Protenix v2 | 4.48 | 1.24 | 1.45 | 0.48 | 2.12 |
| Mol-1 | 4.42 | 1.16 | 1.66 | 0.52 | 2.21 |

### Timing the exit path

We made [24 separate runs](data/startup.csv) with a [host observer](protocol.md#time-the-process-boundary) and the same image. It recorded when the SIF printed its validated result and when the process returned. All 120 CIF hashes, ranking scores and DockQ values matched the primary optimized runs. The main figures exclude the observer runs.

| Model | Estimated launch (s) | After result (s) | Range after result (s) | Share of process time after result |
|---|---:|---:|---:|---:|
| OpenDDE v2 | 0.170 | 7.27 | 4.82–14.26 | 11.1% |
| Protenix v2 | 0.173 | 5.36 | 4.22–6.46 | 13.6% |
| Mol-1 | 0.172 | 5.94 | 5.28–6.66 | 8.2% |

The launch estimate also includes the final result record write and marker delivery. Most of the time outside the Python timing markers came **after the result**. The largest interval was OpenDDE v2 on 11YB. This includes cleanup by Python, the device runtime and the container. The observation cannot assign time to those components individually. All comparisons retain the full exit cost.

### Dependence on length

The first two columns show total time ratios on the four short and four long cases. For the next two columns the numerator is the optimized 910c stage time and the denominator is the same A100 stage time over all eight cases. The last column compares just the diffusion stage with Raw on 910c. [Calculate the length groups](analyze.py).

| Model | 236–483 vs A100 | 600–911 vs A100 | Trunk vs A100 | Diffusion vs A100 | Diffusion speedup over Raw |
|---|---:|---:|---:|---:|---:|
| OpenDDE v2 | 2.25× | 1.62× | 1.18× | 1.63× | 10.08× |
| Protenix v2 | 2.78× | 2.02× | 1.48× | 1.76× | 6.66× |
| Mol-1 | 1.86× | 1.40× | 1.17× | 1.63× | 6.53× |

The gap outside the three stages accounts for 74–79% of the difference on short requests and 55–65% on long requests. Protenix v2 still has a larger trunk gap than the other two models on long inputs. The [device measurements](profiles.md) show where each model spends time.

### What would matching A100 require?

The three timed stages together take longer than a complete A100 process for every model. The remaining budget below holds all other optimized 910c time fixed and subtracts that time from the A100 end-to-end target. For Protenix v2, only 0.71 seconds would remain for all three stages combined.

| Model | 910c stage total (s) | Ratio to A100 stages | End-to-end gap (s) | Gap outside stages | Remaining budget (s) | Required stage speedup |
|---|---:|---:|---:|---:|---:|---:|
| OpenDDE v2 | 41.72 | 1.25× | 27.76 | 70.0% | 13.97 | 2.99× |
| Protenix v2 | 22.17 | 1.52× | 21.46 | 64.5% | 0.71 | 31.16× |
| Mol-1 | 54.69 | 1.20× | 24.04 | 62.6% | 30.65 | 1.78× |

These arithmetic bounds hold only for the measured means and timing boundaries. Faster kernels and lower process overhead both matter. Keeping a model resident would change the workload. The figures include the complete process.

### Hardware context

The NPU allocation exposes one 64 GB logical device. The [CloudMatrix384 paper, first version, p. 11](https://arxiv.org/pdf/2506.12708v1#page=11) reports about 376 TFLOP/s at BF16 or FP16 and 1.6 TB/s per die. [NVIDIA's A100 80 GB SXM specifications](https://www.nvidia.com/en-us/data-center/a100/) give 312 dense BF16 TFLOP/s and 2.039 TB/s. Compare one die with one A100. The dual-die package and sparse peak numbers would inflate this comparison.

Equal arithmetic at the respective dense peaks would give an NPU/A100 time ratio of 312 / 376 ≈ 0.83. Equal memory traffic at peak bandwidth would give 2.039 / 1.6 ≈ 1.27. The OpenDDE v2 and Mol-1 trunk ratios fall slightly below the bandwidth reference, while the Protenix v2 trunk takes 1.48× the A100 time. That proximity alone does not demonstrate bandwidth saturation. Kernel mix, tile padding, precision, launch overhead and effective traffic all differ. Neither ratio predicts wall time. The device profiles point to triangle attention and projection work on long inputs. Reducing initialization and shutdown costs also matters for short single-process runs.

## Inputs and methods

The eight cropped requests use precomputed alignments. They were selected by length from a 100-case antibody–antigen evaluation set. The panel describes these inputs only. The PDB entries identify the public structures. The CSV records digests for the exact requests and references, which are external to this repository.

| PDB | [9HO4](https://www.rcsb.org/structure/9HO4) | [10ND](https://www.rcsb.org/structure/10ND) | [10FJ](https://www.rcsb.org/structure/10FJ) | [9P4F](https://www.rcsb.org/structure/9P4F) | [9YRQ](https://www.rcsb.org/structure/9YRQ) | [9Z63](https://www.rcsb.org/structure/9Z63) | [9LSZ](https://www.rcsb.org/structure/9LSZ) | [11YB](https://www.rcsb.org/structure/11YB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpadded tokens | 236 | 327 | 404 | 483 | 600 | 748 | 825 | 911 |

- **colabfold-cuda on A100** used the [original executable](../docs/precision.md) on one A100 SXM4 80 GB. The parameter bundles used INT8 storage. The `msa_limit` field records the CUDA setting. The number of MSA rows drawn per pass depends on the model. These are fixed control measurements reused with their original input and executable digests.
- **Raw on 910c** used the framework engine. **fast-fold-npu on 910c** used the optimized engine. We reran both with the same [0.6.0-dev3 image](https://github.com/fc-jian/fast-fold-npu/blob/38d8e0d54be78b0c1d4b73ab7e1dda8917541d7c/release.json), the same original checkpoint per model and one Ascend910_9382 per request. Chunk size was 128 for Raw OpenDDE v2 and Raw Mol-1, and 1,024 otherwise.
- The inputs and references match by digest across models and methods. `weights_sha256` identifies a GPU cache manifest or an NPU checkpoint. The sampling counts match, while the [numerical paths](../docs/precision.md), random streams and feature implementations can differ.
- Every NPU timing has a successful, uninstrumented launch record. One primary OpenDDE v2 attempt on 9LSZ failed to open the device before prediction. A fresh process completed the same request. No complete timing was discarded. We independently checked the work counts, hashes and ranking, then recomputed all 240 NPU candidate scores using [score.py](score.py).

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

The [complete results and length plot](ablations.md) cover 58 switches, 149 applicable model and switch combinations and 1,192 successful processes. Each process produced five candidates with the same 0.6.0-dev3 SIF. We kept the first complete run and compared it with the primary optimized run. The [switch definitions](data/switches.csv) identify affected models and stages.

**Startup failures.** We recorded 1,210 attempts for these 1,192 single-switch runs. In 18 attempts (1.49%), `torch_npu` failed to open the device before inference with CANN timeout `E39007` (507033). We reran the missing cases in fresh allocations. End-to-end times include startup and shutdown of the successful process. They exclude the time lost to failed attempts and resubmission. The failure fraction is specific to this campaign under concurrent load.

Each number is the mean **seconds saved in the named stage** by enabling one option while keeping the rest enabled. A dash marks an inapplicable option. Startup is time to readiness. Small differences can fall inside the [observed variation](#cold-start-repeatability).

| Switch | Stage | OpenDDE v2 | Protenix v2 | Mol-1 |
|---|---|---:|---:|---:|
| `imports` | Startup | +9.91 | +7.90 | +8.10 |
| `weights` | Startup | +5.64 | +2.52 | +3.33 |
| `head-layout` | Trunk | +9.76 | +5.16 | +11.97 |
| `bias-attention` | Trunk | +9.10 | +4.06 | +8.59 |
| `attention-pipeline` | Trunk | +2.21 | +1.14 | +2.14 |
| `attention-tiles` | Trunk | +1.26 | +0.81 | +1.39 |
| `batch-dot` | Trunk | +2.26 | +0.63 | +2.17 |
| `project-add` | Trunk | +2.21 | +0.91 | +2.11 |
| `pair-proj` | Trunk | +3.70 | +1.81 | +5.20 |
| `transition-proj` | Trunk | +1.84 | +1.12 | +2.48 |
| `ordered-projection` | Trunk | +2.24 | — | — |
| `time-share` | Diffusion | +2.59 | +1.78 | +2.00 |
| `atom-cache` | Diffusion | +1.50 | +1.44 | +1.42 |
| `segment` | Diffusion | +1.14 | +1.07 | +1.09 |
| `replay` | Diffusion | +0.76 | +1.73 | +1.52 |
| `diffusion-fa` | Diffusion | +2.05 | +1.38 | +1.60 |
| `diffusion-half` | Diffusion | — | +9.21 | — |

**Shared work.** Disabling `head-layout` also prevents some attention fusions. Likewise, `atom-cache` enables the segmented reduction. Adding the individual gains would count some work twice. See [the device profiles](profiles.md) for isolated pipelines.

**Protenix v2 diffusion.** Selective FP16 and the fusions it enables reduced the mean diffusion time from 12.84 to 3.63 s (3.54×). All eight cases retained the same top-ranked candidate index. The largest absolute changes were 0.00021 for Top-1 and 0.00033 for Oracle DockQ. This timing includes changes to projection and cache eligibility.

### Same-device checks on the nine new switches

These means use [192 additional pairs](paired.md). For each case both sides ran in fresh processes on one device. Four cases ran in each order per model and switch. The report gives paired intervals, end-to-end changes, order splits and the cases in which the path ran. An incomplete pair was repeated in full. The single-switch table above uses a separate control.

| Switch | Stage | OpenDDE v2 | Protenix v2 | Mol-1 |
|---|---|---:|---:|---:|
| `column-loads` | Trunk | +1.084 | — | +1.066 |
| `shared-scratch` | Trunk | +0.036 | -0.009 | +0.001 |
| `self-attention` | Trunk | +0.144 | +0.256 | +0.309 |
| `gate-norm` | Trunk | +0.179 | +0.118 | +0.212 |
| `gate-narrow` | Trunk | +0.135 | +0.085 | +0.078 |
| `token-heads` | Diffusion | — | +0.131 | +0.081 |
| `token-gate` | Diffusion | — | +0.010 | +0.042 |
| `eager-init` | Startup | +1.816 | +1.422 | +1.396 |
| `capture-cache` | Diffusion | +0.559 | -0.007 | +0.053 |

**Where the gains held up.** Deferring imports reduced readiness time in all 24 pairs, by 1.40–1.82 s on average per model. Column loads saved about 1.1 s in the trunk for both applicable models. The fused input projection and attention ran on just two OpenDDE v2 inputs, three Protenix v2 inputs and two Mol-1 inputs. On those subsets the mean trunk savings were 0.51, 0.63 and 0.96 s. Output gating with projection and normalization saved 0.12–0.21 s over the full panel. In diffusion, changing the token head layout saved 0.13 s for Protenix v2 and 0.08 s for Mol-1.

**Where timing was less conclusive.** Sharing the attention workspace halves the [split kernel's allocation](profiles.md#attention-across-the-matrix-and-vector-cores), with trunk changes within 0.04 s of zero. Mol-1 process time rose by 0.58 s in that comparison even though trunk time barely changed. For both models that use `token-gate`, the paired intervals for the diffusion savings include zero. On OpenDDE v2, 11YB alone accounts for 4.17 s of the 4.47 s total diffusion saving from `capture-cache`. The mean process saving for that switch was effectively zero. Small stage effects do not guarantee shorter cold runs.

### Accuracy within the ablations

For the nine new switches, all 960 candidates in the individual ablations and all 1,920 candidates in the additional pairs matched the optimized controls on both scores and CIF bytes.

Across all 58 switches and 5,960 candidate comparisons, 5,081 matched on ranking score and DockQ, and 5,081 matched on CIF bytes. Enabling a switch reduced Top-1 by more than 0.05 in 1 of 1,192 comparisons and Oracle by more than 0.05 in 5. The [single-switch tables](ablations.md) identify every such case.

**Rounding and selection.** The `attention-round` switch rounds the sigmoid gate to BF16 before multiplication. It changes a numerical convention with little change in trunk time. On Mol-1 10ND, the ranking score of candidate 4 minus that of candidate 3 went from −0.00030 to +0.00133. Top-1 DockQ fell from 0.3507 to 0.0508 as the winner changed. Oracle went from 0.3507 to 0.3473. On 9LSZ the same switch increased Top-1 from 0.0183 to 0.7711 and Oracle from 0.0197 to 0.8132. Both all-on Top-1 values exceeded Raw on those inputs (0.0118 and 0.6105).

We repeated those two Mol-1 comparisons on one device, using opposite orders. All 20 candidates reproduced their respective original on or off CIF hashes, ranking scores and DockQ. The results show sensitivity to the rounding choice at this seed. These two follow-ups were selected after inspecting the ablations. They are separate from the 192 pairs above.

**Shared attention dependencies.** Disabling `head-layout` and disabling `bias-attention` separately gave the same ranking score and DockQ for all 120 candidate indices. These two comparisons account for four of the five Oracle losses above 0.05. The affected inputs were Protenix v2 on 9P4F and Mol-1 on 10FJ. The fifth occurred with `attention-round` on Protenix v2 9P4F.

**Checking the A100 discrepancy on 9Z63.** Across all 47 switches applicable to OpenDDE v2, disabling one at a time left Top-1 between 0.00231 and 0.00235. Every run selected sample 2 and Oracle stayed below 0.0052. This is consistent with the low score on the framework path. No single switch explained the [difference from A100](#paired-dockq) at this seed. Interactions between switches and upstream implementation differences remain possible.

## Earlier release

The [v0.5.0 measurements](data/previous.csv) use the same inputs, model checkpoints, batch sizes and work counts. In both builds each row represents a fresh optimized process. The [comparison script](compare.py) checks these identities and reports paired time changes. Each of the 24 first-run timings improved. The last column uses empirical paired bootstrap percentiles over the eight cases. It describes sensitivity to case composition.

| Model | v0.5.0 (s) | 0.6.0-dev3 (s) | Time reduction | Readiness saved (s) | Trunk saved (s) | Diffusion saved (s) | Total saved (s) [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenDDE v2 | 69.01 | 64.95 | 5.9% | 1.81 | 1.78 | 0.43 | 4.06 [2.96, 5.35] |
| Protenix v2 | 41.34 | 39.18 | 5.2% | 1.51 | 0.53 | 0.14 | 2.16 [1.32, 3.02] |
| Mol-1 | 75.81 | 72.58 | 4.3% | 1.45 | 1.74 | 0.16 | 3.23 [2.35, 4.07] |

All 120 candidates matched v0.5.0 in CIF hash, ranking score and DockQ. Both five-bit comparison masks are 31 on each row. The masks record comparisons of external output files. The table cannot regenerate file hashes without those files. Readiness includes feature preparation, imports, device initialization and weights. The remaining differences include confidence work, saving, validation, process start and shutdown. For OpenDDE v2, diffusion improved on five inputs. The mean is sensitive to the cache behavior of the largest request.

Time to the first device and input checks fell on all 24 requests. Relative to the [v0.5.0 markers](https://github.com/fc-jian/fast-fold-npu/blob/v0.5.0/benchmark/data/execution.csv), the mean fell by 1.34 s for OpenDDE v2, 1.14 s for Protenix v2 and 1.22 s for Mol-1. These reductions account for 74%, 76% and 84% of the respective readiness savings. This interval includes several operations. The `eager-init` ablation isolates the effect of deferring training and compiler imports.

## Recompute

Run from `benchmark/` with Python 3.11 or later. Summary and ablation analysis use the standard library. Use fresh paths for exports. Plotting requires the packages in [requirements-plot.txt](requirements-plot.txt).

```bash
python3 -B analyze.py
python3 -B analyze.py --pairs paired-dockq.csv
python3 -B repeatability.py
python3 -B observe.py
python3 -B compare.py
python3 -B rates.py
python3 -B ablation.py > switch-summary.csv
python3 -B ablation.py --cases > switch-cases.csv
python3 -B ablation.py --markdown switch-summary.md
python3 -B paired.py > same-device.csv
python3 -B paired.py --markdown same-device.md
python3 -m pip install -r requirements-plot.txt
python3 -B figures.py --out redrawn
```

The summaries and plots use only the supplied tables. [Running the protocol](protocol.md) or rescoring predictions requires the external requests, alignments, weights, output structures and cropped references.
