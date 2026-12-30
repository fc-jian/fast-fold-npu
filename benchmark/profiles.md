# Device tasks and fused operators

## Measured model paths

The [task table](data/profile.csv) covers six instrumented windows in the measured SIF, on one Ascend910_9382. Each trunk window covers Pairformer blocks 6–9 of the first pass at 748 tokens (9Z63). Each diffusion window covers denoiser calls 6–9 at 483 tokens (9P4F). Sampling is identical to the [main panel](README.md). All windows include four units. Each row aggregates every exported task of one operation type.

| Window | Model | Sum of task times per unit | Largest task group | Share of time |
|---|---|---:|---|---:|
| Trunk block | OpenDDE v2 | 96.01 ms | `ff_bias_attention` | 33.7% |
| Trunk block | Protenix v2 | 38.96 ms | `ff_bias_attention` | 42.0% |
| Trunk block | Mol-1 | 56.39 ms | `ff_bias_attention` | 36.1% |
| Diffusion step | OpenDDE v2 | 23.66 ms | `FlashAttentionScore` | 44.3% |
| Diffusion step | Protenix v2 | 12.86 ms | `MatMulV2` | 17.1% |
| Diffusion step | Mol-1 | 12.53 ms | `ff_bias_attention` | 17.7% |

Device tasks can overlap and profiler overhead can change scheduling. The table sums durations from the CANN task export. The main runtime figure uses separate uninstrumented processes. The two windows use different inputs and cannot be added to estimate full runtime.

OpenDDE v2 expands structural tokens in the denoiser. Some lengths therefore use a long-sequence layout even below 1,024 input tokens. This model preserves vendor attention in the numerically sensitive token path. Protenix v2 and Mol-1 use the 48-channel shared-bias kernel when eligible. Their time is distributed across matrix products, attention, projections and normalization. See [precision choices](../docs/precision.md) and the [one-switch results](ablations.md).

[Execution counters](data/execution.csv) are from the uninstrumented all-on runs. Empty optional fields mean that the counter was absent. The denoiser counters record two eager invocations and 198 replays per seed. A single capture prepares the graph before the first replay. Python dispatch counts for projected and adaptive layers do not count work inside replays.

## Reproduce a profile

Follow the [one-run instructions](protocol.md#one-npu-run) with the matching source checkout. Append `--profile-diffusion` or `--profile-trunk` and use a fresh output path. The host launcher instruments the entry point and binds a profiling hook. The model adapters and native library remain in the SIF. The receipt marks the profile phase and records elapsed time only as `e2e_seconds_with_profiling`.

From the project root, set `CAPTURE` to the single `capture/PROF_*` directory under the run. Use the matching CANN tools outside the SIF. Keep traces local.

```bash
msprof --export=on --output="$CAPTURE"
python3 -B benchmark/device_tasks.py "$CAPTURE" > device-tasks.csv
```

The script expects exactly one exported `op_summary*.csv`. It reports raw task counts, average calls per unit, summed duration per unit, median task duration and fractions of total task time.

## Graph replay on long inputs

Denoiser replay saved time on all 16 Protenix v2 and Mol-1 inputs and seven of eight OpenDDE v2 inputs. For OpenDDE v2 on the 911-token case (11YB), the first off run beat all three all-on runs in the diffusion stage. We repeated this off run twice, preserving the image and the 10-pass, 200-step, 1 × 5 budget. These two extra observations do not enter the plots or the single-switch means.

| OpenDDE v2 on 11YB | Diffusion times (s) | Median (s) | Complete process times (s) | Median (s) |
|---|---|---:|---|---:|
| Replay | 13.699, 13.662, 13.505 | 13.662 | 136.323, 137.096, 134.818 | 136.323 |
| `--disable replay` | 10.582, 10.412, 10.704 | 10.582 | 134.147, 132.202, 134.749 | 134.147 |

Ranking scores and DockQ matched for every candidate across all six runs. With three observations per setting, the fastest full process with replay took 0.068 seconds longer than the slowest full process without replay. To investigate the discrepancy we used separate instrumented runs on 11YB and 9LSZ. A host hook synchronized the device at the boundaries of early denoiser calls and after calls 60 and 200. It measured time in `torch.npu.graph.__enter__` and `torch.npu.empty_cache` during call three. The last column is the elapsed time for calls 61 through 200 divided by 140. The enclosing call time includes work between consecutive denoiser returns.

| Case | Setting | Expandable segments | Call 3 (s) | Graph entry (s) | Cache release inside entry (s) | Later calls (ms) |
|---|---|---|---:|---:|---:|---:|
| 9LSZ | Default | No | 0.291 | 0.190 | 0.188 | 45.79 |
| 9LSZ | `--disable memory` | Yes | 2.915 | 2.808 | 2.420 | 45.70 |
| 11YB | Default | Yes | 3.421 | 3.310 | 2.847 | 48.48 |
| 11YB | `--disable replay` | Yes | 0.050 | — | — | 49.83 |

The three timings for call three are nested. In the 911-token run, replay saved about 1.35 ms on a later call. Over 198 replays that saving cannot offset 3.31 seconds entering capture. At 825 tokens (9LSZ), changing just the allocator policy raised cache release time from 0.188 to 2.420 seconds with almost unchanged later calls. The four diagnostic runs produced the same five CIF hashes and ranking scores as the corresponding main runs.

The default keeps expandable segments for long OpenDDE v2 requests to limit reserved memory. If graph capture dominates, compare `--disable replay` at the same settings and check end-to-end time as well as the diffusion stage. There is only one 911-token example here. We kept the default policy across the whole benchmark.

## Synthetic measurements

The [projection table](data/fusion.csv) and [attention table](data/attention.csv) measure the image's operator library independently of any checkpoint. The projection baseline executes the corresponding stages separately. The attention baseline uses CANN fused attention. Each ratio is baseline time divided by fused time. The range spans tested shapes. Relative error is the L2 norm of the difference divided by the reference L2 norm.

| Kernel and type | Shapes | Median speedup | Range | Max relative error |
|---|---:|---:|---:|---:|
| `ff_norm_project` | 12 | 1.459× | 1.038–1.976× | 0 |
| `ff_project_residual` | 12 | 1.849× | 1.526–2.176× | 1.26e-05 |
| `ff_gate_project_add` | 12 | 2.456× | 2.059–2.785× | 1.11e-05 |
| `ff_bias_attention`, D = 32, BF16 queries | 24 | 1.625× | 0.973–1.865× | 0.00273 |
| `ff_bias_attention`, D = 48, BF16 queries | 8 | 1.520× | 1.350–1.859× | 0.00277 |
| `ff_bias_attention`, D = 48, FP16 queries | 8 | 1.509× | 1.361–1.810× | 0.00134 |

All three 236-token cases with 32 channels ran 1.8% to 2.7% slower than the vendor kernel. The inference adapter uses a minimum length of 288 for this path. The 32-channel attention tests time independent launches. The 48-channel tests time graph replays with four invocations per replay. Each benchmark reports the median of five synchronized groups following warm-up. Timing excludes correctness checks and input preparation.

## Residual projection and normalization

The [56 comparisons](data/residual.csv) use eight lengths and compare identical inputs. The first group measures the choice of row tile. The other two already use that schedule on both sides. They measure what changes when the next operations run in the same launch. All returned tensors matched the separate paths exactly.

| Outputs | Width | Median speedup | Range |
|---|---:|---:|---:|
| Residual | 256 | 1.266× | 1.000–1.282× |
| Residual | 320 | 1.320× | 1.001–1.369× |
| Residual | 448 | 1.431× | 1.143–1.444× |
| Residual and normalized state | 256 | 1.304× | 1.041–1.586× |
| Residual and normalized state | 320 | 1.287× | 1.267–1.401× |
| Both plus 16 projected channels | 256 | 1.236× | 1.094–1.527× |
| Both plus 16 projected channels | 320 | 1.225× | 1.192–1.380× |

## Schedule comparisons

The [schedule table](data/tiling.csv) compares two implementations of each operation inside the same library on the eight input lengths. All 48 pairs gave bitwise identical outputs. Here the reference is the original schedule of that operator. The attention rows above use CANN as the reference, so the two sets of ratios measure different effects.

| Operator | Channels | Median speedup | Range |
|---|---:|---:|---:|
| `ff_bias_attention` | 32 | 1.036× | 0.998–1.344× |
| `ff_bias_attention` | 48 | 1.055× | 0.999–1.315× |
| `ff_crop_norm` | 256 | 1.284× | 1.225–1.374× |
| `ff_crop_norm` | 320 | 1.398× | 1.226–1.546× |
| `ff_crop_norm` | 512 | 1.175× | 1.098–1.287× |
| `ff_project_heads` | 320 | 1.099× | 1.001–1.211× |

For shared-bias attention the tuned schedule selects matrix accumulator buffers and query tiles by shape. The head projection groups output columns for large 320-channel inputs. Crop and normalization group adjacent work on the same vector core. Cases that use the original schedule can vary around 1×. The [single-switch runs](ablations.md) include all surrounding work and show how much of the kernel gain survives at model level.

## How close are the operators to peak?

The [rate calculator](rates.py) reads 132 timing records across the attention, fusion and residual tables. The following 911-token examples use 16 attention heads with BF16 queries, or 320-channel BF16 projections. Rates use decimal units. The timings include the entire operator. The numerator counts only useful dense matrix work or the size of its input and output tensors.

| Operation | Batch | Useful matrix TFLOP/s | Logical TB/s |
|---|---:|---:|---:|
| Shared-bias attention, D = 32 | 911 | 58.7 | 0.130 |
| Shared-bias attention, D = 48 | 5 | 54.6 | 0.234 |
| Normalization and 16-channel projection | 1 | 8.1 | 1.044 |
| Two projections with gating and residual | 1 | 134.3 | 0.839 |
| Head gates, output projection and residual | 1 | 75.7 | 0.946 |
| Dual projection, residual and normalization | 1 | 121.1 | 0.946 |
| Dual projection, residual, normalization and narrow projection | 1 | 115.4 | 0.889 |

Count one fused multiply-add as two operations. Attention contributes `4 B H D N²` useful FLOPs for its two matrix products. It reads Q, K, V and a single additive bias shared across the batch, then writes one output. Projection counts cover the dense products on `N²` rows. Each logical tensor is counted once using two bytes per element, including the normalized output in the first projection. Padding, intermediate traffic, cache reuse, activation functions, reductions and synchronization do not enter the numerators.

The 32-channel example delivers about 16% of the [published dense peak per die](README.md#hardware-context) in useful matrix work. The softmax and synchronization are part of the denominator. The kernel also exchanges score and probability tiles between the matrix and vector cores through a ring buffer. The logical byte count excludes these repeated transfers. Neither column measures hardware utilization. For the narrow projection, logical traffic alone approaches 65% of nominal bandwidth. These operators have different limits. Attention needs less tile exchange and waiting, while the narrow projection benefits from avoiding extra materialized tensors.

The [attention implementation](../third_party/fast-fold-ascend-ops/src/attention.cpp) writes and reads one FP16 score and one FP16 probability per query–key pair. Even without padding, that costs `8 B H N²` bytes of traffic through the scratch buffers. For the 911 × 16 × 911 × 911 example, the buffers carry at least **96.8 GB** during one **26.36 ms** call. That is **3.67 TB/s** of logical transfers. The ring reuses a small working set, so cache hits can serve many of these requests. The calculation gives neither the allocated size nor the physical HBM bandwidth.

At D = 32, useful matrix work per byte exchanged is at most 16 FLOPs. Reaching the nominal 376 TFLOP/s through this schedule would require at least 23.5 TB/s of logical transfers for scores and probabilities alone, plus softmax and synchronization. The measured matrix rate therefore leaves room for a different tile exchange scheme. Dividing peak FLOP/s by the measured rate would overstate the available speedup.

Run `python3 -B rates.py` from `benchmark/` to print every shape.

## Run the kernel tests

Build and test the [operator submodule](../third_party/fast-fold-ascend-ops) in its documented environment, then run these scripts from the inference project root with `FF_NATIVE_LIB` set.

```bash
python3 -B third_party/fast-fold-ascend-ops/benchmark/fusion.py --repeats 5
python3 -B third_party/fast-fold-ascend-ops/benchmark/attention.py --repeats 5
python3 -B third_party/fast-fold-ascend-ops/benchmark/tiling.py --repeats 5
python3 -B third_party/fast-fold-ascend-ops/benchmark/residual.py --repeats 5
```
