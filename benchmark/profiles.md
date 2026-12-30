# Device tasks and attention exchange

## Measured model paths

We profiled the [same image and sampling plan](README.md#inputs-and-methods) in six independent runs. For the trunk we sampled Pairformer blocks 6–9 in the first pass on 9Z63 (748 tokens). For diffusion we sampled calls 6–9 on 9P4F (483 tokens). The [196 operation groups](data/profile.csv) include every device task exported for those windows. Each row below gives the mean sum of task durations per block or step. Durations can overlap. These instrumented runs are excluded from the runtime plots.

| Window | Model | Total | Largest group | Second | Third |
|---|---|---:|---|---|---|
| Trunk block | OpenDDE v2 | 90.12 ms | `ff_self_attention` 44.0% | `ff_project_gate` 10.3% | `ff_project_swiglu` 9.7% |
| Trunk block | Protenix v2 | 36.78 ms | `ff_self_attention` 47.0% | `ff_project_gate` 8.3% | `ff_gate_project_norm` 7.3% |
| Trunk block | Mol-1 | 52.67 ms | `ff_self_attention` 44.5% | `ff_project_gate` 10.2% | `ff_project_swiglu` 9.0% |
| Diffusion step | OpenDDE v2 | 23.71 ms | `FlashAttentionScore` 44.5% | `MatMulV2` 11.0% | `ff_project_swiglu` 10.3% |
| Diffusion step | Protenix v2 | 12.35 ms | `MatMulV2` 18.0% | `ff_gated_attention` 15.9% | `ff_project_swiglu` 14.3% |
| Diffusion step | Mol-1 | 11.88 ms | `MatMulV2` 16.4% | `ff_gated_attention` 16.3% | `ff_project_swiglu` 12.9% |

OpenDDE v2 expands structural tokens during denoising and keeps vendor attention on its [rounding-sensitive path](../docs/precision.md). That path is still the largest single cost in this window. Protenix v2 and Mol-1 distribute the work across matrix products, attention and projections. Replacing only the attention call has limited leverage there.

The [24 execution records](data/execution.csv) correspond to the uninstrumented optimized runs. Empty fields indicate absent counters. Each seed has two eager calls, one graph capture and 198 replays. Python dispatch counters exclude launches inside a replay. The [graph capture policy](../engine/fast.py) can keep the allocator cache on a single stream for at most 1,024 tokens, up to 300,000 coordinate elements and at least 12 GiB free. It retained the cache on 23 of 24 runs. The OpenDDE v2 run on 9LSZ used ordinary capture. Compare `capture-cache` with `replay` in the [individual switches](ablations.md).

## Attention across the matrix and vector cores

The [matrix core](https://github.com/fc-jian/fast-fold-ascend-ops/blob/861ed5030703bb6bdd29bf6ee0e6022c9a838b24/src/attention.cpp) computes the score product. Its two vector subcores add the shared bias and normalize complete softmax rows. After consuming a score tile the vector stage can overwrite the slot with probabilities. The matrix core consumes those probabilities for the value product. Synchronization protects the slot until it can be reused.

The measured target is `dav-2201`. Huawei’s [Fixpipe API](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0251.html) limits the route through the vector unified buffer (UB) and back to L1 to `NPU_ARCH 351x`. On this A3 we can place matrix results in L1 for the next matrix operation. The vector softmax still needs a handoff.

The score and probability tiles still cross a global-memory workspace. For split attention, sharing a slot cuts its allocation in half. At 748 tokens the padded length is 768. With 24 cores, four stages and 32 rows per tile, the FP16 workspace occupies `2 × 24 × (4 × 32 × 768 + 256)` bytes, or 4.51 MiB with one buffer and 9.02 MiB with two. Each useful score still requires two FP16 writes and two reads across the two stages.

`ff_self_attention` combines the input projection and attention. Fixpipe stores the rounded Q, K and V panels in L1 for the same head. This eliminates three full intermediate arrays between launches. With batch and sequence length both 748 and width 256 this avoids roughly 1.72 GB of logical writes plus reads per call. The input projections are part of the new kernel, so its task share and Cube activity cover additional work. Timings below compare complete pipelines.

For the same 748-token input with eight heads, the score and probability exchange alone represents about 26.78 GB of useful traffic per call. Each of `748 × 8 × 748 × 748` scores accounts for four two-byte transfers. This is about 15.6 times the Q, K and V traffic saved above. The count excludes padding and bias. Reuse in L2 means only part of the logical traffic may reach HBM.

### Device counters

[56 CANN profiles](data/counters.csv) use the measured operator library on synthetic inputs. The examples below have 748 tokens and eight 32-channel heads. The matrix and vector columns are average active fractions over 24 matrix cores and 48 vector subcores. The L2 columns pool hit counts across read and write ports before dividing by hits plus allocation misses. Multiple pipelines can be active at the same time.

| Operation | Cube | Fixpipe | Vector | Matrix L2 hit | Vector L2 hit |
|---|---:|---:|---:|---:|---:|
| Attention with two buffers | 21.1% | 82.3% | 81.2% | 92.0% | 99.6% |
| Attention with one buffer | 20.9% | 82.6% | 80.6% | 92.0% | 99.6% |
| Projection and attention | 31.2% | 86.1% | 72.2% | 96.8% | 99.7% |

The similar first two rows support a memory-capacity benefit. The counters alone give little evidence of a large speed benefit from sharing scratch. The higher Cube fraction in the last row includes the four projections. High Fixpipe and vector activity make tile handoff and row normalization useful targets for further work. These are single operator profiles, with warm-up and replay by the profiler. They cannot determine HBM traffic or establish which pipeline stalls another.

## Higher-order fusions

[42 paired measurements](data/pipeline.csv) compare a single fused launch with the corresponding sequence of existing operators. Every returned tensor matched its separate reference with zero tolerance, including type. All ratios are separate time divided by fused time. A ratio below one favors separate execution.

| Fused work | Shapes | Median speedup | Range |
|---|---:|---:|---:|
| Projection of Q, K, V and gate with 32-channel attention | 8 | 1.058× | 0.975–1.089× |
| Head gate, output projection, residual and normalization | 9 | 1.203× | 1.116–1.288× |
| Same with a 16-channel projection | 9 | 1.198× | 1.088–1.304× |
| 48-channel attention with sigmoid gate at 236–483 tokens | 8 | 1.099× | 1.045–1.232× |
| 48-channel attention with sigmoid gate at 600–911 tokens | 8 | 0.968× | 0.881–1.032× |

The [pair adapter](../engine/pair.py) selects the fused input projection when the padded length is 768, at 1,024 for widths up to 320 and at 512 for lengths of at least 448 with width 256 or 512. For example, the 748 × 256 pipeline fell from 9.42 to 8.66 ms. At 483 × 320 the fused path took 3.44 ms versus 3.36 ms for separate calls, so this width uses separate calls in that bucket. At 911 × 320 the measured ratio was 0.999×. Seven model–input pairs selected this projection fusion. The two output fusions ran on 21 pairs. The [denoiser](../engine/denoise.py) selects the fused token gate on eligible Protenix v2 and Mol-1 calls through 512 padded tokens. Longer calls retain the separate gate.

## Other synthetic measurements

The [projection tests](data/fusion.csv) use separate operations as the reference. The [attention tests](data/attention.csv) use vendor attention with the same values after conversion. Relative L2 error divides the norm of the difference by the reference norm. Each speedup uses median elapsed times from five synchronized groups after warm-up. The 48-channel attention tests use graphs with four invocations per replay. Input creation and correctness checks are outside the timer.

| Kernel | Shapes | Median speedup | Range | Max relative L2 error |
|---|---:|---:|---:|---:|
| `ff_norm_project` | 12 | 1.467× | 1.079–1.984× | 0 |
| `ff_project_residual` | 12 | 1.823× | 1.531–2.146× | 1.26e-5 |
| `ff_gate_project_add` | 12 | 2.447× | 2.067–2.772× | 1.11e-5 |
| `ff_bias_attention`, D = 32, BF16 | 24 | 1.636× | 0.978–1.865× | 0.00273 |
| `ff_bias_attention`, D = 48, BF16 | 8 | 1.576× | 1.465–1.795× | 0.00277 |
| `ff_bias_attention`, D = 48, FP16 | 8 | 1.584× | 1.458–1.826× | 0.00134 |

The [56 residual comparisons](data/residual.csv) and [48 schedule comparisons](data/tiling.csv) matched their separate operator references at zero tolerance. The first group of residual results changes row tiling. The following two add work to the same launch. Each schedule test compares two choices within the same library. A full model may use only a subset of the measured shapes.

| Work | Widths | Shapes | Median speedup | Range |
|---|---|---:|---:|---:|
| Row tiling for gated residual | 256, 320, 448 | 24 | 1.326× | 0.994–1.469× |
| Residual and normalized state | 256, 320 | 16 | 1.298× | 1.039–1.656× |
| Both plus 16 projected channels | 256, 320 | 16 | 1.233× | 1.092–1.666× |
| Attention schedule | D = 32 | 8 | 1.039× | 0.993–1.305× |
| Attention schedule | D = 48 | 8 | 1.066× | 1.008–1.258× |
| Crop and normalization | 256 | 8 | 1.321× | 1.223–1.389× |
| Crop and normalization | 320 | 8 | 1.464× | 1.217–1.613× |
| Crop and normalization | 512 | 8 | 1.236× | 1.084–1.342× |
| Head projection | 320 | 8 | 1.244× | 0.955–1.316× |

## Useful matrix work and logical traffic

The [calculator](rates.py) covers 174 measurements. These 911-token examples use BF16 inputs. Both split attention examples have 16 heads. The projected attention example has ten 32-channel heads. Projections outside attention have width 320. Rates use decimal units and include time for the entire call.

| Operation | Batch | Useful matrix TFLOP/s | Input and output TB/s |
|---|---:|---:|---:|
| Shared-bias attention, D = 32 | 911 | 60.4 | 0.134 |
| Shared-bias attention, D = 48 | 5 | 56.6 | 0.242 |
| Fused input projection and attention | 911 | 83.8 | 0.082 |
| Attention and sigmoid gate, D = 48 | 5 | 59.2 | 0.286 |
| Normalization and 16-channel projection | 1 | 8.1 | 1.039 |
| Head gates, output projection and residual | 1 | 75.3 | 0.941 |
| Same plus normalization | 1 | 57.2 | 0.894 |
| Same plus normalization and 16-channel projection | 1 | 58.2 | 0.874 |
| Dual projection, residual and normalization | 1 | 121.2 | 0.947 |
| Same plus 16-channel projection | 1 | 115.4 | 0.889 |

One multiply-add counts twice. Useful work includes `4 B H D N²` FLOPs for the two attention products. Projecting Q, K, V and the gate adds `8 N² C²` in the square tests with `B = N` and `C = H D`. Each argument and result contributes its unpadded size once, including the bias shared across the batch. These counts exclude padding, intermediate traffic and reductions. The time includes all of them. The two throughput columns should therefore be read as effective rates.

For split attention with D = 32 the measured rate represents about 16% of the [published dense peak per die](README.md#hardware-context). The exchange of scores and probabilities alone costs at least `8 B H N²` logical bytes. With 911 batches and 16 heads that is 96.8 GB in 25.61 ms, or 3.78 TB/s through reused scratch. Hits in L2 can serve those requests. Physical HBM bandwidth cannot be inferred from this ratio.

The two attention products at D = 32 do at most 16 useful FLOPs per logical byte exchanged. At 376 TFLOP/s this schedule would need 23.5 TB/s of logical exchange plus the work for softmax and synchronization. The peak divided by the observed rate would overstate the speedup available from additional tuning.

## Reproduce a model profile

Follow the [one-run instructions](protocol.md#one-npu-run) with the matching source checkout. Append `--profile-diffusion` or `--profile-trunk` and use a fresh output path. The host launcher instruments the entry point and binds a profiling hook. The model adapters and native library remain in the SIF. The receipt marks the profile phase and records elapsed time only as `e2e_seconds_with_profiling`.

From the project root, set `CAPTURE` to the single `capture/PROF_*` directory under the run. Use the matching CANN tools outside the SIF. Keep traces local.

```bash
msprof --export=on --output="$CAPTURE"
python3 -B benchmark/device_tasks.py "$CAPTURE" > device-tasks.csv
```

The script expects exactly one exported `op_summary*.csv`. It reports raw task counts, average calls per unit, summed duration per unit, median task duration and fractions of total task time.

## Reproduce the operator measurements

Compile and verify the [operator submodule](../third_party/fast-fold-ascend-ops) with its Python dependencies on the host. Set `FF_NATIVE_LIB` to the absolute path of the compiled library. Run from the project root with one assigned NPU. Microbenchmarks use synthetic tensors and need no checkpoints.

```bash
for test in fusion attention tiling residual pipeline; do
    python3 -B "third_party/fast-fold-ascend-ops/benchmark/$test.py" --repeats 5
done
```

For hardware counters, load the tested CANN toolkit and choose a fresh trace directory. Use paths without spaces for the profiler application command. The [collector](counters.py) expects 24 matrix cores and 48 vector subcores. The CSVs follow the order of launches for each operation. [counters.csv](data/counters.csv) combines these three sets with one header.

```bash
set -e
trace="$(mktemp -d)"
script="$PWD/benchmark/counters.py"
for op in ff_bias_attention ff_self_attention ff_gated_attention; do
    count=$(python3 -B "$script" count "$op")
    msprof op --output="$trace/$op" --aic-metrics=PipeUtilization,L2Cache \
        --kernel-name="$op" --launch-count="$count" --warm-up=2 \
        --application="$(command -v python3) -B $script run $op"
    python3 -B "$script" read "$op" --trace "$trace/$op" > "$trace/$op.csv"
done
```
