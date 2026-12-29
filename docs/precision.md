# Precision by operation

The A100 control uses the original colabfold-cuda executable at revision [b3b5187](https://github.com/sokrypton/colabfold-cuda/tree/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9). The 910c measurements use separate framework and optimized implementations. Equal sampling budgets do not imply identical arithmetic.

## Original CUDA control

| Component | Behavior in the pinned source |
|---|---|
| Execution mode | The [entry point](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/af3.cu#L146-L150) defaults to fast mode. It enables half precision for the diffusion, atom and confidence paths and permits TF32. `--exact` requests the FP32 path. The benchmark selected the original engine and used its default precision. |
| Parameters | The [weight loader](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/common.cuh#L367-L389) supports multiple encodings. The INT8 weight cache describes stored parameters. Arithmetic depends on the operation that consumes them. |
| Trunk and pair | [Trunk dispatch](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/af3.cu#L522-L524) checks BF16 pair eligibility. [The fast trunk](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/af3.cu#L632-L639) uses FP16. The [matrix wrappers](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/common.cuh#L2820-L2856) select FP32 accumulation and allow TF32 for eligible float matrix products. |
| Diffusion and coordinates | The [transformer](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/diffusion.cuh#L1938-L1943) has an FP16 path. The [schedule](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/sampler.cuh#L20-L26) uses double precision. The [Euler update](https://github.com/sokrypton/colabfold-cuda/blob/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9/af3/src/sampler.cuh#L147-L154) uses FP32 coordinates. |

## Optimized 910c path

- The pair kernels read and write BF16. Normalization statistics, sigmoid arithmetic and gated residual intermediates use FP32. The residual kernel preserves the explicit BF16 rounding point before addition.
- OpenDDE v2 and Mol-1 use [BF16 autocast for denoising](../engine/fast.py). Noise, time values and the coordinate update use FP32. Adaptive normalization computes statistics and modulation in FP32. The reduction sums positive channels in FP32 before converting to the output type.
- [Protenix v2](../engine/diffusion_ops.py) retains its original sampler and FP32 denoising attention. A cached bias or a replayed graph can reduce work without changing arithmetic types.

A blanket BF16 conversion could round away small coordinate updates or shift confidence rankings. Moving a reduction or a residual from FP32 to BF16 may also add conversion work. The current study does not measure an all-BF16 variant. Before enabling a lower-precision path, compare one operation at a time with an FP32 reference and validate end-to-end Top-1 and Oracle scores at the same work budget. See the contracts in [fast-fold-ascend-ops](../third_party/fast-fold-ascend-ops).
