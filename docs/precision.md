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

| Component | Arithmetic and limits |
|---|---|
| Pair states | [The pair adapter](../engine/pair.py) keeps the state in BF16. The custom matrix kernels accumulate in FP32. Normalization statistics and sigmoid evaluation use FP32. Gated outputs round to BF16 before residual addition. A [reduction planner](../engine/reduction.py) checks the vendor projection order for eligible wide reductions. Unsupported cases fall back to separate operations. |
| Following a pair projection | On eligible 256- and 320-channel paths, `ff_project_residual_norm` rounds the gated update and the residual sum to BF16. It then normalizes that same sum and can also produce the 16-column attention bias projection. The next layer reuses the returned values within the current block. Ordered reductions use the separate path. |
| Shared-bias attention | The custom [attention kernel](https://github.com/fc-jian/fast-fold-ascend-ops/blob/861ed5030703bb6bdd29bf6ee0e6022c9a838b24/src/attention.cpp) accepts BF16 or FP16 queries and keys, and FP16 values and additive bias. The score product accumulates in FP32. Complete score rows use FP16 softmax. The value product accumulates in FP32 and returns the query type. The adapter masks padding with finite negative scores and removes padded queries. |
| OpenDDE v2 | [Denoising](../engine/fast.py) uses BF16 autocast. The expanded token path can write projected heads directly in the attention layout. Its token attention uses the vendor kernel. The structural token refiner also stays on its original attention path. These paths proved sensitive to different rounding. |
| Protenix v2 | [Selective FP16](../engine/diffusion_ops.py) covers packed attention and transitions. The outer residuals and the original sampler keep FP32. A cached token projection can feed its FP16 values directly to `ff_scale_add_norm`. This path multiplies by the FP32 sigmoid gate in FP32, adds the FP32 residual, then applies adaptive normalization. Disable it with `--disable wide-gate`. `--disable diffusion-half` selects the FP32 denoising path and changes which fusions and caches are eligible. |
| Mol-1 | Denoising uses BF16 autocast. Eligible 48-channel token heads use the shared-bias kernel. The local atom path uses packed windows and vendor attention. |
| Sampling | Coordinate updates and denoiser outputs use FP32. Adaptive normalization and segmented atom sums accumulate in FP32. The batch shares timestep conditioning, while the five candidates retain independent position and noise tensors. Replaying the captured computation preserves the number of denoiser calls. |

## Reading the measurements

The optimized pair path can retain projected heads inside the matrix processor or combine a gate, output projection, residual, normalization and optional bias projection. These operations preserve the intermediate conversion points of the separate path. The fused 48-channel token operator uses the same attention arithmetic and gate rounding as the separate kernels. Compare the two paths in the [pipeline measurements](../benchmark/data/pipeline.csv) and the [operator contracts](https://github.com/fc-jian/fast-fold-ascend-ops/blob/861ed5030703bb6bdd29bf6ee0e6022c9a838b24/docs/operators.md).

The [fixed panel](../benchmark/README.md) compares the optimized path to the framework on the same 910c hardware and checkpoints. The CUDA executable has its own random number generation, parameter representation, reduction order and precision policy. Matching the integer seed and work budget does not produce matched random variates across backends.

A blanket BF16 conversion can affect small coordinate updates and change rankings. This study keeps explicit rounding boundaries and does not include an all-BF16 variant. See the [operator contracts](https://github.com/fc-jian/fast-fold-ascend-ops/blob/861ed5030703bb6bdd29bf6ee0e6022c9a838b24/docs/operators.md) for supported types and constraints. Use an individual switch to check a new precision choice, then compare candidate scores at the same pass and step counts.
