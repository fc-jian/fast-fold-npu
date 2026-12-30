# Same-device pairs

For the nine new switches we ran 192 extra pairs. Each pair used two fresh processes on the same allocated device, one with all options on and one with a single option off. Four cases per model and switch ran in each order. The order reversed at each successive length and for adjacent models and switches. Only complete pairs enter this table.

Times are seconds saved by enabling the switch, computed as off minus on within each pair. The brackets give the central 95% of mean differences from resampling the eight case pairs with replacement. They describe sensitivity to the sampled lengths. They do not cover all sources of timing variation. The two order columns split the stage mean by execution order. Each split has four different lengths, so it also reflects shape dependence.

Against the main optimized runs, 1,920 of 1,920 candidates matched on both ranking score and DockQ, and 1,920 matched byte for byte on the CIF. The largest absolute paired changes were 0.000000 for Top-1 DockQ and 0.000000 for Oracle DockQ.

The main means include all eight cases. The active column shows the number of cases where the enabled path ran and its mean stage saving in that subset. The counts use host dispatch records in each fresh pair. Disabling the path reduced its count to zero. Graph replays do not issue new host calls. A dash indicates that the switch has no separate dispatch counter. The subset depends on the inputs and may have uneven orders.

[Raw pairs](data/paired.csv) · [Switch definitions](data/switches.csv) · [Full ablations](ablations.md)

## OpenDDE v2

| Switch | Timer | Stage s [95%] | Process s [95%] | On first | Off first | Stage wins | Active (n, s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `column-loads` | trunk | +1.084 [+0.507, +1.716] | +0.738 [+0.061, +1.617] | +0.872 | +1.297 | 8/8 | — |
| `shared-scratch` | trunk | +0.036 [+0.001, +0.075] | +0.418 [+0.187, +0.670] | +0.043 | +0.030 | 6/8 | — |
| `self-attention` | trunk | +0.144 [-0.002, +0.396] | +0.347 [-0.528, +1.246] | +0.040 | +0.247 | 5/8 | 2, +0.508 |
| `gate-norm` | trunk | +0.179 [+0.090, +0.277] | +0.095 [-0.665, +0.870] | +0.198 | +0.159 | 8/8 | 7, +0.203 |
| `gate-narrow` | trunk | +0.135 [+0.048, +0.239] | +0.218 [-0.440, +0.933] | +0.180 | +0.091 | 7/8 | 7, +0.152 |
| `eager-init` | ready | +1.816 [+1.559, +2.064] | +1.987 [+1.352, +2.572] | +1.922 | +1.709 | 8/8 | — |
| `capture-cache` | diffusion | +0.559 [-0.008, +1.613] | -0.007 [-0.923, +1.081] | +0.084 | +1.034 | 5/8 | 7, +0.617 |

## Protenix v2

| Switch | Timer | Stage s [95%] | Process s [95%] | On first | Off first | Stage wins | Active (n, s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `shared-scratch` | trunk | -0.009 [-0.042, +0.019] | -0.307 [-1.005, +0.428] | 0.000 | -0.018 | 3/8 | — |
| `self-attention` | trunk | +0.256 [+0.025, +0.543] | +1.170 [+0.177, +2.099] | +0.477 | +0.036 | 6/8 | 3, +0.629 |
| `gate-norm` | trunk | +0.118 [+0.051, +0.200] | -0.031 [-0.672, +0.590] | +0.091 | +0.145 | 7/8 | 7, +0.130 |
| `gate-narrow` | trunk | +0.085 [+0.051, +0.118] | +0.593 [-0.100, +1.283] | +0.101 | +0.070 | 8/8 | 7, +0.096 |
| `token-heads` | diffusion | +0.131 [+0.053, +0.215] | +0.720 [+0.021, +1.307] | +0.170 | +0.091 | 7/8 | 8, +0.131 |
| `token-gate` | diffusion | +0.010 [-0.046, +0.076] | -0.063 [-0.800, +0.939] | -0.011 | +0.032 | 5/8 | 4, +0.064 |
| `eager-init` | ready | +1.422 [+1.209, +1.623] | +0.997 [+0.304, +1.557] | +1.415 | +1.429 | 8/8 | — |
| `capture-cache` | diffusion | -0.007 [-0.068, +0.043] | -0.433 [-1.525, +0.595] | +0.002 | -0.017 | 5/8 | 8, -0.007 |

## Mol-1

| Switch | Timer | Stage s [95%] | Process s [95%] | On first | Off first | Stage wins | Active (n, s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `column-loads` | trunk | +1.066 [+0.469, +1.688] | +1.520 [+0.784, +2.342] | +1.008 | +1.123 | 7/8 | — |
| `shared-scratch` | trunk | +0.001 [-0.054, +0.045] | -0.582 [-1.107, -0.099] | -0.044 | +0.045 | 5/8 | — |
| `self-attention` | trunk | +0.309 [+0.051, +0.730] | -0.056 [-0.936, +0.817] | +0.053 | +0.565 | 7/8 | 2, +0.958 |
| `gate-norm` | trunk | +0.212 [+0.092, +0.339] | +0.530 [-0.128, +1.475] | +0.225 | +0.198 | 7/8 | 7, +0.232 |
| `gate-narrow` | trunk | +0.078 [+0.038, +0.125] | -0.282 [-1.055, +0.444] | +0.097 | +0.058 | 8/8 | 7, +0.059 |
| `token-heads` | diffusion | +0.081 [+0.054, +0.107] | +0.122 [-0.272, +0.506] | +0.087 | +0.074 | 8/8 | 8, +0.081 |
| `token-gate` | diffusion | +0.042 [-0.024, +0.112] | +0.327 [-0.285, +0.982] | +0.104 | -0.020 | 6/8 | 4, +0.094 |
| `eager-init` | ready | +1.396 [+1.288, +1.516] | +0.700 [+0.439, +0.986] | +1.534 | +1.259 | 8/8 | — |
| `capture-cache` | diffusion | +0.053 [+0.018, +0.085] | -0.295 [-0.832, +0.143] | +0.079 | +0.027 | 7/8 | 8, +0.053 |
