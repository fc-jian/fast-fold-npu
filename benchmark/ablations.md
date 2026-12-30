# Single-switch results

Every row uses the eight [fixed cases](README.md#inputs-and-methods), one seed and five candidates per case. The reference is the same optimized image with all switches enabled. The off run disables only the switch in the first column. A switch can affect its downstream fusions. Some paths run only at certain lengths.

Seconds saved are mean off time minus mean on time. Speedup divides total off time by total on time. Stage refers to the timer most closely associated with the switch. Startup uses time to readiness. The memory policy affects several stages and shutdown, so its process timer covers the full run. DockQ changes are on minus off. Positive changes favor the full image. The last two columns give each case and signed change where enabling the switch reduces DockQ by more than 0.05.

**F / S** counts cases in which the all-on stage was faster or slower than the off run in all three measurements. The other cases overlap the observed range. **Scores / CIFs** counts exact matches among 40 candidates at the same sample indices. The first count requires identical ranking score and DockQ. The second requires identical SHA-256 of the CIF files. We checked the external files separately. Bit i of `cif_match_mask` records a match at sample i (0–4). A value of 31 means all five files matched.

Case order, process startup and host load can mask small effects. The table uses the first successful off run for each case. See [repeatability](README.md#cold-start-repeatability) for the all-on timing ranges. Do not sum these differences or interpret small changes as a stable latency ranking.

[Measured rows](data/ablations.csv) · [Switch definitions](data/switches.csv) · [All-on runs](data/runs.csv) · [Recompute](ablation.py)

![For each model and input length, the plot marks stage times faster or slower in all three all-on runs and flags individual DockQ losses above 0.05.](figures/switches.png)

[Vector PDF](figures/switches.pdf) · [OpenDDE v2](#opendde-v2) · [Protenix v2](#protenix-v2) · [Mol-1](#mol-1)

Rows within a section are sorted by the largest mean time saving across the applicable models. A marker describes relative timing, even when the kernel was inactive or the absolute difference is tiny. The circles around individual markers refer to the disabled control for that row. See [the main results](README.md#paired-dockq) for comparisons with Raw and A100.

In 998 of 1,192 comparisons, all three enabled times beat the disabled time for the named stage. In 59, all three took longer. The remaining 135 disabled times fell within the observed range. These counts include inactive paths and timing variation.

Across 5,960 candidate pairs, 5,081 matched on both scores and 5,081 had byte-identical CIFs. In 121 of 149 model and switch combinations, both checks passed for all 40 candidates.

## OpenDDE v2

| Disabled | Stage | E2E s saved | Speedup | Stage s saved | F / S | Scores / CIFs | Δ Top-1 | Δ Oracle | Top-1 losses | Oracle losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `output-gap` | trunk | -0.07 | 0.999× | +0.38 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `update-norm` | diffusion | +0.17 | 1.003× | +0.06 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `split-proj` | diffusion | +0.54 | 1.008× | +0.50 | 8 / 0 | 35 / 35 | +0.0009 | +0.0009 | — | — |
| `template-proj` | trunk | 0.00 | 1.000× | +0.03 | 2 / 3 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-norm` | trunk | +0.86 | 1.013× | +0.65 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-attention` | trunk | +9.03 | 1.139× | +9.10 | 7 / 0 | 5 / 5 | +0.0520 | +0.0037 | — | — |
| `diffusion-heads` | diffusion | +0.29 | 1.004× | +0.21 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-project` | trunk | +1.42 | 1.022× | +1.90 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `ordered-projection` | trunk | +1.96 | 1.030× | +2.24 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-pipeline` | trunk | +1.74 | 1.027× | +2.21 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `norm-project` | trunk | +0.72 | 1.011× | +0.70 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `replay` | diffusion | +0.48 | 1.007× | +0.76 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `atom-cache` | diffusion | +0.98 | 1.015× | +1.50 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `segment` | diffusion | +1.09 | 1.017× | +1.14 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `time-share` | diffusion | +2.49 | 1.038× | +2.59 | 8 / 0 | 0 / 0 | -0.0008 | +0.0010 | — | — |
| `weights` | startup | +5.71 | 1.088× | +5.64 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-tiles` | trunk | +1.15 | 1.018× | +1.26 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-tiles` | trunk | -0.09 | 0.999× | +0.33 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-round` | trunk | +0.16 | 1.002× | +0.10 | 3 / 3 | 0 / 0 | -0.0072 | +0.0076 | — | — |
| `template-mask` | trunk | +0.38 | 1.006× | +0.63 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-transition` | trunk | +0.18 | 1.003× | +0.28 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-weight` | trunk | -0.53 | 0.992× | +0.05 | 3 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `memory` | process | +0.63 | 1.010× | +0.63 | 3 / 3 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `batch-dot` | trunk | +1.74 | 1.027× | +2.26 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `direct-down` | trunk | -0.42 | 0.993× | +0.41 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `aux-pair` | trunk | +0.24 | 1.004× | +0.45 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-add` | trunk | +1.69 | 1.026× | +2.21 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `output-proj` | trunk | +0.75 | 1.012× | +1.35 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `pair-proj` | trunk | +3.80 | 1.058× | +3.70 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-norm` | trunk | +1.11 | 1.017× | +0.83 | 7 / 0 | 20 / 20 | -0.0016 | +0.0031 | — | — |
| `head-layout` | trunk | +9.76 | 1.150× | +9.76 | 8 / 0 | 5 / 5 | +0.0520 | +0.0037 | — | — |
| `transition-proj` | trunk | +1.74 | 1.027× | +1.84 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `imports` | startup | +10.19 | 1.157× | +9.91 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `scale-add` | diffusion | +0.15 | 1.002× | +0.25 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `strided-gate` | diffusion | +0.20 | 1.003× | +0.40 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `condition` | diffusion | +0.42 | 1.006× | +0.73 | 8 / 0 | 30 / 30 | -0.0003 | -0.0001 | — | — |
| `windows` | diffusion | +0.07 | 1.001× | +0.17 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-layout` | diffusion | +0.50 | 1.008× | +0.58 | 5 / 1 | 30 / 30 | -0.0038 | -0.0001 | — | — |
| `diffusion-proj` | diffusion | -0.14 | 0.998× | +0.06 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-fa` | diffusion | +1.46 | 1.022× | +2.05 | 8 / 0 | 0 / 0 | -0.0016 | +0.0021 | — | — |
| `column-loads` | trunk | +1.71 | 1.026× | +1.13 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `shared-scratch` | trunk | -0.53 | 0.992× | +0.09 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `self-attention` | trunk | +0.03 | 1.000× | +0.18 | 3 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-norm` | trunk | -0.08 | 0.999× | +0.22 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-narrow` | trunk | -0.20 | 0.997× | +0.23 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `eager-init` | startup | +1.13 | 1.017× | +1.11 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `capture-cache` | diffusion | +0.18 | 1.003× | +0.54 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |

## Protenix v2

| Disabled | Stage | E2E s saved | Speedup | Stage s saved | F / S | Scores / CIFs | Δ Top-1 | Δ Oracle | Top-1 losses | Oracle losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `output-gap` | trunk | -0.10 | 0.997× | +0.15 | 4 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `update-norm` | diffusion | +0.50 | 1.013× | +0.20 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `split-proj` | diffusion | +0.26 | 1.007× | +0.21 | 8 / 0 | 26 / 26 | 0.0000 | 0.0000 | — | — |
| `template-proj` | trunk | -0.09 | 0.998× | 0.00 | 2 / 3 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-norm` | trunk | +0.08 | 1.002× | +0.23 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-attention` | trunk | +3.93 | 1.100× | +4.06 | 7 / 0 | 5 / 5 | -0.0008 | -0.0008 | — | 9P4F (-0.0762) |
| `diffusion-attention` | diffusion | +0.52 | 1.013× | +0.51 | 8 / 0 | 0 / 0 | 0.0000 | 0.0000 | — | — |
| `gate-project` | trunk | +0.77 | 1.020× | +0.51 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-pipeline` | trunk | +1.02 | 1.026× | +1.14 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `norm-project` | trunk | +0.64 | 1.016× | +0.45 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `replay` | diffusion | +1.69 | 1.043× | +1.73 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `atom-cache` | diffusion | +1.58 | 1.040× | +1.44 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `segment` | diffusion | +1.06 | 1.027× | +1.07 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `time-share` | diffusion | +1.72 | 1.044× | +1.78 | 8 / 0 | 0 / 0 | 0.0000 | -0.0001 | — | — |
| `weights` | startup | +2.90 | 1.074× | +2.52 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-tiles` | trunk | +1.12 | 1.029× | +0.81 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-tiles` | trunk | +0.44 | 1.011× | +0.18 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-round` | trunk | +0.52 | 1.013× | -0.03 | 0 / 5 | 0 / 0 | -0.0003 | -0.0019 | — | 9P4F (-0.0842) |
| `msa-transition` | trunk | +0.72 | 1.018× | +0.75 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-weight` | trunk | +0.37 | 1.009× | +0.03 | 2 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `memory` | process | +0.70 | 1.018× | +0.70 | 6 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `batch-dot` | trunk | +0.65 | 1.017× | +0.63 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `direct-down` | trunk | +0.18 | 1.005× | +0.13 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-down` | trunk | +0.31 | 1.008× | +0.20 | 5 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `aux-pair` | trunk | +0.46 | 1.012× | +0.15 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-add` | trunk | +0.70 | 1.018× | +0.91 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `output-proj` | trunk | +0.59 | 1.015× | +0.83 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `pair-proj` | trunk | +1.60 | 1.041× | +1.81 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-norm` | trunk | +0.73 | 1.019× | +0.47 | 7 / 0 | 30 / 30 | -0.0006 | -0.0003 | — | — |
| `head-layout` | trunk | +5.70 | 1.146× | +5.16 | 8 / 0 | 5 / 5 | -0.0008 | -0.0008 | — | 9P4F (-0.0762) |
| `transition-proj` | trunk | +0.80 | 1.020× | +1.12 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `imports` | startup | +7.96 | 1.203× | +7.90 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `scale-add` | diffusion | -0.04 | 0.999× | +0.24 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `strided-gate` | diffusion | +0.74 | 1.019× | +0.20 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `condition` | diffusion | +0.57 | 1.015× | +0.73 | 8 / 0 | 5 / 5 | 0.0000 | -0.0001 | — | — |
| `windows` | diffusion | +0.38 | 1.010× | +0.17 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-proj` | diffusion | -0.07 | 0.998× | -0.01 | 2 / 3 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-fa` | diffusion | +1.58 | 1.040× | +1.38 | 8 / 0 | 0 / 0 | 0.0000 | 0.0000 | — | — |
| `diffusion-half` | diffusion | +9.55 | 1.244× | +9.21 | 8 / 0 | 0 / 0 | 0.0000 | 0.0000 | — | — |
| `residual-rows` | trunk | +0.29 | 1.007× | +0.37 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-norm` | trunk | +0.46 | 1.012× | +0.17 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-bias` | trunk | +0.16 | 1.004× | +0.14 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `wide-gate` | diffusion | +0.64 | 1.016× | +0.16 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `shared-scratch` | trunk | +0.12 | 1.003× | -0.01 | 1 / 3 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `self-attention` | trunk | +0.03 | 1.001× | +0.30 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-norm` | trunk | +0.55 | 1.014× | +0.14 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-narrow` | trunk | +0.16 | 1.004× | +0.11 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `token-heads` | diffusion | +0.34 | 1.009× | +0.11 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `token-gate` | diffusion | +0.01 | 1.000× | +0.04 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `eager-init` | startup | +1.41 | 1.036× | +1.15 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `capture-cache` | diffusion | -0.10 | 0.997× | +0.03 | 4 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |

## Mol-1

| Disabled | Stage | E2E s saved | Speedup | Stage s saved | F / S | Scores / CIFs | Δ Top-1 | Δ Oracle | Top-1 losses | Oracle losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `output-gap` | trunk | +0.44 | 1.006× | +0.50 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `update-norm` | diffusion | +0.58 | 1.008× | +0.19 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `split-proj` | diffusion | -0.26 | 0.996× | +0.28 | 8 / 0 | 0 / 0 | -0.0001 | -0.0006 | — | — |
| `template-proj` | trunk | -0.60 | 0.992× | 0.00 | 2 / 3 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-norm` | trunk | +0.56 | 1.008× | +0.92 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-attention` | trunk | +8.78 | 1.121× | +8.59 | 8 / 0 | 5 / 5 | +0.0177 | +0.0284 | — | 10FJ (-0.1485) |
| `diffusion-attention` | diffusion | +0.62 | 1.008× | +0.50 | 8 / 0 | 0 / 0 | +0.0006 | -0.0026 | — | — |
| `gate-project` | trunk | +1.26 | 1.017× | +1.20 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-pipeline` | trunk | +1.83 | 1.025× | +2.14 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `norm-project` | trunk | +0.68 | 1.009× | +1.18 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `replay` | diffusion | +0.99 | 1.014× | +1.52 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `atom-cache` | diffusion | +1.59 | 1.022× | +1.42 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `segment` | diffusion | +0.92 | 1.013× | +1.09 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `time-share` | diffusion | +1.44 | 1.020× | +2.00 | 8 / 0 | 0 / 0 | -0.0019 | -0.0016 | — | — |
| `weights` | startup | +3.48 | 1.048× | +3.33 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-tiles` | trunk | +1.39 | 1.019× | +1.39 | 6 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `head-strip` | trunk | +0.17 | 1.002× | +0.33 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-tiles` | trunk | +0.49 | 1.007× | +0.37 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-round` | trunk | +0.30 | 1.004× | 0.00 | 1 / 1 | 0 / 0 | +0.0569 | +0.1078 | 10ND (-0.3000) | — |
| `msa-transition` | trunk | +1.16 | 1.016× | +1.13 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-weight` | trunk | +0.88 | 1.012× | +0.39 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `memory` | process | +1.00 | 1.014× | +1.00 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `batch-dot` | trunk | +2.12 | 1.029× | +2.17 | 7 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `direct-down` | trunk | +0.40 | 1.006× | +0.41 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `aux-pair` | trunk | +0.18 | 1.002× | +0.24 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-add` | trunk | +2.33 | 1.032× | +2.11 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `output-proj` | trunk | +2.34 | 1.032× | +2.46 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `pair-proj` | trunk | +5.47 | 1.075× | +5.20 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-norm` | trunk | +1.26 | 1.017× | +1.20 | 8 / 0 | 30 / 30 | +0.0946 | +0.0985 | — | — |
| `head-layout` | trunk | +12.46 | 1.172× | +11.97 | 8 / 0 | 5 / 5 | +0.0177 | +0.0284 | — | 10FJ (-0.1485) |
| `transition-proj` | trunk | +2.14 | 1.029× | +2.48 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `imports` | startup | +8.47 | 1.117× | +8.10 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `scale-add` | diffusion | +0.30 | 1.004× | +0.21 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `strided-gate` | diffusion | -0.31 | 0.996× | +0.18 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `condition` | diffusion | +0.70 | 1.010× | +0.83 | 8 / 0 | 5 / 5 | -0.0001 | -0.0017 | — | — |
| `windows` | diffusion | +0.25 | 1.003× | +0.18 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `shared-pair` | diffusion | -0.35 | 0.995× | +0.24 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-proj` | diffusion | -0.07 | 0.999× | +0.05 | 4 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-fa` | diffusion | +1.31 | 1.018× | +1.60 | 8 / 0 | 0 / 0 | -0.0030 | -0.0023 | — | — |
| `residual-rows` | trunk | +0.99 | 1.014× | +1.21 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-norm` | trunk | +0.03 | 1.000× | +0.25 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-bias` | trunk | -0.02 | 1.000× | +0.26 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `column-loads` | trunk | +1.06 | 1.015× | +1.08 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `shared-scratch` | trunk | +0.14 | 1.002× | -0.01 | 2 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `self-attention` | trunk | +0.45 | 1.006× | +0.27 | 5 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-norm` | trunk | -0.22 | 0.997× | +0.09 | 4 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-narrow` | trunk | -0.24 | 0.997× | -0.01 | 0 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `token-heads` | diffusion | -0.36 | 0.995× | +0.11 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `token-gate` | diffusion | -0.11 | 0.998× | +0.06 | 3 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `eager-init` | startup | +1.19 | 1.016× | +1.33 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `capture-cache` | diffusion | +0.21 | 1.003× | +0.06 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
